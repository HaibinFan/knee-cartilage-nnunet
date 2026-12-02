"""Validate every image/mask and create an isolated cartilage-only nnU-Net dataset."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import nibabel as nib
import numpy as np
from common import DATASET, CLASSES, check_geometry, remap, save_json
from metadata import read_metadata, grouped_folds

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, default=Path('data/source'))
    p.add_argument('--root', type=Path, default=Path('.'))
    a = p.parse_args()
    rows = read_metadata(a.source)
    expected = {'train': 404, 'test': 103}
    for split, count in expected.items():
        if sum(r['split'] == split for r in rows) != count:
            raise ValueError(f'Unexpected released {split} count')
    dest = a.root / 'nnUNet_raw' / DATASET
    ready = dest / 'READY.json'
    if ready.exists():
        raise FileExistsError('Dataset already prepared. Use a new --root to avoid overwriting.')
    for folder in ['imagesTr', 'labelsTr', 'imagesTs', 'labelsTs']:
        (dest / folder).mkdir(parents=True, exist_ok=True)
        expected_names = {r['case_id'] + ('_0000' if folder.startswith('images') else '') + '.nii.gz'
                          for r in rows if r['split'] == ('train' if folder.endswith('Tr') else 'test')}
        source_names = {p.name for p in (a.source / folder).glob('*.nii.gz')}
        if source_names != expected_names:
            raise ValueError(f'File inventory mismatch: {folder}, missing {len(expected_names-source_names)}, extra {len(source_names-expected_names)}')
        if {p.name for p in (dest / folder).glob('*.nii.gz')} - expected_names:
            raise ValueError('Unexpected files in output directory')
    audit, hashes = [], {}
    for r in rows:
        case = r['case_id']; suffix = 'Tr' if r['split'] == 'train' else 'Ts'
        ip = a.source / f'images{suffix}' / f'{case}_0000.nii.gz'
        lp = a.source / f'labels{suffix}' / f'{case}.nii.gz'
        img, mask = nib.load(ip), nib.load(lp)
        spacing = check_geometry(img, mask)
        image = img.get_fdata(dtype=np.float32)
        if not np.isfinite(image).all() or np.ptp(image) == 0:
            raise ValueError(f'Invalid MRI intensities: {case}')
        fingerprint = hashlib.sha256(image.tobytes()).hexdigest()
        if fingerprint in hashes:
            raise ValueError(f'Duplicate image data: {hashes[fingerprint]}, {case}')
        hashes[fingerprint] = case
        target = remap(mask.get_fdata(dtype=np.float32))
        if not target.any():
            raise ValueError(f'No target cartilage: {case}')
        output_image = dest / f'images{suffix}' / ip.name
        if output_image.is_symlink():
            if output_image.resolve() != ip.resolve():
                raise ValueError('Existing image link points to a different source')
        elif output_image.exists():
            raise FileExistsError(output_image)
        else:
            os.symlink(ip.resolve(), output_image)
        header = mask.header.copy(); header.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(target, mask.affine, header), dest / f'labels{suffix}' / lp.name)
        audit.append({'case_id': case, 'split': r['split'], 'shape': str(img.shape), 'spacing_mm': str(tuple(spacing)),
                      'image_sha256_decoded_float32': fingerprint,
                      **{name + '_voxels': int((target == k).sum()) for k, name in CLASSES.items()}})
        print(f'Validated {case}', flush=True)
    save_json(dest / 'dataset.json', {'channel_names': {'0': 'MRI'},
        'labels': {'background': 0, **{v: k for k, v in CLASSES.items()}},
        'numTraining': 404, 'file_ending': '.nii.gz'})
    save_json(a.root / 'nnUNet_preprocessed' / DATASET / 'splits_final.json', grouped_folds(rows))
    report = a.root / 'reports'; report.mkdir(exist_ok=True, parents=True)
    with (report / 'image_audit.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(audit[0])); w.writeheader(); w.writerows(audit)
    save_json(ready, {'cases': len(audit), 'labels': CLASSES, 'patient_overlap': 0})

if __name__ == '__main__':
    main()
