"""Run real-case geometry/intensity/label QC without producing fake model scores."""
from pathlib import Path
import hashlib
import nibabel as nib
import numpy as np
from common import CLASSES, check_geometry, remap, save_json

def main():
    root = Path(__file__).resolve().parents[1]
    image_path = root / 'data/sample/imagesTr/oaizib_001_0000.nii.gz'
    label_path = root / 'data/sample/labelsTr/oaizib_001.nii.gz'
    image, label = nib.load(image_path), nib.load(label_path)
    spacing = check_geometry(image, label)
    intensities = image.get_fdata(dtype=np.float32)
    if not np.isfinite(intensities).all() or np.ptp(intensities) == 0:
        raise ValueError('Invalid MRI intensity')
    labels = label.get_fdata(dtype=np.float32)
    target = remap(labels)
    report = {'case_id': 'oaizib_001', 'purpose': 'reference-label QC only; no trained predictions',
              'shape': list(image.shape), 'spacing_mm': spacing.tolist(),
              'orientation': list(nib.aff2axcodes(image.affine)),
              'original_labels': np.unique(labels).astype(int).tolist(),
              'cartilage_voxel_counts': {v: int((target == k).sum()) for k, v in CLASSES.items()},
              'files_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [image_path, label_path]}}
    save_json(root / 'reports/sample_audit.json', report)
    print(report)

if __name__ == '__main__':
    main()
