"""Run final-checkpoint inference on exactly fold 0 training cases, then score Dice.

This is resubstitution performance, not validation/test generalization. No training
or tuning is performed. No spatial/intensity augmentation is applied to references.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import nibabel as nib
import numpy as np
from common import CLASSES, DATASET, check_geometry, integer_labels, save_json


def training_ids(split_path):
    fold = json.loads(Path(split_path).read_text())[0]
    train, val = fold['train'], fold['val']
    if len(train) != 323 or len(val) != 81:
        raise ValueError('Expected fold 0: 323 train / 81 validation cases')
    if len(set(train)) != len(train) or len(set(val)) != len(val) or set(train) & set(val):
        raise ValueError('Duplicate or overlapping split IDs')
    if any(not x.startswith('oaizib_') or not x[7:].isdigit() for x in train + val):
        raise ValueError('Unexpected case ID')
    return sorted(train)


def dice_values(pred, ref):
    values = []
    for label, name in CLASSES.items():
        p, r = pred == label, ref == label
        denominator = int(p.sum()) + int(r.sum())
        if denominator == 0:
            score, status = None, 'both_empty'
        else:
            score = 2.0 * int(np.count_nonzero(p & r)) / denominator
            status = 'ok' if p.any() and r.any() else ('missing_prediction' if r.any() else 'false_positive_only')
        values.append((name, score, status))
    return values


def score_predictions(predictions, references, cases, output):
    from collections import Counter
    expected = {f'{case}.nii.gz' for case in cases}
    observed = {x.name for x in predictions.glob('*.nii.gz')}
    if observed != expected:
        raise ValueError(f'Prediction inventory mismatch: missing={expected-observed}, extra={observed-expected}')
    rows = []
    for index, case in enumerate(cases, 1):
        ref_img = nib.load(references / f'{case}.nii.gz')
        pred_img = nib.load(predictions / f'{case}.nii.gz')
        check_geometry(ref_img, pred_img)
        ref = integer_labels(np.asanyarray(ref_img.dataobj), range(4))
        pred = integer_labels(np.asanyarray(pred_img.dataobj), range(4))
        for name, value, status in dice_values(pred, ref):
            rows.append(dict(case_id=case, **{'class': name}, dice=value, status=status))
        print(f'Scored {index}/{len(cases)}: {case}', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'per_case_dice.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['case_id', 'class', 'dice', 'status'])
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(n_volumes=len(cases), split='fold_0_train', checkpoint='checkpoint_final.pth',
                   interpretation='Resubstitution performance on training patients; not an estimate of generalization.',
                   evaluation_space='original full 3D image space', classes={},
                   empty_policy='both empty excluded and counted; one empty Dice=0')
    for name in CLASSES.values():
        rs = [x for x in rows if x['class'] == name]
        x = np.array([r['dice'] for r in rs if r['dice'] is not None])
        summary['classes'][name] = dict(status_counts=dict(Counter(r['status'] for r in rs)), dice=dict(
            n_defined=len(x), mean=float(x.mean()) if len(x) else None,
            std=float(x.std(ddof=1)) if len(x) > 1 else None,
            median=float(np.median(x)) if len(x) else None))
    means = [x['dice']['mean'] for x in summary['classes'].values()]
    summary['macro_dice'] = float(np.mean(means)) if all(x is not None for x in means) else None
    save_json(output / 'summary.json', summary)
    return summary


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--config', choices=['2d', '3d_fullres'], required=True)
    p.add_argument('--evaluate-only', action='store_true', help='Score an already complete prediction directory')
    a = p.parse_args()
    root = a.root.resolve()
    raw = root / 'nnUNet_raw' / DATASET
    split_path = root / 'nnUNet_preprocessed' / DATASET / 'splits_final.json'
    cases = training_ids(split_path)
    archived = root / 'reports/splits_final.json'
    if archived.is_file() and json.loads(archived.read_text())[0] != json.loads(split_path.read_text())[0]:
        raise ValueError('Training split differs from archived report split')
    test_ids = {x.name.removesuffix('_0000.nii.gz') for x in (raw / 'imagesTs').glob('*_0000.nii.gz')}
    if set(cases) & test_ids:
        raise ValueError('Training/test ID overlap')
    model = root / 'nnUNet_results' / DATASET / f'nnUNetTrainer__nnUNetPlans__{a.config}' / 'fold_0'
    checkpoint = model / 'checkpoint_final.pth'
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    for case in cases:
        for path in [raw / 'imagesTr' / f'{case}_0000.nii.gz', raw / 'labelsTr' / f'{case}.nii.gz']:
            if not path.is_file():
                raise FileNotFoundError(path)
    predictions = root / 'predictions/train_fold0_final' / a.config
    output = root / 'reports/train_fold0_final' / a.config
    predictions.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for name in ['nnUNet_raw', 'nnUNet_preprocessed', 'nnUNet_results']:
        env[name] = str(root / name)
    print(f'{a.config}: {len(cases)} training patients, final checkpoint, default test-time mirroring', flush=True)
    if not a.evaluate_only:
        with tempfile.TemporaryDirectory(prefix=f'train-infer-{a.config}-', dir=output) as folder:
            for case in cases:
                src = raw / 'imagesTr' / f'{case}_0000.nii.gz'
                (Path(folder) / src.name).symlink_to(src.resolve())
            command = ['nnUNetv2_predict', '-i', folder, '-o', str(predictions), '-d', '601',
                       '-c', a.config, '-f', '0', '-chk', 'checkpoint_final.pth']
            started = time.perf_counter()
            subprocess.run(command, check=True, env=env)
            save_json(output / 'inference_timing.json', dict(inference_wall_seconds=time.perf_counter()-started,
                      n_volumes=len(cases), config=a.config, scope='prediction command only, excluding metric evaluation'))
        save_json(output / 'provenance.json', dict(config=a.config, case_ids=cases,
                  checkpoint_sha256=file_hash(checkpoint), split_sha256=file_hash(split_path),
                  checkpoint='checkpoint_final.pth', fold=0, mirroring=True))
    started = time.perf_counter()
    summary = score_predictions(predictions, raw / 'labelsTr', cases, output)
    save_json(output / 'evaluation_timing.json', dict(dice_evaluation_wall_seconds=time.perf_counter()-started))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
