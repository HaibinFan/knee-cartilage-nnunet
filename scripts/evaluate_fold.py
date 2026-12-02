"""Evaluate only a fold's validation cases against matching training references."""
import argparse
import json
import tempfile
from pathlib import Path
from common import DATASET
from evaluate import evaluate

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', choices=['2d', '3d_fullres'], required=True)
    p.add_argument('--fold', type=int, choices=range(5), required=True)
    p.add_argument('--root', type=Path, default=Path('.'))
    a = p.parse_args()
    splits = json.loads((a.root / 'nnUNet_preprocessed' / DATASET / 'splits_final.json').read_text())
    predictions = a.root / 'nnUNet_results' / DATASET / f'nnUNetTrainer__nnUNetPlans__{a.config}' / f'fold_{a.fold}' / 'validation'
    with tempfile.TemporaryDirectory(prefix='knee-validation-') as temp:
        for case in splits[a.fold]['val']:
            ref = a.root / 'nnUNet_raw' / DATASET / 'labelsTr' / f'{case}.nii.gz'
            if not ref.is_file(): raise FileNotFoundError(ref)
            (Path(temp) / ref.name).symlink_to(ref.resolve())
        summary = evaluate(predictions, temp, a.root / 'reports/validation' / a.config / f'fold_{a.fold}')
    print(summary)

if __name__ == '__main__':
    main()
