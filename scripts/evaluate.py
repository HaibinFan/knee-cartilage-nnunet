"""Per-volume evaluation, including explicit empty-mask failure counts."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import nibabel as nib
import numpy as np
from common import CLASSES, check_geometry, integer_labels, metrics, save_json

def evaluate(pred_dir, ref_dir, output):
    refs = {p.name: p for p in Path(ref_dir).glob('*.nii.gz')}
    preds = {p.name: p for p in Path(pred_dir).glob('*.nii.gz')}
    if not refs or refs.keys() != preds.keys():
        raise ValueError(f'Prediction/reference inventory mismatch: missing={set(refs)-set(preds)}, extra={set(preds)-set(refs)}')
    rows = []
    for name in sorted(refs):
        rimg, pimg = nib.load(refs[name]), nib.load(preds[name])
        spacing = check_geometry(rimg, pimg)
        ref = integer_labels(rimg.get_fdata(dtype=np.float32), range(4))
        pred = integer_labels(pimg.get_fdata(dtype=np.float32), range(4))
        for k, label in CLASSES.items():
            rows.append({'case_id': name[:-7], 'class': label,
                         **metrics(pred == k, ref == k, spacing)})
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    with (output / 'per_case_metrics.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = {'n_volumes': len(refs), 'classes': {},
               'hd95_definition': 'max of directed 95th percentiles; 6-connected voxel surfaces; mm',
               'empty_policy': 'both empty excluded; one empty Dice/IoU=0, HD95 undefined; failure counts reported'}
    for label in CLASSES.values():
        rs = [r for r in rows if r['class'] == label]
        stats = {'status_counts': dict(Counter(r['status'] for r in rs))}
        for metric in ['dice', 'iou', 'hd95_mm']:
            x = np.array([r[metric] for r in rs if r[metric] is not None])
            stats[metric] = {'n_defined': len(x), 'mean': float(x.mean()) if len(x) else None,
                'std': float(x.std(ddof=1)) if len(x) > 1 else None,
                'median': float(np.median(x)) if len(x) else None,
                'q25': float(np.percentile(x, 25)) if len(x) else None,
                'q75': float(np.percentile(x, 75)) if len(x) else None}
        summary['classes'][label] = stats
    means = [s['dice']['mean'] for s in summary['classes'].values()]
    summary['macro_dice'] = float(np.mean(means)) if all(x is not None for x in means) else None
    save_json(output / 'summary.json', summary)
    return summary

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--references', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    print(evaluate(a.predictions, a.references, a.output))
