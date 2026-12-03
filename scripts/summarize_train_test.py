"""Reproduce the report's train/test comparison from saved summary JSON files."""
import csv
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['femoral_cartilage', 'medial_tibial_cartilage', 'lateral_tibial_cartilage']

def main():
    rows = []
    for config, test_folder in [('2d', '2d'), ('3d_fullres', '3d')]:
        train = json.loads((ROOT / 'reports/train_fold0_final' / config / 'summary.json').read_text())
        test = json.loads((ROOT / 'reports/test_paired' / test_folder / 'summary.json').read_text())
        if train['n_volumes'] != 323 or test['n_volumes'] != 103:
            raise ValueError('Unexpected train or test sample size')
        for cl in CLASSES:
            a, b = train['classes'][cl]['dice'], test['classes'][cl]['dice']
            rows.append([config, cl, 323, 103, a['mean'], a['std'], b['mean'], b['std'], 100*(a['mean']-b['mean'])])
        rows.append([config, 'macro', 323, 103, train['macro_dice'], '', test['macro_dice'], '',
                     100*(train['macro_dice']-test['macro_dice'])])
    path = ROOT / 'reports/train_test_comparison.csv'
    with path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model','class','train_n','test_n','train_dice_mean','train_dice_std',
                         'test_dice_mean','test_dice_std','train_minus_test_percentage_points'])
        writer.writerows(rows)
    print(path)

if __name__ == '__main__':
    main()
