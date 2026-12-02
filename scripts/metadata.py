"""Read the official spreadsheets; audit subjects and create shared grouped folds."""
import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path
import openpyxl
from common import save_json

def read_metadata(source):
    rows = []
    for name, split in [('train', 'train'), ('test', 'test')]:
        book = openpyxl.load_workbook(Path(source) / 'info' / f'subInfo_{name}.xlsx', read_only=True, data_only=True)
        values = iter(book.active.values)
        headers = next(values)
        for values_row in values:
            if all(v is None for v in values_row):
                continue
            r = dict(zip(headers, values_row))
            if r['SubjectID'] is None or r['CMT-ID'] is None:
                raise ValueError('Missing patient/case identifier')
            r.update(case_id=f"oaizib_{int(r['CMT-ID']):03d}", subject_id=str(r['SubjectID']), split=split)
            rows.append(r)
        book.close()
    if len({r['case_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate case IDs')
    tr = {r['subject_id'] for r in rows if r['split'] == 'train'}
    ts = {r['subject_id'] for r in rows if r['split'] == 'test'}
    if tr & ts:
        raise ValueError('Patient overlap between official train and test sets')
    return rows

def grouped_folds(rows, seed=20260924, nfolds=5):
    groups = defaultdict(list)
    for r in rows:
        if r['split'] == 'train':
            groups[r['subject_id']].append(r['case_id'])
    if len(groups) < nfolds:
        raise ValueError('Too few patients for requested folds')
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    buckets = [[] for _ in range(nfolds)]
    for key in sorted(keys, key=lambda k: -len(groups[k])):
        min(buckets, key=len).extend(groups[key])
    all_cases = set(sum(buckets, []))
    return [{'train': sorted(all_cases - set(b)), 'val': sorted(b)} for b in buckets]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, default=Path('data/source'))
    p.add_argument('--reports', type=Path, default=Path('reports'))
    a = p.parse_args()
    rows = read_metadata(a.source)
    a.reports.mkdir(parents=True, exist_ok=True)
    with (a.reports / 'case_manifest.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summary = {'patient_overlap': 0, 'seed': 20260924, 'splits': {}}
    for split in ['train', 'test']:
        rs = [r for r in rows if r['split'] == split]
        summary['splits'][split] = {'volumes': len(rs), 'patients': len({r['subject_id'] for r in rs}),
            'KL_grade_counts': dict(Counter('missing' if r['KLGrade'] is None else str(r['KLGrade']) for r in rs))}
    folds = grouped_folds(rows)
    summary['fold_sizes'] = [{'train': len(f['train']), 'val': len(f['val'])} for f in folds]
    save_json(a.reports / 'metadata_audit.json', summary)
    save_json(a.reports / 'splits_final.json', folds)
    print(summary)

if __name__ == '__main__':
    main()
