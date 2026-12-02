import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import nibabel as nib
import numpy as np
import pytest
from common import metrics, remap, check_geometry
from metadata import grouped_folds
from evaluate import evaluate

def test_remap_and_invalid_labels():
    np.testing.assert_array_equal(remap(np.arange(6)), [0, 0, 1, 0, 2, 3])
    for x in [np.array([6]), np.array([2.5]), np.array([np.nan])]:
        with pytest.raises(ValueError): remap(x)

def test_distances_in_physical_units_and_empty_cases():
    a = np.zeros((8, 8, 8), bool); a[2, 2, 2] = True
    b = np.zeros_like(a); b[3, 2, 2] = True
    assert metrics(a, a, [2, 1, 1])['dice'] == 1
    assert metrics(a, a, [2, 1, 1])['hd95_mm'] == 0
    assert metrics(a, b, [2, 1, 1])['hd95_mm'] == 2
    empty = np.zeros_like(a)
    assert metrics(empty, a, [1, 1, 1])['status'] == 'missing_prediction'
    assert metrics(empty, a, [1, 1, 1])['dice'] == 0
    assert metrics(empty, empty, [1, 1, 1])['dice'] is None

def test_patient_grouped_splits():
    rows = [{'case_id': str(i), 'subject_id': str(i // 2), 'split': 'train'} for i in range(20)]
    rows.append({'case_id': 'test_case', 'subject_id': 'test_patient', 'split': 'test'})
    folds = grouped_folds(rows)
    assert folds == grouped_folds(rows)
    all_val = []
    for fold in folds:
        assert not set(fold['train']) & set(fold['val'])
        assert not {int(i)//2 for i in fold['train']} & {int(i)//2 for i in fold['val']}
        assert len(fold['train']) + len(fold['val']) == 20
        all_val += fold['val']
    assert sorted(all_val) == sorted(str(i) for i in range(20))

def test_evaluation_io_and_geometry(tmp_path):
    ref, pred = tmp_path / 'ref', tmp_path / 'pred'
    ref.mkdir(); pred.mkdir()
    array = np.zeros((10, 10, 10), np.uint8)
    array[1:3, 1:3, 1:3] = 1; array[4:6, 4:6, 4:6] = 2; array[7:9, 7:9, 7:9] = 3
    img = nib.Nifti1Image(array, np.diag([2., 1., 1., 1.]))
    img.header.set_xyzt_units('mm')
    nib.save(img, ref / 'case.nii.gz'); nib.save(img, pred / 'case.nii.gz')
    result = evaluate(pred, ref, tmp_path / 'out')
    assert result['macro_dice'] == 1
    assert result['classes']['femoral_cartilage']['hd95_mm']['median'] == 0
    bad = nib.Nifti1Image(array, np.eye(4)); bad.header.set_xyzt_units('mm')
    with pytest.raises(ValueError): check_geometry(img, bad)
    (pred / 'case.nii.gz').unlink()
    with pytest.raises(ValueError): evaluate(pred, ref, tmp_path / 'out2')
