import json
from pathlib import Path
import sys
import nibabel as nib
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from training_dice import training_ids, dice_values, score_predictions
from common import metrics


def test_split_contains_only_actual_training_patients(tmp_path):
    source = Path(__file__).resolve().parents[1] / 'reports/splits_final.json'
    ids = training_ids(source)
    fold = json.loads(source.read_text())[0]
    assert len(ids) == 323 and set(ids) == set(fold['train'])
    assert not set(ids) & set(fold['val'])
    fold['val'][0] = fold['train'][0]
    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps([fold]))
    with pytest.raises(ValueError, match='overlapping'):
        training_ids(bad)


def test_dice_matches_existing_test_metric():
    ref = np.zeros((4, 4, 4), np.uint8)
    pred = ref.copy()
    ref[1:3, 1, 1] = 1; pred[2:4, 1, 1] = 1
    ref[0, 0, 0] = 2
    values = dice_values(pred, ref)
    for label, (_, dice, status) in enumerate(values, 1):
        expected = metrics(pred == label, ref == label, [1, 1, 1])
        assert dice == expected['dice'] and status == expected['status']


def test_complete_volume_scoring_rejects_extra_cases(tmp_path):
    refs, preds, out = [tmp_path / x for x in ['refs', 'preds', 'out']]
    refs.mkdir(); preds.mkdir()
    a = np.zeros((4, 4, 4), np.uint8)
    a[0, 0, 0] = 1; a[1, 1, 1] = 2; a[2, 2, 2] = 3
    img = nib.Nifti1Image(a, np.diag([0.7, 0.365, 0.365, 1]))
    img.header.set_xyzt_units('mm')
    for folder in [refs, preds]:nib.save(img, folder / 'oaizib_001.nii.gz')
    result = score_predictions(preds, refs, ['oaizib_001'], out)
    assert result['n_volumes'] == 1 and result['macro_dice'] == 1
    nib.save(img, preds / 'validation_case.nii.gz')
    with pytest.raises(ValueError, match='inventory'):
        score_predictions(preds, refs, ['oaizib_001'], out)
