"""Geometry checks and explicitly defined segmentation metrics."""
import json
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy import ndimage

DATASET = 'Dataset601_KneeCartilage'
CLASSES = {1: 'femoral_cartilage', 2: 'medial_tibial_cartilage', 3: 'lateral_tibial_cartilage'}

def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

def check_geometry(a, b):
    if len(a.shape) != 3 or a.shape != b.shape:
        raise ValueError(f'Shape mismatch or non-3D image: {a.shape}, {b.shape}')
    if not np.allclose(a.affine, b.affine, atol=1e-4, rtol=0):
        raise ValueError('Image/mask affine mismatch')
    basis = a.affine[:3, :3]
    spacing = np.linalg.norm(basis, axis=0)
    if not np.isfinite(a.affine).all() or np.any(spacing <= 0):
        raise ValueError('Invalid spatial geometry')
    if not np.allclose((basis / spacing).T @ (basis / spacing), np.eye(3), atol=1e-4):
        raise ValueError('Sheared geometry needs resampling before spacing-based HD95')
    if a.header.get_xyzt_units()[0] != 'mm':
        raise ValueError('Expected explicit millimeter spatial units')
    return spacing

def integer_labels(data, allowed):
    if not np.isfinite(data).all() or not np.isin(data, list(allowed)).all():
        raise ValueError(f'Nonfinite, fractional or unexpected labels; expected {allowed}')
    return data.astype(np.uint8)

def remap(data):
    original = integer_labels(data, range(6))
    return np.array([0, 0, 1, 0, 2, 3], dtype=np.uint8)[original]

def metrics(pred, ref, spacing):
    """HD95 = max of the two directed surface-distance 95th percentiles.

    6-connected boundary voxels, physical mm. Both empty: not applicable.
    One empty: Dice/IoU=0, HD95 undefined; separately count as failure.
    """
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    npred, nref = int(pred.sum()), int(ref.sum())
    if not npred and not nref:
        return {'dice': None, 'iou': None, 'hd95_mm': None, 'status': 'both_empty'}
    if not npred or not nref:
        return {'dice': 0., 'iou': 0., 'hd95_mm': None,
                'status': 'missing_prediction' if nref else 'false_positive_only'}
    inter = int(np.count_nonzero(pred & ref))
    footprint = ndimage.generate_binary_structure(3, 1)
    ps = pred ^ ndimage.binary_erosion(pred, structure=footprint, border_value=0)
    rs = ref ^ ndimage.binary_erosion(ref, structure=footprint, border_value=0)
    p_to_r = ndimage.distance_transform_edt(~rs, sampling=spacing)[ps]
    r_to_p = ndimage.distance_transform_edt(~ps, sampling=spacing)[rs]
    return {'dice': 2 * inter / (npred + nref), 'iou': inter / (npred + nref - inter),
            'hd95_mm': float(max(np.percentile(p_to_r, 95), np.percentile(r_to_p, 95))),
            'status': 'ok'}
