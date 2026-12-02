"""Draw reference and optional prediction contours without resampling the masks."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import nibabel as nib
import numpy as np
from common import CLASSES, check_geometry, integer_labels, remap

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--prediction', type=Path)
    p.add_argument('--original-labels', action='store_true')
    p.add_argument('--axis', type=int, choices=[0, 1, 2], default=0)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    img, ref = nib.load(a.image), nib.load(a.reference)
    check_geometry(img, ref)
    # Canonical reorientation affects visualization only, not training data.
    img, ref = nib.as_closest_canonical(img), nib.as_closest_canonical(ref)
    image = img.get_fdata(dtype=np.float32)
    raw = ref.get_fdata(dtype=np.float32)
    target = remap(raw) if a.original_labels else integer_labels(raw, range(4))
    pred = None
    if a.prediction:
        original_pred = nib.load(a.prediction)
        check_geometry(nib.load(a.reference), original_pred)
        pred = integer_labels(nib.as_closest_canonical(original_pred).get_fdata(dtype=np.float32), range(4))
    counts = (target > 0).sum(axis=tuple(i for i in range(3) if i != a.axis))
    positive = np.flatnonzero(counts)
    if not len(positive):
        raise ValueError('No cartilage to visualize')
    slices = np.unique(np.quantile(positive, [0.25, 0.5, 0.75]).astype(int))
    ncols = 3 if pred is not None else 2
    fig, axes = plt.subplots(len(slices), ncols, figsize=(4 * ncols, 4 * len(slices)), squeeze=False)
    lo, hi = np.percentile(image, [1, 99])
    colors = ['#ff6b6b', '#38d9a9', '#ffd43b']
    remaining = [i for i in range(3) if i != a.axis]
    spacing = img.header.get_zooms()
    for row, index in enumerate(slices):
        for col in range(ncols):
            ax = axes[row, col]
            ax.imshow(np.take(image, index, axis=a.axis).T, cmap='gray', origin='lower', vmin=lo, vmax=hi,
                      aspect=spacing[remaining[1]] / spacing[remaining[0]])
            if col:
                mask = target if col == 1 else pred
                for k, color in zip(CLASSES, colors):
                    plane = np.take(mask == k, index, axis=a.axis).T
                    if plane.any() and not plane.all():
                        ax.contour(plane, levels=[0.5], colors=[color], linewidths=0.8)
            ax.set_title(f'{["MRI", "Reference", "Prediction"][col]} — slice {index}')
            ax.axis('off')
    fig.legend([Line2D([0], [0], color=c) for c in colors], list(CLASSES.values()), loc='lower center', ncol=3)
    fig.suptitle(a.image.name.replace('_0000.nii.gz', ''))
    fig.tight_layout(rect=[0, .05, 1, .97])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, dpi=150); plt.close(fig)

if __name__ == '__main__':
    main()
