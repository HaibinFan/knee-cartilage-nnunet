# Knee cartilage segmentation with 2D and 3D nnU-Net

BME6938 course project, Haibin Fan. This package accompanies the final report.
It compares single-model 2D and 3D full-resolution nnU-Net v2.8.1 using a fixed
patient split: **323 training / 81 validation / 103 test volumes**. Only fold 0
was trained. There are no ensemble results in this report package.

## Completed results

| Endpoint | 2D | 3D |
|---|---:|---:|
| Training macro Dice, 323 patients | 0.941728 | 0.886236 |
| Validation macro Dice, 81 patients | 0.871460 | 0.876459 |
| Test macro Dice, 103 patients | 0.876182 | 0.878309 |
| Typical epoch time, one NVIDIA L4 | ~80 s | ~108 s |
| Training job elapsed time, including validation/overhead | 22:41:36 | 32:08:00 across two jobs |

The paired test difference is +0.002127 Dice (95% patient-bootstrap CI
−0.000374 to +0.004679). This does not establish overall 3D superiority.
Time per epoch and total training-job elapsed time are **not inference latency**.
The 3D run was resumed after a 24-hour timeout and repeated work after its last
checkpoint. The old `reports/experiment_frozen.md` records the pre-test protocol;
its historical "test pending" statement is superseded by the completed results here.

## Reproduce reported summaries without training

Use Python 3.11. Install `requirements.txt`; GPU training is not required for
these CSV analyses. The actual experiment used PyTorch 2.8.0+cu128, CUDA 12.8
and nnU-Net 2.8.1. This package does not contain a complete historical pip freeze.

```bash
python -m pip install -r requirements.txt
python scripts/paired_analysis.py
```

This reads both `reports/test_paired/*/per_case_metrics.csv` files and reproduces
all reported paired means and percentile intervals (50,000 patient resamples,
seed 20260928). Classes stay paired within each patient. The same seeded draws
are used for each endpoint. `reports/test_paired/analysis.json` is the archived
analysis; `reports/paired_recomputed.json` is the new output. Intervals condition
on fitted models and do not measure variation across retraining runs.

Class proportions were recomputed from all 507 original masks:
77.60% femoral, 10.47% medial tibial, 11.93% lateral tibial **of cartilage voxels**.
All three labels are present in every case. These are pooled voxel percentages,
not percentages of mutually exclusive patient categories or physical volumes.

```bash
python scripts/count_cartilage.py --archives data/downloads
```

This uses the released `labelsTr.zip` and `labelsTs.zip`, verifies their SHA-256
hashes against `docs/source_manifest.json`, and writes a new audit under
`reports/composition_recomputed`. Published results are retained in
`reports/cartilage_counts.csv` and `reports/cartilage_composition.json`.
The stored five-fold split file is provenance; only its first entry is used.

## Data and preprocessing

Source: https://huggingface.co/datasets/YongchengYAO/OAIZIB-CM
Pinned revision and hashes are in `scripts/download.py` and `docs/source_manifest.json`.
Original cartilage labels 2, 4, 5 become 1, 2, 3; bone and other background labels
become 0. MRI is the only network input. Masks are supervised targets, never
prediction inputs. Each patient has one 3D image and one aligned 3D label mask.

```bash
python scripts/download.py
python scripts/metadata.py --source data/source
python scripts/prepare.py --source data/source
```

Downloading the full release requires about 12 GB plus extracted data and
preprocessed storage. Run downloads and CPU work on appropriate resources.
The preparation script validates inventory, geometry, finite values, image
uniqueness, and label codes before writing `Dataset601_KneeCartilage`.
Metadata scripts generate patient-disjoint partitions; preserve the supplied
`reports/splits_final.json` when reproducing this exact experiment. Verify that
the generated split matches it before training.

## HiPerGator training and prediction

1. Create a dedicated Python 3.11 environment. Install the CUDA-compatible
   PyTorch build, then `pip install -r requirements-hpg.txt` and `pip check`.
2. Copy `slurm/site.env.example` to `slurm/site.env`, set your project path,
   environment path, account and QOS, then source both environment scripts.
3. Submit CPU preprocessing; wait for completion before GPU training.

```bash
source slurm/site.env
source slurm/env.sh
sbatch --account="$HPG_ACCOUNT" --qos="$HPG_QOS" slurm/preprocess.sbatch
# After successful preprocessing:
sbatch --account="$HPG_ACCOUNT" --qos="$HPG_QOS" --partition=hpg-turin --gres=gpu:l4:1 slurm/train.sbatch 2d 0
sbatch --account="$HPG_ACCOUNT" --qos="$HPG_QOS" --partition=hpg-turin --gres=gpu:l4:1 slurm/train.sbatch 3d_fullres 0
```

These are the original cluster resource settings; confirm current allocation
availability. Both models use 1,000 epochs and 250 optimizer updates per epoch.
For a timed-out job, resubmit the same command to resume `checkpoint_latest.pth`;
never run duplicate jobs for the same model/fold. No additional folds are needed
for the report's single-split study. The Slurm scripts preserve their original
support for other folds, which were not used here.

Training exports complete validation predictions and runs `evaluate_fold.py`.
After freezing the protocol in `reports/experiment_frozen.md`, submit test jobs:

```bash
sbatch --account="$HPG_ACCOUNT" --qos="$HPG_QOS" --partition=hpg-turin --gres=gpu:l4:1 slurm/predict.sbatch 2d
sbatch --account="$HPG_ACCOUNT" --qos="$HPG_QOS" --partition=hpg-turin --gres=gpu:l4:1 slurm/predict.sbatch 3d_fullres
```

Both use `checkpoint_final.pth` and fold 0, with default mirroring and no extra
mask postprocessing. Test predictions are in `predictions/test_fold0/CONFIG`,
metrics in `reports/test_fold0/CONFIG`. Prediction-only command wall time is
written to `reports/inference-time-CONFIG.txt`; retain these files separately
from Slurm's combined prediction/evaluation time. Original prediction timers
were not available when this report was assembled.

## Sampling and metrics

The standard v2.8.1 loader samples cases and depth-one patches for 2D.
Ordinary patches use random valid crop coordinates, including slice position.
Foreground-forced patches choose an eligible foreground class and one stored
voxel, then center a crop around it. The oversampling parameter is 0.33;
realized per-batch proportions depend on rounding (3D batch size 2 gives one
foreground-forced sample). Inference visits **all** slices without a reference
mask. No manual or fixed representative-slice selection was used for training.
The fixed-slice ablation proposed by the instructor is future work, not a result.

Metrics compare full 3D predictions to references in original image space:
per-class Dice and IoU; HD95 in mm, defined as the maximum of the two directed
95th-percentile distances between 6-connected boundary voxel centers. Both-empty
pairs are excluded and counted. One-empty pairs get Dice/IoU 0 and undefined
HD95, with failures reported. Macro Dice gives each cartilage class equal weight.

## Regenerate figures

`figures/` includes all report figures and the original recorded curve panels.
`make_report_figures.py` assembles the training panels and draws the flowchart;
it does not fabricate or reconstruct unrecorded learning curves.

```bash
python scripts/make_report_figures.py
python scripts/make_case358_figure.py \
  --image nnUNet_raw/Dataset601_KneeCartilage/imagesTr/oaizib_358_0000.nii.gz \
  --reference nnUNet_raw/Dataset601_KneeCartilage/labelsTr/oaizib_358.nii.gz \
  --prediction-2d nnUNet_results/Dataset601_KneeCartilage/nnUNetTrainer__nnUNetPlans__2d/fold_0/validation/oaizib_358.nii.gz \
  --prediction-3d nnUNet_results/Dataset601_KneeCartilage/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/validation/oaizib_358.nii.gz \
  --output figures
```

The case-specific figure script checks matching geometry, selects the sagittal
slice with maximum reference lateral-cartilage area (zero-based slice 91), and
uses common MRI windowing and crop. This display rule is separate from training
sampling. Images and prediction files are not included; obtain them from the
original experiment or reproduce the models. General overlays are also supported
by `scripts/overlay.py`.

## Supplementary training-set Dice

Training Dice is computed from complete original-space predictions for the **323
fold 0 training cases only**, using the same final checkpoint and default mirroring
as test inference. The 81 validation cases in imagesTr are excluded by split IDs.
This is resubstitution performance, not validation/test performance. It is useful
for describing fit and train–test gaps, but must not be used as evidence of
external generalization. No retraining is required.

After sourcing the project environment, submit one job per configuration:

```bash
sbatch --account="$HPG_ACCOUNT" --qos="$HPG_QOS" --partition=hpg-turin --gres=gpu:l4:1 slurm/training_dice.sbatch 2d
sbatch --account="$HPG_ACCOUNT" --qos="$HPG_QOS" --partition=hpg-turin --gres=gpu:l4:1 slurm/training_dice.sbatch 3d_fullres
```

Outputs are `reports/train_fold0_final/CONFIG/summary.json` and
`per_case_dice.csv`; predictions are in `predictions/train_fold0_final/CONFIG`.
The script also records the checkpoint hash, exact case IDs and separate
prediction-command/evaluation wall times. Dice uses the same formula, empty-mask
policy and geometry checks as the test evaluator. HD95 is omitted in this
supplement to reduce CPU cost. Training-set evaluation completed successfully: job 53893745 (2D, 19:17) and
53893747 (3D, 1:56:50). These elapsed times include prediction and Dice evaluation,
not retraining. User-supplied summaries are in `reports/train_fold0_final`;
`import_source.json` records their provenance. Per-case training CSVs and checkpoint
hashes have not been imported. `reports/train_test_comparison.csv` contains the
summary-level comparison (regenerate with `python scripts/summarize_train_test.py`).
Macro train-minus-test gaps are 6.555 percentage points
for 2D and 0.793 for 3D. The larger 2D gap is consistent with stronger training-set
fit; it does not establish 3D superiority or isolate the cause of generalization
differences. The existing paired test comparison remains unchanged.

## Repository and sources

Project repository: https://github.com/HaibinFan/knee-cartilage-nnunet

Raw MRI archives and model checkpoints are not included; follow the data and
training instructions above to reproduce the analysis.

- Ambellan et al. Medical Image Analysis 52 (2019), 109–118. doi:10.1016/j.media.2018.11.009.
- Yao et al. Medical Image Analysis 91 (2024), 103035. doi:10.1016/j.media.2023.103035.
- Isensee et al. Nature Methods 18 (2021), 203–211. doi:10.1038/s41592-020-01008-z.
- nnU-Net v2.8.1: https://github.com/MIC-DKFZ/nnUNet/tree/v2.8.1

Dataset terms: CC BY-NC 4.0; consult the source release and cite the dataset and
associated publications. Upstream tools retain their own licenses. Generated
MRI figures derive from the cited OAIZIB-CM data. ChatGPT/Codex assisted with
code, analysis and writing; the report includes the required disclosure.
