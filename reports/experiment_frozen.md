# Fixed evaluation protocol — 2026-09-28

The user selected a single fixed patient split to prioritize efficiency. This
supersedes the initial five-fold study plan. The existing splits_final.json remains
unchanged for provenance; only entry 0 is used.

- Data: OAIZIB-CM, 507 patients/volumes.
- Training: 323 patients from fold 0 train IDs.
- Validation: 81 patients from fold 0 validation IDs.
- Held-out test: 103 patients from the original released test partition.
- Models: nnU-Net v2 2.8.1 standard 2D and 3D full-resolution configurations.
- Each model trained for 1000 epochs; 3D resumed after timeout. Both final
  checkpoints exist according to the completed training/validation jobs.
- Weights for test: fold_0/checkpoint_final.pth, not checkpoint_best.pth.
- No fold ensemble or cross-configuration ensemble. Use standard nnU-Net inference
  defaults, including its test-time mirroring. No extra mask postprocessing.
- Identical 103 test cases evaluated for both models; no test-based tuning.
- Primary metric: mean of the three cartilage-class mean per-volume Dice scores.
- Secondary metrics: class Dice mean/SD, IoU, HD95 median/IQR and failure counts.
  HD95 uses max directed 95th percentiles, 6-connected surfaces and millimeters.
- Empty masks use the already implemented evaluation policy; do not silently drop
  failed predictions. Metric computation uses original-space volumes.
- Qualitative validation cases: oaizib_137 (largest macro-Dice gain), oaizib_183
  (largest loss), oaizib_254 (lowest 3D macro-Dice). Selection is explicitly based
  on validation scores. These are illustrative, not representative random examples.
- Preserve test results even if they differ from the validation trend.

Completed validation results supplied by the user:
2D macro Dice 0.871460132296682; 3D macro Dice 0.8764586127129389.
No test scores have been provided or computed locally as of this protocol record.

Limitations: one training seed/split per configuration; no completed five-fold
cross-validation. Validation bootstrap estimates condition on the trained models
and do not measure training/split variation. Auto-configuration changes multiple
settings, so this compares pipelines rather than isolating dimensionality alone.
