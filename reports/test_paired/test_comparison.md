# Independent test results: fixed single split

323 training / 81 validation / 103 test patients. Both final fold 0 models trained for 1000 epochs. No five-fold ensemble.

| Tissue | Mean Dice 2D | Mean Dice 3D | Difference (3D−2D) | Paired bootstrap 95% CI | Cases improved |
|---|---:|---:|---:|---|---:|
| macro | 0.8762 | 0.8783 | +0.0021 | [-0.0004, +0.0047] | 57/103 |
| femoral_cartilage | 0.9002 | 0.8968 | -0.0034 | [-0.0060, -0.0007] | 41/103 |
| medial_tibial_cartilage | 0.8538 | 0.8621 | +0.0083 | [+0.0040, +0.0127] | 65/103 |
| lateral_tibial_cartilage | 0.8746 | 0.8761 | +0.0015 | [-0.0020, +0.0050] | 57/103 |

Patient-paired percentile bootstrap: 50,000 resamples, seed 20260928. Tissue intervals are exploratory and unadjusted for multiple comparisons. Intervals condition on this fixed split and trained model pair, not variation across retraining. The primary macro-Dice interval crosses zero; the data do not establish a clear overall superiority of 3D.

All 103 official test IDs matched; no overlap with the supplied validation CSV; 309 unique case/tissue rows per model, all finite and status ok. Source: user-supplied 2d_test.zip and 3d_test.zip.

Test data are for final evaluation, not further model tuning.
