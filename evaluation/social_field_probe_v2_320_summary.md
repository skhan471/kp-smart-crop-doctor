# Field Calibration Probe Summary

- **Source CSV:** `evaluation\social_field_probe_v2_320_results.csv`
- **Total Images Evaluated:** `21`
- **Overall Quality Rejection Rate:** `0.0` (0/21)
- **Overall OOD Flagged Rate:** `0.5714` (12/21)
- **Late Blight Escalation Rate:** `0.2381`
- **Differential Diagnosis Trigger Rate:** `0.0952`
- **In-Domain OOD False-Rejection Rate:** `None`
- **Out-of-Domain OOD True-Rejection Rate:** `0.625`

## Per-Cohort Telemetry Distributions

| Cohort | Images | Quality Reject Rate | OOD Flag Rate | Blur p50 | CosDist p50 / p95 | Top1 Prob p50 |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| `non_leaf_negative` | 1 | 0.0 | 1.0 | 165.51 | 0.6434 / 0.6434 | 0.6905 |
| `unlabeled_field_audit` | 5 | 0.0 | 0.4 | 703.59 | 0.4614 / 0.5491 | 0.8667 |
| `unsupported_crop` | 15 | 0.0 | 0.6 | 457.28 | 0.5277 / 0.6142 | 0.8703 |

## Diagnostic Risk-Coverage Sweep (No Production Threshold Changes)

| Cutoff Type | Threshold | Coverage (In-Domain) | Selective Accuracy | OOD True-Rejection Rate |
| :--- | ---: | ---: | ---: | ---: |
| `max_cos_dist` | 0.35 | None | None | 0.875 |
| `max_cos_dist` | 0.4 | None | None | 0.875 |
| `max_cos_dist` | 0.45 | None | None | 0.6875 |
| `max_cos_dist` | 0.5 | None | None | 0.625 |
| `max_cos_dist` | 0.52 | None | None | 0.5625 |
| `max_cos_dist` | 0.55 | None | None | 0.3125 |
| `max_cos_dist` | 0.6 | None | None | 0.1875 |
| `max_cos_dist` | 0.7 | None | None | 0.0 |
| `min_top1_prob` | 0.5 | None | None | 0.0625 |
| `min_top1_prob` | 0.6 | None | None | 0.125 |
| `min_top1_prob` | 0.7 | None | None | 0.1875 |
| `min_top1_prob` | 0.8 | None | None | 0.4375 |
| `min_top1_prob` | 0.9 | None | None | 0.625 |
