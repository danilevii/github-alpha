# Data dictionary

The Phase 1 modeling panel has one row per company earnings event. All timestamps are UTC.

| Field | Definition |
|---|---|
| `announcement_timestamp` | Synthetic filing acceptance/event timestamp in demo mode |
| `prediction_cutoff_timestamp` | Last instant at which predictors may be observed |
| `feature_window_start`, `feature_window_end` | Inclusive 90-day source window boundaries |
| `revenue_growth_yoy` | Revenue divided by revenue four fiscal quarters earlier, minus one |
| `revenue_growth_acceleration` | Current YoY growth minus prior-quarter YoY growth |
| `announcement_car_3d` | Three-day company return less benchmark return |
| `commit_growth_90d` | Log difference versus the corresponding prior-year window |
| `unique_contributor_growth_90d` | Contributor log difference versus prior year |
| `release_count_90d` | Releases observed before the event cutoff |
| `npm_download_growth_90d` | Package-download log difference versus prior year; nullable |
| `is_synthetic` | True when the row derives from credential-free contract fixtures |

Raw fixture paths are retained on normalized SEC, GitHub, and npm records. Missing source data is
nullable and is not interpreted as zero.

