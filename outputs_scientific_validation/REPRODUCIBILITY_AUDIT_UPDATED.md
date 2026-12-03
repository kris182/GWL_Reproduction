# Updated reproducibility audit

## Verdict

**PRESENT BUT NOT FULLY VALIDATED: output labels below are conditional on `output_validation.json`, while original paper reproduction remains unverified.**

| Claim area | Updated status | New evidence | Remaining limitation |
|---|---|---|---|
| Raw sentinel count and affected rows | PRESENT AND EVIDENCED | `data_quality_audit.json`, `sentinel_affected_rows.csv` | Official 999.0 provenance remains unverified. |
| Interpolation boundary safety | PRESENT AND EVIDENCED | `interpolation_boundary_audit.csv`, split-aware windows | This is a new split-aware preprocessing experiment, not a direct original-pipeline reproduction. |
| Risk/decision logic | PRESENT BUT NOT FULLY VALIDATED | `risk_threshold_validation.json`, risk files and unit tests | Direction and original decision rule remain unresolved/reconstructed; tuning thresholds are descriptive. |
| Conformal uncertainty | PRESENT BUT NOT FULLY VALIDATED | uncertainty and independent calibration-score files | Temporal exchangeability and custom width-score ECE remain limitations. |
| OOD association | PRESENT AND EVIDENCED | correctly named Welch and MWU analyses | Association is not causation. |
| All-backend outputs/figures | PRESENT AND EVIDENCED | per-backend CSVs, metrics, SHAP ranks, figures | Original booster XGB/LGBM configuration remains degenerate; subsampled setting is a follow-up. |
| Sentinel impact | PRESENT AND EVIDENCED | controlled common-window ablation | Quantifies unsafe numeric treatment of 999.0 in this rebuild, not the paper's claimed magnitude. |
| Persistence comparison | PRESENT AND EVIDENCED | same-window comparison | Exploratory follow-up; no test-set model selection performed. |

The project is suitable only for an honest presentation as a rebuilt, split-aware validation package. Highest-priority unresolved work is authoritative confirmation of the groundwater-depth field convention and recovery of original paper-run provenance.
