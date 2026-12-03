# Preprocessing audit

Sentinel provenance: **UNVERIFIED**. The raw values and affected identifiers are in `sentinel_affected_rows.csv`.

The legacy full-series method produced 28 imputed values; 1 use a donor from another chronological partition, and 0 otherwise-valid windows contain one of those values. The split-aware reconstruction has 4853 windows versus 4853 with full-series interpolation. It fills a <=3-month gap only when both donor observations and all gap positions are in the same split.

`station_mapping.csv` records the hard-coded Saidapet rule. It is traceable but not independently validated. `data_quality_audit.csv` records per-station date gaps, duplicate months, parse failures, invalid negatives, and coordinate multiplicity; monthly sampling must not be inferred from a median alone.
