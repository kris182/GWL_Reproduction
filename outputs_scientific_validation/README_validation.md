# Scientific validation evidence package

Run `python scientific_validation.py` from this directory using the project's existing virtual environment. This package is isolated from legacy output folders. It uses deterministic model seeds, raw CSV hashes in `run_manifest.json`, split-aware interpolation, and a new run identity. Estimators are fit on train only; tuning predictions set descriptive OOD/risk thresholds before the frozen test evaluation. This is not an exact reproduction of the submitted paper. `output_validation.json` is a post-generation readability/non-emptiness check.
