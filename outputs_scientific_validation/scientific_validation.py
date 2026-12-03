"""Isolated scientific validation for the reconstructed GWL project.

This script never modifies the legacy scripts or output folders.  It rebuilds
the dataset from the two raw CSVs, saves a split-aware preprocessing audit,
and writes a self-contained evidence package beside this file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import traceback
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import shap
import sklearn
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb


SEED = 42
ALPHA = 0.05
N_STEPS = 12
MIN_OBS = 100
MAX_GAP = 3
GWL = "Groundwater Level Quarterly Manual (meter)"
BACKENDS = ("RandomForest", "XGBoost", "LightGBM")
PARAMS = {
    "RandomForest": dict(max_depth=None, min_samples_leaf=1, max_features="sqrt"),
    "XGBoost": dict(max_depth=5, learning_rate=0.1, n_estimators=200),
    "LightGBM": dict(max_depth=-1, learning_rate=0.05, n_estimators=100),
}
SEEDS = {"RandomForest": [42], "XGBoost": [42, 43, 44, 45, 46], "LightGBM": [42, 43, 44, 45, 46]}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump_json(out: Path, obj: dict) -> None:
    out.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "RMSE": float(math.sqrt(mean_squared_error(y, p))),
        "MAE": float(mean_absolute_error(y, p)),
        "R2": float(r2_score(y, p)),
        "n": int(len(y)),
    }


def partition_labels(n: int) -> np.ndarray:
    ntr, nva = int(n * .70), int(n * .15)
    labels = np.array(["train"] * ntr + ["val"] * nva + ["test"] * (n - ntr - nva), dtype=object)
    vi = np.flatnonzero(labels == "val")
    labels[vi[:int(math.ceil(len(vi) / 2))]] = "tune"
    labels[vi[int(math.ceil(len(vi) / 2)):]] = "cal"
    return labels


def bounded_interpolate(values: np.ndarray, labels: np.ndarray, split_aware: bool) -> tuple[np.ndarray, list[dict]]:
    """Linearly fill only <=MAX_GAP interior runs and retain every donor pair."""
    out = values.astype(float).copy()
    records: list[dict] = []
    missing = np.isnan(values)
    i = 0
    while i < len(values):
        if not missing[i]:
            i += 1
            continue
        start = i
        while i < len(values) and missing[i]:
            i += 1
        end = i  # exclusive
        left, right = start - 1, end
        eligible = (end - start <= MAX_GAP and left >= 0 and right < len(values)
                    and not missing[left] and not missing[right])
        if split_aware and eligible:
            eligible = all(labels[j] == labels[start] for j in range(left, right + 1))
        if not eligible:
            continue
        for pos in range(start, end):
            frac = (pos - left) / (right - left)
            out[pos] = values[left] + frac * (values[right] - values[left])
            records.append({
                "imputed_index": int(pos), "left_source_index": int(left), "right_source_index": int(right),
                "gap_length": int(end - start), "split": str(labels[pos]),
                "left_split": str(labels[left]), "right_split": str(labels[right]),
                "uses_later_observation": True,
                "crosses_split_boundary": bool(labels[left] != labels[pos] or labels[right] != labels[pos]),
                "split_aware": bool(split_aware),
            })
    return out, records


def make_features(series: dict, mode: str) -> tuple[pd.DataFrame, np.ndarray, list[dict]]:
    """Build the paper's 12-month features. mode is 'full' or 'split_aware'."""
    stations = sorted(series)
    station_idx = {s: i for i, s in enumerate(stations)}
    rows, feats, audit_rows = [], [], []
    for sid in stations:
        item = series[sid]
        idx, raw, labels = item["idx"], item["raw"], item["labels"]
        values, imps = bounded_interpolate(raw, labels, split_aware=(mode == "split_aware"))
        item[mode] = values
        item[f"{mode}_imputations"] = imps
        cross_by_idx = {x["imputed_index"]: x["crosses_split_boundary"] for x in imps}
        for x in imps:
            x.update({
                "sid": sid,
                "imputed_date": str(idx[x["imputed_index"]]),
                "left_source_date": str(idx[x["left_source_index"]]),
                "right_source_date": str(idx[x["right_source_index"]]),
            })
            audit_rows.append(x)
        delta = np.r_[0., np.diff(values)]
        months = np.array([p.month for p in idx])
        observed_target = ~np.isnan(raw)
        for t in range(N_STEPS, len(idx)):
            inp = slice(t - N_STEPS, t)
            if np.isnan(values[inp]).any() or np.isnan(values[t]) or not observed_target[t]:
                continue
            if len(set(labels[t - N_STEPS:t + 1])) != 1:
                continue
            f = []
            for k in range(t - N_STEPS, t):
                f += [values[k], delta[k], math.sin(2 * math.pi * months[k] / 12),
                      math.cos(2 * math.pi * months[k] / 12), float(months[k] in (10, 11, 12))]
            onehot = [0.] * len(stations)
            onehot[station_idx[sid]] = 1.
            rows.append({
                "sid": sid, "date": idx[t].to_timestamp(), "split": labels[t], "y": values[t],
                "cross_boundary_imputation_input": any(cross_by_idx.get(k, False) for k in range(t - N_STEPS, t)),
            })
            feats.append(f + onehot)
    w = pd.DataFrame(rows)
    return w, np.asarray(feats, dtype=float), audit_rows


def build_dataset(raw_a: Path, raw_b: Path, treatment: str) -> tuple[dict, pd.DataFrame, np.ndarray, pd.DataFrame, list[dict], pd.DataFrame]:
    """Return series and both full/split-aware window representations.

    treatment='correct' converts only exact 999.0 to missing.  'untreated'
    keeps it as a numerical value solely in the isolated sentinel ablation.
    """
    a, b = pd.read_csv(raw_a, low_memory=False), pd.read_csv(raw_b, low_memory=False)
    a["source_file"], b["source_file"] = raw_a.name, raw_b.name
    d = pd.concat([a, b], ignore_index=True)
    c = d[d["District"].eq("Chennai")].copy()
    c["parsed_time"] = pd.to_datetime(c["Data Acquisition Time"], format="%d-%m-%Y %H:%M", errors="coerce")
    c["sid"] = c["Station"].astype(str)
    saidapet = c["Station"].eq("Saidapet")
    c.loc[saidapet & (c["Latitude"] > 13.02), "sid"] = "Saidapet_2"
    c.loc[saidapet & (c["Latitude"] <= 13.02), "sid"] = "Saidapet_1"
    counts_pre = c.groupby("sid").size()
    kept = counts_pre[counts_pre >= MIN_OBS].index.tolist()
    c["retained_station"] = c["sid"].isin(kept)
    affected = c.loc[c[GWL].eq(999.0), ["source_file", "Station", "sid", "Latitude", "Longitude", "Data Acquisition Time", "parsed_time", GWL, "retained_station"]].copy()
    if treatment == "correct":
        c.loc[c[GWL].eq(999.0), GWL] = np.nan
    kept_c = c[c["retained_station"]].copy()
    kept_c["ym"] = kept_c["parsed_time"].dt.to_period("M")
    monthly = kept_c.groupby(["sid", "ym"], as_index=False)[GWL].mean()
    series: dict = {}
    for sid, s in monthly.groupby("sid"):
        idx = pd.period_range(s["ym"].min(), s["ym"].max(), freq="M")
        raw = s.set_index("ym")[GWL].reindex(idx).to_numpy(dtype=float)
        series[sid] = {"idx": idx, "raw": raw, "labels": partition_labels(len(idx))}
    w_full, x_full, imp_rows = make_features(series, "full")
    w_safe, x_safe, _ = make_features(series, "split_aware")
    # Station-level raw quality summaries and all actual date gaps.
    qrows = []
    for sid, s in c.groupby("sid"):
        times = s["parsed_time"].dropna().sort_values()
        gaps = times.diff().dt.days.dropna()
        qrows.append({
            "sid": sid, "retained": sid in kept, "raw_records": int(len(s)), "unique_months": int(s["parsed_time"].dt.to_period("M").nunique()),
            "duplicate_station_month_records": int(s.assign(_ym=s["parsed_time"].dt.to_period("M")).duplicated(["sid", "_ym"]).sum()),
            "sentinel_999": int((s[GWL] == 999.).sum()), "raw_missing": int(s[GWL].isna().sum()),
            "negative_values": int((s[GWL] < 0).sum()), "date_parse_failures": int(s["parsed_time"].isna().sum()),
            "min_gap_days": None if gaps.empty else float(gaps.min()), "median_gap_days": None if gaps.empty else float(gaps.median()),
            "max_gap_days": None if gaps.empty else float(gaps.max()), "gap_count_not_28_to_31_days": int((~gaps.between(28, 31)).sum()),
            "latitude_values": int(s["Latitude"].nunique()), "longitude_values": int(s["Longitude"].nunique()),
        })
    quality = pd.DataFrame(qrows).sort_values("sid")
    return series, w_full, x_full, w_safe, x_safe, affected, quality, c, imp_rows


class Ensemble:
    def __init__(self, name: str, subsample: bool):
        self.name, self.subsample = name, subsample
        self.models = []

    def make(self, seed: int):
        p = PARAMS[self.name]
        if self.name == "RandomForest":
            return RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=1, **p)
        if self.name == "XGBoost":
            extra = dict(subsample=.8, colsample_bytree=.8) if self.subsample else {}
            return xgb.XGBRegressor(random_state=seed, n_jobs=1, verbosity=0, **extra, **p)
        extra = dict(subsample=.8, subsample_freq=1, colsample_bytree=.8) if self.subsample else {}
        return lgb.LGBMRegressor(random_state=seed, n_jobs=1, verbose=-1, min_child_samples=5, **extra, **p)

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.models = [self.make(seed).fit(x, y) for seed in SEEDS[self.name]]
        return self

    def member_predictions(self, x: np.ndarray) -> np.ndarray:
        if self.name == "RandomForest":
            return np.asarray([tree.predict(x) for tree in self.models[0].estimators_])
        return np.asarray([model.predict(x) for model in self.models])

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        members = self.member_predictions(x)
        return members.mean(axis=0), members.std(axis=0, ddof=1)


def ece_width_score(conf: np.ndarray, inside: np.ndarray, bins: int = 10) -> float:
    groups = np.minimum((np.clip(conf, 0, 1) * bins).astype(int), bins - 1)
    return float(sum((groups == i).mean() * abs(inside[groups == i].mean() - conf[groups == i].mean())
                     for i in range(bins) if (groups == i).any()))


def evaluate(name: str, ens: Ensemble, w: pd.DataFrame, x: np.ndarray, run_name: str) -> tuple[dict, pd.DataFrame, dict]:
    masks = {s: (w["split"].to_numpy() == s) for s in ("train", "tune", "cal", "test")}
    y = w["y"].to_numpy()
    xtr, ytr = x[masks["train"]], y[masks["train"]]
    xtu, ytu = x[masks["tune"]], y[masks["tune"]]
    xca, yca = x[masks["cal"]], y[masks["cal"]]
    xte, yte = x[masks["test"]], y[masks["test"]]
    # The tune partition must remain out-of-sample: it sets OOD/risk thresholds.
    # Hyperparameters are fixed in PARAMS, so there is no need to refit on tune.
    ens.fit(xtr, ytr)
    mtr, str_ = ens.predict(xtr); mtu, stu = ens.predict(xtu); mca, sca = ens.predict(xca); mte, ste = ens.predict(xte)
    iso = IsolationForest(n_estimators=100, random_state=SEED, n_jobs=1).fit(xtr)
    ood_thr = float(np.percentile(-iso.score_samples(xtu), 90))
    ood_score, ood = -iso.score_samples(xte), -iso.score_samples(xte) > ood_thr
    base = pd.DataFrame({
        "run": run_name, "backend": name, "sid": w.loc[masks["test"], "sid"].to_numpy(), "date": w.loc[masks["test"], "date"].to_numpy(),
        "y": yte, "yhat": mte, "residual": yte - mte, "abs_residual": np.abs(yte - mte), "sigma": ste,
        "ood_score": ood_score, "ood_flag": ood,
    })
    result = {"run": run_name, "backend": name, "parameters": PARAMS[name], "seeds": SEEDS[name], "subsampled": ens.subsample,
              "estimator_fit_partition": "train_only", "risk_threshold_partition": "tune_out_of_sample",
              "test_metrics": metrics(yte, mte), "uncertainty_status": "VALID"}
    extra = {"masks": masks, "mte": mte, "ste": ste, "yte": yte, "w": w, "x": x,
             "ood_threshold": ood_thr, "ood": ood, "ood_score": ood_score, "model": ens.models[0]}
    if name != "RandomForest" and float(np.max(sca)) < 1e-4:
        result["uncertainty_status"] = "DEGENERATE_SIGMA"
        result["reason"] = f"maximum calibration sigma={float(np.max(sca)):.3e}; seeded members are effectively identical"
        result["sigma"] = {"mean_train": float(str_.mean()), "mean_tune": float(stu.mean()), "mean_cal": float(sca.mean()), "mean_test": float(ste.mean())}
        for col in ("lo", "hi", "inside", "raw_confidence", "calibrated_width_score", "reliability_score", "risk", "risk_level", "decision", "decision_reason"):
            base[col] = np.nan if col not in ("risk_level", "decision", "decision_reason") else "INVALID_DEGENERATE_SIGMA"
        return result, base, extra
    eps = 1e-9
    tau = float(str_.mean())
    scores = np.abs(yca - mca) / np.maximum(sca, eps)
    k = min(int(math.ceil((len(scores) + 1) * (1 - ALPHA))), len(scores))
    qhat = float(np.sort(scores)[k - 1])
    lo, hi = mte - qhat * ste, mte + qhat * ste
    inside = (yte >= lo) & (yte <= hi)
    width = hi - lo
    wmax = float(2 * qhat * np.max(sca))
    cal_conf = 1 - np.minimum(1., width / max(wmax, eps))
    raw_conf = np.exp(-ste / max(tau, eps))
    def interval_score(yv, lv, uv):
        return (uv - lv) + (2 / ALPHA) * np.maximum(lv - yv, 0) + (2 / ALPHA) * np.maximum(yv - uv, 0)
    lca, uca = mca - qhat * sca, mca + qhat * sca
    eta = float(np.median(interval_score(yca, lca, uca)))
    is_te = interval_score(yte, lo, hi)
    rs = 1 / (1 + is_te / max(eta, eps))
    # Reconstructed risk rule, retained separately from the paper's unrecovered original rule.
    station_train = w.loc[masks["train"], ["sid", "y"]]
    q10 = station_train.groupby("sid")["y"].quantile(.10).to_dict()
    sids_tu, sids_te = w.loc[masks["tune"], "sid"].to_numpy(), w.loc[masks["test"], "sid"].to_numpy()
    def risk_components(mu, sig, ids, direction="larger_depth_depleted"):
        q = np.asarray([q10[s] for s in ids]); den = np.maximum(np.abs(q), .1)
        if direction == "larger_depth_depleted":
            dep = np.clip((mu - q) / den, 0, 1)
        else:
            dep = np.clip((q - mu) / den, 0, 1)
        wn = np.minimum(1., 2 * qhat * sig / max(wmax, eps))
        return ((wn + wn + dep) / 3, dep)  # 1-confidence == normalized width == wn
    rtu, ltu = risk_components(mtu, stu, sids_tu)
    rte, lte = risk_components(mte, ste, sids_te)
    tau_lo, tau_hi = np.percentile(rtu, [33, 66])
    l_thr = float(np.percentile(ltu, 75))
    rs_tu = 1 / (1 + interval_score(ytu, mtu - qhat*stu, mtu + qhat*stu) / max(eta, eps))
    rho = float(np.percentile(rs_tu, 33))
    levels = np.where(rte < tau_lo, "LOW", np.where(rte < tau_hi, "MODERATE", "HIGH"))
    decisions, reasons = decision_rule(rte, rs, lte, tau_lo, tau_hi, rho, l_thr)
    naive_lo, naive_hi = mte - 1.96 * ste, mte + 1.96 * ste
    ood_a, id_a = np.abs(yte-mte)[ood], np.abs(yte-mte)[~ood]
    welch = stats.ttest_ind(ood_a, id_a, equal_var=False)
    mwu = stats.mannwhitneyu(ood_a, id_a, alternative="greater")
    result.update({
        "conformal": {"alpha": ALPHA, "n_cal": int(len(scores)), "rank_k_one_based": int(k), "qhat": qhat,
                      "tau_mean_train_sigma": tau, "max_calibration_interval_width": wmax},
        "reliability": {"PICP": float(inside.mean()), "MPIW": float(width.mean()), "width_score_ECE": ece_width_score(cal_conf, inside),
                        "NRS": float(1 / (1 + is_te.mean() / max(eta, eps))), "eta_calibration_median_interval_score": eta,
                        "raw_confidence_definition": "exp(-sigma/tau)", "calibrated_score_definition": "1 - interval_width/max_calibration_width; NOT a calibrated probability"},
        "naive_ablation": {"PICP": float(((yte >= naive_lo) & (yte <= naive_hi)).mean()), "MPIW": float((naive_hi-naive_lo).mean()),
                            "width_gain_vs_naive_pct": float(100*((naive_hi-naive_lo).mean()-width.mean())/(naive_hi-naive_lo).mean())},
        "sigma": {"mean_train": float(str_.mean()), "mean_tune": float(stu.mean()), "mean_cal": float(sca.mean()), "mean_test": float(ste.mean()),
                  "positive_fraction_test": float((ste > 0).mean()), "finite_fraction_test": float(np.isfinite(ste).mean()),
                  "ks_tune_vs_test": {"statistic": float(stats.ks_2samp(stu, ste).statistic), "pvalue": float(stats.ks_2samp(stu, ste).pvalue)}},
        "risk": {"assumption": "larger groundwater depth means greater depletion; unverified from supplied project metadata", "tau_low": float(tau_lo), "tau_high": float(tau_hi), "rho": rho, "L_threshold": l_thr,
                 "distribution_pct": {x: float((levels == x).mean()*100) for x in ("LOW", "MODERATE", "HIGH")}},
        "ood": {"fit_partition": "train", "threshold_partition": "tune", "threshold": ood_thr, "n_ood": int(ood.sum()), "n_in_distribution": int((~ood).sum()),
                "ood_rate_pct": float(ood.mean()*100), "mae_ood": float(ood_a.mean()), "mae_in_distribution": float(id_a.mean()),
                "welch_t": {"null": "equal mean absolute residual", "statistic": float(welch.statistic), "pvalue": float(welch.pvalue)},
                "mann_whitney_u": {"null": "OOD residual distribution is not greater", "statistic": float(mwu.statistic), "pvalue": float(mwu.pvalue)}},
    })
    base["lo"], base["hi"], base["inside"] = lo, hi, inside
    base["raw_confidence"], base["calibrated_width_score"], base["reliability_score"] = raw_conf, cal_conf, rs
    base["risk"], base["risk_level"], base["depletion_component"] = rte, levels, lte
    base["decision"], base["decision_reason"] = decisions, reasons
    extra["calibration_scores"], extra["calibration_qhat"] = scores, qhat
    return result, base, extra


def decision_rule(risk, reliability, depletion, tau_lo, tau_hi, rho, lthr):
    decision = np.full(len(risk), "Cautious Monitoring", dtype=object)
    reason = np.full(len(risk), "MODERATE risk, or HIGH risk without the stated delay condition", dtype=object)
    low = risk < tau_lo
    high = risk >= tau_hi
    collect = high & (reliability < rho)
    delay = high & (reliability >= rho) & (depletion >= lthr)
    decision[low], reason[low] = "Continue Normal Pumping", "LOW risk"
    decision[collect], reason[collect] = "Collect More Data", "HIGH risk with reliability below rho"
    decision[delay], reason[delay] = "Delay Pumping Decision", "HIGH risk with adequate reliability and elevated depletion"
    return decision, reason


def risk_direction_sensitivity(primary: pd.DataFrame, result: dict, extra: dict) -> pd.DataFrame:
    """Sensitivity only: invert the existing q10 comparison; not a claim of correct hydrology."""
    if result["uncertainty_status"] != "VALID":
        return pd.DataFrame()
    # Derive inverse labels directly from saved normal-risk components without changing model predictions.
    q10 = extra["w"].loc[extra["masks"]["train"], ["sid", "y"]].groupby("sid")["y"].quantile(.10).to_dict()
    ids = primary["sid"].to_numpy(); mu = primary["yhat"].to_numpy(); q = np.asarray([q10[s] for s in ids])
    # same denominator and stored width contribution; only depletion direction changes.
    rev_l = np.clip((q - mu) / np.maximum(np.abs(q), .1), 0, 1)
    width_norm = np.minimum(1., 2*result["conformal"]["qhat"]*primary["sigma"].to_numpy()/result["conformal"]["max_calibration_interval_width"])
    rev_risk = (width_norm + width_norm + rev_l) / 3
    # Recompute the alternative convention's tune thresholds from the same fitted RF.
    masks, w, x, model = extra["masks"], extra["w"], extra["x"], extra["model"]
    members_tu = np.asarray([tree.predict(x[masks["tune"]]) for tree in model.estimators_])
    mtu, stu = members_tu.mean(axis=0), members_tu.std(axis=0, ddof=1)
    ids_tu = w.loc[masks["tune"], "sid"].to_numpy()
    q_tu = np.asarray([q10[s] for s in ids_tu])
    ltu_rev = np.clip((q_tu - mtu) / np.maximum(np.abs(q_tu), .1), 0, 1)
    wn_tu = np.minimum(1., 2*result["conformal"]["qhat"]*stu/result["conformal"]["max_calibration_interval_width"])
    rtu_rev = (wn_tu + wn_tu + ltu_rev) / 3
    lo, hi, lthr = np.percentile(rtu_rev, [33, 66])[0], np.percentile(rtu_rev, [33, 66])[1], float(np.percentile(ltu_rev, 75))
    rho = result["risk"]["rho"]  # reliability does not depend on the depth-direction convention.
    rev_levels = np.where(rev_risk < lo, "LOW", np.where(rev_risk < hi, "MODERATE", "HIGH"))
    rev_dec, rev_reason = decision_rule(rev_risk, primary["reliability_score"].to_numpy(), rev_l, lo, hi, rho, lthr)
    out = primary[["sid", "date", "risk", "risk_level", "decision"]].copy()
    out["direction"] = "inverse_existing_q10_comparison_sensitivity"
    out["depletion_component_inverse"] = rev_l
    out["risk_inverse"] = rev_risk
    out["risk_level_inverse"] = rev_levels
    out["decision_inverse"] = rev_dec
    out["decision_reason_inverse"] = rev_reason
    out["risk_label_changed"] = out["risk_level"] != out["risk_level_inverse"]
    out["decision_changed"] = out["decision"] != out["decision_inverse"]
    return out


def validate_output_package(out: Path) -> dict:
    """Check required evidence files after generation; never pre-assign audit labels."""
    groups = {
        "preprocessing": ["data_quality_audit.json", "data_quality_audit.csv", "station_mapping.csv", "interpolation_boundary_audit.csv", "preprocessing_audit.md"],
        "sentinel": ["sentinel_affected_rows.csv", "sentinel_ablation.json", "sentinel_ablation.csv", "sentinel_ablation.md"],
        "risk_and_decision": ["risk_thresholds.json", "risk_threshold_validation.json", "risk_unit_tests.txt", "risk_direction_sensitivity.csv", "decision_ablation.json", "decision_ablation.csv", "decision_ablation.md"],
        "uncertainty": ["uncertainty_validation.json", "uncertainty_validation.csv", "calibration_ablation.csv", "calibration_diagnostics.csv", "uncertainty_validation.md"],
        "ood": ["ood_validation.json", "ood_validation.md", "ood_per_sample.csv", "ood_error_comparison.csv"],
        "models": ["forecast_metrics.csv", "per_sample_original_booster_configuration_randomforest.csv", "per_sample_original_booster_configuration_xgboost.csv", "per_sample_original_booster_configuration_lightgbm.csv", "per_sample_subsampled_booster_sensitivity_randomforest.csv", "per_sample_subsampled_booster_sensitivity_xgboost.csv", "per_sample_subsampled_booster_sensitivity_lightgbm.csv"],
        "figures": ["forecasting_comparison.png", "risk_category_distribution.png", "decision_distribution.png", "uncertainty_distributions.png", "reliability_comparison.png", "calibration_diagnostics.png", "ood_diagnostics.png", "ood_error_comparison.png", "shap_rf.png", "shap_xgboost.png", "shap_lightgbm.png"],
        "comparison": ["persistence_comparison.json", "persistence_comparison.csv", "persistence_comparison.md"],
    }
    records = []
    for group, names in groups.items():
        for name in names:
            path, ok, detail = out / name, False, "missing"
            try:
                if not path.exists() or path.stat().st_size == 0:
                    raise ValueError("missing or empty")
                if path.suffix == ".json":
                    json.loads(path.read_text(encoding="utf-8"))
                elif path.suffix == ".csv":
                    if pd.read_csv(path).empty:
                        raise ValueError("CSV has no rows")
                elif path.suffix == ".png":
                    if np.asarray(plt.imread(path)).size == 0:
                        raise ValueError("image has no pixels")
                elif not path.read_text(encoding="utf-8").strip():
                    raise ValueError("text file is blank")
                ok, detail = True, "readable and non-empty"
            except Exception as exc:
                detail = str(exc)
            records.append({"group": group, "file": name, "passed": ok, "detail": detail})
    passed_groups = {g: all(r["passed"] for r in records if r["group"] == g) for g in groups}
    return {"check_type": "post-generation readability and non-emptiness check", "all_required_outputs_passed": bool(all(passed_groups.values())), "group_passed": passed_groups, "files": records}


def save_figures(out: Path, results: list[dict], primary: pd.DataFrame, primary_extra: dict, shap_rows: dict) -> None:
    valid = [r for r in results if r["uncertainty_status"] == "VALID" and r["run"] == "subsampled_booster_sensitivity"]
    # Forecast comparison.
    names = [r["backend"] for r in valid]
    vals = [[r["test_metrics"][m] for r in valid] for m in ("RMSE", "MAE", "R2")]
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = np.arange(len(names)); width = .24
    for i, (label, arr) in enumerate(zip(("RMSE (m)", "MAE (m)", "R2"), vals)):
        ax.bar(x+(i-1)*width, arr, width, label=label)
    ax.set_xticks(x, names); ax.set_title("Rebuilt subsampled-booster sensitivity run"); ax.legend(); fig.tight_layout(); fig.savefig(out/"forecasting_comparison.png", dpi=180); plt.close(fig)
    # Categorical risk / decisions.
    for col, fname, title in [("risk_level", "risk_category_distribution.png", "RF risk-category distribution"), ("decision", "decision_distribution.png", "RF decision distribution")]:
        counts = primary[col].value_counts().sort_index(); fig, ax = plt.subplots(figsize=(7,4)); ax.bar(counts.index, counts.values); ax.set_ylabel("test samples"); ax.set_title(title); ax.tick_params(axis="x", rotation=20); fig.tight_layout(); fig.savefig(out/fname, dpi=180); plt.close(fig)
    # Reliability comparison and uncertainty distributions.
    fig, ax = plt.subplots(figsize=(7,4))
    for r in valid:
        d = primary if r["backend"] == "RandomForest" else pd.read_csv(out/f"per_sample_subsampled_booster_sensitivity_{r['backend'].lower()}.csv")
        ax.hist(d["sigma"], bins=30, alpha=.45, label=r["backend"])
    ax.set_title("Test ensemble-spread distributions"); ax.set_xlabel("sigma (m)"); ax.legend(); fig.tight_layout(); fig.savefig(out/"uncertainty_distributions.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4))
    for r in valid:
        d = primary if r["backend"] == "RandomForest" else pd.read_csv(out/f"per_sample_subsampled_booster_sensitivity_{r['backend'].lower()}.csv")
        z = d.dropna(subset=["calibrated_width_score"]); bins = np.minimum((z["calibrated_width_score"]*10).astype(int),9)
        xs, ys = [], []
        for i in range(10):
            g = z[bins == i]
            if len(g): xs.append(g["calibrated_width_score"].mean()); ys.append(g["inside"].mean())
        ax.plot(xs, ys, "o-", label=r["backend"])
    ax.plot([0,1],[0,1],"k--",label="identity"); ax.set_xlabel("width-derived score (not probability)"); ax.set_ylabel("empirical interval inclusion"); ax.legend(); fig.tight_layout(); fig.savefig(out/"reliability_comparison.png", dpi=180); plt.close(fig)
    # OOD diagnostics and error comparison, RF primary.
    fig, ax = plt.subplots(figsize=(7,4)); ax.hist(primary.loc[~primary.ood_flag,"ood_score"], bins=30, alpha=.55, label="in-distribution"); ax.hist(primary.loc[primary.ood_flag,"ood_score"], bins=20, alpha=.65, label="OOD"); ax.axvline(primary.loc[primary.ood_flag,"ood_score"].min(), color="k", linestyle="--", label="lowest flagged score"); ax.legend(); ax.set_title("RF Isolation Forest scores"); fig.tight_layout(); fig.savefig(out/"ood_diagnostics.png",dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6,4)); groups=[primary.loc[~primary.ood_flag,"abs_residual"], primary.loc[primary.ood_flag,"abs_residual"]]; ax.boxplot(groups, labels=["in-distribution","OOD"]); ax.set_ylabel("absolute residual (m)"); ax.set_title("RF OOD-error association"); fig.tight_layout(); fig.savefig(out/"ood_error_comparison.png",dpi=180); plt.close(fig)
    # Independent calibration-set diagnostic: the normalized nonconformity scores
    # used to obtain qhat.  It is not a duplicate of the test inclusion plot.
    scores, qhat = np.sort(primary_extra["calibration_scores"]), primary_extra["calibration_qhat"]
    ecdf = np.arange(1, len(scores) + 1) / len(scores)
    fig, ax = plt.subplots(figsize=(7, 4)); ax.step(scores, ecdf, where="post", label="held-out calibration ECDF"); ax.axvline(qhat, color="crimson", linestyle="--", label=f"qhat = {qhat:.3f}"); ax.axhline(1 - ALPHA, color="black", linestyle=":", label=f"target = {1-ALPHA:.2f}"); ax.set_xlabel("normalized nonconformity |y-yhat| / sigma"); ax.set_ylabel("empirical CDF"); ax.set_title("RF split-conformal calibration diagnostic"); ax.legend(); fig.tight_layout(); fig.savefig(out/"calibration_diagnostics.png", dpi=180); plt.close(fig)
    for backend, ranking in shap_rows.items():
        fig, ax = plt.subplots(figsize=(7,4)); top=ranking.head(10).iloc[::-1]; ax.barh(top["feature"], top["mean_abs_shap"]); ax.set_title(f"{backend} SHAP, rebuilt subsampled run"); ax.set_xlabel("mean |SHAP|"); fig.tight_layout(); fig.savefig(out/f"shap_{'rf' if backend=='RandomForest' else backend.lower()}.png",dpi=180); plt.close(fig)


def main() -> None:
    here = Path(__file__).resolve().parent
    # Preserve a failure traceback from an earlier attempt without making it look
    # like the status of this run. A new failure still writes validation_error.txt.
    prior_error, archived_error = here / "validation_error.txt", here / "validation_error_prior_attempt.txt"
    if prior_error.exists() and not archived_error.exists():
        prior_error.replace(archived_error)
    root = here.parent
    raw_a = root / "gwl_manual_quarterly_tamil-nadu-sw-gw_tn_1950_1990.csv"
    raw_b = root / "gwl_manual_quarterly_tamil-nadu-sw-gw_tn_1991_2020 (1).csv"
    if not raw_a.exists() or not raw_b.exists():
        raise FileNotFoundError("Expected raw CSVs beside the legacy project scripts.")
    # Do not overwrite a prior execution in the validation directory: only this script's named outputs are refreshed.
    np.random.seed(SEED)
    manifest = {"run_identity": "rebuilt_split_aware_scientific_validation", "not_original_paper_run": True,
                "command": " ".join(sys.argv), "seed": SEED, "root": str(root),
                "inputs": {str(p): sha256(p) for p in (raw_a, raw_b, root/"reproduce_all_v2.py", root/"reproduce_fixed_params.py", here/"scientific_validation.py") if p.exists()},
                "versions": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__, "xgboost": xgb.__version__, "lightgbm": lgb.__version__, "shap": shap.__version__},
                "configuration": {"alpha": ALPHA, "window_months": N_STEPS, "min_station_observations": MIN_OBS, "max_interpolation_gap_months": MAX_GAP, "model_parameters": PARAMS, "seeds": SEEDS}}
    # Phase 1: quality, identity, source donors, and leakage report.
    series, w_full, x_full, w_safe, x_safe, affected, quality, c, imp_rows = build_dataset(raw_a, raw_b, "correct")
    affected.to_csv(here/"sentinel_affected_rows.csv", index=False)
    quality.to_csv(here/"data_quality_audit.csv", index=False)
    mapping = (c.groupby("sid").agg(original_station=("Station","first"), retained=("retained_station","first"), raw_record_count=("sid","size"), latitude_min=("Latitude","min"), latitude_max=("Latitude","max"), longitude_min=("Longitude","min"), longitude_max=("Longitude","max"), sentinel_999=(GWL,lambda x:int((x==999.).sum()))).reset_index())
    mapping["mapping_rule"] = np.where(mapping["original_station"].eq("Saidapet"), "Latitude > 13.02 -> Saidapet_2; <= 13.02 -> Saidapet_1 (hard-coded; not independently validated)", "identity=raw Station value")
    mapping.to_csv(here/"station_mapping.csv", index=False)
    imp = pd.DataFrame(imp_rows)
    # Windows whose input contains an imputation with a right-hand donor in a later partition.
    full_audit = imp.copy()
    full_audit.to_csv(here/"interpolation_boundary_audit.csv", index=False)
    cross_window = int(w_full["cross_boundary_imputation_input"].sum())
    data_quality = {
        "sentinel_counts": {"raw_file_a": int((pd.read_csv(raw_a, usecols=["District",GWL])[lambda d:d.District.eq("Chennai")][GWL] == 999.).sum()),
                            "raw_file_b": int((pd.read_csv(raw_b, usecols=["District",GWL])[lambda d:d.District.eq("Chennai")][GWL] == 999.).sum()),
                            "Chennai_total": int(len(affected)), "retained_stations": int(affected.retained_station.sum())},
        "sentinel_provenance": "UNVERIFIED: no authoritative WRIS/CGWB field dictionary or metadata defining 999.0 was present in the supplied project files.",
        "stations": {"raw_chennai_station_names": int(c.Station.nunique()), "canonical_after_saidapet_rule": int(c.sid.nunique()), "retained": int(mapping.retained.sum())},
        "windows": {"legacy_full_series_interpolation": int(len(w_full)), "split_aware_interpolation": int(len(w_safe)), "split_aware_counts": w_safe.split.value_counts().to_dict()},
        "interpolation": {"full_series_imputed_values": int(len(imp)), "full_series_cross_partition_donor_values": int(imp.crosses_split_boundary.sum()) if len(imp) else 0, "windows_with_cross_partition_imputation_input": cross_window,
                             "definition": "A cross-partition donor is a linear-interpolation donor whose partition differs from the imputed value's partition. Every linear interpolation also uses a later right-hand donor; this is retained in the CSV."},
        "sampling": {"station_rows_saved_in_data_quality_audit_csv": int(len(quality)), "stations_with_any_gap_outside_28_to_31_days": int((quality.gap_count_not_28_to_31_days > 0).sum())},
    }
    dump_json(here/"data_quality_audit.json", data_quality)
    (here/"preprocessing_audit.md").write_text(f"# Preprocessing audit\n\nSentinel provenance: **UNVERIFIED**. The raw values and affected identifiers are in `sentinel_affected_rows.csv`.\n\nThe legacy full-series method produced {len(imp)} imputed values; {int(imp.crosses_split_boundary.sum()) if len(imp) else 0} use a donor from another chronological partition, and {cross_window} otherwise-valid windows contain one of those values. The split-aware reconstruction has {len(w_safe)} windows versus {len(w_full)} with full-series interpolation. It fills a <=3-month gap only when both donor observations and all gap positions are in the same split.\n\n`station_mapping.csv` records the hard-coded Saidapet rule. It is traceable but not independently validated. `data_quality_audit.csv` records per-station date gaps, duplicate months, parse failures, invalid negatives, and coordinate multiplicity; monthly sampling must not be inferred from a median alone.\n", encoding="utf-8")
    # Controlled sentinel ablation on the common safe window keys.
    _, _, _, w_bad, x_bad, _, _, _, _ = build_dataset(raw_a, raw_b, "untreated")
    aidx = w_safe.reset_index().rename(columns={"index":"correct_index"}); bidx = w_bad.reset_index().rename(columns={"index":"bad_index"})
    common = aidx.merge(bidx[["sid","date","split","bad_index","y"]], on=["sid","date","split"], suffixes=("", "_bad"))
    common = common[np.isclose(common.y, common.y_bad)]
    ci, bi = common.correct_index.to_numpy(int), common.bad_index.to_numpy(int)
    cmask = {s: common.split.eq(s).to_numpy() for s in ("train","tune","cal","test")}
    def sentinel_fit(xx):
        model=RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=1, **PARAMS["RandomForest"])
        fit_mask = cmask["train"]
        model.fit(xx[fit_mask], common.y.to_numpy()[fit_mask])
        return metrics(common.y.to_numpy()[cmask["test"]], model.predict(xx[cmask["test"]]))
    correct_m = sentinel_fit(x_safe[ci]); bad_m = sentinel_fit(x_bad[bi])
    sent = {"experiment": "common-window RF sentinel ablation", "identical_window_keys": True, "common_counts": common.split.value_counts().to_dict(), "correct_sentinel_handling": correct_m, "untreated_sentinel_as_numeric_value": bad_m,
            "interpretation": "The untreated condition is deliberately unsafe and exists only to quantify the effect of using 999.0 as a groundwater measurement. It is not a production model."}
    dump_json(here/"sentinel_ablation.json", sent); pd.DataFrame([{"condition":"correct", **correct_m}, {"condition":"untreated_999_as_measurement", **bad_m}]).to_csv(here/"sentinel_ablation.csv",index=False)
    (here/"sentinel_ablation.md").write_text(f"# Controlled sentinel ablation\n\nBoth RF conditions use the exact same common split-aware window keys (`n_test={correct_m['n']}`), Table-II RF parameters, and target values. The only difference is whether exact 999.0 input values are converted to missing and interpolated or retained as numerical measurements. Correct RMSE={correct_m['RMSE']:.6f}; untreated RMSE={bad_m['RMSE']:.6f}. This quantifies this rebuild only and does not establish the paper's claimed magnitude unless the observed ratio does so.\n",encoding="utf-8")
    # Phase 3-8: one split-aware validation run. Original boosters are evaluated separately and marked degenerate if applicable.
    results, per_backend, extras = [], {}, {}
    for run, subsample in (("original_booster_configuration", False), ("subsampled_booster_sensitivity", True)):
        for backend in BACKENDS:
            result, per, extra = evaluate(backend, Ensemble(backend, subsample), w_safe, x_safe, run)
            results.append(result); per_backend[(run,backend)] = per; extras[(run,backend)] = extra
            per.to_csv(here/f"per_sample_{run}_{backend.lower()}.csv",index=False)
    dump_json(here/"uncertainty_validation.json", {"run_identity":"split-aware rebuilt validation", "results":results, "finding":"width_score_ECE is saved with its actual width-derived definition and is not labelled as standard probability-calibration ECE."})
    flat=[]
    for r in results:
        row={"run":r["run"],"backend":r["backend"],"uncertainty_status":r["uncertainty_status"],**{f"test_{k}":v for k,v in r["test_metrics"].items()}}
        if r["uncertainty_status"] == "VALID": row.update({f"rel_{k}":v for k,v in r["reliability"].items() if isinstance(v,(float,int))}); row.update({f"sigma_{k}":v for k,v in r["sigma"].items() if isinstance(v,(float,int))})
        else: row["reason"]=r["reason"]
        flat.append(row)
    pd.DataFrame(flat).to_csv(here/"uncertainty_validation.csv",index=False)
    valid_rows=[r for r in results if r["uncertainty_status"]=="VALID"]
    pd.DataFrame([{"run":r["run"],"backend":r["backend"], **r["test_metrics"], **r["reliability"], **{f"naive_{k}":v for k,v in r["naive_ablation"].items()}} for r in valid_rows]).to_csv(here/"calibration_ablation.csv",index=False)
    (here/"uncertainty_validation.md").write_text("# Uncertainty validation\n\nAll estimators are fit on the chronological training partition only. Tuning predictions are therefore out-of-sample and are used only for pre-test OOD and reconstructed-risk threshold selection. The normalized split-conformal rank is recorded for every valid backend; calibration is held out from fitting and risk-threshold selection. Original XGBoost/LightGBM configurations are retained as `DEGENERATE_SIGMA` when seed variation is effectively zero; no intervals are invented. The subsampled run is a changed estimator configuration, not an original-paper reproduction. The saved ECE is explicitly a width-score/inclusion discrepancy, not probability-calibration ECE.\n",encoding="utf-8")
    # Primary evidence uses RF from subsampled run (RF itself is unchanged), all decision/risk paths are tested.
    primary_key=("subsampled_booster_sensitivity","RandomForest"); primary=per_backend[primary_key]; pr=next(r for r in results if (r["run"],r["backend"])==primary_key); pe=extras[primary_key]
    thresholds=pr["risk"]; dump_json(here/"risk_thresholds.json", {"run":primary_key[0],"backend":"RandomForest",**thresholds,"direction_status":"UNVERIFIED: sensitivity only, no authoritative field definition found."})
    dump_json(here/"risk_threshold_validation.json", {"estimator_fit_partition": pr["estimator_fit_partition"], "threshold_partition": pr["risk_threshold_partition"], "test_targets_used_for_threshold_selection": False, "interpretation": "Thresholds are reconstructed descriptive cut-points, not hydrologically validated limits."})
    pd.DataFrame({"normalized_nonconformity": pe["calibration_scores"], "qhat": pe["calibration_qhat"], "included_by_qhat": pe["calibration_scores"] <= pe["calibration_qhat"]}).to_csv(here/"calibration_diagnostics.csv", index=False)
    # Deterministic branch tests.
    lo,hi,rho,lthr=thresholds["tau_low"],thresholds["tau_high"],thresholds["rho"],thresholds["L_threshold"]
    cases=pd.DataFrame({"case":["low","moderate","high_low_reliability","high_adequate_elevated_depletion","high_adequate_low_depletion"],"risk":[lo-.01,(lo+hi)/2,hi+.01,hi+.01,hi+.01],"reliability":[rho+.01,rho+.01,rho-.01,rho+.01,rho+.01],"depletion":[lthr+.01,lthr+.01,lthr+.01,lthr+.01,max(0,lthr-.01)],"expected":["Continue Normal Pumping","Cautious Monitoring","Collect More Data","Delay Pumping Decision","Cautious Monitoring"]})
    got, why=decision_rule(cases.risk.to_numpy(),cases.reliability.to_numpy(),cases.depletion.to_numpy(),lo,hi,rho,lthr); cases["actual"],cases["reason"]=got,why; cases["pass"]=cases.expected.eq(cases.actual); (here/"risk_unit_tests.txt").write_text(cases.to_string(index=False)+"\nAll branches reachable="+str(bool(cases["pass"].all()))+"\n",encoding="utf-8")
    sens=risk_direction_sensitivity(primary,pr,pe); sens.to_csv(here/"risk_direction_sensitivity.csv",index=False)
    primary[["risk_level"]].value_counts().rename("count").reset_index().rename(columns={"risk_level":"risk_category"}).to_csv(here/"risk_category_distribution.csv",index=False)
    primary[["decision"]].value_counts().rename("count").reset_index().to_csv(here/"decision_distribution.csv",index=False)
    (here/"risk_logic_audit.md").write_text(f"# Risk logic audit\n\nThe risk engine is a **reconstructed** rule. It assumes larger reported depth means greater depletion; the available project lacks authoritative metadata establishing this. The estimator is fit on train only; thresholds are selected from out-of-sample tuning predictions and frozen before test evaluation. These are descriptive cut-points, not hydrologically validated limits. Threshold provenance and deterministic four-branch unit tests are saved separately. Inverting the existing q10 comparison changes {int(sens.risk_label_changed.sum()) if len(sens) else 0}/{len(sens)} risk labels and {int(sens.decision_changed.sum()) if len(sens) else 0}/{len(sens)} recommendations; this is sensitivity analysis, not validation of either convention.\n",encoding="utf-8")
    # OOD and decision ablation, clear statistic labels.
    ood_summary=[]
    for r in valid_rows:
        p=per_backend[(r["run"],r["backend"])]; o=r["ood"]; ood_summary.append({"run":r["run"],"backend":r["backend"],**{k:o[k] for k in ("n_ood","n_in_distribution","ood_rate_pct","mae_ood","mae_in_distribution")},"welch_t_statistic":o["welch_t"]["statistic"],"welch_t_pvalue":o["welch_t"]["pvalue"],"mann_whitney_u_statistic":o["mann_whitney_u"]["statistic"],"mann_whitney_u_pvalue":o["mann_whitney_u"]["pvalue"]})
    pd.DataFrame(ood_summary).to_csv(here/"ood_error_comparison.csv",index=False); primary.to_csv(here/"ood_per_sample.csv",index=False)
    dump_json(here/"ood_validation.json", {"primary_run":primary_key[0],"primary_backend":"RandomForest","results":ood_summary,"interpretation":"OOD is fit from training features and thresholded from tuning features without test target errors. Error-group tests show association, not causation."})
    (here/"ood_validation.md").write_text("# OOD validation\n\nIsolation Forest is fitted on training features; the 90th-percentile threshold uses tuning scores; test targets are used only after flags are fixed for evaluation. Welch's t-test and one-sided Mann-Whitney U are both saved under their correct names, null hypotheses, statistics and p-values. They are tests of association between fixed flags and residuals, not causation.\n",encoding="utf-8")
    risk_only=np.full(len(primary),"Cautious Monitoring",dtype=object); risk_only[primary.risk_level.eq("LOW")]="Continue Normal Pumping"; risk_only[primary.risk_level.eq("HIGH")]="Collect More Data"
    dab=primary[["sid","date","risk_level","reliability_score","depletion_component","decision","decision_reason","ood_flag"]].copy(); dab["decision_risk_only"]=risk_only; dab["reliability_informed_changed"]=dab.decision.ne(dab.decision_risk_only); dab["ood_override_decision"]=np.where(dab.ood_flag,"Verify OOD",dab.decision); dab["ood_override_changed"]=dab.ood_override_decision.ne(dab.decision); dab.to_csv(here/"decision_ablation.csv",index=False)
    decision_summary={"denominator_test_samples":int(len(dab)),"reliability_informed_changes":int(dab.reliability_informed_changed.sum()),"reliability_informed_change_pct":float(dab.reliability_informed_changed.mean()*100),"ood_override_changes_separate_experiment":int(dab.ood_override_changed.sum()),"ood_override_change_pct":float(dab.ood_override_changed.mean()*100),"rule_status":"RECONSTRUCTED from paper prose; original rule source unavailable"}; dump_json(here/"decision_ablation.json",decision_summary); (here/"decision_ablation.md").write_text("# Decision ablation\n\nRisk-only sends LOW to Continue Normal Pumping, MODERATE to Cautious Monitoring and all HIGH to Collect More Data. The reconstructed reliability rule may instead send qualifying HIGH samples to Delay Pumping Decision. OOD override is deliberately reported as a separate intervention.\n\n"+json.dumps(decision_summary,indent=2),encoding="utf-8")
    # Persistence comparison and SHAP rankings from same frozen split-aware test windows.
    p_rows=[]
    for r in [x for x in results if x["run"]=="subsampled_booster_sensitivity"]:
        p_rows.append({"model":r["backend"],"scope":"rebuilt_subsampled_booster_sensitivity",**r["test_metrics"]})
    testmask=pe["masks"]["test"]; last=x_safe[testmask,55]; p_rows.append({"model":"Persistence_last_observed_level","scope":"same_split_aware_test_windows_exploratory_baseline",**metrics(w_safe.loc[testmask,"y"].to_numpy(),last)})
    pd.DataFrame(p_rows).to_csv(here/"persistence_comparison.csv",index=False); dump_json(here/"persistence_comparison.json", {"selection": "No test-set selection performed by this script; fixed Table-II parameters were used.","results":p_rows}); (here/"persistence_comparison.md").write_text("# Persistence comparison\n\nAll models use the same split-aware frozen test windows and target units. Persistence predicts `gwl_t11` (the last observed input level). This is an exploratory rebuilt comparison, not a recovered paper experiment.\n",encoding="utf-8")
    shap_rows={}
    for backend in BACKENDS:
        key=("subsampled_booster_sensitivity",backend); ex=extras[key]; p=per_backend[key]
        sample=np.random.RandomState(SEED).choice(len(x_safe[testmask]),size=min(150,int(testmask.sum())),replace=False)
        sv=shap.TreeExplainer(ex["model"]).shap_values(x_safe[testmask][sample],check_additivity=False); imp=np.abs(sv).mean(axis=0); names=[f"{k}_t{t}" for t in range(N_STEPS) for k in ("gwl","delta","msin","mcos","monsoon")]+[f"station_{s}" for s in sorted(w_safe.sid.unique())]; rank=pd.DataFrame({"feature":names,"mean_abs_shap":imp}).sort_values("mean_abs_shap",ascending=False).reset_index(drop=True); rank.to_csv(here/f"shap_ranking_{backend.lower()}.csv",index=False); shap_rows[backend]=rank
    save_figures(here,results,primary,pe,shap_rows)
    pd.DataFrame([{ "run":r["run"],"backend":r["backend"],**r["test_metrics"],"uncertainty_status":r["uncertainty_status"]} for r in results]).to_csv(here/"forecast_metrics.csv",index=False)
    # Final package README and dynamically evidence-checked updated audit.
    manifest["data_counts"]={"split_aware_windows":int(len(w_safe)),"split_counts":w_safe.split.value_counts().to_dict(),"affected_sentinel_rows":int(len(affected))}; manifest["outputs"]=sorted(p.name for p in here.iterdir() if p.is_file()); dump_json(here/"run_manifest.json",manifest)
    (here/"README_validation.md").write_text("# Scientific validation evidence package\n\nRun `python scientific_validation.py` from this directory using the project's existing virtual environment. This package is isolated from legacy output folders. It uses deterministic model seeds, raw CSV hashes in `run_manifest.json`, split-aware interpolation, and a new run identity. Estimators are fit on train only; tuning predictions set descriptive OOD/risk thresholds before the frozen test evaluation. This is not an exact reproduction of the submitted paper. `output_validation.json` is a post-generation readability/non-emptiness check.\n",encoding="utf-8")
    output_check = validate_output_package(here); dump_json(here/"output_validation.json", output_check)
    group_status = lambda name: "PRESENT AND EVIDENCED" if output_check["group_passed"][name] else "MISSING OR FAILED OUTPUT CHECK"
    verdict = "PRESENT BUT NOT FULLY VALIDATED" if output_check["all_required_outputs_passed"] else "INCOMPLETE OUTPUT PACKAGE"
    (here/"REPRODUCIBILITY_AUDIT_UPDATED.md").write_text(f"# Updated reproducibility audit\n\n## Verdict\n\n**{verdict}: output labels below are conditional on `output_validation.json`, while original paper reproduction remains unverified.**\n\n| Claim area | Updated status | New evidence | Remaining limitation |\n|---|---|---|---|\n| Raw sentinel count and affected rows | {group_status('sentinel')} | `data_quality_audit.json`, `sentinel_affected_rows.csv` | Official 999.0 provenance remains unverified. |\n| Interpolation boundary safety | {group_status('preprocessing')} | `interpolation_boundary_audit.csv`, split-aware windows | This is a new split-aware preprocessing experiment, not a direct original-pipeline reproduction. |\n| Risk/decision logic | PRESENT BUT NOT FULLY VALIDATED | `risk_threshold_validation.json`, risk files and unit tests | Direction and original decision rule remain unresolved/reconstructed; tuning thresholds are descriptive. |\n| Conformal uncertainty | PRESENT BUT NOT FULLY VALIDATED | uncertainty and independent calibration-score files | Temporal exchangeability and custom width-score ECE remain limitations. |\n| OOD association | {group_status('ood')} | correctly named Welch and MWU analyses | Association is not causation. |\n| All-backend outputs/figures | {'PRESENT AND EVIDENCED' if output_check['group_passed']['models'] and output_check['group_passed']['figures'] else 'MISSING OR FAILED OUTPUT CHECK'} | per-backend CSVs, metrics, SHAP ranks, figures | Original booster XGB/LGBM configuration remains degenerate; subsampled setting is a follow-up. |\n| Sentinel impact | {group_status('sentinel')} | controlled common-window ablation | Quantifies unsafe numeric treatment of 999.0 in this rebuild, not the paper's claimed magnitude. |\n| Persistence comparison | {group_status('comparison')} | same-window comparison | Exploratory follow-up; no test-set model selection performed. |\n\nThe project is suitable only for an honest presentation as a rebuilt, split-aware validation package. Highest-priority unresolved work is authoritative confirmation of the groundwater-depth field convention and recovery of original paper-run provenance.\n",encoding="utf-8")
    print(json.dumps({"status":"completed","output_dir":str(here),"split_aware_windows":len(w_safe),"sentinel_common_test_n":correct_m["n"],"outputs":len(list(here.iterdir()))},indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        Path(__file__).with_name("validation_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
