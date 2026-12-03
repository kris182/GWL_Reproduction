#!/usr/bin/env python3
"""
reproduce_all.py -- ONE script: raw WRIS zips/CSVs -> every number and figure.

Usage:  python3 reproduce_all.py --raw_a <csv 1950-1990> --raw_b <csv 1991-2020> --out outputs

IMPORTANT HONESTY NOTE
  This script was RE-WRITTEN in a later session after the original project
  directory was lost. It follows the frozen design (seeds, grids, 70/15/15
  per-station chronological split, D_tune/D_cal halves, tau/q_hat/eta
  definitions) but a few definitions (decision-rule branches, OOD-vs-error
  statistic, ECE variant, window construction details) were reconstructed.
  Nothing here is quoted from the earlier run; every number is recomputed.
"""
import argparse, json, math, os, sys, time, warnings
import numpy as np, pandas as pd
import sklearn, scipy, xgboost, lightgbm, shap, matplotlib
from scipy import stats
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb, lightgbm as lgb
matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--raw_a", required=True); ap.add_argument("--raw_b", default=None, help="optional second raw csv (omit if --raw_a already has all years)")
ap.add_argument("--boosters", choices=["orig","subsample"], default="orig",
                help="orig = NO row/col subsampling (what lightgbm_model.py in the original package did); subsample = rewrite's 0.8/0.8")
ap.add_argument("--params", choices=["grid","paper"], default="paper",
                help="paper = fixed Table II hyperparameters; grid = re-tune on D_tune")
ap.add_argument("--out", default="outputs")
A = ap.parse_args()
OUT = A.out; os.makedirs(OUT + "/figures", exist_ok=True)
LOG = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)

SEED = 42; ALPHA = 0.05; N_STEPS = 12; MIN_OBS = 100; MAX_GAP = 3
GWL = "Groundwater Level Quarterly Manual (meter)"
say("VERSIONS python", sys.version.split()[0], "numpy", np.__version__, "pandas", pd.__version__,
    "scipy", scipy.__version__, "sklearn", sklearn.__version__, "xgboost", xgb.__version__,
    "lightgbm", lgb.__version__, "shap", shap.__version__, "matplotlib", matplotlib.__version__)
np.random.seed(SEED)
T0 = time.time()

# ------------------------------------------------------------------ 1. DATA LINEAGE
lineage = {}
fa = pd.read_csv(A.raw_a, low_memory=False); lineage["raw_rows_file_a"] = len(fa)
if A.raw_b:
    fb = pd.read_csv(A.raw_b, low_memory=False); lineage["raw_rows_file_b"] = len(fb); d = pd.concat([fa, fb], ignore_index=True)
else:
    d = fa
lineage["raw_rows_total"] = len(d)
c = d[d["District"] == "Chennai"].copy()
lineage["chennai_rows"] = len(c); lineage["chennai_stations_raw"] = int(c["Station"].nunique())
c["t"] = pd.to_datetime(c["Data Acquisition Time"], format="%d-%m-%Y %H:%M")
# Saidapet: one name, two coordinates -> two stations
c["sid"] = c["Station"]
sa = c["Station"] == "Saidapet"
c.loc[sa & (c["Latitude"] > 13.02), "sid"] = "Saidapet_2"
c.loc[sa & (c["Latitude"] <= 13.02), "sid"] = "Saidapet_1"
lineage["stations_after_saidapet_split"] = int(c["sid"].nunique())
# sentinel evidence
v = c[GWL]
lineage["sentinel_evidence"] = {
    "n_exact_999.0": int((v == 999.0).sum()),
    "max_value_below_999": float(v[v < 999].max()),
    "n_values_between_50_and_998.99": int(((v > 50) & (v < 999)).sum()),
    "n_negative": int((v < 0).sum()), "min": float(v.min()),
    "n_nan_raw": int(v.isna().sum())}
say("SENTINEL EVIDENCE", lineage["sentinel_evidence"])
cnt = c.groupby("sid").size()
keep = cnt[cnt >= MIN_OBS].index.tolist()
lineage["min_obs_rule"] = f"records>={MIN_OBS} per station (counted BEFORE sentinel->NaN, after Saidapet split)"
lineage["stations_kept"] = len(keep); lineage["stations_kept_names"] = keep
lineage["stations_dropped"] = {k: int(cnt[k]) for k in cnt.index if k not in keep}
c = c[c["sid"].isin(keep)].copy()
lineage["records_kept_stations"] = len(c)
lineage["sentinel_999_in_kept"] = int((c[GWL] == 999.0).sum())
c.loc[c[GWL] == 999.0, GWL] = np.nan                      # ONLY exact 999.0
lineage["nan_after_sentinel"] = int(c[GWL].isna().sum())
c["ym"] = c["t"].dt.to_period("M")
lineage["duplicate_station_month_records"] = int(c.duplicated(["sid", "ym"]).sum())
m = c.groupby(["sid", "ym"])[GWL].mean().reset_index()   # mean of same-month records
lineage["monthly_rows_after_dedup"] = len(m)
lineage["monthly_rows_nan"] = int(m[GWL].isna().sum())
gaps = c.sort_values(["sid", "t"]).groupby("sid")["t"].diff().dt.days.dropna()
lineage["median_gap_days"] = float(gaps.median())

series = {}; n_imputed = 0; n_grid = 0; n_long_gap_nan = 0
for sid, s in m.groupby("sid"):
    idx = pd.period_range(s["ym"].min(), s["ym"].max(), freq="M")
    x = s.set_index("ym")[GWL].reindex(idx)
    isn = x.isna(); run = (isn != isn.shift()).cumsum(); rl = isn.groupby(run).transform("sum")
    xi = x.interpolate(limit_area="inside"); long_ = isn & (rl > MAX_GAP); xi[long_] = np.nan
    obs = (~isn).values
    n_imputed += int((isn & ~long_).sum()); n_long_gap_nan += int(long_.sum()); n_grid += len(x)
    series[sid] = (idx, xi.values.astype(float), obs)
lineage["monthly_grid_rows"] = n_grid; lineage["interpolated_cells(gap<=3)"] = n_imputed
lineage["cells_left_NaN(gap>3)"] = n_long_gap_nan

# interpolation hold-out (5% of observed interior values, seed 42)
rng = np.random.RandomState(SEED); errs = []
for sid, (idx, xi, obs) in series.items():
    cand = np.where(obs & ~np.isnan(xi))[0]; cand = cand[(cand > 0) & (cand < len(xi) - 1)]
    pick = rng.choice(cand, size=max(1, int(0.05 * len(cand))), replace=False)
    xm = pd.Series(np.where(obs, xi, np.nan)); truth = xm.values.copy(); xm.iloc[pick] = np.nan
    ip = xm.interpolate(limit_area="inside").values
    errs += list(np.abs(ip[pick] - truth[pick]))
lineage["interp_holdout_n"] = len(errs); lineage["interp_holdout_MAE_m"] = float(np.mean(errs))
say("INTERP HOLDOUT MAE", lineage["interp_holdout_MAE_m"], "n", len(errs))

# ------------------------------------------------------------------ 2. WINDOWS + SPLIT
stn = sorted(series); S2I = {s: i for i, s in enumerate(stn)}
rows = []; n_windows_valid = 0; n_cross = 0
for sid in stn:
    idx, xi, obs = series[sid]; n = len(xi)
    ntr = int(n * 0.70); nva = int(n * 0.15)
    sp = np.array(["train"] * ntr + ["val"] * nva + ["test"] * (n - ntr - nva), dtype=object)
    nt = int(math.ceil(nva * 0.5)); vi = np.where(sp == "val")[0]
    sp[vi[:nt]] = "tune"; sp[vi[nt:]] = "cal"
    delta = np.r_[0.0, np.diff(xi)]
    mon = np.array([p.month for p in idx])
    for t in range(N_STEPS, n):
        w = slice(t - N_STEPS, t)
        if np.isnan(xi[w]).any() or np.isnan(xi[t]) or not obs[t]: continue
        n_windows_valid += 1
        if len(set(sp[t - N_STEPS:t + 1])) > 1: n_cross += 1; continue
        f = []
        for k in range(t - N_STEPS, t):
            f += [xi[k], delta[k], math.sin(2 * math.pi * mon[k] / 12), math.cos(2 * math.pi * mon[k] / 12),
                  float(mon[k] in (10, 11, 12))]
        oh = [0.0] * len(stn); oh[S2I[sid]] = 1.0
        rows.append((sid, idx[t].to_timestamp(), sp[t], xi[t], f + oh))
W = pd.DataFrame({"sid": [r[0] for r in rows], "date": [r[1] for r in rows],
                  "split": [r[2] for r in rows], "y": [r[3] for r in rows]})
X = np.array([r[4] for r in rows]); y = W["y"].values
lineage["windows_valid_before_boundary_drop"] = n_windows_valid
lineage["windows_dropped_boundary_crossing"] = n_cross
lineage["windows_final"] = len(W); lineage["feature_columns"] = X.shape[1]
lineage["split_counts"] = W["split"].value_counts().to_dict()
say("LINEAGE", json.dumps(lineage, default=str))

# LEAKAGE ENFORCEMENT (asserts)
for sid, g_ in W.groupby("sid"):
    mx = lambda s_: g_.loc[g_.split == s_, "date"].max(); mn = lambda s_: g_.loc[g_.split == s_, "date"].min()
    seq = [s_ for s_ in ["train", "tune", "cal", "test"] if (g_.split == s_).any()]
    for a_, b_ in zip(seq[:-1], seq[1:]):
        assert mx(a_) < mn(b_), f"chronology violated {sid} {a_}->{b_}"
tr, tu, ca, te = [(W.split == s_).values for s_ in ["train", "tune", "cal", "test"]]
assert not (tr & tu).any() and not (tr & ca).any() and not (tu & ca).any() and not (te & (tr | tu | ca)).any()
say("LEAKAGE ASSERTS PASSED: per-station chronological order train<tune<cal<test; masks disjoint")
Xtr, ytr, Xtu, ytu, Xca, yca, Xte, yte = X[tr], y[tr], X[tu], y[tu], X[ca], y[ca], X[te], y[te]
say("SPLIT SIZES train/tune/cal/test", tr.sum(), tu.sum(), ca.sum(), te.sum())
rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))

# ------------------------------------------------------------------ 3. MODELS
def rf_make(p, seed=SEED): return RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=2, **p)
GRIDS = {
 "RandomForest": [dict(max_depth=a, min_samples_leaf=b, max_features=c_) for a in (10, 20, None) for b in (1, 2, 4) for c_ in ("sqrt", "log2")],
 "XGBoost": [dict(max_depth=a, learning_rate=b, n_estimators=c_) for a in (3, 5, 7) for b in (0.05, 0.1) for c_ in (100, 200)],
 "LightGBM": [dict(max_depth=a, learning_rate=b, n_estimators=c_) for a in (3, 5, -1) for b in (0.05, 0.1) for c_ in (100, 200)]}
def make_one(name, p, seed):
    if name == "RandomForest": return rf_make(p, seed)
    sub = dict(subsample=0.8, colsample_bytree=0.8) if A.boosters == "subsample" else {}
    if name == "XGBoost": return xgb.XGBRegressor(random_state=seed, n_jobs=2, verbosity=0, **sub, **p)
    sub_l = dict(subsample=0.8, subsample_freq=1, colsample_bytree=0.8) if A.boosters == "subsample" else {}
    return lgb.LGBMRegressor(min_child_samples=5, random_state=seed, n_jobs=2, verbose=-1, **sub_l, **p)
SEEDS = {"RandomForest": [SEED], "XGBoost": [42, 43, 44, 45, 46], "LightGBM": [42, 43, 44, 45, 46]}

class Ens:
    def __init__(self, name, p, Xf, yf):
        self.name = name
        self.models = [make_one(name, p, s).fit(Xf, yf) for s in SEEDS[name]]
    def members(self, Xq):
        if self.name == "RandomForest": return np.array([t.predict(Xq) for t in self.models[0].estimators_])
        return np.array([m_.predict(Xq) for m_ in self.models])
    def predict(self, Xq):
        mem = self.members(Xq); return mem.mean(0), mem.std(0, ddof=1)

PAPER_PARAMS = {"RandomForest": dict(max_depth=None, min_samples_leaf=1, max_features="sqrt"),
                "XGBoost": dict(max_depth=5, learning_rate=0.1, n_estimators=200),
                "LightGBM": dict(max_depth=-1, learning_rate=0.05, n_estimators=100)}
best = {}; tuning_log = {}
for name in GRIDS:
    if A.params == "paper":
        best[name] = PAPER_PARAMS[name]; tuning_log[name] = "fixed paper Table II params"
        say("FIXED PARAMS", name, best[name]); continue
    res = []
    for p in GRIDS[name]:  # train-only fit, D_tune-only score (single seed-42 model)
        mdl = make_one(name, p, SEED).fit(Xtr, ytr); res.append((rmse(ytu, mdl.predict(Xtu)), p))
    res.sort(key=lambda r: r[0]); best[name] = res[0][1]
    tuning_log[name] = [{"tune_rmse": r[0], "params": r[1]} for r in res]
    say("TUNING", name, "best", res[0][1], "D_tune RMSE", round(res[0][0], 4), "of", len(res), "configs")

# ------------------------------------------------------------------ 4. TDSE
def tdse(name, fit_X, fit_y, tag):
    ens = Ens(name, best[name], fit_X, fit_y)
    mtr, str_ = ens.predict(Xtr); mtu, stu = ens.predict(Xtu); mca, sca = ens.predict(Xca); mte, ste = ens.predict(Xte)
    eps = 1e-9
    if name != "RandomForest" and sca.max() < 1e-4:
        say(f"WARNING {name}/{tag}: ensemble sigma ~ 0 (max {sca.max():.2e}); seeds give identical models -> TDSE not applicable")
        return dict(tag=tag, tuned_params=best[name], n_test=int(len(yte)),
                    test=dict(RMSE=rmse(yte, mte), MAE=float(mean_absolute_error(yte, mte)), R2=float(r2_score(yte, mte))),
                    tdse="DEGENERATE_SIGMA", sigma_max_cal=float(sca.max())), dict(ens=ens)
    tau = float(str_.mean())                                  # CEM temperature = mean train sigma
    craw = lambda s: np.exp(-s / tau)
    sc = np.abs(yca - mca) / np.maximum(sca, eps)             # normalized conformity on D_cal
    n = len(sc); k = int(math.ceil((n + 1) * (1 - ALPHA))); qhat = float(np.sort(sc)[min(k, n) - 1])
    wmax = float(2 * qhat * sca.max())
    def intervals(mu, s): return mu - qhat * s, mu + qhat * s
    def conf(s): return 1 - np.minimum(1, 2 * qhat * s / wmax)
    def IS(yv, l, u): return (u - l) + (2 / ALPHA) * np.maximum(l - yv, 0) + (2 / ALPHA) * np.maximum(yv - u, 0)
    lca, uca = intervals(mca, sca); eta = float(np.median(IS(yca, lca, uca)))
    lte, ute = intervals(mte, ste)
    inside = (yte >= lte) & (yte <= ute); picp = float(inside.mean()); mpiw = float((ute - lte).mean())
    is_te = IS(yte, lte, ute); nrs = float(1 / (1 + is_te.mean() / eta)); rs_i = 1 / (1 + is_te / eta)
    cte = conf(ste)
    def ece(cv, ins, nb=10):
        b = np.minimum((cv * nb).astype(int), nb - 1); e = 0.0
        for i in range(nb):
            mk = b == i
            if mk.any(): e += mk.mean() * abs(ins[mk].mean() - cv[mk].mean())
        return float(e)
    ece_cal = ece(np.clip(cte, 0, 1), inside.astype(float))
    ece_raw = ece(craw(ste), inside.astype(float))
    # naive baseline (uncalibrated): +-1.96 sigma
    ln, un = mte - 1.96 * ste, mte + 1.96 * ste
    picp_naive = float(((yte >= ln) & (yte <= un)).mean()); mpiw_naive = float((un - ln).mean())
    # risk
    q10 = {s_: np.quantile(ytr[W.loc[tr, "sid"].values == s_], 0.10) for s_ in stn if (W.loc[tr, "sid"] == s_).any()}
    def Lfun(mu, mask):
        sids = W.loc[mask, "sid"].values; q = np.array([q10[s_] for s_ in sids]); den = np.maximum(np.abs(q), 0.1)
        return np.clip((mu - q) / den, 0, 1)
    def risk(mu, s, mask):
        wn = np.minimum(1, 2 * qhat * s / wmax); L = Lfun(mu, mask); return ((1 - conf(s)) + wn + L) / 3, L
    Rtu, Ltu = risk(mtu, stu, tu); Rte, Lte = risk(mte, ste, te)
    tau_lo, tau_hi = np.percentile(Rtu, [33, 66]); L_thr = np.percentile(Ltu, 75)
    ltu_, utu_ = intervals(mtu, stu); rs_tu = 1 / (1 + IS(ytu, ltu_, utu_) / eta); rho = np.percentile(rs_tu, 33)
    risk_lvl = np.where(Rte < tau_lo, "low", np.where(Rte < tau_hi, "medium", "high"))
    # decisions (RECONSTRUCTED rule set)
    def decide(R, rs, L):
        # rule as written in the paper: LOW->Continue; MODERATE->Cautious; HIGH & low reliability->Collect More Data;
        # HIGH & adequate reliability & elevated L->Delay Pumping; otherwise Cautious Monitoring
        d_ = np.full(len(R), "Cautious Monitoring", dtype=object)
        d_[R < tau_lo] = "Continue Normal Pumping"
        hi = R >= tau_hi
        d_[hi & (rs < rho)] = "Collect More Data"
        d_[hi & (rs >= rho) & (L >= L_thr)] = "Delay Pumping Decision"
        return d_
    dec = decide(Rte, rs_i, Lte)
    # OOD
    iso = IsolationForest(n_estimators=100, random_state=SEED).fit(Xtr)
    s_tu = -iso.score_samples(Xtu); s_te = -iso.score_samples(Xte); thr = np.percentile(s_tu, 90)
    ood = s_te > thr; ae = np.abs(yte - mte)
    # reliability's contribution: HIGH-risk samples that a risk-only rule would send to "Collect More Data" but reliability differentiates
    hi_te = risk_lvl == "high"
    rel_change = float((hi_te & (dec != "Collect More Data")).mean())
    ood_high = float((risk_lvl[ood] == "high").mean() * 100) if ood.any() else None
    nonood_high = float((risk_lvl[~ood] == "high").mean() * 100)
    tt = stats.ttest_ind(ae[ood], ae[~ood], equal_var=False) if ood.any() and (~ood).any() else None
    change = rel_change
    mw = stats.mannwhitneyu(ae[ood], ae[~ood], alternative="greater") if ood.any() and (~ood).any() else None
    ks_ct = stats.ks_2samp(sca, ste); ks_tt = stats.ks_2samp(stu, ste)
    out = dict(
        tag=tag, tuned_params=best[name], n_test=int(len(yte)),
        test=dict(RMSE=rmse(yte, mte), MAE=float(mean_absolute_error(yte, mte)), R2=float(r2_score(yte, mte))),
        tdse=dict(tau=tau, qhat=qhat, w_max_cal=wmax, eta=eta, PICP=picp, MPIW=mpiw, ECE_calibrated_conf=ece_cal,
                  ECE_raw_conf=ece_raw, NRS=nrs, naive_PICP=picp_naive, naive_MPIW=mpiw_naive,
                  width_gain_vs_naive_pct=100 * (mpiw_naive - mpiw) / mpiw_naive,
                  tau_low=float(tau_lo), tau_high=float(tau_hi), rho=float(rho), L_thresh=float(L_thr),
                  risk_split_pct={k: float(100 * (risk_lvl == k).mean()) for k in ("low", "medium", "high")},
                  decision_pct={k: float(100 * (dec == k).mean()) for k in np.unique(dec)}),
        sigma=dict(mean_train=float(str_.mean()), mean_tune=float(stu.mean()), mean_cal=float(sca.mean()), mean_test=float(ste.mean()),
                   ks_cal_vs_test_stat=float(ks_ct.statistic), ks_cal_vs_test_p=float(ks_ct.pvalue),
                   ks_tune_vs_test_stat=float(ks_tt.statistic), ks_tune_vs_test_p=float(ks_tt.pvalue),
                   rmse_train=rmse(ytr, mtr), rmse_tune=rmse(ytu, mtu), rmse_cal=rmse(yca, mca)),
        ood=dict(threshold=float(thr), ood_rate_pct=float(100 * ood.mean()), mae_ood=float(ae[ood].mean()) if ood.any() else None,
                 mae_in=float(ae[~ood].mean()), mannwhitney_p=float(mw.pvalue) if mw else None, welch_t_p=float(tt.pvalue) if tt else None,
                 pct_ood_that_are_high_risk=ood_high, pct_non_ood_that_are_high_risk=nonood_high,
                 coverage_ood_pct=float(100 * inside[ood].mean()) if ood.any() else None,
                 coverage_in_pct=float(100 * inside[~ood].mean()), decision_change_pct=100 * change, reliability_decision_change_pct=100 * rel_change))
    arrays = dict(ens=ens, mte=mte, ste=ste, lte=lte, ute=ute, cte=cte, Rte=Rte, rs=rs_i, dec=dec, ood=ood, risk_lvl=risk_lvl, inside=inside)
    return out, arrays

results = {}; ARR = {}
Xfull = np.vstack([Xtr, Xtu]); yfull = np.r_[ytr, ytu]
for name in GRIDS:
    for tag, (fx, fy) in {"retrain_train+tune": (Xfull, yfull), "train_only": (Xtr, ytr)}.items():
        say("TDSE run:", name, tag, f"({time.time()-T0:.0f}s)")
        r, a = tdse(name, fx, fy, tag); results[f"{name}|{tag}"] = r; ARR[f"{name}|{tag}"] = a
        say(json.dumps(r["test"]), json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r["tdse"].items() if not isinstance(v, dict)}) if isinstance(r["tdse"], dict) else str(r["tdse"]))

# ------------------------------------------------------------------ 5. SHAP (n=150 test subsample, seed 42; boosters: seed-42 model)
rs_ = np.random.RandomState(SEED); sub = rs_.choice(len(Xte), size=min(150, len(Xte)), replace=False)
fn = [f"{k}_t{t}" for t in range(N_STEPS) for k in ("gwl", "delta", "msin", "mcos", "monsoon")] + [f"stn_{s}" for s in stn]
shap_out = {}
for name in GRIDS:
    mdl = ARR[f"{name}|retrain_train+tune"]["ens"].models[0]
    sv = shap.TreeExplainer(mdl).shap_values(Xte[sub], check_additivity=False)
    imp = np.abs(sv).mean(0); o = np.argsort(-imp)[:10]
    shap_out[name] = [(fn[i], float(imp[i])) for i in o]
    say("SHAP top5", name, shap_out[name][:5])
    if name == "RandomForest":
        plt.figure(figsize=(6, 4)); plt.barh([fn[i] for i in o[::-1]], imp[o[::-1]]); plt.xlabel("mean |SHAP| (m)")
        plt.title("SHAP top-10 (RF, n=150 test)"); plt.tight_layout(); plt.savefig(OUT + "/figures/shap_rf.png", dpi=150); plt.close()

# ------------------------------------------------------------------ 6. FIGURES + SAVE
k = "RandomForest|retrain_train+tune"; a = ARR[k]
plt.figure(figsize=(4.5, 4)); plt.scatter(yte, a["mte"], s=6); lim = [min(yte.min(), a["mte"].min()), max(yte.max(), a["mte"].max())]
plt.plot(lim, lim, "k--"); plt.xlabel("observed"); plt.ylabel("predicted (RF)"); plt.tight_layout(); plt.savefig(OUT + "/figures/pred_vs_obs_rf.png", dpi=150); plt.close()
plt.figure(figsize=(4.5, 4)); b = np.minimum((np.clip(a["cte"], 0, 1) * 10).astype(int), 9)
xs = [a["cte"][b == i].mean() for i in range(10) if (b == i).any()]; ys_ = [a["inside"][b == i].mean() for i in range(10) if (b == i).any()]
plt.plot([0, 1], [0, 1], "k--"); plt.plot(xs, ys_, "o-"); plt.xlabel("confidence"); plt.ylabel("empirical coverage"); plt.tight_layout()
plt.savefig(OUT + "/figures/reliability_rf.png", dpi=150); plt.close()
plt.figure(figsize=(4.5, 3)); plt.hist(a["Rte"], bins=30); plt.xlabel("risk R (test)"); plt.tight_layout(); plt.savefig(OUT + "/figures/risk_hist_rf.png", dpi=150); plt.close()

pd.DataFrame({"sid": W.loc[te, "sid"].values, "date": W.loc[te, "date"].values, "y": yte, "yhat": a["mte"], "sigma": a["ste"],
              "lo": a["lte"], "hi": a["ute"], "conf": a["cte"], "risk": a["Rte"], "RS": a["rs"], "risk_level": a["risk_lvl"],
              "decision": a["dec"], "ood": a["ood"]}).to_csv(OUT + "/trust_results_rf.csv", index=False)
W.drop(columns=[]).to_csv(OUT + "/window_index.csv", index=False)
metrics = dict(lineage=lineage, tuning=tuning_log, results=results, shap_top10=shap_out,
               versions=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                             sklearn=sklearn.__version__, xgboost=xgb.__version__, lightgbm=lgb.__version__, shap=shap.__version__),
               runtime_s=time.time() - T0)
json.dump(metrics, open(OUT + "/metrics.json", "w"), indent=1, default=str)
open(OUT + "/run_log.txt", "w").write("\n".join(LOG))

# ------------------------------------------------------------------ 7. PAPER-vs-RECOMPUTED CHECK
R = results["RandomForest|retrain_train+tune"]; X_ = results["XGBoost|retrain_train+tune"]; L_ = results["LightGBM|retrain_train+tune"]
tdx = lambda r, k: r["tdse"][k] if isinstance(r["tdse"], dict) else None
paper = [  # (label, paper value, recomputed)   -- risk labels now correctly aligned (paper: HIGH 77.3 / MOD 18.9 / LOW 3.8)
 ("stations after filter", 18, lineage["stations_kept"]),
 ("windows final", 4856, lineage["windows_final"]),
 ("test windows", 634, int(te.sum())),
 ("RF RMSE", 0.827, R["test"]["RMSE"]), ("XGB RMSE", 0.777, X_["test"]["RMSE"]), ("LGBM RMSE", 0.763, L_["test"]["RMSE"]),
 ("RF MAE", 0.546, R["test"]["MAE"]), ("XGB MAE", 0.501, X_["test"]["MAE"]), ("LGBM MAE", 0.484, L_["test"]["MAE"]),
 ("RF R2", 0.856, R["test"]["R2"]), ("XGB R2", 0.872, X_["test"]["R2"]), ("LGBM R2", 0.877, L_["test"]["R2"]),
 ("PICP (RF)", 0.973, R["tdse"]["PICP"]), ("MPIW (RF)", 3.155, R["tdse"]["MPIW"]),
 ("ECE (RF)", 0.262, R["tdse"]["ECE_calibrated_conf"]), ("NRS (RF)", 0.362, R["tdse"]["NRS"]),
 ("naive PICP", 0.976, R["tdse"]["naive_PICP"]), ("naive width", 3.309, R["tdse"]["naive_MPIW"]),
 ("width gain %", 4.7, R["tdse"]["width_gain_vs_naive_pct"]),
 ("risk HIGH %", 77.3, R["tdse"]["risk_split_pct"]["high"]), ("risk MODERATE %", 18.9, R["tdse"]["risk_split_pct"]["medium"]),
 ("risk LOW %", 3.8, R["tdse"]["risk_split_pct"]["low"]),
 ("sigma D_tune (0.472)", 0.472, R["sigma"]["mean_tune"]), ("sigma test (0.844)", 0.844, R["sigma"]["mean_test"]),
 ("OOD rate %", 15.6, R["ood"]["ood_rate_pct"]), ("MAE OOD", 1.060, R["ood"]["mae_ood"]), ("MAE in-dist", 0.451, R["ood"]["mae_in"]),
 ("OOD residual p (Welch t)", 1.7e-7, R["ood"]["welch_t_p"]),
 ("% OOD that are HIGH risk", 98.99, R["ood"]["pct_ood_that_are_high_risk"]),
 ("% non-OOD that are HIGH risk", 73.27, R["ood"]["pct_non_ood_that_are_high_risk"]),
 ("decisions changed by reliability %", 8.99, R["ood"]["reliability_decision_change_pct"]),
 ("interp holdout MAE", 0.37, lineage["interp_holdout_MAE_m"]),
 ("XGB ensemble sigma max (D_cal)", 0.0, X_.get("sigma_max_cal"))]
lines = ["| quantity | paper | recomputed | match(tol 2%) |", "|---|---|---|---|"]
for lab, pv, rv in paper:
    ok = rv is not None and abs(rv - pv) <= max(0.02 * abs(pv), 1e-6)
    lines.append(f"| {lab} | {pv} | {'n/a' if rv is None else format(float(rv), '.4g')} | {'YES' if ok else 'NO'} |")
open(OUT + "/paper_vs_recomputed.md", "w").write("\n".join(lines)); say("\n".join(lines))
say("TOP SHAP RF", shap_out["RandomForest"][0], "| DONE in", round(time.time() - T0), "s")
