"""Validated improvement experiment: selection on D_tune ONLY, test scored once at the end.
Not a replacement for the paper's results; a follow-up experiment on the rebuilt data.
Run from the GWL_Reproduction folder:
  python improve_validated.py --raw_a "<1950_1990.csv>" --raw_b "<1991_2020.csv>"
"""
import sys, os, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
_ap = argparse.ArgumentParser(); _ap.add_argument("--raw_a", required=True); _ap.add_argument("--raw_b", required=True)
_ap.add_argument("--out", default=os.path.join(HERE, "outputs_improve")); _a = _ap.parse_args()
sys.argv = ["x", "--raw_a", _a.raw_a, "--raw_b", _a.raw_b, "--out", _a.out]
exec(open(os.path.join(HERE, "reproduce_all_v2.py")).read().split("# ------------------------------------------------------------------ 3. MODELS")[0])
from sklearn.ensemble import ExtraTreesRegressor
last = lambda Xs: Xs[:,55]
def cands():
    for tgt in ("level","delta"):
        for name,mk in {
          "RF":lambda s:RandomForestRegressor(n_estimators=300,min_samples_leaf=2,max_features="sqrt",random_state=s,n_jobs=2),
          "ET":lambda s:ExtraTreesRegressor(n_estimators=300,min_samples_leaf=2,max_features="sqrt",random_state=s,n_jobs=2),
          "ET_full":lambda s:ExtraTreesRegressor(n_estimators=300,min_samples_leaf=1,max_features=0.5,random_state=s,n_jobs=2),
          "XGB":lambda s:xgb.XGBRegressor(max_depth=3,learning_rate=0.1,n_estimators=200,subsample=0.8,colsample_bytree=0.8,random_state=s,n_jobs=2,verbosity=0),
          "LGBM":lambda s:lgb.LGBMRegressor(max_depth=3,learning_rate=0.1,n_estimators=200,min_child_samples=5,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=s,n_jobs=2,verbose=-1)}.items():
            yield f"{name}|{tgt}",mk,tgt
def fit_pred(mk,tgt,Xa,ya,Xb,seeds=(42,43,44)):
    t = ya-last(Xa) if tgt=="delta" else ya
    p = np.mean([mk(s).fit(Xa,t).predict(Xb) for s in seeds],axis=0)
    return p+last(Xb) if tgt=="delta" else p
rows=[]
for nm,mk,tgt in cands():
    rows.append((rmse(ytu,fit_pred(mk,tgt,Xtr,ytr,Xtu)),nm))   # train-only fit, D_tune score
rows.sort(); print("D_tune ranking (train-only fit):"); [print(f"  {r:.4f}  {n}") for r,n in rows]
print("D_tune persistence:",round(rmse(ytu,last(Xtu)),4))
best=rows[0][1]; mk,tgt=[(m,t) for n,m,t in cands() if n==best][0]
# final: refit on Train+D_tune (D_cal untouched), test scored ONCE
p=fit_pred(mk,tgt,np.vstack([Xtr,Xtu]),np.r_[ytr,ytu],Xte)
print(f"\nSELECTED on D_tune: {best}")
print("TEST (scored once):",{"RMSE":round(rmse(yte,p),4),"MAE":round(float(mean_absolute_error(yte,p)),4),"R2":round(float(r2_score(yte,p)),4)})
print("TEST persistence baseline:",round(rmse(yte,last(Xte)),4)," paper RF 0.827 / XGB 0.777 / LGBM 0.763 (n_test differs: 618 vs 634)")
