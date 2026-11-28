# What did Agentic_DMC solve? Honest baselines on the SpectroFood mushroom data.
import sys, json, numpy as np, pandas as pd
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GridSearchCV, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error

m = pd.read_csv(sys.argv[1], encoding="utf-8-sig")
bands = [c for c in m.columns if c not in ("Mush No", "Dry matter")]
X = m[bands].values.astype(float); y = m["Dry matter"].values.astype(float)
stage = np.repeat(np.arange(5), 50)  # blocks of 50 = drying stages

def snv_sg1(X):
    Z = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    return savgol_filter(Z, 11, 2, deriv=1, axis=1)

def rep(name, yt, yp, extra=None):
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    within = [r2_score(yt[stage == s], yp[stage == s]) for s in range(5)]
    out = {"model": name, "R2": round(r2_score(yt, yp), 4), "RMSE": round(rmse, 4),
           "RPD": round(float(np.std(yt, ddof=1) / rmse), 2), "within_stage_R2": [round(w, 2) for w in within]}
    if extra: out.update(extra)
    print(json.dumps(out)); return out

res = []
# 1. Stage oracle: predict each mushroom as its stage's mean (out of fold).
kf = KFold(5, shuffle=True, random_state=42)
p = np.zeros_like(y)
for tr, te in kf.split(X):
    for s in range(5):
        p[te[stage[te] == s]] = y[tr[stage[tr] == s]].mean()
res.append(rep("stage-mean oracle (knows the drying stage)", y, p))

# 2-4. Nested CV: inner search, outer 5-fold, repeated 3 seeds.
cands = {
    "PLSR raw (LV 1-30)": (lambda X: X, PLSRegression(scale=False), {"n_components": list(range(1, 31))}),
    "PLSR snv_sg1 (LV 1-30)": (snv_sg1, PLSRegression(scale=False), {"n_components": list(range(1, 31))}),
    "SVR snv_sg1": (snv_sg1, make_pipeline(StandardScaler(), SVR()),
                    {"svr__C": [1, 10, 100], "svr__gamma": ["scale", 1e-3, 1e-4], "svr__epsilon": [0.01, 0.03]}),
}
for name, (prep, est, grid) in cands.items():
    Xp = prep(X); preds = []
    for seed in (0, 1, 2):
        inner = GridSearchCV(est, grid, cv=KFold(5, shuffle=True, random_state=100 + seed),
                             scoring="neg_root_mean_squared_error", n_jobs=-1)
        preds.append(cross_val_predict(inner, Xp, y, cv=KFold(5, shuffle=True, random_state=seed)).ravel())
    r2s = [r2_score(y, q) for q in preds]
    res.append(rep(name, y, np.mean(preds, 0), {"R2_per_seed": [round(v, 4) for v in r2s]}))

# 5. Extrapolation: leave one drying stage out (PLSR snv_sg1, LV tuned inside).
Xp = snv_sg1(X); p = np.zeros_like(y)
for s in range(5):
    tr, te = stage != s, stage == s
    g = GridSearchCV(PLSRegression(scale=False), {"n_components": list(range(1, 31))},
                     cv=KFold(5, shuffle=True, random_state=0), scoring="neg_root_mean_squared_error").fit(Xp[tr], y[tr])
    p[te] = g.predict(Xp[te]).ravel()
rmse_by = {int(s): round(float(np.sqrt(mean_squared_error(y[stage == s], p[stage == s]))), 4) for s in range(5)}
res.append(rep("PLSR snv_sg1, leave one stage out", y, p, {"RMSE_per_left_out_stage": rmse_by}))
json.dump(res, open(sys.argv[2], "w"), indent=2)
