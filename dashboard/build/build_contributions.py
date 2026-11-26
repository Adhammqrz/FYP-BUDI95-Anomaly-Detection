"""
build/build_contributions.py

Offline script. Per-transaction feature contributions for every High and Medium transaction.
For each behaviour feature, the feature is reset to its typical (eval median) value and the transaction is
re-scored by the three CRS models. Each model's raw score is put on a common scale (0 = median eval score,
1 = that model's top-1% threshold), so the drop does not saturate the way percentile ranks do at the top.
The contribution is the CRS-weighted drop; its share is the contribution divided by the sum of positive
contributions. One feature is changed at a time, so interactions between features are not shown.

LOF is refitted from lof_config.json (faster than loading the 278 MB lof_final.joblib from Git LFS); it is
deterministic, so the refit is checked against the stored scores before it is used.

Run from the dashboard folder (after build_dashboard_table.py):
    python build/build_contributions.py
"""
import sys, json, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor

sys.path.append(str(Path(__file__).resolve().parent.parent))
import configs as C


def main():
    t0 = time.time()
    feats = json.load(open(C.PREPROCESS_CONFIG))["feature_cols"]
    X_eval, X_train = np.load(C.X_EVAL), np.load(C.MODELS_DIR / "X_train_scaled.npy")
    sc = pd.read_csv(C.SCORES_EVAL)
    table = pd.read_parquet(C.TABLE_PATH)
    assert (table["transaction_id"].to_numpy() == sc["transaction_id"].to_numpy()).all()

    # 1. the three CRS models
    iso = joblib.load(C.MODELS_DIR / "IF" / "iso_final.pkl")
    if_idx = [feats.index(c) for c in json.load(open(C.MODELS_DIR / "IF" / "if_config.json"))["feature_cols"]]
    ocsvm = joblib.load(C.MODELS_DIR / "OCSVM" / "ocsvm_final.joblib")
    lof = LocalOutlierFactor(**json.load(open(C.MODELS_DIR / "LOF" / "lof_config.json"))["params"]).fit(X_train)
    scorers = {"IF": lambda X: -iso.score_samples(X[:, if_idx]),
               "LOF": lambda X: -lof.score_samples(X),
               "OCSVM": lambda X: -ocsvm.decision_function(X)}

    rng = np.random.default_rng(7)
    check = rng.choice(len(sc), 500, replace=False)
    for m, f in scorers.items():
        diff = np.abs(f(X_eval[check]) - sc[f"{C.PFX[m]}_raw"].to_numpy()[check]).max()
        assert diff < 1e-6, f"{m} does not reproduce the stored scores (max diff {diff})"
    print(f"models loaded and checked ({time.time() - t0:.0f}s)")

    # 2. perturb each behaviour feature of each flagged row to the eval median
    w = {m: C.WEIGHTS[m] for m in C.CRS_MODELS}
    scale = {}
    for m in C.CRS_MODELS:
        raw = sc[f"{C.PFX[m]}_raw"].to_numpy()
        q50, q99 = np.quantile(raw, [0.5, 0.99])
        scale[m] = (q50, q99 - q50)
    median = np.median(X_eval, axis=0)

    rows = np.flatnonzero((table["tier"] != "Low").to_numpy())
    fcols = [feats.index(f) for f in C.DEVIATION_FEATURES]
    Xp = np.repeat(X_eval[rows], len(fcols), axis=0)
    for k, j in enumerate(fcols):
        Xp[k::len(fcols), j] = median[j]
    contrib = np.zeros(len(Xp))
    for m in C.CRS_MODELS:
        q50, spread = scale[m]
        orig = (np.repeat(sc[f"{C.PFX[m]}_raw"].to_numpy()[rows], len(fcols)) - q50) / spread
        new = (scorers[m](Xp) - q50) / spread
        contrib += w[m] * (orig - new)

    out = pd.DataFrame({
        "transaction_id": np.repeat(table["transaction_id"].to_numpy()[rows], len(fcols)),
        "feature": np.tile(list(C.DEVIATION_FEATURES.values()), len(rows)),
        "contribution": contrib,
        "changed": (X_eval[rows][:, fcols] != median[fcols]).ravel(),
    })
    pos = out["contribution"].clip(lower=0).groupby(out["transaction_id"]).transform("sum")
    out["share"] = np.where(pos > 0, out["contribution"] / pos, 0.0)
    out.to_parquet(C.CONTRIB_PATH, index=False)
    top = out.loc[out.groupby("transaction_id")["contribution"].idxmax(), "feature"].value_counts()
    print(f"saved {C.CONTRIB_PATH} ({len(rows)} transactions x {len(fcols)} features, {time.time() - t0:.0f}s)")
    print("largest driver per transaction:\n", top.to_string())


if __name__ == "__main__":
    main()
