"""
build/build_evidence.py

Offline script. Writes the evidence tables for the "Models and CRS" page into dashboard/assets/evidence/.
Label-based results are recomputed here from the saved scores and the labels, with the same
label_metrics() as the notebooks (April = selection, May to July = test). Results that only exist as
notebook outputs (health checks, leave-one-model-out, rule families) are copied in the tables below.

Run from the dashboard folder:
    python build/build_evidence.py
"""
import sys
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.append(str(Path(__file__).resolve().parent.parent))
import configs as C

M = C.MODELS

# copied from the final model checks in IF_model, LOF_model, SVM_model and AE_model
HEALTH_CHECKS = pd.DataFrame([
    {"model": "IF", "setting": C.MODEL_INFO["IF"]["setting"], "stability": "0.794 (5 seeds)", "ks": 0.021,
     "static_rate_pct": 1.59, "rule_auc": 0.984, "rule_lift": 58},
    {"model": "LOF", "setting": C.MODEL_INFO["LOF"]["setting"], "stability": "0.911 (3 subsamples)", "ks": 0.015,
     "static_rate_pct": 1.46, "rule_auc": 0.984, "rule_lift": 54},
    {"model": "OCSVM", "setting": C.MODEL_INFO["OCSVM"]["setting"], "stability": "0.968 (3 subsamples)", "ks": 0.015,
     "static_rate_pct": 1.61, "rule_auc": 0.985, "rule_lift": 54},
    {"model": "AE", "setting": C.MODEL_INFO["AE"]["setting"], "stability": "0.713 (5 vs 5 seeds)", "ks": 0.013,
     "static_rate_pct": 1.47, "rule_auc": 0.953, "rule_lift": 41},
])

# copied from model_ensembling.ipynb, section 8 (best four-model rule, April PR-AUC)
LOMO = pd.DataFrame([
    {"models": "All four", "pr_auc": 0.552, "precision_1": 0.899, "f1_35": 0.515, "change": 0.000},
    {"models": "Without IF", "pr_auc": 0.550, "precision_1": 0.881, "f1_35": 0.521, "change": -0.002},
    {"models": "Without LOF", "pr_auc": 0.530, "precision_1": 0.890, "f1_35": 0.493, "change": -0.022},
    {"models": "Without OC-SVM", "pr_auc": 0.551, "precision_1": 0.872, "f1_35": 0.496, "change": -0.001},
    {"models": "Without AE", "pr_auc": 0.562, "precision_1": 0.899, "f1_35": 0.521, "change": 0.010},
])

# copied from model_ensembling.ipynb, section 6 (equal weights, April)
RULE_FAMILIES = pd.DataFrame([
    {"rule": "Mean of ranks", "roc_auc": 0.884, "pr_auc": 0.525, "precision_1": 0.862, "f1_35": 0.487},
    {"rule": "Highest rank (max)", "roc_auc": 0.894, "pr_auc": 0.556, "precision_1": 0.862, "f1_35": 0.529},
    {"rule": "Blend, alpha 0.5", "roc_auc": 0.889, "pr_auc": 0.540, "precision_1": 0.881, "f1_35": 0.510},
    {"rule": "Vote bonus", "roc_auc": 0.884, "pr_auc": 0.540, "precision_1": 0.890, "f1_35": 0.499},
])

# copied from model_ensembling.ipynb, sections 7, 9 and 12
ROBUSTNESS = pd.DataFrame([
    {"check": "Rules scored in the weight search", "value": "2,907 (67 within 0.005 of the best)"},
    {"check": "CRS beats LOF in 200 April resamples", "value": "99%"},
    {"check": "Lowest RED-list Jaccard after a +/-0.05 weight change", "value": "0.977"},
    {"check": "Injection recall @1%, strong / weak (CRS)", "value": "91.6% / 38.1%"},
    {"check": "Injection recall @1%, strong / weak (best single)", "value": "93.1% (OC-SVM) / 46.2% (LOF)"},
])


def label_metrics(y, s, budget=0.01):
    top = s >= np.quantile(s, 1 - budget)
    tp = int((top & (y == 1)).sum())
    p, r = tp / top.sum(), tp / y.sum()
    top35 = s >= np.quantile(s, 1 - 0.035)
    tp35 = int((top35 & (y == 1)).sum())
    p35, r35 = tp35 / top35.sum(), tp35 / y.sum()
    return {"roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s),
            "precision_1": p, "recall_1": r, "fpr_1": (top.sum() - tp) / (y == 0).sum(),
            "f1_35": 2 * p35 * r35 / (p35 + r35) if tp35 else 0.0}


def top_in(s, mask, budget=0.01):
    out = np.zeros(len(s), dtype=bool)
    out[mask] = s[mask] >= np.quantile(s[mask], 1 - budget)
    return out


def weight_alpha_search(sc, y, apr, alphas=(0.0, 0.25, 0.5), tol=0.005, best_single=0.5361):
    """April search over alpha and weights for the CRS models (same grid and pick rule as model_ensembling)."""
    models = C.CRS_MODELS
    r, ya = sc[[f"{C.PFX[m]}_norm" for m in models]].to_numpy()[apr], y[apr]
    crs = lambda a, w: (1 - a) * (r @ np.asarray(w)) + a * r.max(axis=1) + C.EPS * r.mean(axis=1)
    steps = np.round(np.arange(0.05, 0.86, 0.05), 2)
    grid = [w for w in itertools.product(steps, repeat=len(models)) if abs(sum(w) - 1) < 1e-9]
    g = pd.DataFrame([{"alpha": a, "w": w, **label_metrics(ya, crs(a, w))} for a in alphas for w in grid])

    ok = g[g["pr_auc"] > best_single]
    band = ok[ok["pr_auc"] >= ok["pr_auc"].max() - tol].copy()
    band["dist_equal"] = [np.abs(np.asarray(w) - 1 / len(models)).sum() for w in band["w"]]
    pick = band.sort_values(["alpha", "dist_equal"]).iloc[0]

    equal = (1 / len(models),) * len(models)
    rows = []
    for a in alphas:
        rows.append({"alpha": a, "w": equal, "role": "Equal weights", **label_metrics(ya, crs(a, equal))})
        rows.append({**g.loc[g.loc[g["alpha"] == a, "pr_auc"].idxmax()], "role": "Best at this alpha"})
    rows.append({**pick.drop("dist_equal"), "role": "Chosen (CRS)"})

    d = pd.DataFrame(rows)
    d["weights"] = [" / ".join(f"{v:.2f}" for v in w) for w in d["w"]]
    d["in_band"] = d["alpha"].map(band["alpha"].value_counts()).fillna(0).astype(int)
    return d[["alpha", "weights", "role", "roc_auc", "pr_auc", "precision_1", "f1_35", "in_band"]]


def main():
    out = C.EVIDENCE_DIR
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*"):
        old.unlink()

    sc = pd.read_csv(C.SCORES_EVAL)
    ids = np.load(C.IDS_EVAL, allow_pickle=True)
    raw = pd.read_csv(C.EVAL_RAW).set_index("transaction_id").loc[ids].reset_index()
    lab = pd.read_csv(C.LABELS_PATH).set_index("transaction_id").loc[ids].reset_index()
    y = lab["is_anomaly"].to_numpy()
    month = pd.to_datetime(raw["transaction_timestamp"]).dt.month.to_numpy()
    splits = {"April (selection)": month == 4, "May to July (test)": month >= 5}

    ranks = sc[[f"{C.PFX[m]}_norm" for m in M]].to_numpy()
    equal = 0.75 * ranks.mean(axis=1) + 0.25 * ranks.max(axis=1) + C.EPS * ranks.mean(axis=1)
    scores = {C.MODEL_INFO[m]["name"]: sc[f"{C.PFX[m]}_raw"].to_numpy() for m in M}
    scores["Equal-weight blend"] = equal
    scores["CRS (final)"] = sc["crs_raw"].to_numpy()

    # 1. label metrics per split
    rows = []
    for split, m in splits.items():
        for name, s in scores.items():
            rows.append({"split": split, "model": name, **label_metrics(y[m], s[m])})
    metrics = pd.DataFrame(rows).round(4)
    metrics.to_csv(out / "metrics.csv", index=False)

    # 2. existing rules vs the CRS (same months, labels)
    rule_any = raw[list(C.RULE_COLS)].astype(bool).any(axis=1).to_numpy()
    rows = []
    for split, m in splits.items():
        crs_top = top_in(scores["CRS (final)"], m)
        for name, f in [("Existing rules (any rule fires)", rule_any & m), ("CRS top 1%", crs_top)]:
            tp = int((f & (y == 1)).sum())
            rows.append({"split": split, "approach": name, "alerts": int(f.sum()), "caught": tp,
                         "precision": tp / f.sum(), "recall": tp / y[m].sum()})
        both = rule_any & m & crs_top & (y == 1)
        rows.append({"split": split, "approach": "Anomalies caught by the CRS but by no rule",
                     "alerts": np.nan, "caught": int((crs_top & ~rule_any & (y == 1)).sum()),
                     "precision": np.nan, "recall": np.nan})
        rows.append({"split": split, "approach": "Anomalies caught by both", "alerts": np.nan,
                     "caught": int(both.sum()), "precision": np.nan, "recall": np.nan})
    pd.DataFrame(rows).round(4).to_csv(out / "rules_vs_crs.csv", index=False)

    # 3. April recall by anomaly type
    apr = splits["April (selection)"]
    pos = apr & (y == 1)
    tops = {C.MODEL_INFO[m]["name"]: top_in(scores[C.MODEL_INFO[m]["name"]], apr) for m in M}
    tops["CRS (final)"] = top_in(scores["CRS (final)"], apr)
    tops["Any model"] = np.column_stack([tops[C.MODEL_INFO[m]["name"]] for m in M]).any(axis=1)
    tops["Existing rules"] = rule_any
    types = lab.loc[pos, "anomaly_type"]
    rec = pd.DataFrame({k: pd.Series(v[pos], index=types.index).groupby(types).mean() * 100 for k, v in tops.items()})
    rec.insert(0, "n", types.value_counts())
    rec.round(1).reset_index().rename(columns={"index": "anomaly_type"}).to_csv(out / "recall_by_type.csv", index=False)

    # 4. May to July capture by type and severity (CRS and rules)
    tst = splits["May to July (test)"]
    crs_top = top_in(scores["CRS (final)"], tst)
    d = lab[tst & (y == 1)].assign(crs=crs_top[tst & (y == 1)], rules=rule_any[tst & (y == 1)])
    cap = d.groupby(["anomaly_type", "severity"]).agg(n=("crs", "size"), crs_pct=("crs", "mean"), rules_pct=("rules", "mean"))
    cap[["crs_pct", "rules_pct"]] *= 100
    cap.round(1).reset_index().to_csv(out / "test_capture.csv", index=False)

    # 5. overlap on eval
    flags = pd.DataFrame({m: sc[f"{C.PFX[m]}_flag"].astype(bool) for m in M})
    pairs = [(a, b) for i, a in enumerate(M) for b in M[i + 1:]]
    pd.DataFrame([{"pair": f"{C.MODEL_INFO[a]['name']} + {C.MODEL_INFO[b]['name']}",
                   "spearman": sc[f"{C.PFX[a]}_raw"].corr(sc[f"{C.PFX[b]}_raw"], method="spearman"),
                   "shared_alerts": int((flags[a] & flags[b]).sum()),
                   "jaccard": (flags[a] & flags[b]).sum() / (flags[a] | flags[b]).sum()} for a, b in pairs]) \
        .round(3).to_csv(out / "overlap_pairs.csv", index=False)

    # 6. weight and alpha choice (April)
    weight_alpha_search(sc, y, apr).round(4).to_csv(out / "weight_alpha.csv", index=False)

    # 7. copied tables
    HEALTH_CHECKS.to_csv(out / "health_checks.csv", index=False)
    LOMO.to_csv(out / "lomo.csv", index=False)
    RULE_FAMILIES.to_csv(out / "rule_families.csv", index=False)
    ROBUSTNESS.to_csv(out / "robustness.csv", index=False)

    print(metrics.round(3).to_string(index=False))
    print(pd.read_csv(out / "rules_vs_crs.csv").to_string(index=False))
    print(pd.read_csv(out / "recall_by_type.csv").to_string(index=False))


if __name__ == "__main__":
    main()
