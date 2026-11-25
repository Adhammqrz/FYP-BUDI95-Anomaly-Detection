"""
build/build_evidence.py

Offline script. Writes the evidence tables for the "Models and CRS" page into dashboard/assets/evidence/.
Everything that can be recomputed from the saved model files is recomputed here (injection recall and AUC,
leave-one-out, weight candidates, overlap). Diagnostics that only exist as notebook outputs are copied
in MODEL_DIAGNOSTICS and RULE_COMPARE below.

Run from the dashboard folder:
    python build/build_evidence.py
"""
import sys, shutil
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
import configs as C

M = C.MODELS
HEADLINE_EXCLUDE = ["ehailing_high_util"]          # utilisation is not a model input
DESIGN_SEEDS, TEST_SEED = [101, 102], 103

# copied from the notebook outputs (IF_model, LOF_model, SVM_model, AE_model)
MODEL_DIAGNOSTICS = pd.DataFrame([
    {"model": "IF", "features": "14 selected", "setting": "500 trees",
     "static_rate_pct": 7.71, "ks": 0.248, "iqr_expansion": 1.25, "stability": "Seed Jaccard 0.714",
     "drivers": "speed, gap, stations", "catches": "Long jumps, high speed"},
    {"model": "LOF", "features": "34", "setting": "k = 350, Euclidean, novelty",
     "static_rate_pct": 4.55, "ks": 0.184, "iqr_expansion": 1.69, "stability": "Deterministic",
     "drivers": "gap, speed, quota util", "catches": "Rapid refills, high speed"},
    {"model": "OCSVM", "features": "34 (binary flags weighted 0.5)", "setting": "RBF, gamma 0.3x scale, 5 subsample models",
     "static_rate_pct": 6.35, "ks": 0.061, "iqr_expansion": 1.07, "stability": "Subsample Jaccard 0.895",
     "drivers": "stations, quota exhausted", "catches": "Heavy quota users, many stations"},
    {"model": "AE", "features": "34", "setting": "34-32-16-8-16-32-34, 10-seed average",
     "static_rate_pct": 5.13, "ks": 0.210, "iqr_expansion": 1.78, "stability": "Ensemble Jaccard 0.515",
     "drivers": "stations, quota util", "catches": "Quota stress, unusual combinations"},
])

# copied from model_ensembling.ipynb (step 3, design seeds 101-102)
RULE_COMPARE = pd.DataFrame([
    {"rule": "mean",       "how": "average of the four ranks",                     "weak_recall": 29.3, "strong_recall": 59.8, "J": 0.944, "verdict": "kept"},
    {"rule": "max",        "how": "highest of the four ranks",                     "weak_recall": 27.5, "strong_recall": 32.9, "J": 0.938, "verdict": "kept as the max term"},
    {"rule": "blend",      "how": "half mean, half max",                           "weak_recall": 28.3, "strong_recall": 55.1, "J": 0.946, "verdict": "kept"},
    {"rule": "grouped",    "how": "OC-SVM and AE merged first",                    "weak_recall": 23.3, "strong_recall": 45.0, "J": 0.929, "verdict": "rejected"},
    {"rule": "vote_bonus", "how": "mean plus a bonus per model that flags the row", "weak_recall": 23.1, "strong_recall": 36.8, "J": 0.942, "verdict": "rejected"},
])

CANDIDATES = {
    "Final [0.15, 0.30, 0.15, 0.40]":        [0.15, 0.30, 0.15, 0.40],
    "[0.15, 0.30, 0.20, 0.35]":              [0.15, 0.30, 0.20, 0.35],
    "Earlier pick [0.20, 0.30, 0.15, 0.35]": [0.20, 0.30, 0.15, 0.35],
    "Equal [0.25 each]":                     [0.25, 0.25, 0.25, 0.25],
}
BEST_J = 0.961                                      # best valid rule in the weight search (notebook step 4)


def crs(ranks, w, alpha):
    w = np.asarray(w, float) / np.sum(w)
    return (1 - alpha) * (ranks @ w) + alpha * ranks.max(axis=1) + C.EPS * ranks.mean(axis=1)


def pct_in(ref_sorted, x):
    return np.searchsorted(ref_sorted, x, side="right") / len(ref_sorted)


def main():
    out = C.EVIDENCE_DIR
    out.mkdir(parents=True, exist_ok=True)

    sc = pd.read_csv(C.SCORES_EVAL)
    clean = sc[[f"{C.PFX[m]}_norm" for m in M]].to_numpy()
    flags = pd.DataFrame({m: sc[f"{C.PFX[m]}_flag"].astype(bool) for m in M})
    inj = pd.concat([pd.read_csv(C.INJECTED_SCORES).assign(set="weak"),
                     pd.read_csv(C.INJECTED_SCORES_STRONG).assign(set="strong")], ignore_index=True)
    inj_r = inj[[f"{m}_pct" for m in M]].to_numpy()

    def score_rule(w, alpha, seeds):
        c = crs(clean, w, alpha)
        ref, thr = np.sort(c), np.quantile(c, C.BUDGET_Q)
        d = inj[inj.inj_seed.isin(seeds)].copy()
        v = crs(inj_r[d.index], w, alpha)
        d["auc"], d["hit"] = pct_in(ref, v), v >= thr
        return d

    def macro(d):
        d = d[~d.inj_type.isin(HEADLINE_EXCLUDE)]
        g = d.groupby(["set", "inj_type", "inj_seed"])[["auc", "hit"]].mean().groupby("set").mean()
        return {"weak_auc": g.loc["weak", "auc"], "weak_recall": g.loc["weak", "hit"] * 100,
                "strong_auc": g.loc["strong", "auc"], "strong_recall": g.loc["strong", "hit"] * 100}

    def single(m, seeds):
        d = inj[inj.inj_seed.isin(seeds)].copy()
        d["auc"], d["hit"] = d[f"{m}_pct"], d[f"{m}_flag"].astype(bool)
        return d

    # 1. held-out seed 103: single models, equal weights, final CRS, oracle
    rows = [{"rule": C.MODEL_INFO[m]["name"], **macro(single(m, [TEST_SEED]))} for m in M]
    rows.append({"rule": "Equal weights", **macro(score_rule([0.25] * 4, 0.25, [TEST_SEED]))})
    rows.append({"rule": "Final CRS", **macro(score_rule([C.WEIGHTS[m] for m in M], C.ALPHA, [TEST_SEED]))})
    d = inj[(inj.inj_seed == TEST_SEED) & ~inj.inj_type.isin(HEADLINE_EXCLUDE)]
    hit = d[[f"{m}_flag" for m in M]].astype(bool).any(axis=1)
    orc = hit.groupby([d["set"], d["inj_type"]]).mean().groupby("set").mean() * 100
    rows.append({"rule": "Any model flags it (oracle)", "weak_recall": orc["weak"], "strong_recall": orc["strong"]})
    test = pd.DataFrame(rows).round(3)
    test.to_csv(out / "seed103_test.csv", index=False)

    # 2. recall by anomaly type on seed 103
    per = {m: single(m, [TEST_SEED]).groupby(["set", "inj_type"])["hit"].mean() * 100 for m in M}
    per["CRS"] = score_rule([C.WEIGHTS[m] for m in M], C.ALPHA, [TEST_SEED]).groupby(["set", "inj_type"])["hit"].mean() * 100
    rec = pd.DataFrame(per).round(1).reset_index().rename(columns={"inj_type": "anomaly_type"})
    rec.to_csv(out / "recall_by_type.csv", index=False)

    # 3. leave-one-model-out (equal weights, alpha 0.25, design seeds)
    lomo = pd.read_csv(C.TESTING_DIR / "step5_lomo_macro.csv")
    lomo = lomo[lomo.ref_rule == "equal_a0.25"].set_index("variant")
    full = lomo.loc["full"]
    loo = pd.DataFrame([{"removed_model": v.replace("drop_", "").replace("_", " + "),
                         "weak_recall_drop": round(full.weak_rec - r.weak_rec, 2),
                         "strong_recall_drop": round(full.strong_rec - r.strong_rec, 2)}
                        for v, r in lomo.drop(index="full").iterrows()])
    loo.to_csv(out / "loo_drops.csv", index=False)

    # 4. weight candidates: injection metric (design seeds) and real-data retention
    n_models = flags.sum(axis=1)
    cohorts = {f"{m}_only": flags[m] & (n_models == 1) for m in M}
    rows = []
    for name, w in CANDIDATES.items():
        r = macro(score_rule(w, C.ALPHA, DESIGN_SEEDS))
        c = crs(clean, w, C.ALPHA)
        top = c >= np.quantile(c, C.BUDGET_Q)
        J = (r["weak_auc"] + r["strong_auc"]) / 2
        rows.append({"candidate": name, "J": round(J, 4), "inside_tolerance": J >= BEST_J - 0.01,
                     "weak_recall": round(r["weak_recall"], 1), "strong_recall": round(r["strong_recall"], 1),
                     **{f"kept_{k}_pct": round(top[v.to_numpy()].mean() * 100, 1) for k, v in cohorts.items()}})
    pd.DataFrame(rows).to_csv(out / "weight_candidates.csv", index=False)

    # 5. overlap on real eval data
    votes = n_models[n_models > 0].value_counts().sort_index()
    pd.DataFrame({"votes": votes.index, "rows": votes.values}).to_csv(out / "overlap_votes.csv", index=False)
    pairs = [(a, b) for i, a in enumerate(M) for b in M[i + 1:]]
    pd.DataFrame([{"pair": f"{a} + {b}", "shared_rows": int((flags[a] & flags[b]).sum())} for a, b in pairs]) \
        .to_csv(out / "overlap_pairs.csv", index=False)

    # 6. static tables and the weight-search figure
    MODEL_DIAGNOSTICS.to_csv(out / "model_diagnostics.csv", index=False)
    RULE_COMPARE.to_csv(out / "rule_compare.csv", index=False)
    png = C.TESTING_DIR / "step4_weight_sensitivity.png"
    if png.exists():
        shutil.copy(png, out / "weight_sensitivity.png")
    for old in ["weights_compare.csv"]:
        (out / old).unlink(missing_ok=True)

    print(test.to_string(index=False))
    print(rec.to_string(index=False))
    print(loo.to_string(index=False))
    print(pd.read_csv(out / "weight_candidates.csv").to_string(index=False))
    print(votes.to_dict())


if __name__ == "__main__":
    main()
