Evidence files for the "Models and CRS" page. Regenerate them with:
    python build/build_evidence.py        (run from the dashboard folder)

Recomputed from models/ and models/injection_testing/:
seed103_test.csv       rule, weak_auc, weak_recall, strong_auc, strong_recall   (held-out injection seed 103)
recall_by_type.csv     set, anomaly_type, IF, LOF, OCSVM, AE, CRS              (recall in %, seed 103)
loo_drops.csv          removed_model, weak_recall_drop, strong_recall_drop     (equal weights, alpha 0.25)
weight_candidates.csv  candidate, J, inside_tolerance, recalls, real-data cohort retention
overlap_votes.csv      votes, rows                                             (rows flagged by 1, 2, 3, 4 models)
overlap_pairs.csv      pair, shared_rows
weight_sensitivity.png copied from models/injection_testing/step4_weight_sensitivity.png

Copied from the notebook outputs (edit in build_evidence.py if the notebooks change):
model_diagnostics.csv  per-model static rate, KS, IQR, stability, drivers
rule_compare.csv       mean, max, blend, grouped, vote_bonus on the design seeds
