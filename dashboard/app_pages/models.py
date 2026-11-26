import streamlit as st

import configs as C
from utils import page_header, load_evidence, metric_bar, recall_type_chart, weights_chart

page_header("Models and CRS", "Objective 2: the unsupervised models and the Composite Risk Score. Models were "
            "trained without labels; labels were used only to choose settings (April) and to test once (May to July).")

metrics = load_evidence("metrics")
rules = load_evidence("rules_vs_crs")
rec = load_evidence("recall_by_type")
cap = load_evidence("test_capture")
test = metrics[metrics["split"].str.startswith("May")].set_index("model")
crs, best = test.loc["CRS (final)"], test.drop(index=["CRS (final)", "Equal-weight blend"])

with st.container(horizontal=True):
    st.metric("Test PR-AUC (CRS)", f"{crs['pr_auc']:.3f}", f"{crs['pr_auc'] - best['pr_auc'].max():+.3f} vs best single",
              border=True)
    st.metric("Test precision @1% (CRS)", f"{crs['precision_1']:.1%}", border=True)
    st.metric("Test false-positive rate @1%", f"{crs['fpr_1']:.2%}", border=True)
    st.metric("Random PR-AUC (anomaly rate)", "0.035", border=True)

how, perf, cov, rvc, design, limits = st.tabs(["How it works", "Performance", "Coverage by type",
                                               "Rules vs CRS", "Design choices", "Limitations"])

with how:
    st.mermaid_chart("""
flowchart LR
  A[Transactions] --> B[34 behaviour features]
  B --> IF[Isolation Forest]
  B --> LOF[Local Outlier Factor]
  B --> SVM[One-Class SVM]
  IF --> R[Percentile ranks]
  LOF --> R
  SVM --> R
  R --> CRS[Composite Risk Score]
  CRS --> T{Top 1%?}
  T -->|yes| H[High: auditor review]
  T -->|no| M[Medium or Low]
  H --> X[Explanation + decision]
""", alt="Pipeline from transactions through three models and the CRS to auditor review")
    cols = st.columns(len(C.MODELS))
    for col, m in zip(cols, C.MODELS):
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{C.MODEL_INFO[m]['name']}**")
            if m not in C.CRS_MODELS:
                st.badge("Tested, not in the CRS", color="gray")
            st.caption(C.MODEL_INFO[m]["how"])
            st.caption(f"Setting: {C.MODEL_INFO[m]['setting']}")
    left, right = st.columns([2, 3])
    left.plotly_chart(weights_chart())
    with right.container(border=True):
        st.markdown("**The CRS formula**")
        st.latex(r"CRS = (1-\alpha)\sum_i w_i \cdot rank_i + \alpha \cdot \max_i rank_i,\quad \alpha = 0.5")
        st.write("Each model's score becomes a percentile rank inside eval, so the models share one scale. "
                 "The weighted mean rewards agreement; the max term keeps a strong alert raised by one model.")
        st.write("Tiers: **High** = CRS top 1% (429 alerts, must be reviewed); **Medium** = flagged by at least "
                 "one model but not High (watchlist); **Low** = everything else.")

with perf:
    show = metrics.rename(columns={"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "precision_1": "Precision @1%",
                                   "recall_1": "Recall @1%", "fpr_1": "FPR @1%", "f1_35": "F1 @3.5%"})
    st.plotly_chart(metric_bar(metrics, "pr_auc", "PR-AUC"))
    st.dataframe(show, hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.3f") for c in
                                                       ["ROC-AUC", "PR-AUC", "Precision @1%", "Recall @1%", "F1 @3.5%"]}
                 | {"FPR @1%": st.column_config.NumberColumn(format="%.4f"), "split": "Months", "model": "Model"})
    st.caption("Recall @1% is capped at about 0.29 because 429 alerts is fewer than the number of anomalies. "
               "Every model keeps its April level on the test months, so the choices made on April hold.")
    st.markdown("**Health checks on each final model**")
    st.dataframe(load_evidence("health_checks"), hide_index=True,
                 column_config={"model": "Model", "setting": "Setting", "stability": "Top-1% Jaccard",
                                "ks": "KS train vs eval", "static_rate_pct": "Static threshold flags (%)",
                                "rule_auc": "AUC vs impossible travel", "rule_lift": "Impossible-travel lift (x)"})

with cov:
    st.plotly_chart(recall_type_chart(rec, ["Isolation Forest", "Local Outlier Factor", "One-Class SVM",
                                            "Autoencoder", "CRS (final)", "Any model"]))
    st.caption("Each model has its own strengths; together they reach 40% of April anomalies against 29% for the "
               "best single model, which is why they are combined.")
    st.markdown("**May to July: share of each anomaly type inside the CRS top 1%**")
    st.dataframe(cap, hide_index=True,
                 column_config={"anomaly_type": "Anomaly type", "severity": "Severity", "n": "Anomalies",
                                "crs_pct": st.column_config.ProgressColumn("CRS caught (%)", min_value=0, max_value=100, format="%.1f"),
                                "rules_pct": st.column_config.ProgressColumn("Rules caught (%)", min_value=0, max_value=100, format="%.1f")})

with rvc:
    st.write("Objective 1 asks for the limits of the current controls. The existing rules are fixed thresholds; "
             "here they are compared with the CRS on the same labelled months.")
    st.dataframe(rules, hide_index=True,
                 column_config={"split": "Months", "approach": "Approach", "alerts": "Alerts", "caught": "Anomalies caught",
                                "precision": st.column_config.NumberColumn("Precision", format="%.2f"),
                                "recall": st.column_config.NumberColumn("Recall", format="%.2f")})
    st.plotly_chart(recall_type_chart(rec, ["Existing rules", "CRS (final)"]), key="rvc_chart")
    st.info("The rules raise about twice as many alerts, and about 40% of them are normal transactions. "
            "The CRS raises half as many at about 90% precision, and catches anomalies that no rule describes "
            "(night bulk especially). The two are complementary: rules for known patterns, the CRS for new ones.",
            title="What this shows", icon=":material/lightbulb:")

with design:
    st.markdown("**Rule families (equal weights, April PR-AUC)**")
    st.dataframe(load_evidence("rule_families"), hide_index=True,
                 column_config={"rule": "Rule", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
                                "precision_1": "Precision @1%", "f1_35": "F1 @3.5%"})
    st.markdown("**Leave one model out (April PR-AUC)**")
    st.dataframe(load_evidence("lomo"), hide_index=True,
                 column_config={"models": "Models", "pr_auc": "PR-AUC", "precision_1": "Precision @1%",
                                "f1_35": "F1 @3.5%", "change": st.column_config.NumberColumn("Change", format="%+.3f")})
    st.caption("Removing the Autoencoder raised April PR-AUC by 0.010 (more than the 0.005 drop rule), so it was "
               "dropped and the weights re-searched on the other three. LOF is the most important model.")
    st.markdown("**Robustness**")
    st.dataframe(load_evidence("robustness"), hide_index=True, column_config={"check": "Check", "value": "Result"})
    st.markdown("**Model overlap on eval**")
    st.dataframe(load_evidence("overlap_pairs"), hide_index=True,
                 column_config={"pair": "Pair", "spearman": "Spearman", "shared_alerts": "Shared alerts (of 429)",
                                "jaccard": "Jaccard"})

with limits:
    for text in [
        "The data and labels are synthetic and follow the generator's own anomaly definitions, so results show how "
        "well these patterns are found, not real-world fraud rates.",
        "Quota draining and card sharing are spread over many normal-looking transactions; row-level models catch "
        "few of them. User-level features are the next step.",
        "The CRS trades some per-type recall for precision: on April it catches fewer card-sharing, border-smuggling "
        "and night-bulk anomalies than the best single model for each type.",
        "Isolation Forest and One-Class SVM overlap heavily, so each adds little on its own.",
        "The system supports post-transaction audit only; it does not block payments in real time.",
    ]:
        st.markdown(f"- {text}")
