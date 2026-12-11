import streamlit as st

import configs as C
from utils import page_header, load_evidence, metric_bar, recall_type_chart, weights_chart

page_header("Models and CRS", "Performances of the unsupervised models and the Composite Risk Score. Models were "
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
    st.metric("Test ROC-AUC (CRS)", f"{crs['roc_auc']:.3f}", f"{crs['roc_auc'] - best['roc_auc'].max():+.3f} vs best single",
              border=True)
    st.metric("Test precision @1% (CRS)", f"{crs['precision_1']:.3f}", f"{crs['precision_1'] - best['precision_1'].max():+.3f} vs best single",
              border=True)
    st.metric("Test recall @1% (CRS)", f"{crs['recall_1']:.2%}", f"{crs['recall_1'] - best['recall_1'].max():+.3f} vs best single",
              border=True)
    st.metric("Test F1 @3.5% (CRS)", f"{crs['f1_35']:.3f}", f"{crs['f1_35'] - best['f1_35'].max():+.3f} vs best single",
              border=True)

how, perf, cov, rvc, design, limits = st.tabs(["How it works", "Performance", "Coverage by type",
                                               "Rules vs CRS", "CRS Design choices", "Limitations"])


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
    st.plotly_chart(metric_bar(metrics, "pr_auc", "PR-AUC"))
    perf_labels = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "precision_1": "Precision @1%", "recall_1": "Recall @1%",
                   "f1_35": "F1 @3.5%"}
    perf_config = {"model": "Model"} | {c: st.column_config.NumberColumn(l, format="%.3f") for c, l in perf_labels.items()}
    for title, split in [("Selection (April)", "April"), ("Test (May to July)", "May")]:
        st.markdown(f"**{title}**")
        st.dataframe(metrics.loc[metrics["split"].str.startswith(split), ["model", *perf_labels]], hide_index=True,
                     column_config=perf_config)
    st.caption("Recall @1% is capped at about 0.29 because 429 alerts is fewer than the number of anomalies. "
               "Every model keeps its April level on the test months, so the choices made on April hold.")

    st.markdown("**Health checks on each final model**")
    st.dataframe(load_evidence("health_checks")[["model", "setting", "stability", "static_rate_pct", "rule_auc", "rule_lift"]],
                 hide_index=True,
                 column_config={"model": "Model", "setting": "Setting", "stability": "Stability (Jaccard)",
                                "static_rate_pct": st.column_config.NumberColumn("Static flags (%)", format="%.2f"),
                                "rule_auc": st.column_config.NumberColumn("Rule AUC", format="%.3f"),
                                "rule_lift": st.column_config.NumberColumn("Rule lift (x)", format="%d")})
    st.caption("Stability: overlap of the top-1% alerts across seeds or subsamples (target > 0.70).")
    st.caption( "Static flags: share of eval flagged by the training threshold; above 1% supports the dynamic top 1%.")
    st.caption("Rule AUC and lift: agreement with the impossible-travel rule (> 130 km/h), which the models never saw.")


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
    st.write("The existing rules are fixed thresholds; "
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
    st.markdown("**Model overlap on eval**")
    st.dataframe(load_evidence("overlap_pairs"), hide_index=True,
                 column_config={"pair": "Pair", "spearman": "Spearman", "shared_alerts": "Shared alerts (of 429)",
                                "jaccard": "Jaccard"})
    st.markdown("**Rule families (equal weights, April PR-AUC)**")
    st.dataframe(load_evidence("rule_families"), hide_index=True,
                 column_config={"rule": "Rule", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
                                "precision_1": "Precision @1%", "f1_35": "F1 @3.5%"})
    st.markdown("**Weight and alpha choice (April)**")
    st.dataframe(load_evidence("weight_alpha"), hide_index=True,
                 column_config={"alpha": st.column_config.NumberColumn("Alpha", format="%.2f"), "weights": "Weights (IF / LOF / OC-SVM)",
                                "role": "Rule"}
                 | {c: st.column_config.NumberColumn(l, format="%.3f") for c, l in
                    [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("precision_1", "Precision @1%"), ("f1_35", "F1 @3.5%")]}
                 | {"in_band": "Rules within 0.005"})
    st.caption("Weights were searched in steps of 0.05 at each alpha. Every rule within 0.005 PR-AUC of the best "
               "uses alpha 0.5, and the chosen weights are the closest to equal among them.")
    st.markdown("**Leave one model out (April PR-AUC)**")
    st.dataframe(load_evidence("lomo"), hide_index=True,
                 column_config={"models": "Models", "pr_auc": "PR-AUC", "precision_1": "Precision @1%",
                                "f1_35": "F1 @3.5%", "change": st.column_config.NumberColumn("pr_auc drop", format="%+.3f")})
    st.caption("Removing the Autoencoder raised April PR-AUC by 0.010 (more than the 0.005 drop rule), so it was "
               "dropped and the weights re-searched on the other three. LOF is the most important model.")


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
