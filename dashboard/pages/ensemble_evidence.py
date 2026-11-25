import streamlit as st

import configs as C
from utils import (get_df, get_all, page_header, model_flags_bar, weights_chart, crs_breakdown, load_evidence,
                   warn_if_dummy, recall_chart, loo_chart, overlap_chart, model_heatmap, spearman_matrix,
                   shared_flags_matrix, unique_cohorts)

page_header("Models and CRS", "How each model works, how they compare, and how the CRS combines them.")
df = get_df()
df_all = get_all()          # evidence is always shown on the full eval period, not the sidebar filter

diag, test = load_evidence("model_diagnostics"), load_evidence("seed103_test")
rec, loo = load_evidence("recall_by_type"), load_evidence("loo_drops")
votes, rules, cands = load_evidence("overlap_votes"), load_evidence("rule_compare"), load_evidence("weight_candidates")
warn_if_dummy(diag, test, rec, loo, votes, rules, cands)

flags = df_all[[f"flag_{m}" for m in C.MODELS]].set_axis(C.MODELS, axis=1).astype(bool)
n_flag = flags.sum(axis=1)
alerts = df_all["crs_flag"] == 1

tabs = st.tabs(["Overview", "How each model works", "Performance", "How the models relate",
                "CRS logic", "How the CRS was chosen"])

# ------------------------------------------------------------ overview
with tabs[0]:
    k = st.columns(4)
    k[0].metric("Transactions scored", f"{len(df_all):,}", help="Evaluation period, April to July 2026")
    k[1].metric("CRS alerts (top 1%)", f"{int(alerts.sum()):,}")
    k[2].metric("Models in the ensemble", len(C.MODELS))
    k[3].metric("Rows flagged by any model", f"{int((n_flag > 0).sum()):,}",
                help="Union of the four models' top-1% lists")
    if test is not None:
        t = test.set_index("rule")
        single = t.drop(index=["Equal weights", "Final CRS", "Any model flags it (oracle)"], errors="ignore")
        k = st.columns(2)
        k[0].metric("Weak anomalies: CRS recall (held-out seed 103)", f"{t.loc['Final CRS', 'weak_recall']:.1f}%",
                    f"{t.loc['Final CRS', 'weak_recall'] - single['weak_recall'].max():+.1f} pts vs best single model")
        k[1].metric("Strong anomalies: CRS recall (held-out seed 103)", f"{t.loc['Final CRS', 'strong_recall']:.1f}%",
                    f"{t.loc['Final CRS', 'strong_recall'] - single['strong_recall'].max():+.1f} pts vs best single model")

    st.subheader("From transaction to risk tier")
    steps = [("1. Features", "34 features from the raw data. Train Oct 2025 to Mar 2026, evaluate Apr to Jul 2026."),
             ("2. Four models", "IF, LOF, OC-SVM and AE each score every transaction."),
             ("3. Ranks", "Each score becomes a percentile (0 to 1), so the four models share one scale."),
             ("4. CRS", f"Weighted mean of ranks plus a max term (alpha = {C.ALPHA})."),
             ("5. Tier and review", "Top 1% become alerts with a reason code; the auditor confirms or dismisses.")]
    for col, (title, text) in zip(st.columns(len(steps)), steps):
        col.markdown(f'<div class="step"><b>{title}</b><br>{text}</div>', unsafe_allow_html=True)
    st.write("")
    st.plotly_chart(model_flags_bar(df_all), width="stretch")

# ------------------------------------------------------------ models
with tabs[1]:
    cols = st.columns(4)
    for col, m in zip(cols, C.MODELS):
        info = C.MODEL_INFO[m]
        col.markdown(f'<div class="box" style="border-top:6px solid {info["color"]}">'
                     f'<b>{info["name"]}</b><br><i>{info["role"]}</i><br><br>{info["how"]}'
                     f'<br><br><b>Why this setting:</b> {info["why"]}</div>', unsafe_allow_html=True)
        col.metric("Flagged (top 1%)", int(flags[m].sum()))
        col.metric("Flagged by this model only", int((flags[m] & (n_flag == 1)).sum()))
    if diag is not None:
        st.write("")
        st.markdown("**Model summary**")
        show = diag.set_index("model")[["features", "setting", "catches", "stability"]]
        show.index = [C.MODEL_INFO[m]["name"] for m in show.index]
        st.dataframe(show.rename(columns=str.capitalize), width="stretch")

# ------------------------------------------------------------ performance
with tabs[2]:
    st.markdown("There are no fraud labels, so no model has a true F1-score. Two kinds of evidence are used: "
                "**unsupervised diagnostics** on real data, and an **injection test** where known anomaly types "
                "are planted into copies of real transactions.")
    if diag is not None:
        st.markdown("**Unsupervised diagnostics (real evaluation data)**")
        d = diag.set_index("model")[["static_rate_pct", "ks", "iqr_expansion", "stability", "drivers"]]
        d.index = [C.MODEL_INFO[m]["name"] for m in d.index]
        d.columns = ["Static flag rate (%)", "KS train vs eval", "IQR expansion", "Top-1% stability", "Top drivers"]
        st.dataframe(d, width="stretch")
        st.caption("Static flag rate: share of eval rows above the train top-1% threshold (higher = more drift). "
                   "OC-SVM KS and IQR are from the single full-fit model.")
    if test is not None:
        st.markdown("**Injection test on the held-out seed 103 (run once, after the CRS was fixed)**")
        t = test.round({"weak_auc": 3, "strong_auc": 3, "weak_recall": 1, "strong_recall": 1})
        t = t.astype(object).where(t.notna(), "–")
        t = t.rename(columns={"rule": "Model / rule", "weak_auc": "Weak AUC", "weak_recall": "Weak recall (%)",
                              "strong_auc": "Strong AUC", "strong_recall": "Strong recall (%)"})
        st.dataframe(t, hide_index=True, width="stretch")
        st.caption("Recall = share of planted rows inside the 468-alert budget. AUC = average percentile of the "
                   "planted rows within the clean evaluation scores (threshold-free).")
    if rec is not None:
        c1, c2 = st.columns(2)
        c1.plotly_chart(recall_chart(rec[rec["set"] == "weak"], "Weak anomalies: recall by type (seed 103)"),
                        width="stretch")
        c2.plotly_chart(recall_chart(rec[rec["set"] == "strong"], "Strong anomalies: recall by type (seed 103)"),
                        width="stretch")
        st.info("No single model is best on every type: LOF leads station hopping, IF strong long jumps, "
                "OC-SVM strong quota max and the AE heavy e-hailing use. The CRS stays close to the best model "
                "on each type instead of following one model.")
    st.caption("Limitation: planted types follow this project's own rule definitions, so the test measures "
               "agreement with those rules, not confirmed fraud. Weak border and e-hailing types stay hard for "
               "every model.")

# ------------------------------------------------------------ relations
with tabs[3]:
    c1, c2 = st.columns(2)
    if votes is not None:
        c1.plotly_chart(overlap_chart(votes), width="stretch")
    c2.plotly_chart(model_heatmap(shared_flags_matrix(df_all), "Shared top-1% flags", ".0f"), width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(model_heatmap(spearman_matrix(df_all), "Spearman rank correlation (all eval rows)"),
                    width="stretch")
    c2.markdown("**Reading the overlap**")
    c2.markdown(f"""
- The four lists together cover **{int((n_flag > 0).sum()):,}** rows, {int((n_flag > 0).sum()) / 468:.2f} times
  the 468 budget. Only **{int((n_flag == 4).sum())}** rows are flagged by all four models.
- Two loose groups: movement (IF and LOF) and quota stress (OC-SVM and AE).
- No pair is a duplicate (no Spearman close to 1), so each model adds a different view.
""")
    st.markdown("**What each model catches on its own (raw-unit medians)**")
    st.dataframe(unique_cohorts(df_all), width="stretch")

# ------------------------------------------------------------ CRS logic
with tabs[4]:
    st.markdown("Each model score is turned into a **rank** (percentile against the reference period), "
                "so the four models can be added fairly.")
    st.latex(r"CRS = (1-\alpha)\sum_i w_i r_i \;+\; \alpha \max_i r_i \;+\; \epsilon\,\bar r")
    st.markdown(f"""
- **Weighted mean** of the four ranks, using the weights below (alpha = {C.ALPHA}).
- **Max term** keeps a transaction high when one model is very sure, even if the others are quiet.
- **Tie-breaker** (epsilon = {C.EPS}) only separates equal scores.
- **Alert:** the top {int((1 - C.BUDGET_Q) * 100)}% of CRS. A model **votes** when its rank is at least {C.VOTE_RANK}.
- **RED:** every CRS alert (top 1%), reviewed in this order: flagged by 2+ models, by one model, then consensus only.
- **YELLOW:** flagged by at least one model but not a CRS alert (watchlist, reviewed by sampling).
- **GREEN:** the rest.
""")
    c1, c2 = st.columns(2)
    c1.plotly_chart(weights_chart(), width="stretch")
    k = c2.columns(3)
    k[0].metric("Alerts flagged by 2+ models", int((alerts & (n_flag >= 2)).sum()))
    k[1].metric("By one model", int((alerts & (n_flag == 1)).sum()))
    k[2].metric("Consensus only", int((alerts & (n_flag == 0)).sum()),
                help="No single model had it in its top 1%, but the combined score did")
    lv = df_all["level"].value_counts().reindex(C.LEVEL_ORDER, fill_value=0)
    k = c2.columns(3)
    for col, lvl in zip(k, C.LEVEL_ORDER):
        col.metric(lvl, f"{int(lv[lvl]):,}")

    st.subheader("Worked example")
    top = df.sort_values("crs_norm", ascending=False).head(50)["transaction_id"].tolist()
    tx_id = st.selectbox("Pick one of the highest-risk transactions in view", top)
    row = df[df["transaction_id"] == tx_id].iloc[0]
    parts = crs_breakdown(row)
    st.dataframe(parts, hide_index=True, width="stretch")
    st.write(f"Sum of contributions: **{parts['Contribution'].sum():.4f}**  |  "
             f"stored CRS: **{row['crs_raw']:.4f}**  |  percentile: **{row['crs_norm']:.4f}**  |  "
             f"reason: **{row['crs_reason']}**")

# ------------------------------------------------------------ selection
with tabs[5]:
    st.markdown("The CRS was designed on injection seeds 101 and 102 and tested once on seed 103. "
                "Each step below narrowed the choice.")
    if rules is not None:
        st.markdown("**Step 1: rule family** (design seeds)")
        st.dataframe(rules.rename(columns={"rule": "Rule", "how": "How it combines", "weak_recall": "Weak recall (%)",
                                           "strong_recall": "Strong recall (%)", "verdict": "Verdict"}),
                     hide_index=True, width="stretch")
        st.caption("J = mean of weak and strong AUC, the single number used to compare rules. "
                   "Kept: weighted mean of ranks plus a max term.")
    st.markdown("**Step 2: weight search** (32 hand-picked weightings and 600 random ones)")
    png = C.EVIDENCE_DIR / "weight_sensitivity.png"
    if png.exists():
        st.image(str(png), width="stretch")
    st.caption("Results are flat except in one direction: more IF weight lowers J. A low alpha (0 to 0.25) "
               "keeps strong recall high.")
    if loo is not None:
        st.markdown("**Step 3: leave one model out** (equal weights, alpha 0.25)")
        st.plotly_chart(loo_chart(loo), width="stretch")
        st.caption("Positive = recall lost when the model is removed. Every model costs strong recall when "
                   "removed, so all four are kept.")
    st.markdown("**Step 4: selection rule** (fixed before the final test)")
    st.markdown("""
1. Beat the best single model's recall on both weak and strong anomalies.
2. J within 0.01 of the best valid rule (best 0.961, so at least 0.951).
3. IF weight at least 0.15, so IF's real-data flags are not deleted.
4. OC-SVM and AE together around 0.55, since they share the quota view.
5. No extreme AE-heavy random weightings.
""")
    if cands is not None:
        c = cands.rename(columns={"candidate": "Weights (IF, LOF, OC-SVM, AE)", "inside_tolerance": "Inside tolerance",
                                  "weak_recall": "Weak recall (%)", "strong_recall": "Strong recall (%)",
                                  "kept_IF_only_pct": "IF-only kept (%)", "kept_LOF_only_pct": "LOF-only kept (%)",
                                  "kept_OCSVM_only_pct": "OC-SVM-only kept (%)", "kept_AE_only_pct": "AE-only kept (%)"})
        st.dataframe(c, hide_index=True, width="stretch")
        st.caption("The final weights are the highest J that meets every rule. The earlier pick fell just "
                   "outside the tolerance.")
    if test is not None:
        t = test.set_index("rule")
        st.markdown("**Step 5: final test on seed 103**")
        st.success(f"The final CRS beats every single model on recall: weak {t.loc['Final CRS', 'weak_recall']:.1f}% "
                   f"and strong {t.loc['Final CRS', 'strong_recall']:.1f}%, close to the design-seed values "
                   f"(30.9% and 58.4%). The AE alone still ranks weak anomalies slightly better "
                   f"(AUC {t.loc['Autoencoder', 'weak_auc']:.3f} vs {t.loc['Final CRS', 'weak_auc']:.3f}).")

with st.expander("Limitations"):
    st.markdown("""
- No real fraud labels: the injection test measures agreement with this project's own rule definitions.
- Injection favours the AE and disadvantages IF (IF cannot see border, state or quota fields).
- The AE top-1% list is only moderately stable between ensembles (Jaccard 0.515).
- OC-SVM and AE overlap heavily, but both are needed for strong recall.
- The evaluation period has deliberate drift (impossible travel 0.08% to 2.24%, quota exhausted 1.4% to 4.7%).
""")
