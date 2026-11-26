import streamlit as st

import configs as C
from utils import (get_all, page_header, rank_chart, facts_table, crs_breakdown, build_evidence, template_explanation,
                   generate_explanation, load_explanations, load_feedback, save_feedback, tx_contributions,
                   contribution_chart, top_share, receipt, tags, USER_PAGE, STATION_PAGE)

df_all = get_all()
tx_id = st.session_state.get("sel_tx")
back = st.session_state.get("from_page", "app_pages/alert_queue.py")
st.page_link(back, label="Back", icon=":material/arrow_back:")
if not tx_id or tx_id not in set(df_all["transaction_id"]):
    st.info("Open a transaction from the Alert queue, a user profile or a station profile.", icon=":material/info:")
    st.stop()

row = df_all[df_all["transaction_id"] == tx_id].iloc[0]
page_header(f"Transaction {tx_id}", "Why the models flagged this transaction, and the auditor's decision.")

# ---- summary, laid out like the BUDI Rakyat transaction page
TIER_TAG = {"High": ("#FBE3EA", C.BRAND["crimson"]), "Medium": ("#FDF1DC", "#B7791F"), "Low": ("#E3F4F2", C.BRAND["teal"])}
left, right = st.columns([3, 2], gap="large")
with left:
    items = [(f"{row['tier'].upper()} RISK", *TIER_TAG[row["tier"]]), ("RON95", "#FEF6DA", "#B8860B")]
    if row["tier"] == "High":
        items.append((f"PRIORITY {int(row['review_priority'])}", "#ECEAF7", C.BRAND["indigo"]))
    items.append((row["status"].upper(), "#ECEAF7", C.BRAND["indigo"]))
    if row["is_border_station"]:
        items.append(("BORDER STATION", "#E1EFFD", "#1F6FB8"))
    tags(items)
    st.subheader(row["station_name"])
    st.table({"Date": f"{row['timestamp']:%d %b %Y, %I:%M %p}", "State": row["station_state"],
              "Payment": row["payment_method"], "User": f"{row['user_key']} ({row['user_type']})",
              "CRS position": f"{top_share(float(row['crs_norm']))} of eval ({int(row['n_models'])} of 3 models flag it)"},
             border="horizontal")
    with st.container(horizontal=True):
        if st.button("Open user profile", icon=":material/person:"):
            st.session_state["sel_user"] = row["user_key"]
            st.switch_page(USER_PAGE)
        if st.button("Open station profile", icon=":material/local_gas_station:"):
            st.session_state["sel_station"] = row["station_id"]
            st.switch_page(STATION_PAGE)
with right:
    pump = row["litres_dispensed"] * row["ron95"]
    receipt([("Litres filled", f"{row['litres_dispensed']:.2f} L"), ("Harga pam value", f"RM {pump:.2f}"),
             ("BUDI95 subsidy", f"RM {row['subsidy_rm']:.2f}"), ("Paid by user", f"RM {pump - row['subsidy_rm']:.2f}"),
             ("Quota used this month", f"{row['monthly_quota_utilization_rate']:.0%}")])

# ---- XAI: what drove the score
st.subheader("Why was it flagged?")
contrib = tx_contributions(tx_id)
left, right = st.columns([3, 2])
with left:
    if contrib.empty:
        st.info("Feature contributions are computed for High and Medium transactions only.", icon=":material/info:")
    else:
        st.plotly_chart(contribution_chart(contrib))
        st.caption("Red pushes the score up, teal pulls it towards normal. Each feature was reset to its typical "
                   "value and the transaction re-scored by the three models; the bar is that feature's share of the "
                   "push towards an alert. One feature is changed at a time.")
right.plotly_chart(rank_chart(row))
if row["user_type"].startswith("E-hailing"):
    st.warning(C.EHAILING_NOTE, icon=":material/local_taxi:")
st.markdown("**Facts versus typical values**")
st.dataframe(facts_table(row, df_all), hide_index=True)
st.caption(f"Typical for user type = median of {row['user_type']} transactions only (peer comparison).")
rules = [label for col, label in C.RULE_COLS.items() if bool(row[col])]
st.caption("Existing rules that fired: " + (", ".join(rules) if rules else "none"))
with st.expander("How the CRS was built for this transaction"):
    st.dataframe(crs_breakdown(row), hide_index=True,
                 column_config={"Rank": st.column_config.NumberColumn(format="%.4f"),
                                "Contribution": st.column_config.NumberColumn(format="%.4f")})
    st.caption(f"CRS = (1 - {C.ALPHA}) x weighted ranks + {C.ALPHA} x highest rank. "
               f"Raw CRS {row['crs_raw']:.4f}; the tier comes from its percentile within eval.")

# ---- XAI: written explanation
st.subheader("Written explanation")
ev = build_evidence(row, df_all)
saved = load_explanations().get(tx_id)
if st.button("Generate explanation with Gemini", icon=":material/auto_awesome:"):
    with st.spinner("Asking Gemini..."):
        st.toast(generate_explanation(tx_id, ev))
    saved = load_explanations().get(tx_id)
with st.container(border=True):
    if saved:
        st.markdown(saved["text"])
        st.caption(f"Source: {saved['source']}. {C.DISCLAIMER}")
    else:
        st.markdown(template_explanation(ev))
        st.caption(f"Source: template (press the button for a Gemini summary). {C.DISCLAIMER}")

# ---- human review
st.subheader("Auditor decision")
history = load_feedback()
history = history[history["transaction_id"] == tx_id]
if not history.empty:
    st.markdown("**Previous decisions**")
    st.dataframe(history.drop(columns="transaction_id"), hide_index=True)

with st.form("review_form"):
    auditor = st.text_input("Auditor name", value=st.session_state.get("auditor", ""))
    decision = st.segmented_control("Decision", C.DECISIONS, default=C.DECISIONS[0])
    notes = st.text_area("Reason / notes (required)")
    submitted = st.form_submit_button("Save decision", type="primary", icon=":material/save:")

if submitted:
    if not auditor.strip() or not notes.strip() or not decision:
        st.error("Please enter your name, a decision and a reason.")
    else:
        save_feedback(tx_id, decision, notes, auditor)
        st.session_state["auditor"] = auditor
        st.toast("Decision saved. It now appears under Audited transactions.")
        st.rerun()
