import streamlit as st

import configs as C
from utils import (get_df, get_all, page_header, level_chip, rank_chart, facts_table, build_evidence,
                   template_explanation, generate_explanation, load_explanations,
                   load_feedback, save_feedback)

page_header("Transaction Details", "Why the system flagged this transaction, and the auditor's decision.")
df, df_all = get_df(), get_all()

# ---- pick a transaction (default = the one chosen in the Alert Queue)
options = df[df["level"] != "GREEN"].sort_values("crs_norm", ascending=False)["transaction_id"].tolist()
current = st.session_state.get("sel_tx")
if current and current not in options:
    options = [current] + options
if not options:
    st.info("No flagged transactions with the current filters.")
    st.stop()
tx_id = st.selectbox("Transaction", options, index=options.index(current) if current in options else 0)
st.session_state["sel_tx"] = tx_id
row = df_all[df_all["transaction_id"] == tx_id].iloc[0]

# ---- summary
c1, c2, c3, c4, c5 = st.columns(5)
c1.markdown("Risk level<br>" + level_chip(row["level"]), unsafe_allow_html=True)
c2.metric("CRS percentile", f"{row['crs_norm']:.4f}")
c3.metric("Models voting", f"{int(row['votes'])} of 4")
c4.metric("Status", row["status"])
c5.metric("Station state", row["station_state"])
st.caption(f"{row['timestamp']}  |  {row['station_name']}  |  {row['payment_method']}  |  user {row['user_key']}")

# ---- XAI: evidence
st.subheader("Why was it flagged?")
left, right = st.columns(2)
left.plotly_chart(rank_chart(row), width="stretch")
right.markdown("**Facts versus typical values**")
right.dataframe(facts_table(row, df_all), hide_index=True, width="stretch")
if row["ae_top_features"]:
    st.info(f"Autoencoder: hardest features to rebuild are {row['ae_top_features']}.")

# ---- XAI: written explanation
st.markdown("**Written explanation**")
ev = build_evidence(row, df_all)
saved = load_explanations().get(tx_id)
if st.button("Generate explanation with Gemini"):
    with st.spinner("Asking Gemini..."):
        st.info(generate_explanation(tx_id, ev))
    saved = load_explanations().get(tx_id)
if saved:
    st.write(saved["text"])
    st.caption(f"Source: {saved['source']}. {C.DISCLAIMER}")
else:
    st.write(template_explanation(ev))
    st.caption(f"Source: template (press the button for a Gemini summary). {C.DISCLAIMER}")

# ---- human review
st.subheader("Auditor review")
fb = load_feedback()
history = fb[fb["transaction_id"] == tx_id]
if not history.empty:
    st.markdown("Previous decisions")
    st.dataframe(history, hide_index=True, width="stretch")

with st.form("review_form"):
    auditor = st.text_input("Auditor name", value=st.session_state.get("auditor", ""))
    decision = st.radio("Decision", C.DECISIONS, horizontal=True)
    notes = st.text_area("Reason / notes (required)")
    submitted = st.form_submit_button("Save decision", type="primary")

if submitted:
    if not auditor.strip() or not notes.strip():
        st.error("Please enter your name and a reason.")
    else:
        save_feedback(tx_id, decision, notes, auditor)
        st.session_state["auditor"] = auditor
        st.toast("Decision saved")
        st.rerun()
