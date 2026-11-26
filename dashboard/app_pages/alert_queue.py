import streamlit as st

import configs as C
from utils import get_df, get_all, page_header, tx_table, audited_table, TX_COLUMNS

ORIGIN = "app_pages/alert_queue.py"
page_header("Alert queue", "Transaction-level review. Click a transaction ID to see why it was flagged and to "
            "record a decision.")
df, df_all = get_df(), get_all()

# ---- section A: waiting for review
st.subheader("Pending review")
with st.container(horizontal=True, vertical_alignment="bottom"):
    tiers = st.segmented_control("Tier", ["High", "Medium"], default="High", key="q_tier",
                                 help="High = CRS top 1%, must be reviewed. Medium = watchlist.")
    priority = st.pills("Priority", [1, 2], selection_mode="multi", key="q_priority",
                        format_func=lambda p: C.PRIORITY_TEXT[p])
    reasons = st.multiselect("Flagged by", sorted(df.loc[df["tier"] != "Low", "flagged_by"].unique()),
                             key="q_reason", placeholder="Any combination")

tier = tiers or "High"
queue = df[(df["tier"] == tier) & (df["status"] != "Audited")]
if priority and tier == "High":
    queue = queue[queue["review_priority"].isin(priority)]
if reasons:
    queue = queue[queue["flagged_by"].isin(reasons)]
queue = queue.sort_values(["review_priority", "crs_norm"], ascending=[True, False])

with st.container(horizontal=True):
    st.metric("In this queue", f"{len(queue):,}", border=True)
    st.metric("Priority 1", f"{int((queue['review_priority'] == 1).sum()):,}", border=True)
    st.metric("Border stations", f"{int(queue['is_border_station'].sum()):,}", border=True)
if queue.empty:
    st.success("Nothing left to review with these filters.", icon=":material/task_alt:")
else:
    tx_table(queue[["transaction_id", "timestamp", "review_priority", "crs_norm", "flagged_by", "station_name",
                    "station_state", "user_key", "litres_dispensed", "subsidy_rm"]],
             key="q_pending", origin=ORIGIN, column_config=TX_COLUMNS, height=420)

# ---- section B: already audited
st.subheader("Audited transactions")
aud = audited_table(df_all)
if aud.empty:
    st.info("No decisions recorded yet. Open a pending transaction and save a decision to start the audit log.",
            icon=":material/history:")
else:
    counts = aud["decision"].value_counts()
    with st.container(horizontal=True):
        st.metric("Audited", f"{len(aud):,}", border=True)
        for d in C.DECISIONS:
            st.metric(d, f"{int(counts.get(d, 0)):,}", border=True)
        st.metric("False-positive rate", f"{counts.get('False positive', 0) / len(aud):.0%}", border=True)
    pick = st.pills("Decision", C.DECISIONS, selection_mode="multi", key="q_decision")
    if pick:
        aud = aud[aud["decision"].isin(pick)]
    tx_table(aud[["transaction_id", "decision", "auditor", "reviewed_at", "notes", "reviews", "tier",
                  "review_priority", "crs_norm", "station_name", "user_key"]],
             key="q_audited", origin=ORIGIN, height=360,
             column_config={**TX_COLUMNS, "auditor": "Auditor", "notes": "Notes", "reviews": "Reviews",
                            "reviewed_at": st.column_config.DatetimeColumn("Reviewed at", format="DD MMM YYYY, HH:mm")})
    st.caption("These decisions are the feedback loop: in real use they become the labels for re-checking the "
               "thresholds and CRS weights.")
