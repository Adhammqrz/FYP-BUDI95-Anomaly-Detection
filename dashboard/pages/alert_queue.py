import streamlit as st

from utils import get_df, page_header

page_header("Alert Queue", "Flagged transactions, highest risk first. Select a row to review it.")
df = get_df()

queue = df[df["level"] != "GREEN"].sort_values(["review_priority", "crs_norm"], ascending=[True, False])
if queue.empty:
    st.info("No flagged transactions with the current filters.")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("In queue", f"{len(queue):,}")
c2.metric("Pending", int((queue["status"] == "Pending").sum()))
c3.metric("Reviewed", int((queue["status"] == "Reviewed").sum()))

cols = ["transaction_id", "timestamp", "user_key", "station_state", "level",
        "crs_norm", "n_models", "crs_reason", "status", "decision"]
show = queue[cols].head(500)
st.caption(f"Showing the top {len(show)} of {len(queue):,}.")

event = st.dataframe(
    show, hide_index=True, width="stretch", height=480,
    on_select="rerun", selection_mode="single-row",
    column_config={"crs_norm": st.column_config.ProgressColumn("CRS percentile", min_value=0.0,
                                                               max_value=1.0, format="%.4f"),
                   "n_models": st.column_config.NumberColumn("Models flagging")},
)

picked = event.selection.rows
if picked:
    tx_id = show.iloc[picked[0]]["transaction_id"]
    st.session_state["sel_tx"] = tx_id
    st.write(f"Selected: **{tx_id}**")
    if st.button("Open in Transaction Details", type="primary"):
        st.switch_page("pages/transaction_details.py")
