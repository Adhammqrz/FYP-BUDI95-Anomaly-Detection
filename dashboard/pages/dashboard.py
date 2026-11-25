import streamlit as st

import configs as C
from utils import (get_df, page_header, pro_trust_strip, level_donut, alerts_over_time,
                   alerts_by_state, votes_bar, model_flags_bar)

page_header(C.APP_TITLE, "Overview of what the models flagged. Use the sidebar filters to narrow every page.")
df = get_df()

pro_trust_strip()
st.write("")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Transactions in view", f"{len(df):,}")
c2.metric("CRS alerts (top 1%)", int(df["crs_flag"].sum()))
c3.metric("Red", int((df["level"] == "RED").sum()))
c4.metric("Yellow", int((df["level"] == "YELLOW").sum()))
c5.metric("Pending review", int((df["status"] == "Pending").sum()))

left, right = st.columns([1, 2])
left.plotly_chart(level_donut(df), width="stretch")
right.plotly_chart(alerts_over_time(df), width="stretch")

left, right = st.columns(2)
left.plotly_chart(alerts_by_state(df), width="stretch")
right.plotly_chart(votes_bar(df), width="stretch")

st.plotly_chart(model_flags_bar(df), width="stretch")
st.caption("Data is synthetic. Risk levels prioritise review; they flag unusual patterns, not confirmed fraud.")
