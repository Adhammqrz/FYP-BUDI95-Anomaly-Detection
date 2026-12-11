import streamlit as st

import configs as C
from utils import (get_df, page_header, rm, tier_donut, alerts_over_time, tx_table, TX_COLUMNS, cta_strip,
                   station_stats, station_table)

page_header(C.APP_TITLE, "Unsupervised anomaly detection for BUDI95 RON95 transactions. ")
df = get_df()
high = df[df["tier"] == "High"]
pending = int((df["status"] == "Pending").sum())
if pending:
    cta_strip(f"{pending:,} High alerts are waiting for review", "alert_queue")

with st.grid(3):
    st.metric("Transactions monitored", f"{len(df):,}", border=True)
    st.metric("High alerts (CRS top 1%)", f"{len(high):,}", border=True)
    st.metric("Priority 1 (2+ models agree)", f"{int((high['review_priority'] == 1).sum()):,}", border=True)
    st.metric("Pending review", f"{int((df['status'] == 'Pending').sum()):,}", border=True)
    st.metric("Audited", f"{int((df['status'] == 'Audited').sum()):,}", border=True)
    st.metric("Subsidy value in High alerts", rm(high["subsidy_rm"].sum()), border=True)

st.subheader("Project Problem Statement")
cards = [
    ("Problem 1: price gap", "RM1.99 is far below the market price, which creates the incentive to leak subsidy.",
     "Subsidy leakage shows the gap, the subsidy value at risk and quota use.", "app_pages/leakage.py",
     ":material/payments:"),
    ("Problem 2: adaptive fraud tactics", "Fraud keeps changing, so fixed rules miss new patterns.",
     "Three unsupervised models and the CRS flag unusual behaviour without labels.", "app_pages/models.py",
     ":material/hub:"),
    ("Problem 3: explainability gap", "Black-box flags could unfairly penalise legitimate citizens.",
     "Every alert is explained and needs a written human decision.", "app_pages/alert_queue.py",
     ":material/fact_check:"),
]
for col, (title, problem, answer, target, icon) in zip(st.columns(3), cards):
    with col.container(border=True, height="stretch"):
        st.markdown(f"**{title}**")
        st.caption(problem)
        st.write(answer)
        st.page_link(target, label="Open", icon=icon)

with st.container(horizontal=True):
    for step, text in C.PRO_TRUST_STEPS:
        with st.container(border=True):
            st.markdown(f"**{step}**")
            st.caption(text)
st.caption("Detect, Score, Explain, Act: the PRO-Trust pipeline (Sampaio et al., 2026), with human oversight "
           "before any action.")

left, right = st.columns([1, 2])
left.plotly_chart(tier_donut(df))
right.plotly_chart(alerts_over_time(df))

st.subheader("Top High alerts")
st.caption("Click a transaction ID to see why it was flagged and record a decision.")
top = high.sort_values(["review_priority", "crs_norm"], ascending=[True, False]).head(10)
tx_table(top[["transaction_id", "timestamp", "review_priority", "crs_norm", "flagged_by", "station_name",
              "station_state", "status"]], key="ov_top", origin="app_pages/overview.py", column_config=TX_COLUMNS)

st.subheader("Stations ranked by High-alert rate")
st.caption("Click a station ID to open its profile.")
station_table(station_stats(df)[["station_id", "station_name", "station_state", "is_border_station", "transactions",
                                 "high", "medium", "alert_rate", "subsidy_at_risk"]],
              key="ov_stations", origin="app_pages/overview.py", height=300,
              column_config={"station_name": "Station", "station_state": "State", "is_border_station": "Border",
                             "transactions": "Transactions", "high": "High", "medium": "Medium",
                             "alert_rate": st.column_config.NumberColumn("High alert %", format="%.2f"),
                             "subsidy_at_risk": st.column_config.NumberColumn("Subsidy at risk (RM)", format="%.0f")})
