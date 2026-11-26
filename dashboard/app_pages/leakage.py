import streamlit as st

import configs as C
from utils import (get_df, page_header, rm, price_gap_chart, subsidy_at_risk_chart, quota_consumption_chart,
                   station_stats, station_map, alerts_by_state, rules_vs_ml_chart, station_table, price_card)

page_header("Subsidy leakage and regions", "The incentive to leak (the price gap), how much subsidy sits in "
            "flagged transactions, where it happens, and what the existing rules miss.")
df = get_df()
flagged = df[df["tier"] != "Low"]
gap = df["subsidy_per_litre"]
latest = df.loc[df["timestamp"].idxmax()]

left, right = st.columns(2)
with left:
    price_card("RON95", C.BRAND["yellow"], [("Harga subsidi (BUDI95)", f"RM {latest['ron95_budi95']:.2f}"),
                                             ("Harga pam (latest)", f"RM {latest['ron95']:.2f}")])
with right:
    price_card("Subsidy per litre", C.BRAND["blue"], [("Average in this period", f"RM {gap.mean():.2f}"),
                                                      ("Highest in this period", f"RM {gap.max():.2f}")])
st.caption("Subsidy per litre = pump price - RM1.99: what the government pays for each subsidised litre, and so "
           "what a person gains per litre by misusing the subsidy (for example reselling or smuggling the fuel).")

with st.container(horizontal=True):
    st.metric("Subsidy value in High alerts", rm(df.loc[df["tier"] == "High", "subsidy_rm"].sum()), border=True)
    st.metric("Subsidy value in Medium alerts", rm(df.loc[df["tier"] == "Medium", "subsidy_rm"].sum()), border=True)
    st.metric("Subsidised litres in flagged transactions", f"{flagged['subsidised_litres'].sum():,.0f} L", border=True)

left, right = st.columns(2)
left.plotly_chart(price_gap_chart(df))
right.plotly_chart(subsidy_at_risk_chart(df))
st.caption("Subsidy value = subsidised litres x (RON95 market price - RM1.99). The gap shows the size of the "
           "incentive and the value at stake. It does not show that a wider gap causes more abuse: in this data the "
           "weekly alert rate does not move with the gap. That link comes from the literature (Problem Statement 1).")

st.plotly_chart(quota_consumption_chart(df))
st.caption("Subsidised litres used by the users active in each month, as a share of their monthly quota. "
           "July covers 1 to 19 July only.")

st.subheader("Where the alerts are")
stats = station_stats(df)
st.plotly_chart(station_map(stats))
st.plotly_chart(alerts_by_state(df))

st.markdown("**Stations ranked by High-alert rate**")
st.caption("Click a station ID to open its profile.")
station_table(stats[["station_id", "station_name", "station_state", "is_border_station", "transactions", "high",
                     "medium", "alert_rate", "subsidy_at_risk"]],
              key="lk_stations", origin="app_pages/leakage.py", height=300,
              column_config={"station_name": "Station", "station_state": "State", "is_border_station": "Border",
                             "transactions": "Transactions", "high": "High", "medium": "Medium",
                             "alert_rate": st.column_config.NumberColumn("High alert %", format="%.2f"),
                             "subsidy_at_risk": st.column_config.NumberColumn("Subsidy at risk (RM)", format="%.0f")})

st.subheader("Existing rules versus the models")
st.caption("Objective 1: the limits of rule-only enforcement. The rules are the fixed checks built into the "
           "pipeline: " + "; ".join(C.RULE_COLS.values()) + ".")
left, right = st.columns([3, 2])
left.plotly_chart(rules_vs_ml_chart(df))
with right.container(border=True):
    high = df["tier"] == "High"
    no_rule = int((high & ~df["any_rule"]).sum())
    st.markdown("**What this shows**")
    st.write(f"{no_rule:,} of {int(high.sum()):,} High alerts trigger no existing rule: the models find unusual "
             "behaviour that fixed thresholds do not describe.")
    st.write(f"{int((df['any_rule'] & (df['tier'] == 'Low')).sum()):,} rule hits are rated Low by the models. "
             "On the labelled months, about 40% of rule alerts are normal transactions, against about 10% of "
             "CRS alerts (see Models and CRS).")
