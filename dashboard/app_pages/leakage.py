import streamlit as st

import configs as C
from utils import (get_df, page_header, rm, price_gap_chart, subsidy_at_risk_chart, quota_consumption_chart,
                   station_stats, station_map, alerts_by_state, rules_vs_ml_chart, price_card)

page_header("Subsidy leakage and regions", "The incentive to leak (the price gap), how much subsidy sits in "
            "flagged transactions, where it happens, and what the existing rules miss.")
df = get_df()
flagged = df[df["tier"] != "Low"]
gap = df["subsidy_per_litre"]
latest = df.loc[df["timestamp"].idxmax()]

left, right = st.columns(2)
with left:
    price_card("RON95", C.BRAND["yellow"], [("Subsidy Price (BUDI95)", f"RM {latest['ron95_budi95']:.2f}"),
                                             ("Market Price (latest)", f"RM {latest['ron95']:.2f}")])
with right:
    price_card("Subsidy per litre", C.BRAND["blue"], [("Average in this period", f"RM {gap.mean():.2f}"),
                                                      ("Highest in this period", f"RM {gap.max():.2f}")])
st.caption("Subsidy per litre = pump price - RM1.99: what the government pays for each subsidised litre, and "
           "what a person gains per litre by misusing the subsidy.")

with st.container(horizontal=True):
    st.metric("Subsidy value in High alerts", rm(df.loc[df["tier"] == "High", "subsidy_rm"].sum()), border=True)
    st.metric("Subsidy value in Medium alerts", rm(df.loc[df["tier"] == "Medium", "subsidy_rm"].sum()), border=True)
    st.metric("Subsidised litres in flagged transactions", f"{flagged['subsidised_litres'].sum():,.0f} L", border=True)

left, right = st.columns(2)
left.plotly_chart(price_gap_chart(df))
right.plotly_chart(subsidy_at_risk_chart(df))
st.caption("Subsidy value = subsidised litres x (RON95 market price - RM1.99). The gap shows the size of the "
           "incentive and the value at stake.")

st.plotly_chart(quota_consumption_chart(df))
st.caption("Subsidised litres used by the users active in each month, as a share of their monthly quota. ")

st.subheader("Alerts by States Stations")
stats = station_stats(df)
st.plotly_chart(station_map(stats))
st.subheader("Alerts by Individual Stations")
st.plotly_chart(alerts_by_state(df))

st.subheader("Existing rules versus the models")
st.caption("the limitation of rule-only enforcement. The rules are the fixed checks built into the "
           "pipeline: " + "; ".join(C.RULE_COLS.values()) + ".")
left, right = st.columns([3, 2])
left.plotly_chart(rules_vs_ml_chart(df))
with right.container(border=True):
    high = df["tier"] == "High"
    no_rule = int((high & ~df["any_rule"]).sum())
    st.markdown("**Interpretation:**")
    st.write("High alerts with a rule: 314 of 429 (73%): The models and the rules agree on most of the highest-risk cases. This is a sanity check: the models pick up the obvious misuse the rules were designed for.")
    st.write("High alerts with no rule: 115 of 429 (27%): These are cases the models rate in the top 1% that none of the 5 rules catches. They are unusual combinations, such as a normal speed and a normal number of stations but odd litres, timing and quota use together. Fixed thresholds can't describe that.")
    st.write("Rule hits rated Low by the models: 393 of 835 (47%): Nearly half of the rule alerts look normal to all three models. Many are likely false alarms, for example an e-hailing driver who legitimately uses a lot of fuel, or a long but genuine trip near a border.")
    st.write("This shows that rule-based enforecment misses novel behaviour and over-flagged legitimate behaviour beyond auditor capabilities.")




