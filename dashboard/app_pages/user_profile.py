import streamlit as st

import configs as C
from utils import (get_df, get_all, page_header, user_summary, user_quota_chart, user_timeline, user_vs_population,
                   tx_table, TX_COLUMNS)

ORIGIN = "app_pages/user_profile.py"
page_header("User profile", "Look up one user (IDs are masked). Protects citizens' quota: shows the behaviour of users who are flagged by the models, and how their quota is being used. ")
df, df_all = get_df(), get_all()

summary = user_summary(df)
options = summary["user_key"].tolist()
labels = dict(zip(summary["user_key"], summary["high"]))
current = st.session_state.get("sel_user")
user = st.selectbox("User", options, index=options.index(current) if current in options else 0,
                    format_func=lambda k: f"{k}  ({labels[k]} High alerts)",
                    help="Sorted by number of High alerts. Type to search.")
st.session_state["sel_user"] = user
u = df_all[df_all["user_key"] == user].sort_values("timestamp")

with st.grid(3):
    st.metric("User type", u["user_type"].iloc[0], border=True)
    st.metric("Transactions", f"{len(u):,}", border=True)
    st.metric("High alerts", f"{int((u['tier'] == 'High').sum()):,}", border=True)
    st.metric("Medium alerts", f"{int((u['tier'] == 'Medium').sum()):,}", border=True)
    st.metric("Stations used", f"{u['station_id'].nunique():,}", border=True)
    st.metric("States", f"{u['station_state'].nunique():,}", border=True)

if u["user_type"].iloc[0].startswith("E-hailing"):
    st.warning(C.EHAILING_NOTE, icon=":material/local_taxi:")
left, right = st.columns(2)
left.plotly_chart(user_quota_chart(u))
right.plotly_chart(user_vs_population(user))
right.caption("Grey compares the user with everyone; indigo compares them with users of the same type only.")
st.plotly_chart(user_timeline(u))

st.markdown("**Stations visited**")
visits = (u.groupby(["station_name", "station_state"]).agg(fills=("transaction_id", "size"),
          flagged=("tier", lambda s: int((s != "Low").sum()))).reset_index().sort_values("fills", ascending=False))
st.dataframe(visits, hide_index=True, column_config={"station_name": "Station", "station_state": "State",
                                                     "fills": "Fills", "flagged": "Flagged"})

st.markdown("**Transactions**")
st.caption("Click a transaction ID to open it.")
tx_table(u.sort_values("timestamp", ascending=False)[["transaction_id", "timestamp", "tier", "crs_norm", "flagged_by",
                                                      "station_name", "litres_dispensed", "subsidy_rm", "status"]],
         key="up_tx", origin=ORIGIN, column_config=TX_COLUMNS, height=360)
