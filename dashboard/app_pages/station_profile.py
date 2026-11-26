import streamlit as st

import configs as C
from utils import get_df, get_all, page_header, station_stats, station_month_chart, rm, tx_table, TX_COLUMNS, USER_PAGE

ORIGIN = "app_pages/station_profile.py"
page_header("Station profile", "Look up one station: how its alert rate compares with other stations, and which "
            "users and transactions were flagged there.")
df, df_all = get_df(), get_all()

stats = station_stats(df).set_index("station_id")
options = stats.index.tolist()
current = st.session_state.get("sel_station")
sid = st.selectbox("Station", options, index=options.index(current) if current in options else 0,
                   format_func=lambda s: f"{stats.loc[s, 'station_name']} ({s}, {stats.loc[s, 'station_state']})",
                   help="Sorted by High-alert rate. Type to search.")
st.session_state["sel_station"] = sid
row = stats.loc[sid]
s = df[df["station_id"] == sid]
avg_rate = stats["high"].sum() / stats["transactions"].sum() * 100

with st.container(horizontal=True):
    st.metric("Border station", "Yes" if row["is_border_station"] else "No", border=True)
    st.metric("Transactions", f"{int(row['transactions']):,}", border=True)
    st.metric("High alerts", f"{int(row['high']):,}", border=True)
    st.metric("High-alert rate", f"{row['alert_rate']:.2f}%", f"{row['alert_rate'] - avg_rate:+.2f} pts vs all stations",
              delta_color="inverse", border=True)
    st.metric("Subsidy value in flagged transactions", rm(row["subsidy_at_risk"]), border=True)

left, right = st.columns(2)
left.plotly_chart(station_month_chart(s))
with right.container(border=True):
    st.markdown("**Most-flagged users at this station**")
    users = (s[s["tier"] != "Low"].groupby("user_key").agg(flagged=("transaction_id", "size"),
             high=("tier", lambda x: int((x == "High").sum()))).reset_index()
             .sort_values(["high", "flagged"], ascending=False).head(10))
    if users.empty:
        st.caption("No flagged transactions at this station.")
    else:
        st.dataframe(users, hide_index=True, column_config={"user_key": "User", "flagged": "Flagged", "high": "High"})
        with st.container(horizontal=True, vertical_alignment="bottom"):
            pick = st.selectbox("User", users["user_key"], key="sp_user")
            if st.button("Open user profile", icon=":material/person:"):
                st.session_state["sel_user"] = pick
                st.switch_page(USER_PAGE)

st.markdown("**Flagged transactions at this station**")
st.caption("Click a transaction ID to open it.")
flagged = s[s["tier"] != "Low"].sort_values("crs_norm", ascending=False)
if flagged.empty:
    st.caption("None with the current filters.")
else:
    tx_table(flagged[["transaction_id", "timestamp", "tier", "review_priority", "crs_norm", "flagged_by", "user_key",
                      "litres_dispensed", "status"]], key="sp_tx", origin=ORIGIN, column_config=TX_COLUMNS, height=360)
