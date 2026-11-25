import streamlit as st

from utils import (get_df, page_header, user_summary, user_timeline, user_vs_population)

page_header("User Profile", "Activity of one (masked) user across the filtered transactions.")
df = get_df()

summary = user_summary(df)
st.subheader("Users with the most flags")
st.dataframe(summary.head(20), hide_index=True, width="stretch",
             column_config={"max_crs": st.column_config.NumberColumn("Max CRS percentile", format="%.4f")})

user = st.selectbox("Choose a user (sorted by flags)", summary["user_key"].tolist())
u = df[df["user_key"] == user].sort_values("timestamp")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Transactions", len(u))
c2.metric("Red / Yellow", f"{int((u['level'] == 'RED').sum())} / {int((u['level'] == 'YELLOW').sum())}")
c3.metric("Highest CRS percentile", f"{u['crs_norm'].max():.4f}")
c4.metric("Stations used", u["station_id"].nunique())

left, right = st.columns(2)
left.plotly_chart(user_timeline(u), width="stretch")
right.plotly_chart(user_vs_population(user), width="stretch")

st.subheader("Transactions")
cols = ["transaction_id", "timestamp", "station_name", "station_state", "litres_dispensed",
        "level", "crs_norm", "votes", "status"]
st.dataframe(u[cols].sort_values("crs_norm", ascending=False), hide_index=True, width="stretch")
st.caption("User IDs are hashed. Personal details (name, age, gender, home state) are not in the dashboard.")
