"""main.py - entry point. Run with:  streamlit run main.py"""
import streamlit as st

import configs as C
from utils import load_table, add_status, sidebar_filters, build_info, brand_css

st.set_page_config(page_title=C.APP_TITLE, page_icon=":material/local_gas_station:", layout="wide")
brand_css()

pages = {
    "Monitor": [
        st.Page("app_pages/overview.py", title="Overview", icon=":material/dashboard:", default=True,
                help="Headline numbers, risk tiers, weekly alerts and how the dashboard answers each problem statement."),
        st.Page("app_pages/leakage.py", title="Subsidy leakage", icon=":material/payments:",
                help="Price gap, subsidy value at risk, quota consumption, station map and existing rules versus the models."),
    ],
    "Audit": [
        st.Page("app_pages/alert_queue.py", title="Alert queue", icon=":material/list_alt:",
                help="High alerts waiting for review and every transaction already audited. Click a transaction to open it."),
        st.Page("app_pages/user_profile.py", title="User profile", icon=":material/person:",
                help="Look up one user: quota use against the cap, alerts over time and all their transactions."),
        st.Page("app_pages/station_profile.py", title="Station profile", icon=":material/local_gas_station:",
                help="Look up one station: alert rate against other stations, flagged users and its transactions."),
        st.Page("app_pages/transaction_details.py", title="Transaction details", icon=":material/search_insights:",
                visibility="hidden"),
    ],
    "Evidence": [
        st.Page("app_pages/models.py", title="Models and CRS", icon=":material/hub:",
                help="How the models and the CRS work, their results on the labelled months, and their limitations."),
    ],
}
page = st.navigation(pages)

# load once, add review status, then apply the sidebar filters for every page
df_all = add_status(load_table())
st.session_state["df_all"] = df_all
st.session_state["df_f"] = sidebar_filters(df_all)
info = build_info()
st.sidebar.caption(f"Data: {info.get('period', '')}. Synthetic transactions; alerts flag unusual patterns, "
                   "not confirmed fraud.")

page.run()
