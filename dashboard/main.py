"""main.py - entry point. Run with:  streamlit run main.py"""
import streamlit as st

import configs as C
from utils import load_table, add_status, sidebar_filters, inject_css

st.set_page_config(page_title=C.APP_TITLE, page_icon=":material/shield:", layout="wide")
inject_css()

# load once, add review status, then apply the sidebar filters for ALL pages
df_all = add_status(load_table())
st.session_state["df_all"] = df_all
st.session_state["df_f"] = sidebar_filters(df_all)

pages = [
    st.Page("pages/dashboard.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/alert_queue.py", title="Alert Queue", icon=":material/list_alt:"),
    st.Page("pages/user_profile.py", title="User Profile", icon=":material/person:"),
    st.Page("pages/transaction_details.py", title="Transaction Details", icon=":material/search_insights:"),
    st.Page("pages/ensemble_evidence.py", title="Models and CRS", icon=":material/hub:"),
]
st.navigation(pages).run()
