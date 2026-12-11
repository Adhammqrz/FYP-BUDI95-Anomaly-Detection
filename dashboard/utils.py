"""utils.py - shared helpers for every page."""
import os
import re
import json
from datetime import datetime
from html import escape

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import configs as C

TX_PAGE = "app_pages/transaction_details.py"
STATION_PAGE = "app_pages/station_profile.py"
USER_PAGE = "app_pages/user_profile.py"


# =============================================================== loading
@st.cache_data
def load_table() -> pd.DataFrame:
    return pd.read_parquet(C.TABLE_PATH)


@st.cache_data
def load_evidence(name: str) -> pd.DataFrame:
    return pd.read_csv(C.EVIDENCE_DIR / f"{name}.csv")


def build_info() -> dict:
    return json.loads(C.BUILD_INFO_PATH.read_text()) if C.BUILD_INFO_PATH.exists() else {}


# ========================================================= review feedback
FEEDBACK_COLS = ["transaction_id", "decision", "notes", "auditor", "reviewed_at"]


def load_feedback() -> pd.DataFrame:
    if not C.FEEDBACK_PATH.exists():
        return pd.DataFrame(columns=FEEDBACK_COLS)
    return pd.read_csv(C.FEEDBACK_PATH)


def save_feedback(tx_id, decision, notes, auditor):
    row = pd.DataFrame([{
        "transaction_id": tx_id, "decision": decision, "notes": notes.strip(),
        "auditor": auditor.strip(), "reviewed_at": datetime.now().isoformat(timespec="seconds"),
    }])
    row.to_csv(C.FEEDBACK_PATH, mode="a", header=not C.FEEDBACK_PATH.exists(), index=False)


def add_status(df: pd.DataFrame) -> pd.DataFrame:
    """Add the latest decision and a review status to every row."""
    fb = load_feedback().drop_duplicates("transaction_id", keep="last").set_index("transaction_id")
    df = df.copy()
    df["decision"] = df["transaction_id"].map(fb["decision"]).fillna("")
    df["status"] = np.select([df["decision"] != "", df["tier"] == "High", df["tier"] == "Medium"],
                             ["Audited", "Pending", "Watchlist"], default="Not flagged")
    return df


def audited_table(df_all: pd.DataFrame) -> pd.DataFrame:
    """Latest decision per audited transaction, joined to its risk details."""
    fb = load_feedback()
    if fb.empty:
        return fb
    n = fb.groupby("transaction_id").size().rename("reviews")
    last = fb.drop_duplicates("transaction_id", keep="last").join(n, on="transaction_id")
    cols = ["transaction_id", "timestamp", "tier", "review_priority", "crs_norm", "station_name", "station_state", "user_key"]
    return last.merge(df_all[cols], on="transaction_id", how="left").sort_values("reviewed_at", ascending=False)


# ============================================================ global filter
def sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Draw the sidebar filters once (in main.py) and return the filtered table."""
    with st.sidebar:
        st.markdown("**Filters**")
        dmin, dmax = df["date"].min().date(), df["date"].max().date()
        dates = st.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax, key="f_dates")
        states = st.multiselect("Station state", sorted(df["station_state"].unique()), key="f_states",
                                placeholder="All states")
        types = st.pills("User type", sorted(df["user_type"].unique()), selection_mode="multi", key="f_types")

    start = dates[0] if len(dates) > 0 else dmin
    end = dates[1] if len(dates) > 1 else dmax
    mask = (df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))
    if states:
        mask &= df["station_state"].isin(states)
    if types:
        mask &= df["user_type"].isin(types)
    out = df[mask]
    st.sidebar.caption(f"Showing {len(out):,} of {len(df):,} transactions")
    return out


def get_df() -> pd.DataFrame:
    """Filtered table for the current page."""
    df = st.session_state.get("df_f")
    if df is None:
        st.error("Start the app with: streamlit run main.py")
        st.stop()
    if df.empty:
        st.warning("No transactions match the current filters.")
        st.stop()
    return df


def get_all() -> pd.DataFrame:
    """Unfiltered table (used for typical values and looking up one transaction)."""
    return st.session_state["df_all"]


# ================================================================== layout
# BUDI Rakyat look: indigo hero, crimson strip, navy price cards with pills, teal receipt box
BRAND_CSS = f"""
<style>
.b-hero {{ background: linear-gradient(120deg, {C.BRAND['indigo']} 0%, #2A2278 100%); color: #fff;
          border-radius: 1.25rem; padding: 1.6rem 1.8rem; margin-bottom: .4rem; }}
.b-hero .eyebrow {{ font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; color: {C.BRAND['yellow']};
                   font-weight: 600; font-style: italic; }}
.b-hero h1 {{ color: #fff; font-size: 2.1rem; font-weight: 700; margin: .2rem 0 .3rem 0; padding: 0; }}
.b-hero p {{ color: #DAD6F5; margin: 0; font-size: .95rem; }}
.b-strip {{ display: flex; justify-content: space-between; align-items: center; background: {C.BRAND['crimson']};
           color: #fff !important; border-radius: .9rem; padding: .9rem 1.3rem; font-weight: 500;
           text-decoration: none !important; }}
.b-strip:hover {{ filter: brightness(1.08); }}
.b-price {{ background: {C.BRAND['navy']}; border-radius: 1.25rem; padding: 1.1rem 1.4rem 1.3rem; text-align: center;
           color: #fff; height: 100%; }}
.b-pill {{ border-radius: .55rem; padding: .45rem; font-weight: 600; margin-bottom: .8rem; color: {C.BRAND['navy']}; }}
.b-price .lbl {{ color: #C9C6E3; font-size: .85rem; margin-top: .5rem; }}
.b-price .val {{ font-size: 1.55rem; font-weight: 700; }}
.b-price .val span {{ font-weight: 400; color: #C9C6E3; font-size: 1.1rem; }}
.b-tag {{ display: inline-block; border-radius: 2rem; padding: .3rem 1.1rem; font-weight: 600; font-size: .85rem;
         margin-right: .4rem; }}
.b-receipt {{ border: 1.5px solid {C.BRAND['teal']}; border-radius: 1rem; overflow: hidden; }}
.b-receipt div {{ background: #E3F4F2; color: {C.BRAND['teal']}; text-align: center; padding: .7rem;
                 border-bottom: 1.5px solid {C.BRAND['teal']}; font-weight: 500; }}
.b-receipt div:last-child {{ border-bottom: none; }}
.b-receipt b {{ display: block; font-size: 1.5rem; font-weight: 700; }}
</style>
"""


def brand_css():
    st.html(BRAND_CSS)


def page_header(title: str, subtitle: str):
    st.html(f'<div class="b-hero"><div class="eyebrow">Manfaat Rakyat · BUDI95 Audit</div>'
            f'<h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>')


def cta_strip(text: str, url_path: str):
    st.html(f'<a class="b-strip" href="./{url_path}" target="_self"><span>{escape(text)}</span>'
            f'<span style="font-size:1.3rem">›</span></a>')


def price_card(pill: str, pill_color: str, rows: list):
    """Navy card like the BUDI Rakyat price card: a coloured pill, then label / RM value pairs."""
    body = "".join(f'<div class="lbl">{escape(lbl)}</div><div class="val">{escape(val)} <span>/ liter</span></div>'
                   for lbl, val in rows)
    st.html(f'<div class="b-price"><div class="b-pill" style="background:{pill_color}">{escape(pill)}</div>{body}</div>')


def receipt(rows: list):
    """Teal receipt box like the BUDI Rakyat transaction page."""
    st.html('<div class="b-receipt">' + "".join(f"<div>{escape(k)}<b>{escape(v)}</b></div>" for k, v in rows) + "</div>")


def tags(items: list):
    """Pale rounded tags, e.g. [('SELESAI', '#E3F4F2', '#2FA59A')]."""
    st.html("".join(f'<span class="b-tag" style="background:{bg};color:{fg}">{escape(t)}</span>' for t, bg, fg in items))


def tier_badge(tier: str):
    st.badge(tier, color=C.TIER_BADGE[tier])


def rm(v: float) -> str:
    return f"RM {v:,.0f}"


def style(fig, title: str = "", height: int = 340):
    fig.update_layout(title=dict(text=title, font=dict(color=C.BRAND["indigo"], size=15)), height=height,
                      margin=dict(t=50, b=20, l=10, r=10), font=dict(family=C.FONT, color="#2B2A3A"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend_title_text="")
    return fig


# ====================================================== click-through tables
def _open(key: str, target: str, state_key: str, origin: str):
    click = st.session_state[key]
    st.session_state[state_key] = click.label
    st.session_state["from_page"] = origin
    st.session_state["goto"] = target


def _table(df, id_col, target, state_key, key, origin, column_config, height):
    cfg = {id_col: st.column_config.ButtonColumn(
        id_col.replace("_", " ").capitalize(), type="tertiary", alignment="left", key=key,
        on_click=_open, args=(key, target, state_key, origin), help="Click to open")}
    cfg.update(column_config or {})
    st.dataframe(df, column_config=cfg, hide_index=True, height=height)
    target_page = st.session_state.pop("goto", None)
    if target_page:
        st.switch_page(target_page)


def tx_table(df, key, origin, column_config=None, height="auto"):
    """Dataframe whose transaction_id cells open Transaction Details."""
    _table(df, "transaction_id", TX_PAGE, "sel_tx", key, origin, column_config, height)


def station_table(df, key, origin, column_config=None, height="auto"):
    """Dataframe whose station_id cells open Station Profile."""
    _table(df, "station_id", STATION_PAGE, "sel_station", key, origin, column_config, height)


TX_COLUMNS = {
    "timestamp": st.column_config.DatetimeColumn("Time", format="DD MMM YYYY, HH:mm"),
    "tier": "Tier",
    "review_priority": st.column_config.NumberColumn("Priority", help="1 = flagged by 2+ models, 2 = one model"),
    "crs_norm": st.column_config.ProgressColumn("CRS percentile", min_value=0.0, max_value=1.0, format="%.4f"),
    "flagged_by": "Flagged by",
    "station_name": "Station",
    "station_state": "State",
    "user_key": "User",
    "litres_dispensed": st.column_config.NumberColumn("Litres", format="%.1f"),
    "subsidy_rm": st.column_config.NumberColumn("Subsidy (RM)", format="%.2f"),
    "status": "Status",
    "decision": "Decision",
}

# ================================================================ charts: monitor
def tier_donut(df):
    counts = df["tier"].value_counts().reindex(C.TIER_ORDER, fill_value=0).rename_axis("tier").reset_index(name="count")
    fig = px.pie(counts, names="tier", values="count", hole=0.55, color="tier",
                 color_discrete_map=C.TIER_COLORS, category_orders={"tier": C.TIER_ORDER})
    fig.update_traces(textinfo="label+value", sort=False)
    fig.update_layout(showlegend=False)
    return style(fig, "Transactions by risk tier")


def alerts_over_time(df):
    d = df[df["tier"] != "Low"].groupby(["week", "tier"]).size().reset_index(name="count")
    fig = px.bar(d, x="week", y="count", color="tier", color_discrete_map=C.TIER_COLORS,
                 category_orders={"tier": C.TIER_ORDER})
    fig.update_layout(xaxis_title="", yaxis_title="Flagged transactions")
    return style(fig, "High and Medium alerts per week")


def price_gap_chart(df):
    d = df.groupby("week")[["ron95", "ron95_budi95"]].mean().reset_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["week"], y=d["ron95_budi95"], name="BUDI95 price", line=dict(color=C.BRAND["indigo"])))
    fig.add_trace(go.Scatter(x=d["week"], y=d["ron95"], name="RON95 market price", fill="tonexty",
                             fillcolor="rgba(253,203,53,0.35)", line=dict(color=C.BRAND["crimson"])))
    fig.update_layout(yaxis_title="RM per litre", xaxis_title="")
    return style(fig, "Price gap: the subsidy per litre (shaded)")


def subsidy_at_risk_chart(df):
    d = df[df["tier"] != "Low"].groupby(["month", "tier"])["subsidy_rm"].sum().reset_index()
    fig = px.bar(d, x="month", y="subsidy_rm", color="tier", color_discrete_map=C.TIER_COLORS,
                 category_orders={"tier": C.TIER_ORDER})
    fig.update_layout(xaxis_title="", yaxis_title="Subsidy value (RM)", xaxis_tickformat="%b %Y")
    return style(fig, "Subsidy value in flagged transactions")


def quota_consumption_chart(df):
    users = df.groupby(["month", "user_type", "user_key"]).agg(
        used=("subsidised_litres", "sum"), quota=("monthly_quota_litres", "first")).reset_index()
    d = users.groupby(["month", "user_type"])[["used", "quota"]].sum().reset_index()
    d["share"] = d["used"] / d["quota"] * 100
    fig = px.bar(d, x="month", y="share", color="user_type", barmode="group",
                 color_discrete_sequence=[C.BRAND["blue"], C.BRAND["indigo"]])
    fig.update_layout(xaxis_title="", yaxis_title="Quota used (%)", xaxis_tickformat="%b %Y")
    return style(fig, "Quota consumption of active users")


def station_stats(df) -> pd.DataFrame:
    flagged = df["tier"] != "Low"
    d = df.assign(high=(df["tier"] == "High").astype(int), medium=(df["tier"] == "Medium").astype(int),
                  at_risk=np.where(flagged, df["subsidy_rm"], 0.0))
    s = d.groupby(["station_id", "station_name", "station_state", "is_border_station", "station_lat", "station_lng"]) \
        .agg(transactions=("transaction_id", "size"), high=("high", "sum"), medium=("medium", "sum"),
             subsidy_at_risk=("at_risk", "sum")).reset_index()
    s["alert_rate"] = s["high"] / s["transactions"] * 100
    return s.sort_values("alert_rate", ascending=False)


def station_map(stats):
    d = stats.assign(kind=np.where(stats["is_border_station"], "Border station", "Inland station"))
    fig = px.scatter_map(d, lat="station_lat", lon="station_lng", size="transactions", color="alert_rate",
                         color_continuous_scale=["#2FA59A", "#F5A623", "#BC2450"], size_max=28, zoom=4.4,
                         center={"lat": 4.0, "lon": 109.5}, hover_name="station_name",
                         hover_data={"kind": True, "high": True, "alert_rate": ":.2f", "station_lat": False,
                                     "station_lng": False, "transactions": True},
                         map_style="carto-positron")
    fig.update_layout(coloraxis_colorbar_title="High alert %")
    return style(fig, "Stations by High-alert rate", height=430)


def alerts_by_state(df):
    d = df[df["tier"] != "Low"].groupby(["station_state", "tier"]).size().reset_index(name="count")
    order = d.groupby("station_state")["count"].sum().sort_values().index.tolist()
    fig = px.bar(d, x="count", y="station_state", color="tier", orientation="h",
                 color_discrete_map=C.TIER_COLORS, category_orders={"station_state": order, "tier": C.TIER_ORDER})
    fig.update_layout(xaxis_title="Flagged transactions", yaxis_title="")
    return style(fig, "Flagged transactions by station state", height=430)


def rules_vs_ml_chart(df):
    high = df["tier"] == "High"
    d = pd.DataFrame({
        "group": ["High alerts with a rule", "High alerts with no rule", "Rule hits rated Low by the models"],
        "count": [int((high & df["any_rule"]).sum()), int((high & ~df["any_rule"]).sum()),
                  int((df["any_rule"] & (df["tier"] == "Low")).sum())],
        "total": [int(high.sum())] * 2 + [int(df["any_rule"].sum())],
        "color": [C.BRAND["indigo"], C.BRAND["crimson"], C.BRAND["grey"]]})
    d["soft"] = [f"rgba({int(c[1:3], 16)},{int(c[3:5], 16)},{int(c[5:7], 16)},0.22)" for c in d["color"]]
    d["label"] = [f"{g}<br><b>{c:,} of {t:,} ({c / t:.0%})</b>" for g, c, t in zip(d["group"], d["count"], d["total"])]

    fig = go.Figure([go.Bar(x=d["count"], y=d["label"], orientation="h", marker_color=d["color"],
                            customdata=d["group"], hovertemplate="%{customdata}: %{x:,}<extra></extra>"),
                     go.Bar(x=d["total"] - d["count"], y=d["label"], orientation="h", marker_color=d["soft"],
                            customdata=d["total"], hovertemplate="Out of %{customdata:,}<extra></extra>")])
    fig.update_layout(barmode="stack", showlegend=False, xaxis_title="Transactions", yaxis_title="",
                      yaxis_autorange="reversed")
    return style(fig, "Existing rules versus the models", height=300)


# ================================================================ users and stations
@st.cache_data
def user_means() -> pd.DataFrame:
    t = load_table()
    out = t.groupby("user_key")[C.PROFILE_FEATURES].mean()
    out["user_type"] = t.groupby("user_key")["user_type"].first()
    return out


def user_summary(df) -> pd.DataFrame:
    d = df.assign(high=(df["tier"] == "High").astype(int), medium=(df["tier"] == "Medium").astype(int))
    out = d.groupby("user_key").agg(transactions=("transaction_id", "size"), high=("high", "sum"),
                                    medium=("medium", "sum"), max_crs=("crs_norm", "max"))
    return out.sort_values(["high", "medium", "max_crs"], ascending=False).reset_index()


def user_quota_chart(u):
    d = u.groupby("month").agg(used=("subsidised_litres", "sum"), quota=("monthly_quota_litres", "first")).reset_index()
    fig = go.Figure(go.Bar(x=d["month"], y=d["used"], marker_color=C.BRAND["indigo"], name="Subsidised litres"))
    fig.add_trace(go.Scatter(x=d["month"], y=d["quota"], mode="lines+markers", name="Monthly quota",
                             line=dict(color=C.BRAND["crimson"], dash="dash")))
    fig.update_layout(yaxis_title="Litres", xaxis_title="", xaxis_tickformat="%b %Y")
    return style(fig, "Monthly quota use against the cap")


def user_timeline(u):
    fig = px.scatter(u, x="timestamp", y="litres_dispensed", color="tier", color_discrete_map=C.TIER_COLORS,
                     category_orders={"tier": C.TIER_ORDER}, hover_data=["transaction_id", "station_name", "crs_norm"])
    fig.update_layout(xaxis_title="", yaxis_title="Litres this fill")
    return style(fig, "Fills over time")


def user_vs_population(user_key: str):
    """Percentile of the user's average feature among all users and among users of the same type (50 = typical)."""
    m = user_means()
    feats = C.PROFILE_FEATURES
    utype = m.loc[user_key, "user_type"]
    all_pct = m[feats].rank(pct=True).loc[user_key] * 100
    peer_pct = m.loc[m["user_type"] == utype, feats].rank(pct=True).loc[user_key] * 100
    labels = [C.RAW_FACT_COLS[c][0] for c in feats]
    fig = go.Figure([go.Bar(x=all_pct.values, y=labels, orientation="h", name="All users",
                            marker_color=C.BRAND["grey"]),
                     go.Bar(x=peer_pct.values, y=labels, orientation="h", name=f"{utype} users",
                            marker_color=C.BRAND["indigo"])])
    fig.add_vline(x=50, line_dash="dash", line_color="grey")
    fig.update_layout(barmode="group", xaxis=dict(range=[0, 100], title="Percentile (50 = typical)"))
    return style(fig, "This user's averages: all users vs same type")


def station_month_chart(s):
    d = s[s["tier"] != "Low"].groupby(["month", "tier"]).size().reset_index(name="count")
    fig = px.bar(d, x="month", y="count", color="tier", color_discrete_map=C.TIER_COLORS,
                 category_orders={"tier": C.TIER_ORDER})
    fig.update_layout(xaxis_title="", yaxis_title="Flagged transactions", xaxis_tickformat="%b %Y")
    return style(fig, "Flagged transactions per month")


# ====================================================== transaction + XAI
def fmt(v) -> str:
    return f"{float(v):.1f}"


def rank_chart(row):
    names = [C.MODEL_INFO[m]["name"] for m in C.CRS_MODELS]
    ranks = [float(row[f"rank_{m}"]) for m in C.CRS_MODELS]
    colors = [C.MODEL_INFO[m]["color"] for m in C.CRS_MODELS]
    fig = go.Figure(go.Bar(x=names, y=ranks, marker_color=colors, text=[f"{r:.3f}" for r in ranks]))
    fig.add_hline(y=0.99, line_dash="dash", line_color=C.BRAND["crimson"], annotation_text="model's own top 1%")
    fig.update_layout(yaxis=dict(range=[0, 1.05], title="Rank (percentile)"))
    return style(fig, "Rank in each CRS model")


def facts_table(row, df_all) -> pd.DataFrame:
    """This transaction's raw facts next to the typical (median) value of all transactions and of its own user type
    (peer group). Ratios are shown as percentages."""
    peers = df_all[df_all["user_type"] == row["user_type"]]
    rows = []
    for col, (label, unit) in C.RAW_FACT_COLS.items():
        val, typical, peer = float(row[col]), float(df_all[col].median()), float(peers[col].median())
        if unit == "ratio":
            val, typical, peer, unit = val * 100, typical * 100, peer * 100, "%"
        rows.append({"Feature": label, "Unit": unit, "This transaction": round(val, 1),
                     "Typical (median)": round(typical, 1), "Typical for user type": round(peer, 1),
                     "Higher than % of transactions": round(float((df_all[col] < float(row[col])).mean() * 100), 1),
                     "Higher than % of user type": round(float((peers[col] < float(row[col])).mean() * 100), 1)})
    return pd.DataFrame(rows)


@st.cache_data
def load_contributions() -> pd.DataFrame:
    return pd.read_parquet(C.CONTRIB_PATH)


def tx_contributions(tx_id: str) -> pd.DataFrame:
    c = load_contributions()
    return c[c["transaction_id"] == tx_id].sort_values("contribution", ascending=False)


def contribution_chart(c: pd.DataFrame):
    d = c[c["changed"]].sort_values("share")
    colors = [C.BRAND["crimson"] if v > 0 else C.BRAND["teal"] for v in d["share"]]
    fig = go.Figure(go.Bar(x=d["share"] * 100, y=d["feature"], orientation="h", marker_color=colors,
                           text=[f"{v:+.0f}%" for v in d["share"] * 100], textposition="auto", cliponaxis=False))
    lo, hi = min(d["share"].min() * 100, 0), max(d["share"].max() * 100, 0)
    fig.update_layout(xaxis=dict(title="Share of the push towards an alert (%)", range=[lo - 8, hi + 8]),
                      yaxis_title="")
    return style(fig, "What drove the score", height=380)


def crs_breakdown(row) -> pd.DataFrame:
    """How the CRS is built from one transaction's ranks."""
    ranks = {m: float(row[f"rank_{m}"]) for m in C.CRS_MODELS}
    parts = [{"Part": C.MODEL_INFO[m]["name"], "Rank": ranks[m], "Weight": C.WEIGHTS[m],
              "Contribution": (1 - C.ALPHA) * C.WEIGHTS[m] * ranks[m]} for m in C.CRS_MODELS]
    parts.append({"Part": "Highest rank (max term)", "Rank": max(ranks.values()), "Weight": C.ALPHA,
                  "Contribution": C.ALPHA * max(ranks.values())})
    return pd.DataFrame(parts)


def top_share(rank: float) -> str:
    """Rank 0.999 -> 'top 0.1%'."""
    return f"top {max((1 - rank) * 100, 0.1):.1f}%"


def build_evidence(row, df_all) -> dict:
    """Structured facts the LLM is allowed to talk about. Numbers are pre-formatted strings."""
    facts = facts_table(row, df_all)
    facts["gap"] = (facts["Higher than % of transactions"] - 50).abs()

    def fact_dict(r):
        return {"feature": r["Feature"], "unit": r["Unit"], "value": fmt(r["This transaction"]),
                "typical_median": fmt(r["Typical (median)"]),
                "typical_for_same_user_type": fmt(r["Typical for user type"]),
                "higher_than_percent_of_transactions": fmt(r["Higher than % of transactions"])}

    c = tx_contributions(row["transaction_id"])
    drivers = [{"feature": r["feature"], "share_of_push_percent": fmt(r["share"] * 100)}
               for _, r in c[c["share"] > 0.05].head(4).iterrows()]
    pulls = [{"feature": r["feature"], "share_of_push_percent": fmt(r["share"] * 100)}
             for _, r in c[c["share"] < -0.05].iterrows()]
    models = [{"model": C.MODEL_INFO[m]["name"], "position": top_share(float(row[f"rank_{m}"])),
               "in_own_top_1_percent": bool(row[f"flag_{m}"])} for m in C.CRS_MODELS]
    u = df_all[df_all["user_key"] == row["user_key"]]
    other = int(((u["tier"] != "Low") & (u["transaction_id"] != row["transaction_id"])).sum())
    return {
        "time": f"{row['timestamp']:%d %b %Y, %H:%M}", "station": row["station_name"],
        "station_state": row["station_state"], "border_station": bool(row["is_border_station"]),
        "user_type": row["user_type"], "ehailing_caution": row["user_type"].startswith("E-hailing"),
        "risk_tier": row["tier"], "crs_position": top_share(float(row["crs_norm"])),
        "models_flagging_count": int(row["n_models"]), "models": models,
        "drivers_of_the_score": drivers, "features_pulling_towards_normal": pulls,
        "most_extreme_facts": [fact_dict(r) for _, r in facts.sort_values("gap", ascending=False).head(4).iterrows()],
        "existing_rules_fired": [label for col, label in C.RULE_COLS.items() if bool(row[col])],
        "user_context": {"transactions_by_this_user": int(len(u)), "other_flagged_transactions_by_this_user": other,
                         "user_median_litres_per_fill": fmt(u["litres_dispensed"].median())},
    }


def template_explanation(ev: dict) -> str:
    """Fallback text, used when there is no API key or the LLM answer fails the check."""
    lines = []
    if ev["drivers_of_the_score"]:
        parts = [f"{d['feature']} ({d['share_of_push_percent']}%)" for d in ev["drivers_of_the_score"]]
        lines.append("**What drove the score:** " + ", ".join(parts) + " pushed this transaction into the "
                     f"{ev['risk_tier']} tier ({ev['crs_position']} of the CRS).")
    if ev["features_pulling_towards_normal"]:
        lines.append("Pulling towards normal: "
                     + ", ".join(d["feature"] for d in ev["features_pulling_towards_normal"]) + ".")
    facts = []
    for f in ev["most_extreme_facts"][:3]:
        unit = f["unit"] if f["unit"] in ("", "%") else f" {f['unit']}"
        peer = f", e-hailing typical {f['typical_for_same_user_type']}{unit}" if ev["ehailing_caution"] else ""
        facts.append(f"{f['feature'].lower()} {f['value']}{unit} (typical {f['typical_median']}{unit}{peer})")
    lines.append("**Supporting facts:** " + "; ".join(facts) + ".")
    seen = [f"{m['model']} ({m['position']})" for m in ev["models"] if m["in_own_top_1_percent"]]
    context = [f"{ev['time']} at {ev['station']}, {ev['station_state']}"
               + (" (border station)" if ev["border_station"] else "")]
    if seen:
        context.append("placed in their own top 1% by " + ", ".join(seen))
    if ev["existing_rules_fired"]:
        context.append("existing rules that fired: " + ", ".join(ev["existing_rules_fired"]))
    lines.append("**Context:** " + "; ".join(context) + ".")
    ctx = ev["user_context"]
    lines.append(f"**Worth checking:** this user's {ctx['other_flagged_transactions_by_this_user']} other flagged "
                 f"transactions, and how this fill compares with their usual {ctx['user_median_litres_per_fill']} L.")
    caution = "this is an unusual pattern that needs review, not a confirmed case."
    if ev["ehailing_caution"]:
        caution += (" E-hailing drivers' normal pattern is rare in the data, so compare it with other e-hailing "
                    "drivers first.")
    lines.append("**Caution:** " + caution)
    return "\n\n".join(lines)


# ---- LLM (Gemini). The key is read on the server only, never shown or saved.
def get_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            key = ""
    return key


def ask_gemini(ev: dict):
    from google import genai
    from google.genai import types
    prompt = (
        "You help a fuel-subsidy auditor understand why anomaly models flagged one transaction.\n"
        "Write exactly these five short parts, each starting with its bold label:\n"
        "**What drove the score:** name the features in drivers_of_the_score with their share_of_push_percent, "
        "largest first. If features_pulling_towards_normal is not empty, say in one clause what pulled the "
        "score down.\n"
        "**Supporting facts:** 2 or 3 facts from most_extreme_facts, each with its value and typical value. "
        "If ehailing_caution is true, also give typical_for_same_user_type as the e-hailing typical value. "
        "Link facts that belong together in one sentence (for example a large fill and a quota that is used up).\n"
        "**Context:** time, station and state, whether it is a border station, which models placed it in their "
        "own top 1% (use their position text), and any existing_rules_fired.\n"
        "**Worth checking:** 2 neutral things the auditor could look at, based on user_context.\n"
        "**Caution:** one sentence saying this is an unusual pattern, not a confirmed case. If ehailing_caution is "
        "true, add that e-hailing drivers' normal pattern is rare in the data, so compare with other e-hailing "
        "drivers first.\n"
        "Rules: use ONLY the evidence below. Copy numbers and their units exactly as given; never calculate "
        "new numbers. Write percentages with a % sign. Say 'unusual', never 'fraud'. Do not describe how the "
        "models work in general, do not give a verdict and do not tell the auditor what to decide.\n\n"
        f"Evidence:\n{json.dumps(ev, indent=2)}"
    )
    client = genai.Client(api_key=get_api_key())
    settings = dict(max_output_tokens=C.LLM_MAX_TOKENS)
    try:
        cfg = types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level="low"), **settings)
        resp = client.models.generate_content(model=C.LLM_MODEL, contents=prompt, config=cfg)
    except Exception:
        cfg = types.GenerateContentConfig(**settings)
        resp = client.models.generate_content(model=C.LLM_MODEL, contents=prompt, config=cfg)
    cut_off = "MAX_TOKENS" in str(resp.candidates[0].finish_reason) if resp.candidates else False
    return (resp.text or "").strip(), cut_off


def check_explanation(text: str, ev: dict):
    """Return (ok, reason). Rejects banned words and numbers that are not in the evidence."""
    if not text:
        return False, "empty answer"
    low = text.lower()
    for w in C.BANNED_WORDS:
        if w in low:
            return False, f"contains banned word '{w}'"
    allowed = {float(x) for x in re.findall(r"\d+(?:\.\d+)?", json.dumps(ev).replace(",", ""))}
    for x in re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")):
        if float(x) not in allowed and float(x) > 4:
            return False, f"number {x} is not in the evidence"
    return True, ""


def load_explanations() -> dict:
    if C.EXPLANATIONS_PATH.exists():
        return json.loads(C.EXPLANATIONS_PATH.read_text())
    return {}


def save_explanation(tx_id: str, text: str, source: str):
    data = load_explanations()
    data[tx_id] = {"text": text, "source": source}
    C.EXPLANATIONS_PATH.write_text(json.dumps(data, indent=2))


def generate_explanation(tx_id: str, ev: dict):
    """Ask Gemini, check the answer, fall back to the template. Returns a short status message."""
    if not get_api_key():
        save_explanation(tx_id, template_explanation(ev), "template")
        return "No API key found, so the template explanation was used."
    try:
        text, cut_off = ask_gemini(ev)
    except Exception as e:
        save_explanation(tx_id, template_explanation(ev), "template")
        return f"Gemini call failed ({type(e).__name__}), so the template explanation was used."
    ok, reason = check_explanation(text, ev)
    if cut_off:
        ok, reason = False, "the answer was cut off by the token limit"
    if ok:
        save_explanation(tx_id, text, "gemini")
        return "Explanation generated."
    save_explanation(tx_id, template_explanation(ev), "template")
    return f"Gemini answer rejected ({reason}), so the template explanation was used."


# ================================================================ models page
def metric_bar(metrics: pd.DataFrame, col: str, title: str):
    fig = px.bar(metrics, x="model", y=col, color="split", barmode="group", text=col,
                 color_discrete_sequence=[C.BRAND["blue"], C.BRAND["indigo"]])
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(xaxis_title="", yaxis_title=title, yaxis_range=[0, max(0.7, metrics[col].max() * 1.15)])
    return style(fig, f"{title}: April (selection) and May to July (test)", height=380)


def recall_type_chart(rec: pd.DataFrame, cols: list):
    d = rec.melt(id_vars=["anomaly_type", "n"], value_vars=cols, var_name="model", value_name="recall")
    colors = {C.MODEL_INFO[m]["name"]: C.MODEL_INFO[m]["color"] for m in C.MODELS}
    colors.update({"CRS (final)": C.BRAND["navy"], "Any model": C.BRAND["grey"], "Existing rules": C.BRAND["yellow"]})
    fig = px.bar(d, x="anomaly_type", y="recall", color="model", barmode="group", color_discrete_map=colors)
    fig.update_layout(xaxis_title="", yaxis_title="Recall at the 1% budget (%)")
    return style(fig, "April recall by anomaly type", height=400)


def weights_chart():
    names = [C.MODEL_INFO[m]["name"] for m in C.CRS_MODELS]
    fig = go.Figure(go.Bar(x=names, y=[C.WEIGHTS[m] for m in C.CRS_MODELS],
                           marker_color=[C.MODEL_INFO[m]["color"] for m in C.CRS_MODELS],
                           text=[C.WEIGHTS[m] for m in C.CRS_MODELS]))
    fig.update_layout(yaxis_title="Weight")
    return style(fig, "CRS weights (AE dropped)", height=300)
