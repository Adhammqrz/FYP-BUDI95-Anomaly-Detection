"""utils.py - shared helpers for every page."""
import os
import re
import json
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import configs as C


# =============================================================== loading
@st.cache_data
def load_table() -> pd.DataFrame:
    return pd.read_parquet(C.TABLE_PATH)


def load_evidence(name: str):
    """Read assets/evidence/<name>.csv. Returns None if the file is missing."""
    path = C.EVIDENCE_DIR / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


def warn_if_dummy(*frames):
    """Show a warning when any evidence file still has the is_dummy column set to 1."""
    for f in frames:
        if f is not None and "is_dummy" in f.columns and (f["is_dummy"] == 1).any():
            st.warning("Some numbers below are placeholders. Replace the CSVs in assets/evidence/ "
                       "with your thesis results (see README.txt there).")
            return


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
    """Add decision + status columns (latest decision per transaction wins)."""
    fb = load_feedback().drop_duplicates("transaction_id", keep="last").set_index("transaction_id")
    df = df.copy()
    df["decision"] = df["transaction_id"].map(fb["decision"]).fillna("")
    df["status"] = np.where(df["decision"] != "", "Reviewed",
                            np.where(df["level"] != "GREEN", "Pending", "Not flagged"))
    return df


# ============================================================ global filter
def sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Draw the sidebar filters once (in main.py) and return the filtered table."""
    st.sidebar.markdown("### Filters")
    dmin, dmax = df["date"].min().date(), df["date"].max().date()
    dates = st.sidebar.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
    all_states = sorted(df["station_state"].unique())
    states = st.sidebar.multiselect("State", all_states, default=all_states)
    levels = st.sidebar.multiselect("Risk level", C.LEVEL_ORDER, default=C.LEVEL_ORDER)
    status = st.sidebar.multiselect("Review status", C.STATUS_ORDER, default=C.STATUS_ORDER)
    votes = st.sidebar.slider("Minimum model votes", 0, 4, 0)

    # date_input gives one date while the user is still picking the second one
    start = dates[0] if len(dates) > 0 else dmin
    end = dates[1] if len(dates) > 1 else dmax

    mask = ((df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))
            & df["station_state"].isin(states) & df["level"].isin(levels)
            & df["status"].isin(status) & (df["votes"] >= votes))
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
    """Unfiltered table (used for 'typical' values and looking up one transaction)."""
    return st.session_state["df_all"]


# ================================================================== styling
def inject_css():
    st.markdown(f"""
    <style>
    [data-testid="stMetric"] {{
        background: {C.BRAND['card']}; border-radius: 14px; padding: 14px 16px;
        box-shadow: 0 1px 4px rgba(10,16,69,0.10);
    }}
    .banner {{
        background: linear-gradient(90deg, {C.BRAND['navy']}, {C.BRAND['indigo']});
        color: white; padding: 18px 24px; border-radius: 16px; margin-bottom: 14px;
    }}
    .banner h2 {{ margin: 0; color: white; }}
    .banner p {{ margin: 4px 0 0 0; color: #D9D6F5; }}
    .step {{
        background: {C.BRAND['card']}; border-left: 6px solid {C.BRAND['yellow']};
        border-radius: 12px; padding: 12px 16px; height: 100%;
        box-shadow: 0 1px 4px rgba(10,16,69,0.10);
    }}
    .step b {{ color: {C.BRAND['indigo']}; }}
    .box {{
        background: {C.BRAND['card']}; border-radius: 14px; padding: 14px 18px;
        box-shadow: 0 1px 4px rgba(10,16,69,0.10); height: 100%;
    }}
    .chip {{ color: white; padding: 3px 12px; border-radius: 12px; font-weight: 600; }}
    </style>
    """, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = ""):
    st.markdown(f'<div class="banner"><h2>{title}</h2><p>{subtitle}</p></div>', unsafe_allow_html=True)


def level_chip(level: str) -> str:
    return f'<span class="chip" style="background:{C.LEVEL_COLORS[level]}">{level}</span>'


def pro_trust_strip():
    cols = st.columns(len(C.PRO_TRUST_STEPS))
    for col, (title, text) in zip(cols, C.PRO_TRUST_STEPS):
        col.markdown(f'<div class="step"><b>{title}</b><br>{text}</div>', unsafe_allow_html=True)
    st.caption("Built on the PRO-TRUST (Public Procurement Trustworthy AI) pipeline, Sampaio et al. (2026): "
               "technical explainability combined with governance and human oversight.")


def style(fig, title: str = "", height: int = 340):
    fig.update_layout(title=title, height=height, margin=dict(t=50, b=20, l=10, r=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend_title_text="")
    return fig


# ================================================================ charts: overview
def level_donut(df):
    counts = (df["level"].value_counts().reindex(C.LEVEL_ORDER, fill_value=0)
                .rename_axis("level").reset_index(name="count"))
    fig = px.pie(counts, names="level", values="count", hole=0.55, color="level",
                 color_discrete_map=C.LEVEL_COLORS, category_orders={"level": C.LEVEL_ORDER})
    fig.update_traces(textinfo="label+value", sort=False)
    fig.update_layout(showlegend=False)
    return style(fig, "Transactions by risk level")


def alerts_over_time(df):
    d = df[df["level"] != "GREEN"].groupby(["week", "level"]).size().reset_index(name="count")
    fig = px.bar(d, x="week", y="count", color="level", color_discrete_map=C.LEVEL_COLORS,
                 category_orders={"level": C.LEVEL_ORDER})
    fig.update_layout(xaxis_title="", yaxis_title="Flagged transactions")
    return style(fig, "Flagged transactions per week")


def alerts_by_state(df):
    d = df[df["level"] != "GREEN"].groupby(["station_state", "level"]).size().reset_index(name="count")
    order = d.groupby("station_state")["count"].sum().sort_values().index.tolist()
    fig = px.bar(d, x="count", y="station_state", color="level", orientation="h",
                 color_discrete_map=C.LEVEL_COLORS, category_orders={"station_state": order})
    fig.update_layout(xaxis_title="Flagged transactions", yaxis_title="")
    return style(fig, "Flagged transactions by station state")


def votes_bar(df):
    alerts = df[df["crs_flag"] == 1]
    counts = alerts["votes"].value_counts().reindex(range(5), fill_value=0).reset_index()
    counts.columns = ["votes", "count"]
    fig = px.bar(counts, x="votes", y="count", text="count", color_discrete_sequence=[C.BRAND["indigo"]])
    fig.update_layout(xaxis_title="Models voting (rank >= 0.99)", yaxis_title="CRS alerts")
    return style(fig, "How many models agree on each alert")


def model_flags_bar(df):
    names = [C.MODEL_INFO[m]["name"] for m in C.MODELS] + ["CRS (ensemble)"]
    counts = [int(df[f"flag_{m}"].sum()) for m in C.MODELS] + [int(df["crs_flag"].sum())]
    colors = [C.MODEL_INFO[m]["color"] for m in C.MODELS] + [C.BRAND["navy"]]
    fig = go.Figure(go.Bar(x=names, y=counts, marker_color=colors, text=counts))
    fig.update_layout(yaxis_title="Flagged transactions")
    return style(fig, "Transactions flagged by each model")


# ================================================================ users
@st.cache_data
def user_means() -> pd.DataFrame:
    return load_table().groupby("user_key")[C.PROFILE_FEATURES].mean()


def user_summary(df) -> pd.DataFrame:
    g = df.groupby("user_key")
    out = pd.DataFrame({
        "transactions": g.size(),
        "red": g["level"].apply(lambda s: int((s == "RED").sum())),
        "yellow": g["level"].apply(lambda s: int((s == "YELLOW").sum())),
        "max_crs": g["crs_norm"].max(),
        "pending": g["status"].apply(lambda s: int((s == "Pending").sum())),
    })
    return out.sort_values(["red", "yellow", "max_crs"], ascending=False).reset_index()


def user_timeline(u):
    fig = px.scatter(u, x="timestamp", y="litres_dispensed", color="level",
                     color_discrete_map=C.LEVEL_COLORS, category_orders={"level": C.LEVEL_ORDER},
                     hover_data=["transaction_id", "station_name", "crs_norm"])
    fig.update_layout(xaxis_title="", yaxis_title="Litres this fill")
    return style(fig, "Fills over time")


def user_vs_population(user_key: str):
    """Percentile of the user's average feature among all users (50 = typical)."""
    pct = user_means().rank(pct=True).loc[user_key] * 100
    labels = [C.RAW_FACT_COLS[c][0] for c in pct.index]
    fig = go.Figure(go.Bar(x=pct.values, y=labels, orientation="h", marker_color=C.BRAND["indigo"]))
    fig.add_vline(x=50, line_dash="dash", line_color="grey")
    fig.update_layout(xaxis=dict(range=[0, 100], title="Percentile among all users"))
    return style(fig, "This user's averages compared with all users")


# ====================================================== transaction + XAI
def fmt(v) -> str:
    return f"{float(v):.1f}"


def rank_chart(row):
    names = [C.MODEL_INFO[m]["name"] for m in C.MODELS]
    ranks = [float(row[f"rank_{m}"]) for m in C.MODELS]
    colors = [C.MODEL_INFO[m]["color"] for m in C.MODELS]
    fig = go.Figure(go.Bar(x=names, y=ranks, marker_color=colors, text=[f"{r:.3f}" for r in ranks]))
    fig.add_hline(y=C.VOTE_RANK, line_dash="dash", line_color=C.BRAND["crimson"],
                  annotation_text="vote threshold 0.99")
    fig.update_layout(yaxis=dict(range=[0, 1.05], title="Rank (percentile)"))
    return style(fig, "How unusual each model finds this transaction")


def facts_table(row, df_all) -> pd.DataFrame:
    """This transaction's raw facts next to the typical (median) value."""
    rows = []
    for col, (label, unit) in C.RAW_FACT_COLS.items():
        val = float(row[col])
        pct = float((df_all[col] < val).mean() * 100)
        rows.append({"Feature": label, "Unit": unit, "This transaction": round(val, 2),
                     "Typical (median)": round(float(df_all[col].median()), 2),
                     "Higher than % of transactions": round(pct, 1)})
    return pd.DataFrame(rows)


def build_evidence(row, df_all) -> dict:
    """Structured facts the LLM is allowed to talk about. Numbers are pre-formatted."""
    facts = facts_table(row, df_all)
    col_of = {label: col for col, (label, _) in C.RAW_FACT_COLS.items()}
    facts["col"] = facts["Feature"].map(col_of)

    def fact_dict(r):
        return {"feature": r["Feature"], "unit": r["Unit"], "value": fmt(r["This transaction"]),
                "typical_median": fmt(r["Typical (median)"]),
                "higher_than_percent_of_transactions": fmt(r["Higher than % of transactions"])}

    # models: rank, vote, and (for strong models) the facts they react to
    models = []
    for m in C.MODELS:
        rank = float(row[f"rank_{m}"])
        entry = {"model": C.MODEL_INFO[m]["name"], "looks_at": C.MODEL_INFO[m]["role"],
                 "rank_percent": fmt(rank * 100), "voted": bool(rank >= C.VOTE_RANK)}
        if rank >= 0.95 and C.MODEL_FOCUS[m]:
            entry["related_facts"] = [fact_dict(r) for _, r in facts[facts["col"].isin(C.MODEL_FOCUS[m])].iterrows()]
        models.append(entry)

    # CRS: who pushed the score
    ranks = {m: float(row[f"rank_{m}"]) for m in C.MODELS}
    top_weighted = max(C.MODELS, key=lambda m: C.WEIGHTS[m] * ranks[m])
    top_rank = max(C.MODELS, key=lambda m: ranks[m])

    # user context from the unfiltered table
    u = df_all[df_all["user_key"] == row["user_key"]]
    other_flagged = int(((u["level"] != "GREEN") & (u["transaction_id"] != row["transaction_id"])).sum())

    facts["gap"] = (facts["Higher than % of transactions"] - 50).abs()
    ev = {
        "timestamp": str(row["timestamp"])[:16],
        "station_state": row["station_state"],
        "risk_level": row["level"],
        "crs_percentile": fmt(row["crs_norm"] * 100),
        "models_voting_count": int(row["votes"]),
        "models": models,
        "crs_driver": {"largest_weighted_contribution": C.MODEL_INFO[top_weighted]["name"],
                       "highest_rank_model": C.MODEL_INFO[top_rank]["name"]},
        "most_extreme_facts": [fact_dict(r) for _, r in facts.sort_values("gap", ascending=False).head(4).iterrows()],
        "user_context": {"transactions_by_this_user": int(len(u)),
                         "other_flagged_transactions_by_this_user": other_flagged,
                         "user_median_litres_per_fill": fmt(u["litres_dispensed"].median())},
    }
    if row["ae_top_features"]:
        ev["autoencoder_hardest_features_to_rebuild"] = row["ae_top_features"]
    return ev


def template_explanation(ev: dict) -> str:
    """Fallback text, used when there is no API key or the LLM answer fails the check."""
    voted = [m["model"] for m in ev["models"] if m["voted"]]
    lines = [f"**What stood out:** this transaction is in the {ev['risk_level']} tier "
             f"(CRS percentile {ev['crs_percentile']})."]
    for f in ev["most_extreme_facts"][:3]:
        unit = f" {f['unit']}" if f["unit"] else ""
        lines.append(f"{f['feature']} was {f['value']}{unit} against a typical {f['typical_median']}{unit}.")
    seen = []
    for m in ev["models"]:
        if m["voted"] or "related_facts" in m:
            seen.append(f"{m['model']} (rank {m['rank_percent']}, looks at: {m['looks_at'].lower()})")
    if seen:
        lines.append("**What each model saw:** " + "; ".join(seen) + ".")
    if "autoencoder_hardest_features_to_rebuild" in ev:
        lines.append("The autoencoder found these features hardest to rebuild: "
                     f"{ev['autoencoder_hardest_features_to_rebuild']}.")
    lines.append("**How the models agree:** " + (", ".join(voted) + " passed the vote threshold."
                 if voted else "no model passed the vote threshold; several were moderately high."))
    ctx = ev["user_context"]
    lines.append(f"**Worth checking:** this user has {ctx['other_flagged_transactions_by_this_user']} other "
                 "flagged transactions; compare this fill with their usual pattern.")
    lines.append("**Caution:** this is an unusual pattern that needs review, not a confirmed case.")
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
        "You help a fuel-subsidy auditor understand why anomaly models flagged a transaction.\n"
        "Write the answer in exactly these five short labelled parts, using bold labels:\n"
        "**What stood out:** the 2 or 3 most extreme facts versus typical values.\n"
        "**What each model saw:** for each model that voted or ranked high, say what it looks at and "
        "link it to the related facts.\n"
        "**How the models agree:** whether several models agree or one model drives the score, and "
        "what the autoencoder features show if given.\n"
        "**Worth checking:** 2 neutral things the auditor could look at, based on the user context.\n"
        "**Caution:** one sentence saying this is an unusual pattern, not a confirmed case.\n"
        "Rules: use ONLY the evidence below. Copy numbers exactly as given and never calculate new "
        "numbers. Say 'unusual', never 'fraud'. Do not give a verdict or tell the auditor what to decide.\n\n"
        f"Evidence:\n{json.dumps(ev, indent=2)}"
    )
    client = genai.Client(api_key=get_api_key())
    # thinking tokens count toward the output limit, so ask for low thinking and a roomy limit
    settings = dict(max_output_tokens=C.LLM_MAX_TOKENS)
    try:
        cfg = types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level="low"), **settings)
        resp = client.models.generate_content(model=C.LLM_MODEL, contents=prompt, config=cfg)
    except Exception:                          # this model/SDK may not accept thinking_level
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
        if float(x) not in allowed and float(x) > 4:       # small counts like '2 of 4 models' are fine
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
    except Exception as e:                       # print only the error type, never details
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


# ================================================================ CRS / models page
def crs_breakdown(row) -> pd.DataFrame:
    """Show how the CRS is built from one transaction's four ranks."""
    parts = [{"Part": C.MODEL_INFO[m]["name"], "Rank": float(row[f"rank_{m}"]), "Weight": C.WEIGHTS[m],
              "Contribution": (1 - C.ALPHA) * C.WEIGHTS[m] * float(row[f"rank_{m}"])} for m in C.MODELS]
    top = max(float(row[f"rank_{m}"]) for m in C.MODELS)
    mean = np.mean([float(row[f"rank_{m}"]) for m in C.MODELS])
    parts.append({"Part": "Highest rank (max term)", "Rank": top, "Weight": C.ALPHA,
                  "Contribution": C.ALPHA * top})
    parts.append({"Part": "Tie-breaker (mean rank)", "Rank": mean, "Weight": C.EPS,
                  "Contribution": C.EPS * mean})
    return pd.DataFrame(parts)


def weights_chart():
    names = [C.MODEL_INFO[m]["name"] for m in C.MODELS]
    fig = go.Figure(go.Bar(x=names, y=[C.WEIGHTS[m] for m in C.MODELS],
                           marker_color=[C.MODEL_INFO[m]["color"] for m in C.MODELS],
                           text=[C.WEIGHTS[m] for m in C.MODELS]))
    fig.update_layout(yaxis_title="Weight")
    return style(fig, "CRS weights", height=300)


def recall_chart(rec: pd.DataFrame, title: str = "Recall by anomaly type: single models vs CRS"):
    d = rec.drop(columns=["is_dummy", "set"], errors="ignore").melt("anomaly_type", var_name="model", value_name="recall")
    colors = {m: C.MODEL_INFO[m]["color"] for m in C.MODELS}
    colors["CRS"] = C.BRAND["navy"]
    fig = px.bar(d, x="anomaly_type", y="recall", color="model", barmode="group", color_discrete_map=colors,
                 text="recall")
    fig.update_traces(texttemplate="%{text:.0f}", textposition="outside")
    fig.update_layout(xaxis_title="", yaxis_title="Recall at the 468 budget (%)")
    return style(fig, title, height=380)


def loo_chart(loo: pd.DataFrame):
    d = loo.melt("removed_model", value_vars=["weak_recall_drop", "strong_recall_drop"],
                 var_name="test", value_name="drop")
    d["test"] = d["test"].map({"weak_recall_drop": "Weak anomalies", "strong_recall_drop": "Strong anomalies"})
    fig = px.bar(d, x="removed_model", y="drop", color="test", barmode="group",
                 color_discrete_sequence=[C.BRAND["blue"], C.BRAND["indigo"]])
    fig.update_layout(xaxis_title="Model removed from the CRS", yaxis_title="Recall drop (points)")
    return style(fig, "Leave-one-out: what is lost without each model")


def overlap_chart(votes: pd.DataFrame):
    fig = px.bar(votes, x="votes", y="rows", text="rows", color_discrete_sequence=[C.BRAND["indigo"]])
    fig.update_layout(xaxis_title="Number of models flagging the row", yaxis_title="Rows")
    return style(fig, "Overlap between model flags (rows flagged by at least one model)", height=320)


def model_heatmap(mat: pd.DataFrame, title: str, fmt: str = ".2f"):
    names = [C.MODEL_INFO[m]["name"] for m in mat.columns]
    fig = px.imshow(mat.to_numpy(), x=names, y=names, text_auto=fmt, aspect="auto",
                    color_continuous_scale=["#FFFFFF", C.BRAND["blue"], C.BRAND["indigo"]])
    fig.update_layout(coloraxis_showscale=False)
    return style(fig, title, height=360)


def spearman_matrix(df) -> pd.DataFrame:
    ranks = df[[f"rank_{m}" for m in C.MODELS]].set_axis(C.MODELS, axis=1)
    return ranks.corr(method="spearman")


def shared_flags_matrix(df) -> pd.DataFrame:
    f = df[[f"flag_{m}" for m in C.MODELS]].set_axis(C.MODELS, axis=1).astype(int)
    return f.T @ f


def unique_cohorts(df) -> pd.DataFrame:
    """Raw-unit medians of rows flagged by only one model, versus rows no model flagged."""
    f = df[[f"flag_{m}" for m in C.MODELS]].set_axis(C.MODELS, axis=1).astype(bool)
    n = f.sum(axis=1)
    groups = {f"{C.MODEL_INFO[m]['name']} only": f[m] & (n == 1) for m in C.MODELS}
    groups["Two or more models"], groups["Not flagged"] = n >= 2, n == 0
    cols = [c for c in C.PROFILE_FEATURES if c in df.columns]
    out = pd.DataFrame({k: df.loc[v, cols].median() for k, v in groups.items()}).T.round(1)
    out.insert(0, "rows", [int(v.sum()) for v in groups.values()])
    return out.rename(columns={c: C.RAW_FACT_COLS.get(c, (c, ""))[0] for c in cols})
