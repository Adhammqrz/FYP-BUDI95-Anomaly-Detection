"""
configs.py - single place for paths, constants and display settings.
Nothing in the pages or utils.py should hard-code these values.
"""
import os
from pathlib import Path

try:                                   # .env is optional (python-dotenv)
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

# ----------------------------------------------------------------- app
APP_TITLE = "BUDI95 Anomaly Detection System"

# ----------------------------------------------------------------- paths
DASHBOARD_DIR = Path(__file__).resolve().parent
ROOT          = DASHBOARD_DIR.parent                 # fyp-project/
DATA_DIR      = ROOT / "dataset"
MODELS_DIR    = ROOT / "models"
TESTING_DIR   = Path(os.getenv("TESTING_DIR", MODELS_DIR / "injection_testing"))

ASSETS            = DASHBOARD_DIR / "assets"
EVIDENCE_DIR      = ASSETS / "evidence"
TABLE_PATH        = ASSETS / "dashboard_table.parquet"
INJECTED_PATH     = ASSETS / "injected_demo.parquet"
EXPLANATIONS_PATH = ASSETS / "explanations.json"
FEEDBACK_PATH     = ASSETS / "feedback.csv"
BUILD_INFO_PATH   = ASSETS / "build_info.json"

# files the BUILD SCRIPT reads (candidates are tried in order)
EVAL_RAW_CANDIDATES = [DATA_DIR / "processed" / "eval_dataset.csv", DATA_DIR / "eval_dataset.csv"]
SCORES_EVAL   = MODELS_DIR / "model_scores_eval.csv"
IDS_EVAL      = MODELS_DIR / "ids_eval.npy"
X_EVAL        = MODELS_DIR / "X_eval_scaled.npy"
AE_DIR        = MODELS_DIR / "ae_c4_ens10"
AE_PREFIX     = "ae_c4_ens10"
AE_SEEDS      = list(range(42, 52))
AE_HIDDEN     = [32, 16]
AE_BOTTLENECK = 8
INJECTED_SCORES = TESTING_DIR / "injection_scores.csv"
INJECTED_SCORES_STRONG = TESTING_DIR / "injection_scores_strong.csv"
INJECTED_FACTS  = TESTING_DIR / "injected_raw_facts.csv"

# ------------------------------------------------------------- colours
# palette taken from the BUDI Rakyat app, lightened for a light page
BRAND = {
    "indigo":  "#362C96",
    "navy":    "#0A1045",
    "yellow":  "#FDCB35",
    "blue":    "#3B9EF5",
    "crimson": "#BC2450",
    "page":    "#F3F2FA",
    "card":    "#FFFFFF",
}

# ------------------------------------------------------------ models / CRS
MODELS = ["IF", "LOF", "OCSVM", "AE"]                # fixed order
PFX    = {"IF": "if", "LOF": "lof", "OCSVM": "ocsvm", "AE": "ae"}
MODEL_INFO = {
    "IF": {
        "name": "Isolation Forest", "color": "#3B9EF5",
        "role": "Movement: fast travel and long jumps",
        "how": "Splits the data randomly many times. Transactions that get isolated in very few splits "
               "are unusual. Uses 14 behaviour features and 500 trees.",
        "why": "With all 34 columns the state and payment dummies dominated the splits. The 14 columns that "
               "best separate flagged rows point the trees at speed, gap, stations and quota.",
    },
    "LOF": {
        "name": "Local Outlier Factor", "color": "#7C5CFC",
        "role": "Cadence: rapid refills and station hopping",
        "how": "Compares how crowded a transaction's neighbourhood is against its 350 nearest "
               "neighbours. Sitting in a sparse area gives a high score.",
        "why": "Cosine distance with k = 350 mostly caught midnight transactions (69.6% night, lift 0.65 on "
               "impossible travel). Euclidean k = 350 gives lift 14.5x on impossible travel and 5.2x on hopping.",
    },
    "OCSVM": {
        "name": "One-Class SVM", "color": "#1BB5A0",
        "role": "Quota stress: heavy multi-station users",
        "how": "Learns a boundary around normal quota behaviour. Transactions outside the boundary "
               "score high. Shares the quota view with the Autoencoder.",
        "why": "The default gamma flagged rare categories (88.7% of flags driven by binary flags). Gamma at 0.3x "
               "scale and binary flags weighted 0.5 made it stable and behaviour-based.",
    },
    "AE": {
        "name": "Autoencoder", "color": "#E0609A",
        "role": "Quota stress and unusual feature combinations",
        "how": "Neural network (34-32-16-8-16-32-34) trained to rebuild normal transactions. "
               "A large rebuild error means an unusual combination. 10-seed ensemble.",
        "why": "A single network's top 1% changes a lot between seeds, so 10 seeds are averaged. Agreement "
               "between two 5-seed ensembles is still 0.515, below the 0.70 target.",
    },
}

CRS_NAME = "crs_v1_mean_max"
ALPHA    = 0.25
WEIGHTS  = {"IF": 0.15, "LOF": 0.30, "OCSVM": 0.15, "AE": 0.40}
EPS      = 1e-6
VOTE_RANK = 0.99            # a model "votes" when its rank >= this
BUDGET_Q  = 0.99            # dynamic top 1% alert budget

# ---------------------------------------------------------------- tiers
# RED    = every CRS alert (top 1%), must be reviewed
# YELLOW = flagged by at least one model but not a CRS alert (watchlist, sampled review)
# GREEN  = everything else
LEVEL_COLORS   = {"GREEN": "#1BB5A0", "YELLOW": "#FFA726", "RED": "#E53950"}
LEVEL_ORDER    = ["RED", "YELLOW", "GREEN"]

# ------------------------------------------------------ review workflow
STATUS_ORDER = ["Pending", "Reviewed", "Not flagged"]
DECISIONS    = ["Confirm unusual", "Dismiss as normal"]

# PRO-TRUST (Public Procurement Trustworthy AI), Sampaio et al. (2026)
# rename the three labels here if your thesis uses different stage names
PRO_TRUST_STEPS = [
    ("1. Flag",    "Four models score every transaction. The CRS combines them into a risk tier."),
    ("2. Explain", "The XAI layer shows why: model ranks, facts versus typical values, and a written summary."),
    ("3. Review",  "The auditor confirms or dismisses with a written reason. Every decision is logged."),
]

# ------------------------------------------------------------- display
RAW_FACT_COLS = {                                    # column -> (label, unit)
    "unique_stations_this_month":      ("Stations this month", ""),
    "hours_between_fills":             ("Hours since last fill", "h"),
    "implied_speed_kmh":               ("Implied speed", "km/h"),
    "consecutive_station_distance_km": ("Distance from last station", "km"),
    "litres_dispensed":                ("Litres this fill", "L"),
    "cumulative_monthly_litres":       ("Litres this month", "L"),
    "monthly_quota_utilization_rate":  ("Quota used", "ratio"),
    "over_quota_ratio":                ("Over-quota share of fill", "ratio"),
}
# which raw facts each model mainly reacts to (used to explain WHY a model voted)
# adjust if your feature sets differ; the AE has no fixed list, it uses its top error features
MODEL_FOCUS = {
    "IF":    ["implied_speed_kmh", "hours_between_fills", "unique_stations_this_month",
              "monthly_quota_utilization_rate", "consecutive_station_distance_km"],
    "LOF":   ["hours_between_fills", "implied_speed_kmh", "monthly_quota_utilization_rate",
              "unique_stations_this_month"],
    "OCSVM": ["monthly_quota_utilization_rate", "cumulative_monthly_litres", "over_quota_ratio",
              "unique_stations_this_month"],
    "AE":    [],
}
CONTEXT_COLS = ["station_id", "station_name", "station_state", "payment_method"]
PROFILE_FEATURES = ["unique_stations_this_month", "hours_between_fills", "implied_speed_kmh",
                    "cumulative_monthly_litres", "consecutive_station_distance_km"]

# ------------------------------------------------------------- privacy
DROP_PERSONAL = ["name", "age", "gender", "home_state", "user_id"]   # user_id is replaced by user_key
USER_SALT = os.getenv("USER_SALT", "change-me-in-env")

# ----------------------------------------------------------------- LLM
# the API key is NOT here. It is read from .env or .streamlit/secrets.toml (both git-ignored)
LLM_MODEL      = os.getenv("LLM_MODEL", "gemini-3.5-flash")   # check the exact id in Google AI Studio
LLM_MAX_TOKENS = 4000
BANNED_WORDS   = ["fraud", "fraudulent", "guilty", "criminal", "illegal", "theft", "stole"]
DISCLAIMER = ("Automated explanation. The models flag unusual patterns, "
              "not confirmed fraud. Review before any action.")
