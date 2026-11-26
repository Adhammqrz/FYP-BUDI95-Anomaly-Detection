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

ASSETS            = DASHBOARD_DIR / "assets"
EVIDENCE_DIR      = ASSETS / "evidence"
TABLE_PATH        = ASSETS / "dashboard_table.parquet"
CONTRIB_PATH      = ASSETS / "contributions.parquet"
EXPLANATIONS_PATH = ASSETS / "explanations.json"
FEEDBACK_PATH     = ASSETS / "feedback.csv"
BUILD_INFO_PATH   = ASSETS / "build_info.json"

# files the BUILD SCRIPTS read
EVAL_RAW      = DATA_DIR / "processed" / "eval_dataset.csv"
LABELS_PATH   = DATA_DIR / "raw_supervised" / "transaction_labels.csv"
SCORES_EVAL   = MODELS_DIR / "model_scores_eval.csv"
IDS_EVAL      = MODELS_DIR / "ids_eval.npy"
X_EVAL        = MODELS_DIR / "X_eval_scaled.npy"
PREPROCESS_CONFIG = MODELS_DIR / "preprocess_config.json"
CRS_CONFIG    = MODELS_DIR / "CRS" / "crs_config.json"

# ------------------------------------------------------------- colours
# palette taken from the BUDI Rakyat app, lightened for a light page
BRAND = {
    "indigo":  "#362C96",
    "navy":    "#0A1045",
    "yellow":  "#FDCB35",
    "blue":    "#3B9EF5",
    "crimson": "#BC2450",
    "teal":    "#2FA59A",
    "grey":    "#8A8AA3",
}
FONT = "Poppins, sans-serif"

# ------------------------------------------------------------ models / CRS
MODELS     = ["IF", "LOF", "OCSVM", "AE"]          # every model that was trained
CRS_MODELS = ["IF", "LOF", "OCSVM"]                # models inside the final CRS (AE dropped)
PFX = {"IF": "if", "LOF": "lof", "OCSVM": "ocsvm", "AE": "ae"}
MODEL_INFO = {
    "IF": {
        "name": "Isolation Forest", "color": "#3B9EF5",
        "role": "Isolates rare combinations of movement, gap and quota use",
        "how": "Builds 500 random trees on 512-row samples. Transactions isolated in very few splits are unusual.",
        "setting": "500 trees, max_samples 512, all 34 features",
    },
    "LOF": {
        "name": "Local Outlier Factor", "color": "#7C5CFC",
        "role": "Compares each transaction with its 500 nearest neighbours",
        "how": "A transaction in a much sparser neighbourhood than its neighbours gets a high score.",
        "setting": "Manhattan distance, k = 500",
    },
    "OCSVM": {
        "name": "One-Class SVM", "color": "#1BB5A0",
        "role": "Draws a boundary around normal refuelling behaviour",
        "how": "Transactions far outside the learned boundary score high.",
        "setting": "RBF kernel, gamma 1x scale, nu 0.05",
    },
    "AE": {
        "name": "Autoencoder", "color": "#E0609A",
        "role": "Rebuilds normal transactions; a large rebuild error is unusual",
        "how": "Neural network 34-24-4-24-34, averaged over 10 seeds.",
        "setting": "34-24-4-24-34, 10-seed ensemble (tested, not in the CRS)",
    },
}

CRS_NAME = "crs_final"
ALPHA    = 0.5
WEIGHTS  = {"IF": 0.30, "LOF": 0.45, "OCSVM": 0.25}
EPS      = 1e-6

# ---------------------------------------------------------------- tiers
# High   = every CRS alert (top 1% of eval), must be reviewed
# Medium = flagged by at least one CRS model but not a CRS alert (watchlist)
# Low    = everything else
TIER_ORDER  = ["High", "Medium", "Low"]
TIER_COLORS = {"High": "#BC2450", "Medium": "#F5A623", "Low": "#2FA59A"}
TIER_BADGE  = {"High": "red", "Medium": "orange", "Low": "green"}
PRIORITY_TEXT = {1: "Priority 1: flagged by 2+ models", 2: "Priority 2: flagged by one model",
                 3: "Priority 3: consensus only"}

# ------------------------------------------------------ review workflow
DECISIONS = ["Confirmed unusual", "False positive", "Needs follow-up"]
DECISION_COLORS = {"Confirmed unusual": "#BC2450", "False positive": "#2FA59A", "Needs follow-up": "#F5A623"}

# PRO-TRUST (Public Procurement Trustworthy AI), Sampaio et al. (2026)
PRO_TRUST_STEPS = [
    ("Detect", "Three unsupervised models score every transaction without labels."),
    ("Score", "The CRS combines their percentile ranks into one risk score and tier."),
    ("Explain", "Each alert shows model ranks, features versus typical values and a written summary."),
    ("Act", "An auditor confirms or dismisses each alert with a reason. Every decision is logged."),
]

# ------------------------------------------------------------- display
RAW_FACT_COLS = {                                    # column -> (label, unit)
    "litres_dispensed":                ("Litres this fill", "L"),
    "hours_between_fills":             ("Hours since last fill", "h"),
    "implied_speed_kmh":               ("Implied speed", "km/h"),
    "consecutive_station_distance_km": ("Distance from last station", "km"),
    "unique_stations_this_month":      ("Stations this month", ""),
    "cumulative_monthly_litres":       ("Litres this month", "L"),
    "monthly_quota_utilization_rate":  ("Quota used", "ratio"),
}
# behaviour features of the scaled matrix used for "furthest from typical" (one-hot dummies excluded)
DEVIATION_FEATURES = {
    "litres_dispensed": "Litres this fill",
    "hours_between_fills": "Hours since last fill",
    "consecutive_station_distance_km": "Distance from last station",
    "monthly_quota_utilization_rate": "Quota used",
    "days_until_quota_reset": "Days until quota reset",
    "unique_stations_this_month": "Stations this month",
    "implied_speed_kmh": "Implied speed",
    "is_border_station": "Border station",
    "is_midnight": "Midnight fill (00:00-05:59)",
    "quota_exhausted_flag": "Quota exhausted",
    "is_ehailing": "E-hailing user",
}
RULE_COLS = {                                        # existing rule flags -> label
    "is_impossible_travel":      "Impossible travel (> 130 km/h)",
    "flag_border_long_jump":     "Border long jump (>= 300 km)",
    "flag_border_quota_max":     "Border fill at >= 95% quota",
    "flag_high_station_hopping": "Station hopping (>= 6 stations)",
    "flag_ehailing_high_util":   "E-hailing utilisation > 0.35",
}
CONTEXT_COLS = ["station_id", "station_name", "station_state", "payment_method"]
PROFILE_FEATURES = ["litres_dispensed", "hours_between_fills", "implied_speed_kmh",
                    "unique_stations_this_month", "monthly_quota_utilization_rate"]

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
EHAILING_NOTE = ("E-hailing drivers are only 1.7% of transactions, so the models see their normal pattern as rare. "
                 "On the labelled months, 4.4% of normal e-hailing transactions reached High, against 0.07% for "
                 "regular drivers. Compare this transaction with other e-hailing drivers before deciding.")
