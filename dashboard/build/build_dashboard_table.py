"""
build/build_dashboard_table.py

Offline script. Reads ../dataset and ../models and writes one masked, tiered table
into dashboard/assets/. Labels are NOT copied into the table: the audit pages work
from scores and evidence only, as a real auditor would.

Run from the dashboard folder:
    python build/build_dashboard_table.py
"""
import sys, json, hashlib, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
import configs as C


def mask_user(uid: str) -> str:
    h = hashlib.sha256(f"{C.USER_SALT}|{uid}".encode()).hexdigest()
    return "U-" + h[:8].upper()


def assign_tier(crs_flag: pd.Series, n_models: pd.Series) -> pd.Series:
    tier = np.select([crs_flag == 1, n_models >= 1], ["High", "Medium"], default="Low")
    return pd.Series(tier, index=crs_flag.index)


def top_deviations(X: np.ndarray, feats: list, k: int = 3) -> list:
    """Per row: the k behaviour features furthest from the training mean (scaled units)."""
    idx = [feats.index(f) for f in C.DEVIATION_FEATURES]
    Z = X[:, idx]
    order = np.argsort(-np.abs(Z), axis=1)[:, :k]
    names = list(C.DEVIATION_FEATURES.values())
    return ["; ".join(f"{names[j]} ({'higher' if z[j] > 0 else 'lower'} than typical)" for j in row)
            for row, z in zip(order, Z)]


def main():
    C.ASSETS.mkdir(exist_ok=True, parents=True)

    # 1. load and align by id
    sc = pd.read_csv(C.SCORES_EVAL)
    ids = np.load(C.IDS_EVAL, allow_pickle=True)
    raw = pd.read_csv(C.EVAL_RAW)
    crs_cfg = json.load(open(C.CRS_CONFIG))
    assert (sc["transaction_id"].to_numpy() == ids).all(), "score file not aligned to ids_eval.npy"
    assert crs_cfg["models"] == C.CRS_MODELS and crs_cfg["alpha"] == C.ALPHA, "configs.py differs from crs_config.json"
    raw = raw.set_index("transaction_id").loc[ids].reset_index()

    # 2. ids, time, context
    t = pd.DataFrame({"transaction_id": ids})
    ts = pd.to_datetime(raw["transaction_timestamp"])
    t["timestamp"], t["date"] = ts, ts.dt.normalize()
    t["week"] = ts.dt.to_period("W").dt.start_time
    t["month"] = ts.dt.to_period("M").dt.start_time
    t["user_key"] = raw["user_id"].astype(str).map(mask_user)
    for c in C.CONTEXT_COLS:
        t[c] = raw[c].astype(str)
    t["station_lat"], t["station_lng"] = raw["station_lat"], raw["station_lng"]
    t["is_border_station"] = raw["is_border_station"].astype(bool)
    t["user_type"] = np.where(raw["is_ehailing"].astype(bool), "E-hailing (800 L)", "Regular (200 L)")
    t["monthly_quota_litres"] = raw["monthly_quota_litres"]

    # 3. raw facts and subsidy value
    for c in C.RAW_FACT_COLS:
        t[c] = pd.to_numeric(raw[c], errors="coerce")
    t["subsidised_litres"] = raw["subsidised_litres"]
    t["ron95"], t["ron95_budi95"] = raw["ron95"], raw["ron95_budi95"]
    t["subsidy_per_litre"] = raw["ron95"] - raw["ron95_budi95"]
    t["subsidy_rm"] = t["subsidised_litres"] * t["subsidy_per_litre"]
    for c in C.RULE_COLS:
        t[c] = raw[c].astype(bool)
    t["any_rule"] = t[list(C.RULE_COLS)].any(axis=1)

    # 4. ranks, flags and the stored CRS
    for m in C.MODELS:
        t[f"rank_{m}"] = sc[f"{C.PFX[m]}_norm"].to_numpy()
        t[f"flag_{m}"] = sc[f"{C.PFX[m]}_flag"].astype(int).to_numpy()
    for c in ["crs_raw", "crs_norm", "crs_flag", "n_models", "review_priority"]:
        t[c] = sc[c].to_numpy()
    t["crs_reason"] = sc["crs_reason"].fillna("").to_numpy()
    t["tier"] = assign_tier(t["crs_flag"], t["n_models"])
    t["flagged_by"] = ["+".join(m for m in C.CRS_MODELS if r[f"flag_{m}"]) or "-"
                       for _, r in t[[f"flag_{m}" for m in C.CRS_MODELS]].iterrows()]

    # 5. features furthest from typical (High and Medium only)
    feats = json.load(open(C.PREPROCESS_CONFIG))["feature_cols"]
    X = np.load(C.X_EVAL)
    assert X.shape == (len(t), len(feats))
    t["top_features"] = ""
    mask = (t["tier"] != "Low").to_numpy()
    t.loc[mask, "top_features"] = top_deviations(X[mask], feats)

    # 6. privacy and checks
    leaked = [c for c in t.columns if c in C.DROP_PERSONAL]
    assert not leaked, f"personal columns present: {leaked}"
    assert t["transaction_id"].is_unique
    assert int(t["crs_flag"].sum()) == crs_cfg["threshold"]["eval_alert_count"]
    print("tier counts:", t["tier"].value_counts().to_dict())
    print("priority among High:", t.loc[t["tier"] == "High", "review_priority"].value_counts().sort_index().to_dict())

    # 7. save
    t.to_parquet(C.TABLE_PATH, index=False)
    info = {"built": datetime.datetime.now().isoformat(timespec="seconds"), "crs_name": C.CRS_NAME,
            "rows": int(len(t)), "alerts": int(t["crs_flag"].sum()),
            "period": f"{t['date'].min():%d %b %Y} to {t['date'].max():%d %b %Y}"}
    C.BUILD_INFO_PATH.write_text(json.dumps(info, indent=2))
    print(f"saved {C.TABLE_PATH}  ({len(t):,} rows, {t.shape[1]} columns)")
    print("null counts (non-zero only):\n", t.isna().sum()[lambda s: s > 0].to_string() or "none")


if __name__ == "__main__":
    main()
