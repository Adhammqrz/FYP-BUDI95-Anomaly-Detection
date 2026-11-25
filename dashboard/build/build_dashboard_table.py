"""
build/build_dashboard_table.py

Offline script. The ONLY code that reads ../data and ../models.
Writes a masked, joined, tiered table into dashboard/assets/.

Run from the dashboard folder:
    python build/build_dashboard_table.py            # full build
    python build/build_dashboard_table.py --skip-ae  # skip AE top-feature step (no torch needed)

Optional injected demo rows: export from the notebook
    injection_scores.csv      (already saved: inj_type, inj_seed, <M>_pct columns, in injection order)
    injected_raw_facts.csv    (same row order: the RAW columns of the injected frame, e.g.
                               inj[103][[...facts...]].to_csv(...))
"""
import sys, json, glob, hashlib, argparse, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
import configs as C


# ------------------------------------------------------------------ helpers
def find_file(candidates):
    for p in candidates:
        if Path(p).exists():
            return Path(p)
    hits = glob.glob(str(C.DATA_DIR / "**" / Path(candidates[0]).name), recursive=True)
    if hits:
        return Path(hits[0])
    raise FileNotFoundError(f"None of these exist: {[str(c) for c in candidates]}")


def mask_user(uid: str) -> str:
    h = hashlib.sha256(f"{C.USER_SALT}|{uid}".encode()).hexdigest()
    return "U-" + h[:8].upper()


def assign_level(crs_flag: pd.Series, n_models: pd.Series) -> pd.Series:
    red = crs_flag == 1
    yellow = n_models >= 1
    return pd.Series(np.select([red, yellow], ["RED", "YELLOW"], default="GREEN"), index=crs_flag.index)


def review_priority(level: pd.Series, n_models: pd.Series) -> pd.Series:
    """Order inside RED: 1 = flagged by 2+ models, 2 = by one model, 3 = consensus only. Others 9."""
    p = np.select([n_models >= 2, n_models == 1], [1, 2], default=3)
    return pd.Series(np.where(level == "RED", p, 9), index=level.index)


def crs_from_ranks(ranks: pd.DataFrame) -> np.ndarray:
    r = ranks[C.MODELS].to_numpy()
    w = np.array([C.WEIGHTS[m] for m in C.MODELS])
    return (1 - C.ALPHA) * (r @ w) + C.ALPHA * r.max(axis=1) + C.EPS * r.mean(axis=1)


def reason_text(ranks: pd.DataFrame) -> list:
    voted = ranks[C.MODELS] >= C.VOTE_RANK
    lead = (ranks[C.MODELS] * pd.Series(C.WEIGHTS)[C.MODELS]).idxmax(axis=1)
    return [("+".join(m for m in C.MODELS if v[m]) or f"consensus(lead:{l})")
            for (_, v), l in zip(voted.iterrows(), lead)]


# --------------------------------------------------------- AE top features
def ae_top_features(k=3):
    """Per-row names of the k features with the largest mean squared reconstruction error."""
    import torch, torch.nn as nn

    class FlexibleAE(nn.Module):
        def __init__(self, n_in, hidden, code):
            super().__init__()
            enc, prev = [], n_in
            for h in hidden:
                enc += [nn.Linear(prev, h), nn.ReLU()]; prev = h
            enc += [nn.Linear(prev, code)]
            dec, prev = [], code
            for h in reversed(hidden):
                dec += [nn.Linear(prev, h), nn.ReLU()]; prev = h
            dec += [nn.Linear(prev, n_in)]
            self.encoder, self.decoder = nn.Sequential(*enc), nn.Sequential(*dec)
        def forward(self, x):
            return self.decoder(self.encoder(x))

    cfg = json.load(open(C.AE_DIR / f"{C.AE_PREFIX}_config.json"))
    feats = cfg["feature_names"]
    X = torch.tensor(np.load(C.X_EVAL), dtype=torch.float32)
    err = np.zeros(X.shape, dtype=np.float64)
    for s in C.AE_SEEDS:
        m = FlexibleAE(len(feats), C.AE_HIDDEN, C.AE_BOTTLENECK)
        m.load_state_dict(torch.load(C.AE_DIR / f"{C.AE_PREFIX}_seed{s}.pt", map_location="cpu"))
        m.eval()
        with torch.no_grad():
            err += ((m(X) - X) ** 2).numpy()
    err /= len(C.AE_SEEDS)
    top = np.argsort(-err, axis=1)[:, :k]
    return [", ".join(feats[j] for j in row) for row in top]


# ----------------------------------------------------------- injected demo
def build_injected(clean_crs_sorted: np.ndarray, n_keep=20, seed=103):
    if not (C.INJECTED_SCORES.exists() and C.INJECTED_FACTS.exists()):
        print("[injected] source files not found, skipping demo set")
        return None
    sc = pd.read_csv(C.INJECTED_SCORES)
    facts = pd.read_csv(C.INJECTED_FACTS)
    assert len(sc) == len(facts), "injected scores and facts must be the same length/order"
    d = pd.concat([sc[["inj_type", "inj_seed"]].reset_index(drop=True), facts.reset_index(drop=True)], axis=1)
    for m in C.MODELS:
        d[f"rank_{m}"] = sc[f"{m}_pct"].to_numpy()
        d[f"flag_{m}"] = sc[f"{m}_flag"].astype(int).to_numpy()
    d = d[sc["inj_seed"] == seed].copy()
    ranks = d[[f"rank_{m}" for m in C.MODELS]].rename(columns=lambda c: c.replace("rank_", ""))
    d["crs_raw"] = crs_from_ranks(ranks)
    d["crs_norm"] = np.searchsorted(clean_crs_sorted, d["crs_raw"], side="right") / len(clean_crs_sorted)
    d["crs_flag"] = (d["crs_norm"] >= C.BUDGET_Q).astype(int)
    d["votes"] = (ranks >= C.VOTE_RANK).sum(axis=1).to_numpy()
    d["crs_reason"] = reason_text(ranks)
    d["n_models"] = d[[f"flag_{m}" for m in C.MODELS]].sum(axis=1)
    d["level"] = assign_level(d["crs_flag"], d["n_models"])
    d["review_priority"] = review_priority(d["level"], d["n_models"])
    # keep a balanced, mostly-flagged demo set
    d = (d.sort_values("crs_norm", ascending=False)
          .groupby("inj_type", group_keys=False).head(max(1, n_keep // d["inj_type"].nunique())))
    d["transaction_id"] = [f"INJ-{i:04d}" for i in range(len(d))]
    d["user_key"] = [f"U-DEMO{i % 5}" for i in range(len(d))]
    d["source"] = "injected"
    return d.reset_index(drop=True)


# -------------------------------------------------------------------- main
def main(skip_ae: bool):
    C.ASSETS.mkdir(exist_ok=True, parents=True)
    C.EVIDENCE_DIR.mkdir(exist_ok=True, parents=True)

    # 1. load
    sc = pd.read_csv(C.SCORES_EVAL)
    ids = np.load(C.IDS_EVAL, allow_pickle=True)
    raw = pd.read_csv(find_file(C.EVAL_RAW_CANDIDATES))
    assert raw["transaction_id"].is_unique, "raw transaction_id not unique"
    assert (sc["transaction_id"].to_numpy() == ids).all(), "score file not aligned to ids_eval.npy"

    # 2. align raw to the score order BY ID (never by position)
    raw = raw.set_index("transaction_id").loc[ids].reset_index()
    assert len(raw) == len(sc) == 46761, f"unexpected row count {len(raw)}"
    assert (raw["transaction_id"].to_numpy() == sc["transaction_id"].to_numpy()).all()

    # 3. start the table: ids, time, context
    t = pd.DataFrame({"transaction_id": ids})
    ts = pd.to_datetime(raw["transaction_timestamp"], errors="coerce")
    t["timestamp"], t["date"] = ts, ts.dt.date.astype("datetime64[ns]")
    t["week"] = ts.dt.to_period("W").dt.start_time
    t["user_key"] = raw["user_id"].astype(str).map(mask_user)
    for c in C.CONTEXT_COLS:
        if c in raw.columns:
            t[c] = raw[c].astype(str)

    # 4. raw facts in RAW units (compute over_quota_ratio if absent)
    facts = raw.copy()
    if "over_quota_ratio" not in facts.columns and {"unsubsidised_litres", "litres_dispensed"} <= set(facts.columns):
        facts["over_quota_ratio"] = (facts["unsubsidised_litres"] /
                                     facts["litres_dispensed"].replace(0, np.nan)).fillna(0).clip(0, 1)
    for c in C.RAW_FACT_COLS:
        t[c] = pd.to_numeric(facts[c], errors="coerce") if c in facts.columns else np.nan
    t["implied_speed_kmh"] = t["implied_speed_kmh"].fillna(0.0)      # 3 nulls in eval

    # 5. ranks, flags, CRS (stored values, not recomputed)
    for m in C.MODELS:
        t[f"rank_{m}"] = sc[f"{C.PFX[m]}_norm"].to_numpy()
        t[f"flag_{m}"] = sc[f"{C.PFX[m]}_flag"].astype(int).to_numpy()
    for c in ["crs_raw", "crs_norm", "crs_flag", "crs_reason"]:
        t[c] = sc[c].to_numpy()
    t["crs_reason"] = t["crs_reason"].fillna("")
    t["votes"] = (t[[f"rank_{m}" for m in C.MODELS]] >= C.VOTE_RANK).sum(axis=1)
    t["n_models"] = t[[f"flag_{m}" for m in C.MODELS]].sum(axis=1)
    t["level"] = assign_level(t["crs_flag"], t["n_models"])
    t["review_priority"] = review_priority(t["level"], t["n_models"])
    t["source"], t["inj_type"] = "eval", ""

    # 6. AE top error features (RED and YELLOW only, to keep it fast)
    t["ae_top_features"] = ""
    if not skip_ae:
        mask = (t["level"] != "GREEN").to_numpy()
        top = ae_top_features()
        t.loc[mask, "ae_top_features"] = np.array(top, dtype=object)[mask]

    # 7. privacy check
    leaked = [c for c in t.columns if c in C.DROP_PERSONAL]
    assert not leaked, f"personal columns present: {leaked}"

    # 8. verification
    assert t["transaction_id"].is_unique
    assert int(t["crs_flag"].sum()) == 468, f"expected 468 CRS alerts, got {int(t['crs_flag'].sum())}"
    print("level counts:", t["level"].value_counts().to_dict())
    print("votes among alerts:", t.loc[t.crs_flag == 1, "votes"].value_counts().sort_index().to_dict())

    # 9. injected demo (optional)
    inj = build_injected(np.sort(t["crs_raw"].to_numpy()))
    if inj is not None:
        inj.to_parquet(C.INJECTED_PATH, index=False)
        print("injected demo rows:", len(inj), inj["inj_type"].value_counts().to_dict())

    # 10. save
    t.to_parquet(C.TABLE_PATH, index=False)
    info = {"built": datetime.datetime.now().isoformat(timespec="seconds"),
            "crs_name": C.CRS_NAME, "rows": int(len(t)), "alerts": int(t["crs_flag"].sum()),
            "injected_rows": 0 if inj is None else int(len(inj)), "ae_features": not skip_ae}
    C.BUILD_INFO_PATH.write_text(json.dumps(info, indent=2))
    print(f"saved {C.TABLE_PATH}  ({len(t):,} rows, {t.shape[1]} columns)")
    print("null counts (non-zero only):\n", t.isna().sum()[lambda s: s > 0].to_string() or "none")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ae", action="store_true", help="skip AE top-feature step (no torch needed)")
    main(ap.parse_args().skip_ae)