# BUDI95 Anomaly Detection

Final year project: unsupervised anomaly detection for the BUDI95 RON95 fuel subsidy in Malaysia, with an
explainable audit dashboard.

Under BUDI95, eligible citizens buy RON95 at a subsidised RM1.99 per litre up to a monthly quota (200 L, or 800 L
for e-hailing drivers). The system scores every transaction with three unsupervised models, combines them into a
Composite Risk Score (CRS), explains each alert and puts it in front of a human auditor.

> All data in this repository is **synthetic**. Results show how well the generator's anomaly patterns are found,
> not real fraud rates. Alerts flag unusual patterns, not confirmed fraud.

---

## Quick start: run the dashboard

All results are already computed and stored in `dashboard/assets`, so the dashboard runs without re-running any
notebook. You need Python 3.13 and Git; setup takes about 10 to 20 minutes, mostly downloading.

```powershell
git clone https://github.com/Adhammqrz/FYP-BUDI95-Anomaly-Detection.git
cd FYP-BUDI95-Anomaly-Detection/dashboard
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
streamlit run main.py
```

The app runs locally at http://localhost:8501; it is not deployed online. No API key is needed: without one, the
"Generate explanation with Gemini" button gives the template explanation instead. Git LFS is not needed for the
dashboard.

On macOS or Linux, activate the environment with `source venv/bin/activate` instead.

---

## Contents

1. [Problem statements and objectives](#problem-statements-and-objectives)
2. [How the system works](#how-the-system-works)
3. [Results](#results)
4. [Repository structure](#repository-structure)
5. [Data](#data)
6. [Setup](#setup)
7. [Reproducing the pipeline](#reproducing-the-pipeline)
8. [Running the dashboard](#running-the-dashboard)
9. [Dashboard pages](#dashboard-pages)
10. [Large files (Git LFS)](#large-files-git-lfs)
11. [Limitations](#limitations)
12. [Documentation](#documentation)

---

## Problem statements and objectives

| | Statement | Where it is answered |
|---|---|---|
| **PS1** | The gap between RM1.99 and the market price creates an incentive to leak subsidy (reselling, cross-border smuggling). | Subsidy leakage page |
| **PS2** | Fraud tactics adapt, so fixed rules miss new patterns. | Unsupervised models and the CRS |
| **PS3** | Black-box flags create an explainability gap and can unfairly penalise legitimate citizens. | Transaction details: feature contributions, facts, written explanation, human decision |
| **Obj 1** | Show the limits of the current rule-based system. | Rules vs models (Leakage page, Models and CRS page) |
| **Obj 2** | Apply unsupervised machine learning to subsidy fraud detection. | Models and CRS page |
| **Obj 3** | Build a framework that helps prevent subsidy leakage. | Detect → Score → Explain → Act across the dashboard |

## How the system works

```
Synthetic transactions
  -> EDA and cleaning               (notebooks/EDA/EDA.ipynb)
  -> 34 behaviour features, scaled  (notebooks/EDA/pre-processing.ipynb)
  -> Detect: IF, LOF, OC-SVM, AE    (notebooks/model building/*_model.ipynb)
  -> Score: Composite Risk Score    (notebooks/model building/model_ensembling.ipynb)
  -> Explain + Act: dashboard       (dashboard/)
```

**Unsupervised by design.** The models train on October 2025 to March 2026 (64,717 transactions) without labels.
Labels are used only to choose settings (April 2026) and for a one-off test (May to July 2026). The scored
(eval) period is April to July 2026 (42,818 transactions).

**Shared rules for every model**

- Alert budget: the top 1% of scores (429 alerts over the eval period).
- Dynamic threshold: the cut-off is the top 1% of the current scores, not a threshold fixed on training data.
- Selection: the simplest setting within 0.01 April PR-AUC of the best, if its alerts are stable (Jaccard ≥ ~0.7).
- Three health checks on each final model: stability of the top-1% alerts across seeds (Jaccard), static vs
  dynamic threshold (with the KS drift test), and agreement with the impossible-travel rule (AUC and lift).

**Models**

| Model | Final setting | April / test PR-AUC | Note |
|---|---|---|---|
| Isolation Forest | 500 trees, max_samples 512, 34 features | 0.516 / 0.538 | Best single model on test |
| Local Outlier Factor | Manhattan, k = 500, novelty | 0.536 / 0.531 | Best on April, largest CRS weight |
| One-Class SVM | RBF, gamma 1× scale, nu 0.05 | 0.525 / 0.537 | Most stable (Jaccard 0.968) |
| Autoencoder | 34-24-4-24-34, 10 seeds averaged | 0.452 / 0.442 | Dropped from the CRS |

A random ranking scores about 0.035 PR-AUC (the anomaly rate).

**Composite Risk Score**

```
CRS = (1 - α) × Σ wᵢ · rankᵢ  +  α × max(rankᵢ)
α = 0.5,  w = IF 0.30, LOF 0.45, OC-SVM 0.25
```

Each model's score is converted to a percentile rank. The weighted mean rewards agreement; the max term keeps a
strong single-model alert. Weights (steps of 0.05) and α (0, 0.25, 0.5) were first searched on April with all four
models (2,907 combinations). The Autoencoder was dropped because removing it raised April PR-AUC by 0.010, and the
weights were re-searched on the other three: every rule within 0.005 of the best uses α = 0.5, and the chosen
weights are the closest to equal among them. The rule was locked before the test months were scored.

**Risk tiers**

- **High:** top 1% of the CRS (429). Priority 1 = two or more models agree (356); priority 2 = one model (73).
- **Medium:** flagged by at least one model's own top 1% but not a CRS alert (241). Watchlist.
- **Low:** everything else.

**Feature contributions.** For each High and Medium transaction, each of 11 behaviour features is reset to its
typical value and the transaction is re-scored by the three CRS models. The CRS-weighted drop is that feature's
contribution (a perturbation / occlusion local explanation, computed offline).

## Results

| Metric (labelled months) | CRS | Best single model |
|---|---|---|
| April PR-AUC (selection) | 0.562 | 0.536 (LOF) |
| Test PR-AUC (May to July) | 0.573 | 0.538 (IF) |
| Test precision @ 1% | 0.881 | 0.869 |
| Test false-positive rate @ 1% | 0.0012 | |

- The CRS beats LOF in 99% of 200 resampled Aprils; moving any weight by 0.05 keeps at least 97.7% of the alerts.
- Against the existing rules, the CRS raises about half as many alerts at about 90% precision (rules: about 60%),
  and catches 69 test anomalies that no rule catches.

## Repository structure

```
.
├── dataset/
│   ├── raw/                  original synthetic tables
│   ├── raw_supervised/       synthetic tables used by the pipeline, with anomaly labels (transaction_labels.csv)
│   ├── interim/              cleaned tables (EDA.ipynb)
│   ├── processed/            merged, train and eval sets (pre-processing.ipynb)
│   ├── screenshot/           BUDI Rakyat app screenshots used for the dashboard design
│   └── ERD_BUDI95_supervised.drawio   entity relationship diagram of the tables (draw.io)
├── notebooks/
│   ├── EDA/                  EDA.ipynb, pre-processing.ipynb
│   └── model building/       IF, LOF, SVM, AE notebooks and model_ensembling.ipynb (CRS)
├── models/
│   ├── IF/ LOF/ OCSVM/ AE/   fitted models, configs, sweeps, reference score distributions
│   ├── CRS/                  crs_config.json and reference rank distributions
│   ├── crs_v1_mean_max/      earlier four-model CRS (with the Autoencoder), kept for comparison
│   ├── X_train_scaled.npy    model inputs (scaled features)
│   ├── X_eval_scaled.npy
│   ├── scaler.pkl, ohe.pkl, preprocess_config.json
│   ├── model_scores_train.csv / model_scores_eval.csv   raw, normalised and flag columns per model
│   └── label_eval_*.csv      label-based metrics per model
└── dashboard/
    ├── main.py               Streamlit entry point (navigation, filters)
    ├── configs.py            paths, brand theme, model weights, tiers, feature labels
    ├── utils.py              loading, charts, XAI helpers, Gemini explanation
    ├── app_pages/            one file per page
    ├── build/                offline scripts that produce dashboard/assets
    ├── assets/               dashboard table, contributions, evidence tables
    ├── .env.example          template for the optional GEMINI_API_KEY
    └── .streamlit/config.toml  theme
```

## Data

Synthetic BUDI95 data: 3,000 users, 26 stations, transactions from October 2025 to July 2026, RON95 market prices
and the BUDI95 price. `dataset/raw_supervised/transaction_labels.csv` holds one label per transaction, used for
evaluation only:

| Column | Meaning |
|---|---|
| `transaction_id` | Joins to `transactions_dataset.csv` |
| `is_anomaly` | 1 = anomaly, 0 = normal (2,656 anomalies, 2.5% of all transactions) |
| `anomaly_type` | `station_hopping`, `quota_draining`, `ehailing_misuse`, `border_smuggling`, `night_bulk`, `card_sharing`, `normal`, or `data_glitch` (the 111 zero-litre rows, removed in cleaning) |
| `severity` | `strong` or `weak`, for anomalies only |

The anomaly rate is about 1.9% in the training months and 3.4% in the scored months.

## Setup

For the full project (notebooks and dashboard). Python 3.13 on Windows was used; all package versions are pinned
in `requirements.txt`.

```powershell
git clone https://github.com/Adhammqrz/FYP-BUDI95-Anomaly-Detection.git
cd FYP-BUDI95-Anomaly-Detection
git lfs install
git lfs pull
python -m venv fypenv
.\fypenv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` covers the notebooks and the dashboard. `dashboard/requirements.txt` is the smaller set needed
to run the dashboard only.

On Linux, plain `pip install torch` downloads the much larger CUDA build. Install the CPU build first with
`pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`, then the rest of the requirements.

## Reproducing the pipeline

Run the notebooks in this order. Each one reads the outputs of the one before.

1. `notebooks/EDA/EDA.ipynb`: cleans the raw tables into `dataset/interim/`.
2. `notebooks/EDA/pre-processing.ipynb`: builds the features, splits train (before 1 April 2026) and eval, fits
   the scaler and writes `dataset/processed/` and `models/X_*_scaled.npy`.
3. `notebooks/model building/IF_model.ipynb`
4. `notebooks/model building/LOF_model.ipynb`
5. `notebooks/model building/SVM_model.ipynb`
6. `notebooks/model building/AE_model.ipynb`
7. `notebooks/model building/model_ensembling.ipynb`: CRS search, lock and test.

> **Run order matters.** `IF_model.ipynb` creates `models/model_scores_train.csv` and `model_scores_eval.csv`
> from scratch. The other model notebooks add their columns to those files. If you re-run the IF notebook, re-run
> LOF, SVM, AE and the ensembling notebook afterwards.

Then build the dashboard assets, from the `dashboard` folder:

```powershell
cd dashboard
python build/build_dashboard_table.py
python build/build_contributions.py
python build/build_evidence.py
```

`build_contributions.py` takes about 40 seconds. It refits LOF from `models/LOF/lof_config.json` and checks the
refit against the stored scores before using it.

## Running the dashboard

1. Optional, for Gemini explanations:
   - Create a free API key in Google AI Studio (https://aistudio.google.com/apikey). 
   - Copy the template and open the copy:

     ```powershell
     cd dashboard
     copy .env.example .env
     ```

   - In `dashboard/.env`, replace the placeholder with your key, without quotes:

     ```
     GEMINI_API_KEY=AIza...
     LLM_MODEL=gemini-3.5-flash
     ```

     `LLM_MODEL` must be a model your key can use (check the model list in AI Studio). `USER_SALT` is only used
     when rebuilding the dashboard table, to hash user IDs.
   - Restart the app after changing `.env`; it is read only at start-up.

   Without a key the dashboard uses its template explanation. **Never commit `.env`** (it is git-ignored).
2. Start the app (local only, at http://localhost:8501):

```powershell
cd dashboard
streamlit run main.py
```

Auditor decisions are saved to `dashboard/assets/feedback.csv` (git-ignored). On the Transaction details page the
written explanation is generated only when the auditor presses "Generate explanation with Gemini". Gemini only
receives the structured evidence for that one transaction. If there is no key, the call fails, or the answer is cut
off, contains numbers not in the evidence or uses accusing words, the template explanation is shown instead.
Explanations are cached in `dashboard/assets/explanations.json` (git-ignored).

## Dashboard pages

The sidebar filters (date range, state, user type) apply to every page.

| Group | Page | What it shows | Answers |
|---|---|---|---|
| Monitor | **Overview** | Headline numbers, alerts waiting for review, problem-statement cards, the Detect–Score–Explain–Act strip, risk tiers, weekly alerts, top 10 High alerts, stations ranked by High-alert rate | All (signposting), Obj 3 |
| Monitor | **Subsidy leakage** | RON95 vs BUDI95 price, subsidy per litre (market price − RM1.99), subsidy value in alerts, quota use, station map, alerts by state, rules vs models | PS1, Obj 1 |
| Audit | **Alert queue** | Pending High alerts by priority, Medium watchlist, audited transactions and false-positive rate | PS3, Obj 3 |
| Audit | **User profile** | Quota use against the cap, the user against all users and against the same user type, fills over time, stations, transactions | PS2 |
| Audit | **Station profile** | Border flag, alert rate against other stations, flagged users and transactions | PS1 |
| Audit | **Transaction details** (opened by clicking a transaction ID) | Receipt, what drove the score, rank per model, facts against all transactions and the same user type, CRS breakdown, written explanation (Gemini on request, template fallback), auditor decision | PS3, Obj 3 |
| Evidence | **Models and CRS** | Pipeline and formula, performance on selection and test months, health checks, coverage by anomaly type, rules vs CRS, CRS design choices (model overlap, rule families, weight and alpha choice, leave one model out), limitations | Obj 2, Obj 1 |

## Large files (Git LFS)

`models/LOF/lof_final.joblib` (about 280 MB) is stored with Git LFS, because a novelty LOF with k = 500 keeps the
training data and every training row's 500 neighbour distances. Run `git lfs pull` after cloning.

If the file is missing, it can be rebuilt exactly: LOF has no randomness, so fitting
`LocalOutlierFactor(**params)` from `models/LOF/lof_config.json` on `models/X_train_scaled.npy` gives the same
model (top 1% alerts identical, scores within 3e-5 relative). The dashboard does not need the file.

## Limitations

- **Synthetic data:** results reflect the generator's patterns, not real fraud rates.
- **E-hailing drivers:** only 30 users (1.7% of transactions), so their normal pattern looks rare. 4.4% of their
  normal transactions reach High against 0.07% for regular drivers. The dashboard compares them with other
  e-hailing drivers and shows a caution; scoring each user type separately is future work.
- **Missed types:** quota draining and card sharing are spread over normal-looking transactions and are mostly
  missed by every model.
- **Subsidy gap:** the dashboard shows the size of the incentive and the value at stake, not that a larger gap
  causes more abuse.
- **Explanations:** contributions change one feature at a time, so feature interactions are not shown.
- **Scope:** post-transaction audit only; nothing is blocked at the pump.
- **No human feedback loop:** auditor decisions (confirmed unusual, false positive or needs follow-up) are saved to
  `feedback.csv` but are not fed back into the models. Thresholds, CRS weights and the models themselves stay as
  trained until someone re-runs the notebooks. Using the decisions to re-tune or retrain the models is future work.

## Documentation

Each notebook ends with a summary of its decisions and results. The Models and CRS page of the dashboard
collects the evidence behind every design choice.
