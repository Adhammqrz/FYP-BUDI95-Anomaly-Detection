# Prompt: extend the BUDI95 dataset to July 2026 and add ground-truth labels

Paste everything below the line into the same chat session that generated the original dataset.

---

You generated the BUDI95 synthetic fuel-subsidy dataset with me earlier in this chat, covering transactions up to March 2026. I now need you to (1) extend it to the full project date range and (2) add **ground-truth labels** for every transaction, so the data can be used for supervised learning as well as unsupervised anomaly detection.

## 1. Work as reproducible code, not pasted rows

Write **one Python script** (pandas + numpy, fixed random seed) that produces all output files. Do not paste CSV rows into the chat; the dataset is about 120,000 transactions.

- If the original data up to March 2026 was produced by a script in this chat, **reuse the same script and seed** so the October 2025 to March 2026 rows come out **identical** to before, and add the label logic to it.
- If that is not possible, regenerate the **whole** range (1 Oct 2025 to 19 Jul 2026) with one consistent script, keeping every distribution below. Tell me clearly which of the two you did.

## 2. Date range and files (keep the exact schemas and formats)

| File | Columns (exact order) | Range / size |
|---|---|---|
| `transactions_dataset.csv` | transaction_id, transaction_created, transaction_verified, transaction_timestamp, user_id, station_id, litres_dispensed, subsidised_litres, payment_method | 1 Oct 2025 00:00 to 19 Jul 2026 23:59, about 120,000 rows |
| `user_dataset.csv` | user_id, mykad_hashed, name, gender, age, home_state, is_ehailing, monthly_quota_litres | Same 3,000 users (USR00000 to USR02999), unchanged |
| `station_dataset.csv` | station_id, station_name, station_state, station_lat, station_lng, is_border_station | Same 26 stations, unchanged |
| `fuelPrice_dataset.csv` | date, ron95, ron95_budi95, ron95_skps | Weekly from 30/9/2025 to 23/7/2026 (about 43 rows) |

Formats:
- Dates in transactions are `d/m/YYYY H:MM` (for example `19/7/2026 23:49`); fuel price dates are `d/m/YYYY`.
- transaction_id is `TXN` + 7 digits, unique, increasing with time. If you keep the existing rows, new IDs continue after the last March ID.
- Booleans are written as `TRUE` / `FALSE`.

## 3. Normal behaviour to keep (measured from the current data)

**Volume:**
- About 12,000 transactions per month (Oct to Feb), about 13,000 in March to June, and about 8,000 for 1 to 19 July.
- About 40 transactions per user over the full period (IQR 35 to 45, min 16, max 80), so roughly 4 fills a month.

**Users:**
- 2,970 regular users with a 200 L monthly quota and 30 e-hailing users with an 800 L quota.
- Ages 21 to 66; 15 home states.

**Stations:**
- 5 border stations: STN_B01 Bukit Kayu Hitam (Kedah), STN_B02 Padang Besar (Perlis), STN_B03 Rantau Panjang (Kelantan), STN_B04 Johor Causeway, STN_B05 Tanjung Kupang (Johor).
- Most users refuel at 1 to 3 stations a month, near their home state.

**Litres per fill:**
- Mean about 28.4 L, standard deviation about 8.5, typical range 10 to 50 L, maximum about 90 L.
- About 0.1% of rows have 0 litres (system glitches).

**Subsidy:**
- `subsidised_litres = min(litres_dispensed, quota remaining this calendar month)`.
- The quota resets on the 1st of each month.
- Once a user's monthly quota is used up, `subsidised_litres` drops below `litres_dispensed`. This should be rare for normal users.

**Time of day:**
- About 6.5% of fills in each hour from 07:00 to 21:59.
- About 0.6% in each hour 22:00 to 23:59.
- About 0.1–0.4% in each hour 00:00 to 06:59.

**Timestamps:**
- transaction_verified is 0 or 60 seconds after transaction_created.
- transaction_timestamp is 60 to 180 seconds after transaction_verified.

**Payment mix:** Touch 'n Go eWallet 33%, Cash 24%, Setel 23%, Debit Card 12%, Credit Card 8%.

**Fuel price:**
- ron95_budi95 is fixed at 1.99 and ron95_skps at 2.05.
- ron95 starts around 2.52–2.60, moves weekly, and rises to around 3.4–4.3 from April 2026. Keep the existing weekly values up to March unchanged.

**Seasonality:** daily peaks at 7–9 am and 5–8 pm; no strong weekly or monthly seasonality.

## 4. Anomalies to plant (these become the ground truth)

Plant anomalies as **bad-actor users** whose behaviour changes during an active window, plus a few one-off anomalous transactions. Use these types:

| anomaly_type | What it looks like |
|---|---|
| `card_sharing` | The same user_id refuels at two stations far apart within a short time, so implied travel speed is impossible (above 130 km/h). Suggests a shared or cloned card. |
| `station_hopping` | 6 or more different stations in a month, often with refills less than 12 hours apart, draining the quota across many stations. |
| `border_smuggling` | Repeated fills at border stations, often after a long jump (300 km or more) from the previous station, with the monthly quota used up quickly. |
| `quota_draining` | The 200 L quota is used up in the first 7 to 10 days of the month through frequent, large fills (45 to 60 L), often followed by unsubsidised fills. |
| `ehailing_misuse` | An e-hailing account (800 L) used like several private cars: many stations, overlapping times or distant locations, utilization well above other e-hailing users. |
| `night_bulk` | Repeated large fills (50 L or more) between 00:00 and 05:00, often at the same one or two stations. |

**Severity:** give each anomalous transaction a severity.
- **strong:** clearly abnormal (for example speed above 300 km/h, 8+ stations, quota gone by day 5).
- **weak:** subtle and close to normal. Some weak cases must **not** cross the simple rule thresholds: speed 100 to 130 km/h, exactly 5 stations, quota used up by day 15 rather than day 7. They are what makes the labels harder than simple rules.

**Prevalence and timing** (keep this drift, it is part of the project):

| Period | Share of transactions labelled anomalous | Notes |
|---|---|---|
| Oct 2025 to Mar 2026 | about 1 to 1.5% | Mostly weak cases, a few strong |
| Apr to Jun 2026 | about 4 to 5% | A surge: new bad actors start in April; more card_sharing, border_smuggling and quota_draining |
| 1 to 19 Jul 2026 | about 1.5 to 2% | The surge fades |

Spread the types across the period so that every type appears in **both** the Oct–Mar period and the Apr–Jul period, with at least 150 labelled transactions per type overall.

**Hard negatives (label these as normal):** add realistic unusual-but-legitimate behaviour so the labels can't be learned from a single rule:
- Holiday road trips with **realistic** speeds (60 to 110 km/h between stations), especially around Chinese New Year (about 17 Feb 2026) and Hari Raya Aidilfitri (about 20 Mar 2026).
- Johor residents who legitimately use border stations often, with normal litres and quota use.
- Hard-working e-hailing drivers with high but plausible usage at 1 to 3 stations.
- Occasional late-night fills by shift workers, with normal litres.

The existing 0-litre glitches stay as they are and are labelled normal, with anomaly_type `data_glitch` in the label file.

## 5. Ground-truth label files (separate from the features)

Labels must **not** appear in `transactions_dataset.csv` or `user_dataset.csv`. Write two extra files:

**`transaction_labels.csv`:** one row per transaction_id, covering every transaction:

| Column | Meaning |
|---|---|
| transaction_id | Same as transactions |
| is_anomaly | 1 if this transaction is part of a planted anomaly, otherwise 0 |
| anomaly_type | One of the six types above, `normal`, or `data_glitch` |
| severity | `strong`, `weak`, or empty for normal |
| scenario_id | ID of the planted episode (for example `SC0042`), so related transactions can be grouped; empty for normal |
| is_hard_negative | 1 if this is a legitimate-but-unusual case from the hard-negatives list, otherwise 0 |

**`user_labels.csv`:** one row per user_id:

| Column | Meaning |
|---|---|
| user_id | Same as users |
| is_bad_actor | 1 if the user has any planted anomaly |
| anomaly_types | Semicolon-separated list of the user's anomaly types |
| active_from, active_to | First and last date of the user's anomalous behaviour |

**Rules for labelling:**
- Label at **transaction level**: only the transactions that are actually part of the anomalous pattern get is_anomaly = 1, not every transaction of a bad-actor user.
- The labels must agree with the data. For example, every `card_sharing` transaction must really have a short time gap to a far-away previous station.

## 6. Consistency checks the script must run and print

1. No duplicate transaction_id; IDs increase with time.
2. Every user_id and station_id exists in the user and station files.
3. subsidised_litres is never more than litres_dispensed, and never more than the remaining monthly quota.
4. Monthly transaction counts, litres mean/std, payment mix and hour-of-day shares are close to section 3.
5. A table of labelled anomaly counts and the anomaly rate per month, by anomaly_type and severity.
6. For each anomaly_type, the median implied speed, hours between fills, stations per month and quota utilization, compared with normal rows, to prove the planted pattern is really in the data.
7. For the weak cases, the share that do **not** cross the simple rule thresholds (speed above 130 km/h, 6+ stations, utilization 95% or more at a border station).
8. Hard negatives: count per type, and confirm they are labelled is_anomaly = 0.

## 7. What to give me

1. The full Python script.
2. A short description of how each anomaly type and the hard negatives are generated, with the parameters (counts, windows, ranges).
3. The output of the checks in section 6.
4. Whether the October 2025 to March 2026 rows are identical to the original data or were regenerated.

Use realistic Malaysian context throughout. Do not add any other columns to the original four files.
