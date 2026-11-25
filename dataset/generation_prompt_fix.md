# Follow-up prompt: fix the generated BUDI95 dataset

Paste everything below the line into the same chat session that generated the files in `dataset/raw_supervised`.

---

Thank you, the files load correctly and most of the structure is right. I checked them carefully, and some problems need fixing before I can use them for supervised learning. Please **keep everything that is already correct**, fix only the problems below, and give me the complete Python script this time.

## Keep as it is (already correct)

- Same 3,000 users, 26 stations and file schemas; date formats `d/m/YYYY H:MM`.
- Litres, payment mix, hour-of-day shares and timestamp gaps (verified 0 or 60 s after created; timestamp 60 to 180 s after verified).
- The six anomaly types and how each one looks in the data (border smuggling at border stations after long jumps, night bulk at night with large fills, and so on).
- Separate label files with the same columns: `transaction_labels.csv` and `user_labels.csv`.
- 0-litre rows labelled `data_glitch`.

## Problem 1 (most important): severity must not depend on the period

Right now **every** anomaly from October 2025 to March 2026 is `weak` and **every** anomaly from April to July 2026 is `strong`. A model trained on the earlier months would never see a strong case and would be tested only on strong cases.

**Fix:** in **every month that has anomalies**, mix both severities: about **60% strong and 40% weak**. Each anomaly_type must have both strong and weak cases in **both** periods (October to March, and April to July).

## Problem 2: monthly anomaly rates

Current rates do not match the plan. March has only 0.59% with no quota_draining or station_hopping, and July has **no anomalies at all**.

**Fix:** use these target rates for the share of transactions labelled `is_anomaly = 1`:

| Month | Target rate | Notes |
|---|---|---|
| Oct 2025 to Feb 2026 | 1.0% to 1.5% | All six types present every month |
| Mar 2026 | 1.0% to 1.5% | All six types present |
| Apr to Jun 2026 | 4.0% to 5.0% | The surge: new bad actors start in April |
| 1 to 19 Jul 2026 | 1.5% to 2.0% | Surge fading; at least four types present |

## Problem 3: weak cases must be subtle

For three types, almost every weak case still crosses the simple rule thresholds (speed above 130 km/h, 6 or more stations in a month, or quota utilization 95% or more at a border station). Weak e-hailing misuse crosses them 100% of the time, weak station hopping 97% and weak quota draining 85%.

**Fix:** at least **70% of weak cases of every type must stay below all three thresholds**. For example:

| anomaly_type | Weak version (stays below the rules) |
|---|---|
| station_hopping | Exactly 4 or 5 stations in the month, with some refills 6 to 18 hours apart |
| ehailing_misuse | 3 to 5 stations, implied speeds 80 to 125 km/h, utilization 0.40 to 0.60 (well above other e-hailing users, who stay under 0.35) |
| quota_draining | Quota used up between day 12 and day 18, fills of 35 to 45 L, and no border stations |
| card_sharing | Speeds 100 to 130 km/h (this one is already fine) |
| border_smuggling | Border fills with jumps of 150 to 290 km and utilization 0.70 to 0.94 (this one is already fine) |
| night_bulk | 40 to 50 L at 00:00 to 05:00, 2 to 3 times a month (this one is already fine) |

## Problem 4: the monthly subsidy rule is broken

In 146 user-months, the total subsidised litres are **more than the monthly quota** (by up to 147 L), and 1,802 rows do not follow the rule.

**Fix:** apply this rule to every transaction, processing each user's transactions in time order within each calendar month:

```
remaining_quota = monthly_quota_litres - (sum of subsidised_litres earlier in the same month)
subsidised_litres = min(litres_dispensed, max(remaining_quota, 0))
```

- The quota resets on the 1st of each month.
- The total subsidised litres for any user-month must never be more than monthly_quota_litres.
- After every anomaly is planted, re-run this rule over the **whole** dataset, then re-check the labels (for example, quota_draining must still use up the quota early in the month).

## Problem 5: hard negatives must be realistic

28 hard-negative transactions have implied speeds above 130 km/h, which is physically impossible for a legitimate road trip.

**Fix:** hard-negative road trips must have implied speeds between 60 and 110 km/h between consecutive fills (distance ÷ time between the two fills). Keep about 800 to 1,000 hard negatives spread across all months, still labelled `is_anomaly = 0`.

## Problem 6: send the script

I need the **complete Python script** that produces all six files, with a fixed random seed, so the data can be checked and regenerated. Please put the whole script in your reply.

## Checks the script must print at the end

1. Rows per month and the anomaly rate per month (must match the targets in Problem 2).
2. A table of anomaly counts by anomaly_type × severity × period (Oct–Mar, Apr–Jul). No cell for the six types may be zero.
3. For weak cases of each type, the share that crosses **none** of the three rules (must be at least 70%).
4. Number of user-months where total subsidised litres exceeds the quota (must be 0), and the number of rows breaking `subsidised = min(litres, remaining)` (must be 0).
5. Hard negatives: count, and the maximum implied speed (must be 110 km/h or less).
6. Labels: one row per transaction, `is_anomaly` agrees with `anomaly_type`, and every anomaly has a severity.
7. Medians per anomaly_type and for normal rows: implied speed, hours between fills, stations per month, quota utilization, litres, share at border stations and share at night.

Overwrite the same six files with the fixed versions.
