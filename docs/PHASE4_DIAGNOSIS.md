# Phase 4 Profit-Gap Diagnosis (Pre-Fix Snapshot)

Recorded **before** making the single principled round of fixes to `backend/ml/baseline.py` and `backend/ml/uplift.py`, and **before** running the `lambda` / SKU cap backtest rule.

## Disclosure of ground-truth usage
- `eval/diagnose_phase4_gap.py` lives in `eval/` and **read `data/ground_truth/`** (allowed for evaluation, never for models/agents/`tests/`) to break down the exact rupee gap between model net profit (`+₹4,33,284`) and ground-truth net profit (`+₹23,606`) on `Y4-Q4`.
- The **model-selection evidence** below comes strictly from **observed backtest residuals** (`data/generated/phase3_backtest_predictions.csv`), with zero ground-truth access.

## Observed-data residual evidence (pre-fix, no ground truth)
From the 4-fold rolling-origin backtest (`weeks 156–207`):
- Non-promo `log(actual + 1) - log(baseline_pred + 1)` is **positive in every fold**:
  - Fold 1 (`156–168`): `+0.0191` (median `+0.0245`)
  - Fold 2 (`169–181`): `+0.0079` (median `+0.0107`)
  - Fold 3 (`182–194`): `+0.0295` (median `+0.0354`)
  - Fold 4 (`195–207`): `+0.0203` (median `+0.0265`)
  - Clean non-promo weeks (excluding promo + 2 dip weeks): **`+0.0322`** (~3.3% baseline under-prediction, growing at `+0.0081`/yr slope across Year 4 residuals alone because LightGBM trees cannot extrapolate a linear time trend).
- Post-promo dip vs clean baseline (observed):
  - Clean non-promo `actual - baseline`: `+0.0322`
  - Lag-1 dip `actual - baseline`: `-0.0707` (implied drop `-0.1029`), residual `actual - pred`: `+0.0178`
  - Lag-2 dip `actual - baseline`: `-0.0015` (implied drop `-0.0337`), residual `actual - pred`: `+0.0151`
- Sister-SKU cannibalization vs clean baseline (observed):
  - `clean_no_sis` `actual - baseline`: `+0.0236` (`actual - pred`: `+0.0126`)
  - `sis_only` `actual - baseline`: `-0.0290` (implied drop `-0.0526`), `actual - pred`: `+0.0153`

## Pre-fix ground-truth attribution (`eval/diagnose_phase4_gap.py`)
- Chosen 86 events: mean net profit error `+₹4,764/event` (`+₹4,09,678` total)
- Random 500 candidates: mean net profit error `+₹4,062/event`
- Fees error: `₹0.00`; accounting identity error: `₹0.01`
- Attribution: ~85% systematic model bias (missing trend in baseline + shrinkage toward zero on dip/cannibalization + slight own-elasticity steepening), ~15% selection/winner's curse (`+₹702/event`), 0% formula bug.

## Planned single round of fixes (no ground-truth tuning)
1. `backend/ml/baseline.py`: fit a log-linear time trend on clean weeks **strictly before `train_end_week_exclusive`**, pass `b * week` as Poisson `init_score` (offset) during LightGBM training, and add `b * week` back when predicting.
2. `backend/ml/uplift.py`: weaken global/category shrinkage toward zero on dip and cross-price terms so the pooled category estimate comes from data, while continuing to shrink SKU×retailer posteriors toward the **pooled category estimate** (never zero).

## Pre-registered rule for `lambda` and SKU cap (fixed before running)
Evaluated strictly on **past completed quarters** before `Y4-Q4` (`Y3-Q4`, `Y4-Q1`, `Y4-Q2`, `Y4-Q3`, weeks `143–194`) with zero `data/ground_truth/` access:

- **`lambda` grid:** `[0.0, 0.25, 0.5, 1.0, 1.5, 2.0]`
  - For each past fold `q`, train baseline + uplift on weeks `< q_start` and score every historical event that **actually ran** inside `q`.
  - Count an event as **"picked"** if `mean_net_profit - lambda * std_net_profit > 0`.
  - Compute its observable **realized net profit** using `promo_units_total`, the fold's clean baseline prediction, and observable week `+1/+2` post-promo dip (zero ground truth).
  - Sum realized net profit of picked events across all 4 past folds.
  - **Choose the `lambda` with the highest total (smaller `lambda` on a tie).**
- **SKU cap thresholds (contract ceiling = `max_events_per_sku_quarter`):**
  - Tighten a SKU's cap to **`1` event/quarter** if ANY of the following holds on strictly prior observable data:
    1. `n_promo_obs < 8` (sparse history in training `< origin_week`), OR
    2. Past-fold `coverage_p10_p90 < 0.65` (with `n_past_promo >= 3`), OR
    3. Past-fold `mean_pred_lift_pct - mean_actual_lift_pct > 10.0` (with `n_past_promo >= 3`).
- **Known limitation:** history only tests events that planners actually ran (selection/survivorship bias); never-run SKU/week/depth combinations have no historical realized profit.

## Post-experiment record (failed trend fix & uplift A/B test)

### 1. Why the `baseline.py` trend fix was reverted
- Panel log-trend estimator fitted `+2.74%/yr` (strictly `< week 195`), close to planted `+3.00%/yr`.
- However, passing `init_score = b * (week - ref_week)` while keeping `lag_13/26/52` and rolling means in raw (trended) units caused LightGBM to over-predict every fold (`actual - baseline` mean log errors: `-0.0399`, `-0.0730`, `-0.0431`, `-0.0440`).
- Result vs pre-fix (`bb49ea1`):
  - Promo WAPE: `5.84% -> 10.23%` (worse by `+4.39 pts`)
  - Non-promo WAPE: `5.16% -> 8.02%` (worse by `+2.86 pts`)
  - Own-elasticity vs truth: `r = 0.930 -> 0.801`, `MAE = 0.166 -> 0.237`
- **Action:** `backend/ml/baseline.py` reverted to `6ca4271`.
- **Future work (not built now):** clean de-trending redesign — de-trend **both** `y` and all lag/rolling features by `exp(-b * week)` using `b` fitted strictly before forecast origin, fit LightGBM on the de-trended series, then re-multiply predictions by `exp(b * week)`.

### 2. Standalone `uplift.py` A/B test (strictly folds `< week 195`, zero ground truth)
Using the reverted `baseline.py` on folds `[156–168]`, `[169–181]`, `[182–194]`:
- `pre_fix_uplift`: promo WAPE **`0.059601`** (per fold: `[0.0582, 0.0696, 0.0542]`)
- `new_uplift`: promo WAPE **`0.059608`** (per fold: `[0.0583, 0.0696, 0.0542]`)
- **Action:** `new_uplift` was strictly worse (`+0.000007`), so `backend/ml/uplift.py` was reverted to `6ca4271` per rule.

### 3. `calibrate_policy.py` rerun on reverted models (542 historical events, weeks `143–194`)
- Selected `lambda = 0.0` (total realized net profit `₹5,29,697`, 121 picked, 18 realized negative; vs `lambda = 0.5`: `₹4,96,131`, 91 picked, 12 realized negative).
- SKUs tightened to cap `1`: 8 of 40 (`SKU-008`, `SKU-016`, `SKU-017`, `SKU-021`, `SKU-024`, `SKU-029`, `SKU-032`, `SKU-040`).
- `config.yaml` was left at `risk_aversion_lambda: 0.5` pending user review (note: history-only calibration omits unmeasured events planners never ran and uses the fold's clean baseline to compute realized profit).

### 4. Phase 4 rerun on reverted models (`Y4-Q4`, `config.yaml` `lambda = 0.5`)
- `RET-A`: 22 events, model `+₹1,22,635`, truth `+₹13,629`, spend `₹4,27,272`
- `RET-B`: 36 events, model `+₹1,92,123`, truth `+₹40,885`, spend `₹5,90,868`
- `RET-C`: 29 events, model `+₹1,15,692`, truth `-₹31,681`, spend `₹4,46,695`
- **Total:** 87 events, model `+₹4,30,450`, truth **`+₹22,833`**, spend `₹14,64,836` (capped at contract `₹34,50,000` and rules `₹22,83,003` — not equal spend), `0` violations, `0` overlapping dips.
- Reference baselines: no promotions `₹0`, last year `-₹15,49,805`, rules baseline `-₹4,35,823`.

### 5. Perfect-knowledge (oracle) benchmark (`eval/eval_oracle_benchmark.py`, reporting only)
- **Consistency check:** The `56 events / ₹10.45L` run was the reverted failed trend-fix run. The committed reverted models (`baseline.py` and `uplift.py` at `6ca4271`) with `config.yaml` (`lambda = 0.5`, `max_events_per_sku_quarter = 2` for every retailer, no per-SKU override) produced **87 events**, **`₹14,64,836`** truth spend, and **`+₹22,833`** truth net profit (vs `+₹4,30,450` model estimate).
- **Oracle (true parameters, `std = 0`):** 46 events, **`₹9,37,870`** spend, **`+₹1,27,018`** net profit (`RET-A`: `+₹34,920`, `RET-B`: `+₹66,654`, `RET-C`: `+₹25,444`).
- **Share captured:** **`18.0%` of the oracle's profit** (`₹22,833 / ₹1,27,018`; gap `₹1,04,186`). Do **not** cite turnaround % vs last year, since no promotions (`₹0`) alone achieves `92.4%` (`1,549,805 / (1,549,805 + 127,018)`).


