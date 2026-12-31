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
