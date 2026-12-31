"""Phase 3 ground-truth evaluation & diagnostic plots.

Lives in eval/ (never in tests/) per AGENTS.md Rule 7.
Compares estimated vs true SKU×retailer own-price elasticity and generates:
- eval/phase3_calibration_plot.png (predicted vs actual lift per backtest event)
- eval/phase3_elasticity_vs_truth.png (estimated vs true own-price elasticity)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.core.config import load_config


def main() -> None:
    cfg = load_config("config.yaml")
    out_dir = Path(cfg.data.output_dir)
    gt_dir = Path(cfg.data.ground_truth_dir)

    summary = json.loads((out_dir / "phase3_backtest_summary.json").read_text(encoding="utf-8"))
    preds = pd.read_csv(out_dir / "phase3_backtest_predictions.csv")
    est_elast = pd.read_csv(out_dir / "phase3_elasticity_table.csv")
    true_elast = pd.read_csv(gt_dir / "sku_retailer_elasticities.csv")

    # Elasticity comparison against ground truth
    m_el = est_elast.merge(true_elast, on=["retailer", "sku"], how="inner")
    el_corr = float(m_el["own_elasticity"].corr(m_el["true_own_elasticity"]))
    el_mae = float(np.abs(m_el["own_elasticity"] - m_el["true_own_elasticity"]).mean())
    el_bias = float((m_el["own_elasticity"] - m_el["true_own_elasticity"]).mean())

    disp_mae = float(np.abs(m_el["display_coef"] - m_el["true_display_log_lift"]).mean())
    feat_mae = float(np.abs(m_el["feature_coef"] - m_el["true_feature_log_lift"]).mean())
    cross_mae = float(np.abs(m_el["cross_price_coef"] - m_el["true_cross_price_elasticity"]).mean())

    # Plot 1: Calibration plot (predicted vs actual lift per backtest promo event)
    promo = preds[preds["is_promo"] == 1].copy()
    promo["pred_lift_pct"] = (promo["pred_units"] - promo["baseline_units"]) / promo["baseline_units"].clip(lower=1.0) * 100.0
    promo["actual_lift_pct"] = (promo["actual_units"] - promo["baseline_units"]) / promo["baseline_units"].clip(lower=1.0) * 100.0

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(promo["pred_lift_pct"], promo["actual_lift_pct"], alpha=0.35, s=16, color="#2563eb", label="Backtest promo events")
    lo = float(min(promo["pred_lift_pct"].min(), promo["actual_lift_pct"].min()))
    hi = float(max(promo["pred_lift_pct"].max(), promo["actual_lift_pct"].max()))
    ax.plot([lo, hi], [lo, hi], color="#dc2626", linestyle="--", linewidth=1.3, label="Perfect calibration")
    ax.set_xlabel("Predicted lift (%)")
    ax.set_ylabel("Actual lift (%)")
    ax.set_title(
        f"Phase 3 Uplift Calibration (4-fold backtest, n={len(promo)})\n"
        f"Promo WAPE={summary['metrics']['promo_wape_model']:.1%} | "
        f"P10-P90 coverage={summary['metrics']['coverage_p10_p90_promo']:.1%}"
    )
    ax.grid(color="#e5e7eb", linewidth=0.7)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    cal_path = Path("eval/phase3_calibration_plot.png")
    fig.savefig(cal_path, dpi=150)
    plt.close(fig)

    # Plot 2: Estimated vs true own-price elasticity
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(m_el["true_own_elasticity"], m_el["own_elasticity"], alpha=0.7, s=28, color="#0f766e")
    elo = float(min(m_el["true_own_elasticity"].min(), m_el["own_elasticity"].min())) - 0.1
    ehi = float(max(m_el["true_own_elasticity"].max(), m_el["own_elasticity"].max())) + 0.1
    ax.plot([elo, ehi], [elo, ehi], color="#dc2626", linestyle="--", linewidth=1.3, label="Exact match")
    ax.set_xlabel("True own-price elasticity (ground truth)")
    ax.set_ylabel("Estimated own-price elasticity (empirical Bayes)")
    ax.set_title(
        f"Estimated vs True Elasticity (120 SKU×retailer pairs)\n"
        f"r={el_corr:.3f} | MAE={el_mae:.3f} | bias={el_bias:+.3f}"
    )
    ax.grid(color="#e5e7eb", linewidth=0.7)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    el_path = Path("eval/phase3_elasticity_vs_truth.png")
    fig.savefig(el_path, dpi=150)
    plt.close(fig)

    report = {
        "elasticity_vs_truth": {
            "n_pairs": int(len(m_el)),
            "correlation": round(el_corr, 4),
            "mae": round(el_mae, 4),
            "bias_est_minus_true": round(el_bias, 4),
            "display_coef_mae": round(disp_mae, 4),
            "feature_coef_mae": round(feat_mae, 4),
            "cross_price_coef_mae": round(cross_mae, 4),
            "true_mean": round(float(m_el["true_own_elasticity"].mean()), 4),
            "est_mean": round(float(m_el["own_elasticity"].mean()), 4),
        },
        "backtest_metrics": summary["metrics"],
        "causal_check": summary["causal_check"],
        "plots": [str(cal_path), str(el_path)],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
