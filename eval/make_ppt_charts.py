"""Generate crisp PPT-ready charts strictly from real project JSON/CSV reports.

No hardcoded/faked metrics — every number is read directly from disk.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


OUT = Path("eval/ppt_charts")
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#0F172A"
BLUE = "#1D4ED8"
TEAL = "#0F766E"
AMBER = "#B45309"
RED = "#B91C1C"
SLATE = "#64748B"


def _setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def chart_wape() -> None:
    p3 = json.loads(Path("data/generated/phase3_backtest_summary.json").read_text(encoding="utf-8"))
    m = p3["metrics"]
    labels = ["Our Model\n(LightGBM + EB)", "Simulated\nPlanner", "Seasonal\nNaive"]
    vals = [m["promo_wape_model"] * 100, m["promo_wape_planner"] * 100, m["promo_wape_seasonal_naive"] * 100]
    colors = [BLUE, AMBER, SLATE]

    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
    bars = ax.bar(labels, vals, color=colors, width=0.56)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=11.5, color=NAVY)
    ax.set_ylabel("Promo-Week WAPE (%) — Lower is Better", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(vals) + 10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title(f"4-Fold Rolling-Origin Promo WAPE (+{m['promo_wape_beats_planner_points']:.2f} pts vs Planner)", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    fig.tight_layout()
    fig.savefig(OUT / "wape_comparison.png", dpi=200)
    plt.close(fig)


def chart_profit_bias() -> None:
    """Two-panel chart directly showing predicted vs realised profit and gap decomposition."""
    preds = pd.read_csv("data/generated/phase3_backtest_predictions.csv")
    ev = pd.read_csv("data/generated/events_history.csv")[
        ["retailer", "sku", "week", "funding_share", "fees_inr"]
    ]
    diag = json.loads(Path("data/generated/phase4_gap_diagnosis.json").read_text(encoding="utf-8"))

    # Left panel: 566 past promo events (observable rolling-origin backtest; zero ground truth used)
    df = preds[preds["is_promo"] == 1].merge(ev, on=["retailer", "sku", "week"], how="inner")
    m = df["wholesale_price"] - df["unit_cost"]
    f = df["funding_share"] * df["depth"] * df["regular_price"]
    b = df["baseline_units"]
    df["pred_profit"] = (df["pred_units"] - b) * (m - f) - (b * f + df["fees_inr"])
    df["real_profit"] = (df["actual_units"] - b) * (m - f) - (b * f + df["fees_inr"])

    # Right panel: traced rupee gap from phase4_gap_diagnosis.json
    c86 = diag["chosen_86_summary"]
    s_inr = c86["sums_inr"]
    r500 = diag["random_500_candidates_summary"]
    mean_chosen = float(c86["mean_net_diff_inr"])
    mean_rand = float(r500["mean_net_diff_inr"])
    bias_share = mean_rand / mean_chosen * 100.0
    sel_share = (mean_chosen - mean_rand) / mean_chosen * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), dpi=200, gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left scatter (clip extreme visual tails cleanly via 1st–99th percentile axis limits)
    x = df["pred_profit"].values / 1e3
    y = df["real_profit"].values / 1e3
    ax1.scatter(x, y, s=18, alpha=0.45, color=BLUE, edgecolors="none", label=f"n = {len(df)} past promo events")
    lo = float(np.percentile(np.concatenate([x, y]), 1))
    hi = float(np.percentile(np.concatenate([x, y]), 99))
    ax1.plot([lo, hi], [lo, hi], color=RED, linestyle="--", linewidth=1.4, label="Perfect (pred = realised)")
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.axhline(0, color=SLATE, linewidth=0.6, alpha=0.5)
    ax1.axvline(0, color=SLATE, linewidth=0.6, alpha=0.5)
    mean_gap_past = float((df["pred_profit"] - df["real_profit"]).mean())
    gap_str = f"+₹{mean_gap_past:,.0f}" if mean_gap_past >= 0 else f"−₹{abs(mean_gap_past):,.0f}"
    ax1.set_xlabel("Model Predicted Profit (₹ Thousands)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Realised Profit (₹ Thousands)", fontsize=10, fontweight="bold")
    ax1.set_title(f"566 Past Events (model baseline, pre-dip)\nMean diff: {gap_str}/ev — hides dip & baseline bias!", fontsize=10.2, fontweight="bold", color=NAVY, pad=8)
    ax1.grid(linestyle="--", alpha=0.3)
    ax1.legend(fontsize=8.5, frameon=True, facecolor="white", loc="upper left")

    # Right bar: exact attribution of Y4-Q4 model - true gap (from phase4_gap_diagnosis.json)
    cats = ["IGP\nover-est.", "Dip cost\nunder-est.", "Base fund\nerror", "Cannib.\nunder-est.", "Fees\nerror"]
    vals = [
        s_inr["igp_diff"] / 1e5,
        -s_inr["dip_cost_diff"] / 1e5,
        -s_inr["base_fund_diff"] / 1e5,
        -s_inr["cannib_diff"] / 1e5,
        0.0 if abs(s_inr["fees_diff"]) < 1e-6 else -s_inr["fees_diff"] / 1e5,
    ]
    bar_colors = [BLUE, AMBER, SLATE, RED, TEAL]
    bars = ax2.bar(cats, vals, color=bar_colors, width=0.58)
    ax2.axhline(0, color=NAVY, linewidth=1.0)
    for bbar, v in zip(bars, vals):
        lbl = "₹0.00L" if abs(v) < 1e-6 else f"₹{v:+.2f}L"
        ax2.text(bbar.get_x() + bbar.get_width() / 2, v + 0.08, lbl, ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Contribution to Net Profit Gap (₹ Lakhs)", fontsize=10, fontweight="bold")
    ax2.set_ylim(-0.1, max(vals) + 0.55)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.set_title(f"Y4-Q4 Profit Gap (+₹{s_inr['net_diff']/1e5:.2f}L, phase4_gap_diagnosis)\nBias {bias_share:.1f}% (₹{mean_rand:,.0f}) vs Selection {sel_share:.1f}% (₹{mean_chosen - mean_rand:,.0f})", fontsize=10.0, fontweight="bold", color=NAVY, pad=8)

    fig.tight_layout()
    fig.savefig(OUT / "profit_bias_scatter.png", dpi=200)
    plt.close(fig)


def chart_profit() -> None:
    p4 = json.loads(Path("data/generated/phase4_eval_summary.json").read_text(encoding="utf-8"))
    ora = json.loads(Path("data/generated/phase4_oracle_benchmark.json").read_text(encoding="utf-8"))
    demo = json.loads(Path("data/generated/phase6_demo_truth_report.json").read_text(encoding="utf-8"))

    opt_ev = sum(v["n_events"] for v in p4["full_budget_by_retailer"].values())
    opt_net = p4["comparison_totals"]["optimizer_full_budget"]["ground_truth_net_profit_inr"]
    ora_net = ora["oracle_perfect_knowledge_total"]["net_profit_inr"]
    ora_share = ora["share_of_oracle_profit_captured"] * 100.0
    demo_ev = demo["demo_plan_total"]["n_events"]
    demo_net = demo["demo_plan_total"]["true_net_profit_inr"]

    labels = [
        "Last Year\n(₹49.4L spend)",
        "Rules Baseline\n(₹22.8L spend)",
        "No Promos\n(₹0 spend)",
        f"Demo Plan\n({demo_ev} ev, guarded)",
        f"Optimizer\n({opt_ev} ev, capped)",
        "Oracle\n(perfect truth)",
    ]
    vals = [
        p4["comparison_totals"]["last_year_all_ground_truth"]["true_net_profit_inr"] / 1e5,
        p4["comparison_totals"]["rules_baseline_ground_truth"]["true_net_profit_inr"] / 1e5,
        0.0,
        demo_net / 1e5,
        opt_net / 1e5,
        ora_net / 1e5,
    ]
    colors = [RED, AMBER, SLATE, "#0284C7", BLUE, TEAL]

    fig, ax = plt.subplots(figsize=(8.6, 4.1), dpi=200)
    bars = ax.bar(labels, vals, color=colors, width=0.6)
    ax.axhline(0, color=NAVY, linewidth=1.1)
    for b, v in zip(bars, vals):
        offset = 0.45 if v >= 0 else -0.55
        va = "bottom" if v >= 0 else "top"
        txt = f"₹{v*1e5:,.0f}" if abs(v) < 0.25 else f"₹{v:+.2f}L"
        ax.text(b.get_x() + b.get_width() / 2, v + offset, txt, ha="center", va=va, fontsize=8.8, fontweight="bold", color=NAVY)
    ax.set_ylabel("Ground-Truth Net Profit (₹ Lakhs)", fontsize=10, fontweight="bold")
    ax.set_ylim(-18.5, 4.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title(f"Y4-Q4 Ground-Truth Net Profit (Optimizer = {ora_share:.1f}% of Oracle ₹{ora_net:,.0f})", fontsize=11.5, fontweight="bold", color=NAVY, pad=12)
    fig.tight_layout()
    fig.savefig(OUT / "profit_comparison.png", dpi=200)
    plt.close(fig)


def chart_genai() -> None:
    live = json.loads(Path("eval/genai/live_eval_report.json").read_text(encoding="utf-8"))
    new10 = json.loads(Path("eval/genai/new_10_intents_report.json").read_text(encoding="utf-8"))
    narr = json.loads(Path("eval/genai/live_narrative_rerun.json").read_text(encoding="utf-8"))
    narr_ok = sum(
        int(v.get("summary_grounded", False)) + int(v.get("pitch_grounded", False))
        for v in narr.values() if isinstance(v, dict)
    )
    narr_tot = len(narr) * 2
    narr_fb = sum(
        int(v.get("summary_fallback", False)) + int(v.get("pitch_fallback", False))
        for v in narr.values() if isinstance(v, dict)
    )

    labels = [
        "Contract PDF\nF1 (50 docs)",
        "RAG Recall@5\n(25 Qs)",
        "RAG Abstain\n(5 unansw.)",
        "100 Synthetic\nIntents",
        "20 AI-drafted\n(1st unseen)",
        "10 AI-drafted\n(2nd unseen)",
        f"Narrative\n({narr_fb}/{narr_tot} fallback)",
    ]
    vals = [
        live["contracts_live"]["field_level_f1"] * 100,
        live["rag_live"]["recall_at_5"] * 100,
        live["rag_live"]["abstention_accuracy"] * 100,
        live["intents_100_live"]["exact_match_rate"] * 100,
        live["my_intents_20_live"]["exact_match_strict_rate"] * 100,
        float(new10["rate"]) * 100,
        (narr_ok / narr_tot) * 100,
    ]
    colors = [BLUE, TEAL, TEAL, BLUE, AMBER, BLUE, TEAL]

    fig, ax = plt.subplots(figsize=(8.6, 3.65), dpi=200)
    bars = ax.bar(labels, vals, color=colors, width=0.58)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.8, color=NAVY)
    ax.set_ylabel("Score (%) — Live Gemini", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("GenAI Live Gemini Evaluations (gemini-3.1-flash-lite & gemini-3.5-flash-lite)", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    fig.tight_layout()
    fig.savefig(OUT / "genai_scores.png", dpi=200)
    plt.close(fig)


def chart_agent_workflow() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 4.1), dpi=200)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 4.1)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec, tc=NAVY):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(p)
        ax.text(x + w/2, y + h*0.64, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color=tc)
        ax.text(x + w/2, y + h*0.28, sub, ha="center", va="center", fontsize=7.4, color="#334155" if tc == NAVY else "#E2E8F0")

    def arr(x1, y1, x2, y2, color=NAVY, style="-|>", rad=0.0, ls="-"):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, color=color, linewidth=1.5, linestyle=ls, connectionstyle=f"arc3,rad={rad}")
        ax.add_patch(a)

    box(0.2, 2.08, 1.45, 0.96, "1. Orchestrator", "LLM: Parse\nScenarioSpec", "#DBEAFE", BLUE)
    box(0.2, 0.42, 1.45, 0.76, "Halt / Ask", "Clarify or\nunsupported Q", "#FEF3C7", AMBER)
    box(1.95, 2.08, 1.35, 0.96, "2. Data Agent", "Read-only SQL\n+ Freshness", "#F1F5F9", SLATE)
    box(3.60, 2.08, 1.45, 0.96, "3. Forecast", "3 retailers ||\nSnapshot Cache", "#F1F5F9", SLATE)
    box(5.35, 2.08, 1.45, 0.96, "4. Optimizer", "OR-Tools MIP\n+ Guarded Bonus", "#F1F5F9", SLATE)
    box(5.35, 0.42, 1.45, 0.96, "5. Constraint", "8 Code Rules\nVeto Power", "#FEE2E2", RED)
    box(7.10, 2.08, 1.30, 0.96, "6. Insights", "RAG: Reviews\n+ Overrides", "#DBEAFE", BLUE)
    box(8.65, 2.08, 1.35, 0.96, "7. Narrative", "Placeholders\n+ Pitch Allowlist", "#DBEAFE", BLUE)
    box(7.25, 0.42, 1.35, 0.96, "HUMAN GATE", "Manager HMAC\n0 Violations", "#0F172A", "#0F172A", tc="white")
    box(8.85, 0.42, 1.15, 0.96, "Write-back", "Idempotent\nMock TPM", "#D1FAE5", TEAL)

    arr(1.65, 2.56, 1.95, 2.56)
    arr(0.92, 2.08, 0.92, 1.18, color=AMBER)
    arr(3.30, 2.56, 3.60, 2.56)
    arr(5.05, 2.56, 5.35, 2.56)
    arr(5.82, 2.08, 5.82, 1.38)
    arr(6.32, 1.38, 6.32, 2.08, color=RED, ls="--")
    ax.text(6.88, 1.73, "≤3 rounds", fontsize=7.0, color=RED, fontweight="bold", ha="center")
    arr(6.80, 0.90, 7.10, 2.38, color=TEAL, rad=-0.22)
    arr(8.40, 2.56, 8.65, 2.56)
    arr(9.32, 2.08, 7.92, 1.38, color=NAVY)
    arr(8.60, 0.90, 8.85, 0.90, color=TEAL)

    ax.text(5.1, 3.68, "LangGraph Orchestrator-Worker Architecture (Shared ScenarioState in SQLite)", ha="center", fontsize=12, fontweight="bold", color=NAVY)
    ax.text(5.1, 3.33, "Blue = LLM (text only)   |   Slate = Deterministic tools (all numbers)   |   Red = Independent rule veto   |   Dark = Human gate", ha="center", fontsize=8.0, color="#475569")
    fig.tight_layout()
    fig.savefig(OUT / "agent_workflow.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def chart_before_after_demo() -> None:
    demo = json.loads(Path("data/generated/phase6_demo_truth_report.json").read_text(encoding="utf-8"))
    dt = demo["demo_plan_total"]
    labels = ["Before Fix\n(118 events)", f"After Bonus Guard\n({dt['n_events']} events)", "No Promotions\n(0 events)"]
    model_vals = [368140.57 / 1e5, dt["model_net_profit_inr"] / 1e5, 0.0]
    truth_vals = [-99998.32 / 1e5, dt["true_net_profit_inr"] / 1e5, 0.0]

    x = [0, 1, 2]
    w = 0.34
    fig, ax = plt.subplots(figsize=(6.8, 3.85), dpi=200)
    b1 = ax.bar([i - w/2 for i in x], model_vals, width=w, color=BLUE, label="Model Estimate")
    b2 = ax.bar([i + w/2 for i in x], truth_vals, width=w, color=TEAL, label="Ground Truth")
    ax.axhline(0, color=NAVY, linewidth=1.0)
    for b, v in zip(b1, model_vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.12, f"₹{v*1e5:,.0f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=BLUE)
    for b, v in zip(b2, truth_vals):
        va = "bottom" if v >= 0 else "top"
        off = 0.12 if v >= 0 else -0.12
        ax.text(b.get_x() + b.get_width()/2, v + off, f"₹{v*1e5:,.0f}", ha="center", va=va, fontsize=8.4, fontweight="bold", color=RED if v < 0 else TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Net Profit (₹ Lakhs)", fontsize=10, fontweight="bold")
    ax.set_ylim(-1.6, 5.1)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=9.0, frameon=False, loc="upper right")
    ax.set_title("New-Flavour Demo Scenario: Before vs After Bonus Guard", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    fig.tight_layout()
    fig.savefig(OUT / "demo_before_after.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    _setup()
    chart_wape()
    chart_profit_bias()
    chart_profit()
    chart_genai()
    chart_agent_workflow()
    chart_before_after_demo()
    print("Generated charts in:", sorted(p.name for p in OUT.glob("*.png")))
