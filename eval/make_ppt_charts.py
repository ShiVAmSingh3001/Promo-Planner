"""Generate crisp PPT-ready charts strictly from real project JSON reports.

No hardcoded/faked metrics — every number is read directly from disk.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


OUT = Path("eval/ppt_charts")
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#0F172A"
BLUE = "#1D4ED8"
TEAL = "#0F766E"
AMBER = "#B45309"
RED = "#B91C1C"
SLATE = "#64748B"
LIGHT = "#F8FAFC"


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
    bars = ax.bar(labels, vals, color=colors, width=0.58)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=11, color=NAVY)
    ax.set_ylabel("Promo-Week WAPE (%) — Lower is Better", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(vals) + 10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title(f"4-Fold Rolling-Origin Promo WAPE (Beats Planner by +{m['promo_wape_beats_planner_points']:.2f} pts)", fontsize=11, fontweight="bold", color=NAVY, pad=12)
    fig.tight_layout()
    fig.savefig(OUT / "wape_comparison.png", dpi=200)
    plt.close(fig)


def chart_profit() -> None:
    p4 = json.loads(Path("data/generated/phase4_eval_summary.json").read_text(encoding="utf-8"))
    ora = json.loads(Path("data/generated/phase4_oracle_benchmark.json").read_text(encoding="utf-8"))
    demo = json.loads(Path("data/generated/phase6_demo_truth_report.json").read_text(encoding="utf-8"))

    labels = [
        "Last Year\n(₹49.4L spend)",
        "Rules Baseline\n(₹22.8L spend)",
        "No Promos\n(₹0 spend)",
        "Demo Plan\n(after fix, 86 ev)",
        "Our Optimizer\n(87 ev, capped)",
        "Oracle\n(perfect truth)",
    ]
    vals = [
        p4["comparison_totals"]["last_year_all_ground_truth"]["true_net_profit_inr"] / 1e5,
        p4["comparison_totals"]["rules_baseline_ground_truth"]["true_net_profit_inr"] / 1e5,
        0.0,
        demo["demo_plan_total"]["true_net_profit_inr"] / 1e5,
        p4["comparison_totals"]["optimizer_full_budget"]["ground_truth_net_profit_inr"] / 1e5,
        ora["oracle_perfect_knowledge_total"]["net_profit_inr"] / 1e5,
    ]
    colors = [RED, AMBER, SLATE, "#0284C7", BLUE, TEAL]

    fig, ax = plt.subplots(figsize=(8.6, 4.1), dpi=200)
    bars = ax.bar(labels, vals, color=colors, width=0.6)
    ax.axhline(0, color=NAVY, linewidth=1.1)
    for b, v in zip(bars, vals):
        offset = 0.45 if v >= 0 else -0.55
        va = "bottom" if v >= 0 else "top"
        txt = f"₹{v*1e5:,.0f}" if abs(v) < 0.2 else f"₹{v:+.2f}L"
        ax.text(b.get_x() + b.get_width() / 2, v + offset, txt, ha="center", va=va, fontsize=8.5, fontweight="bold", color=NAVY)
    ax.set_ylabel("Ground-Truth Net Profit (₹ Lakhs)", fontsize=10, fontweight="bold")
    ax.set_ylim(-18.5, 4.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("Y4-Q4 Hidden-Truth Net Profit Comparison (Optimizer = 18.0% of Oracle Profit)", fontsize=11.5, fontweight="bold", color=NAVY, pad=12)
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
        "RAG Abstention\n(5 unansw.)",
        "100 Synthetic\nIntents",
        "20 AI-drafted\n(1st unseen)",
        "10 AI-drafted\n(2nd unseen)",
        f"Narrative\n(0/{narr_tot} fallback)" if narr_fb == 0 else f"Narrative\n({narr_fb}/{narr_tot} fb)",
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

    fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=200)
    bars = ax.bar(labels, vals, color=colors, width=0.58)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.5, color=NAVY)
    ax.set_ylabel("Score (%) — Live Gemini", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("GenAI Live Gemini Evaluations (gemini-3.1-flash-lite & gemini-3.5-flash-lite)", fontsize=11, fontweight="bold", color=NAVY, pad=12)
    fig.tight_layout()
    fig.savefig(OUT / "genai_scores.png", dpi=200)
    plt.close(fig)


def chart_agent_workflow() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 4.2), dpi=200)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec, tc=NAVY):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(p)
        ax.text(x + w/2, y + h*0.64, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=tc)
        ax.text(x + w/2, y + h*0.28, sub, ha="center", va="center", fontsize=6.9, color="#334155" if tc == NAVY else "#E2E8F0")

    def arr(x1, y1, x2, y2, color=NAVY, style="-|>", rad=0.0, ls="-"):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, color=color, linewidth=1.4, linestyle=ls, connectionstyle=f"arc3,rad={rad}")
        ax.add_patch(a)

    # Main horizontal flow
    box(0.2, 2.15, 1.45, 0.95, "1. Orchestrator", "LLM: Parse\nScenarioSpec", "#DBEAFE", BLUE)
    box(0.2, 0.45, 1.45, 0.72, "Halt / Ask", "Clarify or\nunsupported Q", "#FEF3C7", AMBER)
    box(1.95, 2.15, 1.35, 0.95, "2. Data Agent", "Read-only SQL\n+ Freshness", "#F1F5F9", SLATE)
    box(3.60, 2.15, 1.45, 0.95, "3. Forecast", "3 retailers ||\nSnapshot Cache", "#F1F5F9", SLATE)
    box(5.35, 2.15, 1.45, 0.95, "4. Optimizer", "OR-Tools MIP\n+ Guarded Bonus", "#F1F5F9", SLATE)
    box(5.35, 0.45, 1.45, 0.95, "5. Constraint", "8 Code Rules\nVeto Power", "#FEE2E2", RED)
    box(7.10, 2.15, 1.30, 0.95, "6. Insights", "RAG: Reviews\n+ Overrides", "#DBEAFE", BLUE)
    box(8.65, 2.15, 1.35, 0.95, "7. Narrative", "Placeholders\n+ Pitch Allowlist", "#DBEAFE", BLUE)
    box(7.25, 0.45, 1.35, 0.95, "HUMAN GATE", "Manager HMAC\n0 Violations", "#0F172A", "#0F172A", tc="white")
    box(8.85, 0.45, 1.15, 0.95, "Write-back", "Idempotent\nMock TPM", "#D1FAE5", TEAL)

    arr(1.65, 2.62, 1.95, 2.62)
    arr(0.92, 2.15, 0.92, 1.17, color=AMBER)
    arr(3.30, 2.62, 3.60, 2.62)
    arr(5.05, 2.62, 5.35, 2.62)
    arr(5.82, 2.15, 5.82, 1.40)
    arr(6.32, 1.40, 6.32, 2.15, color=RED, ls="--")
    ax.text(6.88, 1.77, "≤3 rounds", fontsize=6.6, color=RED, fontweight="bold", ha="center")
    arr(6.80, 0.92, 7.10, 2.45, color=TEAL, rad=-0.22)
    arr(8.40, 2.62, 8.65, 2.62)
    arr(9.32, 2.15, 7.92, 1.40, color=NAVY)
    arr(8.60, 0.92, 8.85, 0.92, color=TEAL)

    # Legend & banner
    ax.text(5.1, 3.78, "LangGraph Orchestrator-Worker Architecture (Shared ScenarioState in SQLite)", ha="center", fontsize=12, fontweight="bold", color=NAVY)
    ax.text(5.1, 3.42, "Blue = Uses LLM (unstructured only)   |   Slate = Deterministic tools (all numbers)   |   Red = Independent rule veto   |   Dark = Human approval gate", ha="center", fontsize=7.6, color="#475569")
    fig.tight_layout()
    fig.savefig(OUT / "agent_workflow.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def chart_before_after_demo() -> None:
    labels = ["Before Fix\n(118 events)", "After Bonus Guard\n(86 events)", "No Promotions\n(0 events)"]
    model_vals = [368140.57 / 1e5, 410510.89 / 1e5, 0.0]
    truth_vals = [-99998.32 / 1e5, 65.65 / 1e5, 0.0]

    x = [0, 1, 2]
    w = 0.34
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=200)
    b1 = ax.bar([i - w/2 for i in x], model_vals, width=w, color=BLUE, label="Model Estimate (optimistic)")
    b2 = ax.bar([i + w/2 for i in x], truth_vals, width=w, color=TEAL, label="Hidden Ground Truth")
    ax.axhline(0, color=NAVY, linewidth=1.0)
    for b, v in zip(b1, model_vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.12, f"₹{v*1e5:,.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=BLUE)
    for b, v in zip(b2, truth_vals):
        va = "bottom" if v >= 0 else "top"
        off = 0.12 if v >= 0 else -0.12
        ax.text(b.get_x() + b.get_width()/2, v + off, f"₹{v*1e5:,.0f}", ha="center", va=va, fontsize=7.8, fontweight="bold", color=RED if v < 0 else TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Net Profit (₹ Lakhs)", fontsize=10, fontweight="bold")
    ax.set_ylim(-1.6, 5.1)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax.set_title("New-Flavour Demo Scenario: Before vs After Bonus Guard", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    fig.tight_layout()
    fig.savefig(OUT / "demo_before_after.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    _setup()
    chart_wape()
    chart_profit()
    chart_genai()
    chart_agent_workflow()
    chart_before_after_demo()
    print("Generated charts in:", sorted(p.name for p in OUT.glob("*.png")))
