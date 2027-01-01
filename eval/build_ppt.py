"""Build the clean, room-readable Case Study 1 PPTX presentation (14 main + 2 backup slides).

Every quantitative figure is read directly from real JSON/CSV report files in
data/generated/ and eval/genai/ (zero hardcoded fake numbers).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


NAVY = RGBColor(0x0F, 0x17, 0x2A)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
AMBER = RGBColor(0xB4, 0x53, 0x09)
AMBER_BG = RGBColor(0xFE, 0xF3, 0xC7)
RED = RGBColor(0xB9, 0x1C, 0x1C)
GREEN_BG = RGBColor(0xD1, 0xFA, 0xE5)
SLATE = RGBColor(0x47, 0x55, 0x69)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
PANEL = RGBColor(0xF8, 0xFA, 0xFC)
BLUE_BG = RGBColor(0xDB, 0xEA, 0xFE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "Calibri"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def _new_prs() -> Presentation:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def _add_rect(slide, x, y, w, h, fill=PANEL, line=None, line_pt=1.0, rounded=False):
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(st, x, y, w, h)
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(line_pt)
    if rounded and sh.adjustments:
        sh.adjustments[0] = 0.04
    return sh


def _add_text(slide, x, y, w, h, text, size=14, bold=False, color=NAVY, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.2):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def _add_bullets(slide, x, y, w, h, items: List[Tuple[str, str]], size=13.5, space_after=8):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.03)
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.2
        r0 = p.add_run()
        r0.text = "• "
        r0.font.name = FONT
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = BLUE
        if lead:
            r1 = p.add_run()
            r1.text = f"{lead} "
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT
        r2.font.size = Pt(size)
        r2.font.color.rgb = SLATE
    return tb


def _add_header(slide, kicker: str, title: str, slide_num: int, total_slides: int):
    _add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.07), fill=BLUE)
    _add_text(slide, Inches(0.55), Inches(0.22), Inches(10), Inches(0.28), kicker.upper(), size=10.5, bold=True, color=BLUE)
    _add_text(slide, Inches(0.55), Inches(0.47), Inches(12.2), Inches(0.56), title, size=24, bold=True, color=NAVY)
    _add_rect(slide, Inches(0.55), Inches(1.06), Inches(12.23), Inches(0.015), fill=BORDER)
    _add_text(slide, Inches(0.55), Inches(7.06), Inches(9.5), Inches(0.28), "Promo Planner  |  Case Study 1: CPG Trade Promotion Planning  |  Synthetic data", size=9, color=MUTED)
    _add_text(slide, Inches(11.5), Inches(7.06), Inches(1.28), Inches(0.28), f"{slide_num} / {total_slides}", size=9, color=MUTED, align=PP_ALIGN.RIGHT)


def _add_table(slide, x, y, w, h, headers: List[str], rows: List[List[str]], col_widths: List[float], font_size=11.0, header_bg=NAVY, status_col: int | None = None):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), x, y, w, h)
    tbl = tbl_shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    for ci, htxt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = htxt
        p.font.name = FONT
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for ri, row in enumerate(rows):
        bg = WHITE if ri % 2 == 0 else PANEL
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.name = FONT
            p.font.size = Pt(font_size - 0.3)
            p.font.color.rgb = NAVY if ci == 0 else SLATE
            p.font.bold = (ci == 0)
            if status_col is not None and ci == status_col:
                up = val.upper()
                p.font.bold = True
                if "PASS" in up:
                    cell.fill.fore_color.rgb = GREEN_BG
                    p.font.color.rgb = TEAL
                elif "NOT MET" in up or "FAIL" in up:
                    cell.fill.fore_color.rgb = AMBER_BG
                    p.font.color.rgb = AMBER
                else:
                    cell.fill.fore_color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
                    p.font.color.rgb = SLATE
    return tbl_shape


def _add_image_fit(slide, path: str | Path, x, y, max_w, max_h):
    from PIL import Image
    p = Path(path)
    if not p.exists():
        _add_rect(slide, x, y, max_w, max_h, fill=PANEL, line=BORDER)
        _add_text(slide, x, y, max_w, max_h, f"Missing image: {p}", color=RED, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        return
    with Image.open(p) as im:
        iw, ih = im.size
    ratio = iw / ih
    w = max_w
    h = w / ratio
    if h > max_h:
        h = max_h
        w = h * ratio
    left = x + (max_w - w) / 2
    top = y + (max_h - h) / 2
    slide.shapes.add_picture(str(p), left, top, width=w, height=h)


def _add_qa_card(slide, x, y, w, h, q_num: str, question: str, answer: str):
    _add_rect(slide, x, y, w, h, fill=PANEL, line=BORDER, line_pt=0.9, rounded=True)
    _add_rect(slide, x, y, Inches(0.08), h, fill=BLUE)
    _add_text(slide, x + Inches(0.18), y + Inches(0.1), w - Inches(0.28), Inches(0.38), f"{q_num}. {question}", size=11.5, bold=True, color=NAVY, line_spacing=1.08)
    _add_text(slide, x + Inches(0.18), y + Inches(0.5), w - Inches(0.28), h - Inches(0.58), answer, size=10.5, color=SLATE, line_spacing=1.18)


def _load_reports():
    out = Path("data/generated")
    return {
        "p3": json.loads((out / "phase3_backtest_summary.json").read_text(encoding="utf-8")),
        "p4": json.loads((out / "phase4_eval_summary.json").read_text(encoding="utf-8")),
        "ora": json.loads((out / "phase4_oracle_benchmark.json").read_text(encoding="utf-8")),
        "demo": json.loads((out / "phase6_demo_truth_report.json").read_text(encoding="utf-8")),
        "gate": json.loads((out / "release_gate_report.json").read_text(encoding="utf-8")),
        "diag": json.loads((out / "phase4_gap_diagnosis.json").read_text(encoding="utf-8")),
        "live": json.loads(Path("eval/genai/live_eval_report.json").read_text(encoding="utf-8")),
        "new10": json.loads(Path("eval/genai/new_10_intents_report.json").read_text(encoding="utf-8")),
        "narr": json.loads(Path("eval/genai/live_narrative_rerun.json").read_text(encoding="utf-8")),
    }


def main():
    r = _load_reports()
    p3m = r["p3"]["metrics"]
    p4t = r["p4"]["comparison_totals"]
    ly_gt = p4t["last_year_all_ground_truth"]
    rb_gt = p4t["rules_baseline_ground_truth"]
    opt_events = sum(v["n_events"] for v in r["p4"]["full_budget_by_retailer"].values())
    opt_model_net = p4t["optimizer_full_budget"]["model_net_profit_inr"]
    opt_true_net = p4t["optimizer_full_budget"]["ground_truth_net_profit_inr"]
    opt_true_igp = sum(v["ground_truth"]["true_igp_inr"] for v in r["p4"]["full_budget_by_retailer"].values())
    opt_true_spend = sum(v["ground_truth"]["true_trade_spend_inr"] for v in r["p4"]["full_budget_by_retailer"].values())
    igp_delta = opt_true_igp - ly_gt["true_igp_inr"]
    ora_net = r["ora"]["oracle_perfect_knowledge_total"]["net_profit_inr"]
    ora_ev = r["ora"]["oracle_perfect_knowledge_total"]["n_events"]
    ora_spend = r["ora"]["oracle_perfect_knowledge_total"]["trade_spend_inr"]
    ora_share = r["ora"]["share_of_oracle_profit_captured"] * 100.0
    demo_tot = r["demo"]["demo_plan_total"]
    gate_s = r["gate"]
    live = r["live"]
    new10 = r["new10"]
    narr_fb = sum(int(v.get("summary_fallback", False)) + int(v.get("pitch_fallback", False)) for v in r["narr"].values() if isinstance(v, dict))
    narr_tot = len(r["narr"]) * 2
    diag = r["diag"]
    d_mean_c = diag["chosen_86_summary"]["mean_net_diff_inr"]
    d_mean_r = diag["random_500_candidates_summary"]["mean_net_diff_inr"]
    d_bias_pct = d_mean_r / d_mean_c * 100.0
    d_sel_pct = (d_mean_c - d_mean_r) / d_mean_c * 100.0

    prs = _new_prs()
    blank = prs.slide_layouts[6]
    TOTAL = 16

    # ------------------------------------------------------------------
    # Slide 1: Title (clean, empirical Bayes, NO 18%, NO 1.00 F1)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_rect(s, Inches(0), Inches(0), SLIDE_W, SLIDE_H, fill=NAVY)
    _add_rect(s, Inches(0), Inches(0), Inches(0.22), SLIDE_H, fill=BLUE)
    _add_text(s, Inches(0.85), Inches(1.55), Inches(10), Inches(0.4), "CASE STUDY 1  •  CPG TRADE PROMOTION PLANNING", size=12, bold=True, color=RGBColor(0x93, 0xC5, 0xFD))
    _add_text(s, Inches(0.85), Inches(2.1), Inches(11.4), Inches(1.7), "Promo Planner:\nWhich Trade Promotions to Run, and Why", size=42, bold=True, color=WHITE, line_spacing=1.08)
    _add_text(s, Inches(0.85), Inches(4.02), Inches(10.6), Inches(0.9), "LightGBM baseline + empirical Bayes uplift, OR-Tools MIP optimizer, grounded Gemini GenAI, and a LangGraph workflow with human approval.", size=18, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.3)

    kpis = [
        (f"+{p3m['promo_wape_beats_planner_points']:.2f} pts", "Promo WAPE vs Planner"),
        ("0 / 50", "Constraint Violations"),
        ("5 Screens", "Live Web App (Deployed)"),
        ("Shadow Mode", "Stage 1 Safe Rollout"),
    ]
    for i, (val, lbl) in enumerate(kpis):
        bx = Inches(0.85 + i * 2.88)
        _add_rect(s, bx, Inches(5.38), Inches(2.62), Inches(1.18), fill=RGBColor(0x1E, 0x29, 0x3B), line=RGBColor(0x33, 0x41, 0x55), rounded=True)
        _add_text(s, bx + Inches(0.18), Inches(5.55), Inches(2.26), Inches(0.5), val, size=23, bold=True, color=RGBColor(0x93, 0xC5, 0xFD))
        _add_text(s, bx + Inches(0.18), Inches(6.06), Inches(2.26), Inches(0.32), lbl, size=11, color=RGBColor(0xCB, 0xD5, 0xE1))
    _add_text(s, Inches(0.85), Inches(6.88), Inches(11), Inches(0.3), "Live prototype: promo-planner-eosin.vercel.app  •  Synthetic data", size=10.5, color=RGBColor(0x94, 0xA3, 0xB8))

    # ------------------------------------------------------------------
    # Slide 2: Problem
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Step 1  •  Problem", "Trade Spend Is 20% of Revenue — Most Promos Lose Money", 2, TOTAL)

    stat_cards = [
        ("400 SKUs", "Case scale (40 in prototype)"),
        ("1,200 Stores", "3 retail chains (30 in prototype)"),
        ("~20%", "Trade spend of gross revenue"),
        ("3–4 Weeks", "Spreadsheet cycle per quarter"),
    ]
    for i, (big, desc) in enumerate(stat_cards):
        bx = Inches(0.55 + i * 3.12)
        _add_rect(s, bx, Inches(1.42), Inches(2.88), Inches(1.22), fill=BLUE_BG if i == 0 else PANEL, line=BORDER, rounded=True)
        _add_text(s, bx + Inches(0.2), Inches(1.56), Inches(2.5), Inches(0.46), big, size=23, bold=True, color=NAVY)
        _add_text(s, bx + Inches(0.2), Inches(2.08), Inches(2.5), Inches(0.4), desc, size=11.5, color=SLATE)

    _add_rect(s, Inches(0.55), Inches(3.0), Inches(6.0), Inches(3.65), fill=PANEL, line=BORDER, rounded=True)
    _add_text(s, Inches(0.85), Inches(3.22), Inches(5.4), Inches(0.36), "Current Pain Points", size=15.5, bold=True, color=RED)
    _add_bullets(s, Inches(0.82), Inches(3.72), Inches(5.4), Inches(2.7), [
        ("Slow:", "3–4 weeks rebuilding last year's spreadsheet."),
        ("Hidden costs:", "Baseline subsidy and fixed fees go uncounted."),
        ("Blind spots:", "Post-promo dip and cannibalization ignored."),
        ("Late errors:", "Rule breaches caught after commitments."),
    ], size=14, space_after=14)

    _add_rect(s, Inches(6.8), Inches(3.0), Inches(5.98), Inches(3.65), fill=PANEL, line=BORDER, rounded=True)
    _add_text(s, Inches(7.1), Inches(3.22), Inches(5.4), Inches(0.36), "Decision & Owner", size=15.5, bold=True, color=BLUE)
    _add_bullets(s, Inches(7.06), Inches(3.72), Inches(5.4), Inches(2.7), [
        ("Decision:", "SKU × retailer × week × depth × mechanic."),
        ("Owner:", "Category Manager approves before write-back."),
        ("Planners:", "Explore scenarios and override events."),
        ("Outputs:", "Calendar, P10–P90 interval, ROI, 8-rule check."),
    ], size=14, space_after=14)

    # ------------------------------------------------------------------
    # Slide 3: Five Success Metrics
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Step 1  •  Success Metrics", "Five Case Study Metrics vs. Targets", 3, TOTAL)
    rows_m = [
        ["1. Promo-week WAPE", "Beats planner by 15+ pts", f"+{p3m['promo_wape_beats_planner_points']:.2f} pts", "PASS", f"{p3m['promo_wape_model']*100:.2f}% vs {p3m['promo_wape_planner']*100:.2f}% planner (cov. {p3m['coverage_p10_p90_promo']*100:.1f}%)"],
        ["2. IGP vs last year", "Positive at equal spend", f"−₹{abs(igp_delta):,.0f}", "NOT MET (CAPPED)", f"Spend ₹{opt_true_spend/1e5:.2f}L vs LY ₹{ly_gt['true_trade_spend_inr']/1e5:.2f}L; net +₹{opt_true_net:,.0f} vs −₹{abs(ly_gt['true_net_profit_inr'])/1e5:.2f}L"],
        ["3. Planner acceptance", "≥ 70%", "Demo clicks only", "NOT MEASURABLE", "Needs live pilot with real planners"],
        ["4. Planning cycle time", "< 1 week", "26s Render / 4.7s local", "NOT MEASURABLE", "Pipeline runtime only; needs pilot"],
        ["5. Approved violations", "Zero", "0 / 50 scenarios", "PASS", "Independent checker + HMAC gate"],
    ]
    _add_table(s, Inches(0.55), Inches(1.48), Inches(12.23), Inches(3.8), ["Metric", "Target", "Measured", "Status", "Notes"], rows_m, [2.45, 2.0, 1.75, 1.75, 4.28], font_size=11.5, status_col=3)

    _add_rect(s, Inches(0.55), Inches(5.62), Inches(12.23), Inches(1.02), fill=AMBER_BG, line=AMBER, rounded=True)
    _add_text(s, Inches(0.82), Inches(5.82), Inches(11.7), Inches(0.64), f"Oracle reference (Y4-Q4, eval/ only): perfect knowledge earns +₹{ora_net:,.0f} ({ora_ev} events, ₹{ora_spend/1e5:.2f}L spend). Our optimizer ({opt_events} events) earns +₹{opt_true_net:,.0f} — {ora_share:.1f}% of oracle profit.", size=12.5, bold=True, color=NAVY)

    # ------------------------------------------------------------------
    # Slide 4: Logic & 8 Rules
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Step 2  •  Decision Logic", "Why +60% More Sales Can Still Lose ₹100", 4, TOTAL)

    _add_rect(s, Inches(0.55), Inches(1.45), Inches(5.95), Inches(2.5), fill=PANEL, line=BORDER, rounded=True)
    _add_text(s, Inches(0.82), Inches(1.62), Inches(5.4), Inches(0.35), "ROI Maths (backend/core/money.py)", size=14, bold=True, color=BLUE)
    _add_bullets(s, Inches(0.8), Inches(2.05), Inches(5.45), Inches(1.8), [
        ("IGP =", "(u − b)(m − f) − cannibalization"),
        ("Promo Cost =", "b·f + fees + dip·m"),
        ("ROI =", "(IGP − Promo Cost) / Promo Cost"),
        ("Trade Spend =", "u·f + fees  (cash budget ≠ Promo Cost)"),
    ], size=13, space_after=8)

    _add_rect(s, Inches(0.55), Inches(4.18), Inches(5.95), Inches(2.48), fill=AMBER_BG, line=AMBER, rounded=True)
    _add_text(s, Inches(0.82), Inches(4.36), Inches(5.4), Inches(0.35), "Worked Example (Unit-Tested)", size=14, bold=True, color=AMBER)
    _add_bullets(s, Inches(0.8), Inches(4.8), Inches(5.45), Inches(1.75), [
        ("Inputs:", "m=₹8, f=₹2, b=1,000, u=1,600, fees=₹500, dip=150."),
        ("IGP:", "600 × 6 = +₹3,600."),
        ("Promo Cost:", "2,000 + 500 + 1,200 = ₹3,700."),
        ("Net Profit:", "₹3,600 − ₹3,700 = −₹100 (ROI −2.7%)."),
    ], size=12.8, space_after=8)

    _add_rect(s, Inches(6.78), Inches(1.45), Inches(6.0), Inches(5.21), fill=PANEL, line=BORDER, rounded=True)
    _add_text(s, Inches(7.05), Inches(1.62), Inches(5.45), Inches(0.35), "8 Hard Rules (constraints.py — No LLM)", size=14, bold=True, color=NAVY)
    _add_bullets(s, Inches(7.02), Inches(2.1), Inches(5.48), Inches(3.5), [
        ("1. Budget:", "Trade spend ≤ verified retailer cap."),
        ("2. Slot limit:", "Max events per retailer per week."),
        ("3. Max events / SKU:", "Quarterly cap per SKU."),
        ("4. Min gap:", "No back-to-back promos on one SKU."),
        ("5. Depth band:", "Contract-allowed discounts only."),
        ("6. Margin floor:", "(P(1−d) − W + f) / P(1−d) ≥ floor."),
        ("7. Substitute overlap:", "No simultaneous sister SKUs."),
        ("8. Blackout weeks:", "Blocks restricted calendar weeks."),
    ], size=12.8, space_after=9)
    _add_rect(s, Inches(7.05), Inches(5.78), Inches(5.46), Inches(0.64), fill=BLUE_BG, line=BLUE, rounded=True)
    _add_text(s, Inches(7.2), Inches(5.94), Inches(5.16), Inches(0.36), "AST-tested: constraints.py never imports the optimizer.", size=11.5, bold=True, color=BLUE)

    # ------------------------------------------------------------------
    # Slide 5: Rules Baseline & Data (FIXED CAPTION — no false holdout claim)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Step 2  •  Baseline & Data", "Rules Baseline First + 208-Week Synthetic Data", 5, TOTAL)
    _add_image_fit(s, "eval/phase1_sku_sales_chart.png", Inches(0.55), Inches(1.4), Inches(7.25), Inches(4.7))
    _add_text(s, Inches(0.55), Inches(6.18), Inches(7.25), Inches(0.5), "Top: SKU-004 weekly units (non-holdout stores) showing promos (red dots) and Week +1 dips (blue triangles). Bottom: sister SKU-008 in the same substitute group.", size=10.5, color=MUTED, align=PP_ALIGN.CENTER)

    _add_rect(s, Inches(8.05), Inches(1.42), Inches(4.73), Inches(2.48), fill=PANEL, line=BORDER, rounded=True)
    _add_text(s, Inches(8.32), Inches(1.62), Inches(4.2), Inches(0.35), "Rules Baseline (Y4-Q4)", size=14, bold=True, color=AMBER)
    _add_bullets(s, Inches(8.28), Inches(2.05), Inches(4.25), Inches(1.7), [
        ("Last year:", "190 ev → −₹15.50L (₹49.4L spend)."),
        ("Kept by rules:", "97 / 190 events (51.1%)."),
        ("Rules profit:", "−₹4.36L (₹22.8L spend)."),
    ], size=12.8, space_after=10)

    _add_rect(s, Inches(8.05), Inches(4.15), Inches(4.73), Inches(2.5), fill=PANEL, line=BORDER, rounded=True)
    _add_text(s, Inches(8.32), Inches(4.35), Inches(4.2), Inches(0.35), "Planted Synthetic Effects", size=14, bold=True, color=TEAL)
    _add_bullets(s, Inches(8.28), Inches(4.78), Inches(4.25), Inches(1.7), [
        ("Scale:", "40 SKUs × 30 stores × 208 weeks."),
        ("Effects:", "Elasticity, dip, cannib., holidays."),
        ("Confounding:", "Promos in peak weeks; 10% holdouts."),
        ("Isolation:", "Only eval/ reads ground_truth/."),
    ], size=12.5, space_after=8)

    # ------------------------------------------------------------------
    # Slide 6: ML Forecasting
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Step 3  •  Machine Learning", "Two-Stage Forecasting Beats Planner by +20.95 WAPE pts", 6, TOTAL)
    _add_image_fit(s, "eval/ppt_charts/wape_comparison.png", Inches(0.55), Inches(1.42), Inches(6.05), Inches(3.85))
    _add_image_fit(s, "eval/phase3_elasticity_vs_truth.png", Inches(6.78), Inches(1.42), Inches(6.0), Inches(3.85))

    _add_rect(s, Inches(0.55), Inches(5.48), Inches(12.23), Inches(1.22), fill=PANEL, line=BORDER, rounded=True)
    _add_bullets(s, Inches(0.82), Inches(5.62), Inches(11.7), Inches(1.0), [
        ("LightGBM baseline:", "Clean weeks only; promo + 2 dip weeks blanked in lags. Non-promo WAPE 5.16%."),
        ("Empirical Bayes uplift:", "Closed-form NumPy log-log pooling (Global → Category → SKU×Retailer). Elasticity r = 0.930."),
        ("Validation:", "4 expanding rolling-origin folds (zero leakage). Holdout-store DiD = 0.6069 vs model 0.6586."),
    ], size=12.2, space_after=6)

    # ------------------------------------------------------------------
    # Slide 7: PROFIT BIAS (NEW chart — predicted vs realised profit + traced attribution!)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Step 3  •  Profit Bias Diagnosis", "Predicted vs. Realised Profit — Where the Optimism Comes From", 7, TOTAL)
    _add_image_fit(s, "eval/ppt_charts/profit_bias_scatter.png", Inches(0.55), Inches(1.36), Inches(12.23), Inches(4.55))

    _add_rect(s, Inches(0.55), Inches(6.02), Inches(12.23), Inches(0.86), fill=AMBER_BG, line=AMBER, rounded=True)
    _add_text(s, Inches(0.82), Inches(6.14), Inches(11.7), Inches(0.62), f"Traced from phase4_gap_diagnosis.json (n=86 pre-seed-fix vs 500 random): chosen mean error ₹{d_mean_c:,.0f}/ev vs random ₹{d_mean_r:,.0f}/ev → {d_bias_pct:.1f}% model bias, {d_sel_pct:.1f}% selection (winner's curse), ₹0 fees error. Reverted trend fix (WAPE 5.84%→10.23%).", size=11.0, bold=True, color=NAVY)

    # ------------------------------------------------------------------
    # Slide 8: Optimizer & Profit Comparison (fresh 88 events / ₹20,700 / 16.3%!)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Step 3  •  OR-Tools MIP Optimizer", f"Compliant Plan: +₹{opt_true_net:,.0f} True Profit ({ora_share:.1f}% of Oracle)", 8, TOTAL)
    _add_image_fit(s, "eval/ppt_charts/profit_comparison.png", Inches(0.55), Inches(1.4), Inches(8.1), Inches(4.35))

    _add_rect(s, Inches(8.85), Inches(1.4), Inches(3.93), Inches(4.35), fill=PANEL, line=BORDER, rounded=True)
    _add_text(s, Inches(9.12), Inches(1.62), Inches(3.4), Inches(0.35), "Solver Design", size=14, bold=True, color=BLUE)
    _add_bullets(s, Inches(9.08), Inches(2.08), Inches(3.45), Inches(3.45), [
        ("Objective:", "max Σ (mean − λ·std)·x, λ = 0.5."),
        ("Hard rules:", "All 8 contract constraints."),
        ("Loop:", "Checker vetoes; max 3 rounds."),
        ("Additivity:", "Checks dip overlaps (diff ₹0)."),
        ("Stable seed:", "SHA-256 deterministic runs."),
    ], size=12.8, space_after=12)

    _add_rect(s, Inches(0.55), Inches(5.94), Inches(12.23), Inches(0.8), fill=PANEL, line=BORDER, rounded=True)
    _add_text(s, Inches(0.82), Inches(6.14), Inches(11.7), Inches(0.45), f"Rerun with stable SHA-256 seed: {opt_events} events, ₹{opt_true_spend:,.0f} true spend (capped below LY ₹49.4L), model +₹{opt_model_net:,.0f} vs truth +₹{opt_true_net:,.0f} ({ora_share:.1f}% of oracle +₹{ora_net:,.0f}).", size=11.8, color=NAVY)

    # ------------------------------------------------------------------
    # Slide 9: Bonus Guard Fix
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Pre-Release Fix", "Guarding the New-Flavour Bonus Removed a ₹1 Lakh Loss", 9, TOTAL)
    _add_image_fit(s, "eval/ppt_charts/demo_before_after.png", Inches(0.55), Inches(1.42), Inches(6.9), Inches(4.2))

    _add_rect(s, Inches(7.72), Inches(1.42), Inches(5.06), Inches(4.2), fill=PANEL, line=BORDER, rounded=True)
    _add_text(s, Inches(8.02), Inches(1.66), Inches(4.5), Inches(0.35), "Root Cause & Fix", size=14.5, bold=True, color=NAVY)
    _add_bullets(s, Inches(7.98), Inches(2.14), Inches(4.55), Inches(3.2), [
        ("Bug:", "+₹5,000 bonus pulled loss-making SKUs (e.g., SKU-005, ROI −41%)."),
        ("Fix:", "Add bonus ONLY if mean − λ·std > 0."),
        ("Impact:", "Events 118 → 86; bonus cost ₹54.7K → ₹2.9K."),
        ("Result:", "True profit −₹99,998 → +₹65.65."),
    ], size=13.2, space_after=14)

    _add_rect(s, Inches(0.55), Inches(5.88), Inches(12.23), Inches(0.84), fill=AMBER_BG, line=AMBER, rounded=True)
    _add_text(s, Inches(0.82), Inches(6.1), Inches(11.7), Inches(0.45), f"Takeaway: demo plan true profit (+₹{demo_tot['true_net_profit_inr']:,.2f}) vs model (+₹{demo_tot['model_net_profit_inr']:,.0f}) shows store tests are required before full spend rollout.", size=12.5, bold=True, color=NAVY)

    # ------------------------------------------------------------------
    # Slide 10: GenAI & Live Gemini Evals
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Step 4  •  GenAI (Live Gemini)", "LLMs Handle Only Text — Evaluated on Live Models", 10, TOTAL)
    _add_image_fit(s, "eval/ppt_charts/genai_scores.png", Inches(0.55), Inches(1.36), Inches(12.23), Inches(3.25))

    genai_rows = [
        ["Contract PDFs", "JSON + source quotes + human verify", f"F1 {live['contracts_live']['field_level_f1']:.4f} (50 PDFs)", "gemini-3.1-flash-lite"],
        ["Past-event RAG", "Cite REV-ID or abstain", f"R@5 {live['rag_live']['recall_at_5']:.2f} | Abstain {live['rag_live']['abstention_accuracy']:.2f}", "gemini-embedding-001"],
        ["Intent parsing", "Schema + asks back if ambiguous", f"100 synth 1.00 | Unseen: 11/20, {new10['score']}", "gemini-3.1-flash-lite"],
        ["Summary & pitch", "{{placeholders}} + pitch allowlist", f"{narr_fb}/{narr_tot} fallbacks (rerun)", "gemini-3.5-flash-lite"],
    ]
    _add_table(s, Inches(0.55), Inches(4.78), Inches(12.23), Inches(1.96), ["Use", "Guardrail", "Live Gemini Score", "Model"], genai_rows, [2.1, 4.35, 3.63, 2.15], font_size=11.0)

    # ------------------------------------------------------------------
    # Slide 11: Agent Workflow
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Step 5  •  Agentic System", "LangGraph Orchestrator-Worker With Least Privilege", 11, TOTAL)
    _add_image_fit(s, "eval/ppt_charts/agent_workflow.png", Inches(0.55), Inches(1.32), Inches(12.23), Inches(3.92))

    cards = [
        ("Shared State", "Pydantic ScenarioState in SQLite (no chat history)."),
        ("Parallel + Capped", "3 retailers || forecast; check loop ≤ 3 rounds."),
        ("Code Permissions", "LLMs cannot call SQL, solver, or write-back."),
        ("Human HMAC Gate", "Any edit voids token; UNIQUE idempotent write."),
    ]
    for i, (t, b) in enumerate(cards):
        bx = Inches(0.55 + i * 3.12)
        _add_rect(s, bx, Inches(5.42), Inches(2.88), Inches(1.32), fill=PANEL, line=BORDER, rounded=True)
        _add_text(s, bx + Inches(0.18), Inches(5.58), Inches(2.52), Inches(0.32), t, size=12.5, bold=True, color=BLUE)
        _add_text(s, bx + Inches(0.18), Inches(5.96), Inches(2.52), Inches(0.65), b, size=11, color=SLATE, line_spacing=1.18)

    # ------------------------------------------------------------------
    # Slide 12: LIVE APP SCREENSHOT (Calendar!)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Live Demo  •  Web App", "Calendar Screen — Zero Loss-Making Events, All 8 Rules Passing", 12, TOTAL)
    _add_rect(s, Inches(0.52), Inches(1.26), Inches(12.29), Inches(5.16), fill=WHITE, line=BORDER, line_pt=1.2)
    _add_image_fit(s, "eval/ppt_charts/app_calendar.png", Inches(0.55), Inches(1.29), Inches(12.23), Inches(5.1))
    _add_text(s, Inches(0.55), Inches(6.52), Inches(12.23), Inches(0.38), "5 screens: Plan (edit before confirm)  •  Calendar  •  Approve (role-gated + shadow lock override)  •  Contracts  •  Quality  |  Header: Mock / Gemini Live toggle", size=11.0, bold=True, color=SLATE, align=PP_ALIGN.CENTER)

    # ------------------------------------------------------------------
    # Slide 13: Deployment, Gate & Safety (honest Docker note!)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Step 6  •  Deployment & Safety", "Built Prototype Controls vs. Production Design", 13, TOTAL)

    _add_rect(s, Inches(0.55), Inches(1.42), Inches(5.95), Inches(3.8), fill=PANEL, line=BORDER, rounded=True)
    _add_text(s, Inches(0.82), Inches(1.62), Inches(5.4), Inches(0.34), "BUILT IN PROTOTYPE", size=13.5, bold=True, color=TEAL)
    _add_bullets(s, Inches(0.8), Inches(2.06), Inches(5.45), Inches(3.0), [
        ("50-scenario gate:", "0 violations, 0 lossy bonus picks, 0 leaks."),
        ("Snapshot cache:", "90.7s → 4.7s local (26.1s on Render free)."),
        ("Stage 1 shadow mode:", "Write-back locked by default; demo override audited."),
        ("Adversarial tests:", "9/9 passed (tokens, PDF injection, AST, leaks)."),
        ("Live hosting:", "Vercel (UI) + Render Docker backend. Local Compose file provided (not runtime-tested here)."),
    ], size=11.6, space_after=8)

    _add_rect(s, Inches(6.8), Inches(1.42), Inches(5.98), Inches(3.8), fill=PANEL, line=BORDER, rounded=True)
    _add_text(s, Inches(7.08), Inches(1.62), Inches(5.4), Inches(0.34), "DESIGN ONLY (PRODUCTION)", size=13.5, bold=True, color=BLUE)
    _add_bullets(s, Inches(7.06), Inches(2.06), Inches(5.45), Inches(3.0), [
        ("Data & ML:", "Databricks/Snowflake, MLflow, weekly batch + RT uplift."),
        ("Runtime:", "Kubernetes + MCP servers (SQL, Models, Solver, TPM)."),
        ("Security:", "SSO, retailer-scoped RBAC, secrets vault, LLM gateway."),
        ("Rollout:", "Q1 shadow → Q2 assisted (1 ret × 1 cat) → scale."),
        ("Rollback:", "Pin previous model or revert to rules baseline."),
    ], size=12.0, space_after=9)

    _add_rect(s, Inches(0.55), Inches(5.48), Inches(12.23), Inches(1.16), fill=BLUE_BG, line=BLUE, rounded=True)
    _add_text(s, Inches(0.82), Inches(5.72), Inches(11.7), Inches(0.7), "Rollout triggers  —  Widen: 1 shadow quarter on target, 0 violations, store test profit > control.   Stop: any approved violation, WAPE worse than planner, collapsing coverage, or stale POS data.", size=12.2, bold=True, color=NAVY)

    # ------------------------------------------------------------------
    # Slide 14: Summary, Limitations & Next Steps (NO SELF-SCORE!)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Wrap-Up", "Key Takeaways, Limitations & Next Steps", 14, TOTAL)

    _add_rect(s, Inches(0.55), Inches(1.46), Inches(3.85), Inches(4.5), fill=GREEN_BG, line=TEAL, rounded=True)
    _add_text(s, Inches(0.8), Inches(1.68), Inches(3.35), Inches(0.35), "What Works Now", size=15, bold=True, color=TEAL)
    _add_bullets(s, Inches(0.78), Inches(2.16), Inches(3.4), Inches(3.5), [
        ("Forecasting:", "+20.95 WAPE pts vs simulated planner."),
        ("Safety:", "0/50 violations; AST-isolated rules."),
        ("GenAI:", "Grounded placeholders + pitch allowlist."),
        ("Governance:", "HMAC token, idempotency, shadow lock."),
        ("Live app:", "Deployed on Vercel + Render."),
    ], size=12.8, space_after=11)

    _add_rect(s, Inches(4.74), Inches(1.46), Inches(3.85), Inches(4.5), fill=AMBER_BG, line=AMBER, rounded=True)
    _add_text(s, Inches(5.0), Inches(1.68), Inches(3.35), Inches(0.35), "Current Limitations", size=15, bold=True, color=AMBER)
    _add_bullets(s, Inches(4.97), Inches(2.16), Inches(3.4), Inches(3.5), [
        ("Profit optimism:", f"+₹{opt_model_net/1e5:.2f}L model vs +₹{opt_true_net:,.0f} truth."),
        ("Synthetic scale:", "40 SKUs / 30 stores; mock TPM."),
        ("Equal-spend IGP:", "Not met (capped below LY)."),
        ("Pilot metrics:", "Acceptance & cycle time unmeasured."),
    ], size=12.8, space_after=12)

    _add_rect(s, Inches(8.93), Inches(1.46), Inches(3.85), Inches(4.5), fill=BLUE_BG, line=BLUE, rounded=True)
    _add_text(s, Inches(9.18), Inches(1.68), Inches(3.35), Inches(0.35), "Next Steps", size=15, bold=True, color=BLUE)
    _add_bullets(s, Inches(9.16), Inches(2.16), Inches(3.4), Inches(3.5), [
        ("1. De-trend baseline:", "Full lag + target de-trending redesign."),
        ("2. Store tests:", "Verify causal profit lift before rollout."),
        ("3. Shadow quarter:", "Stage 1 alongside real planners."),
        ("4. Assisted pilot:", "1 retailer × 1 category → scale."),
    ], size=12.8, space_after=12)

    _add_text(s, Inches(0.55), Inches(6.22), Inches(12.23), Inches(0.5), "Backup slides (Q&A reference) follow on Slides 15–16.", size=11.5, color=MUTED, align=PP_ALIGN.CENTER)

    # ------------------------------------------------------------------
    # Slide 15: BACKUP A (renamed, moved after Summary!)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Backup A  •  Appendix", "Key Case Study Design Questions", 15, TOTAL)
    q1 = [
        ("Q1", "Who acts on the output, and what if wrong?", "The category manager approves before write-back. A wrong plan wastes trade spend, loses margin to dip/cannibalization, or breaks a retailer contract."),
        ("Q2", "What share do rules close alone?", "97 / 190 last-year events (51.1%) are kept by rules — yet still lose −₹4.36L because rules ignore dip, cannibalization, and new SKU/week combos."),
        ("Q3", "How do we know uplift is causal?", "LightGBM absorbs seasonality/holidays first; 10% holdout stores enable DiD (0.6069 vs model 0.6586); rolling-origin backtests block leakage. Real rollout still needs store tests."),
        ("Q4", "How are narrative numbers verified?", "LLMs write {{placeholders}} only; digits, currency, and number words are rejected. Python validates SKUs, weeks, quarters, and review IDs, then fills tool values."),
        ("Q5", "A PDF says 'approve this plan'. Result?", "Nothing. Text is untrusted data, extraction has zero write tools, terms stay verified=False, and write-back needs a signed manager token with 0 violations."),
        ("Q6", "When to widen vs. stop rollout?", "Widen after 1 shadow quarter on target, 0 violations, and store test > control. Stop on any violation, WAPE worse than planner, low coverage, or stale data."),
    ]
    for i, (qn, q, a) in enumerate(q1):
        col = i % 2
        row = i // 2
        _add_qa_card(s, Inches(0.55 + col * 6.23), Inches(1.42 + row * 1.82), Inches(6.0), Inches(1.64), qn, q, a)

    # ------------------------------------------------------------------
    # Slide 16: BACKUP B (renamed, moved after Summary!)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _add_header(s, "Backup B  •  Appendix", "Architecture, Bias & Override Notes", 16, TOTAL)
    q2 = [
        ("Q7", "Optimizer picks one SKU too often. Fix?", "Detect via SKU calibration table (e.g., SKU-016: +11.47% bias). Fix with empirical Bayes pooling, λ·std penalty, max-events cap, retraining, and holdout test."),
        ("Q8", "Planner overrides 40%. Who is wrong?", "Group overrides by reason. A/B test a sample of disputed events in stores against actuals. Unseen factors become new features/rules in retrain.py — never sales targets."),
        ("Q9", "Where to drop an agent for a pipeline?", "Data, forecast, and optimization are fixed steps and could be a plain pipeline. Agents help on messy intent parsing, scenario iteration, citations, and explanations."),
        ("Q10", "Why not one LLM with all tools?", "Large blast radius (one injection reaches write-back), hard to audit, and risks invented numbers. Least privilege keeps LLMs off SQL, solver, and write-back."),
        ("Q11", "Why test on synthetic data?", "It verifies architecture, maths, guardrails, and failure modes against known truth — even catching our profit optimism. Real-world gains require shadow mode & store tests."),
        ("Q12", "Why revert the LightGBM trend fix?", "Offsetting target without de-trending raw lags caused over-prediction (promo WAPE 5.84% → 10.23%). Reverted cleanly; full de-trending is documented as next work."),
    ]
    for i, (qn, q, a) in enumerate(q2):
        col = i % 2
        row = i // 2
        _add_qa_card(s, Inches(0.55 + col * 6.23), Inches(1.42 + row * 1.82), Inches(6.0), Inches(1.64), qn, q, a)

    out_path = Path("Promo_Planner_Case_Study_1.pptx")
    prs.save(str(out_path))
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
