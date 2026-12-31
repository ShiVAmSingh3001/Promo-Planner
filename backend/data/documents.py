"""Generate synthetic retailer contract PDFs and post-event review notes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from backend.core.config import RetailerConfig
from backend.core.schemas import ContractTerms


def _build_contract_paragraphs(terms: ContractTerms, style_variant: int) -> List[str]:
    depths_pct = ", ".join(f"{int(round(d * 100))}%" for d in terms.allowed_depths)
    blackouts = ", ".join(f"Week {w}" for w in terms.blackout_weeks_in_quarter) or "None"
    funding_pct = int(round(terms.funding_share * 100))
    margin_pct = f"{terms.margin_floor * 100:.1f}%"

    if style_variant == 0:
        return [
            f"<b>ANNUAL TRADE PROMOTION AGREEMENT — {terms.retailer_name} ({terms.retailer_id})</b>",
            f"Effective Period: {terms.effective_quarter}. This agreement governs all manufacturer-funded promotions executed across {terms.retailer_name} stores.",
            f"<b>1. Quarterly Trade Budget.</b> Total manufacturer trade spend shall not exceed Rs. {int(terms.quarterly_budget_inr):,} per quarter (inclusive of unit funding and fixed display/feature fees).",
            f"<b>2. Slot & Frequency Limits.</b> Maximum of {terms.slot_limit_per_week} promoted SKUs per week across the chain. Each SKU may run at most {terms.max_events_per_sku_quarter} promotional events per quarter, with a minimum gap of {terms.min_gap_weeks} weeks between consecutive promotions on the same SKU.",
            f"<b>3. Funding, Depth & Margin Protection.</b> Manufacturer funds {funding_pct}% of the consumer shelf discount. Approved promotional discount depths are: {depths_pct}. Everyday and promotional retailer gross margin must remain at or above {margin_pct} after funding.",
            f"<b>4. Fixed Promotional Fees & Blackout Weeks.</b> End-cap display fee: Rs. {int(terms.display_fee_inr):,} per event. Circular feature fee: Rs. {int(terms.feature_fee_inr):,} per event. No new promotions may start during blackout weeks: {blackouts}.",
            "<b>5. Approval Requirement.</b> All calendars must be formally signed off by the category manager before upload to the retailer portal.",
        ]
    if style_variant == 1:
        return [
            f"<b>JOINT BUSINESS PLAN & TERMS SHEET — {terms.retailer_name}</b>",
            f"Partner Code: {terms.retailer_id} | Cycle: {terms.effective_quarter}",
            f"Commercial Envelope: For {terms.effective_quarter}, the agreed trade investment cap is INR {int(terms.quarterly_budget_inr):,} across all listed snack SKUs.",
            f"Discount Structure: Permitted price-off bands are strictly {depths_pct}. Supplier co-funding commitment stands at {funding_pct}% of the total discount off regular MRP. Net retailer margin floor is fixed at {margin_pct}.",
            f"Calendar Spacing: Weekly promotional capacity is capped at {terms.slot_limit_per_week} SKUs chain-wide. No single SKU may appear more than {terms.max_events_per_sku_quarter} times in the quarter, and a cool-down of {terms.min_gap_weeks} full weeks applies between events on the same SKU.",
            f"Merchandising Support Charges: Display execution is billed at INR {int(terms.display_fee_inr):,}, while leaflet feature inclusion carries a fee of INR {int(terms.feature_fee_inr):,}. Restricted blackout weeks for this quarter: {blackouts}.",
            "Note: Data in this document is synthetic and generated strictly for prototype evaluation.",
        ]
    return [
        f"<b>RETAILER TRADING SCHEDULE: {terms.retailer_name} (Ref: {terms.retailer_id})</b>",
        f"Applicable Quarter: {terms.effective_quarter}",
        f"Spend Ceiling & Fees: Quarterly funding allowance is capped at Rs. {int(terms.quarterly_budget_inr):,}. Display fee is Rs. {int(terms.display_fee_inr):,} per promoted SKU-week and feature fee is Rs. {int(terms.feature_fee_inr):,} per promoted SKU-week.",
        f"Promotional Guardrails: Up to {terms.slot_limit_per_week} SKUs may be on promotion in any single week. Individual SKUs are limited to {terms.max_events_per_sku_quarter} events per quarter with at least {terms.min_gap_weeks} weeks separation.",
        f"Pricing Terms: Allowed discount depths are {depths_pct}. The supplier agrees to reimburse {funding_pct}% of the shelf discount value, guaranteeing a minimum retailer margin of {margin_pct}. Blackout weeks observed: {blackouts}.",
        "Sign-off: Written approval by an authorized category manager is mandatory prior to activation.",
    ]


def generate_contract_pdfs(
    retailers: List[RetailerConfig],
    contracts_dir: str | Path,
    ground_truth_contracts_dir: str | Path,
    effective_quarter: str = "Q1-2027",
) -> List[Path]:
    """Create one synthetic agreement PDF per retailer and store matching JSON in ground_truth."""
    pdf_dir = Path(contracts_dir)
    gt_dir = Path(ground_truth_contracts_dir)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    body_style = ParagraphStyle(
        "ContractBody",
        parent=styles["Normal"],
        fontSize=10.5,
        leading=15,
        spaceAfter=10,
    )

    created: List[Path] = []
    for idx, ret in enumerate(retailers):
        pdf_path = pdf_dir / f"{ret.id}_agreement.pdf"
        terms = ContractTerms(
            retailer_id=ret.id,
            retailer_name=ret.name,
            effective_quarter=effective_quarter,
            quarterly_budget_inr=ret.quarterly_budget_inr,
            slot_limit_per_week=ret.slot_limit_per_week,
            margin_floor=ret.margin_floor,
            funding_share=ret.funding_share,
            allowed_depths=ret.allowed_depths,
            display_fee_inr=ret.display_fee_inr,
            feature_fee_inr=ret.feature_fee_inr,
            blackout_weeks_in_quarter=ret.blackout_weeks_in_quarter,
            max_events_per_sku_quarter=ret.max_events_per_sku_quarter,
            min_gap_weeks=ret.min_gap_weeks,
            verified=False,
            source_file=pdf_path.name,
        )

        doc = SimpleDocTemplate(
            str(pdf_path),
            pagesize=A4,
            leftMargin=50,
            rightMargin=50,
            topMargin=50,
            bottomMargin=50,
        )
        story = []
        for p in _build_contract_paragraphs(terms, idx % 3):
            story.append(Paragraph(p, body_style))
            story.append(Spacer(1, 4))
        doc.build(story)

        gt_path = gt_dir / f"{ret.id}_agreement.json"
        gt_path.write_text(
            json.dumps(terms.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        created.append(pdf_path)

    return created


def generate_review_notes(
    events_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    products_df: pd.DataFrame,
    reviews_dir: str | Path,
    n_docs: int,
    seed: int,
) -> List[Path]:
    """Generate markdown post-event review notes grounded in observable POS outcomes."""
    out_dir = Path(reviews_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 101)

    if events_df.empty:
        return []

    # Aggregate non-promo sales per (retailer, sku, week) using observable flags only
    sku_week = (
        sales_df.groupby(["retailer", "sku", "week"], as_index=False)
        .agg(total_units=("units", "sum"), max_depth=("depth", "max"))
    )
    normal_avg = (
        sku_week[sku_week["max_depth"] == 0]
        .groupby(["retailer", "sku"])["total_units"]
        .mean()
        .to_dict()
    )
    lookup_units = sku_week.set_index(["retailer", "sku", "week"])["total_units"].to_dict()
    sub_groups = products_df.set_index("sku")["substitute_group"].to_dict()
    sku_names = products_df.set_index("sku")["name"].to_dict()
    group_members: Dict[str, List[str]] = {}
    for sku, grp in sub_groups.items():
        group_members.setdefault(grp, []).append(sku)

    max_week = int(sku_week["week"].max())
    eligible = events_df[events_df["week"] <= max_week - 2].copy()
    if eligible.empty:
        eligible = events_df.copy()

    count = min(n_docs, len(eligible))
    chosen_idx = rng.choice(eligible.index.to_numpy(), size=count, replace=False)
    chosen = eligible.loc[chosen_idx].sort_values("week")

    created: List[Path] = []
    for doc_num, (_, ev) in enumerate(chosen.iterrows(), start=1):
        rev_id = f"REV-{doc_num:03d}"
        ret = ev["retailer"]
        sku = ev["sku"]
        wk = int(ev["week"])
        base_obs = float(normal_avg.get((ret, sku), 1.0))
        wk_units = float(lookup_units.get((ret, sku, wk), ev["promo_units_total"]))
        wk_plus1 = float(lookup_units.get((ret, sku, wk + 1), base_obs))
        wk_plus2 = float(lookup_units.get((ret, sku, wk + 2), base_obs))
        lift_pct = (wk_units - base_obs) / max(base_obs, 1.0) * 100.0
        dip1_pct = (wk_plus1 - base_obs) / max(base_obs, 1.0) * 100.0
        dip2_pct = (wk_plus2 - base_obs) / max(base_obs, 1.0) * 100.0

        sisters = [s for s in group_members.get(sub_groups.get(sku, ""), []) if s != sku]
        sister_note = "No close substitute SKUs tracked."
        if sisters:
            sis = sisters[0]
            sis_base = float(normal_avg.get((ret, sis), 1.0))
            sis_wk = float(lookup_units.get((ret, sis, wk), sis_base))
            sis_chg = (sis_wk - sis_base) / max(sis_base, 1.0) * 100.0
            sister_note = (
                f"Sister SKU {sis} ({sku_names.get(sis, sis)}) moved "
                f"{sis_chg:+.1f}% vs its typical non-promo week during week {wk}."
            )

        support_parts = []
        if int(ev["display"]) == 1:
            support_parts.append("end-cap display")
        if int(ev["feature"]) == 1:
            support_parts.append("circular feature")
        support_txt = " + ".join(support_parts) if support_parts else "price-only (no display/feature)"

        planner_comment = (
            "Strong pantry-loading dip noted the following week; space out repeat events."
            if dip1_pct < -8.0
            else "Follow-on week demand held reasonably steady after the promotion."
        )
        if ev["depth"] >= 0.25:
            planner_comment += " Deep discount compressed unit margin; review whether shallower depth works better."

        md = "\n".join(
            [
                f"# Post-Event Review {rev_id}: {sku} at {ret} (Week {wk})",
                "",
                f"- **Review ID:** {rev_id}",
                f"- **Event ID:** {ev['event_id']}",
                f"- **SKU:** {sku} ({sku_names.get(sku, sku)})",
                f"- **Retailer:** {ret}",
                f"- **Week:** {wk} (Quarter {ev['quarter_num']}, Year {ev['year_num']}, Start {ev['week_start']})",
                f"- **Mechanic & Depth:** {ev['mechanic']} at {int(round(ev['depth'] * 100))}% off",
                f"- **Support:** {support_txt}",
                "",
                "## Observed Performance vs Typical Non-Promo Week",
                f"- Promo week volume changed by **{lift_pct:+.1f}%** ({int(wk_units):,} units observed vs ~{int(round(base_obs)):,} typical weekly units).",
                f"- Post-promo week +1 moved **{dip1_pct:+.1f}%**; week +2 moved **{dip2_pct:+.1f}%**.",
                f"- **Cannibalization check:** {sister_note}",
                "",
                "## Planner Notes",
                f"{planner_comment}",
                "",
            ]
        )
        path = out_dir / f"{rev_id}.md"
        path.write_text(md, encoding="utf-8")
        created.append(path)

    return created
