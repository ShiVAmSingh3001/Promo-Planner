"""Grounded narrative & separate retailer pitch generator (SPEC section 10).

Strict rules:
1. LLM writes prose containing ONLY {{placeholder_key}} tokens for numbers.
   Code fills the numbers after strict validation.
2. SKU codes, weeks, quarters, and review IDs are allowed ONLY if they match
   this plan's facts or the retrieved reviews.
3. All other digits, currencies, percentages, and quantity words must come from
   placeholders ("one" as ordinary English is allowed).
4. RetailerPitchPayload is a strict ALLOWLIST Pydantic schema containing ONLY:
   sku, week, mechanic, depth, shelf_price, forecast_units, funding_per_unit.
   Manufacturer cost, wholesale price, unit margin, net profit, IGP, and internal
   ROI are NEVER passed to or allowed in the retailer pitch.
5. On validator failure: retry once, then fall back to a deterministic template.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, ConfigDict

from backend.llm.client import LLMClient


# Words banned outside placeholders ("one" is intentionally ALLOWED as ordinary English)
BANNED_NUMBER_WORDS: Set[str] = {
    "zero", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty",
    "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million",
    "billion", "lakh", "lakhs", "crore", "crores", "dozen", "double", "triple",
    "quadruple", "half", "percent", "percentage", "rupees", "inr",
}


class PlannerEventFact(BaseModel):
    event_id: str
    retailer: str
    sku: str
    week_in_quarter: int
    mechanic: str
    depth: float
    trade_spend_inr: float
    net_profit_inr: float
    roi: Optional[float] = None
    forecast_units: float
    p10_units: float
    p90_units: float


class PlannerSummaryPayload(BaseModel):
    retailer: str
    quarter: str
    n_events: int
    budget_inr: float
    total_trade_spend_inr: float
    total_igp_inr: float
    total_promo_cost_inr: float
    total_net_profit_inr: float
    open_violations: int
    top_events: List[PlannerEventFact]
    cited_review_ids: List[str] = []


class RetailerPitchEvent(BaseModel):
    """STRICT ALLOWLIST for retailer-facing pitch — zero internal cost/margin fields."""

    model_config = ConfigDict(extra="forbid")

    sku: str
    week: int
    mechanic: str
    depth: float
    shelf_price: float
    forecast_units: float
    funding_per_unit: float


class RetailerPitchPayload(BaseModel):
    """STRICT ALLOWLIST payload sent to the retailer pitch generator."""

    model_config = ConfigDict(extra="forbid")

    retailer: str
    quarter: str
    events: List[RetailerPitchEvent]


class NarrativeResult(BaseModel):
    text: str
    raw_template: str
    used_fallback: bool
    validation_errors: List[str]
    grounded_100pct: bool


def validate_narrative_draft(
    draft: str,
    placeholders: Dict[str, str],
    allowed_skus: Set[str],
    allowed_weeks: Set[int],
    allowed_quarters: Set[str],
    allowed_reviews: Set[str],
    allowed_retailers: Set[str],
) -> List[str]:
    """Validate a placeholder draft BEFORE filling numbers."""
    errors: List[str] = []

    # 1. Check all {{...}} keys exist
    keys = re.findall(r"\{\{([^{}]+)\}\}", draft)
    for k in keys:
        ks = k.strip()
        if ks not in placeholders:
            errors.append(f"Unknown placeholder '{{{{{ks}}}}}'")

    # Check stray unclosed braces
    stripped = re.sub(r"\{\{[^{}]+\}\}", " ", draft)
    if "{" in stripped or "}" in stripped:
        errors.append("Malformed brace in draft")

    # 2. Verify SKU codes match plan/retrieved facts
    for sku in re.findall(r"\bSKU-\d+\b", stripped):
        if sku not in allowed_skus:
            errors.append(f"SKU '{sku}' not in plan facts or retrieved reviews")
    stripped = re.sub(r"\bSKU-\d+\b", " ", stripped)

    # 3. Verify review IDs match retrieved reviews
    for rev in re.findall(r"\bREV-\d+\b", stripped):
        if rev not in allowed_reviews:
            errors.append(f"Review ID '{rev}' not in retrieved reviews")
    stripped = re.sub(r"\bREV-\d+\b", " ", stripped)

    # 4. Verify quarter tags match this plan's quarter
    for qtag in re.findall(r"\b(?:Y\d+-Q[1-4]|Q[1-4]-20\d{2}|Q[1-4])\b", stripped):
        if qtag not in allowed_quarters:
            errors.append(f"Quarter '{qtag}' not in plan facts")
    stripped = re.sub(r"\b(?:Y\d+-Q[1-4]|Q[1-4]-20\d{2}|Q[1-4])\b", " ", stripped)

    # 5. Verify week references match this plan's weeks
    for m in re.finditer(r"\b[Ww]eek\s+(\d+)\b", stripped):
        wk_num = int(m.group(1))
        if wk_num not in allowed_weeks:
            errors.append(f"Week {wk_num} not in plan facts")
    stripped = re.sub(r"\b[Ww]eek\s+\d+\b", " ", stripped)

    # Remove verified retailer IDs
    for ret in allowed_retailers:
        stripped = re.sub(rf"\b{re.escape(ret)}\b", " ", stripped)

    # 6. Reject any remaining digits or currency/percent symbols (never match plain punctuation)
    if re.search(r"[\d%₹]", stripped) or re.search(r"\bRs\.", stripped, flags=re.IGNORECASE):
        bad = re.findall(r"(?:Rs\.?\s*\d[\d.,]*|\d[\d.,]*|%|₹)", stripped)
        errors.append(f"Literal number/symbol outside placeholder: {bad[:8]}")

    # 7. Reject banned quantity/number words ("one" allowed as ordinary English)
    words = re.findall(r"[a-z]+", stripped.lower())
    bad_words = sorted({w for w in words if w in BANNED_NUMBER_WORDS})
    if bad_words:
        errors.append(f"Number/quantity word outside placeholder: {bad_words}")

    return errors


def _fill_placeholders(draft: str, placeholders: Dict[str, str]) -> str:
    return re.sub(r"\{\{([^{}]+)\}\}", lambda m: placeholders[m.group(1).strip()], draft)


def _fmt_inr(val: float) -> str:
    return f"₹{val:,.0f}"


def _build_planner_placeholders(payload: PlannerSummaryPayload) -> Tuple[Dict[str, str], Set[str], Set[int], Set[str], Set[str]]:
    ph: Dict[str, str] = {
        "plan.n_events": str(payload.n_events),
        "plan.budget": _fmt_inr(payload.budget_inr),
        "plan.trade_spend": _fmt_inr(payload.total_trade_spend_inr),
        "plan.igp": _fmt_inr(payload.total_igp_inr),
        "plan.promo_cost": _fmt_inr(payload.total_promo_cost_inr),
        "plan.net_profit": _fmt_inr(payload.total_net_profit_inr),
        "plan.open_violations": str(payload.open_violations),
    }
    skus: Set[str] = set()
    weeks: Set[int] = set()
    for i, ev in enumerate(payload.top_events, start=1):
        ph[f"evt_{i}.sku"] = ev.sku
        ph[f"evt_{i}.week"] = f"Week {ev.week_in_quarter}"
        ph[f"evt_{i}.depth"] = f"{int(round(ev.depth * 100))}%"
        ph[f"evt_{i}.net_profit"] = _fmt_inr(ev.net_profit_inr)
        ph[f"evt_{i}.spend"] = _fmt_inr(ev.trade_spend_inr)
        ph[f"evt_{i}.units"] = f"{int(round(ev.forecast_units)):,}"
        ph[f"evt_{i}.p10_p90"] = f"{int(round(ev.p10_units)):,}–{int(round(ev.p90_units)):,}"
        ph[f"evt_{i}.roi"] = f"{ev.roi * 100:.1f}%" if ev.roi is not None else "N/A"
        skus.add(ev.sku)
        weeks.add(ev.week_in_quarter)

    quarters = {payload.quarter}
    # Allow short quarter suffix like Q4 if quarter is Y4-Q4
    m = re.search(r"Q[1-4]", payload.quarter)
    if m:
        quarters.add(m.group(0))
    return ph, skus, weeks, quarters, set(payload.cited_review_ids)


def _planner_template(payload: PlannerSummaryPayload, ph: Dict[str, str]) -> str:
    parts = [
        f"Plan for {payload.retailer} ({payload.quarter}) proposes {{{{plan.n_events}}}} events with "
        f"trade spend of {{{{plan.trade_spend}}}} against a budget of {{{{plan.budget}}}}.",
        "Expected incremental gross profit is {{plan.igp}}, promo cost is {{plan.promo_cost}}, "
        "and net profit is {{plan.net_profit}}, with {{plan.open_violations}} open constraint violations.",
    ]
    if payload.top_events:
        ev1 = payload.top_events[0]
        parts.append(
            f"One standout event is {ev1.sku} in Week {ev1.week_in_quarter} at {{{{evt_1.depth}}}} off, "
            f"forecast at {{{{evt_1.units}}}} units (range {{{{evt_1.p10_p90}}}}), net profit {{{{evt_1.net_profit}}}} and ROI {{{{evt_1.roi}}}}."
        )
    if payload.cited_review_ids:
        parts.append(f"Relevant prior review noted: [{payload.cited_review_ids[0]}].")
    return " ".join(parts)


def generate_planner_summary(
    payload: PlannerSummaryPayload,
    llm_client: Optional[LLMClient] = None,
) -> NarrativeResult:
    """Generate planner-facing summary with strict placeholder groundedness."""
    client = llm_client or LLMClient()
    ph, skus, weeks, quarters, reviews = _build_planner_placeholders(payload)
    allowed_ret = {payload.retailer}
    template = _planner_template(payload, ph)

    sys_inst = (
        "Write a concise planner-facing paragraph (3 to 5 sentences, no numbered bullets) for a trade promotion calendar. "
        "NEVER write any literal numbers, digits, percentages, currency symbols, or number words "
        "(such as two, three, four, five, ten, ninety; 'one' as ordinary English is fine). "
        "Use ONLY the provided {{placeholder}} keys with exact double braces. "
        "IMPORTANT: (1) NEVER write 'P10-P90' — say 'forecast range {{evt_1.p10_p90}}'. "
        "(2) NEVER write 'Event One', 'Event Two', 'Event Three', etc. — refer to events directly by {{evt_1.sku}}, {{evt_2.sku}}, etc. "
        "(3) {{evt_i.week}} ALREADY expands to 'Week N', so write 'in {{evt_1.week}}' (NEVER 'week {{evt_1.week}}'). "
        f"Allowed placeholder keys: {sorted(ph.keys())}. "
        f"Allowed SKU codes: {sorted(skus)}. Allowed weeks: {sorted(weeks)}. "
        f"Allowed quarters: {sorted(quarters)}. Allowed review IDs: {sorted(reviews)}."
    )
    prompt = f"Facts keys: {sorted(ph.keys())}\nRetailer: {payload.retailer}\nQuarter: {payload.quarter}"

    errors: List[str] = []
    for attempt in range(2):
        p_text = prompt if attempt == 0 else f"{prompt}\nFix previous errors: {errors}"
        resp = client.generate_text(
            prompt=p_text,
            task="planner_narrative",
            tier="main",
            system_instruction=sys_inst,
            mock_fn=lambda: template,
        )
        draft = resp.text.strip()
        errors = validate_narrative_draft(draft, ph, skus, weeks, quarters, reviews, allowed_ret)
        if not errors:
            return NarrativeResult(
                text=_fill_placeholders(draft, ph),
                raw_template=draft,
                used_fallback=False,
                validation_errors=[],
                grounded_100pct=True,
            )

    # Deterministic template fallback after 1 failed retry
    fb_errors = validate_narrative_draft(template, ph, skus, weeks, quarters, reviews, allowed_ret)
    return NarrativeResult(
        text=_fill_placeholders(template, ph),
        raw_template=template,
        used_fallback=True,
        validation_errors=errors + fb_errors,
        grounded_100pct=(len(fb_errors) == 0),
    )


def _build_pitch_placeholders(payload: RetailerPitchPayload) -> Tuple[Dict[str, str], Set[str], Set[int], Set[str]]:
    ph: Dict[str, str] = {"pitch.n_events": str(len(payload.events))}
    skus: Set[str] = set()
    weeks: Set[int] = set()
    for i, ev in enumerate(payload.events, start=1):
        ph[f"p_{i}.sku"] = ev.sku
        ph[f"p_{i}.week"] = f"Week {ev.week}"
        ph[f"p_{i}.depth"] = f"{int(round(ev.depth * 100))}%"
        ph[f"p_{i}.shelf_price"] = f"₹{ev.shelf_price:.2f}"
        ph[f"p_{i}.forecast_units"] = f"{int(round(ev.forecast_units)):,}"
        ph[f"p_{i}.funding_per_unit"] = f"₹{ev.funding_per_unit:.2f}"
        ph[f"p_{i}.mechanic"] = ev.mechanic
        skus.add(ev.sku)
        weeks.add(ev.week)
    quarters = {payload.quarter}
    m = re.search(r"Q[1-4]", payload.quarter)
    if m:
        quarters.add(m.group(0))
    return ph, skus, weeks, quarters


def _pitch_template(payload: RetailerPitchPayload) -> str:
    lines = [
        f"Proposed promotional calendar for {payload.retailer} ({payload.quarter}) includes {{{{pitch.n_events}}}} consumer-facing events."
    ]
    for i, ev in enumerate(payload.events[:5], start=1):
        lines.append(
            f"{ev.sku} in Week {ev.week}: {{{{p_{i}.mechanic}}}} at {{{{p_{i}.depth}}}} off "
            f"(promo shelf price {{{{p_{i}.shelf_price}}}}, supplier funding {{{{p_{i}.funding_per_unit}}}} per unit, "
            f"projected volume {{{{p_{i}.forecast_units}}}} units)."
        )
    return " ".join(lines)


def generate_retailer_pitch(
    payload: RetailerPitchPayload,
    llm_client: Optional[LLMClient] = None,
) -> NarrativeResult:
    """Generate retailer-facing pitch from the STRICT allowlist payload only."""
    # Validate strictly via Pydantic allowlist (extra fields forbidden)
    safe_payload = RetailerPitchPayload.model_validate(payload.model_dump())
    client = llm_client or LLMClient()
    ph, skus, weeks, quarters = _build_pitch_placeholders(safe_payload)
    allowed_ret = {safe_payload.retailer}
    template = _pitch_template(safe_payload)

    # Prompt receives ONLY allowlisted fields (never cost, wholesale, margin, profit, ROI)
    safe_json = json.dumps(safe_payload.model_dump(), indent=2)
    sys_inst = (
        "Write a concise retailer-facing pitch paragraph (no numbered bullets) summarizing the proposed promotions. "
        "NEVER mention internal cost, margin, wholesale price, or ROI. "
        "NEVER write any literal numbers, digits, percentages, currency symbols, or number words "
        "(such as two, three, four, five; 'one' as ordinary English is fine). "
        "Use ONLY the provided {{placeholder}} keys with exact double braces. "
        "IMPORTANT: (1) NEVER write 'Event One', 'Event Two', 'Event Three', etc. — refer to items directly by {{p_1.sku}}, {{p_2.sku}}, etc. "
        "(2) {{p_i.week}} ALREADY expands to 'Week N', so write 'in {{p_1.week}}' (NEVER 'week {{p_1.week}}'). "
        f"Allowed keys: {sorted(ph.keys())}."
    )
    prompt = f"Allowed pitch keys: {sorted(ph.keys())}\nAllowlisted schedule metadata:\n{safe_json}"

    errors: List[str] = []
    for attempt in range(2):
        p_text = prompt if attempt == 0 else f"{prompt}\nFix previous errors: {errors}"
        resp = client.generate_text(
            prompt=p_text,
            task="retailer_pitch",
            tier="main",
            system_instruction=sys_inst,
            mock_fn=lambda: template,
        )
        draft = resp.text.strip()
        errors = validate_narrative_draft(draft, ph, skus, weeks, quarters, set(), allowed_ret)
        if not errors:
            return NarrativeResult(
                text=_fill_placeholders(draft, ph),
                raw_template=draft,
                used_fallback=False,
                validation_errors=[],
                grounded_100pct=True,
            )

    fb_errors = validate_narrative_draft(template, ph, skus, weeks, quarters, set(), allowed_ret)
    return NarrativeResult(
        text=_fill_placeholders(template, ph),
        raw_template=template,
        used_fallback=True,
        validation_errors=errors + fb_errors,
        grounded_100pct=(len(fb_errors) == 0),
    )
