"""GenAI Eval 3: Exact-match evaluation on 100 planner intents.

Includes varied wording across retailers, budget changes, priority categories,
weeks to avoid, depth caps, excluded SKUs, and ambiguous clarification cases.
Note: in mock mode this scores the deterministic parser; pass --provider gemini
to evaluate the live LLM.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List, Tuple

from backend.llm.client import LLMClient, get_llm_settings
from backend.llm.intent import ScenarioSpec, parse_intent


def _build_100_intents() -> List[Tuple[str, ScenarioSpec]]:
    cases: List[Tuple[str, ScenarioSpec]] = []

    retailer_phrases = [
        ("FreshMart", ["RET-A"]),
        ("RET-A", ["RET-A"]),
        ("ValueBazaar", ["RET-B"]),
        ("CityFresh", ["RET-C"]),
        ("RET-A and RET-B", ["RET-A", "RET-B"]),
        ("FreshMart and CityFresh", ["RET-A", "RET-C"]),
        ("ValueBazaar and CityFresh", ["RET-B", "RET-C"]),
        ("all retailers", ["RET-A", "RET-B", "RET-C"]),
    ]
    budget_phrases = [
        ("hold budget", 0.0),
        ("keep budget flat", 0.0),
        ("cut budget by 10%", -10.0),
        ("reduce spend 15%", -15.0),
        ("trim budget by 8%", -8.0),
        ("lower budget by 20%", -20.0),
        ("increase budget by 12%", 12.0),
        ("raise budget 5%", 5.0),
        ("boost budget by 10%", 10.0),
        ("grow spend by 15%", 15.0),
        ("cut budget 5%", -5.0),
        ("increase spend by 20%", 20.0),
    ]
    categories = ["chips", "namkeen", "biscuits", "extruded"]
    week_sets = [
        ("", []),
        ("avoid week 2", [2]),
        ("avoid weeks 3 and 7", [3, 7]),
        ("skip weeks 4, 8", [4, 8]),
    ]
    depth_sets = [
        ("", None),
        ("cap depth at 20%", 0.20),
        ("max discount 15%", 0.15),
    ]

    # Build 90 concrete varied intents
    idx = 0
    for r_txt, r_exp in retailer_phrases:
        for b_txt, b_exp in budget_phrases:
            cat = categories[idx % len(categories)]
            w_txt, w_exp = week_sets[idx % len(week_sets)]
            d_txt, d_exp = depth_sets[idx % len(depth_sets)]
            excl_sku = f"SKU-{(idx % 35) + 1:03d}" if idx % 3 == 0 else None
            parts = [f"For {r_txt}, {b_txt}, push {cat}"]
            if w_txt:
                parts.append(w_txt)
            if d_txt:
                parts.append(d_txt)
            if excl_sku:
                parts.append(f"exclude {excl_sku}")
            prompt = ", ".join(parts)
            spec = ScenarioSpec(
                retailers=r_exp,
                quarter="Y4-Q4",
                budget_change_pct=b_exp,
                priority_categories=[cat],
                weeks_to_avoid=w_exp,
                depth_cap=d_exp,
                excluded_skus=[excl_sku] if excl_sku else [],
                needs_clarification=False,
            )
            cases.append((prompt, spec))
            idx += 1
            if len(cases) >= 90:
                break
        if len(cases) >= 90:
            break

    # 10 ambiguous intents that must ask for clarification
    ambiguous = [
        "improve profits somehow",
        "make it good",
        "fix it",
        "do better next time",
        "surprise me",
        "help me out",
        "optimize somehow",
        "something nice",
        "better plan please",
        "you decide everything",
    ]
    for q in ambiguous:
        cases.append((q, ScenarioSpec(needs_clarification=True)))

    return cases[:100]


def _specs_exact_match(pred: ScenarioSpec, truth: ScenarioSpec) -> bool:
    if truth.needs_clarification:
        return pred.needs_clarification is True
    return (
        pred.needs_clarification is False
        and pred.retailers == truth.retailers
        and pred.quarter == truth.quarter
        and abs(pred.budget_change_pct - truth.budget_change_pct) < 1e-6
        and pred.priority_categories == truth.priority_categories
        and pred.weeks_to_avoid == truth.weeks_to_avoid
        and pred.depth_cap == truth.depth_cap
        and pred.excluded_skus == truth.excluded_skus
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="mock", choices=["mock", "gemini"])
    args = parser.parse_args()

    client = LLMClient(get_llm_settings(provider_override=args.provider))
    cases = _build_100_intents()

    exact = 0
    mismatches: List[Dict[str, str]] = []
    for text, truth in cases:
        pred = parse_intent(text, llm_client=client)
        if _specs_exact_match(pred, truth):
            exact += 1
        elif len(mismatches) < 5:
            mismatches.append(
                {
                    "text": text,
                    "pred": json.dumps(pred.model_dump(exclude={"clarification_question"})),
                    "truth": json.dumps(truth.model_dump(exclude={"clarification_question"})),
                }
            )

    report = {
        "provider": args.provider,
        "n_intents": len(cases),
        "exact_match": exact,
        "exact_match_rate": round(exact / len(cases), 4),
        "sample_mismatches": mismatches,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
