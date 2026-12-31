"""GenAI Eval 1: Contract extraction field-level F1 on 50 generated contracts.

Generates 50 contracts with varied wording & known ground-truth JSON strictly
under eval/genai/, runs extraction, and reports exact field-level F1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from backend.core.config import RetailerConfig
from backend.core.schemas import ContractTerms
from backend.data.documents import generate_contract_pdfs
from backend.llm.client import LLMClient, get_llm_settings
from backend.llm.contracts import extract_contract_from_pdf


FIELDS = [
    "retailer_id",
    "retailer_name",
    "effective_quarter",
    "quarterly_budget_inr",
    "slot_limit_per_week",
    "margin_floor",
    "funding_share",
    "allowed_depths",
    "display_fee_inr",
    "feature_fee_inr",
    "blackout_weeks_in_quarter",
    "max_events_per_sku_quarter",
    "min_gap_weeks",
]


def _values_match(field: str, pred, truth) -> bool:
    if field in ("quarterly_budget_inr", "margin_floor", "funding_share", "display_fee_inr", "feature_fee_inr"):
        try:
            return abs(float(pred) - float(truth)) <= 1e-4
        except (TypeError, ValueError):
            return False
    if field in ("slot_limit_per_week", "max_events_per_sku_quarter", "min_gap_weeks"):
        try:
            return int(pred) == int(truth)
        except (TypeError, ValueError):
            return False
    if field == "allowed_depths":
        try:
            return sorted(round(float(x), 4) for x in pred) == sorted(round(float(x), 4) for x in truth)
        except (TypeError, ValueError):
            return False
    if field == "blackout_weeks_in_quarter":
        try:
            return sorted(int(x) for x in pred) == sorted(int(x) for x in truth)
        except (TypeError, ValueError):
            return False
    return str(pred).strip().lower() == str(truth).strip().lower()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="mock", choices=["mock", "gemini"])
    parser.add_argument("--n", type=int, default=50)
    args = parser.parse_args()

    rng = np.random.default_rng(101)
    work = Path("eval/genai/contracts_50")
    pdf_dir = work / "pdfs"
    gt_dir = work / "truth"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    names = ["FreshMart", "ValueBazaar", "CityFresh", "MetroGrocer", "QuickBasket", "DailyNeeds"]
    depth_sets = [[0.10, 0.15, 0.20], [0.10, 0.20, 0.25], [0.15, 0.20, 0.25, 0.30], [0.05, 0.10, 0.15]]
    blackout_sets = [[1], [13], [1, 13], [1, 7], []]

    retailers: List[RetailerConfig] = []
    for i in range(args.n):
        retailers.append(
            RetailerConfig(
                id=f"RET-{i+1:02d}",
                name=names[i % len(names)],
                tier="supermarket",
                funding_share=float(rng.choice([0.50, 0.60, 0.65, 0.70, 0.75, 0.80])),
                margin_floor=float(rng.choice([0.14, 0.16, 0.18, 0.20, 0.22])),
                quarterly_budget_inr=float(rng.choice([600000, 850000, 1100000, 1500000, 2000000])),
                slot_limit_per_week=int(rng.choice([3, 4, 5, 6, 8])),
                max_events_per_sku_quarter=int(rng.choice([1, 2, 3])),
                min_gap_weeks=int(rng.choice([2, 3, 4])),
                allowed_depths=depth_sets[i % len(depth_sets)],
                display_fee_inr=float(rng.choice([2500, 3000, 3500, 4500, 5000])),
                feature_fee_inr=float(rng.choice([1500, 2000, 2500, 3000])),
                blackout_weeks_in_quarter=blackout_sets[i % len(blackout_sets)],
            )
        )

    pdfs = generate_contract_pdfs(retailers, pdf_dir, gt_dir, effective_quarter="Q1-2027")
    client = LLMClient(get_llm_settings(provider_override=args.provider))

    per_field_hits: Dict[str, int] = {f: 0 for f in FIELDS}
    tp = 0
    total = 0

    for pdf_path in pdfs:
        gt_path = gt_dir / f"{pdf_path.stem}.json"
        truth = json.loads(gt_path.read_text(encoding="utf-8"))
        ext = extract_contract_from_pdf(pdf_path, llm_client=client)
        pred_dict = ext.to_contract_terms(verified=False).model_dump()
        for f in FIELDS:
            total += 1
            if _values_match(f, pred_dict[f], truth[f]):
                tp += 1
                per_field_hits[f] += 1

    # On fixed schema extraction (1 prediction per field), micro P = R = F1 = tp / total
    f1 = tp / total if total else 0.0
    report = {
        "provider": args.provider,
        "n_contracts": len(pdfs),
        "n_fields_total": total,
        "field_level_f1": round(f1, 4),
        "per_field_accuracy": {f: round(per_field_hits[f] / len(pdfs), 4) for f in FIELDS},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
