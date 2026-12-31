"""GenAI Eval 2: RAG Recall@5, citation accuracy, and abstention on 30 labelled questions.

Builds questions directly from the generated data/reviews/REV-*.md files plus
5 negative (unanswerable) questions to verify "no evidence found".
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List, Tuple

from backend.llm.client import LLMClient, get_llm_settings
from backend.llm.rag import ReviewRAGIndex


def _build_questions(reviews_dir: Path) -> Tuple[List[Tuple[str, str]], List[str]]:
    answerable: List[Tuple[str, str]] = []
    docs = sorted(reviews_dir.glob("REV-*.md"))
    for path in docs:
        txt = path.read_text(encoding="utf-8")
        doc_id = path.stem
        m_sku = re.search(r"\*\*SKU:\*\*\s*(SKU-\d+)", txt)
        m_ret = re.search(r"\*\*Retailer:\*\*\s*(RET-[A-Z])", txt)
        m_wk = re.search(r"\*\*Week:\*\*\s*(\d+)", txt)
        m_ev = re.search(r"\*\*Event ID:\*\*\s*(EVT-\d+)", txt)
        if m_sku and m_ret and m_wk:
            answerable.append(
                (f"What happened when {m_sku.group(1)} promoted at {m_ret.group(1)} in week {m_wk.group(1)}?", doc_id)
            )
        if len(answerable) < 25 and m_ev:
            answerable.append(
                (f"Summarize the post-promo dip and cannibalization notes for event {m_ev.group(1)}.", doc_id)
            )

    answerable = answerable[:25]
    unanswerable = [
        "What happened when SKU-999 promoted at RET-A?",
        "Summarize the review for event EVT-99999.",
        "What was the competitor cryptocurrency promotion in week 5?",
        "Did SKU-888 receive a TV commercial in Mumbai?",
        "What happened to SKU-777 after a 40% discount?",
    ]
    return answerable, unanswerable


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="mock", choices=["mock", "gemini"])
    args = parser.parse_args()

    reviews_dir = Path("data/reviews")
    answerable, unanswerable = _build_questions(reviews_dir)
    client = LLMClient(get_llm_settings(provider_override=args.provider))
    rag = ReviewRAGIndex.from_reviews_dir(reviews_dir, llm_client=client)

    recall_hits = 0
    citation_valid_cnt = 0
    citation_expected_hit = 0
    for q, target_id in answerable:
        ans = rag.answer(q, top_k=5)
        retrieved_ids = [r.doc_id for r in ans.retrieved]
        if target_id in retrieved_ids:
            recall_hits += 1
        if ans.citations_valid:
            citation_valid_cnt += 1
        if target_id in ans.cited_ids:
            citation_expected_hit += 1

    abstain_ok = 0
    for q in unanswerable:
        ans = rag.answer(q, top_k=5)
        if not ans.has_evidence and ans.cited_ids == []:
            abstain_ok += 1

    report = {
        "provider": args.provider,
        "retrieval_backend": rag.retrieval_backend,
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "recall_at_5": round(recall_hits / max(len(answerable), 1), 4),
        "citation_validity_rate": round(citation_valid_cnt / max(len(answerable), 1), 4),
        "target_doc_cited_rate": round(citation_expected_hit / max(len(answerable), 1), 4),
        "abstention_accuracy": round(abstain_ok / max(len(unanswerable), 1), 4),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
