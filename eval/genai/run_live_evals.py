"""Run all Phase 5 GenAI evals LIVE with Gemini, pacing, failure listing, and cost log proof.

Does NOT modify any backend prompt, parser, or model code.
Never prints GEMINI_API_KEY.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np

from backend.core.config import RetailerConfig
from backend.data.documents import generate_contract_pdfs
from backend.llm.client import LLMClient, get_llm_settings, load_dotenv_file
from backend.llm.contracts import extract_contract_from_pdf
from backend.llm.intent import ScenarioSpec, parse_intent
from backend.llm.narrative import (
    PlannerEventFact,
    PlannerSummaryPayload,
    RetailerPitchEvent,
    RetailerPitchPayload,
    generate_planner_summary,
    generate_retailer_pitch,
)
from backend.llm.rag import ReviewRAGIndex
from eval.genai.eval_contracts import FIELDS, _values_match
from eval.genai.eval_intent import _build_100_intents, _specs_exact_match
from eval.genai.eval_rag import _build_questions


PACE_SECONDS = 4.3


def _pace(elapsed_s: float = 1.0) -> None:
    # Skip pacing wait on disk-cache hits (fast local reads); pace live API calls to <= 14 RPM
    if PACE_SECONDS > 0 and elapsed_s >= 0.08:
        time.sleep(PACE_SECONDS)


def _call_with_429_retry(fn, max_attempts: int = 5):
    for attempt in range(max_attempts):
        t0 = time.perf_counter()
        try:
            res = fn()
            _pace(time.perf_counter() - t0)
            return res
        except Exception as exc:
            msg = str(exc).lower()
            if ("429" in msg or "resource_exhausted" in msg or "quota" in msg) and attempt < max_attempts - 1:
                wait_s = 35.0 if "retry in" in msg else 25.0
                print(f"    [429 rate limit] sleeping {wait_s:.0f}s (attempt {attempt + 1}/{max_attempts})...", flush=True)
                time.sleep(wait_s)
                continue
            raise


def _norm_quarter(q: str) -> str:
    m = re.search(r"Q[1-4]", str(q).upper())
    return m.group(0) if m else str(q).upper()


def _smoke_tests(key_secret: str) -> Dict[str, str]:
    from google import genai
    s = get_llm_settings(provider_override="gemini")
    c = genai.Client(api_key=s.api_key)
    out: Dict[str, str] = {}
    for lbl, mod in [("small", s.model_small), ("main", s.model_main)]:
        try:
            r = c.models.generate_content(model=mod, contents="Reply with exactly OK.")
            out[f"{lbl}:{mod}"] = f"OK -> {repr((r.text or '').strip()[:40])}"
        except Exception as ex:
            out[f"{lbl}:{mod}"] = f"ERROR -> {type(ex).__name__}: {str(ex).replace(key_secret, '[REDACTED]')[:200]}"
    try:
        er = c.models.embed_content(model=s.embed_model, contents="smoke test")
        out[f"embed:{s.embed_model}"] = f"OK -> dim={len(er.embeddings[0].values)}"
    except Exception as ex:
        out[f"embed:{s.embed_model}"] = f"ERROR -> {type(ex).__name__}: {str(ex).replace(key_secret, '[REDACTED]')[:200]}"
    return out


def _run_contracts(client: LLMClient, n: int = 50) -> dict:
    rng = np.random.default_rng(101)
    work = Path("eval/genai/contracts_50")
    pdf_dir, gt_dir = work / "pdfs", work / "truth"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    names = ["FreshMart", "ValueBazaar", "CityFresh", "MetroGrocer", "QuickBasket", "DailyNeeds"]
    depth_sets = [[0.10, 0.15, 0.20], [0.10, 0.20, 0.25], [0.15, 0.20, 0.25, 0.30], [0.05, 0.10, 0.15]]
    blackout_sets = [[1], [13], [1, 13], [1, 7], []]

    retailers = [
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
        for i in range(n)
    ]
    pdfs = generate_contract_pdfs(retailers, pdf_dir, gt_dir, effective_quarter="Q1-2027")

    per_field_hits = {f: 0 for f in FIELDS}
    tp = total = 0
    failures: List[dict] = []
    for pdf_path in pdfs:
        truth = json.loads((gt_dir / f"{pdf_path.stem}.json").read_text(encoding="utf-8"))
        try:
            ext = _call_with_429_retry(lambda p=pdf_path: extract_contract_from_pdf(p, llm_client=client))
            pred_dict = ext.to_contract_terms(verified=False).model_dump()
            for f in FIELDS:
                total += 1
                if _values_match(f, pred_dict[f], truth[f]):
                    tp += 1
                    per_field_hits[f] += 1
                else:
                    failures.append({"file": pdf_path.name, "field": f, "pred": pred_dict[f], "truth": truth[f]})
        except Exception as exc:
            total += len(FIELDS)
            failures.append({"file": pdf_path.name, "error": f"{type(exc).__name__}: {str(exc)[:200]}"})

    return {
        "n_contracts": len(pdfs),
        "n_fields_total": total,
        "field_level_f1": round(tp / total, 4) if total else 0.0,
        "per_field_accuracy": {f: round(per_field_hits[f] / len(pdfs), 4) for f in FIELDS},
        "n_failures": len(failures),
        "failures": failures,
    }


def _run_rag(client: LLMClient) -> dict:
    reviews_dir = Path("data/reviews")
    answerable, unanswerable = _build_questions(reviews_dir)
    rag = ReviewRAGIndex.from_reviews_dir(reviews_dir, llm_client=client)

    recall_hits = citation_valid_cnt = citation_expected_hit = 0
    ans_failures: List[dict] = []
    for q, target_id in answerable:
        ans = _call_with_429_retry(lambda qq=q: rag.answer(qq, top_k=5))
        ret_ids = [r.doc_id for r in ans.retrieved]
        ok_r = target_id in ret_ids
        ok_cv = ans.citations_valid
        ok_tc = target_id in ans.cited_ids
        recall_hits += int(ok_r)
        citation_valid_cnt += int(ok_cv)
        citation_expected_hit += int(ok_tc)
        if not (ok_r and ok_cv and ok_tc):
            ans_failures.append({
                "question": q, "target_id": target_id,
                "retrieved": ret_ids, "cited_ids": ans.cited_ids,
                "has_evidence": ans.has_evidence, "citations_valid": ans.citations_valid,
            })

    abstain_ok = 0
    abstain_failures: List[dict] = []
    for q in unanswerable:
        ans = _call_with_429_retry(lambda qq=q: rag.answer(qq, top_k=5))
        if not ans.has_evidence and ans.cited_ids == []:
            abstain_ok += 1
        else:
            abstain_failures.append({
                "question": q,
                "answer": ans.answer[:220],
                "cited_ids": ans.cited_ids,
                "top_score": ans.retrieved[0].score if ans.retrieved else None,
            })

    return {
        "retrieval_backend": rag.retrieval_backend,
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "recall_at_5": round(recall_hits / max(len(answerable), 1), 4),
        "citation_validity_rate": round(citation_valid_cnt / max(len(answerable), 1), 4),
        "target_doc_cited_rate": round(citation_expected_hit / max(len(answerable), 1), 4),
        "abstention_accuracy": round(abstain_ok / max(len(unanswerable), 1), 4),
        "answerable_failures": ans_failures,
        "unanswerable_failures": abstain_failures,
    }


def _run_intents_100(client: LLMClient) -> dict:
    cases = _build_100_intents()
    exact = 0
    failures: List[dict] = []
    for text, truth in cases:
        try:
            pred = _call_with_429_retry(lambda tt=text: parse_intent(tt, llm_client=client))
            if _specs_exact_match(pred, truth):
                exact += 1
            else:
                failures.append({
                    "text": text,
                    "pred": pred.model_dump(exclude={"clarification_question"}),
                    "truth": truth.model_dump(exclude={"clarification_question"}),
                })
        except Exception as exc:
            failures.append({"text": text, "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
    return {
        "n_intents": len(cases),
        "exact_match": exact,
        "exact_match_rate": round(exact / len(cases), 4),
        "n_failures": len(failures),
        "failures": failures,
    }


def _run_narrative(client: LLMClient) -> dict:
    plans = json.loads(Path("data/generated/phase4_plans.json").read_text(encoding="utf-8"))
    s_ok = p_ok = s_fb = p_fb = leaks = 0
    details = {}
    for ret_id, pdict in sorted(plans.items()):
        cands = sorted(pdict["selected_candidates"], key=lambda c: -c["net_profit_mean"])
        top_ev = [
            PlannerEventFact(
                event_id=c["candidate_id"], retailer=ret_id, sku=c["sku"],
                week_in_quarter=c["week_in_quarter"], mechanic=c["mechanic"],
                depth=c["depth"], trade_spend_inr=c["trade_spend"],
                net_profit_inr=c["net_profit_mean"], roi=c["roi_mean"],
                forecast_units=c["promo_units_mean"],
                p10_units=c["intervals"]["units"]["p10"],
                p90_units=c["intervals"]["units"]["p90"],
            )
            for c in cands[:5]
        ]
        s_res = _call_with_429_retry(
            lambda rid=ret_id, p=pdict, te=top_ev: generate_planner_summary(
                PlannerSummaryPayload(
                    retailer=rid, quarter="Y4-Q4", n_events=len(p["selected_candidates"]),
                    budget_inr=p["budget_inr"], total_trade_spend_inr=p["trade_spend_inr"],
                    total_igp_inr=p["expected_igp_inr"], total_promo_cost_inr=p["expected_promo_cost_inr"],
                    total_net_profit_inr=p["expected_net_profit_inr"],
                    open_violations=len(p["open_violations"]), top_events=te,
                ),
                llm_client=client,
            )
        )
        s_ok += int(s_res.grounded_100pct)
        s_fb += int(s_res.used_fallback)

        pitch_ev = [
            RetailerPitchEvent(
                sku=c["sku"], week=c["week_in_quarter"], mechanic=c["mechanic"],
                depth=c["depth"], shelf_price=round(c["regular_price"] * (1.0 - c["depth"]), 2),
                forecast_units=c["promo_units_mean"],
                funding_per_unit=round(c["funding_share"] * c["depth"] * c["regular_price"], 2),
            )
            for c in cands[:5]
        ]
        p_res = _call_with_429_retry(
            lambda rid=ret_id, pe=pitch_ev: generate_retailer_pitch(
                RetailerPitchPayload(retailer=rid, quarter="Y4-Q4", events=pe),
                llm_client=client,
            )
        )
        p_ok += int(p_res.grounded_100pct)
        p_fb += int(p_res.used_fallback)
        found_leaks = [b for b in ("cost", "margin", "wholesale", "net profit", "roi") if b in p_res.text.lower()]
        leaks += len(found_leaks)
        details[ret_id] = {
            "summary_grounded": s_res.grounded_100pct,
            "summary_used_template_fallback": s_res.used_fallback,
            "summary_validation_errors": s_res.validation_errors,
            "summary_text": s_res.text,
            "pitch_grounded": p_res.grounded_100pct,
            "pitch_used_template_fallback": p_res.used_fallback,
            "pitch_validation_errors": p_res.validation_errors,
            "pitch_leaks": found_leaks,
            "pitch_text": p_res.text,
        }

    n = len(plans)
    return {
        "n_retailers": n,
        "planner_summaries_grounded_rate": round(s_ok / max(n, 1), 4),
        "planner_summaries_used_template": s_fb,
        "retailer_pitches_grounded_rate": round(p_ok / max(n, 1), 4),
        "retailer_pitches_used_template": p_fb,
        "internal_term_leaks_in_pitch": leaks,
        "details": details,
    }


def _run_my_intents(client: LLMClient) -> dict:
    data = json.loads(Path("eval/genai/my_intents.json").read_text(encoding="utf-8"))
    items = data["items"]
    exact_strict = 0
    exact_qnorm = 0
    failures: List[dict] = []

    for it in items:
        text = it["text"]
        exp = it["expected"]
        try:
            pred = _call_with_429_retry(lambda tt=text: parse_intent(tt, llm_client=client))
            if exp.get("needs_clarification"):
                ok_s = ok_q = pred.needs_clarification is True
            else:
                base_ok = (
                    pred.needs_clarification is False
                    and pred.retailers == exp["retailers"]
                    and abs(pred.budget_change_pct - exp["budget_change_pct"]) < 1e-6
                    and pred.priority_categories == exp["priority_categories"]
                    and pred.priority_skus == exp["priority_skus"]
                    and pred.weeks_to_avoid == exp["weeks_to_avoid"]
                    and pred.depth_cap == exp["depth_cap"]
                    and pred.excluded_skus == exp["excluded_skus"]
                )
                ok_s = base_ok and (pred.quarter == exp["quarter"])
                ok_q = base_ok and (_norm_quarter(pred.quarter) == _norm_quarter(exp["quarter"]))
                # Items with "quarter: next" don't have a schema mapping; compare base fields cleanly too
                if any("quarter: next" in u for u in it.get("unmapped_expectations", [])):
                    ok_q = base_ok
            exact_strict += int(ok_s)
            exact_qnorm += int(ok_q)
            if not ok_s:
                failures.append({
                    "id": it["id"],
                    "text": text,
                    "pred": pred.model_dump(exclude={"clarification_question"}),
                    "expected": exp,
                    "unmapped_expectations": it.get("unmapped_expectations", []),
                    "quarter_norm_match": ok_q,
                })
        except Exception as exc:
            failures.append({"id": it["id"], "text": text, "error": f"{type(exc).__name__}: {str(exc)[:200]}"})

    return {
        "n_intents": len(items),
        "exact_match_strict": exact_strict,
        "exact_match_strict_rate": round(exact_strict / len(items), 4),
        "exact_match_quarter_normalized": exact_qnorm,
        "exact_match_quarter_normalized_rate": round(exact_qnorm / len(items), 4),
        "failures": failures,
    }


def main() -> None:
    load_dotenv_file()
    key_secret = os.environ.get("GEMINI_API_KEY", "")
    settings = get_llm_settings(provider_override="gemini")
    log_path = Path(settings.log_path)
    start_lines = len(log_path.read_text(encoding="utf-8").splitlines()) if log_path.exists() else 0

    print("1/6 Smoke tests...", flush=True)
    smoke = _smoke_tests(key_secret)
    print(json.dumps(smoke, indent=2), flush=True)

    client = LLMClient(settings)
    print("2/6 Contracts (50)...", flush=True)
    contracts = _run_contracts(client, n=50)
    print(f"    contracts F1={contracts['field_level_f1']} failures={contracts['n_failures']}", flush=True)

    print("3/6 RAG (30)...", flush=True)
    rag = _run_rag(client)
    print(f"    RAG recall@5={rag['recall_at_5']} abstain={rag['abstention_accuracy']} backend={rag['retrieval_backend']}", flush=True)

    print("4/6 Intents (100)...", flush=True)
    intents = _run_intents_100(client)
    print(f"    intents exact={intents['exact_match']}/100", flush=True)

    print("5/6 Narrative (3 retailers)...", flush=True)
    narrative = _run_narrative(client)
    print(f"    narrative grounded s={narrative['planner_summaries_grounded_rate']} p={narrative['retailer_pitches_grounded_rate']} fb={narrative['planner_summaries_used_template']}/{narrative['retailer_pitches_used_template']}", flush=True)

    print("6/6 My 20 hand-labelled intents...", flush=True)
    my_intents = _run_my_intents(client)
    print(f"    my_intents strict={my_intents['exact_match_strict']}/20 qnorm={my_intents['exact_match_quarter_normalized']}/20", flush=True)

    # Summarize NEW llm_calls.jsonl lines proving live calls
    all_lines = log_path.read_text(encoding="utf-8").splitlines() if log_path.exists() else []
    new_entries = [json.loads(ln) for ln in all_lines[start_lines:] if ln.strip()]
    by_model = Counter(e["model"] for e in new_entries)
    by_provider = Counter(e["provider"] for e in new_entries)
    by_task = Counter(e["task"] for e in new_entries)
    n_cached = sum(1 for e in new_entries if e.get("cached"))
    n_fallbacks = sum(1 for e in new_entries if e.get("fallback_used"))
    tot_p_tok = sum(int(e.get("prompt_tokens", 0)) for e in new_entries)
    tot_c_tok = sum(int(e.get("completion_tokens", 0)) for e in new_entries)
    tot_cost = sum(float(e.get("estimated_cost_usd", 0.0)) for e in new_entries)

    report = {
        "smoke_tests": smoke,
        "contracts_live": contracts,
        "rag_live": rag,
        "intents_100_live": intents,
        "narrative_live": narrative,
        "my_intents_20_live": my_intents,
        "cost_log_proof": {
            "new_log_entries": len(new_entries),
            "by_provider": dict(by_provider),
            "by_model": dict(by_model),
            "by_task": dict(by_task),
            "cached_hits": n_cached,
            "fallbacks_used": n_fallbacks,
            "prompt_tokens_total": tot_p_tok,
            "completion_tokens_total": tot_c_tok,
            "estimated_cost_usd_total": round(tot_cost, 6),
        },
    }
    out_file = Path("eval/genai/live_eval_report.json")
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved full report to {out_file}", flush=True)


if __name__ == "__main__":
    main()
