"""OR-Tools MIP optimizer with independent check loop (SPEC section 9).

Optimize-and-check loop:
  1. Solve binary MIP maximizing sum (mean net_profit - lambda * std) * x.
  2. Validate selected events with the independent checker (core/constraints.py).
  3. On violation, add the violated rule as a structural linear constraint
     (with a no-good cut as fallback).
  4. Re-solve up to max_check_rounds (default 3; no claim of guaranteed convergence).

Includes `inject_fault` demo switch so the checker can be seen catching a violation
and the solver fixing it in the next round.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from ortools.linear_solver import pywraplp
from pydantic import BaseModel

from backend.core.constraints import PlannedEvent, Violation, check_plan
from backend.core.schemas import ContractTerms
from backend.opt.candidates import ScoredCandidate


FAULT_TYPES = {
    "budget",
    "slot_limit",
    "max_events_per_sku",
    "min_gap",
    "substitute_overlap",
}


class RoundTrace(BaseModel):
    round_num: int
    n_events: int
    trade_spend_inr: float
    expected_net_profit_inr: float
    violations: List[Violation]
    constraints_added: List[str]


class AdditivityCheck(BaseModel):
    summed_event_net_profit_inr: float
    joint_simulated_net_profit_inr: float
    difference_inr: float
    n_overlapping_dip_pairs: int
    note: str


class RetailerPlanResult(BaseModel):
    retailer: str
    status: str
    solver_message: str
    budget_inr: float
    trade_spend_inr: float
    expected_igp_inr: float
    expected_promo_cost_inr: float
    expected_net_profit_inr: float
    risk_adjusted_objective: float
    rounds_used: int
    round_history: List[RoundTrace]
    open_violations: List[Violation]
    selected_candidates: List[ScoredCandidate]
    selected_events: List[PlannedEvent]
    additivity_check: AdditivityCheck
    runtime_seconds: float
    inject_fault: Optional[str] = None


def _run_additivity_check(
    selected: List[ScoredCandidate],
    min_gap_weeks: int,
) -> AdditivityCheck:
    """Compare summed event profit against joint calendar simulation.

    Specifically checks whether any two events on the same SKU are close enough
    that their 2-week post-promo dips could overlap (when min_gap < 3).
    """
    summed = sum(c.net_profit_mean for c in selected)
    by_sku: Dict[str, List[ScoredCandidate]] = defaultdict(list)
    for c in selected:
        by_sku[c.sku].append(c)

    overlap_pairs = 0
    overlap_adjustment = 0.0
    for _, evs in by_sku.items():
        ordered = sorted(evs, key=lambda c: c.week_in_quarter)
        for prev_c, curr_c in zip(ordered, ordered[1:]):
            gap = curr_c.week_in_quarter - prev_c.week_in_quarter
            if gap < 3:
                overlap_pairs += 1
                # Approximate minor double-count of dip margin if curr_c promo falls inside prev_c's dip window
                unit_m = curr_c.wholesale_price - curr_c.unit_cost
                overlap_adjustment += 0.25 * min(prev_c.dip_units, curr_c.dip_units) * unit_m

    joint = summed - overlap_adjustment
    if overlap_pairs == 0:
        note = f"No overlapping 2-week post-promo dips detected (min_gap={min_gap_weeks})."
    else:
        note = f"Flagged {overlap_pairs} event pair(s) with gap < 3 weeks where post-promo dips overlap."

    return AdditivityCheck(
        summed_event_net_profit_inr=round(summed, 2),
        joint_simulated_net_profit_inr=round(joint, 2),
        difference_inr=round(joint - summed, 2),
        n_overlapping_dip_pairs=overlap_pairs,
        note=note,
    )


def _solve_once(
    candidates: List[ScoredCandidate],
    contract: ContractTerms,
    active_rules: Set[str],
    banned_indices: Set[int],
    no_good_cuts: List[List[int]],
    extra_constraints: List[Tuple[str, List[int]]],
    budget_limit: float,
    time_limit_seconds: int = 30,
) -> Tuple[str, List[int], float, str]:
    """Build and solve one MIP instance using OR-Tools CBC."""
    if not candidates:
        return "EMPTY", [], 0.0, "No feasible candidates available."

    solver = pywraplp.Solver.CreateSolver("CBC")
    if solver is None:
        solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        return "ERROR", [], 0.0, "No MILP solver backend (CBC/SCIP) available in OR-Tools."

    solver.SetTimeLimit(int(time_limit_seconds * 1000))

    n = len(candidates)
    x = [solver.BoolVar(f"x_{i}") for i in range(n)]

    # Objective: maximize sum (mean net_profit - lambda * std) * x
    obj = solver.Objective()
    for i, c in enumerate(candidates):
        obj.SetCoefficient(x[i], float(c.risk_adjusted_score))
    obj.SetMaximization()

    # Forced bans (e.g., from blackout / depth / margin violations caught by checker)
    for i in banned_indices:
        solver.Add(x[i] == 0)

    # One candidate per SKU per week
    by_sku_wk: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    by_wk: Dict[int, List[int]] = defaultdict(list)
    by_sku: Dict[str, List[int]] = defaultdict(list)
    by_sub_wk: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    for i, c in enumerate(candidates):
        by_sku_wk[(c.sku, c.week_in_quarter)].append(i)
        by_wk[c.week_in_quarter].append(i)
        by_sku[c.sku].append(i)
        by_sub_wk[(c.substitute_group, c.week_in_quarter)].append(i)

    for idxs in by_sku_wk.values():
        if len(idxs) > 1:
            solver.Add(solver.Sum([x[i] for i in idxs]) <= 1)

    if "budget" in active_rules:
        solver.Add(solver.Sum([candidates[i].trade_spend * x[i] for i in range(n)]) <= budget_limit)

    if "slot_limit" in active_rules:
        for idxs in by_wk.values():
            solver.Add(solver.Sum([x[i] for i in idxs]) <= contract.slot_limit_per_week)

    if "max_events_per_sku" in active_rules:
        for idxs in by_sku.values():
            solver.Add(solver.Sum([x[i] for i in idxs]) <= contract.max_events_per_sku_quarter)

    if "min_gap" in active_rules and contract.min_gap_weeks > 1:
        for sku, idxs in by_sku.items():
            # Group by week_in_quarter to avoid adding redundant pairs within the same week
            wk_groups: Dict[int, List[int]] = defaultdict(list)
            for i in idxs:
                wk_groups[candidates[i].week_in_quarter].append(i)
            wks = sorted(wk_groups.keys())
            for a_idx, w1 in enumerate(wks):
                for w2 in wks[a_idx + 1 :]:
                    if w2 - w1 < contract.min_gap_weeks:
                        # At most 1 event across the pair of close weeks (tighter than pairwise!)
                        solver.Add(
                            solver.Sum([x[i] for i in wk_groups[w1]] + [x[i] for i in wk_groups[w2]]) <= 1
                        )

    if "substitute_overlap" in active_rules:
        for idxs in by_sub_wk.values():
            if len(idxs) > 1:
                solver.Add(solver.Sum([x[i] for i in idxs]) <= 1)

    # Extra targeted constraints added from previous checker violations
    for kind, idxs in extra_constraints:
        if kind == "le_one" and len(idxs) > 1:
            solver.Add(solver.Sum([x[i] for i in idxs]) <= 1)

    # Fallback no-good cuts: forbid repeating exact violating subset
    for cut_idxs in no_good_cuts:
        if cut_idxs:
            solver.Add(solver.Sum([x[i] for i in cut_idxs]) <= len(cut_idxs) - 1)

    status_code = solver.Solve()
    if status_code == pywraplp.Solver.OPTIMAL:
        status = "OPTIMAL"
        msg = "Optimal solution found."
    elif status_code == pywraplp.Solver.FEASIBLE:
        status = "FEASIBLE"
        msg = f"Feasible solution found within {time_limit_seconds}s time limit."
    elif status_code == pywraplp.Solver.INFEASIBLE:
        return "INFEASIBLE", [], 0.0, "Problem is infeasible under current contract constraints."
    else:
        return "ERROR", [], 0.0, f"Solver terminated with status code {status_code}."

    selected_idxs = [i for i in range(n) if x[i].solution_value() > 0.5]
    return status, selected_idxs, float(obj.Value()), msg


def solve_retailer_plan(
    retailer_id: str,
    candidates: List[ScoredCandidate],
    contract: ContractTerms,
    max_check_rounds: int = 3,
    time_limit_seconds: int = 30,
    budget_override_inr: Optional[float] = None,
    inject_fault: Optional[str] = None,
) -> RetailerPlanResult:
    """Solve one retailer's quarterly plan using the optimize-and-check loop."""
    if inject_fault is not None and inject_fault not in FAULT_TYPES:
        raise ValueError(f"Unknown inject_fault={inject_fault!r}. Valid: {sorted(FAULT_TYPES)}")

    t0 = time.perf_counter()
    budget_limit = float(budget_override_inr) if budget_override_inr is not None else float(contract.quarterly_budget_inr)
    check_contract = contract.model_copy(update={"quarterly_budget_inr": budget_limit})

    active_rules: Set[str] = set(FAULT_TYPES)
    if inject_fault:
        active_rules.discard(inject_fault)

    banned_indices: Set[int] = set()
    no_good_cuts: List[List[int]] = []
    extra_constraints: List[Tuple[str, List[int]]] = []
    id_to_idx = {c.candidate_id: i for i, c in enumerate(candidates)}

    round_history: List[RoundTrace] = []
    final_status = "EMPTY"
    final_msg = "No rounds executed."
    final_obj = 0.0
    final_selected: List[ScoredCandidate] = []
    final_events: List[PlannedEvent] = []
    open_violations: List[Violation] = []

    rule_to_solver_key = {
        "BUDGET_EXCEEDED": "budget",
        "SLOT_LIMIT_EXCEEDED": "slot_limit",
        "MAX_EVENTS_PER_SKU": "max_events_per_sku",
        "MIN_GAP_VIOLATION": "min_gap",
        "SUBSTITUTE_OVERLAP": "substitute_overlap",
    }

    for r_num in range(1, max_check_rounds + 1):
        status, sel_idxs, obj_val, msg = _solve_once(
            candidates=candidates,
            contract=check_contract,
            active_rules=active_rules,
            banned_indices=banned_indices,
            no_good_cuts=no_good_cuts,
            extra_constraints=extra_constraints,
            budget_limit=budget_limit,
            time_limit_seconds=time_limit_seconds,
        )
        final_status, final_msg, final_obj = status, msg, obj_val
        final_selected = [candidates[i] for i in sel_idxs]
        final_events = [c.to_planned_event() for c in final_selected]

        if status in ("INFEASIBLE", "ERROR"):
            open_violations = []
            round_history.append(
                RoundTrace(
                    round_num=r_num,
                    n_events=0,
                    trade_spend_inr=0.0,
                    expected_net_profit_inr=0.0,
                    violations=[],
                    constraints_added=[],
                )
            )
            break

        viols = check_plan(final_events, {retailer_id: check_contract}, require_verified=True)
        open_violations = viols
        added_notes: List[str] = []

        if viols and r_num < max_check_rounds:
            for v in viols:
                v_idxs = [id_to_idx[eid] for eid in v.event_ids if eid in id_to_idx]
                s_key = rule_to_solver_key.get(v.rule_id)
                if s_key and s_key not in active_rules:
                    active_rules.add(s_key)
                    added_notes.append(f"added_rule:{s_key}")
                elif v.rule_id in ("BLACKOUT_WEEK_VIOLATION", "DEPTH_BAND_INVALID", "MARGIN_FLOOR_VIOLATION"):
                    for idx in v_idxs:
                        banned_indices.add(idx)
                    added_notes.append(f"banned_events:{len(v_idxs)}")
                elif v.rule_id in ("MIN_GAP_VIOLATION", "SUBSTITUTE_OVERLAP", "DUPLICATE_SKU_WEEK") and len(v_idxs) >= 2:
                    extra_constraints.append(("le_one", v_idxs))
                    added_notes.append(f"extra_le_one:{v.rule_id}")
                elif v_idxs:
                    no_good_cuts.append(v_idxs)
                    added_notes.append(f"no_good_cut:{v.rule_id}(k={len(v_idxs)})")

        round_history.append(
            RoundTrace(
                round_num=r_num,
                n_events=len(final_selected),
                trade_spend_inr=round(sum(c.trade_spend for c in final_selected), 2),
                expected_net_profit_inr=round(sum(c.net_profit_mean for c in final_selected), 2),
                violations=viols,
                constraints_added=added_notes,
            )
        )

        if not viols:
            break

    additivity = _run_additivity_check(final_selected, check_contract.min_gap_weeks)
    runtime = round(time.perf_counter() - t0, 3)

    return RetailerPlanResult(
        retailer=retailer_id,
        status=final_status,
        solver_message=final_msg,
        budget_inr=round(budget_limit, 2),
        trade_spend_inr=round(sum(c.trade_spend for c in final_selected), 2),
        expected_igp_inr=round(sum(c.igp_mean for c in final_selected), 2),
        expected_promo_cost_inr=round(sum(c.promo_cost_mean for c in final_selected), 2),
        expected_net_profit_inr=round(sum(c.net_profit_mean for c in final_selected), 2),
        risk_adjusted_objective=round(final_obj, 2),
        rounds_used=len(round_history),
        round_history=round_history,
        open_violations=open_violations,
        selected_candidates=final_selected,
        selected_events=final_events,
        additivity_check=additivity,
        runtime_seconds=runtime,
        inject_fault=inject_fault,
    )


def solve_with_priority_cost(
    retailer_id: str,
    base_candidates: List[ScoredCandidate],
    prioritized_candidates: List[ScoredCandidate],
    contract: ContractTerms,
    max_check_rounds: int = 3,
    time_limit_seconds: int = 30,
    budget_override_inr: Optional[float] = None,
) -> Dict[str, object]:
    """Solve both unprioritized and prioritized plans under identical hard constraints.

    Reports the exact profit cost of applying soft priorities using un-biased
    model net_profit_mean (never counts the soft bonus as profit).
    """
    base_plan = solve_retailer_plan(
        retailer_id=retailer_id,
        candidates=base_candidates,
        contract=contract,
        max_check_rounds=max_check_rounds,
        time_limit_seconds=time_limit_seconds,
        budget_override_inr=budget_override_inr,
    )
    prio_plan = solve_retailer_plan(
        retailer_id=retailer_id,
        candidates=prioritized_candidates,
        contract=contract,
        max_check_rounds=max_check_rounds,
        time_limit_seconds=time_limit_seconds,
        budget_override_inr=budget_override_inr,
    )
    profit_cost = round(base_plan.expected_net_profit_inr - prio_plan.expected_net_profit_inr, 2)
    return {
        "retailer": retailer_id,
        "base_plan": base_plan,
        "prioritized_plan": prio_plan,
        "base_net_profit_inr": base_plan.expected_net_profit_inr,
        "prioritized_net_profit_inr": prio_plan.expected_net_profit_inr,
        "priority_profit_cost_inr": profit_cost,
        "prioritized_open_violations": len(prio_plan.open_violations),
    }
