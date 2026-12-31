"""Retraining hook for baseline + uplift models (SPEC section 11).

Crucial rule:
- Sales models learn STRICTLY from actual sales observations (`sales_weekly`).
- Planner override reasons from SQLite are NEVER used as sales targets; they
  are surfaced strictly as flags for candidate new features or rules.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from backend.agents.state import AgentSQLiteStore
from backend.core.config import load_config
from backend.data.store import load_table
from backend.opt.candidates import fit_models_for_quarter


def summarize_override_flags(store: AgentSQLiteStore) -> Dict[str, object]:
    """Group logged planner overrides by reason code as feature/rule candidates."""
    overrides = store.list_overrides()
    by_reason = Counter(o.reason_code for o in overrides)
    by_sku = Counter(o.sku for o in overrides if o.action == "reject")

    candidate_flags: List[str] = []
    for reason, cnt in by_reason.most_common():
        if cnt >= 2:
            candidate_flags.append(
                f"Investigate feature/rule for reason '{reason}' ({cnt} overrides)."
            )
    if overrides and not candidate_flags:
        candidate_flags.append(
            f"Logged {len(overrides)} override(s); monitor until patterns repeat."
        )

    return {
        "n_overrides_total": len(overrides),
        "counts_by_reason": dict(by_reason),
        "top_rejected_skus": dict(by_sku.most_common(5)),
        "feature_or_rule_flags": candidate_flags,
        "note": "Overrides are flagged for feature/rule review only — never used as sales targets.",
    }


def retrain_from_actuals(
    config_path: str | Path = "config.yaml",
    agent_db_path: str | Path = "data/generated/agent_state.db",
    origin_week: Optional[int] = None,
) -> Dict[str, object]:
    """Refit baseline + uplift strictly on observed actual sales and report override flags."""
    cfg = load_config(config_path)
    out_dir = Path(cfg.data.output_dir)

    sales_df = load_table("sales_weekly", out_dir)
    products_df = load_table("products", out_dir)
    stores_df = load_table("stores", out_dir)
    holidays_df = load_table("holidays", out_dir)

    eff_origin = int(sales_df["week"].max()) + 1 if origin_week is None else int(origin_week)
    _, uplift_model = fit_models_for_quarter(
        sales_df=sales_df,
        products_df=products_df,
        stores_df=stores_df,
        holidays_df=holidays_df,
        origin_week=eff_origin,
        horizon_weeks=1,
        seed=cfg.seed,
    )
    store = AgentSQLiteStore(agent_db_path)
    override_flags = summarize_override_flags(store)

    return {
        "status": "RETRAINED_FROM_ACTUALS",
        "trained_through_week": eff_origin - 1,
        "uplift_sanity": uplift_model.sanity_checks(),
        "override_flags": override_flags,
    }


def main() -> None:
    print(json.dumps(retrain_from_actuals(), indent=2))


if __name__ == "__main__":
    main()
