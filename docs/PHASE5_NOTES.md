# Phase 5 Live Evaluation Notes & Pre-Phase-6 Fixes

## 1. First-run baseline on the 20 hand-labelled intents (UNSEEN)
Saved verbatim in `eval/genai/my_intents.txt` and `eval/genai/my_intents.json` before any prompt/parser change:

- **Strict exact match:** **`11 / 20` (`55%`)**
- **Quarter-normalized exact match:** **`12 / 20` (`60%`)**
- **Ambiguous/conflicting items (`#17–#20`):** **`4 / 4` passed** (including conflict detection in `#20`).
- **Failures:**
  - `#1, #3, #4, #7, #8, #9, #14, #16`: Gemini extracted the right fields but set `needs_clarification: true` conservatively (and put `"new flavors"` into `priority_skus` on `#9` and `#14` because no field existed yet).
  - `#10`: bare `"Q1"` returned `"Y1-Q1"` instead of `"Y4-Q1"`.

> **Important:** `11/20` (`55%`) is recorded as the **first unseen result**. Rerunning `my_intents.txt` after editing prompts or parser code is only a **regression check**, **not** proof of general accuracy.

## 2. Raw rejected narrative drafts (root causes)
Inspecting cached live Gemini responses in `.llm_cache/` showed:
1. **`Event One`, `Event Two`, `Event Three`, `Event Four`, `Event Five`:** Gemini numbered bullet labels in words (`two`–`five`), which triggered the strict number-word check.
2. **`P10-P90:`:** Gemini printed `"P10-P90: {{evt_1.p10_p90}}"` as a label, triggering digits `'10'` and `'90'`.
3. **Validator punctuation bug (`RET-B` summary):** `re.findall(r"(?:Rs\.?\s*)?[\d.,%₹]+", stripped)` matched standalone commas `","` in the error message list once `'10'`/`'90'` triggered the regex. Fixed without weakening the digit/symbol ban.
4. **Prompt omission (`"week Week 6"`):** The prompt didn't mention that `{{evt_i.week}}` / `{{p_i.week}}` already expand to `"Week N"`. Updated prompt to say `"in {{evt_i.week}}"`.

## 3. Scenario schema & optimizer updates (zero sales regeneration, zero ML changes)
- Marked 8 new-flavor SKUs in `config.yaml` (`new_flavor_skus`: `SKU-005..SKU-040` by 5s) with `optimizer.new_flavor_bonus_inr: 5000.0` (soft objective bias ONLY; never alters predicted profit or hard constraints).
- Added `prioritize_new_flavors`, `avoid_competitor_promo_weeks`, `quarter_supported`, and `quarter_note` to `ScenarioSpec`.
- `infer_competitor_promo_weeks_from_last_year()` assumes last year's same-quarter competitor promo weeks (`week - 52`) and displays that assumption explicitly to the planner.
- `solve_with_priority_cost()` solves both unprioritized and prioritized plans under identical hard constraints and reports the exact `priority_profit_cost_inr` using un-biased model `net_profit_mean`.
- Parser prompt rule: omitted fields take defaults and are never a reason to ask back; bare `Q1`/`Q2`/`Q3` resolve to next upcoming `Y5-Q1`/`Y5-Q2`/`Y5-Q3` and explicitly note that only `Y4-Q4` is currently plannable in this prototype.

## 4. Brand-new 10 unseen requests (live Gemini, zero changes after writing)
Saved verbatim in `eval/genai/new_10_intents.txt` and `eval/genai/new_10_intents.json`:
- **Score: `9 / 10` (`90%`)**
- Passed `#1` (`-7%`, `prioritize_new_flavors=true`), `#2` (`"a quarter off"` → `0.25`), `#3` (self-correction `10 → 5%` → `-5%`), `#4` (`competitor is on offer`), `#6` (`no need to favour new flavours` → `false`), `#7` (`Q1` → `Y5-Q1`, `quarter_supported=false`), `#8` (unsupported `"without any in-store display promos"` → `needs_clarification=true` instead of silently ignoring), `#9`, `#10`.
- **Single failure (`#5`):** `"Q4 for all chains, exclude SKU-007 and SKU-030 and keep away from the last two weeks"` got retailers/quarter/exclusions/`weeks_to_avoid=[12, 13]` right, but spuriously set `avoid_competitor_promo_weeks=true`.

