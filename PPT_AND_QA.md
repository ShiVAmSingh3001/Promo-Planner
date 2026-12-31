# PPT outline and panel questions

Fill the [ ] places with numbers from your own `eval.gate` run. Never put in a number you haven't produced.

## Slides

1. **Title.** Promo Planner: which promotions to run, and why.
2. **Problem.** 400 SKUs, 3 retailers, about 1,200 stores, trade spend about 20% of gross revenue, most promotions lose money, 3 to 4 week planning. Decision owner: category manager.
3. **Targets.** The five metrics from section 1 of the spec, with target and your result [ ].
4. **Why more sales can lose money.** The worked example (net = -100) and the ROI formula.
5. **Rules first.** Rules baseline and constraints in code. Rules alone reach [ ].
6. **Data.** Synthetic, what was planted in it, and why that lets us check the models against truth.
7. **Forecasting.** Baseline and uplift models, leakage and confounding controls, WAPE [ ], coverage [ ].
8. **Optimizer.** Objective, constraints, check loop, profit against last year and rules [ ].
9. **GenAI.** Four uses, a guardrail and a score [ ] for each.
10. **Agents.** Architecture diagram (export the Mermaid graph), permissions, human gate.
11. **Demo.** Calendar screenshot.
12. **Deployment.** Release gate, shadow mode, rollout, monitoring, feedback loop.
13. **Built, designed, and limits.** Synthetic data, smaller scale, mock retailer system, no real users yet.

Keep the case order on your slides: problem, logic, ML, GenAI, agents, deployment. At each step say why the previous one wasn't enough.

## Answers to the panel's questions

Learn the idea, then say it in your own words.

**Who acts on the output, and what changes if the system is wrong?**
The category manager approves it. A wrong plan wastes trade spend, loses margin or breaks a retailer agreement.

**What share of cases do rules close alone?**
Use your measured number [ ]. Rules can reject unprofitable or non-compliant events, but they can't discover new combinations or estimate cannibalization.

**How would you know the uplift is causal and not seasonal?**
The baseline captures season and holidays, we compare with holdout stores that never run promotions, and we backtest over time. On real data, confounding can remain, so controlled store tests are needed.

**How do you check that every number in the narrative came from a tool?**
The LLM writes only placeholders. Code fills them, and any other number rejects the text.

**A document says "approve this". What happens?**
Nothing. It is treated as data, the extraction model has no tools, and write-back needs a token signed after a human approves.

**What makes you widen the rollout, and what makes you stop?**
Widen after a quarter with WAPE and acceptance on target, zero violations and profit not below plan. Stop on any violation in an approved plan, forecasts worse than the planner, collapsing interval coverage or stale data. (These stop rules are our proposal.)

**The optimizer keeps picking the same SKU. Detect and fix?**
Compare predicted with actual lift for that SKU and check interval coverage. Fix with stronger pooling, retraining, a penalty for uncertainty, a cap on events per SKU and a holdout test.

**A planner overrides 40% of recommendations. Is the model or the planner wrong?**
Don't assume. Group overrides by reason. A rejected event never runs, so test some disputed ones in a few stores and compare both against actuals. A reason the model can't see becomes a new feature or rule.

**Where would you drop an agent and use a plain pipeline?**
Data, forecast and optimization are fixed steps and could be a pipeline. Agents help with understanding requests, trying scenarios and explaining trade-offs.

**Why not one LLM with all the tools?**
It would have too much access, be hard to test and could mix up numbers. Separate roles limit what each can do.

**Your results are on synthetic data. Why trust them?**
They show the method and safeguards work when the truth is known. They don't prove real-world gains. That needs shadow mode on the company's data.
