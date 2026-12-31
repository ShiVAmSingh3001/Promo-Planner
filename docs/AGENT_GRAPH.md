# LangGraph Agent Workflow

`mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	orchestrator_parse(orchestrator_parse)
	halt(halt)
	data_agent(data_agent)
	forecast_agent(forecast_agent)
	optimization_agent(optimization_agent)
	constraint_agent(constraint_agent)
	insights_agent(insights_agent)
	narrative_agent(narrative_agent)
	writeback(writeback<hr/><small><em>__interrupt = before</em></small>)
	__end__([<p>__end__</p>]):::last
	__start__ --> orchestrator_parse;
	constraint_agent -.-> insights_agent;
	constraint_agent -.-> optimization_agent;
	data_agent --> forecast_agent;
	forecast_agent --> optimization_agent;
	insights_agent --> narrative_agent;
	narrative_agent --> writeback;
	optimization_agent --> constraint_agent;
	orchestrator_parse -.-> data_agent;
	orchestrator_parse -.-> halt;
	halt --> __end__;
	writeback --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

`
