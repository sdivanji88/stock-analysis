# Reliability — stock-analysis
The configured request timeout is 300 seconds; no throughput or production-scale SLO is
documented. Analysts run sequentially to limit upstream rate pressure.

`LLM_PROVIDER=anthropic` requires an API key. `LLM_PROVIDER=ollama` requires a reachable
Ollama server and pulled model. In both modes Tavily failures are surfaced by research tools.
The backend is developed locally through LangGraph on port 2024; production deployment,
metrics, tracing, and alerting are not yet defined.
