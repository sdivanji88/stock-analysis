# Reliability — stock-analysis
The configured request timeout is 300 seconds; no throughput or production-scale SLO is
documented. Analysts run sequentially to limit upstream rate pressure.

`LLM_PROVIDER=anthropic` requires an API key. `LLM_PROVIDER=ollama` requires a reachable
Ollama server and pulled model. In both modes Tavily failures are surfaced by research tools.
The backend runs locally through LangGraph on port 2024. See the
[Langfuse tracing setup](../README.md#optional-langfuse-tracing) for optional observability.
Production deployment, metrics, and alerting are not yet defined.

SEC filing selection is authoritative only when ticker and submissions metadata are returned
by SEC EDGAR. The configured `SEC_USER_AGENT` identifies the client to EDGAR. Metadata,
transport, and content failures are logged and returned as explicit no-result or partial-result
notes; they never cause a search result to be presented as an official filing. Filing digests
are capped at 4,800 characters, with 1,200 characters per non-overlapping section.
