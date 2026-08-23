# Architecture — stock-analysis
```mermaid
flowchart LR
  User --> Graph[LangGraph orchestrator]
  Graph --> Specialists[LangChain specialist agents]
  Specialists --> Tools[Research and filing tools]
  Graph --> Factory[Model factory]
  Factory --> Anthropic
  Factory --> Ollama
```
`research_orchestrator` owns the deterministic LangGraph route, stage-output validation,
and source tracking. Five bounded LangChain specialists perform research, synthesis, and
editing; they do not decide the next workflow stage. The orchestrator terminates with a
safe failure before downstream work when a stage fails, is blank, heading-only, or emits
its generic task fallback. It retrieves sources only after a substantive report has a standalone
BUY/HOLD/SELL recommendation. `tools` hide external data access;
`utils/config.py` validates environment configuration; `utils/model_factory.py` maps the
selected provider to its chat-model interface, including the configured Ollama context
window. Optional Langfuse tracing is flushed and shut down by short-lived example
processes after their final analysis.

The Langfuse prompt-evaluation example is a separate execution path: it fetches an existing
dataset by name, creates a fresh graph for each summarizer-only prompt override, and serially
runs the fixed stock-analysis wrapper for each item `input["query"]`. Its direct ChatOllama
judge uses `EVAL_JUDGE_MODEL`, `OLLAMA_BASE_URL`, and `OLLAMA_NUM_CTX`; it does not inherit
the application model provider.

`tools/sec_edgar.py` is the SEC boundary: it maps ticker to CIK and selects only
requested 10-K/10-Q filings (including amendments) from official SEC submissions metadata.
It sorts by filing date and builds canonical Archives URLs. `analyze_financial_statement.py`
owns bounded content retrieval and non-overlapping digests; it returns selected sources with
explicit metadata/content failures. Web search cannot authorize an SEC filing.
