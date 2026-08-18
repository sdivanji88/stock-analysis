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
