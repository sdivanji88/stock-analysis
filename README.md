# Stock Analysis Multi-Agent System

A multi-agent stock analysis system built with LangChain and LangGraph using the deepagents framework.

## Quick Start

1. **Install dependencies:**
   ```bash
   uv sync
   ```

2. **Configure environment:**
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

### Model providers

Anthropic is the default model provider. Set `ANTHROPIC_API_KEY`, keep
`LLM_PROVIDER=anthropic`, and select Claude model names through `DEFAULT_MODEL` and
`SUBAGENT_MODEL`.

To run models locally with Ollama, install Ollama, pull the models you want to use, and
start its server:

```bash
ollama pull llama3.2:3b
ollama serve
```

Then configure `.env`:

```bash
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
DEFAULT_MODEL=llama3.2:3b
SUBAGENT_MODEL=llama3.2:3b
TAVILY_API_KEY=your_tavily_key_here
```

`ANTHROPIC_API_KEY` is not required in Ollama mode. Tavily remains required because the
analysis agents use it for web research.

### Optional Langfuse tracing

To trace each analysis run—including nested agents, tools, model calls, token usage, and
latency—configure all of these values in `.env`:

```bash
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Tracing remains disabled unless all three values are present. The integration labels
root runs `stock-analysis.agent-run` and does not set user or session identifiers because
this application has no authenticated-user or conversation identity at its boundary.

### Langfuse prompt evaluation

`examples/run_langfuse_prompt_evaluation.py` compares three summarizer-only system-prompt
variants against an existing hosted Langfuse dataset. Set the tracing credentials above plus
`LANGFUSE_EVAL_DATASET_NAME` and `EVAL_JUDGE_MODEL`, then run:

```bash
uv run python examples/run_langfuse_prompt_evaluation.py
```

The dataset item input must contain `{"query": "..."}`. The runner ignores expected output,
keeps graph/model/tool topology fixed, runs one item at a time, and uses the configured
Ollama judge independently of `LLM_PROVIDER`.

3. **Start the backend:**
   ```bash
   uv run langgraph dev
   ```

4. **Set up the UI** (in a separate terminal):
   ```bash
   git clone https://github.com/langchain-ai/deep-agents-ui.git
   cd deep-agents-ui
   npm install

   # Create .env.local file with:
   echo 'NEXT_PUBLIC_DEPLOYMENT_URL=http://127.0.0.1:2024' > .env.local
   echo 'NEXT_PUBLIC_AGENT_ID=research' >> .env.local

   npm run dev
   ```

5. **Open the UI:**
   Navigate to `http://localhost:3000`

## Documentation

- [Product scope](docs/PRODUCT.md)
- [Architecture and agent workflow](docs/ARCHITECTURE.md)
- [Reliability and failure handling](docs/RELIABILITY.md)
- [Usage examples](examples/README.md)

## How It Works

This system uses the **deepagents** framework to coordinate specialist analyst agents:

### Specialist Agents

1. **Fundamental Analyst** - Analyzes company fundamentals, valuation, and financial health
2. **Technical Analyst** - Reviews SEC filings, price trends, and technical indicators
3. **Risk Analyst** - Assesses market, sector, company-specific, and regulatory risks
4. **Summarizer** - Synthesizes all analyses into a comprehensive report with BUY/HOLD/SELL recommendation
5. **Editor** - Reviews report quality and provides refinement feedback

### Workflow

1. User submits a stock analysis query
2. A bounded extraction step validates the query and resolves company/ticker
3. Deterministic LangGraph nodes run fundamental, technical, and risk analysts sequentially
4. Synthesizer creates a comprehensive investment report from all three outputs
5. Editor reviews for quality; the graph allows at most one refinement
6. Python appends the tracked-source section and delivers the final report

DeepAgents handles the bounded specialist tasks and their tool use. LangGraph/Python owns
workflow ordering, the refinement limit, and final source delivery so provider/model
instruction following cannot prematurely end an analysis.

## Project Structure

```
src/stock_analysis/
├── orchestrator/     # Deterministic LangGraph workflow and bounded DeepAgents specialists
├── tools/           # Tools for agents (web search, stock data, SEC filings, etc.)
├── utils/           # Configuration and utilities
└── models.py        # Core data models
```

## Examples

See [examples/](./examples/) directory for usage examples:

```bash
# Programmatic usage
uv run python examples/analyze_stock.py
```

## License

[MIT License](LICENSE)
