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

See [CLAUDE.md](./CLAUDE.md) for comprehensive documentation on:
- Project architecture and philosophy
- Development setup and tooling
- Agent workflow and data models
- Code quality standards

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
2. Main orchestrator validates query and extracts company/ticker
3. Delegates to specialist analysts in parallel
4. Synthesizer creates comprehensive investment report
5. Editor reviews for quality (iterates if needed)
6. Final approved report delivered with clear recommendation

The deepagents framework handles:
- Automatic task planning with todos
- Clean context via subagent isolation
- File system for managing large content
- Parallel execution of independent tasks

## Project Structure

```
src/stock_analysis/
├── orchestrator/     # Main orchestrator using deepagents framework with subagents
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

MIT
