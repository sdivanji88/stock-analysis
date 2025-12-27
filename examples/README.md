# Stock Analysis Examples

This directory contains example scripts demonstrating how to use the stock analysis system.

## Available Examples

### `analyze_stock.py`

Demonstrates programmatic usage of the stock analysis agent.

**Usage:**
```bash
# Make sure you have your .env file configured with API keys
uv run python examples/analyze_stock.py
```

**Example queries:**
- "Should I invest in Tesla (TSLA)?"
- "What's your analysis on Apple stock?"
- "Analyze NVDA focusing on AI growth prospects"

## Using with Deep Agents UI

For a full UI experience:

1. **Start the backend:**
   ```bash
   langgraph dev
   ```

2. **Set up the UI** (in a separate terminal):
   ```bash
   git clone https://github.com/langchain-ai/deep-agents-ui.git
   cd deep-agents-ui
   npm install
   # Create .env.local with:
   # NEXT_PUBLIC_DEPLOYMENT_URL="http://127.0.0.1:2024"
   # NEXT_PUBLIC_AGENT_ID=research
   npm run dev
   ```

3. **Open the UI:**
   Navigate to `http://localhost:3000` and start chatting with the stock analysis agent.

## How It Works

The system uses the **deepagents** framework with specialized subagents:

1. **Main Orchestrator** - Coordinates the workflow and delegates tasks
2. **Fundamental Analyst** - Analyzes valuation, financial health, business quality
3. **Technical Analyst** - Analyzes price trends, indicators, SEC filings
4. **Risk Analyst** - Assesses investment risks across multiple dimensions
5. **Summarizer** - Synthesizes all analyses into comprehensive report
6. **Editor** - Reviews report quality and provides feedback

The main agent uses the built-in `task()` tool to delegate work to specialist subagents, keeping context clean and enabling parallel execution.

## Environment Variables

Required in your `.env` file:

```bash
ANTHROPIC_API_KEY=your_anthropic_key_here
TAVILY_API_KEY=your_tavily_key_here
DEFAULT_MODEL=claude-3-5-sonnet-20241022
```

## Workflow

1. User submits a stock analysis query
2. Orchestrator validates the query and extracts company/ticker
3. Delegates to specialist analysts (fundamental, technical, risk) in parallel
4. Synthesizer creates comprehensive report with BUY/HOLD/SELL recommendation
5. Editor reviews for quality and requests refinement if needed
6. Final approved report delivered to user

## Adding Custom Examples

Feel free to add your own example scripts to this directory. Common patterns:

- Single stock analysis
- Multiple stock comparison
- Sector analysis
- Portfolio review
- Custom analysis with specific focus areas
