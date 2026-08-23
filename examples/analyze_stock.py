"""
Example script demonstrating how to use the stock analysis system.

This script shows how to invoke the stock analysis agent programmatically
without the Deep Agents UI.

Usage:
    uv run python examples/analyze_stock.py
"""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from stock_analysis.orchestrator import stock_analysis
from stock_analysis.utils.config import get_config
from stock_analysis.utils.langfuse_tracing import shutdown_langfuse_tracing


async def analyze_stock(query: str) -> None:
    """
    Analyze a stock using the multi-agent system.

    Args:
        query: User query about a stock (e.g., "Should I invest in Tesla?")
    """
    print(f"\n{'='*80}")
    print("STOCK ANALYSIS REQUEST")
    print(f"{'='*80}")
    print(f"Query: {query}\n")

    try:
        # Invoke the stock analysis agent
        result = await stock_analysis.ainvoke({
            "messages": [{"role": "user", "content": query}]
        })

        # Extract the final response
        final_message = result["messages"][-1]

        print(f"\n{'='*80}")
        print("ANALYSIS RESULT")
        print(f"{'='*80}\n")
        print(final_message.content)
        print(f"\n{'='*80}\n")

    except Exception as e:
        print(f"\n❌ Error during analysis: {str(e)}\n")
        raise


async def main():
    """Run example stock analyses."""
    try:
        # Example 1: Tesla analysis
        await analyze_stock("Should I invest in Tesla (TSLA)?")

        # Uncomment to run more examples:

        # Example 2: Apple analysis
        await analyze_stock("What's your analysis on Apple stock(AAPL)?")

        # Example 3: With specific focus
        await analyze_stock("Analyze NVDA focusing on AI growth prospects")

        # Example 4: Invalid query (to test validation)
        await analyze_stock("What's the weather today?")
    finally:
        shutdown_langfuse_tracing(get_config())


if __name__ == "__main__":
    asyncio.run(main())
