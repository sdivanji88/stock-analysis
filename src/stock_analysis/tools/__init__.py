"""Tools available to agents for stock analysis."""

from stock_analysis.tools.analyze_financial_statement import FinancialStatementTool
from stock_analysis.tools.get_stock_price import StockPriceTool
from stock_analysis.tools.search_financial_news import FinancialNewsTool
from stock_analysis.tools.search_market_trends import MarketTrendsTool
from stock_analysis.tools.web_search import WebSearchTool

__all__ = [
    "WebSearchTool",
    "StockPriceTool",
    "FinancialStatementTool",
    "FinancialNewsTool",
    "MarketTrendsTool",
]
