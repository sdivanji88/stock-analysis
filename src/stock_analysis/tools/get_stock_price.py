"""
Stock price and fundamental data retrieval tool.

Design rationale: This tool provides a simple interface for retrieving current stock
price and key fundamental metrics (P/E ratio, market cap, etc.). The implementation
uses Yahoo Finance data, hiding the complexity of data retrieval and formatting.

Used primarily by the Fundamental Analyst agent.
"""

import logging
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field

from stock_analysis.utils.cache import ToolCache

logger = logging.getLogger(__name__)


class StockData(BaseModel):
    """
    Stock price and fundamental data.

    This model contains the key financial metrics needed for fundamental analysis.
    """

    ticker: str = Field(description="Stock ticker symbol")
    company_name: str = Field(description="Company name")
    current_price: Optional[float] = Field(
        default=None, description="Current stock price"
    )
    currency: str = Field(default="USD", description="Price currency")

    # Price metrics
    previous_close: Optional[float] = None
    open_price: Optional[float] = None
    day_high: Optional[float] = None
    day_low: Optional[float] = None
    week_52_high: Optional[float] = Field(default=None, alias="52_week_high")
    week_52_low: Optional[float] = Field(default=None, alias="52_week_low")

    # Volume metrics
    volume: Optional[int] = None
    average_volume: Optional[int] = None

    # Valuation metrics
    market_cap: Optional[float] = None
    pe_ratio: Optional[float] = Field(default=None, description="Price-to-Earnings ratio")
    forward_pe: Optional[float] = Field(
        default=None, description="Forward Price-to-Earnings ratio"
    )
    peg_ratio: Optional[float] = Field(
        default=None, description="Price/Earnings to Growth ratio"
    )
    price_to_book: Optional[float] = Field(default=None, description="Price-to-Book ratio")
    price_to_sales: Optional[float] = Field(
        default=None, description="Price-to-Sales ratio"
    )

    # Profitability metrics
    profit_margin: Optional[float] = None
    operating_margin: Optional[float] = None
    roe: Optional[float] = Field(default=None, description="Return on Equity")
    roa: Optional[float] = Field(default=None, description="Return on Assets")

    # Financial health
    debt_to_equity: Optional[float] = None
    current_ratio: Optional[float] = None
    quick_ratio: Optional[float] = None
    free_cash_flow: Optional[float] = None

    # Dividend information
    dividend_yield: Optional[float] = None
    dividend_rate: Optional[float] = None
    payout_ratio: Optional[float] = None

    # Growth metrics
    revenue_growth: Optional[float] = None
    earnings_growth: Optional[float] = None

    # Other info
    beta: Optional[float] = Field(
        default=None, description="Stock beta (volatility relative to market)"
    )
    analyst_target_price: Optional[float] = None
    analyst_recommendation: Optional[str] = None

    # Metadata
    last_updated: datetime = Field(
        default_factory=datetime.utcnow, description="When this data was retrieved"
    )
    data_source: str = Field(default="yahoo_finance", description="Source of the data")

    class Config:
        populate_by_name = True


class StockPriceTool:
    """
    Tool for retrieving stock price and fundamental data.

    This tool provides current market data and key financial metrics for stocks.
    It uses publicly available data sources and handles errors gracefully.

    Usage:
        tool = StockPriceTool()
        data = await tool.get_stock_data("AAPL")
    """

    def __init__(self) -> None:
        """Initialize the stock price tool and its analysis-scoped cache."""
        # Note: yfinance will be imported here when needed
        # This allows the module to load even if yfinance isn't installed
        self._cache = ToolCache()

    async def get_stock_data(self, ticker: str) -> Optional[StockData]:
        """
        Get current stock price and fundamental data.

        Args:
            ticker: Stock ticker symbol (e.g., "AAPL", "TSLA")

        Returns:
            StockData: Stock data if successful, None if ticker not found or error occurs

        Design note: Returns None on error rather than raising exceptions, following
        the "define errors out of existence" principle. Callers can handle missing
        data gracefully without try-catch blocks.
        """
        if not ticker or not ticker.strip():
            logger.warning("Empty ticker provided")
            return None

        ticker = ticker.strip().upper()

        # Check cache first
        cached_data = self._cache.get("get_stock_data", ticker=ticker)
        if cached_data is not None:
            logger.info(f"Using cached stock data for {ticker}")
            return cached_data

        try:
            # Import yfinance here to avoid import errors if not installed
            try:
                import yfinance as yf
            except ImportError:
                logger.error(
                    "yfinance library not installed. "
                    "Install with: uv add yfinance"
                )
                return None

            logger.info(f"Fetching stock data for ticker: {ticker}")

            # Fetch ticker info - wrapped in asyncio.to_thread to avoid blocking ASGI event loop
            # yfinance makes synchronous network calls and file system operations (os.mkdir)
            import asyncio
            stock = yf.Ticker(ticker)
            info = await asyncio.to_thread(lambda: stock.info)

            # Check if ticker is valid
            if not info or "currentPrice" not in info and "regularMarketPrice" not in info:
                logger.warning(f"No data found for ticker: {ticker}")
                return None

            # Extract data with fallbacks
            stock_data = StockData(
                ticker=ticker,
                company_name=info.get("longName", info.get("shortName", ticker)),
                current_price=info.get("currentPrice") or info.get("regularMarketPrice"),
                currency=info.get("currency", "USD"),
                # Price metrics
                previous_close=info.get("previousClose"),
                open_price=info.get("open") or info.get("regularMarketOpen"),
                day_high=info.get("dayHigh") or info.get("regularMarketDayHigh"),
                day_low=info.get("dayLow") or info.get("regularMarketDayLow"),
                week_52_high=info.get("fiftyTwoWeekHigh"),
                week_52_low=info.get("fiftyTwoWeekLow"),
                # Volume
                volume=info.get("volume") or info.get("regularMarketVolume"),
                average_volume=info.get("averageVolume"),
                # Valuation
                market_cap=info.get("marketCap"),
                pe_ratio=info.get("trailingPE"),
                forward_pe=info.get("forwardPE"),
                peg_ratio=info.get("pegRatio"),
                price_to_book=info.get("priceToBook"),
                price_to_sales=info.get("priceToSalesTrailing12Months"),
                # Profitability
                profit_margin=info.get("profitMargins"),
                operating_margin=info.get("operatingMargins"),
                roe=info.get("returnOnEquity"),
                roa=info.get("returnOnAssets"),
                # Financial health
                debt_to_equity=info.get("debtToEquity"),
                current_ratio=info.get("currentRatio"),
                quick_ratio=info.get("quickRatio"),
                free_cash_flow=info.get("freeCashflow"),
                # Dividends
                dividend_yield=info.get("dividendYield"),
                dividend_rate=info.get("dividendRate"),
                payout_ratio=info.get("payoutRatio"),
                # Growth
                revenue_growth=info.get("revenueGrowth"),
                earnings_growth=info.get("earningsGrowth"),
                # Other
                beta=info.get("beta"),
                analyst_target_price=info.get("targetMeanPrice"),
                analyst_recommendation=info.get("recommendationKey"),
            )

            logger.info(
                f"Successfully retrieved data for {stock_data.company_name} ({ticker}): "
                f"${stock_data.current_price}"
            )

            # Cache the result
            self._cache.set("get_stock_data", stock_data, ticker=ticker)

            return stock_data

        except Exception as e:
            logger.error(
                f"Error fetching stock data for {ticker}: {str(e)}", exc_info=True
            )
            return None

    def format_stock_data(self, data: StockData) -> str:
        """
        Format stock data into a readable markdown string.

        Args:
            data: StockData object

        Returns:
            str: Markdown-formatted stock data

        Design note: This helper makes it easy for agents to include stock data
        in their reports with consistent formatting.
        """

        def fmt(value: Optional[float], prefix: str = "", suffix: str = "") -> str:
            """Format a numeric value with optional prefix/suffix."""
            if value is None:
                return "N/A"
            return f"{prefix}{value:,.2f}{suffix}"

        def fmt_large(value: Optional[float]) -> str:
            """Format large numbers (like market cap) with B/M suffixes."""
            if value is None:
                return "N/A"
            if value >= 1_000_000_000_000:
                return f"${value / 1_000_000_000_000:.2f}T"
            elif value >= 1_000_000_000:
                return f"${value / 1_000_000_000:.2f}B"
            elif value >= 1_000_000:
                return f"${value / 1_000_000:.2f}M"
            else:
                return f"${value:,.2f}"

        md = f"""## {data.company_name} ({data.ticker})

### Price Information
- **Current Price**: {fmt(data.current_price, "$")}
- **Previous Close**: {fmt(data.previous_close, "$")}
- **Open**: {fmt(data.open_price, "$")}
- **Day Range**: {fmt(data.day_low, "$")} - {fmt(data.day_high, "$")}
- **52-Week Range**: {fmt(data.week_52_low, "$")} - {fmt(data.week_52_high, "$")}

### Valuation Metrics
- **Market Cap**: {fmt_large(data.market_cap)}
- **P/E Ratio**: {fmt(data.pe_ratio)}
- **Forward P/E**: {fmt(data.forward_pe)}
- **PEG Ratio**: {fmt(data.peg_ratio)}
- **Price/Book**: {fmt(data.price_to_book)}
- **Price/Sales**: {fmt(data.price_to_sales)}

### Profitability
- **Profit Margin**: {fmt(data.profit_margin, "", "%") if data.profit_margin else "N/A"}
- **Operating Margin**: {fmt(data.operating_margin, "", "%") if data.operating_margin else "N/A"}
- **ROE**: {fmt(data.roe, "", "%") if data.roe else "N/A"}
- **ROA**: {fmt(data.roa, "", "%") if data.roa else "N/A"}

### Financial Health
- **Debt/Equity**: {fmt(data.debt_to_equity)}
- **Current Ratio**: {fmt(data.current_ratio)}
- **Quick Ratio**: {fmt(data.quick_ratio)}
- **Free Cash Flow**: {fmt_large(data.free_cash_flow)}

### Growth & Risk
- **Revenue Growth**: {fmt(data.revenue_growth, "", "%") if data.revenue_growth else "N/A"}
- **Earnings Growth**: {fmt(data.earnings_growth, "", "%") if data.earnings_growth else "N/A"}
- **Beta**: {fmt(data.beta)}

### Analyst Data
- **Target Price**: {fmt(data.analyst_target_price, "$")}
- **Recommendation**: {data.analyst_recommendation or "N/A"}

*Data retrieved from {data.data_source} on {data.last_updated.strftime("%Y-%m-%d %H:%M UTC")}*
"""
        return md
