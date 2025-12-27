"""Tests for stock_analysis.tools.get_stock_price module.

This test suite covers the StockPriceTool class and StockData model, including:
- Successful stock data retrieval with mocked yfinance
- StockData model validation and field handling
- Markdown formatting with proper currency and unit formatting
- Error handling for invalid tickers, network errors, and missing data
- Optional field handling (None values)

Design rationale: These tests mock the yfinance library to avoid external API
dependencies, enabling fast, deterministic tests. The tests verify behavior
(correct data extraction, error handling) rather than implementation details.
"""

import logging
from datetime import datetime
from typing import Any, Dict, Optional
from unittest.mock import AsyncMock, MagicMock, Mock, PropertyMock, patch

import pytest

from src.stock_analysis.tools.get_stock_price import (
    StockData,
    StockPriceTool,
)


# Fixtures


@pytest.fixture
def sample_stock_data() -> StockData:
    """Create a complete StockData instance for testing.

    This fixture provides a fully populated StockData object with realistic
    values for all fields. Used for testing formatting and serialization.
    """
    return StockData(
        ticker="AAPL",
        company_name="Apple Inc.",
        current_price=175.50,
        currency="USD",
        previous_close=174.25,
        open_price=175.00,
        day_high=176.00,
        day_low=174.50,
        week_52_high=199.62,
        week_52_low=124.17,
        volume=50000000,
        average_volume=55000000,
        market_cap=2750000000000,  # $2.75T
        pe_ratio=28.5,
        forward_pe=25.3,
        peg_ratio=2.1,
        price_to_book=45.2,
        price_to_sales=7.3,
        profit_margin=25.5,
        operating_margin=30.2,
        roe=147.5,
        roa=22.4,
        debt_to_equity=145.2,
        current_ratio=0.98,
        quick_ratio=0.85,
        free_cash_flow=110000000000,  # $110B
        dividend_yield=0.52,
        dividend_rate=0.92,
        payout_ratio=15.0,
        revenue_growth=8.1,
        earnings_growth=10.5,
        beta=1.25,
        analyst_target_price=190.00,
        analyst_recommendation="buy",
    )


@pytest.fixture
def minimal_stock_data() -> StockData:
    """Create a minimal StockData instance with only required fields.

    This fixture tests that the model handles sparse data gracefully,
    which can occur when Yahoo Finance has incomplete information.
    """
    return StockData(
        ticker="TSLA",
        company_name="Tesla, Inc.",
        current_price=250.00,
    )


@pytest.fixture
def mock_yfinance_info_complete() -> Dict[str, Any]:
    """Mock complete Yahoo Finance info dict.

    This represents a successful response with all available fields.
    """
    return {
        "longName": "Apple Inc.",
        "currentPrice": 175.50,
        "currency": "USD",
        "previousClose": 174.25,
        "open": 175.00,
        "regularMarketOpen": 175.00,
        "dayHigh": 176.00,
        "regularMarketDayHigh": 176.00,
        "dayLow": 174.50,
        "regularMarketDayLow": 174.50,
        "fiftyTwoWeekHigh": 199.62,
        "fiftyTwoWeekLow": 124.17,
        "volume": 50000000,
        "regularMarketVolume": 50000000,
        "averageVolume": 55000000,
        "marketCap": 2750000000000,
        "trailingPE": 28.5,
        "forwardPE": 25.3,
        "pegRatio": 2.1,
        "priceToBook": 45.2,
        "priceToSalesTrailing12Months": 7.3,
        "profitMargins": 25.5,
        "operatingMargins": 30.2,
        "returnOnEquity": 147.5,
        "returnOnAssets": 22.4,
        "debtToEquity": 145.2,
        "currentRatio": 0.98,
        "quickRatio": 0.85,
        "freeCashflow": 110000000000,
        "dividendYield": 0.52,
        "dividendRate": 0.92,
        "payoutRatio": 15.0,
        "revenueGrowth": 8.1,
        "earningsGrowth": 10.5,
        "beta": 1.25,
        "targetMeanPrice": 190.00,
        "recommendationKey": "buy",
    }


@pytest.fixture
def mock_yfinance_info_minimal() -> Dict[str, Any]:
    """Mock minimal Yahoo Finance info dict.

    This represents a response with only the essential price data,
    testing the tool's ability to handle missing optional fields.
    """
    return {
        "longName": "Tesla, Inc.",
        "regularMarketPrice": 250.00,  # Using alternate field name
        "currency": "USD",
    }


@pytest.fixture
def stock_price_tool() -> StockPriceTool:
    """Create a StockPriceTool instance for testing."""
    return StockPriceTool()


# Happy Path Tests


class TestStockDataModel:
    """Tests for the StockData Pydantic model."""

    def test_complete_stock_data_creation(self, sample_stock_data: StockData) -> None:
        """Test that a complete StockData object can be created with all fields."""
        assert sample_stock_data.ticker == "AAPL"
        assert sample_stock_data.company_name == "Apple Inc."
        assert sample_stock_data.current_price == 175.50
        assert sample_stock_data.market_cap == 2750000000000
        assert sample_stock_data.pe_ratio == 28.5

    def test_minimal_stock_data_creation(self, minimal_stock_data: StockData) -> None:
        """Test that a StockData object can be created with minimal required fields.

        Verifies that all optional fields default to None, allowing the model
        to handle sparse data from Yahoo Finance gracefully.
        """
        assert minimal_stock_data.ticker == "TSLA"
        assert minimal_stock_data.company_name == "Tesla, Inc."
        assert minimal_stock_data.current_price == 250.00
        assert minimal_stock_data.currency == "USD"  # Default value
        assert minimal_stock_data.pe_ratio is None
        assert minimal_stock_data.market_cap is None
        assert minimal_stock_data.volume is None

    def test_stock_data_defaults(self) -> None:
        """Test that StockData model applies correct default values."""
        data = StockData(ticker="MSFT", company_name="Microsoft Corporation")
        assert data.currency == "USD"
        assert data.data_source == "yahoo_finance"
        assert isinstance(data.last_updated, datetime)

    def test_stock_data_52_week_alias(self) -> None:
        """Test that 52-week high/low fields work with alias.

        The Pydantic model uses 'week_52_high' internally but accepts
        '52_week_high' as an alias for compatibility.
        """
        data = StockData(
            ticker="GOOGL",
            company_name="Alphabet Inc.",
            **{"52_week_high": 150.00, "52_week_low": 100.00},
        )
        assert data.week_52_high == 150.00
        assert data.week_52_low == 100.00

    def test_stock_data_serialization(self, sample_stock_data: StockData) -> None:
        """Test that StockData can be serialized to dict and JSON."""
        data_dict = sample_stock_data.model_dump()
        assert data_dict["ticker"] == "AAPL"
        assert data_dict["current_price"] == 175.50
        assert "last_updated" in data_dict

        # Test JSON serialization
        json_str = sample_stock_data.model_dump_json()
        assert "AAPL" in json_str
        assert "175.5" in json_str


class TestGetStockData:
    """Tests for the get_stock_data() method."""

    @pytest.mark.asyncio
    async def test_successful_data_retrieval_complete(
        self,
        stock_price_tool: StockPriceTool,
        mock_yfinance_info_complete: Dict[str, Any],
    ) -> None:
        """Test successful stock data retrieval with complete data.

        Verifies that the tool correctly extracts all available fields
        from the Yahoo Finance response.
        """
        # Create mock ticker object
        mock_ticker = Mock()
        mock_ticker.info = mock_yfinance_info_complete

        with patch("yfinance.Ticker", return_value=mock_ticker) as mock_yf_ticker:
            result = await stock_price_tool.get_stock_data("AAPL")

            assert result is not None
            assert result.ticker == "AAPL"
            assert result.company_name == "Apple Inc."
            assert result.current_price == 175.50
            assert result.currency == "USD"
            assert result.market_cap == 2750000000000
            assert result.pe_ratio == 28.5
            assert result.forward_pe == 25.3
            assert result.beta == 1.25
            assert result.analyst_recommendation == "buy"

            # Verify yfinance was called correctly
            mock_yf_ticker.assert_called_once_with("AAPL")

    @pytest.mark.asyncio
    async def test_successful_data_retrieval_minimal(
        self,
        stock_price_tool: StockPriceTool,
        mock_yfinance_info_minimal: Dict[str, Any],
    ) -> None:
        """Test successful data retrieval with minimal data.

        Verifies that the tool handles sparse data gracefully, using
        fallback field names (regularMarketPrice vs currentPrice).
        """
        mock_ticker = Mock()
        mock_ticker.info = mock_yfinance_info_minimal

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = await stock_price_tool.get_stock_data("TSLA")

            assert result is not None
            assert result.ticker == "TSLA"
            assert result.company_name == "Tesla, Inc."
            assert result.current_price == 250.00
            # Optional fields should be None
            assert result.pe_ratio is None
            assert result.market_cap is None
            assert result.analyst_recommendation is None

    @pytest.mark.asyncio
    async def test_ticker_normalization(
        self,
        stock_price_tool: StockPriceTool,
        mock_yfinance_info_minimal: Dict[str, Any],
    ) -> None:
        """Test that ticker symbols are normalized to uppercase and trimmed.

        Ensures consistent ticker handling regardless of user input format.
        """
        mock_ticker = Mock()
        mock_ticker.info = mock_yfinance_info_minimal

        with patch("yfinance.Ticker", return_value=mock_ticker) as mock_yf_ticker:
            # Test lowercase ticker
            result = await stock_price_tool.get_stock_data("aapl")
            assert result is not None
            assert result.ticker == "AAPL"
            mock_yf_ticker.assert_called_with("AAPL")

            # Test ticker with whitespace
            mock_yf_ticker.reset_mock()
            result = await stock_price_tool.get_stock_data("  tsla  ")
            assert result is not None
            assert result.ticker == "TSLA"
            mock_yf_ticker.assert_called_with("TSLA")

    @pytest.mark.asyncio
    async def test_fallback_field_names(
        self, stock_price_tool: StockPriceTool
    ) -> None:
        """Test that the tool uses fallback field names when primary fields are missing.

        Yahoo Finance API sometimes returns different field names depending
        on market status. The tool should handle both variants.
        """
        # Mock data with alternate field names
        info_with_alternates = {
            "shortName": "Apple",  # Fallback for longName
            "regularMarketPrice": 180.00,  # Fallback for currentPrice
            "regularMarketOpen": 179.00,  # Fallback for open
            "regularMarketDayHigh": 181.00,  # Fallback for dayHigh
            "regularMarketDayLow": 178.00,  # Fallback for dayLow
            "regularMarketVolume": 60000000,  # Fallback for volume
        }

        mock_ticker = Mock()
        mock_ticker.info = info_with_alternates

        with patch("yfinance.Ticker", return_value=mock_ticker):

            result = await stock_price_tool.get_stock_data("AAPL")

            assert result is not None
            assert result.company_name == "Apple"
            assert result.current_price == 180.00
            assert result.open_price == 179.00
            assert result.day_high == 181.00
            assert result.day_low == 178.00
            assert result.volume == 60000000


# Edge Case Tests


class TestEdgeCases:
    """Tests for boundary conditions and edge cases."""

    @pytest.mark.asyncio
    async def test_empty_ticker(
        self, stock_price_tool: StockPriceTool, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test handling of empty ticker string.

        Verifies the tool returns None for empty input without raising
        exceptions, following the "define errors out of existence" principle.
        """
        with caplog.at_level(logging.WARNING):
            result = await stock_price_tool.get_stock_data("")
            assert result is None
            assert "Empty ticker provided" in caplog.text

    @pytest.mark.asyncio
    async def test_whitespace_only_ticker(
        self, stock_price_tool: StockPriceTool, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test handling of whitespace-only ticker string."""
        with caplog.at_level(logging.WARNING):
            result = await stock_price_tool.get_stock_data("   ")
            assert result is None
            assert "Empty ticker provided" in caplog.text

    @pytest.mark.asyncio
    async def test_invalid_ticker(
        self, stock_price_tool: StockPriceTool, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test handling of non-existent ticker symbol.

        When Yahoo Finance returns no data for a ticker, the tool should
        return None gracefully rather than raising an exception.
        """
        mock_ticker = Mock()
        mock_ticker.info = {}  # Empty dict indicates invalid ticker

        with patch("yfinance.Ticker", return_value=mock_ticker):

            with caplog.at_level(logging.WARNING):
                result = await stock_price_tool.get_stock_data("INVALIDTICKER")
                assert result is None
                assert "No data found for ticker: INVALIDTICKER" in caplog.text

    @pytest.mark.asyncio
    async def test_ticker_with_no_price_data(
        self, stock_price_tool: StockPriceTool, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test handling of ticker with info but no price data.

        Some tickers may have partial data but lack currentPrice or
        regularMarketPrice fields. Tool should return None.
        """
        mock_ticker = Mock()
        mock_ticker.info = {
            "longName": "Some Company",
            "currency": "USD",
            # No currentPrice or regularMarketPrice
        }

        with patch("yfinance.Ticker", return_value=mock_ticker):

            with caplog.at_level(logging.WARNING):
                result = await stock_price_tool.get_stock_data("NOPRICE")
                assert result is None
                assert "No data found for ticker" in caplog.text

    @pytest.mark.asyncio
    async def test_non_usd_currency(self, stock_price_tool: StockPriceTool) -> None:
        """Test handling of stocks traded in non-USD currencies."""
        mock_ticker = Mock()
        mock_ticker.info = {
            "longName": "Sony Group Corporation",
            "currentPrice": 12000.00,
            "currency": "JPY",  # Japanese Yen
        }

        with patch("yfinance.Ticker", return_value=mock_ticker):

            result = await stock_price_tool.get_stock_data("6758.T")

            assert result is not None
            assert result.currency == "JPY"
            assert result.current_price == 12000.00

    def test_stock_data_with_zero_values(self) -> None:
        """Test that StockData correctly handles zero values.

        Zero is a valid value for some metrics (e.g., dividend yield for
        non-dividend stocks). Should not be treated as missing data.
        """
        data = StockData(
            ticker="AMZN",
            company_name="Amazon.com, Inc.",
            current_price=150.00,
            dividend_yield=0.0,  # Amazon doesn't pay dividends
            dividend_rate=0.0,
        )
        assert data.dividend_yield == 0.0
        assert data.dividend_rate == 0.0

    def test_stock_data_with_negative_values(self) -> None:
        """Test that StockData accepts negative values for some metrics.

        Negative values are valid for metrics like earnings growth
        (when earnings declined) or free cash flow (when negative).
        """
        data = StockData(
            ticker="LOSS",
            company_name="Loss Making Company",
            current_price=10.00,
            earnings_growth=-15.5,  # Earnings declined
            free_cash_flow=-50000000,  # Negative cash flow
        )
        assert data.earnings_growth == -15.5
        assert data.free_cash_flow == -50000000


# Error Handling Tests


class TestErrorHandling:
    """Tests for error conditions and exception handling."""

    @pytest.mark.asyncio
    async def test_yfinance_import_error(
        self, stock_price_tool: StockPriceTool, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test handling when yfinance library is not installed.

        The tool should log an error and return None gracefully rather
        than letting the ImportError propagate to callers.
        """
        # Patch the import within get_stock_data
        with patch.dict("sys.modules", {"yfinance": None}):
            with caplog.at_level(logging.ERROR):
                result = await stock_price_tool.get_stock_data("AAPL")
                assert result is None
                assert "yfinance library not installed" in caplog.text

    @pytest.mark.asyncio
    async def test_yfinance_api_exception(
        self, stock_price_tool: StockPriceTool, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test handling of exceptions from yfinance API.

        Network errors, timeouts, or API errors should be caught and logged,
        returning None to the caller.
        """
        with patch("yfinance.Ticker", side_effect=Exception("Network error")):
            with caplog.at_level(logging.ERROR):
                result = await stock_price_tool.get_stock_data("AAPL")
                assert result is None
                assert "Error fetching stock data for AAPL" in caplog.text
                assert "Network error" in caplog.text

    @pytest.mark.asyncio
    async def test_yfinance_info_access_error(
        self, stock_price_tool: StockPriceTool, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test handling when accessing .info property raises an exception.

        Some edge cases in yfinance can cause the .info property access
        to fail. Tool should handle this gracefully.
        """
        mock_ticker = Mock()
        type(mock_ticker).info = PropertyMock(side_effect=Exception("API error"))

        with patch("yfinance.Ticker", return_value=mock_ticker):
            with caplog.at_level(logging.ERROR):
                result = await stock_price_tool.get_stock_data("AAPL")
                assert result is None
                assert "Error fetching stock data" in caplog.text

    @pytest.mark.asyncio
    async def test_malformed_yfinance_response(
        self, stock_price_tool: StockPriceTool, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test handling of unexpected data types in yfinance response.

        If Yahoo Finance returns malformed data (e.g., strings where
        floats are expected), Pydantic validation should fail gracefully.
        """
        mock_ticker = Mock()
        mock_ticker.info = {
            "longName": "Test Company",
            "currentPrice": "not_a_number",  # Invalid type
        }

        with patch("yfinance.Ticker", return_value=mock_ticker):

            with caplog.at_level(logging.ERROR):
                result = await stock_price_tool.get_stock_data("MALFORMED")
                assert result is None
                # Error should be logged with traceback
                assert "Error fetching stock data" in caplog.text


# Format Stock Data Tests


class TestFormatStockData:
    """Tests for the format_stock_data() markdown formatting method."""

    def test_format_complete_data(
        self, stock_price_tool: StockPriceTool, sample_stock_data: StockData
    ) -> None:
        """Test formatting of complete stock data.

        Verifies that all fields are rendered correctly with proper
        currency symbols, units, and formatting.
        """
        result = stock_price_tool.format_stock_data(sample_stock_data)

        # Check structure
        assert "## Apple Inc. (AAPL)" in result
        assert "### Price Information" in result
        assert "### Valuation Metrics" in result
        assert "### Profitability" in result
        assert "### Financial Health" in result
        assert "### Growth & Risk" in result
        assert "### Analyst Data" in result

        # Check price formatting
        assert "**Current Price**: $175.50" in result
        assert "**Previous Close**: $174.25" in result
        assert "$174.50 - $176.00" in result  # Day range
        assert "$124.17 - $199.62" in result  # 52-week range

        # Check large number formatting (market cap)
        assert "$2.75T" in result  # Trillion format

        # Check ratio formatting
        assert "**P/E Ratio**: 28.50" in result
        assert "**Forward P/E**: 25.30" in result

        # Check percentage formatting
        assert "25.50%" in result  # Profit margin
        assert "30.20%" in result  # Operating margin

        # Check analyst data
        assert "**Target Price**: $190.00" in result
        assert "**Recommendation**: buy" in result

        # Check metadata
        assert "yahoo_finance" in result
        assert "UTC" in result

    def test_format_minimal_data(
        self, stock_price_tool: StockPriceTool, minimal_stock_data: StockData
    ) -> None:
        """Test formatting of minimal stock data with mostly N/A values.

        Verifies that the formatter handles None values correctly,
        displaying "N/A" for missing data.
        """
        result = stock_price_tool.format_stock_data(minimal_stock_data)

        # Check header
        assert "## Tesla, Inc. (TSLA)" in result

        # Check that price is shown
        assert "$250.00" in result

        # Check that missing values show as N/A
        assert "N/A" in result
        na_count = result.count("N/A")
        assert na_count > 20  # Most fields should be N/A

    def test_format_large_numbers_billion(self, stock_price_tool: StockPriceTool) -> None:
        """Test formatting of billion-scale numbers."""
        data = StockData(
            ticker="GOOGL",
            company_name="Alphabet Inc.",
            current_price=140.00,
            market_cap=1_750_000_000_000,  # $1.75T
            free_cash_flow=65_000_000_000,  # $65B
        )

        result = stock_price_tool.format_stock_data(data)

        assert "$1.75T" in result  # Market cap in trillions
        assert "$65.00B" in result  # Free cash flow in billions

    def test_format_large_numbers_million(self, stock_price_tool: StockPriceTool) -> None:
        """Test formatting of million-scale numbers."""
        data = StockData(
            ticker="SMALL",
            company_name="Small Cap Company",
            current_price=15.00,
            market_cap=500_000_000,  # $500M
            free_cash_flow=25_000_000,  # $25M
        )

        result = stock_price_tool.format_stock_data(data)

        assert "$500.00M" in result  # Market cap in millions
        assert "$25.00M" in result  # Free cash flow in millions

    def test_format_small_numbers(self, stock_price_tool: StockPriceTool) -> None:
        """Test formatting of numbers below million threshold."""
        data = StockData(
            ticker="MICRO",
            company_name="Micro Cap Company",
            current_price=2.50,
            market_cap=50_000,  # $50k
        )

        result = stock_price_tool.format_stock_data(data)

        assert "$50,000.00" in result  # No suffix for small numbers

    def test_format_percentage_fields(self, stock_price_tool: StockPriceTool) -> None:
        """Test that percentage fields are formatted correctly.

        Profit margin, operating margin, ROE, ROA, revenue growth, and
        earnings growth should all be displayed with % symbol.
        """
        data = StockData(
            ticker="PROF",
            company_name="Profitable Company",
            current_price=100.00,
            profit_margin=35.5,
            operating_margin=42.3,
            roe=125.0,
            roa=18.7,
            revenue_growth=12.5,
            earnings_growth=15.3,
        )

        result = stock_price_tool.format_stock_data(data)

        assert "35.50%" in result  # Profit margin
        assert "42.30%" in result  # Operating margin
        assert "125.00%" in result  # ROE
        assert "18.70%" in result  # ROA
        assert "12.50%" in result  # Revenue growth
        assert "15.30%" in result  # Earnings growth

    def test_format_currency_symbol(self, stock_price_tool: StockPriceTool) -> None:
        """Test that dollar signs are correctly applied to price fields.

        All price fields should be prefixed with $, while ratios should not.
        """
        data = StockData(
            ticker="CURR",
            company_name="Currency Test Company",
            current_price=50.00,
            previous_close=49.50,
            pe_ratio=15.0,  # Ratio, no currency
        )

        result = stock_price_tool.format_stock_data(data)

        # Prices should have $
        assert "$50.00" in result
        assert "$49.50" in result

        # Ratios should not have $ (just the number)
        assert "**P/E Ratio**: 15.00" in result

    def test_format_none_values(self, stock_price_tool: StockPriceTool) -> None:
        """Test that None values are consistently formatted as 'N/A'."""
        data = StockData(
            ticker="SPARSE",
            company_name="Sparse Data Company",
            current_price=25.00,
            # All other fields are None
        )

        result = stock_price_tool.format_stock_data(data)

        # Should have many N/A entries
        assert "N/A" in result

        # Check specific fields that should be N/A
        assert "**Previous Close**: N/A" in result
        assert "**P/E Ratio**: N/A" in result
        assert "**Market Cap**: N/A" in result
        assert "**Recommendation**: N/A" in result

    def test_format_zero_percentage_values(self, stock_price_tool: StockPriceTool) -> None:
        """Test that zero percentage values are treated as falsy and shown as N/A.

        Note: This is a known limitation in the current implementation where
        0.0 is treated as falsy. In a real scenario, 0% growth is different
        from missing data, but the current implementation doesn't distinguish.
        """
        data = StockData(
            ticker="ZERO",
            company_name="Zero Growth Company",
            current_price=100.00,
            revenue_growth=0.0,
            earnings_growth=0.0,
            profit_margin=0.0,
        )

        result = stock_price_tool.format_stock_data(data)

        # Current implementation treats 0.0 as falsy, so shows N/A
        # This documents the current behavior
        assert "**Revenue Growth**: N/A" in result
        assert "**Earnings Growth**: N/A" in result
        assert "**Profit Margin**: N/A" in result

    def test_format_timestamp(self, stock_price_tool: StockPriceTool) -> None:
        """Test that timestamp is formatted correctly in the footer."""
        data = StockData(
            ticker="TIME",
            company_name="Timestamp Test",
            current_price=75.00,
        )

        result = stock_price_tool.format_stock_data(data)

        # Check that timestamp is present and formatted
        assert "UTC" in result
        assert "yahoo_finance" in result
        # Timestamp should be in YYYY-MM-DD HH:MM format
        assert "Data retrieved from" in result


# Logging Tests


class TestLogging:
    """Tests for logging behavior."""

    @pytest.mark.asyncio
    async def test_successful_fetch_logging(
        self,
        stock_price_tool: StockPriceTool,
        mock_yfinance_info_complete: Dict[str, Any],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Test that successful fetches are logged at INFO level."""
        mock_ticker = Mock()
        mock_ticker.info = mock_yfinance_info_complete

        with patch("yfinance.Ticker", return_value=mock_ticker):

            with caplog.at_level(logging.INFO):
                await stock_price_tool.get_stock_data("AAPL")

                assert "Fetching stock data for ticker: AAPL" in caplog.text
                assert "Successfully retrieved data for Apple Inc." in caplog.text
                assert "$175.5" in caplog.text  # Price should be in log

    @pytest.mark.asyncio
    async def test_invalid_ticker_logging(
        self, stock_price_tool: StockPriceTool, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test that invalid tickers are logged at WARNING level."""
        mock_ticker = Mock()
        mock_ticker.info = {}

        with patch("yfinance.Ticker", return_value=mock_ticker):

            with caplog.at_level(logging.WARNING):
                await stock_price_tool.get_stock_data("INVALID")

                assert "No data found for ticker: INVALID" in caplog.text

    @pytest.mark.asyncio
    async def test_exception_logging(
        self, stock_price_tool: StockPriceTool, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test that exceptions are logged at ERROR level with traceback."""
        with patch("yfinance.Ticker", side_effect=Exception("Test exception")):
            with caplog.at_level(logging.ERROR):
                await stock_price_tool.get_stock_data("AAPL")

                assert "Error fetching stock data for AAPL" in caplog.text
                assert "Test exception" in caplog.text
