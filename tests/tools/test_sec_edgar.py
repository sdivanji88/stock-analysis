"""Deterministic SEC metadata and digest tests; no test performs network I/O."""

import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from stock_analysis.tools.analyze_financial_statement import (
    DIGEST_MAX_CHARS,
    DIGEST_SECTION_MAX_CHARS,
    FinancialStatementTool,
)
from stock_analysis.tools.sec_edgar import (
    SecEdgarClient,
    SecFilingLookup,
    SecFilingSelection,
    is_canonical_archives_url,
)


class FixtureEdgarClient(SecEdgarClient):
    """Inject fixture JSON at the network boundary."""

    def __init__(self, payloads: dict[str, dict]) -> None:
        super().__init__(SimpleNamespace(timeout_seconds=1, sec_user_agent="Test test@example.com"))
        self.payloads = payloads

    async def _get_json(self, url: str) -> dict:
        return self.payloads[url]


def _payloads(ticker: str, cik: str, recent: dict) -> dict[str, dict]:
    return {
        "https://www.sec.gov/files/company_tickers.json": {"0": {"ticker": ticker, "cik_str": cik}},
        f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json": {"filings": {"recent": recent}},
    }


@pytest.mark.asyncio
async def test_aapl_default_selects_recent_10k_and_10q_with_canonical_urls() -> None:
    client = FixtureEdgarClient(_payloads("AAPL", "320193", {
        "form": ["8-K", "10-K", "10-Q"],
        "filingDate": ["2025-05-01", "2024-11-01", "2025-02-01"],
        "reportDate": ["2025-04-30", "2024-09-28", "2024-12-28"],
        "accessionNumber": ["0000320193-25-000001", "0000320193-24-000123", "0000320193-25-000045"],
        "primaryDocument": ["eightk.htm", "aapl-20240928.htm", "aapl-20241228.htm"],
    }))

    result = await client.select_filings("aapl", ["10-K", "10-Q"], 2)

    assert [filing.form for filing in result.filings] == ["10-Q", "10-K"]
    assert result.filings[0].cik == "0000320193"
    assert result.filings[0].url == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019325000045/aapl-20241228.htm"
    )


@pytest.mark.asyncio
async def test_nvda_10q_request_excludes_10k_and_accepts_amendments() -> None:
    client = FixtureEdgarClient(_payloads("NVDA", "1045810", {
        "form": ["10-K", "10-Q/A", "10-Q"],
        "filingDate": ["2025-03-01", "2025-01-15", "2024-12-01"],
        "reportDate": ["2025-01-26", "2024-10-27", "2024-10-27"],
        "accessionNumber": [
            "0001045810-25-000001",
            "0001045810-25-000002",
            "0001045810-24-000003",
        ],
        "primaryDocument": ["k.htm", "qa.htm", "q.htm"],
    }))

    result = await client.select_filings("NVDA", ["10-Q"], 5)

    assert [filing.form for filing in result.filings] == ["10-Q/A", "10-Q"]


@pytest.mark.asyncio
async def test_tsla_default_is_date_desc_and_reports_no_result_explicitly() -> None:
    client = FixtureEdgarClient(_payloads("TSLA", "1318605", {
        "form": ["10-K", "10-Q"],
        "filingDate": ["2025-01-29", "2025-04-22"],
        "reportDate": ["2024-12-31", "2025-03-31"],
        "accessionNumber": ["0001318605-25-000001", "0001318605-25-000002"],
        "primaryDocument": ["tsla-k.htm", "tsla-q.htm"],
    }))
    result = await client.select_filings("TSLA", ["10-K", "10-Q"], 5)
    assert [filing.form for filing in result.filings] == ["10-Q", "10-K"]

    no_results = await client.select_filings("TSLA", ["S-1"], 5)
    assert no_results.filings == []
    assert no_results.failures


@pytest.mark.asyncio
async def test_unmapped_issuer_returns_no_filings_without_a_fallback() -> None:
    client = FixtureEdgarClient({
        "https://www.sec.gov/files/company_tickers.json": {
            "0": {"ticker": "MSFT", "cik_str": "789019"}
        }
    })

    result = await client.select_filings("AAPL", ["10-K", "10-Q"], 2)

    assert result.filings == []
    assert result.failures == ["No SEC CIK found for ticker AAPL."]


@pytest.mark.asyncio
async def test_content_failure_is_partial_and_keeps_only_authorized_source() -> None:
    selected = SecFilingSelection(
        ticker="AAPL",
        form="10-Q",
        filed_date="2025-02-01",
        period_end="2024-12-28",
        cik="0000320193",
        accession_number="0000320193-25-000045",
        primary_document="aapl.htm",
        url="https://www.sec.gov/Archives/edgar/data/320193/000032019325000045/aapl.htm",
    )
    edgar_client = SimpleNamespace(
        select_filings=AsyncMock(return_value=SecFilingLookup(filings=[selected]))
    )
    tool = FinancialStatementTool.__new__(FinancialStatementTool)
    tool.edgar_client = edgar_client
    tool.fetch_filing_content = AsyncMock(return_value=None)

    result = await tool.get_recent_filings("AAPL")

    edgar_client.select_filings.assert_awaited_once_with("AAPL", ["10-K", "10-Q"], 5)
    tool.fetch_filing_content.assert_awaited_once_with(selected.url)
    assert [source.url for source in result.sources] == [selected.url]
    assert result.is_partial
    assert result.failures == [f"Content unavailable for {selected.url}."]


@pytest.mark.asyncio
async def test_corrupted_pdf_has_no_digest_and_one_explicit_content_failure() -> None:
    """A fixture-selected filing never exposes failed PDF content as a digest."""
    selected = SecFilingSelection(
        ticker="AAPL",
        form="10-Q",
        filed_date="2025-02-01",
        period_end="2024-12-28",
        cik="0000320193",
        accession_number="0000320193-25-000045",
        primary_document="aapl.pdf",
        url="https://www.sec.gov/Archives/edgar/data/320193/000032019325000045/aapl.pdf",
    )
    tool = FinancialStatementTool.__new__(FinancialStatementTool)
    tool.config = SimpleNamespace(timeout_seconds=1, sec_user_agent="Test test@example.com")
    tool.edgar_client = SimpleNamespace(
        select_filings=AsyncMock(return_value=SecFilingLookup(filings=[selected]))
    )
    response = Mock()
    response.url = selected.url
    response.content = b"not a PDF"
    response.headers = {"content-type": "application/pdf"}
    response.raise_for_status = Mock()
    client = AsyncMock()
    client.get.return_value = response

    with (
        patch("stock_analysis.tools.analyze_financial_statement.httpx.AsyncClient") as client_class,
        patch("pypdf.PdfReader", side_effect=ValueError("corrupted PDF")),
    ):
        client_class.return_value.__aenter__ = AsyncMock(return_value=client)
        client_class.return_value.__aexit__ = AsyncMock(return_value=None)
        result = await tool.get_recent_filings("AAPL", ["10-Q"], 1)

    assert [source.url for source in result.sources] == [selected.url]
    assert result.sources[0].summary is None
    assert result.failures == [f"Content unavailable for {selected.url}."]


def test_digest_uses_non_overlapping_bounded_sections() -> None:
    tool = FinancialStatementTool.__new__(FinancialStatementTool)
    content = (
        "ITEM 1A. RISK FACTORS\n" + "risk " * 500 +
        "ITEM 7. MANAGEMENT'S DISCUSSION\n" + "mda " * 500 +
        "CONSOLIDATED STATEMENTS OF CASH FLOWS\n" + "cash " * 500
    )
    digest = tool._digest_content(content)
    ranges = [
        (int(start), int(end))
        for start, end in re.findall(r"\[characters (\d+):(\d+)\]", digest)
    ]

    assert len(digest) <= DIGEST_MAX_CHARS
    assert digest.count("=== Risk Factors ") == 1
    assert digest.count("=== Management Discussion ") == 1
    assert digest.count("=== Cash Flow Statement ") == 1
    assert digest.index("=== Management Discussion ") > digest.index("=== Risk Factors ")
    assert ranges
    assert all(end - start <= DIGEST_SECTION_MAX_CHARS for start, end in ranges)
    assert all(
        previous[1] <= current[0]
        for previous, current in zip(ranges, ranges[1:], strict=False)
    )


def test_selected_source_preserves_sec_provenance_and_url() -> None:
    source = SecFilingSelection(
        ticker="TSLA", form="10-K", filed_date="2025-01-29", period_end="2024-12-31",
        cik="001318605", accession_number="0001318605-25-000001",
        primary_document="tsla-k.htm",
        url="https://www.sec.gov/Archives/edgar/data/1318605/000131860525000001/tsla-k.htm",
    ).to_source()
    assert source.url.endswith(source.primary_document or "")
    assert source.form == "10-K"
    assert source.cik == "0001318605"


@pytest.mark.asyncio
async def test_malicious_primary_document_is_rejected_before_archives_url_construction() -> None:
    client = FixtureEdgarClient(_payloads("AAPL", "320193", {
        "form": ["10-K"],
        "filingDate": ["2024-11-01"],
        "reportDate": ["2024-09-28"],
        "accessionNumber": ["0000320193-24-000123"],
        "primaryDocument": ["%2e%2e%2fsecret.htm"],
    }))

    result = await client.select_filings("AAPL", ["10-K"], 1)

    assert result.filings == []
    assert result.failures


@pytest.mark.asyncio
async def test_fetch_rejects_noncanonical_url_without_requesting_it() -> None:
    tool = FinancialStatementTool.__new__(FinancialStatementTool)
    tool.config = SimpleNamespace(timeout_seconds=1, sec_user_agent="Test test@example.com")

    result = await tool.fetch_filing_content("https://www.sec.gov/Archives/edgar/data/1/x.htm?x=1")

    assert result is None


def test_canonical_url_rejects_traversal_after_a_valid_archives_prefix() -> None:
    """A prefix match must not authorize path traversal beyond an accession directory."""
    traversal_url = (
        "https://www.sec.gov/Archives/edgar/data/1/"
        "000000000000000001/../untrusted.htm"
    )

    assert not is_canonical_archives_url(traversal_url)


@pytest.mark.asyncio
async def test_fetch_rejects_redirect_that_escapes_canonical_archives_url() -> None:
    tool = FinancialStatementTool.__new__(FinancialStatementTool)
    tool.config = SimpleNamespace(timeout_seconds=1, sec_user_agent="Test test@example.com")
    response = Mock()
    response.url = "https://example.com/filing.htm"
    response.headers = {"content-type": "text/html"}
    response.raise_for_status = Mock()
    client = AsyncMock()
    client.get.return_value = response

    with patch("stock_analysis.tools.analyze_financial_statement.httpx.AsyncClient") as client_class:
        client_class.return_value.__aenter__ = AsyncMock(return_value=client)
        client_class.return_value.__aexit__ = AsyncMock(return_value=None)

        result = await tool.fetch_filing_content(
            "https://www.sec.gov/Archives/edgar/data/1/000000000000000001/x.htm"
        )

    assert result is None
    client.get.assert_awaited_once_with(
        "https://www.sec.gov/Archives/edgar/data/1/000000000000000001/x.htm",
        follow_redirects=True,
    )


def test_digest_ignores_short_table_of_contents_occurrences_and_records_boundaries() -> None:
    tool = FinancialStatementTool.__new__(FinancialStatementTool)
    toc = "ITEM 1A. RISK FACTORS\nITEM 7. MANAGEMENT'S DISCUSSION\n"
    substantive = (
        "ITEM 1A. RISK FACTORS\n" + "risk detail " * 40 +
        "ITEM 7. MANAGEMENT'S DISCUSSION\n" + "management detail " * 40
    )

    digest = tool._digest_content(toc + substantive)

    assert "characters 0:" not in digest
    assert digest.count("=== Risk Factors ") == 1
    assert "risk detail" in digest
    assert len(digest) <= DIGEST_MAX_CHARS


def test_digest_applies_the_total_budget_at_its_edge_without_section_headers() -> None:
    tool = FinancialStatementTool.__new__(FinancialStatementTool)

    digest = tool._digest_content("x" * (DIGEST_MAX_CHARS + 100))

    assert len(digest) == DIGEST_MAX_CHARS


@pytest.mark.asyncio
async def test_missing_pdf_parser_is_a_contained_content_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    tool = FinancialStatementTool.__new__(FinancialStatementTool)
    import builtins

    original_import = builtins.__import__

    def reject_pypdf(name: str, *args: object, **kwargs: object) -> object:
        if name == "pypdf":
            raise ImportError("missing pypdf")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_pypdf)

    assert await tool._extract_pdf_content(b"%PDF", "https://www.sec.gov/Archives/edgar/data/1/x.pdf") is None
