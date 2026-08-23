"""Official SEC EDGAR metadata selection boundary.

This module makes a filing authoritative only after SEC's ticker and submissions
metadata identify it.  Callers receive selected sources plus explicit failures, rather
than inferring a filing from a search-result URL.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any
from urllib.parse import unquote, urlsplit

import httpx

from stock_analysis.models import Source
from stock_analysis.utils.config import Config

logger = logging.getLogger(__name__)

SEC_DATA_BASE_URL = "https://data.sec.gov"
SEC_ARCHIVES_BASE_URL = "https://www.sec.gov/Archives/edgar/data"
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"


def _is_safe_basename(value: str) -> bool:
    """Reject encoded and path-like filenames before they reach the Archives boundary."""
    decoded = unquote(value)
    return (
        decoded == value
        and bool(decoded)
        and decoded not in {".", ".."}
        and not any(marker in decoded for marker in ("/", "\\", "?", "#"))
    )


def _metadata_is_safe(
    cik: str, filed_date: str, period_end: str, accession: str, primary_document: str
) -> bool:
    """Reject invalid metadata before using it to construct an Archives URL."""
    if (
        not re.fullmatch(r"\d{10}", cik)
        or not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession)
        or not _is_safe_basename(primary_document)
    ):
        return False
    try:
        date.fromisoformat(filed_date)
        date.fromisoformat(period_end)
    except ValueError:
        return False
    return True


def is_canonical_archives_url(url: str) -> bool:
    """Allow only one fully segmented SEC Archives document URL shape."""
    parsed = urlsplit(url)
    segments = parsed.path.split("/")
    if len(segments) != 7 or segments[0]:
        return False
    _, archives, edgar, data, cik, accession, document = segments
    return (
        parsed.scheme == "https"
        and parsed.netloc == "www.sec.gov"
        and (archives, edgar, data) == ("Archives", "edgar", "data")
        and cik.isdigit()
        and str(int(cik)) == cik
        and bool(re.fullmatch(r"\d{18}", accession))
        and _is_safe_basename(document)
        and not parsed.query
        and not parsed.fragment
    )


@dataclass(frozen=True)
class SecFilingSelection:
    """A SEC-authorized filing record before document content is retrieved."""

    ticker: str
    form: str
    filed_date: str
    period_end: str
    cik: str
    accession_number: str
    primary_document: str
    url: str

    def __post_init__(self) -> None:
        """Reject unsafe SEC metadata before it can become a fetchable filing URL."""
        source = self.to_source()
        object.__setattr__(self, "cik", source.cik)

    def to_source(self) -> Source:
        """Create a citation whose URL and provenance describe the same filing."""
        return Source(
            title=f"{self.ticker} {self.form} filed {self.filed_date}",
            url=self.url,
            source_type="sec_filing",
            form=self.form,
            filed_date=self.filed_date,
            period_end=self.period_end,
            cik=self.cik,
            accession_number=self.accession_number,
            primary_document=self.primary_document,
        )


@dataclass
class SecFilingLookup:
    """Selection outcome, including recoverable metadata failures."""

    filings: list[SecFilingSelection] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def is_partial(self) -> bool:
        return bool(self.filings and self.failures)


class SecEdgarClient:
    """Resolve and select recent SEC filings through official metadata APIs."""

    def __init__(self, config: Config) -> None:
        self._config = config

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "User-Agent": self._config.sec_user_agent,
            "Accept": "application/json",
        }

    async def select_filings(
        self, ticker: str, requested_forms: list[str], max_results: int
    ) -> SecFilingLookup:
        """Return date-desc SEC filings matching requested base forms or amendments."""
        normalized_ticker = ticker.strip().upper()
        requested = {form.strip().upper() for form in requested_forms if form.strip()}
        if (
            not normalized_ticker
            or not requested
            or not requested.issubset({"10-K", "10-Q"})
            or max_results < 1
        ):
            return SecFilingLookup(failures=["Ticker, requested forms, and result limit are required."])

        try:
            ticker_map = await self._get_json(TICKER_MAP_URL)
            cik = self._resolve_cik(ticker_map, normalized_ticker)
            if cik is None:
                return SecFilingLookup(failures=[f"No SEC CIK found for ticker {normalized_ticker}."])
            submissions = await self._get_json(
                f"{SEC_DATA_BASE_URL}/submissions/CIK{cik}.json"
            )
        except (httpx.HTTPError, ValueError, TypeError) as error:
            logger.warning("SEC metadata lookup failed for %s: %s", normalized_ticker, error)
            return SecFilingLookup(failures=["Official SEC metadata could not be retrieved."])

        selections = self._select_recent(
            ticker=normalized_ticker,
            cik=cik,
            recent=submissions.get("filings", {}).get("recent", {}),
            requested_forms=requested,
        )
        if not selections:
            return SecFilingLookup(
                failures=[
                    f"No requested SEC filings found for {normalized_ticker} "
                    f"({', '.join(sorted(requested))})."
                ]
            )
        return SecFilingLookup(filings=selections[:max_results])

    async def _get_json(self, url: str) -> dict[str, Any]:
        async with httpx.AsyncClient(
            timeout=self._config.timeout_seconds,
            headers=self._headers,
            follow_redirects=True,
        ) as client:
            response = await client.get(url)
            response.raise_for_status()
            payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("SEC metadata response was not an object")
        return payload

    @staticmethod
    def _resolve_cik(ticker_map: dict[str, Any], ticker: str) -> str | None:
        for record in ticker_map.values():
            if not isinstance(record, dict):
                continue
            if str(record.get("ticker", "")).upper() == ticker:
                cik = str(record.get("cik_str", ""))
                return cik.zfill(10) if cik.isdigit() else None
        return None

    @staticmethod
    def _select_recent(
        *,
        ticker: str,
        cik: str,
        recent: Any,
        requested_forms: set[str],
    ) -> list[SecFilingSelection]:
        if not isinstance(recent, dict):
            return []
        rows = zip(
            recent.get("form", []),
            recent.get("filingDate", []),
            recent.get("reportDate", []),
            recent.get("accessionNumber", []),
            recent.get("primaryDocument", []),
            strict=False,
        )
        selected: list[SecFilingSelection] = []
        for form, filed_date, period_end, accession, primary_document in rows:
            if not all(
                isinstance(value, str) and value
                for value in (form, filed_date, period_end, accession, primary_document)
            ):
                continue
            base_form = form.removesuffix("/A")
            if base_form not in requested_forms or form not in {base_form, f"{base_form}/A"}:
                continue
            if not _metadata_is_safe(cik, filed_date, period_end, accession, primary_document):
                logger.warning("Ignoring invalid SEC metadata for %s", ticker)
                continue
            url = (
                f"{SEC_ARCHIVES_BASE_URL}/{int(cik)}/{accession.replace('-', '')}/{primary_document}"
            )
            try:
                selected.append(
                    SecFilingSelection(
                    ticker=ticker,
                    form=form,
                    filed_date=filed_date,
                    period_end=period_end,
                    cik=cik,
                    accession_number=accession,
                    primary_document=primary_document,
                    url=url,
                    )
                )
            except ValueError:
                logger.warning("Ignoring invalid SEC metadata for %s", ticker)
        return sorted(selected, key=lambda filing: filing.filed_date, reverse=True)
