"""Abstract base class for polite, robots-compliant real estate scrapers."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Optional

import requests

from house_price_prediction.data.exceptions import (
    InvalidListingError,
    ScrapingBlockedError,
)
from house_price_prediction.data.listing import Listing
from house_price_prediction.scraping.rate_limiter import RateLimiter
from house_price_prediction.utils.logger import get_logger
from house_price_prediction.utils.robots_guard import RobotsGuard
from house_price_prediction.utils.text_extractor import TextExtractor


class BaseScraper(ABC):
    """Base contract for site-specific Tunisian real estate scrapers.

    Composes a ``RateLimiter``, a ``RobotsGuard``, and a ``requests.Session``.
    Shared ``request_count`` tracks total HTTP requests across all subclasses.
    """

    SOURCE_NAME: str = ""
    request_count: int = 0

    USER_AGENTS: tuple[str, ...] = (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
        "TunisianRealEstateResearchBot/1.0 (+academic-project; polite-crawler)",
    )
    BLOCK_STATUS_CODES: frozenset[int] = frozenset({403, 429})
    CAPTCHA_MARKERS: tuple[str, ...] = (
        "captcha",
        "verify you are human",
        "cloudflare turnstile",
        "recaptcha",
    )

    def __init__(
        self,
        min_delay: float = 1.5,
        max_delay: float = 3.5,
        timeout: int = 20,
        max_retries: int = 2,
        backoff_base: float = 1.0,
        respect_robots: bool = True,
        robots_guard: Optional[RobotsGuard] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        self._limiter = RateLimiter(min_delay=min_delay, max_delay=max_delay)
        self._robots = robots_guard if robots_guard is not None else RobotsGuard()
        self._session = session if session is not None else self._build_session()
        self._owns_session = session is None
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.respect_robots = respect_robots
        self.logger = get_logger(
            f"{__name__}.{self.source_name or self.__class__.__name__}"
        )

    @property
    def source_name(self) -> str:
        """Canonical identifier of the scraped platform."""
        return self.SOURCE_NAME

    def _build_session(self) -> requests.Session:
        session = requests.Session()
        session.headers.update(
            {
                "User-Agent": self.USER_AGENTS[0],
                "Accept": (
                    "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
                ),
                "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.7,ar;q=0.5",
            }
        )
        return session

    @classmethod
    def _contains_captcha(cls, html: str) -> bool:
        lowered = html.lower()
        return any(marker in lowered for marker in cls.CAPTCHA_MARKERS)

    def _request(self, url: str) -> requests.Response:
        if self.respect_robots and not self._robots.is_allowed(
            url, session=self._session
        ):
            raise ScrapingBlockedError(f"Disallowed by robots.txt: {url}")

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            self._limiter.wait()
            BaseScraper.request_count += 1
            try:
                response = self._session.get(url, timeout=self.timeout)
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    sleep_for = self.backoff_base * (2**attempt)
                    self.logger.warning(
                        "Transient error on %s (%s); retrying in %.1fs (%d/%d)",
                        url,
                        exc,
                        sleep_for,
                        attempt + 1,
                        self.max_retries,
                    )
                    if sleep_for > 0:
                        time.sleep(sleep_for)
                    continue
                raise

            if response.status_code in self.BLOCK_STATUS_CODES:
                raise ScrapingBlockedError(
                    f"HTTP {response.status_code} access blocked for {url}"
                )

            if response.status_code >= 500:
                if attempt < self.max_retries:
                    sleep_for = self.backoff_base * (2**attempt)
                    self.logger.warning(
                        "Server error HTTP %d on %s; retrying in %.1fs (%d/%d)",
                        response.status_code,
                        url,
                        sleep_for,
                        attempt + 1,
                        self.max_retries,
                    )
                    if sleep_for > 0:
                        time.sleep(sleep_for)
                    continue
                response.raise_for_status()

            response.raise_for_status()
            return response

        if last_error is not None:
            raise last_error
        raise RuntimeError(f"Unexpected retry exhaustion for {url}")

    def fetch(self, url: str) -> str:
        """Fetch an HTML page politely, enforcing robots.txt and block detection."""
        response = self._request(url)
        text = response.text
        if self._contains_captcha(text):
            raise ScrapingBlockedError(f"CAPTCHA challenge detected at {url}")
        return text

    def fetch_bytes(self, url: str) -> bytes:
        """Fetch binary content (such as a gzipped sitemap) with identical guardrails."""
        return self._request(url).content

    def _get_metadata(self, url: str, type_bien: str) -> dict[str, Any]:
        return {"type_bien": type_bien}

    @staticmethod
    def _extract_text_features(text: str) -> dict[str, Any]:
        masked = TextExtractor.mask_pii(text)
        sn = TextExtractor.parse_sn(masked)
        nb_chambres = sn[0] if sn else TextExtractor.parse_chambres(masked)
        nb_pieces = sn[1] if sn else (
            nb_chambres + 1 if nb_chambres is not None else None
        )
        return {
            "masked_text": masked,
            "nb_chambres": nb_chambres,
            "nb_pieces": nb_pieces,
            "nb_salles_bain": TextExtractor.parse_salles_bain(masked),
            "etage": TextExtractor.parse_etage(masked),
            "gouvernorat": TextExtractor.parse_governorate(masked),
            "type_transaction": TextExtractor.detect_transaction(masked),
            "amenities": TextExtractor.extract_amenities(masked),
        }

    @abstractmethod
    def discover_urls(
        self, max_urls: Optional[int] = None
    ) -> list[tuple[str, str]]:
        """Return ``(type_bien, url)`` pairs to scrape."""

    @abstractmethod
    def parse_listing(
        self, url: str, html: str, metadata: Optional[dict] = None
    ) -> Optional[Listing]:
        """Parse a listing detail page into a ``Listing``, or ``None`` to skip."""

    def run(
        self,
        max_items: Optional[int] = None,
        seen_ids: Optional[set[str]] = None,
    ) -> list[Listing]:
        """Discover URLs, fetch detail pages, and return parsed ``Listing`` objects."""
        seen = seen_ids if seen_ids is not None else set()
        results: list[Listing] = []
        discovered = self.discover_urls(max_urls=max_items)
        self.logger.info(
            "[%s] Discovered %d candidate URLs", self.source_name, len(discovered)
        )

        for type_bien, url in discovered:
            if max_items is not None and len(results) >= max_items:
                break
            page_html = self.fetch(url)
            metadata = self._get_metadata(url, type_bien)
            try:
                listing = self.parse_listing(url, page_html, metadata=metadata)
            except (InvalidListingError, ValueError, KeyError) as exc:
                self.logger.warning(
                    "[%s] Skipping invalid listing %s: %s",
                    self.source_name,
                    url,
                    exc,
                )
                continue

            if listing is None or listing.id in seen:
                continue
            seen.add(listing.id)
            results.append(listing)

        self.logger.info(
            "[%s] Collected %d listings", self.source_name, len(results)
        )
        return results

    def close(self) -> None:
        """Close the underlying HTTP session if owned by this scraper."""
        if self._owns_session and hasattr(self._session, "close"):
            self._session.close()

    def __enter__(self) -> BaseScraper:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
