"""Multi-source scraper orchestrator demonstrating OOP aggregation."""

from __future__ import annotations

from typing import Optional

from house_price_prediction.data.dataset import Dataset
from house_price_prediction.data.exceptions import ScrapingBlockedError
from house_price_prediction.scraping.base_scraper import BaseScraper
from house_price_prediction.utils.logger import get_logger


class DataCollector:
    """Aggregates externally constructed ``BaseScraper`` instances into one ``Dataset``."""

    def __init__(self, scrapers: list[BaseScraper]) -> None:
        self.scrapers: list[BaseScraper] = list(scrapers)
        self.logger = get_logger(__name__)

    def collect_all(
        self,
        max_items_per_source: Optional[int] = None,
        seen_ids: Optional[set[str]] = None,
    ) -> Dataset:
        """Run all scrapers and return a deduplicated ``Dataset``.

        A ``ScrapingBlockedError`` raised by one scraper is logged and skipped
        so collection continues cleanly for remaining sources.
        """
        dataset = Dataset()
        seen = seen_ids if seen_ids is not None else set()

        for scraper in self.scrapers:
            try:
                listings = scraper.run(
                    max_items=max_items_per_source,
                    seen_ids=seen,
                )
            except ScrapingBlockedError as exc:
                self.logger.warning(
                    "Source '%s' blocked (%s); continuing with other sources",
                    scraper.source_name,
                    exc,
                )
                continue

            dataset.extend(listings)
            self.logger.info(
                "Source '%s' contributed %d listings (total=%d)",
                scraper.source_name,
                len(listings),
                len(dataset),
            )

        deduped = dataset.deduplicate()
        return deduped if isinstance(deduped, Dataset) else dataset
