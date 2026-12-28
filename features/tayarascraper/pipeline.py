"""Orchestration : scraper -> processeur -> stockage."""

from typing import Optional

from base_scraper import BaseScraper
from data_storage import DataStorage
from listing_processor import ListingProcessor
from models import RawListing


class Pipeline:
    MAX_FAILED_PAGES = 3

    def __init__(self, scraper: BaseScraper, processor: ListingProcessor,
                 storage: DataStorage) -> None:
        self._scraper = scraper
        self._processor = processor
        self._storage = storage
        self._seen: set[str] = set()
        self._saved = self._rentals = self._errors = 0

    def run(self, max_pages: Optional[int] = None) -> None:
        self._seen = self._storage.load_ids()
        self._saved = self._rentals = self._errors = 0
        name = self._scraper.name
        print(f"[{name}] {len(self._seen)} annonces déjà collectées")
        for type_bien in self._scraper.categories:
            self._run_category(type_bien, max_pages)
        print(f"[{name}] {self._saved} ajoutées, {self._rentals} locations ignorées, "
              f"{self._errors} erreurs")

    def _run_category(self, type_bien: str, max_pages: Optional[int]) -> None:
        page, last_page, failed_pages = 1, None, 0
        while not (max_pages and page > max_pages) and not (last_page and page > last_page):
            try:
                result = self._scraper.get_listing_page(type_bien, page)
            except Exception as e:
                print(f"  [{type_bien}] page {page} : erreur -> {e}")
                self._errors += 1
                failed_pages += 1
                if failed_pages == self.MAX_FAILED_PAGES:
                    break
                page += 1
                continue
            failed_pages = 0
            if not result.listings:
                break
            last_page = result.last_page
            print(f"[{self._scraper.name}] {type_bien} page {page}/{last_page}")
            self._handle_listings(result.listings)
            page += 1

    def _handle_listings(self, listings: list[RawListing]) -> None:
        for raw in listings:
            if raw.id in self._seen:
                continue
            if self._processor.is_rental(raw):
                self._rentals += 1
                continue
            try:
                raw = self._scraper.get_details(raw)
            except Exception as e:
                print(f"    erreur {raw.url} -> {e}")
                self._errors += 1
                continue  # non enregistrée : retentée au prochain lancement
            self._storage.save(self._processor.process(raw))
            self._seen.add(raw.id)
            self._saved += 1