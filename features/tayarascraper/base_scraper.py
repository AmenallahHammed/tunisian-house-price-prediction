"""Classe abstraite commune à tous les scrapers."""

import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import requests

from models import RawListing


@dataclass
class ListingPage:
    listings: list[RawListing]
    last_page: Optional[int] = None


class BaseScraper(ABC):
    MIN_DELAY: float = 1.5
    MAX_DELAY: float = 3.5
    TIMEOUT: int = 20
    TRIES: int = 3
    HEADERS: dict[str, str] = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/124.0.0.0 Safari/537.36",
        "Accept-Language": "fr-FR,fr;q=0.9,ar;q=0.8",
    }

    def __init__(self) -> None:
        self._session = requests.Session()
        self._session.headers.update(self.HEADERS)

    def fetch(self, url: str) -> str:
        """Télécharge une page, avec pause polie et nouvelles tentatives."""
        for attempt in range(1, self.TRIES + 1):
            time.sleep(random.uniform(self.MIN_DELAY, self.MAX_DELAY))
            try:
                resp = self._session.get(url, timeout=self.TIMEOUT)
                resp.raise_for_status()
                return resp.text
            except requests.RequestException:
                if attempt == self.TRIES:
                    raise
                time.sleep(5 * attempt)
        raise ValueError("TRIES doit être >= 1")

    @property
    @abstractmethod
    def name(self) -> str:
        """Nom du site, pour les messages."""

    @property
    @abstractmethod
    def categories(self) -> dict[str, str]:
        """{type_bien: identifiant de la catégorie sur le site}."""

    @abstractmethod
    def get_listing_page(self, type_bien: str, page: int) -> ListingPage:
        """Annonces brutes d'une page de résultats."""

    @abstractmethod
    def get_details(self, listing: RawListing) -> RawListing:
        """Complète une annonce avec les champs de sa page détail."""