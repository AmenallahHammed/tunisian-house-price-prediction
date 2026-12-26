"""Tayara.tn scraper using Next.js ``__NEXT_DATA__`` JSON payloads."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from bs4 import BeautifulSoup

from house_price_prediction.data.listing import Listing
from house_price_prediction.scraping.base_scraper import BaseScraper
from house_price_prediction.utils.text_extractor import TextExtractor


class TayaraScraper(BaseScraper):
    """Scrapes property sale listings from tayara.tn without reading publisher PII."""

    SOURCE_NAME = "tayara"
    BASE_URL = "https://www.tayara.tn"
    CATEGORIES: dict[str, str] = {
        "appartement": "appartements",
        "maison_villa": "maisons-et-villas",
    }
    HITS_PER_PAGE = 30

    ITEM_ID_RE = re.compile(r"/item/.+/([a-f0-9]{24})/?$")
    RENT_RE = re.compile(
        r"\bà\s*louer\b|\ba\s+louer\b|\blocation\b|\bloyer\b|/\s*mois\b|"
        r"\bpar\s+mois\b|للكراء|كراء",
        re.I,
    )
    SALE_RE = re.compile(r"\bà\s*vendre\b|\ba\s+vendre\b|\bvente\b|للبيع|بيع", re.I)

    def __init__(
        self,
        max_pages_per_category: int = 1,
        categories: Optional[dict[str, str]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.max_pages_per_category = max_pages_per_category
        self.categories = dict(categories or self.CATEGORIES)
        self._hit_cache: dict[str, dict[str, Any]] = {}

    @classmethod
    def is_obvious_rental(cls, hit: dict[str, Any]) -> bool:
        """Return True when title/description clearly indicates a rental listing."""
        text = f"{hit.get('title', '')} {hit.get('description', '')}"
        return bool(cls.RENT_RE.search(text)) and not bool(cls.SALE_RE.search(text))

    @staticmethod
    def _sanitize_hit(hit: dict[str, Any]) -> dict[str, Any]:
        """Retain only non-PII listing fields; never copy adUserData/phone/publisher."""
        location = hit.get("location") or {}
        meta = hit.get("metadata") or {}
        return {
            "id": hit.get("id"),
            "title": hit.get("title") or "",
            "description": hit.get("description") or "",
            "price": hit.get("price"),
            "location": {
                "governorate": location.get("governorate"),
                "delegation": location.get("delegation"),
            },
            "metadata": {"publishedOn": meta.get("publishedOn")},
        }

    @staticmethod
    def _extract_next_data(html: str) -> dict[str, Any]:
        soup = BeautifulSoup(html, "html.parser")
        script = soup.find("script", id="__NEXT_DATA__")
        if script is None:
            raise ValueError("__NEXT_DATA__ script tag not found")
        payload = json.loads(script.string or script.get_text())
        return payload["props"]["pageProps"]

    @staticmethod
    def _to_number(value: Any) -> Optional[float]:
        if value is None:
            return None
        try:
            return float(str(value).replace(",", ".").replace(" ", ""))
        except (TypeError, ValueError):
            return None

    def parse_listing_page(
        self, html: str
    ) -> tuple[list[dict[str, Any]], int, dict[str, str]]:
        """Parse a Tayara category page into ``(sanitized_hits, total, {id: url})``."""
        page_props = self._extract_next_data(html)
        action = page_props.get("searchedListingsAction") or {}
        raw_hits = action.get("newHits") or []
        hits = [self._sanitize_hit(h) for h in raw_hits if isinstance(h, dict)]
        total = int(action.get("totalHitsCount") or 0)

        soup = BeautifulSoup(html, "html.parser")
        urls: dict[str, str] = {}
        for anchor in soup.find_all("a", href=True):
            href = anchor["href"]
            match = self.ITEM_ID_RE.search(href)
            if match:
                ad_id = match.group(1)
                urls[ad_id] = href if href.startswith("http") else f"{self.BASE_URL}{href}"
        return hits, total, urls

    def discover_urls(
        self, max_urls: Optional[int] = None
    ) -> list[tuple[str, str]]:
        discovered: list[tuple[str, str]] = []
        for type_bien, category_slug in self.categories.items():
            page = 1
            last_page: Optional[int] = None
            while page <= self.max_pages_per_category:
                if last_page is not None and page > last_page:
                    break
                listing_url = f"{self.BASE_URL}/listing/c/immobilier/{category_slug}/"
                if page > 1:
                    listing_url = f"{listing_url}?page={page}"
                page_html = self.fetch(listing_url)
                hits, total, urls = self.parse_listing_page(page_html)
                if not hits:
                    break
                last_page = max(1, -(-total // self.HITS_PER_PAGE)) if total else page

                for hit in hits:
                    ad_id = hit.get("id")
                    if not ad_id or self.is_obvious_rental(hit):
                        continue
                    item_url = urls.get(ad_id) or (
                        f"{self.BASE_URL}/item/{category_slug}/x/x/x/{ad_id}/"
                    )
                    self._hit_cache[item_url] = {
                        "hit": hit,
                        "type_bien": type_bien,
                    }
                    discovered.append((type_bien, item_url))
                    if max_urls is not None and len(discovered) >= max_urls:
                        return discovered
                page += 1
        return discovered

    def _get_metadata(self, url: str, type_bien: str) -> dict[str, Any]:
        cached = self._hit_cache.get(url) or {}
        return {
            "type_bien": cached.get("type_bien", type_bien),
            "hit": cached.get("hit"),
        }

    def parse_listing(
        self,
        url: str,
        html: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Optional[Listing]:
        page_props = self._extract_next_data(html)
        ad_details = page_props.get("adDetails") or {}
        params = {
            p.get("label"): p.get("value")
            for p in ad_details.get("adParams") or []
            if isinstance(p, dict) and p.get("label")
        }

        meta = metadata or {}
        cached = self._hit_cache.get(url) or {}
        raw_hit = meta.get("hit") or cached.get("hit") or ad_details
        hit = self._sanitize_hit(raw_hit)

        ad_id = hit.get("id") or ad_details.get("id")
        if not ad_id:
            match = self.ITEM_ID_RE.search(url)
            ad_id = match.group(1) if match else url.rstrip("/").split("/")[-1]

        type_bien = meta.get("type_bien") or cached.get("type_bien")
        if not type_bien:
            type_bien = (
                "maison_villa" if "maisons-et-villas" in url else "appartement"
            )

        raw_tx = str(params.get("Type de transaction") or "").lower()
        titre = str(hit.get("title") or "")
        description = str(hit.get("description") or "")
        extracted = self._extract_text_features(f"{titre}\n{description}")

        if "vendre" in raw_tx or "vente" in raw_tx:
            transaction = "vente"
        elif "louer" in raw_tx or "location" in raw_tx:
            return None
        elif extracted["type_transaction"] == "location":
            return None
        else:
            transaction = extracted["type_transaction"] or "vente"

        surface = self._to_number(params.get("Superficie"))
        if surface is None:
            surface = TextExtractor.parse_surface(extracted["masked_text"])

        chambres_num = self._to_number(params.get("Chambres"))
        title_sn = TextExtractor.parse_sn(titre)
        if title_sn is not None:
            # Sellers occasionally mis-select total rooms in Tayara's dropdown
            # even when the title unambiguously says "S+1", "S+2", etc.
            nb_chambres, nb_pieces = title_sn
        elif chambres_num is not None:
            nb_chambres = int(chambres_num)
            nb_pieces = nb_chambres + 1
        else:
            nb_chambres = extracted["nb_chambres"]
            nb_pieces = (
                nb_chambres + 1
                if nb_chambres is not None
                else extracted["nb_pieces"]
            )

        bains_num = self._to_number(params.get("Salles de bains"))
        nb_salles_bain = (
            int(bains_num) if bains_num is not None else extracted["nb_salles_bain"]
        )

        location = hit.get("location") or {}
        prix_dt = self._to_number(hit.get("price"))
        if prix_dt is None:
            prix_dt = TextExtractor.parse_price(extracted["masked_text"])

        amenities = extracted["amenities"]
        return Listing(
            id=f"tayara_{ad_id}",
            source=self.SOURCE_NAME,
            url=url,
            type_transaction=transaction,
            type_bien=type_bien,
            titre=TextExtractor.mask_pii(titre),
            gouvernorat=location.get("governorate") or extracted["gouvernorat"],
            ville=location.get("delegation") or None,
            prix_dt=prix_dt,
            surface_m2=surface,
            nb_pieces=nb_pieces,
            nb_chambres=nb_chambres,
            nb_salles_bain=nb_salles_bain,
            etage=extracted["etage"],
            ascenseur=amenities.get("ascenseur"),
            parking=amenities.get("parking"),
            piscine=amenities.get("piscine"),
            climatisation=amenities.get("climatisation"),
            chauffage_central=amenities.get("chauffage_central"),
            meuble=amenities.get("meuble"),
            description_brute=TextExtractor.mask_pii(description)[:3000],
            date_publication=(hit.get("metadata") or {}).get("publishedOn"),
        )
