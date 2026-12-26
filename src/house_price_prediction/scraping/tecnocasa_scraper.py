"""Tecnocasa.tn scraper using gzipped sitemap XML and Vue ``:estate`` JSON."""

from __future__ import annotations

import gzip
import html as html_lib
import json
import re
from typing import Any, Optional

from bs4 import BeautifulSoup

from house_price_prediction.data.listing import Listing
from house_price_prediction.scraping.base_scraper import BaseScraper
from house_price_prediction.utils.text_extractor import TextExtractor


class TecnocasaScraper(BaseScraper):
    """Scrapes sale listings from tecnocasa.tn without reading agency/agent PII."""

    SOURCE_NAME = "tecnocasa"
    BASE_URL = "https://www.tecnocasa.tn"
    SITEMAP_URL = f"{BASE_URL}/sitemap/residentiel.xml.gz"

    TYPES_BIEN: dict[str, str] = {
        "appartement": "appartement",
        "villa": "maison_villa",
    }

    ESTATE_RE = re.compile(r':estate="(.*?)"', re.S)
    LOC_RE = re.compile(r"<loc>(.*?)</loc>")
    SALE_URL_RE = re.compile(
        r"^https://www\.tecnocasa\.tn/vendre/([a-z-]+)/.+/(\d+)\.html$"
    )
    _PII_KEYS: frozenset[str] = frozenset({"agency", "agent"})

    @classmethod
    def parse_sitemap(cls, content: bytes) -> list[tuple[str, str]]:
        """Decompress (if gzipped) and return ``(type_bien, url)`` sale entries."""
        try:
            content = gzip.decompress(content)
        except OSError:
            pass
        xml_text = content.decode("utf-8", "ignore")
        results: list[tuple[str, str]] = []
        for raw_url in cls.LOC_RE.findall(xml_text):
            url = raw_url.strip()
            match = cls.SALE_URL_RE.match(url)
            if match and match.group(1) in cls.TYPES_BIEN:
                results.append((cls.TYPES_BIEN[match.group(1)], url))
        return results

    def discover_urls(
        self, max_urls: Optional[int] = None
    ) -> list[tuple[str, str]]:
        raw_sitemap = self.fetch_bytes(self.SITEMAP_URL)
        urls = self.parse_sitemap(raw_sitemap)
        return urls[:max_urls] if max_urls is not None else urls

    @classmethod
    def extract_estate(cls, page_html: str) -> dict[str, Any]:
        """Extract and sanitize the Vue ``:estate`` JSON payload from HTML."""
        soup = BeautifulSoup(page_html, "html.parser")
        raw_json: Optional[str] = None
        tag = soup.find(attrs={":estate": True})
        if tag is not None:
            raw_json = str(tag[":estate"])
        else:
            match = cls.ESTATE_RE.search(page_html)
            if match:
                raw_json = html_lib.unescape(match.group(1))
        if not raw_json:
            raise ValueError("Vue :estate JSON attribute not found")

        try:
            estate = json.loads(raw_json)
        except json.JSONDecodeError:
            estate = json.loads(html_lib.unescape(raw_json))

        return {k: v for k, v in estate.items() if k not in cls._PII_KEYS}

    @staticmethod
    def _yes_no(value: Any) -> Optional[int]:
        if isinstance(value, bool):
            return int(value)
        text = str(value or "").strip().lower()
        if text in {"oui", "yes", "1", "true"}:
            return 1
        if text in {"non", "no", "0", "false"}:
            return 0
        return None

    @staticmethod
    def _number(value: Any) -> Optional[float]:
        match = re.search(r"\d+(?:[.,]\d+)?", str(value or "").replace(" ", ""))
        return float(match.group(0).replace(",", ".")) if match else None

    def parse_listing(
        self,
        url: str,
        html: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Optional[Listing]:
        estate = self.extract_estate(html)
        features = estate.get("features") or {}
        data = {
            d.get("label"): d.get("valore")
            for d in estate.get("data") or []
            if isinstance(d, dict)
        }

        meta = metadata or {}
        type_bien = meta.get("type_bien")
        if not type_bien:
            match = self.SALE_URL_RE.match(url)
            type_bien = (
                self.TYPES_BIEN.get(match.group(1), "appartement")
                if match
                else "appartement"
            )

        titre = str(estate.get("title") or "")
        desc_html = str(estate.get("description") or "")
        description = BeautifulSoup(desc_html, "html.parser").get_text(
            " ", strip=True
        )
        extracted = self._extract_text_features(f"{titre}\n{description}")

        prix_dt = self._number(estate.get("numeric_price"))
        surface_m2 = self._number(estate.get("numeric_surface"))
        gouvernorat = (estate.get("province") or {}).get("title") or extracted[
            "gouvernorat"
        ]
        ville = (estate.get("city") or {}).get("title") or None

        # Verified on live tecnocasa.tn pages: `data['Pièces']` and `estate['rooms']`
        # align with `data['Sous-type']` (e.g. Sous-type="S+1", Pièces=1, rooms="1 pièce").
        # Always enforce S+N convention: nb_chambres = N, nb_pieces = N + 1.
        subtype_sn = TextExtractor.parse_sn(str(data.get("Sous-type") or ""))
        title_sn = TextExtractor.parse_sn(titre)
        pieces_num = self._number(data.get("Pièces") or estate.get("rooms"))
        bedrooms_num = self._number(features.get("bedrooms"))

        if subtype_sn is not None:
            nb_chambres, nb_pieces = subtype_sn
        elif bedrooms_num is not None:
            nb_chambres = int(bedrooms_num)
            nb_pieces = nb_chambres + 1
        elif title_sn is not None:
            nb_chambres, nb_pieces = title_sn
        elif extracted["nb_chambres"] is not None:
            nb_chambres = extracted["nb_chambres"]
            nb_pieces = nb_chambres + 1
        elif pieces_num is not None:
            nb_chambres = int(pieces_num)
            nb_pieces = nb_chambres + 1
        else:
            nb_chambres = None
            nb_pieces = None

        bathrooms_num = self._number(estate.get("bathrooms"))
        nb_salles_bain = (
            int(bathrooms_num)
            if bathrooms_num is not None
            else extracted["nb_salles_bain"]
        )

        raw_floor = str(features.get("floor") or "").strip()
        etage = (
            f"{raw_floor} étage"
            if raw_floor.isdigit()
            else (raw_floor or extracted["etage"])
        )

        car_places = self._number(features.get("car_places"))
        text_amenities = extracted["amenities"]
        ascenseur = self._yes_no(features.get("elevator"))
        climatisation = self._yes_no(features.get("air_conditioning"))
        chauffage_central = self._yes_no(features.get("heating"))
        meuble = self._yes_no(features.get("furnitured"))
        parking = 1 if car_places else self._yes_no(features.get("box"))

        ad_id = estate.get("id")
        if ad_id is None:
            match = self.SALE_URL_RE.match(url)
            ad_id = match.group(2) if match else url.rstrip("/").split("/")[-1]

        return Listing(
            id=f"tecnocasa_{ad_id}",
            source=self.SOURCE_NAME,
            url=url,
            type_transaction="vente",
            type_bien=type_bien,
            titre=TextExtractor.mask_pii(titre),
            gouvernorat=gouvernorat,
            ville=ville,
            prix_dt=prix_dt,
            surface_m2=surface_m2,
            nb_pieces=nb_pieces,
            nb_chambres=nb_chambres,
            nb_salles_bain=nb_salles_bain,
            etage=etage,
            ascenseur=ascenseur if ascenseur is not None else text_amenities.get("ascenseur"),
            parking=parking if parking is not None else text_amenities.get("parking"),
            piscine=text_amenities.get("piscine"),
            climatisation=(
                climatisation
                if climatisation is not None
                else text_amenities.get("climatisation")
            ),
            chauffage_central=(
                chauffage_central
                if chauffage_central is not None
                else text_amenities.get("chauffage_central")
            ),
            meuble=meuble if meuble is not None else text_amenities.get("meuble"),
            description_brute=TextExtractor.mask_pii(description)[:3000],
            date_publication=estate.get("last_published_at"),
        )
