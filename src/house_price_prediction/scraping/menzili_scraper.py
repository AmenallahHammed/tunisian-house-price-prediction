"""Menzili.tn scraper using sitemap discovery and Schema.org JSON-LD."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from bs4 import BeautifulSoup

from house_price_prediction.data.listing import Listing
from house_price_prediction.scraping.base_scraper import BaseScraper
from house_price_prediction.utils.text_extractor import TextExtractor


class MenziliScraper(BaseScraper):
    """Polite scraper for menzili.tn residential sale listings.

    Uses ``sitemap.xml`` (allowed by robots.txt; avoids disallowed query filters
    like ``?transaction=`` and ``?typeBien=``) and parses Schema.org ``Product``
    and ``BreadcrumbList`` JSON-LD embedded via BeautifulSoup.
    """

    SOURCE_NAME = "menzili"
    BASE_URL = "https://www.menzili.tn"
    SITEMAP_URL = f"{BASE_URL}/sitemap.xml"

    SALE_URL_RE = re.compile(
        r"^https://www\.menzili\.tn/annonces/([^/]*a-vendre[^/]*-([a-z0-9]{20,}))/?$",
        re.I,
    )
    ID_FROM_URL_RE = re.compile(r"-([a-z0-9]{20,})/?$", re.I)

    CATEGORY_MAP = {
        "appartement": "appartement",
        "studio": "appartement",
        "duplex": "appartement",
        "maison": "maison_villa",
        "villa": "maison_villa",
        "etage de villa": "maison_villa",
        "étage de villa": "maison_villa",
    }

    @staticmethod
    def _to_number(value: Any) -> Optional[float]:
        if value is None:
            return None
        match = re.search(r"\d+(?:[.,]\d+)?", str(value).replace(" ", ""))
        if not match:
            return None
        return float(match.group(0).replace(",", "."))

    @staticmethod
    def _yes_no(value: Any) -> Optional[int]:
        if isinstance(value, bool):
            return int(value)
        low = str(value or "").strip().lower()
        if low in {"oui", "yes", "true", "1"}:
            return 1
        if low in {"non", "no", "false", "0"}:
            return 0
        return None

    def discover_urls(
        self, max_urls: Optional[int] = None
    ) -> list[tuple[str, str]]:
        """Discover residential sale URLs from Menzili's public sitemap.xml."""
        xml_text = self.fetch(self.SITEMAP_URL)
        discovered: list[tuple[str, str]] = []
        seen: set[str] = set()
        for loc in re.findall(r"<loc>(.*?)</loc>", xml_text):
            url = loc.strip()
            if url in seen:
                continue
            if not self.SALE_URL_RE.match(url):
                continue
            low = url.lower()
            if any(skip in low for skip in ("terrain", "bureau", "local", "commerce", "immeuble", "ferme")):
                continue
            seen.add(url)
            type_bien = (
                "maison_villa"
                if ("villa" in low or "maison" in low)
                else "appartement"
            )
            discovered.append((type_bien, url))
            if max_urls is not None and len(discovered) >= max_urls:
                break
        return discovered

    def parse_listing(
        self,
        url: str,
        html: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Optional[Listing]:
        soup = BeautifulSoup(html, "html.parser")
        product: dict[str, Any] = {}
        breadcrumbs: list[str] = []

        for script in soup.find_all("script", type="application/ld+json"):
            raw = script.string or script.get_text()
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            if data.get("@type") == "Product":
                product = data
            elif data.get("@type") == "BreadcrumbList":
                breadcrumbs = [
                    str(item.get("name") or "").strip()
                    for item in data.get("itemListElement") or []
                    if isinstance(item, dict)
                ]

        if not product:
            return None

        raw_category = str(product.get("category") or "").strip().lower()
        type_bien = self.CATEGORY_MAP.get(raw_category)
        if type_bien is None:
            # Skip non-residential listings (e.g. Terrain, Commercial).
            return None

        offer = product.get("offers") or {}
        biz_func = str(offer.get("businessFunction") or "").lower()
        if "lease" in biz_func or "rent" in biz_func:
            return None

        props: dict[str, Any] = {}
        for item in product.get("additionalProperty") or []:
            if isinstance(item, dict) and item.get("name"):
                props[str(item["name"]).strip()] = item.get("value")

        titre = str(product.get("name") or "")
        description = str(product.get("description") or "")
        extracted = self._extract_text_features(f"{titre}\n{description}")

        if extracted["type_transaction"] == "location":
            return None

        prix_dt = self._to_number(offer.get("price"))
        if prix_dt is not None and prix_dt <= 0:
            prix_dt = None

        surface_m2 = self._to_number(props.get("Surface"))
        if surface_m2 is None:
            surface_m2 = TextExtractor.parse_surface(extracted["masked_text"])
        if surface_m2 is not None and surface_m2 <= 0:
            surface_m2 = None

        chambres_num = self._to_number(props.get("Chambres"))
        title_sn = TextExtractor.parse_sn(titre)
        if title_sn is not None:
            nb_chambres, nb_pieces = title_sn
        elif chambres_num is not None:
            nb_chambres = int(chambres_num)
            nb_pieces = nb_chambres + 1
        elif extracted["nb_chambres"] is not None:
            nb_chambres = extracted["nb_chambres"]
            nb_pieces = nb_chambres + 1
        else:
            nb_chambres = None
            nb_pieces = None

        bains_num = self._to_number(props.get("Salles de bain"))
        nb_salles_bain = (
            int(bains_num) if bains_num is not None else extracted["nb_salles_bain"]
        )

        gouvernorat = str(props.get("Gouvernorat") or "").strip() or (
            breadcrumbs[2] if len(breadcrumbs) > 2 else extracted["gouvernorat"]
        )
        ville = (
            breadcrumbs[3]
            if len(breadcrumbs) > 3 and breadcrumbs[3] != titre
            else (str(props.get("Ville") or "").strip() or None)
        )

        meuble_val = self._yes_no(props.get("Meublé"))
        amenities = extracted["amenities"]
        sku = str(product.get("sku") or "").strip()
        if not sku:
            match = self.ID_FROM_URL_RE.search(url)
            sku = match.group(1) if match else url.rstrip("/").split("/")[-1]

        return Listing(
            id=f"menzili_{sku}",
            source=self.SOURCE_NAME,
            url=url,
            type_transaction="vente",
            type_bien=type_bien,
            titre=TextExtractor.mask_pii(titre),
            gouvernorat=gouvernorat or None,
            ville=ville or None,
            prix_dt=prix_dt,
            surface_m2=surface_m2,
            nb_pieces=nb_pieces,
            nb_chambres=nb_chambres,
            nb_salles_bain=nb_salles_bain,
            etage=extracted["etage"],
            ascenseur=amenities.get("ascenseur"),
            parking=amenities.get("parking"),
            piscine=amenities.get("piscine"),
            climatisation=amenities.get("climatisation"),
            chauffage_central=amenities.get("chauffage_central"),
            meuble=meuble_val if meuble_val is not None else amenities.get("meuble"),
            description_brute=TextExtractor.mask_pii(description)[:3000],
        )
