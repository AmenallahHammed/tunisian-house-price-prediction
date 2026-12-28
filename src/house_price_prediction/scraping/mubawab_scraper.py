"""Mubawab.tn scraper respecting ``robots.txt`` (page 1 only per category)."""

from __future__ import annotations

import re
from typing import Any, Optional

from bs4 import BeautifulSoup, Tag

from house_price_prediction.data.listing import Listing
from house_price_prediction.scraping.base_scraper import BaseScraper
from house_price_prediction.utils.text_extractor import TextExtractor


class MubawabScraper(BaseScraper):
    """Scrapes page-1 property sale listings from mubawab.tn.

    Mubawab's ``robots.txt`` disallows paginated paths containing ``:``
    (e.g. ``:p:2``), so discovery strictly requests page 1 per governorate and
    property type.
    """

    SOURCE_NAME = "mubawab"
    BASE_URL = "https://www.mubawab.tn"

    GOUVERNORAT_SLUGS: dict[str, str] = {
        "tunis": "Tunis",
        "ariana": "Ariana",
        "ben-arous": "Ben Arous",
        "la-manouba": "Manouba",
        "nabeul": "Nabeul",
        "zaghouan": "Zaghouan",
        "bizerte": "Bizerte",
        "beja": "Béja",
        "jendouba": "Jendouba",
        "le-kef": "Le Kef",
        "siliana": "Siliana",
        "sousse-ville": "Sousse",
        "monastir": "Monastir",
        "mahdia": "Mahdia",
        "sfax-ville": "Sfax",
        "kairouan": "Kairouan",
        "kasserine": "Kasserine",
        "sidi-bouzid": "Sidi Bouzid",
        "gabes": "Gabès",
        "medenine": "Médenine",
        "tataouine": "Tataouine",
        "gafsa": "Gafsa",
        "tozeur": "Tozeur",
        "kebili": "Kébili",
    }

    TYPES_BIEN: dict[str, str] = {
        "appartement": "appartements",
        "maison_villa": "maisons",
    }

    ITEM_LINK_RE = re.compile(r"^/fr/a/\d+/[^/:]+$")
    ITEM_ID_RE = re.compile(r"/fr/a/(\d+)/")

    _GOUV_PATTERN = "|".join(
        sorted(
            {re.escape(name) for name in GOUVERNORAT_SLUGS.values()} | {"Kef"},
            key=len,
            reverse=True,
        )
    )
    # Anchor price after a property feature label so photo counts like
    # "El Aouina 10 455 000 TND" are never merged into the price.
    HEADER_RE = re.compile(
        r"(?:m²|Pièces?|Ch\.|Chambres?|Salles? de bains?)\s+"
        r"([^\d\n][^\n]{1,40}?)\s+à[\s\xa0]+(?:" + _GOUV_PATTERN + r")\s+"
        r"(\d{1,3}(?:[\s\u202f\xa0.]\d{3})*)\s*TND"
    )

    _FEATURE_CLASS_HINTS: tuple[str, ...] = (
        "addetailfeature",
        "feature",
        "icon-",
        "char",
        "tag",
    )
    _FEATURE_TEXT_RE = re.compile(
        r"(?:m²|pièces?|ch\.|chambres?|salles? de bains?|étage|ascenseur|"
        r"parking|garage|piscine|climatisation|chauffage|meublé)",
        re.I,
    )

    def __init__(
        self,
        gouvernorats_slugs: Optional[list[str]] = None,
        types_bien: Optional[dict[str, str]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.gouvernorats_slugs = (
            list(gouvernorats_slugs)
            if gouvernorats_slugs is not None
            else list(self.GOUVERNORAT_SLUGS.keys())
        )
        self.types_bien = dict(types_bien or self.TYPES_BIEN)
        self._meta_cache: dict[str, dict[str, str]] = {}

    @classmethod
    def _is_feature_tag(cls, tag: Any) -> bool:
        """Custom BeautifulSoup filter selecting structured property feature tags."""
        if not isinstance(tag, Tag) or tag.name not in {"span", "li", "div", "p"}:
            return False
        classes = " ".join(tag.get("class") or []).lower()
        text = tag.get_text(" ", strip=True)
        if not text or len(text) > 80:
            return False
        if any(hint in classes for hint in cls._FEATURE_CLASS_HINTS):
            return True
        if tag.find(True) is None and cls._FEATURE_TEXT_RE.search(text):
            return True
        return False

    def listing_urls(self) -> list[tuple[str, str, str]]:
        """Return ``(type_bien, gouvernorat, url)`` for page 1 only."""
        urls: list[tuple[str, str, str]] = []
        for gouv_slug in self.gouvernorats_slugs:
            gouv_name = self.GOUVERNORAT_SLUGS.get(gouv_slug, gouv_slug)
            for type_bien, type_slug in self.types_bien.items():
                urls.append(
                    (
                        type_bien,
                        gouv_name,
                        f"{self.BASE_URL}/fr/st/{gouv_slug}/{type_slug}-a-vendre",
                    )
                )
        return urls

    def parse_listing_page(self, html: str) -> list[str]:
        """Extract sorted unique item URLs from a Mubawab listing page."""
        soup = BeautifulSoup(html, "html.parser")
        links: set[str] = set()
        for anchor in soup.find_all("a", href=True):
            href = anchor["href"]
            if href.startswith(self.BASE_URL):
                href = href[len(self.BASE_URL) :]
            href = href.split("?")[0]
            if self.ITEM_LINK_RE.match(href):
                links.add(f"{self.BASE_URL}{href}")
        return sorted(links)

    def discover_urls(
        self, max_urls: Optional[int] = None
    ) -> list[tuple[str, str]]:
        from house_price_prediction.data.exceptions import ScrapingBlockedError

        discovered: list[tuple[str, str]] = []
        for type_bien, gouv_name, url in self.listing_urls():
            try:
                page_html = self.fetch(url)
            except ScrapingBlockedError:
                raise
            except Exception as exc:
                self.logger.warning("[%s] Skipping listing page %s: %s", self.source_name, url, exc)
                continue
            for item_url in self.parse_listing_page(page_html):
                self._meta_cache[item_url] = {
                    "type_bien": type_bien,
                    "gouvernorat": gouv_name,
                }
                discovered.append((type_bien, item_url))
                if max_urls is not None and len(discovered) >= max_urls:
                    return discovered
        return discovered

    def _get_metadata(self, url: str, type_bien: str) -> dict[str, Any]:
        cached = self._meta_cache.get(url) or {}
        return {
            "type_bien": cached.get("type_bien", type_bien),
            "gouvernorat": cached.get("gouvernorat"),
        }

    @staticmethod
    def _extract_json_ld(soup: BeautifulSoup) -> dict[str, Any]:
        """Extract RealEstateListing JSON-LD if present on the detail page."""
        import json

        for script in soup.find_all("script", type="application/ld+json"):
            raw = script.string or script.get_text()
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if isinstance(data, dict) and data.get("@type") == "RealEstateListing":
                return data
        return {}

    def parse_listing(
        self,
        url: str,
        html: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Optional[Listing]:
        soup = BeautifulSoup(html, "html.parser")
        json_ld = self._extract_json_ld(soup)

        title_tag = soup.find("h1")
        titre = (
            title_tag.get_text(" ", strip=True)
            if title_tag
            else str(json_ld.get("name") or "")
        )

        # Prefer structured detail blocks over full-page text to avoid nav/footer noise.
        detail_nodes = soup.select(".adDetailFeature, .adMainFeature")
        if detail_nodes:
            features_text = " | ".join(
                tag.get_text(" ", strip=True) for tag in detail_nodes
            )
        else:
            feature_tags = soup.find_all(self._is_feature_tag)
            features_text = " | ".join(
                tag.get_text(" ", strip=True) for tag in feature_tags
            )

        ld_desc = str(json_ld.get("description") or "").strip()
        if ld_desc:
            description = ld_desc
        else:
            block_p = soup.select_one(".blockProp p")
            description = (
                block_p.get_text(" ", strip=True)
                if block_p
                else soup.get_text(separator=" ", strip=True)
            )

        full_text = soup.get_text(separator=" ", strip=True)

        feat_extracted = self._extract_text_features(features_text)
        desc_extracted = self._extract_text_features(f"{titre}\n{description}")

        meta = metadata or {}
        cached = self._meta_cache.get(url) or {}
        type_bien = meta.get("type_bien") or cached.get("type_bien") or "appartement"
        gouvernorat = (
            meta.get("gouvernorat")
            or cached.get("gouvernorat")
            or desc_extracted["gouvernorat"]
        )

        # Exact DOM selectors on Mubawab detail pages:
        #   .orangeTit -> "325 000 TND" or "Prix à consulter"
        #   .greyTit   -> "El Aouina à Tunis"
        prix_dt: Optional[float] = None
        ville: Optional[str] = None

        price_el = soup.select_one(".orangeTit")
        if price_el:
            price_text = price_el.get_text(" ", strip=True)
            if "consulter" not in price_text.lower() and "demande" not in price_text.lower():
                prix_dt = TextExtractor.parse_price(price_text)

        loc_el = soup.select_one(".greyTit")
        if loc_el:
            loc_text = loc_el.get_text(" ", strip=True).replace("\xa0", " ")
            if " à " in loc_text:
                ville_part, gouv_part = loc_text.split(" à ", 1)
                ville = ville_part.strip() or None
                if not meta.get("gouvernorat") and not cached.get("gouvernorat"):
                    gouvernorat = gouv_part.strip() or gouvernorat
            elif loc_text:
                ville = loc_text.strip()

        # Fallback regex for older layouts / minimal fixtures (avoids photo-count bug).
        if prix_dt is None and price_el is None:
            header = self.HEADER_RE.search(full_text)
            if header:
                if ville is None:
                    ville = header.group(1).strip()
                prix_dt = float(re.sub(r"[\s\u202f\xa0.]", "", header.group(2)))
        elif ville is None:
            header = self.HEADER_RE.search(full_text)
            if header:
                ville = header.group(1).strip()

        surface = TextExtractor.parse_surface(
            feat_extracted["masked_text"]
        ) or TextExtractor.parse_surface(desc_extracted["masked_text"])

        # Prefer explicit S+N in title/description when present.
        sn = TextExtractor.parse_sn(titre) or TextExtractor.parse_sn(description)
        if sn is not None:
            nb_chambres, nb_pieces = sn
        else:
            nb_chambres = (
                feat_extracted["nb_chambres"]
                if feat_extracted["nb_chambres"] is not None
                else desc_extracted["nb_chambres"]
            )
            nb_pieces = (
                nb_chambres + 1
                if nb_chambres is not None
                else (feat_extracted["nb_pieces"] or desc_extracted["nb_pieces"])
            )

        nb_salles_bain = feat_extracted["nb_salles_bain"]
        if nb_salles_bain is None:
            nb_salles_bain = desc_extracted["nb_salles_bain"]

        etage = feat_extracted["etage"] or desc_extracted["etage"]

        amenities: dict[str, Optional[int]] = {}
        for key in (
            "ascenseur",
            "parking",
            "piscine",
            "climatisation",
            "chauffage_central",
            "meuble",
        ):
            val = feat_extracted["amenities"].get(key)
            if val is None:
                val = desc_extracted["amenities"].get(key)
            amenities[key] = val

        match = self.ITEM_ID_RE.search(url)
        ad_id = match.group(1) if match else url.rstrip("/").split("/")[-1]

        return Listing(
            id=f"mubawab_{ad_id}",
            source=self.SOURCE_NAME,
            url=url,
            type_transaction="vente",
            type_bien=type_bien,
            titre=TextExtractor.mask_pii(titre),
            gouvernorat=gouvernorat,
            ville=ville,
            prix_dt=prix_dt,
            surface_m2=surface,
            nb_pieces=nb_pieces,
            nb_chambres=nb_chambres,
            nb_salles_bain=nb_salles_bain,
            etage=etage,
            ascenseur=amenities["ascenseur"],
            parking=amenities["parking"],
            piscine=amenities["piscine"],
            climatisation=amenities["climatisation"],
            chauffage_central=amenities["chauffage_central"],
            meuble=amenities["meuble"],
            description_brute=TextExtractor.mask_pii(description)[:3000],
            date_publication=str(json_ld.get("datePosted") or "") or None,
        )
