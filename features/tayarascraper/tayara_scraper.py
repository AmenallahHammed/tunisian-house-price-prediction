"""
Scraper des annonces immobilières de tayara.tn.
Les données sont lues dans le JSON __NEXT_DATA__ des pages. Les champs
vendeur (nom, téléphone, e-mail) ne sont jamais lus.
"""

import json
import re
from dataclasses import replace

from bs4 import BeautifulSoup

from base_scraper import BaseScraper, ListingPage
from models import RawListing


class TayaraScraper(BaseScraper):
    BASE = "https://www.tayara.tn"
    CATEGORIES = {"appartement": "appartements", "maison_villa": "maisons-et-villas"}
    HITS_PER_PAGE = 30
    name = "Tayara"

    @property
    def categories(self) -> dict[str, str]:
        return self.CATEGORIES

    def get_listing_page(self, type_bien: str, page: int) -> ListingPage:
        slug = self.categories[type_bien]
        url = f"{self.BASE}/listing/c/immobilier/{slug}/"
        if page > 1:
            url += f"?page={page}"
        html = self.fetch(url)
        action = self._next_data(html)["searchedListingsAction"]
        urls = self._item_urls(html)
        total = action.get("totalHitsCount") or 0
        listings = [self._to_raw(hit, type_bien, urls)
                    for hit in action.get("newHits") or []]
        return ListingPage(listings, -(-total // self.HITS_PER_PAGE))

    def get_details(self, listing: RawListing) -> RawListing:
        ad = self._next_data(self.fetch(listing.url)).get("adDetails") or {}
        params = {p.get("label"): p.get("value") for p in ad.get("adParams") or []}
        return replace(
            listing,
            transaction=params.get("Type de transaction"),
            surface=params.get("Superficie"),
            bedrooms=params.get("Chambres"),
            bathrooms=params.get("Salles de bains"))

    def _to_raw(self, hit: dict, type_bien: str, urls: dict[str, str]) -> RawListing:
        slug = self.categories[type_bien]
        location = hit.get("location") or {}
        return RawListing(
            id=f"tayara_{hit['id']}",
            source="tayara",
            url=urls.get(hit["id"]) or f"{self.BASE}/item/{slug}/x/x/x/{hit['id']}/",
            type_bien=type_bien,
            title=hit.get("title") or "",
            description=hit.get("description") or "",
            price=hit.get("price"),
            governorate=location.get("governorate"),
            city=location.get("delegation"),
            published_on=(hit.get("metadata") or {}).get("publishedOn"))

    def _item_urls(self, html: str) -> dict[str, str]:
        urls = {}
        for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
            m = re.search(r"/item/.+/([a-f0-9]{24})/?$", a["href"])
            if m:
                href = a["href"]
                urls[m.group(1)] = href if href.startswith("http") else self.BASE + href
        return urls

    @staticmethod
    def _next_data(html: str) -> dict:
        m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
        if not m:
            raise ValueError("__NEXT_DATA__ introuvable (site modifié ou blocage)")
        return json.loads(m.group(1))["props"]["pageProps"]