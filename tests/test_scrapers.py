"""Offline unit tests for the OOP web scraping layer (zero live HTTP calls)."""

from __future__ import annotations

import gzip
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from house_price_prediction.data.dataset import Dataset
from house_price_prediction.data.exceptions import ScrapingBlockedError
from house_price_prediction.data.listing import Listing
from house_price_prediction.scraping.base_scraper import BaseScraper
from house_price_prediction.scraping.data_collector import DataCollector
from house_price_prediction.scraping.mubawab_scraper import MubawabScraper
from house_price_prediction.scraping.rate_limiter import RateLimiter
from house_price_prediction.scraping.tayara_scraper import TayaraScraper
from house_price_prediction.scraping.tecnocasa_scraper import TecnocasaScraper
from house_price_prediction.utils.robots_guard import RobotsGuard

FIXTURES = Path(__file__).parent / "fixtures"


def _mock_response(text: str = "", status_code: int = 200, content: bytes | None = None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.content = content if content is not None else text.encode("utf-8")

    def _raise_for_status():
        if status_code >= 400:
            raise RuntimeError(f"HTTP {status_code}")

    resp.raise_for_status.side_effect = _raise_for_status
    return resp


def _make_session(routes: dict[str, object]) -> MagicMock:
    session = MagicMock()
    session.headers = {}

    def _get(url: str, timeout: int = 20):
        if url not in routes:
            raise AssertionError(f"Unexpected URL requested: {url}")
        val = routes[url]
        return val if hasattr(val, "status_code") else _mock_response(text=str(val))

    session.get.side_effect = _get
    return session


def _allow_all_guard() -> RobotsGuard:
    guard = RobotsGuard()
    for base in (
        "https://www.tayara.tn",
        "https://www.mubawab.tn",
        "https://www.tecnocasa.tn",
    ):
        guard.load_rules_from_text(base, "User-agent: *\nAllow: /\n")
    return guard


def test_rate_limiter_validation_and_wait():
    with pytest.raises(ValueError):
        RateLimiter(min_delay=-1, max_delay=1)
    with pytest.raises(ValueError):
        RateLimiter(min_delay=2, max_delay=1)
    limiter = RateLimiter(min_delay=0.0, max_delay=0.0)
    assert limiter.wait() == 0.0


def test_base_scraper_is_abstract():
    with pytest.raises(TypeError):
        BaseScraper()  # type: ignore[abstract]


def test_request_count_increments_across_subclasses():
    tayara_html = (FIXTURES / "tayara_listing.html").read_text(encoding="utf-8")
    mubawab_html = (FIXTURES / "mubawab_listing.html").read_text(encoding="utf-8")
    start = BaseScraper.request_count

    t_scraper = TayaraScraper(
        min_delay=0,
        max_delay=0,
        robots_guard=_allow_all_guard(),
        session=_make_session(
            {
                "https://www.tayara.tn/listing/c/immobilier/appartements/": tayara_html,
            }
        ),
        categories={"appartement": "appartements"},
    )
    m_scraper = MubawabScraper(
        min_delay=0,
        max_delay=0,
        robots_guard=_allow_all_guard(),
        session=_make_session(
            {
                "https://www.mubawab.tn/fr/st/tunis/appartements-a-vendre": mubawab_html,
            }
        ),
        gouvernorats_slugs=["tunis"],
        types_bien={"appartement": "appartements"},
    )

    t_scraper.discover_urls()
    m_scraper.discover_urls()
    assert BaseScraper.request_count == start + 2


@pytest.mark.parametrize(
    "status_code,body",
    [
        (403, "Forbidden"),
        (429, "Too Many Requests"),
        (200, "<html><body>Please complete the reCAPTCHA to continue</body></html>"),
        (200, "<html><body>Verify you are human - Cloudflare Turnstile</body></html>"),
    ],
)
def test_fetch_raises_scraping_blocked_error(status_code: int, body: str):
    url = "https://www.tayara.tn/listing/c/immobilier/appartements/"
    scraper = TayaraScraper(
        min_delay=0,
        max_delay=0,
        max_retries=2,
        robots_guard=_allow_all_guard(),
        session=_make_session({url: _mock_response(text=body, status_code=status_code)}),
    )
    with pytest.raises(ScrapingBlockedError):
        scraper.fetch(url)


def test_robots_guard_blocks_mubawab_pagination():
    guard = RobotsGuard()
    guard.load_rules_from_text(
        "https://www.mubawab.tn",
        "User-agent: *\nDisallow: /*:\n",
    )
    assert guard.is_allowed("https://www.mubawab.tn/fr/st/tunis/appartements-a-vendre")
    assert not guard.is_allowed(
        "https://www.mubawab.tn/fr/st/tunis/appartements-a-vendre:p:2"
    )

    scraper = MubawabScraper(
        min_delay=0,
        max_delay=0,
        robots_guard=guard,
        session=_make_session({}),
    )
    with pytest.raises(ScrapingBlockedError):
        scraper.fetch("https://www.mubawab.tn/fr/st/tunis/appartements-a-vendre:p:2")


def test_tayara_scraper_parses_next_data_skips_rentals_and_pii():
    listing_html = (FIXTURES / "tayara_listing.html").read_text(encoding="utf-8")
    detail_html = (FIXTURES / "tayara_detail.html").read_text(encoding="utf-8")
    listing_url = "https://www.tayara.tn/listing/c/immobilier/appartements/"
    detail_url = "https://www.tayara.tn/item/appartements/tunis/la-marsa/appartement-s2-la-marsa/65f1a2b3c4d5e6f7a8b9c0d1/"

    scraper = TayaraScraper(
        min_delay=0,
        max_delay=0,
        robots_guard=_allow_all_guard(),
        categories={"appartement": "appartements"},
        session=_make_session({listing_url: listing_html, detail_url: detail_html}),
    )

    hits, total, urls = scraper.parse_listing_page(listing_html)
    assert total == 3
    assert len(hits) == 3
    assert "adUserData" not in hits[0]
    assert "phone" not in hits[0]
    assert "publisher" not in hits[0]
    assert TayaraScraper.is_obvious_rental(hits[1])
    assert not TayaraScraper.is_obvious_rental(hits[0])

    discovered = scraper.discover_urls()
    assert len(discovered) == 2  # rental skipped

    listing = scraper.parse_listing(detail_url, detail_html)
    assert listing is not None
    assert listing.id == "tayara_65f1a2b3c4d5e6f7a8b9c0d1"
    assert listing.source == "tayara"
    assert listing.type_transaction == "vente"
    assert listing.prix_dt == 380000.0
    assert listing.surface_m2 == 115.0
    assert listing.nb_chambres == 2
    assert listing.nb_pieces == 3  # S+2 convention
    assert listing.nb_salles_bain == 2
    assert listing.gouvernorat == "Tunis"
    assert listing.ville == "La Marsa"
    assert listing.ascenseur == 1
    assert listing.climatisation == 1
    assert listing.parking == 1
    assert "SECRET_SELLER" not in listing.description_brute
    assert "SECRET_PUBLISHER" not in listing.description_brute
    assert "00000000" not in listing.description_brute


def test_mubawab_scraper_page1_only_custom_filter_and_price_bug_fix():
    listing_html = (FIXTURES / "mubawab_listing.html").read_text(encoding="utf-8")
    detail_html = (FIXTURES / "mubawab_detail.html").read_text(encoding="utf-8")
    listing_url = "https://www.mubawab.tn/fr/st/tunis/appartements-a-vendre"
    detail_url = "https://www.mubawab.tn/fr/a/1234567/appartement-el-aouina"

    scraper = MubawabScraper(
        min_delay=0,
        max_delay=0,
        robots_guard=_allow_all_guard(),
        gouvernorats_slugs=["tunis"],
        types_bien={"appartement": "appartements"},
        session=_make_session({listing_url: listing_html, detail_url: detail_html}),
    )

    page_urls = scraper.listing_urls()
    assert page_urls == [("appartement", "Tunis", listing_url)]
    assert all(":p:" not in url for _, _, url in page_urls)

    discovered = scraper.discover_urls()
    assert len(discovered) == 2
    assert all(":p:" not in url for _, url in discovered)

    listing = scraper.parse_listing(
        detail_url,
        detail_html,
        metadata={"type_bien": "appartement", "gouvernorat": "Tunis"},
    )
    assert listing is not None
    assert listing.id == "mubawab_1234567"
    assert listing.prix_dt == 455000.0  # NOT 10455000!
    assert listing.ville == "El Aouina"
    assert listing.gouvernorat == "Tunis"
    assert listing.surface_m2 == 120.0
    assert listing.nb_chambres == 2
    assert listing.nb_pieces == 3
    assert listing.nb_salles_bain == 2
    assert listing.ascenseur == 1
    assert listing.parking == 1
    assert listing.climatisation == 1
    assert listing.chauffage_central == 1


def test_tecnocasa_scraper_sitemap_estate_unescape_rooms_and_no_pii():
    detail_html = (FIXTURES / "tecnocasa_detail.html").read_text(encoding="utf-8")
    detail_url = "https://www.tecnocasa.tn/vendre/appartement/tunis/lac-2/98765.html"
    sitemap_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <urlset>
      <url><loc>{detail_url}</loc></url>
      <url><loc>https://www.tecnocasa.tn/louer/appartement/tunis/lac-2/11111.html</loc></url>
    </urlset>""".encode("utf-8")
    sitemap_gz = gzip.compress(sitemap_xml)

    scraper = TecnocasaScraper(
        min_delay=0,
        max_delay=0,
        robots_guard=_allow_all_guard(),
        session=_make_session(
            {
                TecnocasaScraper.SITEMAP_URL: _mock_response(content=sitemap_gz),
                detail_url: detail_html,
            }
        ),
    )

    discovered = scraper.discover_urls()
    assert discovered == [("appartement", detail_url)]

    estate = TecnocasaScraper.extract_estate(detail_html)
    assert "agency" not in estate
    assert "agent" not in estate

    listing = scraper.parse_listing(detail_url, detail_html)
    assert listing is not None
    assert listing.id == "tecnocasa_98765"
    assert listing.source == "tecnocasa"
    assert listing.prix_dt == 650000.0
    assert listing.surface_m2 == 145.0
    assert listing.nb_pieces == 4  # 4 pièces -> nb_pieces=4, nb_chambres=3
    assert listing.nb_chambres == 3
    assert listing.nb_salles_bain == 2
    assert listing.gouvernorat == "Tunis"
    assert listing.ville == "Les Berges du Lac 2"
    assert listing.etage == "2 étage"
    assert listing.ascenseur == 1
    assert listing.climatisation == 1
    assert listing.chauffage_central == 1
    assert listing.meuble == 0
    assert listing.parking == 1
    assert listing.piscine == 1
    assert "<p>" not in listing.description_brute
    assert "SECRET_AGENCY" not in listing.description_brute
    assert "SECRET_AGENT" not in listing.description_brute


def test_data_collector_aggregation_and_blocked_source_isolation():
    sample_listing = Listing(
        id="tayara_1",
        source="tayara",
        url="https://www.tayara.tn/item/1",
        type_transaction="vente",
        type_bien="appartement",
        titre="Appartement S+2",
        gouvernorat="Tunis",
        prix_dt=300000.0,
        surface_m2=100.0,
        nb_chambres=2,
        nb_pieces=3,
    )

    blocked = MagicMock(spec=BaseScraper)
    blocked.source_name = "mubawab"
    blocked.run.side_effect = ScrapingBlockedError("403 forbidden")

    working = MagicMock(spec=BaseScraper)
    working.source_name = "tayara"
    working.run.return_value = [sample_listing, sample_listing]

    collector = DataCollector([blocked, working])
    dataset = collector.collect_all(max_items_per_source=5)

    assert isinstance(dataset, Dataset)
    assert len(dataset) == 1
    blocked.run.assert_called_once()
    working.run.assert_called_once()
