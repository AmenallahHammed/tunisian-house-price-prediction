"""
Scraper autonome des annonces immobilières (vente) de tayara.tn.
Installation : pip install requests beautifulsoup4
Lancement    : python scraper_tayara.py
"""

from typing import Optional

from data_storage import DataStorage
from listing_processor import ListingProcessor
from pipeline import Pipeline
from tayara_scraper import TayaraScraper

OUT_CSV = "annonces_tayara.csv"


def run(max_pages: Optional[int] = None, out_csv: str = OUT_CSV) -> None:
    Pipeline(TayaraScraper(), ListingProcessor(), DataStorage(out_csv)).run(max_pages)


if __name__ == "__main__":
    run(max_pages=1)  # test ; remplacer par run() pour tout collecter