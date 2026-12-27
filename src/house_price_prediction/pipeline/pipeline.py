"""End-to-end orchestration pipeline combining scraping, cleaning, and ML training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pandas as pd

from house_price_prediction.data.data_cleaner import DataCleaner
from house_price_prediction.data.data_processor import DataProcessor
from house_price_prediction.data.data_storage import DataStorage
from house_price_prediction.data.dataset import Dataset
from house_price_prediction.data.legacy_adapter import LegacyCsvAdapter
from house_price_prediction.data.listing import Listing
from house_price_prediction.models.model_trainer import ModelTrainer
from house_price_prediction.scraping.data_collector import DataCollector
from house_price_prediction.scraping.menzili_scraper import MenziliScraper
from house_price_prediction.scraping.mubawab_scraper import MubawabScraper
from house_price_prediction.scraping.tayara_scraper import TayaraScraper
from house_price_prediction.scraping.tecnocasa_scraper import TecnocasaScraper
from house_price_prediction.utils.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_SOURCES = ("tayara", "mubawab", "tecnocasa", "menzili")


class Pipeline:
    """Orchestrates data collection, preparation, and model training via composition."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        cleaning_cfg = config.get("cleaning", {})
        model_cfg = config.get("model", {})

        self._storage = DataStorage()
        self._adapter = LegacyCsvAdapter()
        self._cleaner = DataCleaner(bounds=cleaning_cfg.get("bounds"))
        self._processor = DataProcessor(
            min_gouv_count=int(cleaning_cfg.get("min_gouv_count", 10)),
            min_ville_count=int(cleaning_cfg.get("min_ville_count", 5)),
        )
        self._trainer = ModelTrainer(
            test_size=float(model_cfg.get("test_size", 0.2)),
            random_state=int(model_cfg.get("random_state", 42)),
            use_log_target=bool(model_cfg.get("use_log_target", True)),
        )

    def _build_scrapers(self, sources: Optional[list[str]] = None) -> list[Any]:
        scraping_cfg = self.config.get("scraping", {})
        min_delay = float(scraping_cfg.get("min_delay_seconds", 1.5))
        max_delay = float(scraping_cfg.get("max_delay_seconds", 3.5))
        timeout = int(scraping_cfg.get("request_timeout", 20))
        respect_robots = bool(scraping_cfg.get("respect_robots_txt", True))
        governorates = scraping_cfg.get("mubawab_governorates")

        selected = [s.strip().lower() for s in (sources or list(_DEFAULT_SOURCES)) if s.strip()]
        scrapers: list[Any] = []
        for name in selected:
            if name == "tayara":
                scrapers.append(
                    TayaraScraper(
                        min_delay=min_delay,
                        max_delay=max_delay,
                        timeout=timeout,
                        respect_robots=respect_robots,
                    )
                )
            elif name == "mubawab":
                scrapers.append(
                    MubawabScraper(
                        gouvernorats_slugs=governorates,
                        min_delay=min_delay,
                        max_delay=max_delay,
                        timeout=timeout,
                        respect_robots=respect_robots,
                    )
                )
            elif name == "tecnocasa":
                scrapers.append(
                    TecnocasaScraper(
                        min_delay=min_delay,
                        max_delay=max_delay,
                        timeout=timeout,
                        respect_robots=respect_robots,
                    )
                )
            elif name == "menzili":
                scrapers.append(
                    MenziliScraper(
                        min_delay=min_delay,
                        max_delay=max_delay,
                        timeout=timeout,
                        respect_robots=respect_robots,
                    )
                )
            else:
                raise ValueError(f"Unknown scraper source: '{name}'. Expected one of {_DEFAULT_SOURCES}.")
        return scrapers

    def run_scrape(
        self,
        max_items: Optional[int] = None,
        sources: Optional[list[str]] = None,
    ) -> Dataset:
        """Collect fresh listings from selected portals and persist to interim CSV."""
        scraping_cfg = self.config.get("scraping", {})
        data_cfg = self.config.get("data", {})
        limit = (
            int(max_items)
            if max_items is not None
            else int(scraping_cfg.get("max_items_per_source", 20))
        )

        interim_dir = Path(data_cfg.get("interim_dir", "data/interim"))
        scraped_path = interim_dir / "scraped_listings.csv"
        seen_ids = self._storage.load_seen_ids(scraped_path) if scraped_path.exists() else set()

        scrapers = self._build_scrapers(sources=sources)
        collector = DataCollector(scrapers)
        dataset = collector.collect_all(max_items_per_source=limit, seen_ids=seen_ids)

        if len(dataset) > 0:
            if scraped_path.exists():
                existing = Dataset.from_csv(scraped_path, data_origin="live")
                merged = (existing + dataset).deduplicate()
            else:
                merged = dataset.deduplicate()
            self._storage.save_dataset_csv(merged, scraped_path, include_origin=False)
            logger.info(
                "Saved %d new scraped listings (%d total) to %s",
                len(dataset),
                len(merged),
                scraped_path,
            )
            return merged
        else:
            logger.warning("Scraping returned 0 new listings.")
            if scraped_path.exists():
                return Dataset.from_csv(scraped_path, data_origin="live")
        return dataset

    def run_prepare_data(
        self,
        scraped_dataset: Optional[Dataset] = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Load, merge, clean, enrich, and save datasets plus markdown report."""
        data_cfg = self.config.get("data", {})
        legacy_cfg = data_cfg.get("legacy_sources", {})
        outputs_cfg = data_cfg.get("outputs", {})

        yahyahouimdi_dir = legacy_cfg.get("yahyahouimdi_dir", "data/raw/yahyahouimdi")
        chebil_ilef_dir = legacy_cfg.get("chebil_ilef_dir", "data/raw/chebil_ilef")

        combined = self._adapter.load_all(yahyahouimdi_dir, chebil_ilef_dir)
        if scraped_dataset is None:
            interim_dir = Path(data_cfg.get("interim_dir", "data/interim"))
            scraped_path = interim_dir / "scraped_listings.csv"
            if scraped_path.exists():
                scraped_dataset = Dataset.from_csv(scraped_path, data_origin="live")
                logger.info("Loaded %d live scraped listings from %s", len(scraped_dataset), scraped_path)
        if scraped_dataset is not None and len(scraped_dataset) > 0:
            # Put fresh live rows FIRST so deduplicate() prefers them over legacy copies.
            combined = scraped_dataset + combined
        combined = combined.deduplicate()

        clean_df = self._cleaner.clean(combined)

        # Export strict 23-column merged CSV after S+N normalization and PII masking.
        merged_23_path = outputs_cfg.get("merged_23col", "data/processed/merged_listings_23col.csv")
        schema_cols = [c for c in Listing.SCHEMA_COLUMNS if c in clean_df.columns]
        self._storage.save_dataframe(clean_df[schema_cols], merged_23_path)

        enriched_df = self._processor.process(clean_df)
        train_ready_df = self._processor.build_train_ready(enriched_df, drop_outliers=False)

        clean_enriched_path = outputs_cfg.get(
            "clean_enriched", "data/processed/dataset_immo_tunisie_clean.csv"
        )
        train_ready_path = outputs_cfg.get(
            "train_ready", "data/processed/dataset_immo_tunisie_train_ready.csv"
        )
        report_path = outputs_cfg.get("cleaning_report", "data/processed/cleaning_report.md")

        self._storage.save_dataframe(enriched_df, clean_enriched_path)
        self._storage.save_dataframe(train_ready_df, train_ready_path)

        report_md = "\n\n".join(
            [
                "# Data Cleaning & Processing Report",
                self._cleaner.get_report(),
                self._processor.get_report(),
            ]
        )
        self._storage.save_text(report_md, report_path)
        logger.info(
            "Prepared data: %d enriched rows, %d train-ready rows",
            len(enriched_df),
            len(train_ready_df),
        )
        return enriched_df, train_ready_df

    def run_train(self, df: Optional[pd.DataFrame] = None) -> dict[str, Any]:
        """Train and compare models, then save the best bundle and metrics JSON."""
        data_cfg = self.config.get("data", {})
        outputs_cfg = data_cfg.get("outputs", {})
        model_cfg = self.config.get("model", {})

        if df is None:
            train_ready_path = outputs_cfg.get(
                "train_ready", "data/processed/dataset_immo_tunisie_train_ready.csv"
            )
            df = self._storage.load_dataframe(train_ready_path)

        results = self._trainer.train_and_compare(df)
        model_path = model_cfg.get("model_path", "models/house_price_model.joblib")
        metrics_path = model_cfg.get("metrics_path", "reports/model_metrics.json")
        self._trainer.save(model_path)
        self._trainer.save_metrics(metrics_path)
        return results

    def run_full(
        self,
        scrape: bool = False,
        max_items: Optional[int] = None,
        sources: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Run optional scraping followed by data preparation and model training."""
        scraped = self.run_scrape(max_items=max_items, sources=sources) if scrape else None
        enriched_df, train_ready_df = self.run_prepare_data(scraped_dataset=scraped)
        results = self.run_train(df=train_ready_df)
        return {
            "scraped_count": len(scraped) if scraped is not None else 0,
            "enriched_count": len(enriched_df),
            "train_ready_count": len(train_ready_df),
            "training": results,
        }
