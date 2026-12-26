# Tunisian House Price Prediction

An object-oriented Python machine learning project that collects Tunisian real estate **sale** listings from permitted sources, unifies and cleans a multi-source dataset (Tayara, Mubawab, Menzili, Tecnocasa), and trains scikit-learn regression models to estimate advertised listing prices in TND.

> **University project — Team of 4 (ENSI MR1 — Programmation & AI)**
>
> Designed around clean object-oriented architecture, BeautifulSoup web scraping, regex text extraction, responsible crawling, reproducible data engineering, and leak-free ML evaluation.

---

## Table of Contents

- [Project Overview](#project-overview)
- [OOP Architecture & UML Diagram](#oop-architecture--uml-diagram)
- [Dataset Schema (23 Columns) & S+N Convention](#dataset-schema-23-columns--sn-convention)
- [Data Integration & Cleaning Funnel](#data-integration--cleaning-funnel)
- [Machine Learning Results & Drift Analysis](#machine-learning-results--drift-analysis)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Testing](#testing)
- [Responsible Scraping & Privacy](#responsible-scraping--privacy)
- [Git Workflow](#git-workflow)
- [Credits & Attribution](#credits--attribution)
- [Limitations](#limitations)

---

## Project Overview

The pipeline runs end to end through modular, testable classes:

1. **Extraction (`scraping/`):** Polite, `robots.txt`-aware scrapers built on `BaseScraper(ABC)` using `requests` + `BeautifulSoup`.
2. **Legacy Merge (`data/legacy_adapter.py`):** Unifies 6 real Tunisian real estate CSVs from two reference datasets into the canonical 23-column schema while masking PII and harmonizing `S+N` room counts.
3. **Cleaning (`data/data_cleaner.py`):** Sale-only filtering, non-residential/multi-unit removal, `x1000` price recovery, placeholder price rejection, plausibility bounds, PII verification assertion, cross-source deduplication, and IQR outlier flagging.
4. **Processing (`data/data_processor.py`):** Official Tunisian governorate/region normalization (24 governorates → 7 INS regions), floor parsing (`etage_num`), amenities & text signals extraction, house built-vs-land surface handling, `S+N` enforcement, and `groupe_bien` grouping.
5. **Modeling (`features/` & `models/`):** Leak-free scikit-learn `Pipeline` + `ColumnTransformer` comparing a hierarchical median `prix_m2` baseline against `LinearRegression`, `RandomForestRegressor`, and `HistGradientBoostingRegressor`.
6. **Prediction (`models/price_predictor.py` & `main.py`):** Loads the saved `joblib` bundle and predicts advertised prices with an honest `±median_pct_error` range.

---

## OOP Architecture & UML Diagram

The codebase explicitly demonstrates **abstraction (`ABC`)**, **inheritance (`<|--`)**, **composition (`*--`)**, **aggregation (`o--`)**, **encapsulation (`_protected`, `__private`, `@property`)**, **class variables**, **`@classmethod` / `@staticmethod`**, **dunder methods** (`__len__`, `__getitem__`, `__add__`, `__eq__`, `__str__`, `__repr__`), and **custom exceptions** (`InvalidListingError`, `ScrapingBlockedError`).

```mermaid
classDiagram
    class Listing {
        -float __prix_dt
        -float __surface_m2
        +list SCHEMA_COLUMNS
        +set ALLOWED_SOURCES
        +str id
        +str source
        +str type_transaction
        +str type_bien
        +prix_dt property
        +surface_m2 property
        +typologie property
        +prix_m2 property
        +from_dict(cls, row) Listing
        +to_dict(include_origin) dict
        +fallback_key() tuple
        +__str__() str
        +__eq__(other) bool
    }

    class Dataset {
        -list~Listing~ _items
        +__len__() int
        +__getitem__(idx) Listing
        +__add__(other) Dataset
        +deduplicate() Dataset
        +to_dataframe(include_origin) DataFrame
        +from_csv(cls, path) Dataset
    }

    class RateLimiter {
        +float min_delay
        +float max_delay
        +wait() float
    }

    class RobotsGuard {
        +is_allowed(url, session) bool
        +load_rules_from_text(base_url, text) void
    }

    class BaseScraper {
        <<abstract>>
        +int request_count
        #_session Session
        #_limiter RateLimiter
        #_robots RobotsGuard
        +fetch(url) str
        +discover_urls(max_urls)* list
        +parse_listing(url, html, metadata)* Listing
        +run(max_items, seen_ids) list~Listing~
    }

    class TayaraScraper {
        +discover_urls(max_urls) list
        +parse_listing(url, html, metadata) Listing
    }
    class MubawabScraper {
        +discover_urls(max_urls) list
        +parse_listing(url, html, metadata) Listing
    }
    class TecnocasaScraper {
        +discover_urls(max_urls) list
        +parse_listing(url, html, metadata) Listing
    }

    class DataCollector {
        -list~BaseScraper~ _scrapers
        +collect_all(max_items_per_source, seen_ids) Dataset
    }

    class DataStorage {
        +load_seen_ids(path) set
        +save_raw_listings(listings, path) void
        +save_dataset_csv(dataset, path) void
    }

    class LegacyCsvAdapter {
        +load_yahyahouimdi(dir) Dataset
        +load_chebil_ilef(dir) Dataset
        +load_all(y_dir, c_dir) Dataset
    }

    class DataCleaner {
        +clean(dataset) DataFrame
        +clean_dataframe(df) DataFrame
        +get_report() str
    }

    class DataProcessor {
        +process(df) DataFrame
        +build_train_ready(df) DataFrame
        +get_report() str
    }

    class FeatureEngineer {
        +select_features(df) tuple
        +build_preprocessor(model_kind) ColumnTransformer
    }

    class ModelTrainer {
        -FeatureEngineer _feature_engineer
        +train_and_compare(df) dict
        +save(path) void
    }

    class PricePredictor {
        +predict(listing) float
        +predict_with_range(listing) dict
    }

    class Pipeline {
        -DataStorage _storage
        -LegacyCsvAdapter _adapter
        -DataCleaner _cleaner
        -DataProcessor _processor
        -ModelTrainer _trainer
        +run_scrape() Dataset
        +run_prepare_data() tuple
        +run_train() dict
        +run_full() dict
    }

    BaseScraper *-- RateLimiter : composition
    BaseScraper *-- RobotsGuard : composition
    BaseScraper <|-- TayaraScraper : inherits
    BaseScraper <|-- MubawabScraper : inherits
    BaseScraper <|-- TecnocasaScraper : inherits
    DataCollector o-- BaseScraper : aggregation
    Dataset o-- Listing : contains
    ModelTrainer *-- FeatureEngineer : composition
    Pipeline *-- DataStorage : composition
    Pipeline *-- LegacyCsvAdapter : composition
    Pipeline *-- DataCleaner : composition
    Pipeline *-- DataProcessor : composition
    Pipeline *-- ModelTrainer : composition
    DataCollector --> Listing : produces
```

### Mapping to Course Concepts

| OOP / Scraping Concept | Where It Lives |
|---|---|
| Class vs instance attributes | `BaseScraper.request_count`, `Listing.SCHEMA_COLUMNS`, `Listing.ALLOWED_SOURCES` |
| Encapsulation & `@property` validation | `Listing.__prix_dt`, `Listing.__surface_m2`, read-only `Listing.typologie` & `Listing.prix_m2` |
| `@classmethod` & `@staticmethod` | `Listing.from_dict`, `Dataset.from_csv`, `TextExtractor.*` regex helpers |
| Dunder methods | `Listing` (`__str__`, `__repr__`, `__eq__`, `__hash__`), `Dataset` (`__len__`, `__getitem__`, `__iter__`, `__add__`) |
| `ABC`, inheritance, `super()`, polymorphism | `BaseScraper(ABC)` → `TayaraScraper`, `MubawabScraper`, `TecnocasaScraper` |
| Composition vs Aggregation | `BaseScraper *-- RateLimiter/RobotsGuard`, `Pipeline *-- Storage/Cleaner/Processor/Trainer`, `DataCollector o-- BaseScraper` |
| Custom exceptions | `InvalidListingError(ValueError)`, `ScrapingBlockedError(RuntimeError)` |
| Regular expressions (`re`) | `TextExtractor` (prices, surfaces, `S+N`, FR/AR transaction/negation, PII masking, `robots.txt` wildcards) |
| BeautifulSoup (`bs4`) | `MubawabScraper` (`find_all` + custom tag filter `_is_feature_tag`), `TayaraScraper` (`<script id="__NEXT_DATA__">`), `TecnocasaScraper` (Vue `:estate` + HTML description cleanup) |

---

## Dataset Schema (23 Columns) & S+N Convention

The canonical export (`data/processed/merged_listings_23col.csv`) strictly follows this UTF-8, PII-free 23-column schema:

```text
id, source, url, type_transaction, type_bien, titre, gouvernorat, ville,
prix_dt, surface_m2, nb_pieces, nb_chambres, nb_salles_bain, etage,
ascenseur, parking, piscine, climatisation, chauffage_central, meuble,
description_brute, date_scraping, date_publication
```

- **Prices:** in Tunisian Dinars (`DT`).
- **Surface:** in square meters (`m²`).
- **`type_transaction`:** `vente` / `location` / `inconnu` (cleaned dataset keeps `vente` only).
- **`type_bien`:** `appartement` / `maison_villa`.
- **`id`:** prefixed with source name (e.g., `tayara_...`, `mubawab_...`, `tecnocasa_...`, `menzili_legacy_0001`).
- **Unknown values:** empty string in CSV (`NaN` in pandas).
- **Encoding & privacy:** UTF-8, zero seller phone numbers or emails.
- **`S+N` convention:** **`S+1` = 1 bedroom + 1 living room (salon)** → `nb_chambres = 1`, `nb_pieces = 2`. In general, `nb_pieces = nb_chambres + 1` (e.g., studio/`S+0` → `0 / 1`, `S+2` → `2 / 3`, `S+3` → `3 / 4`). Verified 100% across all **9,228** rows that contain both counts. Because `nb_pieces` is linearly redundant with `nb_chambres`, `FeatureEngineer` passes `nb_chambres` only to regression models.

---

## Data Integration & Cleaning Funnel

Merged from 6 raw CSVs stored PII-sanitized under `data/raw/`:

| Origin | Sources | Raw Rows | Coverage |
|---|---|---|---|
| `yahyahouimdi` | `tayara`, `mubawab`, `tecnocasa` | 5,490 | Nationwide (24 governorates), `appartement` + `maison_villa`, 2026 |
| `chebil_ilef` | `menzili`, `mubawab`, `tayara` | 6,071 | Grand Tunis `appartement` (older snapshot) |

*(Note: 193 unmasked phone/email cells in `chebil_ilef/apartments_db.mubawab.csv` were sanitized to `[tel]` / `[email]` during import.)*

Funnel summary (see [cleaning_report.md](data/processed/cleaning_report.md)):

- Valid listings loaded via `Listing.from_dict`: **10,544** (after initial `Dataset` deduplication / invalid row skips)
- Sale-only filter (`vente`): **10,181** (363 dropped)
- Non-residential / multi-unit / buyer-search filter: **10,060** (121 dropped)
- Thousands heuristic (`x1000`): 458 scaled, 32 invalidated; placeholder prices (`1 111 000`, `1 234 567`, ...): 22 invalidated
- Bounds enforced (`prix_dt` `[50k; 10M]`, `surface_m2` `[30; 2,500]`, `prix_m2` `[300; 15,000]`)
- Cross-source & fallback deduplication (preferring richer / newer rows): **9,904** final cleaned rows
  - By source: `tayara` **3,967** · `mubawab` **2,953** · `menzili` **1,825** · `tecnocasa` **1,159**
  - By property type: `appartement` **7,815** · `maison_villa` **2,089**
  - By origin: `chebil_ilef` **5,535** · `yahyahouimdi` **4,369**
- IQR × 2.5 outliers flagged: **73**
- **Train-ready rows (valid `prix_dt`):** **8,806** (verified **0** leftover phone numbers/emails in `titre` and `description_brute`)

![Median price per m2 by governorate](reports/figures/prix_m2_by_governorate.png)

---

## Machine Learning Results & Drift Analysis

Evaluated on a **locked held-out test set** (`N = 1,762`, 20% split stratified by `type_bien + data_origin`, `random_state = 42`). All imputers, scalers, and encoders fit strictly on training data inside a scikit-learn `Pipeline` + `ColumnTransformer`. **`prix_m2` is strictly excluded from model input features** to prevent target leakage.

| Model | MAE (DT) | RMSE (DT) | R² | Median % Error | Within ±20% |
|---|---:|---:|---:|---:|---:|
| `baseline_median_prix_m2` | 142,410 | 329,565 | 0.346 | 21.3% | 48.0% |
| `linear_regression` (log target) | 143,455 | 445,229 | -0.194 | 22.0% | 46.8% |
| `random_forest` (log target) | 129,015 | 277,828 | 0.535 | 20.9% | 48.4% |
| **`hist_gradient_boosting` (best)** | **117,534** | **257,041** | **0.602** | **18.1%** | **54.8%** |

*(Unregularized log-target `LinearRegression` suffers extreme `expm1` tail errors on rare categories, demonstrating why regularized/tree models outperform plain OLS on noisy real estate data.)*

![Model comparison](reports/figures/model_comparison.png)

### Per-Origin Breakdown & Temporal Drift

Because `chebil_ilef` covers older Grand Tunis apartments only while `yahyahouimdi` covers all of Tunisia (including villas/houses) in 2026, we evaluate both separately:

| Data Origin | Test N | MAE (DT) | Median % Error | Within ±20% | Grand Tunis Apt Median `prix_m2` |
|---|---:|---:|---:|---:|---:|
| `chebil_ilef` | 967 | 88,852 | 16.3% | 59.6% | 2,600 DT/m² |
| `yahyahouimdi` | 795 | 152,422 | 20.4% | 48.9% | 2,730 DT/m² |

Observed drift on comparable Grand Tunis apartments is **+5.0% median** (`2,600` → `2,730 DT/m²`).

![Price drift Grand Tunis apartments](reports/figures/price_drift_grand_tunis.png)

---

## Repository Structure

```text
tunisian-house-price-prediction/
├── config/config.yaml
├── data/
│   ├── README.md
│   ├── raw/{yahyahouimdi,chebil_ilef}/
│   ├── interim/
│   └── processed/
│       ├── merged_listings_23col.csv
│       ├── dataset_immo_tunisie_clean.csv
│       ├── dataset_immo_tunisie_train_ready.csv
│       └── cleaning_report.md
├── models/.gitkeep
├── notebooks/exploratory_data_analysis.ipynb
├── reports/
│   ├── model_metrics.json
│   └── figures/
├── src/house_price_prediction/
│   ├── utils/      # logger.py, text_extractor.py, robots_guard.py
│   ├── data/       # exceptions.py, listing.py, dataset.py, data_storage.py,
│   │               # legacy_adapter.py, data_cleaner.py, data_processor.py
│   ├── scraping/   # rate_limiter.py, base_scraper.py, tayara_scraper.py,
│   │               # mubawab_scraper.py, tecnocasa_scraper.py, data_collector.py
│   ├── features/   # feature_engineer.py
│   ├── models/     # model_trainer.py, price_predictor.py
│   └── pipeline/   # pipeline.py
├── tests/
│   ├── fixtures/   # offline HTML snapshots (no live requests in tests)
│   └── test_*.py   # 36 unit & integration tests
├── main.py
├── pyproject.toml
└── requirements.txt
```

---

## Installation

Requires Python 3.10+.

```fish
# Using uv (recommended) — fish shell
uv venv --python 3.12 .venv
source .venv/bin/activate.fish
uv pip install -r requirements.txt
```

For bash/zsh:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

```fish
# Show CLI options
python main.py --help

# Run full merge + clean + process + train pipeline (offline, no live scraping)
python main.py --mode full

# Run individual stages
python main.py --mode prepare
python main.py --mode train

# Optional polite live scraping (respects robots.txt and rate limits)
python main.py --mode scrape --sources tayara,tecnocasa --max-items 10

# Predict price for a single property (S+2 = 2 bedrooms + salon)
python main.py --mode predict \
  --type-bien appartement \
  --region "Grand Tunis" \
  --gouvernorat Ariana \
  --ville ennasr \
  --surface 120 \
  --chambres 2 \
  --salles-bain 2 \
  --etage 2 \
  --ascenseur --parking --climatisation --chauffage-central
```

Example output:

```text
Estimated price (hist_gradient_boosting): 378,500 DT
Range (±18.1% median test error): 310,200 DT – 446,800 DT
```

---

## Testing

All 36 automated tests run completely offline using mocked HTTP sessions, saved HTML fixtures, and synthetic datasets:

```fish
pytest
```

Covers: regex & PII masking, wildcard `robots.txt` rules (incl. Mubawab `Disallow: /*:`), `Listing` encapsulation & dunders, `Dataset` operations, abstract `BaseScraper`, circuit breaker on 403/429/CAPTCHA, all 3 site parsers (incl. Mubawab photo-count price bug fix & Tecnocasa `:estate` JSON), `DataCollector` aggregation, `LegacyCsvAdapter` `S+N` conversion & PII masking, `DataCleaner`, `DataProcessor`, leakage guards, `ModelTrainer`, `PricePredictor`, and `Pipeline`.

---

## Responsible Scraping & Privacy

- Wildcard-aware `RobotsGuard` checks `robots.txt` before every request.
  - **Mubawab:** `Disallow: /*:` blocks `:p:2` pagination — `MubawabScraper` strictly requests **page 1 only** per `(governorate, property_type)`.
- Jittered rate limiting (`1.5–3.5s` between requests) via `RateLimiter`.
- Circuit breaker raises `ScrapingBlockedError` immediately on `403`, `429`, or CAPTCHA markers (never bypasses protections).
- Never reads or stores seller contact objects (`adUserData`, `publisher`, `agency`, `agent`).
- Masks phone numbers and email addresses in free text (`[tel]` / `[email]`) and **asserts zero PII** during cleaning.

---

## Git Workflow

- Do not push directly to `main`; develop on feature branches and open Pull Requests.
- Never commit `.venv/`, `.env`, secrets, or `.joblib` model binaries.
- Keep `pytest` green before opening a PR.

---

## Credits & Attribution

This project builds upon and refactors ideas and public datasets from two Tunisian open-source repositories, re-architected into a modular OOP pipeline using `BeautifulSoup`, `requests`, and `scikit-learn`:

1. **[yahyahouimdi/Tunisian-real-estate-price-prediction-model](https://github.com/yahyahouimdi/Tunisian-real-estate-price-prediction-model)** (MIT License, © 2026 Yahya Houimdi) — primary scraping structure, regex/location normalization ideas, 23-column French schema, and Tayara/Mubawab/Tecnocasa raw CSVs (`data/raw/yahyahouimdi/`).
2. **[Chebil-Ilef/Apartment-Price-Predictor](https://github.com/Chebil-Ilef/Apartment-Price-Predictor)** — legacy Grand Tunis apartment CSVs from Menzili, Mubawab, and Tayara (`data/raw/chebil_ilef/`, PII-masked before storage).

All OOP refactoring, unified `S+N` (`nb_pieces = nb_chambres + 1`) standardization, `BeautifulSoup` filter parsers, PII sanitization/assertions, cross-source deduplication, drift evaluation, CLI, and offline test suite were written for this repository.

---

## Limitations

- Advertised listing prices are not final transaction prices.
- `chebil_ilef` data is Grand Tunis apartments only and older than `yahyahouimdi`'s 2026 listings.
- Free-text descriptions leave many amenities unmentioned (encoded distinctly as unknown rather than `False`).
- Predictions are educational estimates and not professional real estate valuations.
