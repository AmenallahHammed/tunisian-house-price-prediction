# Tunisian House Price Prediction

An object-oriented Python machine learning project that collects Tunisian real estate **sale** listings from permitted sources, unifies and cleans a multi-source dataset (Tayara, Mubawab, Menzili, Tecnocasa), and trains regression models to estimate advertised listing prices in TND.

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
- [Limitations](#limitations)

---

## Project Overview

The pipeline runs end to end through modular, testable classes:

1. **Extraction (`scraping/`):** Polite, `robots.txt`-aware scrapers built on `BaseScraper(ABC)` using `requests` + `BeautifulSoup` for Tayara, Mubawab, Menzili, and Tecnocasa.
2. **Data Merge (`data/old_data_adapter.py`):** Loads the two archived old data batches (**old/national** and **old/grand_tunis**) into the canonical 23-column schema, masking PII and harmonizing `S+N` room counts. Fresh live scrape output is stored as **new** data under `data/raw/new/`.
3. **Cleaning (`data/data_cleaner.py`):** Sale-only filtering, non-residential/multi-unit removal, `x1000` price recovery, placeholder price rejection, plausibility bounds, PII verification assertion, cross-source deduplication (preferring new rows), and IQR outlier flagging.
4. **Processing (`data/data_processor.py`):** Official Tunisian governorate/region normalization (24 governorates → 7 INS regions), floor parsing (`etage_num`), amenities & text signals extraction, house built-vs-land surface handling, `S+N` enforcement, and `groupe_bien` grouping.
5. **Modeling (`features/` & `models/`):** Leak-free scikit-learn `Pipeline` + `ColumnTransformer` comparing a hierarchical median `prix_m2` baseline against `LinearRegression`, `RandomForestRegressor`, `HistGradientBoostingRegressor`, and optional `XGBRegressor` (CUDA when available, CPU fallback).
6. **Prediction (`models/price_predictor.py` & `main.py`):** Loads the saved `joblib` bundle and predicts advertised prices with an honest `±median_pct_error` range.

---

## OOP Architecture & UML Diagram

The codebase explicitly demonstrates **abstraction (`ABC`)**, **inheritance (`<|--`)**, **composition (`*--`)**, **aggregation (`o--`)**, **encapsulation** (`_protected`, `__private`, `@property`), **class variables**, **`@classmethod` / `@staticmethod`**, **dunder methods** (`__len__`, `__getitem__`, `__add__`, `__eq__`, `__str__`, `__repr__`), and **custom exceptions** (`InvalidListingError`, `ScrapingBlockedError`).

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
    class MenziliScraper {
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

    class OldDataAdapter {
        +load_old_national(dir) Dataset
        +load_old_grand_tunis(dir) Dataset
        +load_all(dir_a, dir_b) Dataset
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
        -OldDataAdapter _adapter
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
    BaseScraper <|-- MenziliScraper : inherits
    DataCollector o-- BaseScraper : aggregation
    Dataset o-- Listing : contains
    ModelTrainer *-- FeatureEngineer : composition
    Pipeline *-- DataStorage : composition
    Pipeline *-- OldDataAdapter : composition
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
| `ABC`, inheritance, `super()`, polymorphism | `BaseScraper(ABC)` → `TayaraScraper`, `MubawabScraper`, `TecnocasaScraper`, `MenziliScraper` |
| Composition vs Aggregation | `BaseScraper *-- RateLimiter/RobotsGuard`, `Pipeline *-- Storage/Cleaner/Processor/Trainer`, `DataCollector o-- BaseScraper` |
| Custom exceptions | `InvalidListingError(ValueError)`, `ScrapingBlockedError(RuntimeError)` |
| Regular expressions (`re`) | `TextExtractor` (prices, surfaces, `S+N`, FR/AR transaction/negation, PII masking, `robots.txt` wildcards) |
| BeautifulSoup (`bs4`) | `MubawabScraper` (`find_all` + custom tag filter `_is_feature_tag`), `TayaraScraper` (`<script id="__NEXT_DATA__">`), `TecnocasaScraper` (Vue `:estate` + HTML description cleanup), `MenziliScraper` (JSON-LD + sitemap discovery) |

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
- **`id`:** prefixed with source name (e.g., `tayara_...`, `mubawab_...`, `tecnocasa_...`, `menzili_old_0001`).
- **Unknown values:** empty string in CSV (`NaN` in pandas).
- **Encoding & privacy:** UTF-8, zero seller phone numbers or emails.
- **`S+N` convention:** **`S+1` = 1 bedroom + 1 living room (salon)** → `nb_chambres = 1`, `nb_pieces = 2`. In general, `nb_pieces = nb_chambres + 1` (e.g., studio/`S+0` → `0 / 1`, `S+2` → `2 / 3`, `S+3` → `3 / 4`). Verified 100% across all **10,376** rows that contain both counts. Because `nb_pieces` is linearly redundant with `nb_chambres`, `FeatureEngineer` passes `nb_chambres` only to regression models.

---

## Data Integration & Cleaning Funnel

The project combines three batches stored PII-sanitized under `data/raw/`:

| Data batch | Folder | Sources | Raw Rows | Coverage |
|---|---|---|---|---|
| Old national | `data/raw/old/national/` | `tayara`, `mubawab`, `tecnocasa` | 5,490 | Nationwide (24 governorates), `appartement` + `maison_villa`, 2026 |
| Old Grand Tunis | `data/raw/old/grand_tunis/` | `menzili`, `mubawab`, `tayara` | 6,071 | Grand Tunis `appartement` (older snapshot) |
| New live scrape | `data/raw/new/` | `tayara`, `mubawab`, `tecnocasa`, `menzili` | 1,621 | Fresh live listings across all 4 portals |

*(Note: phone/email cells in the archived Mubawab batch were sanitized to `[tel]` / `[email]` during import.)*

Funnel summary (see [cleaning_report.md](data/processed/cleaning_report.md)):

- Raw loaded via `Listing.from_dict`: **12,649** valid rows (533 invalid rows skipped); **11,546** remain after initial `Dataset` deduplication
- Sale-only filter (`vente`): **11,183** (363 dropped)
- Non-residential / multi-unit / buyer-search filter: **11,045** (138 dropped)
- Missing/duplicate IDs: **0** dropped
- Thousands heuristic (`x1000`): 464 scaled, 32 invalidated; placeholder prices (`1 111 000`, `1 234 567`, ...): 24 invalidated
- Bounds enforced (`prix_dt` `[50k; 10M]`, `surface_m2` `[30; 2,500]`, `prix_m2` `[300; 15,000]`): 308 prices, 238 surfaces, 104 bedroom counts, 42 bathroom counts, 16 low-`prix_m2` surfaces, and 11 high-`prix_m2` prices invalidated
- Cross-source & fallback deduplication (preferring richer / newer rows): **10,856** final cleaned rows (189 dropped)
  - By source: `tayara` **4,181** · `mubawab` **3,183** · `menzili` **2,135** · `tecnocasa` **1,357**
  - By property type: `appartement` **8,471** · `maison_villa` **2,385**
  - By origin: `old` **9,311** · `new` **1,545**
- IQR × 2.5 outliers flagged: **80**
- **Train-ready rows (valid `prix_dt`):** **9,698** (verified **0** leftover phone numbers/emails in `titre` and `description_brute`)

![Median price per m2 by governorate](reports/figures/prix_m2_by_governorate.png)

---

## Machine Learning Results & Drift Analysis

Evaluated on a **locked held-out test set** (`N = 1,948`, 20% split grouped by `groupe_bien`, `random_state = 42`). All imputers, scalers, and encoders fit strictly on training data inside a scikit-learn `Pipeline` + `ColumnTransformer`. **`prix_m2` is strictly excluded from model input features** to prevent target leakage.

| Model | MAE (DT) | RMSE (DT) | R² | Median % Error | Within ±20% |
|---|---:|---:|---:|---:|---:|
| `baseline_median_prix_m2` | 144,843 | 291,706 | 0.443 | 22.6% | 45.1% |
| `linear_regression` (log target) | 138,367 | 261,101 | 0.554 | 22.9% | 44.1% |
| `random_forest` (log target) | 125,237 | 239,269 | 0.625 | 20.5% | 49.1% |
| `hist_gradient_boosting` (log target) | 117,438 | 221,443 | 0.679 | 18.3% | 53.2% |
| **`xgboost_gpu` (best, log target)** | **114,404** | **217,726** | **0.690** | **18.2%** | **54.6%** |

*(When XGBoost or CUDA is unavailable the trainer automatically falls back to `hist_gradient_boosting` or `xgboost_cpu`.)*

![Model comparison](reports/figures/model_comparison.png)

### Per-Origin Breakdown & Temporal Drift

The `old` batch covers archived snapshots, while `new` contains fresh live listings collected across all four portals:

| Data Origin | Test N | MAE (DT) | Median % Error | Within ±20% | Grand Tunis Apt Median `prix_m2` |
|---|---:|---:|---:|---:|---:|
| `old` | 1,654 | 109,026 | 18.0% | 54.8% | 2,636 DT/m² |
| `new` | 294 | 144,661 | 18.8% | 53.4% | 2,788 DT/m² |

Observed drift on comparable Grand Tunis apartments is **+5.8% median** (`2,636` → `2,788 DT/m²`).

![Price drift Grand Tunis apartments](reports/figures/price_drift_grand_tunis.png)

---

## Repository Structure

```text
tunisian-house-price-prediction/
├── config/config.yaml
├── data/
│   ├── README.md
│   ├── raw/
│   │   ├── old/
│   │   │   ├── national/   # tayara.csv, mubawab.csv, tecnocasa.csv
│   │   │   └── grand_tunis/ # menzili.csv, mubawab.csv, tayara.csv
│   │   └── new/            # scraped_listings.csv (live scrape output)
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
│   │               # old_data_adapter.py, data_cleaner.py, data_processor.py
│   ├── scraping/   # rate_limiter.py, base_scraper.py, tayara_scraper.py,
│   │               # mubawab_scraper.py, tecnocasa_scraper.py,
│   │               # menzili_scraper.py, data_collector.py
│   ├── features/   # feature_engineer.py
│   ├── models/     # model_trainer.py, price_predictor.py
│   └── pipeline/   # pipeline.py
├── tests/
│   ├── fixtures/   # offline HTML snapshots (no live requests in tests)
│   └── test_*.py   # 40 unit & integration tests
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
Estimated price (xgboost_gpu): 365,900 DT
Range (±18.2% median test error): 299,400 DT – 432,400 DT
```

---

## Testing

All 40 automated tests run completely offline using mocked HTTP sessions, saved HTML fixtures, and synthetic datasets:

```fish
pytest
```

Covers: regex & PII masking, wildcard `robots.txt` rules (incl. Mubawab `Disallow: /*:`), `Listing` encapsulation & dunders, `Dataset` operations, abstract `BaseScraper`, circuit breaker on 403/429/CAPTCHA, all 4 site parsers (incl. Mubawab photo-count price bug fix & Tecnocasa `:estate` JSON & Menzili JSON-LD), `DataCollector` aggregation, `OldDataAdapter` `S+N` conversion & PII masking, `DataCleaner`, `DataProcessor`, leakage guards, `ModelTrainer`, `PricePredictor`, and `Pipeline`.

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

## Limitations

- Advertised listing prices are not final transaction prices.
- The `old` Grand Tunis batch covers apartments only and predates the refreshed `new` live scrape.
- Free-text descriptions leave many amenities unmentioned (encoded distinctly as unknown rather than `False`).
- Predictions are educational estimates and not professional real estate valuations.
