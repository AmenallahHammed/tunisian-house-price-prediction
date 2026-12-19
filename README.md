[README (1).md](https://github.com/user-attachments/files/36590532/README.1.md)
# Tunisian House Price Prediction

An object-oriented machine learning project that collects Tunisian real estate listing data from permitted sources, standardizes and cleans it, and trains models to estimate property listing prices.

> **University project — Team of 4**
>
> The main learning objectives are web scraping, object-oriented programming (OOP), data engineering, preprocessing, and machine learning. Model accuracy is not the primary grading criterion; a clear, modular, reproducible pipeline is.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Scope and Assumptions](#scope-and-assumptions)
- [Data Sources](#data-sources)
- [Data Pipeline](#data-pipeline)
- [Dataset Schema](#dataset-schema)
- [Project Architecture](#project-architecture)
- [OOP Design](#oop-design)
- [Technologies](#technologies)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Machine Learning](#machine-learning)
- [Data Quality and Responsible Collection](#data-quality-and-responsible-collection)
- [Testing](#testing)
- [Team Responsibilities](#team-responsibilities)
- [Git Workflow](#git-workflow)
- [Project Roadmap](#project-roadmap)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Contributors](#contributors)

---

## Project Overview

The Tunisian real estate market contains property listings published across different websites, with information presented in different formats and levels of detail. This project aims to collect a small dataset of property listings in selected Tunisian regions and use it to demonstrate a complete machine learning workflow.

The application will:

1. Collect publicly accessible listing data from selected sources where automated collection is permitted.
2. Store the original extracted data.
3. Convert source-specific fields and values into a common format.
4. Clean, validate, and deduplicate the records.
5. Prepare features for machine learning.
6. Train regression models to estimate a property's advertised sale price.
7. Save a trained model and expose a reusable prediction interface.

The project is designed with an object-oriented architecture so that each stage can be developed, tested, and maintained independently.

## Objectives

### Software Engineering and OOP

- Use classes with clear responsibilities.
- Apply abstraction and inheritance to support multiple data sources.
- Use composition to coordinate pipeline components.
- Keep scraping, cleaning, processing, storage, and modeling separate.
- Make modules reusable, testable, and easy to extend.

### Data Engineering

- Extract relevant property attributes from listing pages.
- Preserve raw data for traceability and reprocessing.
- Standardize fields, locations, units, and value formats.
- Detect duplicates and invalid records.
- Export a consistent dataset for analysis and modeling.

### Machine Learning

- Define a price prediction task as a regression problem.
- Explore the dataset and its features.
- Train a baseline model and a second model for comparison.
- Evaluate the models using suitable regression metrics.
- Save and reuse the trained model.

## Scope and Assumptions

The initial project scope is intentionally limited:

- **Country:** Tunisia
- **Regions:** Selected governorates, cities, or neighborhoods agreed on by the team
- **Property types:** Houses, villas, and/or apartments, depending on available data
- **Transaction:** Sale listings only
- **Target variable:** Advertised property price in Tunisian dinars (TND)
- **Dataset size:** A small educational dataset; the target number will depend on source availability and permitted collection
- **Model goal:** Demonstrate a working end-to-end ML pipeline, not produce a market-grade valuation system

Sale prices and rental prices must not be mixed in the same target column. Rental listings can be added later as a separate task with a separate target definition.

## Data Sources

Potential Tunisian real estate sources to investigate include:

- [Mubawab Tunisia](https://www.mubawab.tn/)
- [Tayara Tunisia](https://www.tayara.tn/)
- [Immobilier.tn](https://www.immobilier.tn/)

These are candidate sources, not a guarantee that automated scraping is permitted or technically available. Before collecting data, the team must review each source's terms of use, robots.txt, access restrictions, and any applicable rules. Obtain permission or use an authorized feed/dataset when required.

The scraper should only collect necessary listing attributes. Do not collect personal contact details or bypass authentication, access controls, CAPTCHAs, or other technical restrictions.

## Data Pipeline

The planned workflow is:

```text
Approved real estate sources
            |
            v
      Source scrapers
            |
            v
       Raw listings
       JSON / CSV
            |
            v
   Standardization and
     data validation
            |
            v
     Cleaning and
    deduplication
            |
            v
   Unified processed
        dataset
            |
            v
 Feature engineering and
     preprocessing
            |
            v
   Train / test split
            |
            v
    Model training
            |
            v
 Model evaluation and
       persistence
            |
            v
    Price prediction
```

### Pipeline stages

1. **Extraction:** Each website scraper retrieves listing information and returns raw records.
2. **Raw storage:** Preserve extracted records before transformations.
3. **Standardization:** Map source-specific field names and values to the common schema.
4. **Cleaning:** Validate prices, areas, types, locations, and required fields; remove duplicates and unusable records.
5. **Processing:** Normalize text, convert numeric values, and prepare missing values.
6. **Feature engineering:** Create useful features such as price per square meter where appropriate.
7. **Training:** Fit regression models using the prepared data.
8. **Evaluation:** Report metrics on a held-out test set.
9. **Persistence and prediction:** Save the fitted preprocessing/model pipeline and use it for future predictions.

## Dataset Schema

The processed dataset will use a unified schema. Fields that are unavailable in a listing should be represented as missing values rather than guessed.

| Field | Type | Description | Required |
|---|---|---|---|
| `listing_id` | String | Unique internal listing identifier | Yes |
| `source` | String | Website or dataset source | Yes |
| `property_type` | String | Apartment, house, villa, etc. | Yes |
| `transaction_type` | String | Sale (initial scope) | Yes |
| `governorate` | String | Tunisian governorate | Preferred |
| `city` | String | City or locality | Preferred |
| `price_tnd` | Float | Advertised price in TND; target variable | Yes |
| `surface_m2` | Float | Property area in square meters | Yes |
| `rooms` | Integer | Total rooms, if available | No |
| `bedrooms` | Integer | Number of bedrooms | No |
| `bathrooms` | Integer | Number of bathrooms | No |
| `has_garden` | Boolean | Whether a garden is listed | No |
| `has_garage` | Boolean | Whether a garage is listed | No |
| `description` | String | Listing description | No |
| `listing_url` | String | Source listing URL, where retained | Preferred |
| `scraped_at` | Date | Date the record was collected | Yes |

### Example processed record

```json
{
  "listing_id": "sourceA_123",
  "source": "sourceA",
  "property_type": "villa",
  "transaction_type": "sale",
  "governorate": "Ariana",
  "city": "La Soukra",
  "price_tnd": 650000,
  "surface_m2": 250,
  "rooms": 5,
  "bedrooms": 4,
  "bathrooms": 2,
  "has_garden": true,
  "has_garage": true,
  "description": "Villa avec jardin et garage",
  "listing_url": "https://example.com/listing/123",
  "scraped_at": "2026-12-19"
}
```

This is an illustrative example only, not a real collected listing.

## Project Architecture

The codebase is organized by responsibility:

- `scraping/` — source-specific extraction and scraper coordination
- `data/` — listing representation, storage, cleaning, and standardization
- `features/` — feature engineering and transformations
- `models/` — training, evaluation, and prediction
- `pipeline/` — end-to-end workflow orchestration
- `utils/` — shared utilities such as logging
- `tests/` — automated tests for individual components

## OOP Design

| Class | Responsibility |
|---|---|
| `BaseScraper` | Abstract interface shared by all source scrapers |
| `WebsiteAScraper` | Extract raw listings from source A |
| `WebsiteBScraper` | Extract raw listings from source B |
| `DataCollector` | Coordinate scrapers and combine their results |
| `Listing` | Represent and validate a property listing |
| `DataStorage` | Save and load raw and processed data |
| `DataCleaner` | Remove duplicates and invalid records; handle data quality rules |
| `DataProcessor` | Standardize values and prepare a consistent dataset |
| `FeatureEngineer` | Create or select features for the model |
| `ModelTrainer` | Build, train, and evaluate regression models |
| `PricePredictor` | Load a saved model and generate predictions |
| `Pipeline` | Coordinate the complete workflow |

The source-specific scraper classes inherit from `BaseScraper`. The pipeline uses composition to coordinate independent components. Each class should have a focused responsibility and a small, documented public interface.

## Technologies

- **Python 3.10+** — main programming language
- **Requests** — HTTP requests, when permitted by the source
- **Beautiful Soup 4** — HTML parsing
- **Pandas** — tabular data processing
- **NumPy** — numerical operations
- **Scikit-learn** — preprocessing, regression, and evaluation
- **Joblib** — model persistence
- **PyYAML** — configuration files
- **Matplotlib / Seaborn** — exploratory analysis and visualization
- **Pytest** — testing
- **Jupyter Notebook** — exploratory data analysis
- **Git and GitHub** — collaboration and version control

If a source requires client-side rendering and permits automated access, a browser automation tool such as Playwright may be evaluated. Start with simpler tools and add dependencies only when needed.

## Repository Structure

```text
tunisian-house-price-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── config/
│   └── config.yaml
├── data/
│   ├── raw/
│   │   ├── source_a/
│   │   └── source_b/
│   ├── interim/
│   ├── processed/
│   └── README.md
├── notebooks/
│   └── exploratory_data_analysis.ipynb
├── models/
│   └── .gitkeep
├── reports/
│   └── figures/
├── src/
│   └── house_price_prediction/
│       ├── __init__.py
│       ├── scraping/
│       │   ├── __init__.py
│       │   ├── base_scraper.py
│       │   ├── source_a_scraper.py
│       │   ├── source_b_scraper.py
│       │   └── data_collector.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── listing.py
│       │   ├── data_storage.py
│       │   ├── data_cleaner.py
│       │   └── data_processor.py
│       ├── features/
│       │   ├── __init__.py
│       │   └── feature_engineer.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── model_trainer.py
│       │   └── price_predictor.py
│       ├── pipeline/
│       │   ├── __init__.py
│       │   └── pipeline.py
│       └── utils/
│           ├── __init__.py
│           └── logger.py
├── tests/
│   ├── test_scraper.py
│   ├── test_listing.py
│   ├── test_data_cleaner.py
│   ├── test_data_processor.py
│   └── test_model.py
└── main.py
```

## Installation

### Prerequisites

- Python 3.10 or newer
- Git
- A GitHub account
- An IDE such as VS Code or PyCharm

### Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/tunisian-house-price-prediction.git
cd tunisian-house-price-prediction
```

### Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Configuration

Keep configurable values out of source code. Use `config/config.yaml` for project settings such as:

- Selected sources
- Selected locations
- Request delay and timeout
- Raw and processed data paths
- Dataset output filename
- Model output path
- Training/test split settings
- Random seed

Example configuration:

```yaml
project:
  name: tunisian-house-price-prediction

data:
  raw_dir: data/raw
  interim_dir: data/interim
  processed_dir: data/processed
  output_file: house_listings.csv

scraping:
  request_timeout: 15
  delay_seconds: 3
  max_pages_per_source: 10

model:
  test_size: 0.2
  random_state: 42
  model_path: models/house_price_model.joblib
```

These values are starting examples and should be adjusted based on source rules and project requirements.

## Usage

The final project should provide a single entry point for running the complete pipeline.

```bash
python main.py
```

The pipeline is expected to:

1. Initialize configured scrapers.
2. Collect listing records.
3. Save raw data.
4. Standardize and clean the records.
5. Save the processed dataset.
6. Prepare features and train a model.
7. Evaluate the model.
8. Save the fitted model and preprocessing pipeline.

The exact commands may be extended as the project develops, for example to run scraping, processing, training, or prediction separately.

## Machine Learning

### Problem type

This is a **supervised regression problem**.

- **Input features:** Property type, location, surface area, rooms, bedrooms, bathrooms, and other reliably collected attributes
- **Target:** Advertised sale price in TND

### Candidate models

1. **Linear Regression** — simple baseline that is easy to explain.
2. **Random Forest Regressor** — captures nonlinear relationships and feature interactions.

The team may compare both models, but should prioritize a clear, reproducible training workflow over extensive tuning.

### Preprocessing

Typical preprocessing steps include:

- Imputing missing numeric values
- Imputing missing categorical values
- One-hot encoding categorical features
- Scaling numeric features when appropriate for the chosen model
- Splitting data into training and test sets

Preprocessing should be fitted on training data only. Use a scikit-learn `Pipeline` and `ColumnTransformer` to keep preprocessing and model inference consistent and avoid data leakage.

### Evaluation

Useful regression metrics include:

- **MAE (Mean Absolute Error):** Average absolute prediction error in TND
- **RMSE (Root Mean Squared Error):** Penalizes larger errors more strongly
- **R²:** Indicates how much target variance is explained by the model on the evaluation set

Metrics should be reported honestly and interpreted in light of the small, potentially biased dataset. Accuracy is not the main grading criterion for this project.

## Data Quality and Responsible Collection

Real estate listing data can be inconsistent or duplicated. The project should document its data quality decisions.

- Preserve raw data so cleaning can be repeated.
- Use consistent units (TND and square meters).
- Reject records with missing or invalid target prices or property areas.
- Detect duplicate listings using source IDs, URLs, and carefully chosen fallback keys.
- Normalize text and location names consistently.
- Treat missing values as unknown; do not invent listing attributes.
- Investigate extreme values instead of removing them automatically.
- Avoid mixing sale and rental listings.
- Record the collection date and source.
- Respect website terms, access rules, and applicable laws.
- Use reasonable request rates and avoid collecting personal information.

## Testing

Use `pytest` to test individual modules and the integrated pipeline.

Example:

```bash
pytest
```

Suggested tests:

- Listing validation rejects non-positive prices and areas.
- Cleaner removes duplicates and invalid records.
- Processor converts and standardizes expected input formats.
- Storage saves and reloads records correctly.
- Scraper parser works against saved HTML fixtures.
- Model trainer can fit a small synthetic or test dataset.
- Predictor returns a numeric prediction for valid input.
- Pipeline handles empty or malformed source results gracefully.

Tests should not repeatedly scrape live websites. Use saved HTML samples, mocked HTTP responses, or synthetic data for reliable automated testing.

## Team Responsibilities

Suggested division for a team of four:

| Team member | Main responsibility |
|---|---|
| Student 1 | Scraping architecture and source A scraper |
| Student 2 | Listing model, storage, cleaning, and standardization |
| Student 3 | Feature engineering, ML training, evaluation, and prediction |
| Student 4 | Pipeline integration, second scraper or shared module, tests, configuration, and documentation |

Responsibilities can be adjusted based on experience. Everyone should contribute code and participate in code reviews and integration.

## Git Workflow

Use feature branches and Pull Requests:

```text
main
├── feature/base-scraper
├── feature/source-a-scraper
├── feature/data-cleaner
├── feature/data-processor
├── feature/model-trainer
├── feature/pipeline
└── feature/tests
```

Example:

```bash
git checkout -b feature/data-cleaner

# Implement and test your changes

git add src/
git commit -m "Implement data cleaning module"
git push origin feature/data-cleaner
```

Open a Pull Request and request a teammate review before merging.

Team rules:

- Do not push directly to `main`.
- Keep branches focused on one feature.
- Use descriptive commit messages.
- Review changes before merging.
- Do not commit virtual environments, secrets, or large generated data files.
- Agree on class interfaces and the dataset schema before parallel development.

## Project Roadmap

### Phase 1 — Setup and design

- [ ] Create the GitHub repository
- [ ] Set up the Python environment and dependencies
- [ ] Create the package and folder structure
- [ ] Agree on the dataset schema and class interfaces
- [ ] Investigate and approve data sources
- [ ] Create GitHub Issues and assign responsibilities

### Phase 2 — Data collection

- [ ] Implement the base scraper
- [ ] Implement the first permitted source scraper
- [ ] Extract a sample of listings
- [ ] Validate extracted fields
- [ ] Save raw records
- [ ] Add a second source if feasible

### Phase 3 — Data engineering

- [ ] Implement the `Listing` class
- [ ] Implement data storage
- [ ] Implement cleaning and validation
- [ ] Implement standardization and processing
- [ ] Deduplicate records
- [ ] Export the unified processed dataset

### Phase 4 — Machine learning

- [ ] Perform exploratory data analysis
- [ ] Select and prepare features
- [ ] Implement a baseline regression model
- [ ] Implement a second model
- [ ] Evaluate and compare models
- [ ] Save the trained pipeline
- [ ] Implement a reusable prediction interface

### Phase 5 — Integration and presentation

- [ ] Connect all modules through the main pipeline
- [ ] Add unit tests and integration tests
- [ ] Verify the workflow from raw data to prediction
- [ ] Document architecture and design choices
- [ ] Prepare example predictions and visualizations
- [ ] Prepare the final report and demonstration

## Limitations

- The dataset will be small compared with real-world market datasets.
- Listing prices are advertised prices, not confirmed transaction prices.
- Some property attributes may be missing or inconsistently described.
- Selected regions and websites may introduce geographic or source bias.
- Duplicate listings or outdated advertisements may remain.
- A model trained on this dataset should not be used for financial or property valuation decisions.

## Future Improvements

Possible extensions include:

- Add more permitted data sources and locations.
- Build a Streamlit interface for interactive predictions.
- Visualize listing prices and price per square meter by location.
- Add feature importance or model explainability.
- Improve duplicate detection and location normalization.
- Track changes in listings over time, where permitted.
- Compare additional regression models.
- Package the pipeline as a command-line application.

## Contributors

This project is developed by a team of four students as part of a university project.

- Student 1 — Scraping
- Student 2 — Data engineering
- Student 3 — Machine learning
- Student 4 — Architecture and integration

Add contributor names and GitHub profile links here.

---

**Disclaimer:** This project is for educational purposes. Data collection must comply with the rules and terms of the selected sources. Predictions are estimates of advertised listing prices and are not professional real estate valuations.
