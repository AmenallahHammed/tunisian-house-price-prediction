# Data Directory

- `raw/yahyahouimdi/` — Raw 23-column CSVs collected from Tayara, Mubawab, and Tecnocasa (`yahyahouimdi/Tunisian-real-estate-price-prediction-model`, MIT License).
- `raw/chebil_ilef/` — Legacy Grand Tunis apartment CSVs from Menzili, Mubawab, and Tayara (`Chebil-Ilef/Apartment-Price-Predictor`), PII-masked before storage.
- `interim/` — Intermediate artifacts produced between stages (e.g., adapted raw listings).
- `processed/` — Final unified outputs:
  - `merged_listings_23col.csv` — Strict 23-column French schema, UTF-8, PII-masked, `S+1` = `nb_chambres: 1, nb_pieces: 2`.
  - `dataset_immo_tunisie_clean.csv` — Enriched cleaned dataset with normalized locations, regions, `etage_num`, amenities, text signals, `data_origin`, `prix_m2`, and `outlier_prix_m2`.
  - `dataset_immo_tunisie_train_ready.csv` — Subset of `dataset_immo_tunisie_clean.csv` with valid `prix_dt` for model training.
  - `cleaning_report.md` — Cleaning funnel statistics and remaining missing-value rates.

> **Important:** `prix_m2` is kept in the cleaned dataset for auditing and outlier detection only. It is strictly excluded from model input features to prevent target leakage.
