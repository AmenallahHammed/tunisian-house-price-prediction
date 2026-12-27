# Data Directory

- `raw/old/national/` — Archived 23-column CSVs from Tayara, Mubawab, and Tecnocasa (`tayara.csv`, `mubawab.csv`, `tecnocasa.csv`).
- `raw/old/grand_tunis/` — Archived Grand Tunis apartment CSVs from Menzili, Mubawab, and Tayara (`menzili.csv`, `mubawab.csv`, `tayara.csv`), PII-masked before storage.
- `raw/new/` — Fresh live scrape output (`scraped_listings.csv`) from Tayara, Mubawab, Tecnocasa, and Menzili.
- `processed/` — Final unified outputs:
  - `merged_listings_23col.csv` — Strict 23-column French schema, UTF-8, PII-masked, `S+1` = `nb_chambres: 1, nb_pieces: 2`.
  - `dataset_immo_tunisie_clean.csv` — Enriched cleaned dataset with normalized locations, regions, `etage_num`, amenities, text signals, `data_origin` (`old` / `new`), `prix_m2`, and `outlier_prix_m2`.
  - `dataset_immo_tunisie_train_ready.csv` — Subset of `dataset_immo_tunisie_clean.csv` with valid `prix_dt` for model training.
  - `cleaning_report.md` — Cleaning funnel statistics and remaining missing-value rates.

> **Important:** `prix_m2` is kept in the cleaned dataset for auditing and outlier detection only. It is strictly excluded from model input features to prevent target leakage.
