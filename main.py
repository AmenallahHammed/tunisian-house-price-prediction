"""CLI entry point for the Tunisian house price prediction pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

# Allow running `python main.py` from repo root without editable install.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from house_price_prediction.models.price_predictor import PricePredictor
from house_price_prediction.pipeline.pipeline import Pipeline


def _load_config(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tunisian real estate scraping, data preparation, and price prediction CLI."
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to YAML configuration file (default: config/config.yaml).",
    )
    parser.add_argument(
        "--mode",
        choices=["prepare", "train", "scrape", "full", "predict"],
        default="full",
        help="Pipeline mode to execute (default: full).",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="Maximum listings to collect per source when scraping.",
    )
    parser.add_argument(
        "--scrape",
        action="store_true",
        help="Include live scraping during --mode full.",
    )
    parser.add_argument(
        "--sources",
        default=None,
        help="Comma-separated subset of sources: tayara,mubawab,tecnocasa,menzili.",
    )

    # Prediction flags (--mode predict)
    pred = parser.add_argument_group("prediction arguments (--mode predict)")
    pred.add_argument("--type-bien", default="appartement", help="Property type (e.g. appartement, villa).")
    pred.add_argument("--gouvernorat", default=None, help="Governorate name.")
    pred.add_argument("--ville", default=None, help="City/delegation name.")
    pred.add_argument("--region", default=None, help="Region name.")
    pred.add_argument("--surface", type=float, default=None, help="Living area in m².")
    pred.add_argument("--chambres", type=float, default=None, help="Number of bedrooms (S+N -> N).")
    pred.add_argument("--salles-bain", type=float, default=None, help="Number of bathrooms.")
    pred.add_argument("--etage", type=float, default=None, help="Floor number (0 = RDC).")
    pred.add_argument("--ascenseur", action="store_true", default=None, help="Has elevator.")
    pred.add_argument("--parking", action="store_true", default=None, help="Has parking.")
    pred.add_argument("--piscine", action="store_true", default=None, help="Has swimming pool.")
    pred.add_argument("--climatisation", action="store_true", default=None, help="Has air conditioning.")
    pred.add_argument("--chauffage-central", action="store_true", default=None, help="Has central heating.")
    return parser


def _print_training_summary(results: dict[str, Any]) -> None:
    best = results["best_model_name"]
    print(f"\nBest model: {best} (beats baseline: {results['beats_baseline']})")
    print(
        f"{'Model':<26} {'MAE (DT)':>12} {'RMSE (DT)':>12} {'R²':>8} "
        f"{'MedErr %':>10} {'±20%':>8} {'N':>6}"
    )
    print("-" * 88)
    for name, m in results["metrics"].items():
        print(
            f"{name:<26} {m['mae']:>12,.0f} {m['rmse']:>12,.0f} {m['r2']:>8.3f} "
            f"{m['median_pct_error']:>9.1f}% {m['within_20_pct']:>7.1f}% {m['n_samples']:>6}"
        )
    if results.get("origin_breakdown"):
        print("\nPer data_origin drift breakdown (best model):")
        for origin, m in results["origin_breakdown"].items():
            print(
                f"  - {origin:<16} N={m['n_samples']:<5} MAE={m['mae']:,.0f} DT  "
                f"MedErr={m['median_pct_error']:.1f}%  ±20%={m['within_20_pct']:.1f}%"
            )


def _run_predict(args: argparse.Namespace, config: dict[str, Any]) -> None:
    if args.surface is None or args.surface <= 0:
        raise ValueError("--surface must be a positive number when using --mode predict.")
    model_path = config.get("model", {}).get("model_path", "models/house_price_model.joblib")
    predictor = PricePredictor(model_path)
    features: dict[str, Any] = {
        "type_bien": args.type_bien,
        "region": args.region,
        "gouvernorat": args.gouvernorat,
        "ville": args.ville,
        "surface_m2": args.surface,
        "nb_chambres": args.chambres,
        "nb_salles_bain": args.salles_bain,
        "etage_num": args.etage,
        "ascenseur": 1 if args.ascenseur else None,
        "parking": 1 if args.parking else None,
        "piscine": 1 if args.piscine else None,
        "climatisation": 1 if args.climatisation else None,
        "chauffage_central": 1 if args.chauffage_central else None,
    }
    res = predictor.predict_with_range(features)
    print(
        f"Estimated price ({res['model_name']}): {res['estimated_price_dt']:,.0f} DT\n"
        f"Range (±{res['margin_pct']:.1f}% median test error): "
        f"{res['low_dt']:,.0f} DT – {res['high_dt']:,.0f} DT"
    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = _load_config(args.config)
    sources = [s.strip() for s in args.sources.split(",") if s.strip()] if args.sources else None

    if args.mode == "predict":
        _run_predict(args, config)
        return 0

    pipeline = Pipeline(config)
    if args.mode == "scrape":
        dataset = pipeline.run_scrape(max_items=args.max_items, sources=sources)
        print(f"Scraped {len(dataset)} listings.")
    elif args.mode == "prepare":
        enriched, train_ready = pipeline.run_prepare_data()
        print(f"Prepared {len(enriched)} enriched rows ({len(train_ready)} train-ready).")
    elif args.mode == "train":
        results = pipeline.run_train()
        _print_training_summary(results)
    elif args.mode == "full":
        summary = pipeline.run_full(scrape=args.scrape, max_items=args.max_items, sources=sources)
        print(
            f"Pipeline complete: scraped={summary['scraped_count']}, "
            f"enriched={summary['enriched_count']}, train_ready={summary['train_ready_count']}"
        )
        _print_training_summary(summary["training"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
