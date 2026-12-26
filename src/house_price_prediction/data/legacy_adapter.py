"""Adapters for loading and sanitizing legacy CSV datasets into Dataset objects."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import pandas as pd

from house_price_prediction.data.dataset import Dataset
from house_price_prediction.data.exceptions import InvalidListingError
from house_price_prediction.data.listing import Listing
from house_price_prediction.utils.logger import get_logger
from house_price_prediction.utils.text_extractor import TextExtractor

logger = get_logger(__name__)

YAHYAHOUIMDI_FILES = (
    "annonces_tayara.csv",
    "annonces_mubawab.csv",
    "annonces_tecnocasa.csv",
)


def _clean_str(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    return text


def _clean_num(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip().replace("\u202f", "").replace("\xa0", "").replace(" ", "")
        if not s or s.lower() in {"nan", "none", "null"}:
            return None
        value = s.replace(",", ".")
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(num) or math.isinf(num) else num


def _clean_int(value: Any) -> int | None:
    num = _clean_num(value)
    return int(round(num)) if num is not None else None


def _clean_bool(value: Any) -> bool | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if value == 1:
            return True
        if value == 0:
            return False
        return None
    s = str(value).strip().lower()
    if s in {"true", "1", "yes", "oui", "o", "vrai"}:
        return True
    if s in {"false", "0", "no", "non", "n", "faux"}:
        return False
    return None


def _clean_gouv(value: Any) -> str | None:
    text = _clean_str(value)
    if text is None:
        return None
    return text.replace("-", " ").strip()


def _clean_delegation(value: Any) -> str | None:
    text = _clean_str(value)
    if text is None:
        return None
    if " à " in text:
        text = text.split(" à ", 1)[0].strip()
    return text or None


def _clean_etage(value: Any) -> str | None:
    text = _clean_str(value)
    if text is None:
        return None
    num = _clean_num(text)
    if num is not None and num.is_integer():
        return str(int(num))
    return text


def _short_hash(raw_id: str | None, fallback_payload: str) -> str:
    seed = raw_id if raw_id else fallback_payload
    return hashlib.sha256(seed.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _enforce_sn_pieces(nb_chambres: int | None, nb_pieces: int | None = None) -> tuple[int | None, int | None]:
    """Enforce S+N convention: nb_pieces = nb_chambres + 1 (S+1 -> 1 bedroom, 2 rooms)."""
    if nb_chambres is not None:
        return nb_chambres, nb_chambres + 1
    return None, nb_pieces


class LegacyCsvAdapter:
    """Loads legacy real-estate CSV archives into unified Dataset instances."""

    def load_yahyahouimdi(self, directory: str | Path) -> Dataset:
        """Load yahyahouimdi CSVs, converting nb_pieces = nb_chambres + 1 and masking PII."""
        base = Path(directory)
        dataset = Dataset()
        skipped = 0

        for filename in YAHYAHOUIMDI_FILES:
            path = base / filename
            if not path.exists():
                logger.warning("Missing yahyahouimdi CSV: %s", path)
                continue

            df = pd.read_csv(path, low_memory=False)
            loaded = 0
            for raw in df.to_dict(orient="records"):
                nb_chambres = _clean_int(raw.get("nb_chambres"))
                raw_pieces = _clean_int(raw.get("nb_pieces"))
                if nb_chambres is None and raw_pieces is not None:
                    nb_chambres = raw_pieces
                nb_chambres, nb_pieces = _enforce_sn_pieces(nb_chambres, raw_pieces)

                titre = _clean_str(raw.get("titre"))
                desc = _clean_str(raw.get("description_brute"))
                row = {
                    "id": _clean_str(raw.get("id")),
                    "source": _clean_str(raw.get("source")),
                    "url": _clean_str(raw.get("url")),
                    "type_transaction": _clean_str(raw.get("type_transaction")),
                    "type_bien": _clean_str(raw.get("type_bien")),
                    "titre": TextExtractor.mask_pii(titre) if titre else None,
                    "gouvernorat": _clean_gouv(raw.get("gouvernorat")),
                    "ville": _clean_str(raw.get("ville")),
                    "prix_dt": _clean_num(raw.get("prix_dt")),
                    "surface_m2": _clean_num(raw.get("surface_m2")),
                    "nb_pieces": nb_pieces,
                    "nb_chambres": nb_chambres,
                    "nb_salles_bain": _clean_int(raw.get("nb_salles_bain")),
                    "etage": _clean_etage(raw.get("etage")),
                    "ascenseur": _clean_bool(raw.get("ascenseur")),
                    "parking": _clean_bool(raw.get("parking")),
                    "piscine": _clean_bool(raw.get("piscine")),
                    "climatisation": _clean_bool(raw.get("climatisation")),
                    "chauffage_central": _clean_bool(raw.get("chauffage_central")),
                    "meuble": _clean_bool(raw.get("meuble")),
                    "description_brute": TextExtractor.mask_pii(desc) if desc else None,
                    "date_scraping": _clean_str(raw.get("date_scraping")),
                    "date_publication": _clean_str(raw.get("date_publication")),
                }
                try:
                    dataset.add(Listing.from_dict(row, data_origin="yahyahouimdi"))
                    loaded += 1
                except InvalidListingError as exc:
                    skipped += 1
                    logger.debug("Skipped yahyahouimdi row in %s: %s", filename, exc)

            logger.info("Loaded %d listings from %s", loaded, filename)

        if skipped:
            logger.warning("Skipped %d invalid yahyahouimdi rows", skipped)
        return dataset

    def load_chebil_ilef(self, directory: str | Path) -> Dataset:
        """Load Chebil-Ilef CSVs (menzili, mubawab, tayara), mask PII, and merge via Dataset.__add__."""
        base = Path(directory)
        return (
            self._load_menzili(base / "apartments_db.menzili.csv")
            + self._load_chebil_mubawab(base / "apartments_db.mubawab.csv")
            + self._load_chebil_tayara(base / "apartments_db.tayara.csv")
        )

    def _load_menzili(self, path: Path) -> Dataset:
        dataset = Dataset()
        if not path.exists():
            logger.warning("Missing Chebil-Ilef CSV: %s", path)
            return dataset

        df = pd.read_csv(path, low_memory=False)
        skipped = 0
        for idx, raw in enumerate(df.to_dict(orient="records"), start=1):
            nb_chambres = _clean_int(raw.get("chambres"))
            raw_pieces = _clean_int(raw.get("nb_pieces"))
            nb_chambres, nb_pieces = _enforce_sn_pieces(nb_chambres, raw_pieces)

            row = {
                "id": f"menzili_legacy_{idx:04d}",
                "source": "menzili",
                "url": None,
                "type_transaction": "vente",
                "type_bien": "appartement",
                "titre": None,
                "gouvernorat": _clean_gouv(raw.get("gouvernorat")),
                "ville": _clean_delegation(raw.get("delegation")),
                "prix_dt": _clean_num(raw.get("prix")),
                "surface_m2": _clean_num(raw.get("superficie")),
                "nb_pieces": nb_pieces,
                "nb_chambres": nb_chambres,
                "nb_salles_bain": _clean_int(raw.get("salle_de_bains")),
                "etage": _clean_etage(raw.get("etage")),
                "ascenseur": None,
                "parking": None,
                "piscine": None,
                "climatisation": None,
                "chauffage_central": None,
                "meuble": None,
                "description_brute": None,
                "date_scraping": None,
                "date_publication": None,
            }
            try:
                dataset.add(Listing.from_dict(row, data_origin="chebil_ilef"))
            except InvalidListingError as exc:
                skipped += 1
                logger.debug("Skipped menzili row %d: %s", idx, exc)

        logger.info("Loaded %d listings from %s (skipped %d)", len(dataset), path.name, skipped)
        return dataset

    def _load_chebil_mubawab(self, path: Path) -> Dataset:
        dataset = Dataset()
        if not path.exists():
            logger.warning("Missing Chebil-Ilef CSV: %s", path)
            return dataset

        df = pd.read_csv(path, low_memory=False)
        skipped = 0
        for idx, raw in enumerate(df.to_dict(orient="records"), start=1):
            raw_id = _clean_str(raw.get("_id"))
            digest = _short_hash(raw_id, f"mubawab:{idx}:{raw.get('delegation')}:{raw.get('prix')}:{raw.get('superficie')}")
            nb_chambres = _clean_int(raw.get("chambres"))
            raw_pieces = _clean_int(raw.get("nb_pieces"))
            nb_chambres, nb_pieces = _enforce_sn_pieces(nb_chambres, raw_pieces)

            prefixes = []
            etat = _clean_str(raw.get("etat"))
            standing = _clean_str(raw.get("standing"))
            if etat:
                prefixes.append(f"Etat: {etat}")
            if standing:
                prefixes.append(f"Standing: {standing}")
            desc_raw = _clean_str(raw.get("description"))
            parts = []
            if prefixes:
                parts.append(" | ".join(prefixes))
            if desc_raw:
                parts.append(desc_raw)
            desc = TextExtractor.mask_pii("\n".join(parts)) if parts else None

            row = {
                "id": f"mubawab_legacy_{digest}",
                "source": "mubawab",
                "url": None,
                "type_transaction": "vente",
                "type_bien": "appartement",
                "titre": None,
                "gouvernorat": _clean_gouv(raw.get("gouvernorat")),
                "ville": _clean_delegation(raw.get("delegation")),
                "prix_dt": _clean_num(raw.get("prix")),
                "surface_m2": _clean_num(raw.get("superficie")),
                "nb_pieces": nb_pieces,
                "nb_chambres": nb_chambres,
                "nb_salles_bain": _clean_int(raw.get("salle_de_bains")),
                "etage": _clean_etage(raw.get("etage")),
                "ascenseur": None,
                "parking": None,
                "piscine": None,
                "climatisation": None,
                "chauffage_central": None,
                "meuble": None,
                "description_brute": desc,
                "date_scraping": None,
                "date_publication": None,
            }
            try:
                dataset.add(Listing.from_dict(row, data_origin="chebil_ilef"))
            except InvalidListingError as exc:
                skipped += 1
                logger.debug("Skipped chebil mubawab row %d: %s", idx, exc)

        logger.info("Loaded %d listings from %s (skipped %d)", len(dataset), path.name, skipped)
        return dataset

    def _load_chebil_tayara(self, path: Path) -> Dataset:
        dataset = Dataset()
        if not path.exists():
            logger.warning("Missing Chebil-Ilef CSV: %s", path)
            return dataset

        df = pd.read_csv(path, low_memory=False)
        skipped = 0
        for idx, raw in enumerate(df.to_dict(orient="records"), start=1):
            raw_id = _clean_str(raw.get("_id"))
            digest = _short_hash(raw_id, f"tayara:{idx}:{raw.get('delegation')}:{raw.get('prix')}:{raw.get('superficie')}")
            nb_chambres = _clean_int(raw.get("chambres"))
            nb_chambres, nb_pieces = _enforce_sn_pieces(nb_chambres)

            desc_raw = _clean_str(raw.get("description"))
            desc = TextExtractor.mask_pii(desc_raw) if desc_raw else None

            row = {
                "id": f"tayara_legacy_{digest}",
                "source": "tayara",
                "url": None,
                "type_transaction": "vente",
                "type_bien": "appartement",
                "titre": None,
                "gouvernorat": _clean_gouv(raw.get("gouvernorat")),
                "ville": _clean_delegation(raw.get("delegation")),
                "prix_dt": _clean_num(raw.get("prix")),
                "surface_m2": _clean_num(raw.get("superficie")),
                "nb_pieces": nb_pieces,
                "nb_chambres": nb_chambres,
                "nb_salles_bain": _clean_int(raw.get("salle_de_bains")),
                "etage": None,
                "ascenseur": None,
                "parking": None,
                "piscine": None,
                "climatisation": None,
                "chauffage_central": None,
                "meuble": None,
                "description_brute": desc,
                "date_scraping": None,
                "date_publication": None,
            }
            try:
                dataset.add(Listing.from_dict(row, data_origin="chebil_ilef"))
            except InvalidListingError as exc:
                skipped += 1
                logger.debug("Skipped chebil tayara row %d: %s", idx, exc)

        logger.info("Loaded %d listings from %s (skipped %d)", len(dataset), path.name, skipped)
        return dataset

    def load_all(self, yahyahouimdi_dir: str | Path, chebil_ilef_dir: str | Path) -> Dataset:
        """Load and merge both legacy sources using Dataset.__add__."""
        return self.load_yahyahouimdi(yahyahouimdi_dir) + self.load_chebil_ilef(chebil_ilef_dir)

    @staticmethod
    def sanitize_raw_csv(src: Path, dst: Path, text_cols: list[str]) -> int:
        """Copy CSV as UTF-8 with PII masked in text_cols; return count of masked cells."""
        src = Path(src)
        dst = Path(dst)
        df = pd.read_csv(src, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        masked_count = 0

        for col in text_cols:
            if col not in df.columns:
                continue
            original = df[col].tolist()
            sanitized = [TextExtractor.mask_pii(val) if val else val for val in original]
            masked_count += sum(1 for a, b in zip(original, sanitized) if a != b)
            df[col] = sanitized

        dst.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dst, index=False, encoding="utf-8")
        logger.info("Sanitized %s -> %s (%d masked cells)", src.name, dst.name, masked_count)
        return masked_count
