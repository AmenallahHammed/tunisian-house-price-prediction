"""Encapsulated domain model for a Tunisian real estate listing."""

from __future__ import annotations

from datetime import datetime
import math
from typing import Any, Optional

from house_price_prediction.data.exceptions import InvalidListingError
from house_price_prediction.utils.text_extractor import TextExtractor

_NULL_STRINGS = {"", "none", "null", "nan", "n/a", "na"}


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip().lower() in _NULL_STRINGS:
        return True
    return False


def _to_optional_str(value: Any) -> Optional[str]:
    if _is_missing(value):
        return None
    text = str(value).strip()
    return text or None


def _to_optional_float(value: Any) -> Optional[float]:
    if _is_missing(value):
        return None
    if isinstance(value, bool):
        raise InvalidListingError(f"Expected numeric value, got bool: {value!r}")
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        cleaned = value.strip().replace("\u00a0", "").replace(" ", "").replace(",", ".")
        try:
            result = float(cleaned)
        except ValueError as exc:
            raise InvalidListingError(f"Invalid numeric string: {value!r}") from exc
    else:
        raise InvalidListingError(f"Expected numeric value, got {type(value).__name__}")
    if math.isnan(result) or math.isinf(result):
        raise InvalidListingError(f"Numeric value must be finite, got {value!r}")
    return result


def _to_optional_int(value: Any, field_name: str) -> Optional[int]:
    if _is_missing(value):
        return None
    if isinstance(value, bool):
        raise InvalidListingError(f"{field_name} cannot be a bool")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value) or not value.is_integer():
            raise InvalidListingError(f"{field_name} must be an integer, got {value!r}")
        return int(value)
    if isinstance(value, str):
        cleaned = value.strip()
        try:
            parsed = float(cleaned)
        except ValueError as exc:
            raise InvalidListingError(f"Invalid integer for {field_name}: {value!r}") from exc
        if not parsed.is_integer():
            raise InvalidListingError(f"{field_name} must be an integer, got {value!r}")
        return int(parsed)
    raise InvalidListingError(f"Invalid type for {field_name}: {type(value).__name__}")


def _to_optional_flag(value: Any) -> Optional[int]:
    if _is_missing(value):
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        if value in (0, 1):
            return int(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"1", "1.0", "true", "oui", "yes"}:
            return 1
        if low in {"0", "0.0", "false", "non", "no"}:
            return 0
    return None


class Listing:
    """Validated real estate listing following the 23-column canonical schema.

    S+N convention: nb_chambres = N bedrooms, nb_pieces = N + 1 (bedrooms + salon).
    """

    SCHEMA_COLUMNS: tuple[str, ...] = (
        "id",
        "source",
        "url",
        "type_transaction",
        "type_bien",
        "titre",
        "gouvernorat",
        "ville",
        "prix_dt",
        "surface_m2",
        "nb_pieces",
        "nb_chambres",
        "nb_salles_bain",
        "etage",
        "ascenseur",
        "parking",
        "piscine",
        "climatisation",
        "chauffage_central",
        "meuble",
        "description_brute",
        "date_scraping",
        "date_publication",
    )

    ALLOWED_SOURCES: frozenset[str] = frozenset(
        {"tayara", "mubawab", "tecnocasa", "menzili", "other"}
    )
    ALLOWED_TRANSACTIONS: frozenset[str] = frozenset({"vente", "location", "inconnu"})
    ALLOWED_PROPERTY_TYPES: frozenset[str] = frozenset({"appartement", "maison_villa"})

    def __init__(
        self,
        id: str,
        source: str,
        url: Optional[str] = None,
        type_transaction: str = "inconnu",
        type_bien: str = "appartement",
        titre: Optional[str] = None,
        gouvernorat: Optional[str] = None,
        ville: Optional[str] = None,
        prix_dt: Optional[float] = None,
        surface_m2: Optional[float] = None,
        nb_pieces: Optional[int] = None,
        nb_chambres: Optional[int] = None,
        nb_salles_bain: Optional[int] = None,
        etage: Optional[str] = None,
        ascenseur: Optional[int] = None,
        parking: Optional[int] = None,
        piscine: Optional[int] = None,
        climatisation: Optional[int] = None,
        chauffage_central: Optional[int] = None,
        meuble: Optional[int] = None,
        description_brute: Optional[str] = None,
        date_scraping: Optional[str] = None,
        date_publication: Optional[str] = None,
        data_origin: str = "live",
    ) -> None:
        if not isinstance(id, str) or not id.strip():
            raise InvalidListingError("id must be a non-empty string")
        self.id = id.strip()

        norm_source = (source or "").strip().lower()
        if norm_source not in self.ALLOWED_SOURCES:
            raise InvalidListingError(
                f"Invalid source {source!r}; expected one of {sorted(self.ALLOWED_SOURCES)}"
            )
        self.source = norm_source

        norm_tx = (type_transaction or "").strip().lower()
        if norm_tx not in self.ALLOWED_TRANSACTIONS:
            raise InvalidListingError(
                f"Invalid type_transaction {type_transaction!r}; "
                f"expected one of {sorted(self.ALLOWED_TRANSACTIONS)}"
            )
        self.type_transaction = norm_tx

        norm_type = (type_bien or "").strip().lower()
        if norm_type not in self.ALLOWED_PROPERTY_TYPES:
            raise InvalidListingError(
                f"Invalid type_bien {type_bien!r}; "
                f"expected one of {sorted(self.ALLOWED_PROPERTY_TYPES)}"
            )
        self.type_bien = norm_type

        self.url = _to_optional_str(url)
        self.titre = _to_optional_str(titre)
        self.gouvernorat = _to_optional_str(gouvernorat)
        self.ville = _to_optional_str(ville)

        self.__prix_dt: Optional[float] = None
        self.__surface_m2: Optional[float] = None
        self.prix_dt = prix_dt
        self.surface_m2 = surface_m2

        self.nb_chambres = self._validate_count(nb_chambres, "nb_chambres", minimum=0)
        self.nb_pieces = self._validate_count(nb_pieces, "nb_pieces", minimum=1)
        self.nb_salles_bain = self._validate_count(nb_salles_bain, "nb_salles_bain", minimum=0)
        self.enforce_sn_convention()

        self.etage = _to_optional_str(etage)
        self.ascenseur = _to_optional_flag(ascenseur)
        self.parking = _to_optional_flag(parking)
        self.piscine = _to_optional_flag(piscine)
        self.climatisation = _to_optional_flag(climatisation)
        self.chauffage_central = _to_optional_flag(chauffage_central)
        self.meuble = _to_optional_flag(meuble)
        self.description_brute = _to_optional_str(description_brute)
        self.date_scraping = (
            _to_optional_str(date_scraping)
            or datetime.now().isoformat(timespec="seconds")
        )
        self.date_publication = _to_optional_str(date_publication)
        self.data_origin = _to_optional_str(data_origin) or "live"

    @staticmethod
    def _validate_count(value: Any, field_name: str, minimum: int) -> Optional[int]:
        parsed = _to_optional_int(value, field_name)
        if parsed is not None and parsed < minimum:
            raise InvalidListingError(f"{field_name} must be >= {minimum}, got {parsed}")
        return parsed

    @property
    def prix_dt(self) -> Optional[float]:
        return self.__prix_dt

    @prix_dt.setter
    def prix_dt(self, value: Optional[float]) -> None:
        parsed = _to_optional_float(value)
        if parsed is not None and parsed <= 0:
            raise InvalidListingError(f"prix_dt must be > 0, got {parsed}")
        self.__prix_dt = parsed

    @property
    def surface_m2(self) -> Optional[float]:
        return self.__surface_m2

    @surface_m2.setter
    def surface_m2(self, value: Optional[float]) -> None:
        parsed = _to_optional_float(value)
        if parsed is not None and parsed <= 0:
            raise InvalidListingError(f"surface_m2 must be > 0, got {parsed}")
        self.__surface_m2 = parsed

    @property
    def typologie(self) -> Optional[str]:
        """Return Tunisian typology label (e.g. 'S+2') when nb_chambres is known."""
        if self.nb_chambres is None:
            return None
        return f"S+{self.nb_chambres}"

    @property
    def prix_m2(self) -> Optional[float]:
        """Read-only price per square meter rounded to 2 decimals."""
        if self.__prix_dt is None or self.__surface_m2 is None:
            return None
        return round(self.__prix_dt / self.__surface_m2, 2)

    def enforce_sn_convention(self) -> None:
        """Set nb_pieces = nb_chambres + 1 when nb_chambres is known and nb_pieces is missing."""
        if self.nb_chambres is not None and self.nb_pieces is None:
            self.nb_pieces = self.nb_chambres + 1

    def fallback_key(self) -> tuple:
        """Composite deduplication key based on source, location, surface, and price."""
        return (
            self.source,
            (self.gouvernorat or "").lower().strip(),
            (self.ville or "").lower().strip(),
            round(self.__surface_m2) if self.__surface_m2 is not None else None,
            round(self.__prix_dt) if self.__prix_dt is not None else None,
        )

    def to_dict(self, include_origin: bool = False) -> dict[str, Any]:
        """Serialize listing to canonical 23-column dict with PII masked."""
        record: dict[str, Any] = {
            "id": self.id,
            "source": self.source,
            "url": self.url,
            "type_transaction": self.type_transaction,
            "type_bien": self.type_bien,
            "titre": TextExtractor.mask_pii(self.titre),
            "gouvernorat": self.gouvernorat,
            "ville": self.ville,
            "prix_dt": self.__prix_dt,
            "surface_m2": self.__surface_m2,
            "nb_pieces": self.nb_pieces,
            "nb_chambres": self.nb_chambres,
            "nb_salles_bain": self.nb_salles_bain,
            "etage": self.etage,
            "ascenseur": self.ascenseur,
            "parking": self.parking,
            "piscine": self.piscine,
            "climatisation": self.climatisation,
            "chauffage_central": self.chauffage_central,
            "meuble": self.meuble,
            "description_brute": TextExtractor.mask_pii(self.description_brute),
            "date_scraping": self.date_scraping,
            "date_publication": self.date_publication,
        }
        if include_origin:
            record["data_origin"] = self.data_origin
        return record

    @classmethod
    def from_dict(cls, row: dict[str, Any], data_origin: str = "live") -> "Listing":
        """Construct a validated Listing from a raw dictionary or CSV row."""
        origin = _to_optional_str(row.get("data_origin")) or data_origin
        return cls(
            id="" if _is_missing(row.get("id")) else str(row["id"]).strip(),
            source="" if _is_missing(row.get("source")) else str(row["source"]).strip(),
            url=row.get("url"),
            type_transaction=_to_optional_str(row.get("type_transaction")) or "inconnu",
            type_bien=_to_optional_str(row.get("type_bien")) or "appartement",
            titre=row.get("titre"),
            gouvernorat=row.get("gouvernorat"),
            ville=row.get("ville"),
            prix_dt=row.get("prix_dt"),
            surface_m2=row.get("surface_m2"),
            nb_pieces=row.get("nb_pieces"),
            nb_chambres=row.get("nb_chambres"),
            nb_salles_bain=row.get("nb_salles_bain"),
            etage=row.get("etage"),
            ascenseur=row.get("ascenseur"),
            parking=row.get("parking"),
            piscine=row.get("piscine"),
            climatisation=row.get("climatisation"),
            chauffage_central=row.get("chauffage_central"),
            meuble=row.get("meuble"),
            description_brute=row.get("description_brute"),
            date_scraping=row.get("date_scraping"),
            date_publication=row.get("date_publication"),
            data_origin=origin,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Listing):
            return NotImplemented
        return self.id == other.id

    def __hash__(self) -> int:
        return hash(self.id)

    def __str__(self) -> str:
        loc = ", ".join(p for p in (self.ville, self.gouvernorat) if p) or "Tunisie"
        price = f"{self.__prix_dt:,.0f} DT" if self.__prix_dt is not None else "Prix N/A"
        surf = f"{self.__surface_m2:g} m²" if self.__surface_m2 is not None else "Surface N/A"
        typo = self.typologie or "S+?"
        return f"[{self.source}] {self.type_bien} {typo} - {loc} | {surf} | {price}"

    def __repr__(self) -> str:
        return (
            f"Listing(id={self.id!r}, source={self.source!r}, "
            f"type_transaction={self.type_transaction!r}, type_bien={self.type_bien!r}, "
            f"gouvernorat={self.gouvernorat!r}, prix_dt={self.__prix_dt!r}, "
            f"surface_m2={self.__surface_m2!r}, nb_chambres={self.nb_chambres!r})"
        )
