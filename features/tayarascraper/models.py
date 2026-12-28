"""Objets partagés entre les composants. Les colonnes du CSV sont communes à l'équipe."""

from dataclasses import dataclass, field, fields
from datetime import datetime
from typing import Any, Optional


@dataclass
class RawListing:
    """Annonce brute, telle qu'extraite par un scraper (aucune donnée vendeur)."""
    id: str
    source: str
    url: str
    type_bien: str
    title: str = ""
    description: str = ""
    price: Any = None
    governorate: Optional[str] = None
    city: Optional[str] = None
    published_on: Optional[str] = None
    # Champs de la page détail
    transaction: Optional[str] = None
    surface: Any = None
    bedrooms: Any = None
    bathrooms: Any = None


@dataclass
class Annonce:
    """Annonce normalisée : une ligne du CSV. Ne pas renommer les champs."""
    id: str
    source: str
    url: str
    type_transaction: str
    type_bien: str
    titre: str = ""
    gouvernorat: Optional[str] = None
    ville: Optional[str] = None
    prix_dt: Optional[float] = None
    surface_m2: Optional[float] = None
    nb_pieces: Optional[int] = None
    nb_chambres: Optional[int] = None
    nb_salles_bain: Optional[int] = None
    etage: Optional[str] = None
    ascenseur: Optional[bool] = None
    parking: Optional[bool] = None
    piscine: Optional[bool] = None
    climatisation: Optional[bool] = None
    chauffage_central: Optional[bool] = None
    meuble: Optional[bool] = None
    description_brute: str = ""
    date_scraping: str = field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    date_publication: Optional[str] = None


FIELDNAMES = [f.name for f in fields(Annonce)]