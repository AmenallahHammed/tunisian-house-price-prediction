# models.py
"""
Fichier 1/5 — Modèle de données (aucune dépendance aux autres fichiers).

Représente une annonce immobilière scrapée sous forme d'un objet
`PropertyListing` (une dataclass), plutôt qu'un simple dict manipulé "à
la main" un peu partout dans le code. Centralise aussi le schéma exact
du CSV final (CSV_COLUMNS).

Utilisé par :
- newkey_scraper.py, qui construit un PropertyListing à partir du HTML
  d'une page de détail ;
- pipeline.py, qui appelle .to_csv_row() pour écrire chaque annonce
  dans le fichier CSV de sortie.

OOP : dataclass (génère automatiquement __init__, repr, etc. à partir
des seules déclarations de champs) + encapsulation de la conversion
"objet -> ligne CSV" dans une méthode (to_csv_row), pour que personne
d'autre dans le projet n'ait à connaître l'ordre des colonnes.
"""

from dataclasses import asdict, dataclass
from datetime import date
from typing import Optional

# Schéma EXACT attendu pour le CSV final (ordre important)
CSV_COLUMNS = [
    "id", "source", "url", "type_transaction", "type_bien", "titre",
    "gouvernorat", "ville",
    "prix_dt", "surface_m2", "nb_pieces", "nb_chambres", "nb_salles_bain",
    "etage",
    "ascenseur", "parking", "piscine", "climatisation",
    "chauffage_central", "meuble",
    "description_brute", "date_scraping", "date_publication",
]


@dataclass
class PropertyListing:
    """Une ligne du CSV final : une annonce immobilière normalisée.

    Les champs numériques (prix_dt, surface_m2, ...) sont None quand la
    valeur est inconnue ; `to_csv_row()` les convertit en chaîne vide au
    moment de l'écriture, conformément à la consigne "valeur inconnue =
    vide".
    """

    id: str
    source: str
    url: str
    type_transaction: str = ""
    type_bien: str = ""
    titre: str = ""
    gouvernorat: str = ""
    ville: str = ""
    prix_dt: Optional[float] = None
    surface_m2: Optional[float] = None
    nb_pieces: Optional[int] = None
    nb_chambres: Optional[int] = None
    nb_salles_bain: Optional[int] = None
    etage: str = ""
    ascenseur: str = ""
    parking: str = ""
    piscine: str = ""
    climatisation: str = ""
    chauffage_central: str = ""
    meuble: str = ""
    description_brute: str = ""
    date_scraping: str = ""
    date_publication: str = ""

    def __post_init__(self):
        if not self.date_scraping:
            self.date_scraping = date.today().isoformat()

    def to_csv_row(self) -> dict:
        """Renvoie un dict {colonne_csv: valeur} prêt pour csv.DictWriter."""
        brut = asdict(self)
        ligne = {col: brut.get(col) for col in CSV_COLUMNS}
        # garde-fou : s'assurer qu'on n'a oublié aucune colonne du schéma
        assert set(ligne.keys()) == set(CSV_COLUMNS), "Schéma CSV incohérent"
        return {col: ("" if val is None else val) for col, val in ligne.items()}

    @staticmethod
    def fieldnames():
        return CSV_COLUMNS
