"""Persistance du jeu de données en CSV."""

import csv
from dataclasses import asdict
from pathlib import Path
from typing import Union

from models import FIELDNAMES, Annonce


class StorageError(Exception):
    """Fichier CSV illisible, non inscriptible ou de schéma différent."""


class DataStorage:
    def __init__(self, path: Union[str, Path] = "annonces_tayara.csv") -> None:
        self._path = Path(path)

    def load_ids(self) -> set[str]:
        """IDs déjà enregistrés. Vérifie aussi les colonnes du fichier existant."""
        try:
            with self._path.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames and reader.fieldnames != FIELDNAMES:
                    raise StorageError(f"Colonnes inattendues dans {self._path}")
                return {row["id"] for row in reader}
        except FileNotFoundError:
            return set()
        except (OSError, UnicodeDecodeError, csv.Error) as e:
            raise StorageError(f"Lecture impossible de {self._path} : {e}") from e

    def save(self, annonce: Annonce) -> None:
        """Ajoute une annonce immédiatement (rien n'est perdu en cas d'arrêt)."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                if f.tell() == 0:
                    writer.writeheader()
                writer.writerow(asdict(annonce))
        except OSError as e:
            raise StorageError(f"Écriture impossible dans {self._path} : {e}") from e