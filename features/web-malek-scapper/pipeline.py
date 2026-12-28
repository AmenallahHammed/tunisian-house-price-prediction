# pipeline.py
"""
Fichier 5/5 — Orchestration (point d'entrée du programme).

Ce fichier ne connaît pas le HTML de Newkey (ça, c'est le travail de
newkey_scraper.py) : il se contente de piloter un scraper concret via
l'interface générique définie par BaseScraper (base_scraper.py) :

    1. demander l'URL de la page de résultats n°1, n°2, ... (url_page_resultats)
    2. en extraire les URLs des annonces (extraire_urls_annonces)
    3. récupérer et parser chaque annonce (parser_annonce) -> PropertyListing
    4. écrire chaque PropertyListing dans le CSV de sortie, ligne par ligne

Il gère aussi la "robustesse" du scraping, indépendamment du site :
- reprise après interruption : si --sortie pointe vers un CSV déjà
  rempli (run précédent interrompu par Ctrl+C, erreur réseau, etc.),
  les annonces déjà présentes (même id) ne sont pas re-téléchargées ;
- écriture incrémentale : chaque ligne est écrite puis flush()
  immédiatement, donc aucune perte de données en cas d'interruption.


Le script peut être interrompu (Ctrl+C) et relancé : il reprend là où
il s'était arrêté, tant que --sortie pointe vers le même fichier.
"""

import argparse
import csv
import os

from base_scraper import log_step
from models import PropertyListing
from newkey_scraper import NewkeyScraper, SOURCE_NAME, extraire_id_depuis_url, generer_id


class ScrapingPipeline:
    """Pilote un scraper concret (BaseScraper) de bout en bout : boucle
    sur les pages de résultats, récupère chaque page de détail, et écrit
    les lignes obtenues dans le CSV de sortie.

    Cette classe ne dépend que de l'interface BaseScraper (composition),
    pas d'une implémentation précise : elle fonctionnerait tout aussi
    bien avec le scraper d'un autre site du moment qu'il hérite de
    BaseScraper et implémente ses méthodes abstraites.
    """

    def __init__(self, scraper, chemin_csv):
        self.scraper = scraper
        self.chemin_csv = chemin_csv
        self.ids_deja_presents = self._charger_ids_existants()

    # ------------------------------------------------------------------
    # Gestion du fichier CSV (reprise, écriture incrémentale)
    # ------------------------------------------------------------------

    def _charger_ids_existants(self):
        """Lit les id déjà présents dans le CSV de sortie (s'il existe)
        pour ne pas re-scraper une annonce déjà collectée."""
        if not os.path.exists(self.chemin_csv):
            return set()
        with open(self.chemin_csv, newline="", encoding="utf-8") as f:
            lecteur = csv.DictReader(f)
            return {ligne["id"] for ligne in lecteur if "id" in ligne}

    def _ouvrir_writer(self):
        fichier_existe = os.path.exists(self.chemin_csv) and \
            os.path.getsize(self.chemin_csv) > 0
        f = open(self.chemin_csv, "a", newline="", encoding="utf-8")
        writer = csv.DictWriter(f, fieldnames=PropertyListing.fieldnames())
        if not fichier_existe:
            writer.writeheader()
            f.flush()
        return f, writer

    # ------------------------------------------------------------------
    # Boucle principale
    # ------------------------------------------------------------------

    @log_step
    def executer(self):
        """Scrape toutes les pages de résultats du site, de la 1 à la
        dernière (détectée automatiquement via le scraper)."""
        url_page_1 = self.scraper.url_page_resultats(1)
        html_page_1 = self.scraper.client.get(url_page_1)
        if not html_page_1:
            print("Impossible de charger la première page.")
            return

        derniere_page = self.scraper.extraire_derniere_page(html_page_1)
        total_annonces = self.scraper.extraire_nombre_biens_annonce(html_page_1)
        print(
            f"{total_annonces or '?'} biens annoncés, "
            f"{derniere_page} pages détectées."
        )

        f, writer = self._ouvrir_writer()
        try:
            for numero_page in range(1, derniere_page + 1):
                if numero_page == 1:
                    html_page = html_page_1
                else:
                    url_page = self.scraper.url_page_resultats(numero_page)
                    html_page = self.scraper.client.get(url_page)

                if not html_page:
                    print(f"Page {numero_page} ignorée (échec de chargement).")
                    continue

                urls_annonces = self.scraper.extraire_urls_annonces(html_page)
                print(f"Page {numero_page}/{derniere_page} : "
                      f"{len(urls_annonces)} annonces trouvées.")

                for url_annonce in urls_annonces:
                    self._traiter_annonce(url_annonce, f, writer)
        finally:
            f.close()

    def _traiter_annonce(self, url_annonce, fichier_ouvert, writer):
        identifiant = extraire_id_depuis_url(url_annonce)
        if identifiant and generer_id(SOURCE_NAME, identifiant) in self.ids_deja_presents:
            return  # déjà scrapé lors d'un run précédent

        html_annonce = self.scraper.client.get(url_annonce)
        if not html_annonce:
            return

        annonce = self.scraper.parser_annonce(html_annonce, url_annonce)
        if annonce is None:
            return

        writer.writerow(annonce.to_csv_row())
        fichier_ouvert.flush()
        self.ids_deja_presents.add(annonce.id)
        print(f"  + {annonce.id} : {annonce.titre[:60]}")


# ----------------------------------------------------------------------
# Point d'entrée CLI
# ----------------------------------------------------------------------

def construire_parser():
    parser = argparse.ArgumentParser(
        description="Scraper newkey.com.tn -> CSV (biens à vendre)."
    )
    parser.add_argument(
        "--sortie", type=str, default="maisons.csv",
        help="Chemin du fichier CSV de sortie (défaut: maisons.csv).",
    )
    return parser


def main():
    args = construire_parser().parse_args()
    pipeline = ScrapingPipeline(scraper=NewkeyScraper(), chemin_csv=args.sortie)
    pipeline.executer()
    print(f"\nTerminé. Données écrites dans : {args.sortie}")


if __name__ == "__main__":
    main()
