# listing_processor.py
"""
Fichier 3/5 — Traitement des pages de résultats (listing) de Newkey.

Parse les pages de résultats de recherche Newkey
(/search?vocations=X et /search/page/N?vocations=X) et en extrait deux
choses uniquement :
1. la liste des URLs de détail des annonces présentes sur la page ;
2. les infos de pagination (numéro de la dernière page, nombre total
   de biens annoncés).

On ne cherche volontairement PAS à extraire les données de l'annonce
(prix, surface, ...) depuis la carte de la page de résultats : cette
structure est peu fiable / sujette à changement. Toutes les données
utiles sont extraites plus loin, sur la page de détail elle-même (cf.
newkey_scraper.NewkeyDetailParser), qui est beaucoup plus stable.

Utilisé par :
- newkey_scraper.py, dont NewkeyScraper délègue à ListingProcessor la
  lecture de ses pages de résultats (composition : NewkeyScraper "a
  un" ListingProcessor plutôt que de dupliquer son code).
"""

import re

from bs4 import BeautifulSoup


class ListingProcessor:
    """Parse une page de résultats de recherche Newkey."""

    LIEN_DETAIL_REGEX = re.compile(r"^/bien/details/\d+-")
    LIEN_PAGE_REGEX = re.compile(r"/search/page/(\d+)\?vocations=")
    REGEX_COMPTEUR = re.compile(r"(\d+)\s*biens?\s*disponibles?")

    def __init__(self, base_url):
        self.base_url = base_url

    def extraire_urls_annonces(self, html):
        """Renvoie la liste (dédupliquée, en conservant l'ordre) des URLs
        absolues des annonces présentes sur cette page de résultats."""
        soup = BeautifulSoup(html, "html.parser")
        urls = []
        vus = set()
        for a in soup.find_all("a", href=True):
            href = a["href"]
            # certains liens sont déjà absolus, d'autres relatifs
            chemin = href.replace(self.base_url, "")
            if self.LIEN_DETAIL_REGEX.match(chemin):
                url_absolue = self.base_url + chemin
                if url_absolue not in vus:
                    vus.add(url_absolue)
                    urls.append(url_absolue)
        return urls

    def extraire_derniere_page(self, html):
        """Déduit le numéro de la dernière page de pagination à partir des
        liens '/search/page/N?vocations=...' présents sur la page.
        Renvoie 1 si aucune pagination n'est trouvée (page unique)."""
        soup = BeautifulSoup(html, "html.parser")
        numeros = []
        for a in soup.find_all("a", href=True):
            match = self.LIEN_PAGE_REGEX.search(a["href"])
            if match:
                numeros.append(int(match.group(1)))
        return max(numeros) if numeros else 1

    def extraire_nombre_biens_annonce(self, html):
        """Essaie de lire le compteur affiché ('1084 biens disponibles').
        Purement informatif (pour les logs), renvoie None si non trouvé."""
        soup = BeautifulSoup(html, "html.parser")
        texte = soup.get_text(" ", strip=True)
        match = self.REGEX_COMPTEUR.search(texte)
        return int(match.group(1)) if match else None
