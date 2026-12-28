# base_scraper.py
"""
Fichier 2/5 — Briques génériques, indépendantes de tout site précis.

Contient ce que N'IMPORTE QUEL scraper du projet (Newkey ou un des
sites scrapés par les 2 autres membres de l'équipe) peut réutiliser
tel quel :

- log_step / log_duration : décorateurs de logging (affichage du nom
  de l'étape en cours / de sa durée), indépendants du site scrapé ;
- BaseHTTPClient : client HTTP avec rotation de user-agents, retries
  et pauses polies entre requêtes (anti-blocage) — ne connaît rien au
  HTML d'un site, juste du requêtage ;
- BaseScraper : classe ABSTRAITE (ABC) qui décrit le déroulement
  générique d'un scraping "pages de résultats -> pages de détail"
  SANS savoir comment un site précis structure son HTML.

Utilisé par :
- newkey_scraper.py, dont la classe NewkeyScraper hérite de
  BaseScraper et implémente ses méthodes abstraites ;
- pipeline.py, qui pilote n'importe quel BaseScraper sans savoir
  lequel (Newkey ou autre).

OOP : c'est le coeur du design -> BaseScraper utilise le patron de
conception "méthode template" : elle fixe le QUOI (le déroulement :
pagination puis détail) pendant que chaque sous-classe concrète fixe
le COMMENT (le parsing HTML propre à son site). Cela illustre
l'abstraction (ABC + @abstractmethod) et le polymorphisme : pipeline.py
appelle toujours les mêmes méthodes, quel que soit le site réellement
scrapé derrière.
"""

import functools
import random
import time
from abc import ABC, abstractmethod

import requests

# ---------------------------------------------------------------------
# Décorateurs
# ---------------------------------------------------------------------


def log_step(func):
    """Affiche le nom de la fonction au moment de son exécution."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        print(f"\n=== Étape : {func.__name__} ===")
        return func(*args, **kwargs)
    return wrapper


def log_duration(func):
    """Affiche le temps d'exécution d'une fonction (utile pour le scraping)."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        debut = time.time()
        resultat = func(*args, **kwargs)
        print(f"[{func.__name__}] terminé en {time.time() - debut:.1f}s")
        return resultat
    return wrapper


# ---------------------------------------------------------------------
# Client HTTP générique
# ---------------------------------------------------------------------


class BaseHTTPClient:
    """Client HTTP avec session persistante, retries et pauses polies
    entre deux requêtes (respect du serveur distant). Ne connaît rien
    du site scrapé : réutilisable tel quel pour n'importe quelle source."""

    DEFAULT_USER_AGENTS = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/123.0 Safari/537.36",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0 Safari/537.36 Edg/122.0",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:122.0) Gecko/20100101 "
        "Firefox/122.0",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
        "(KHTML, like Gecko) Version/17.0 Safari/605.1.15",
    ]

    def __init__(self, delay_min=1.5, delay_max=3.5, retries=3, timeout=15,
                 user_agents=None):
        self.session = requests.Session()
        self.delay_min = delay_min
        self.delay_max = delay_max
        self.retries = retries
        self.timeout = timeout
        self.user_agents = user_agents or self.DEFAULT_USER_AGENTS

    def _headers(self):
        return {
            "User-Agent": random.choice(self.user_agents),
            "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
            "Accept": "text/html,application/xhtml+xml,application/xml;"
                      "q=0.9,*/*;q=0.8",
        }

    def get(self, url):
        """Récupère une page HTML, avec retries. Renvoie None en cas
        d'échec définitif (évite de planter tout le scraping pour une
        page bloquée ou temporairement indisponible)."""
        for tentative in range(1, self.retries + 1):
            try:
                reponse = self.session.get(
                    url, headers=self._headers(), timeout=self.timeout
                )
                if reponse.status_code == 200 and len(reponse.text) > 1000:
                    self._pause()
                    return reponse.text
                print(
                    f"  [avertissement] statut {reponse.status_code} "
                    f"pour {url} (tentative {tentative}/{self.retries})"
                )
            except requests.RequestException as e:
                print(
                    f"  [erreur réseau] {e} pour {url} "
                    f"(tentative {tentative}/{self.retries})"
                )
            time.sleep(random.uniform(3.0, 6.0))
        print(f"  [échec] impossible de récupérer {url}, page ignorée.")
        return None

    def _pause(self):
        time.sleep(random.uniform(self.delay_min, self.delay_max))

    @log_step
    def tester_connexion(self, url):
        """Petit utilitaire de diagnostic : vérifie qu'une URL répond."""
        html = self.get(url)
        print(f"Connexion OK, {len(html)} caractères reçus." if html
              else "Connexion échouée.")
        return html is not None


# ---------------------------------------------------------------------
# Squelette abstrait de scraper
# ---------------------------------------------------------------------


class BaseScraper(ABC):
    """Décrit le déroulement générique d'un scraping par pages de
    résultats + pages de détail, sans connaître la structure HTML d'un
    site en particulier.

    Un scraper concret (ex: NewkeyScraper dans newkey_scraper.py) doit
    implémenter les méthodes abstraites ci-dessous ; le pilotage de la
    boucle (pagination, écriture CSV, reprise) est fait par pipeline.py.
    """

    def __init__(self, client=None):
        self.client = client or BaseHTTPClient()

    @abstractmethod
    def url_page_resultats(self, numero_page):
        """URL de la page de résultats n°numero_page."""
        raise NotImplementedError

    @abstractmethod
    def extraire_urls_annonces(self, html_page):
        """Liste des URLs de détail trouvées sur une page de résultats."""
        raise NotImplementedError

    @abstractmethod
    def extraire_derniere_page(self, html_page_1):
        """Numéro de la dernière page de pagination."""
        raise NotImplementedError

    @abstractmethod
    def parser_annonce(self, html_annonce, url_annonce):
        """Transforme le HTML d'une page de détail en objet métier
        (models.PropertyListing), ou None si la page n'a pas pu être
        interprétée."""
        raise NotImplementedError
