# newkey_scraper.py
"""
Fichier 4/5 — Tout ce qui est SPÉCIFIQUE au site newkey.com.tn.

C'est le seul fichier du projet qui "sait" à quoi ressemble une page
Newkey (balises, libellés en français du tableau de détails, URLs du
site, etc.). Si un autre membre de l'équipe scrape un autre site, il
écrit l'équivalent de CE fichier (ex: tecnocasa_scraper.py) en
réutilisant base_scraper.py et models.py tels quels.

Contient :
- la config propre au site (BASE_URL, URLs de recherche, mots-clés de
  détection des types de biens / équipements) ;
- des fonctions pures de nettoyage/normalisation des champs bruts
  extraits du HTML (nettoyer_prix, nettoyer_surface, mapper_type_bien,
  detecter_equipements, purger_coordonnees des numéros/e-mails...) ;
- NewkeyDetailParser : parse une page de détail (/bien/details/ID-...)
  et produit un models.PropertyListing ;
- NewkeyScraper(BaseScraper) : implémentation CONCRÈTE des méthodes
  abstraites définies par base_scraper.BaseScraper, pilotée ensuite
  par pipeline.py.

OOP : héritage (NewkeyScraper hérite de BaseScraper et complète son
comportement) + composition (NewkeyScraper délègue le parsing des
pages de résultats à un ListingProcessor plutôt que de le réécrire).
"""

import re
import unicodedata
from datetime import date

from bs4 import BeautifulSoup

from base_scraper import BaseHTTPClient, BaseScraper
from listing_processor import ListingProcessor
from models import PropertyListing

# ----------------------------------------------------------------------
# Config propre à Newkey
# ----------------------------------------------------------------------

BASE_URL = "https://www.newkey.com.tn"

# Le scraper ne collecte QUE les biens à vendre (vocations=1 sur Newkey).
VOCATION_VENTE = 1

SEARCH_URL = BASE_URL + "/search"
SEARCH_PAGE_URL = BASE_URL + "/search/page/{page}"
SOURCE_NAME = "newkey"

# Mapping texte libre (colonne "Type"/"Sous-type") -> type_bien normalisé.
TYPE_BIEN_KEYWORDS_APPARTEMENT = [
    "appartement", "duplex", "triplex", "loft", "penthouse", "studio",
]
TYPE_BIEN_KEYWORDS_MAISON_VILLA = ["villa", "maison"]

# Libellés possibles (tableau "Toutes les informations du bien").
LABELS_SALLES_BAIN = ["Salles de bain", "Salle de bain", "WC"]
LABELS_SURFACE = ["Surface habitable", "Surface du terrain"]

# Mots-clés (sans accents) pour détecter un équipement dans titre+description
# quand aucune info structurée n'est disponible. Trouvé = "oui", sinon VIDE
# (on ne sait pas si l'équipement est absent ou juste non mentionné).
EQUIPMENT_KEYWORDS = {
    "ascenseur": ["ascenseur"],
    "parking": ["parking", "garage"],
    "piscine": ["piscine"],
    "climatisation": ["climatisation", "climatise", "climatiseur", "clim"],
    "chauffage_central": ["chauffage central", "chauffage centralise"],
    "meuble": ["meuble", "meublee"],
}


# ----------------------------------------------------------------------
# Fonctions de nettoyage / normalisation (pures)
# ----------------------------------------------------------------------

def nettoyer_texte(texte):
    """Normalise les espaces d'une chaîne. None si l'entrée est vide/None."""
    if texte is None:
        return None
    texte = texte.replace("\xa0", " ")
    texte = re.sub(r"\s+", " ", texte)
    return texte.strip() or None


def sans_accents(texte):
    """Retire les accents pour faciliter les comparaisons de mots-clés."""
    if not texte:
        return ""
    nfkd = unicodedata.normalize("NFKD", texte)
    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower()


def nettoyer_prix(texte):
    """Extrait un prix numérique (DT). None si inconnu ('Prix sur demande')."""
    if not texte:
        return None
    texte_bas = sans_accents(texte)
    if "sur demande" in texte_bas or "nous consulter" in texte_bas:
        return None
    chiffres = re.sub(r"[^\d]", "", texte)
    return int(chiffres) if chiffres else None


def nettoyer_surface(texte):
    """Extrait un nombre de m² depuis une chaîne comme '112 m²'."""
    if not texte:
        return None
    match = re.search(r"(\d+(?:[.,]\d+)?)", texte.replace("\xa0", " "))
    return float(match.group(1).replace(",", ".")) if match else None


def nettoyer_entier(texte):
    """Extrait le premier entier trouvé dans une chaîne ('2 ch.' -> 2)."""
    if texte is None:
        return None
    match = re.search(r"\d+", str(texte))
    return int(match.group()) if match else None


def mapper_type_transaction(valeur_brute):
    """'Vente' -> 'vente', sinon 'inconnu'."""
    return "vente" if "vente" in sans_accents(valeur_brute or "") else "inconnu"


def mapper_type_bien(valeur_brute):
    """Regroupe appartements et maisons/villas ; conserve un libellé
    normalisé pour les autres types (terrain, bureau, ...)."""
    v = sans_accents(nettoyer_texte(valeur_brute) or "")
    if not v:
        return ""
    if any(mot in v for mot in TYPE_BIEN_KEYWORDS_MAISON_VILLA):
        return "maison_villa"
    if any(mot in v for mot in TYPE_BIEN_KEYWORDS_APPARTEMENT):
        return "appartement"
    return re.sub(r"[^a-z0-9]+", "_", v).strip("_")


def extraire_valeur_prioritaire(infos: dict, labels_possibles):
    """Première clé présente parmi labels_possibles dans infos."""
    for label in labels_possibles:
        if label in infos and infos[label]:
            return infos[label]
    return None


def detecter_equipements(texte_complet):
    """Renvoie {equipement: 'oui'/''} par recherche de mots-clés. Absence
    de mot-clé ne prouve pas l'absence réelle -> valeur laissée VIDE."""
    texte_bas = sans_accents(texte_complet or "")
    return {
        equip: ("oui" if any(mot in texte_bas for mot in mots) else "")
        for equip, mots in EQUIPMENT_KEYWORDS.items()
    }


# Confidentialité : retrait des numéros de téléphone / e-mails du texte brut.
_REGEX_CANDIDAT_TELEPHONE = re.compile(r"\+?\(?\d[\d\s.\-()]{5,}\d")
_REGEX_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def _est_un_telephone(candidat):
    return len(re.sub(r"\D", "", candidat)) >= 8


def purger_coordonnees(texte):
    """Retire téléphones et e-mails d'un texte brut (ex: description)."""
    if not texte:
        return texte
    texte = _REGEX_EMAIL.sub("[email supprimé]", texte)
    texte = _REGEX_CANDIDAT_TELEPHONE.sub(
        lambda m: "[téléphone supprimé]" if _est_un_telephone(m.group()) else m.group(),
        texte,
    )
    return texte


def generer_id(source, identifiant_annonce):
    """Construit l'id final du CSV, ex: newkey_143165."""
    return f"{source}_{identifiant_annonce}"


def extraire_id_depuis_url(url):
    """Extrait l'identifiant numérique de l'annonce depuis son URL."""
    match = re.search(r"/bien/details/(\d+)-", url)
    return match.group(1) if match else None


# ----------------------------------------------------------------------
# Parsing d'une page de détail
# ----------------------------------------------------------------------

class NewkeyDetailParser:
    """Parse une page de détail Newkey (/bien/details/ID-slug) et produit
    un models.PropertyListing.

    Stratégie générale :
    1. construire {libellé: cellule} à partir du/des tableau(x) "Toutes
       les informations du bien" ;
    2. lire chaque champ demandé dans ce dictionnaire, avec des replis
       raisonnables quand un champ structuré n'existe pas ;
    3. pour les équipements, retomber sur une détection par mots-clés
       dans titre/description quand aucune info structurée n'existe
       (heuristique assumée, cf. detecter_equipements)."""

    def __init__(self, html, url):
        self.soup = BeautifulSoup(html, "html.parser")
        self.url = url

    def _conteneur_details(self):
        return self.soup.find(id="details") or self.soup

    def _tableau_infos(self):
        """{libellé: cellule BeautifulSoup}, tous tableaux de la section
        détails fusionnés (infos générales + pièces)."""
        infos_cellules = {}
        for table in self._conteneur_details().find_all("table"):
            for ligne in table.find_all("tr"):
                cellules = ligne.find_all(["th", "td"])
                if len(cellules) >= 2:
                    libelle = nettoyer_texte(cellules[0].get_text())
                    if libelle:
                        infos_cellules[libelle] = cellules[1]
        return infos_cellules

    @staticmethod
    def _texte_cellule(cellule):
        return nettoyer_texte(cellule.get_text()) if cellule is not None else None

    def _titre(self):
        h1 = self.soup.find("h1")
        return nettoyer_texte(h1.get_text()) if h1 else None

    def _ville_et_gouvernorat(self, infos_cellules):
        # La ligne "Localisation" contient 2 ou 3 liens selon qu'il y a une
        # délégation entre ville et gouvernorat -> on identifie chaque lien
        # par son href plutôt que par sa position.
        def _chercher(conteneur):
            lien_ville = conteneur.find("a", href=lambda h: h and "/localite/" in h)
            lien_gouv = conteneur.find("a", href=lambda h: h and "/gouvernorat/" in h)
            ville = nettoyer_texte(lien_ville.get_text()) if lien_ville else None
            gouvernorat = nettoyer_texte(lien_gouv.get_text()) if lien_gouv else None
            return ville, gouvernorat

        cellule = infos_cellules.get("Localisation")
        if cellule:
            ville, gouvernorat = _chercher(cellule)
            if ville:
                return ville, gouvernorat
        # repli : ligne d'en-tête "Ville, [Délégation,] Gouvernorat"
        return _chercher(self.soup)

    def _prix(self, infos_cellules):
        texte = self._texte_cellule(infos_cellules.get("Prix"))
        if texte:
            return nettoyer_prix(texte)
        # repli : élément "Prix de vente**553 000 DT**" près du haut de page
        for balise in self.soup.find_all(["strong", "b"]):
            parent_texte = sans_accents(balise.parent.get_text() if balise.parent else "")
            if "prix de vente" in parent_texte:
                prix = nettoyer_prix(balise.get_text())
                if prix is not None:
                    return prix
        return None

    def _description(self):
        conteneur = self.soup.find(id="description")
        if conteneur:
            lignes = [nettoyer_texte(p.get_text()) for p in conteneur.find_all("p")]
            lignes = [l for l in lignes if l]
            if lignes:
                return purger_coordonnees("\n".join(lignes))
        # repli : meta description (og:description), toujours présente
        meta = self.soup.find("meta", attrs={"property": "og:description"}) \
            or self.soup.find("meta", attrs={"name": "description"})
        if meta and meta.get("content"):
            return purger_coordonnees(nettoyer_texte(meta["content"]))
        return None

    def parser(self):
        """Renvoie un models.PropertyListing, ou None si la page n'a pas
        pu être interprétée (ex: page supprimée)."""
        identifiant = extraire_id_depuis_url(self.url)
        if identifiant is None:
            print(f"  [avertissement] URL inattendue, ignorée : {self.url}")
            return None

        infos_cellules = self._tableau_infos()
        infos_texte = {
            libelle: self._texte_cellule(cellule)
            for libelle, cellule in infos_cellules.items()
        }

        titre = self._titre()
        ville, gouvernorat = self._ville_et_gouvernorat(infos_cellules)
        description = self._description()

        type_transaction = mapper_type_transaction(infos_texte.get("Transaction"))
        # "Sous-type" (ex: "Villa de maitre") est plus précis que "Type" seul
        texte_type = " ".join(filter(None, [
            infos_texte.get("Type"), infos_texte.get("Sous-type"),
        ]))
        type_bien = mapper_type_bien(texte_type)

        surface_texte = extraire_valeur_prioritaire(infos_texte, LABELS_SURFACE)
        salles_bain_texte = extraire_valeur_prioritaire(infos_texte, LABELS_SALLES_BAIN)

        equipements = detecter_equipements(" ".join(filter(None, [titre, description])))

        return PropertyListing(
            id=generer_id(SOURCE_NAME, identifiant),
            source=SOURCE_NAME,
            url=self.url,
            type_transaction=type_transaction,
            type_bien=type_bien,
            titre=titre or "",
            gouvernorat=gouvernorat or "",
            ville=ville or "",
            prix_dt=self._prix(infos_cellules),
            surface_m2=nettoyer_surface(surface_texte),
            nb_pieces=nettoyer_entier(infos_texte.get("Pièces")),
            nb_chambres=nettoyer_entier(infos_texte.get("Chambres")),
            nb_salles_bain=nettoyer_entier(salles_bain_texte),
            etage=infos_texte.get("Étage") or "",
            ascenseur=equipements["ascenseur"],
            parking=equipements["parking"],
            piscine=equipements["piscine"],
            climatisation=equipements["climatisation"],
            chauffage_central=equipements["chauffage_central"],
            meuble=equipements["meuble"],
            description_brute=description or "",
            date_publication="",  # non exposé sur le site -> inconnu
        )


# ----------------------------------------------------------------------
# Scraper Newkey (implémentation concrète de BaseScraper)
# ----------------------------------------------------------------------

class NewkeyScraper(BaseScraper):
    """Scraper des biens à vendre (vocations=1) de newkey.com.tn.

    Combine ListingProcessor (pages de résultats) et NewkeyDetailParser
    (pages de détail) derrière l'interface attendue par BaseScraper ;
    pipeline.py se charge ensuite de piloter la boucle et l'écriture CSV.
    """

    def __init__(self, client=None):
        super().__init__(client or BaseHTTPClient())
        self.listing_processor = ListingProcessor(base_url=BASE_URL)

    def url_page_resultats(self, numero_page):
        if numero_page == 1:
            return f"{SEARCH_URL}?vocations={VOCATION_VENTE}"
        return SEARCH_PAGE_URL.format(page=numero_page) + f"?vocations={VOCATION_VENTE}"

    def extraire_urls_annonces(self, html_page):
        return self.listing_processor.extraire_urls_annonces(html_page)

    def extraire_derniere_page(self, html_page_1):
        return self.listing_processor.extraire_derniere_page(html_page_1)

    def extraire_nombre_biens_annonce(self, html_page_1):
        return self.listing_processor.extraire_nombre_biens_annonce(html_page_1)

    def parser_annonce(self, html_annonce, url_annonce):
        return NewkeyDetailParser(html_annonce, url_annonce).parser()
