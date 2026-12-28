# Scraper Newkey — newkey.com.tn

Scrape les biens à vendre (`vocations=1`) de newkey.com.tn et produit un
CSV normalisé (schéma `models.CSV_COLUMNS`).

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

```bash
python pipeline.py --sortie maisons_newkey.csv
```

Le script peut être interrompu (Ctrl+C) et relancé : il reprend là où il
s'était arrêté, tant que `--sortie` pointe vers le même fichier (les
annonces déjà présentes dans le CSV, identifiées par leur `id`, ne sont
pas re-téléchargées).

Répartition du travail en équipe (3 personnes) : chaque membre scrape un
site différent (Newkey + 2 autres sites immobiliers), donc chacun lance
simplement son propre `pipeline.py` sur son propre `--sortie`, en
parallèle des autres. Il n'y a plus de découpage par pages à l'intérieur
d'un même site.

---

## Architecture : à quoi sert chaque fichier

Le projet est découpé en 5 fichiers, du plus générique (réutilisable
pour n'importe quel site) au plus spécifique (propre à Newkey), plus
l'orchestration qui les assemble :

```
models.py            <- modèle de données (aucune dépendance)
   ^
   |
base_scraper.py      <- briques génériques (HTTP, décorateurs, classe abstraite)
   ^
   |
listing_processor.py <- parsing des pages de résultats Newkey
   ^
   |
newkey_scraper.py     <- parsing des pages de détail Newkey + classe concrète
   ^
   |
pipeline.py           <- orchestration + point d'entrée CLI (main)
```

### 1. `models.py`
Définit `PropertyListing`, une **dataclass** qui représente une ligne du
CSV final (une annonce normalisée), et `CSV_COLUMNS`, la liste exacte et
ordonnée des colonnes attendues. Aucun autre fichier n'a besoin de
connaître l'ordre des colonnes : `PropertyListing.to_csv_row()`
s'en charge (encapsulation). Ne dépend d'aucun autre fichier du projet.

### 2. `base_scraper.py`
Tout ce qui est **réutilisable pour n'importe quel site**, pas
seulement Newkey :
- `log_step` / `log_duration` : décorateurs de logging ;
- `BaseHTTPClient` : requêtes HTTP avec rotation de user-agents,
  retries et pauses polies (anti-blocage) ;
- `BaseScraper` : classe **abstraite** (`ABC` + `@abstractmethod`) qui
  décrit le déroulement générique d'un scraping ("pages de résultats
  → pages de détail") sans jamais regarder le HTML d'un site précis.

### 3. `listing_processor.py`
`ListingProcessor` : parse les pages de résultats de recherche Newkey
(`/search?vocations=...`) pour en extraire uniquement les URLs des
annonces et les infos de pagination. Volontairement limité à ça — les
cartes de la page de résultats sont peu fiables, les données utiles
sont extraites page de détail par page de détail (fichier 4).

### 4. `newkey_scraper.py`
Le **seul fichier du projet qui connaît le HTML de Newkey** : config du
site (URLs, mots-clés), fonctions de nettoyage des champs bruts
(`nettoyer_prix`, `mapper_type_bien`, `detecter_equipements`, ...),
`NewkeyDetailParser` (page de détail → `PropertyListing`), et
`NewkeyScraper(BaseScraper)`, qui implémente les méthodes abstraites du
fichier 2 avec la logique propre à Newkey.

### 5. `pipeline.py`
Orchestration et point d'entrée (`main()` + arguments CLI) : pilote un
`BaseScraper` (ici `NewkeyScraper`) page par page, gère la reprise sur
le CSV existant, écrit chaque ligne au fur et à mesure (flush
immédiat). Ne connaît ni Newkey ni aucun site en particulier : il ne
parle qu'à l'interface `BaseScraper`.

---

## Programmation orientée objet utilisée dans ce projet

- **Abstraction** : `BaseScraper` (dans `base_scraper.py`) est une
  classe abstraite (`ABC`). Elle déclare 4 méthodes
  (`url_page_resultats`, `extraire_urls_annonces`,
  `extraire_derniere_page`, `parser_annonce`) sans les implémenter —
  elle dit *ce qu'un scraper doit savoir faire*, pas *comment*.

- **Héritage** : `NewkeyScraper(BaseScraper)` hérite de `BaseScraper`
  et fournit une implémentation concrète de ces 4 méthodes, propre au
  HTML de Newkey. Un futur `TecnocasaScraper(BaseScraper)` ferait de
  même pour un autre site, sans toucher à `base_scraper.py` ni à
  `pipeline.py`.

- **Polymorphisme** : `pipeline.py` (`ScrapingPipeline`) manipule un
  objet `scraper` uniquement via les méthodes définies par
  `BaseScraper`. Il n'a jamais besoin de savoir s'il pilote un
  `NewkeyScraper` ou le scraper d'un autre site : le même code
  d'orchestration fonctionne pour tous.

- **Encapsulation** : chaque classe cache ses détails internes derrière
  une interface simple. Par exemple, `PropertyListing.to_csv_row()`
  encapsule la conversion objet → dict CSV (gestion des `None`,
  vérification du schéma) ; `BaseHTTPClient.get()` encapsule retries,
  rotation de user-agents et pauses.

- **Composition** (« a-un » plutôt que « est-un ») : `NewkeyScraper`
  possède un `ListingProcessor` (`self.listing_processor`) et lui
  délègue le parsing des pages de résultats, plutôt que de dupliquer
  ce code ou d'en hériter. `ScrapingPipeline` possède un `scraper`
  (n'importe quel `BaseScraper`) et un chemin de fichier CSV.

- **Décorateurs** : `log_step` et `log_duration` (dans
  `base_scraper.py`) enveloppent des méthodes (`tester_connexion`,
  `executer`) pour ajouter du logging sans modifier leur code — un
  exemple classique de fonctions d'ordre supérieur en Python.
