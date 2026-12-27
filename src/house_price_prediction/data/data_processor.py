"""Feature normalization and processing for cleaned Tunisian real-estate listings."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from house_price_prediction.utils.logger import get_logger
from house_price_prediction.utils.text_extractor import TextExtractor

logger = get_logger(__name__)

GOUVERNORATS = {
    "Tunis",
    "Ariana",
    "Ben Arous",
    "Manouba",
    "Nabeul",
    "Zaghouan",
    "Bizerte",
    "Béja",
    "Jendouba",
    "Le Kef",
    "Siliana",
    "Sousse",
    "Monastir",
    "Mahdia",
    "Sfax",
    "Kairouan",
    "Kasserine",
    "Sidi Bouzid",
    "Gabès",
    "Médenine",
    "Tataouine",
    "Gafsa",
    "Tozeur",
    "Kébili",
}

REGIONS: dict[str, list[str]] = {
    "Grand Tunis": ["Tunis", "Ariana", "Ben Arous", "Manouba"],
    "Nord-Est": ["Nabeul", "Zaghouan", "Bizerte"],
    "Nord-Ouest": ["Béja", "Jendouba", "Le Kef", "Siliana"],
    "Centre-Est": ["Sousse", "Monastir", "Mahdia", "Sfax"],
    "Centre-Ouest": ["Kairouan", "Kasserine", "Sidi Bouzid"],
    "Sud-Est": ["Gabès", "Médenine", "Tataouine"],
    "Sud-Ouest": ["Gafsa", "Tozeur", "Kébili"],
}

GOUV_TO_REGION: dict[str, str] = {
    gouv: region
    for region, gouvs in REGIONS.items()
    for gouv in gouvs
}

ALIAS: dict[str, str] = {
    "la manouba": "Manouba",
    "cap bon": "Nabeul",
    "le bardo": "Tunis",
    "ennasr": "Ariana",
    "bizerte nord": "Bizerte",
    "sahloul": "Sousse",
    "sousse centre ville": "Sousse",
    "kélibia": "Nabeul",
    "kelibia": "Nabeul",
    "hammamet": "Nabeul",
    "hergla": "Sousse",
    "akouda": "Sousse",
    "hammam sousse": "Sousse",
    "sousse riadh": "Sousse",
    "khezama": "Sousse",
    "kef": "Le Kef",
}

CITY_TO_GOUV: dict[str, str] = {
    "oued ellil": "Manouba",
    "mornaguia": "Manouba",
    "denden": "Manouba",
    "djedeida": "Manouba",
    "douar hicher": "Manouba",
    "borj el amri": "Manouba",
    "tebourba": "Manouba",
    "el battan": "Manouba",
    "les berges du lac": "Tunis",
    "berges du lac": "Tunis",
    "ain zaghouan": "Tunis",
    "bou mhel el bassatine": "Ben Arous",
}

REGION_LABELS: dict[str, str] = {
    "grand tunis": "Grand Tunis",
    "cap bon": "Nord-Est",
}

OFFICIAL_BY_KEY: dict[str, str] = {
    TextExtractor.strip_accents(g.lower()): g
    for g in GOUVERNORATS
}

AREA = (
    r"(\d{2,5}(?:[.,]\d+)?)\s*"
    r"(?:m²|m2|mètres?\s*carrés?|metres?|m\b|م2|متر)"
)

LAND_PATTERNS = [
    r"terrain\s*(?:de|d.une\s+superficie\s+de|d.une\s+surface\s+de|:|total\w*\s*(?:de)?)?\s*" + AREA,
    AREA + r"\s*(?:de\s+)?terrain",
    r"(?:sur|lot\s+de)\s+" + AREA,
    r"superficie\s+(?:du\s+)?terrain\s*:?\s*" + AREA,
    r"مساحة\s+(?:الأرض|الارض)\s*" + AREA,
]

BUILT_PATTERNS = [
    r"(?:surface|superficie)\s*(?:couverte|b[âa]tie|habitable|construite)\s*(?:de|:)?\s*(?:de\s+)?" + AREA,
    AREA + r"\s*(?:couverts?|b[âa]tis?|habitables?|construits?)",
    r"(?:villa|maison)\s+de\s+" + AREA + r"(?!\s*(?:de\s+)?terrain)",
]

AMENITY_COLUMNS = (
    "ascenseur",
    "parking",
    "piscine",
    "climatisation",
    "chauffage_central",
    "meuble",
)

TEXT_SIGNAL_COLUMNS = (
    "neuf_promoteur",
    "haut_standing",
    "jardin",
    "vue_mer",
    "terrasse",
    "cuisine_equipee",
    "a_renover",
)

TRUE_VALUES = {"true", "1", "yes", "oui", "o", "vrai", "available", "disponible", "present", "présent"}
FALSE_VALUES = {"false", "0", "no", "non", "n", "faux", "absent", "non disponible"}


def _city_key(value: object) -> str:
    if pd.isna(value):
        return ""
    text = TextExtractor.strip_accents(str(value).lower())
    text = re.sub(r"[’'`\-_,./()]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _normalize_gouv(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    if not text:
        return pd.NA
    if text in GOUVERNORATS:
        return text
    base = re.sub(r"[-_]+", " ", text.split(",")[0]).strip()
    base = re.sub(r"\s+", " ", base)
    if base in GOUVERNORATS:
        return base
    base_lower = base.lower()
    base_key = TextExtractor.strip_accents(base_lower)
    if base_key in OFFICIAL_BY_KEY:
        return OFFICIAL_BY_KEY[base_key]
    if base_lower in ALIAS:
        return ALIAS[base_lower]
    full_lower = re.sub(r"[-_]+", " ", text.lower()).strip()
    if full_lower in ALIAS:
        return ALIAS[full_lower]
    return pd.NA


def _normalize_ville(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    text = _city_key(value)
    if text in {"", "autres villes", "autre", "autres"}:
        return pd.NA
    text = re.sub(r"\b(?:cite|cit)\b", " ", text)
    text = re.sub(r"\bcentre ville\b|\bville\b", " ", text)
    text = re.sub(r"^(?:el|l|la|le|les)\s+", "", text.strip())
    text = re.sub(r"^laouina$", "aouina", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else pd.NA


def _normalize_bool(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        if value == 1:
            return 1
        if value == 0:
            return 0
        return pd.NA
    s = str(value).strip().lower()
    if s in TRUE_VALUES:
        return 1
    if s in FALSE_VALUES:
        return 0
    return pd.NA


def _normalize_floor(value: object) -> str:
    if pd.isna(value):
        return "unknown"
    text = str(value).strip().lower()
    if not text:
        return "unknown"

    # Bare numeric floor (e.g. menzili: 1, 2, -1, 0)
    if re.fullmatch(r"-?\d+(?:\.0+)?", text):
        n = int(float(text))
        if n == 0:
            return "ground_floor"
        if n == -1:
            return "basement"
        if 1 <= n <= 50:
            return f"floor_{n}"
        return "unknown"

    if re.search(r"\brdc\b|\brez[- ]?de[- ]?chauss[ée]e\b|\bground\s+floor\b|\bground\b|\b0\s*(?:er|ème|eme|e)?\s*[ée]tage\b", text):
        return "ground_floor"
    if re.search(r"\bsous[- ]sol\b|\bbasement\b", text):
        return "basement"
    if re.search(r"\bdernier\s+[ée]tage\b|\blast\s+floor\b", text):
        return "last_floor"

    m = re.search(r"\b(\d{1,2})\s*(?:er|ème|eme|e)?\s*[ée]tage\b", text)
    if m:
        return f"floor_{int(m.group(1))}"
    m = re.search(r"\b[ée]tage\s*(\d{1,2})\b", text)
    if m:
        return f"floor_{int(m.group(1))}"
    # Ordinal alone (e.g. chebil mubawab: "1er", "2ème", "4e")
    m = re.fullmatch(r"(\d{1,2})\s*(?:er|ème|eme|e|ère|ere)", text)
    if m:
        return f"floor_{int(m.group(1))}"

    return "unknown"


def _floor_to_number(category: str) -> object:
    if category == "ground_floor":
        return 0
    if category == "basement":
        return -1
    m = re.fullmatch(r"floor_(\d{1,2})", str(category))
    return int(m.group(1)) if m else pd.NA


def _first_area(text: str, patterns: list[str], bounds: tuple[float, float]) -> float:
    for pattern in patterns:
        m = re.search(pattern, text)
        if m:
            value = float(m.group(1).replace(",", "."))
            if bounds[0] <= value <= bounds[1]:
                return value
    return np.nan


class DataProcessor:
    """Normalizes locations, floors, amenities, text signals, S+N, and grouping."""

    def __init__(self, min_gouv_count: int = 10, min_ville_count: int = 5) -> None:
        self.min_gouv_count = min_gouv_count
        self.min_ville_count = min_ville_count
        self.report_lines: list[str] = []

    def _note(self, msg: str) -> None:
        self.report_lines.append(msg)
        logger.info(msg)

    def normalize_locations(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize governorates/cities, fix conflicts, assign regions, group rare labels."""
        out = df.copy()
        if "gouvernorat" not in out.columns:
            out["gouvernorat"] = pd.NA
        if "ville" not in out.columns:
            out["ville"] = pd.NA

        out["gouvernorat_original"] = out["gouvernorat"]
        out["ville_original"] = out["ville"]

        out["gouvernorat"] = out["gouvernorat"].apply(_normalize_gouv)

        # Infer missing governorate from city / El Menzah 1-4 (Tunis) vs 5-9 (Ariana)
        missing_gouv = out["gouvernorat"].isna()
        if missing_gouv.any():
            titres = out["titre"] if "titre" in out.columns else pd.Series("", index=out.index)

            def _infer(idx: object) -> object:
                city = _city_key(out.at[idx, "ville"])
                if city in CITY_TO_GOUV:
                    return CITY_TO_GOUV[city]
                text = f"{city} {_city_key(titres.at[idx])}"
                if "menzah" in city:
                    m = re.search(r"menzah\s*(\d)", text)
                    if m:
                        return "Tunis" if int(m.group(1)) <= 4 else "Ariana"
                return pd.NA

            inferred = pd.Series([_infer(i) for i in out.index[missing_gouv]], index=out.index[missing_gouv])
            out.loc[missing_gouv, "gouvernorat"] = inferred
            self._note(f"Locations: inferred {int(inferred.notna().sum())}/{int(missing_gouv.sum())} missing governorates")

        out["ville"] = out["ville"].apply(_normalize_ville)

        # Fix city/governorate conflicts when reliable (n >= 3 & share >= 0.8)
        pairs = out.dropna(subset=["ville", "gouvernorat"])
        if not pairs.empty:
            ville_gouv = (
                pairs.groupby("ville")["gouvernorat"]
                .agg(
                    dominant=lambda s: s.mode().iloc[0],
                    share=lambda s: s.value_counts(normalize=True).iloc[0],
                    n="size",
                )
            )
            reliable = ville_gouv[(ville_gouv["n"] >= 3) & (ville_gouv["share"] >= 0.8)]
            expected = out["ville"].map(reliable["dominant"])
            conflict = expected.notna() & out["gouvernorat"].notna() & (out["gouvernorat"] != expected)
            out.loc[conflict, "gouvernorat"] = expected[conflict]
            self._note(f"Locations: fixed {int(conflict.sum())} city/governorate conflicts")

        # Assign 7 INS regions
        out["region"] = out["gouvernorat"].map(GOUV_TO_REGION)
        region_from_label = (
            out["gouvernorat_original"].astype("string").str.strip().str.lower().map(REGION_LABELS)
        )
        out["region"] = out["region"].fillna(region_from_label)

        # Group rare categories using priced rows when prix_dt exists (else all rows)
        count_mask = out["prix_dt"].notna() if "prix_dt" in out.columns else pd.Series(True, index=out.index)

        ville_counts = out["ville"].map(out.loc[count_mask, "ville"].value_counts()).fillna(0)
        rare_ville = out["ville"].notna() & (ville_counts < self.min_ville_count)
        if rare_ville.any():
            fallback_gouv = out.loc[rare_ville, "gouvernorat"].fillna("inconnu").astype(str).str.lower()
            out.loc[rare_ville, "ville"] = "autre_" + fallback_gouv

        gouv_counts = out["gouvernorat"].map(out.loc[count_mask, "gouvernorat"].value_counts()).fillna(0)
        rare_gouv = out["gouvernorat"].notna() & (gouv_counts < self.min_gouv_count)
        if rare_gouv.any():
            fallback_reg = out.loc[rare_gouv, "region"].fillna("inconnu").astype(str)
            out.loc[rare_gouv, "gouvernorat"] = "Autre_" + fallback_reg

        ville_counts = out["ville"].map(out.loc[count_mask, "ville"].value_counts()).fillna(0)
        still_rare = out["ville"].notna() & (ville_counts < self.min_ville_count)
        if still_rare.any():
            fallback_reg = out.loc[still_rare, "region"].fillna("inconnu").astype(str).str.lower()
            out.loc[still_rare, "ville"] = "autre_" + fallback_reg

        self._note(
            f"Locations: {out['gouvernorat'].dropna().nunique()} governorates, "
            f"{out['ville'].dropna().nunique()} cities, {out['region'].dropna().nunique()} regions "
            f"(rare gouv grouped: {int(rare_gouv.sum())}, rare ville grouped: {int(rare_ville.sum())})"
        )
        return out

    def normalize_floors(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize etage into canonical category and numeric etage_num."""
        out = df.copy()
        if "etage" not in out.columns:
            out["etage"] = pd.NA
        out["etage_original"] = out["etage"]
        out["etage"] = out["etage"].apply(_normalize_floor)
        out["etage_num"] = pd.array(out["etage"].apply(_floor_to_number), dtype="Int64")
        self._note(f"Floors: {int(out['etage_num'].notna().sum())}/{len(out)} numeric floors resolved")
        return out

    def extract_amenities_and_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize amenities, fill missing ones from text, and add 7 price text signals."""
        out = df.copy()
        titre = out["titre"].fillna("").astype(str) if "titre" in out.columns else pd.Series("", index=out.index)
        desc = out["description_brute"].fillna("").astype(str) if "description_brute" in out.columns else pd.Series("", index=out.index)
        combined = (titre + " " + desc).str.strip()

        for col in AMENITY_COLUMNS:
            if col not in out.columns:
                out[col] = pd.array([pd.NA] * len(out), dtype="Int64")
            else:
                out[col] = pd.array(out[col].apply(_normalize_bool), dtype="Int64")

        # Determine which rows need free-text amenity extraction
        source_s = out["source"].fillna("").astype(str).str.lower() if "source" in out.columns else pd.Series("", index=out.index)
        origin_s = out["data_origin"].fillna("").astype(str).str.lower() if "data_origin" in out.columns else pd.Series("", index=out.index)
        reextract_tayara = source_s.eq("tayara") & origin_s.eq("yahyahouimdi")

        amenity_dicts = combined.apply(lambda t: TextExtractor.extract_amenities(t) if t else {})
        for col in AMENITY_COLUMNS:
            extracted = pd.array([d.get(col, pd.NA) for d in amenity_dicts], dtype="Int64")
            extracted_s = pd.Series(extracted, index=out.index, dtype="Int64")
            to_fill = reextract_tayara | out[col].isna()
            out.loc[to_fill, col] = extracted_s.loc[to_fill]

        # Strip Mubawab menu boilerplate ("Immobilier neuf") before signal extraction
        signal_text = combined.str.replace(r"immobilier neuf", " ", case=False, regex=True)
        signal_dicts = signal_text.apply(lambda t: TextExtractor.extract_text_signals(t) if t else {})
        for col in TEXT_SIGNAL_COLUMNS:
            out[col] = pd.array([d.get(col, pd.NA) if d.get(col) is not None else pd.NA for d in signal_dicts], dtype="Int64")

        self._note(f"Amenities & signals extracted ({len(AMENITY_COLUMNS)} amenities, {len(TEXT_SIGNAL_COLUMNS)} signals)")
        return out

    def enforce_sn_and_surface(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract surface_terrain_m2 for houses and enforce S+N convention (nb_pieces = nb_chambres + 1)."""
        out = df.copy()
        titre = out["titre"].fillna("").astype(str) if "titre" in out.columns else pd.Series("", index=out.index)
        desc = out["description_brute"].fillna("").astype(str) if "description_brute" in out.columns else pd.Series("", index=out.index)

        # House land vs built area
        out["surface_terrain_m2"] = np.nan
        if "type_bien" in out.columns and "surface_m2" in out.columns:
            out["surface_m2"] = pd.to_numeric(out["surface_m2"], errors="coerce")
            is_house = out["type_bien"].fillna("").astype(str).str.lower().isin({"maison_villa", "villa", "maison"})
            if is_house.any():
                house_text = (titre.loc[is_house] + " . " + desc.loc[is_house]).str.lower().str.replace(r"[\u202f\xa0]", " ", regex=True)
                land = house_text.apply(lambda t: _first_area(t, LAND_PATTERNS, (50, 20_000)))
                built = house_text.apply(lambda t: _first_area(t, BUILT_PATTERNS, (30, 2_500)))
                scraped = out.loc[is_house, "surface_m2"]

                out.loc[land.index, "surface_terrain_m2"] = land
                use_built = built.notna() & (built != land)
                scraped_is_land = built.isna() & land.notna() & (scraped == land)
                out.loc[use_built.index[use_built], "surface_m2"] = built[use_built]
                out.loc[scraped_is_land.index[scraped_is_land], "surface_m2"] = np.nan
                # Keep audit prix_m2 consistent after house surface updates.
                if "prix_dt" in out.columns:
                    p = pd.to_numeric(out["prix_dt"], errors="coerce")
                    s = pd.to_numeric(out["surface_m2"], errors="coerce")
                    out["prix_m2"] = np.where(p.notna() & s.notna() & (s > 0), p / s, np.nan)
                self._note(
                    f"Surface (houses): land found {int(land.notna().sum())}/{int(is_house.sum())}, "
                    f"built used {int(use_built.sum())}, land-only invalidated {int(scraped_is_land.sum())}"
                )

        # S+N enforcement: nb_chambres = N, nb_pieces = nb_chambres + 1
        nb_ch = pd.to_numeric(out["nb_chambres"], errors="coerce") if "nb_chambres" in out.columns else pd.Series(np.nan, index=out.index)
        nb_ch = nb_ch.where(nb_ch.between(0, 10), np.nan)

        filled_from_title = 0
        filled_from_desc = 0
        missing_idx = nb_ch.index[nb_ch.isna()]
        for idx in missing_idx:
            sn = TextExtractor.parse_sn(titre.at[idx])
            if sn is not None and 0 <= sn[0] <= 10:
                nb_ch.at[idx] = sn[0]
                filled_from_title += 1
                continue
            ch = TextExtractor.parse_chambres(desc.at[idx])
            if ch is not None and 0 <= ch <= 10:
                nb_ch.at[idx] = ch
                filled_from_desc += 1

        out["nb_chambres"] = pd.array(nb_ch.round(), dtype="Int64")
        out["nb_pieces"] = pd.array((nb_ch.round() + 1).where(nb_ch.notna(), np.nan), dtype="Int64")
        self._note(
            f"S+N enforced (nb_pieces = nb_chambres + 1): filled {filled_from_title} from title S+N, "
            f"{filled_from_desc} from description"
        )
        return out

    def assign_groupe_bien(self, df: pd.DataFrame) -> pd.DataFrame:
        """Group true reposts/same-unit duplicates without chaining generic titles."""
        out = df.copy()
        n = len(out)
        if n == 0:
            out["groupe_bien"] = pd.Series(dtype="string")
            return out

        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        # Pass 1: exact same property (type_bien, gouvernorat, ville, round(surface), round(prix))
        if all(c in out.columns for c in ("type_bien", "gouvernorat", "ville", "surface_m2", "prix_dt")):
            surf_r = pd.to_numeric(out["surface_m2"], errors="coerce").round()
            prix_r = pd.to_numeric(out["prix_dt"], errors="coerce").round()
            seen_exact: dict[tuple, int] = {}
            for pos in range(n):
                t = out["type_bien"].iat[pos]
                g = out["gouvernorat"].iat[pos]
                v = out["ville"].iat[pos]
                sr = surf_r.iat[pos]
                pr = prix_r.iat[pos]
                if pd.isna(t) or pd.isna(g) or pd.isna(v) or pd.isna(sr) or pd.isna(pr):
                    continue
                key = (str(t).lower(), str(g).lower(), str(v).lower(), int(sr), int(pr))
                if key in seen_exact:
                    union(seen_exact[key], pos)
                else:
                    seen_exact[key] = pos

        # Pass 2: identical distinctive titre (>= 20 chars) inside same (gouv, ville, type_bien, 10m² bin)
        if all(c in out.columns for c in ("titre", "gouvernorat", "ville", "type_bien", "surface_m2")):
            surf_bin = pd.to_numeric(out["surface_m2"], errors="coerce").round(-1)
            seen_titre: dict[tuple, int] = {}
            for pos in range(n):
                raw_t = out["titre"].iat[pos]
                g = out["gouvernorat"].iat[pos]
                v = out["ville"].iat[pos]
                tb = out["type_bien"].iat[pos]
                sb = surf_bin.iat[pos]
                if pd.isna(raw_t) or pd.isna(g) or pd.isna(v) or pd.isna(tb) or pd.isna(sb):
                    continue
                norm_t = re.sub(r"\s+", " ", str(raw_t).strip().lower())
                if len(norm_t) < 20:
                    continue
                key = (str(g).lower(), str(v).lower(), str(tb).lower(), int(sb), norm_t)
                if key in seen_titre:
                    union(seen_titre[key], pos)
                else:
                    seen_titre[key] = pos

        groups: dict[int, list[int]] = {}
        for pos in range(n):
            groups.setdefault(find(pos), []).append(pos)

        ids = out["id"].astype(str).tolist() if "id" in out.columns else [str(i) for i in range(n)]
        labels = [""] * n
        multi_groups = 0
        for members in groups.values():
            if len(members) > 1:
                multi_groups += 1
                gid = f"grp_{multi_groups:05d}"
                for m in members:
                    labels[m] = gid
            else:
                labels[members[0]] = ids[members[0]]

        out["groupe_bien"] = labels
        self._note(f"Grouping: {multi_groups} shared groupe_bien groups assigned")
        return out

    def process(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run all processing steps in order."""
        self.report_lines = []
        out = self.normalize_locations(df)
        out = self.normalize_floors(out)
        out = self.extract_amenities_and_signals(out)
        out = self.enforce_sn_and_surface(out)
        out = self.assign_groupe_bien(out)
        self._note(f"Processed {len(out)} rows")
        return out

    def build_train_ready(self, df: pd.DataFrame, drop_outliers: bool = False) -> pd.DataFrame:
        """Filter to rows with valid prix_dt (and optionally exclude outlier_prix_m2 == 1)."""
        out = df[df["prix_dt"].notna()].copy()
        if drop_outliers and "outlier_prix_m2" in out.columns:
            out = out[out["outlier_prix_m2"].fillna(0) != 1].copy()
        return out.reset_index(drop=True)

    def get_report(self) -> str:
        """Return processing summary report."""
        return "\n".join(self.report_lines)
