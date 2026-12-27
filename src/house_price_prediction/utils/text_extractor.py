"""Regex-based extraction and PII masking for Tunisian real estate text."""

from __future__ import annotations

import re
import unicodedata
from typing import Optional


class TextExtractor:
    """Stateless regex toolkit for French/Arabic Tunisian listing text."""

    EMAIL_RE = re.compile(
        r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b",
        re.IGNORECASE,
    )

    PHONE_RE = re.compile(
        r"(?<!\d)"
        r"(?!20[12]\d-\d{2}-\d{2}(?!\d))"
        r"(?!20[12]\d\s*[\-–]\s*20[12]\d(?!\d))"
        r"(?:"
        r"(?:\(\s*(?:\+|00)?\s*216\s*\)|(?:\+|00)\s*216|216)[\s.\-]*[2-9](?:[\s.\-]*\d){7}"
        r"|[234579]\d(?:[\s.\-]*\d){6}"
        r")"
        r"(?!\d)"
        r"(?!\s*(?:DT|TND|dinar[s]?|mill(?:imes?)?|m²|m2)\b)",
        re.IGNORECASE,
    )

    NO_PRICE_RE = re.compile(
        r"\b(?:sur\s+demande|prix\s+[aà]\s+consulter|nous\s+consulter)\b",
        re.IGNORECASE,
    )

    PRICE_RE = re.compile(
        r"(?<!\d)(\d[\d\s.\u00a0\u202f,]{1,14}?)\s*(?:DT|TND|dinars?)\b",
        re.IGNORECASE,
    )

    SURFACE_RE = re.compile(
        r"(?<!\d)(\d[\d\s\u00a0\u202f]*(?:[.,]\d{1,2})?)\s*(?:m²|m2|m[eè]tres?\s*carr[eé]s?)\b",
        re.IGNORECASE,
    )

    SN_RE = re.compile(r"\bS\s*\+?\s*(\d{1,2})\b", re.IGNORECASE)
    STUDIO_RE = re.compile(r"\bstudio\b", re.IGNORECASE)

    CHAMBRES_RE = re.compile(
        r"\b(\d{1,2})\s*(?:chambres?|ch\.?)\b|\bchambres?\s*[:\-]?\s*(\d{1,2})\b",
        re.IGNORECASE,
    )

    SDB_RE = re.compile(
        r"\b(\d{1,2})\s*(?:salles?\s+de\s+bains?|salles?\s+d['’]eau|sdb\.?)\b"
        r"|\b(?:sdb|salles?\s+de\s+bains?)\s*[:\-]?\s*(\d{1,2})\b",
        re.IGNORECASE,
    )

    ETAGE_RDC_RE = re.compile(
        r"\b(?:rdc|rez[\s\-]de[\s\-]chauss[eé]e)\b", re.IGNORECASE
    )
    ETAGE_DERNIER_RE = re.compile(r"\bdernier\s+[eé]tage\b", re.IGNORECASE)
    ETAGE_SOUS_SOL_RE = re.compile(r"\bsous[\s\-]sol\b", re.IGNORECASE)
    ETAGE_MEZZ_RE = re.compile(r"\bmezzanine\b", re.IGNORECASE)
    ETAGE_NUM_RE = re.compile(
        r"\b(\d{1,2})\s*(?:er|ere|[eè]me|e)\s+[eé]tage\b"
        r"|\b[eé]tage\s*[:\-]?\s*(\d{1,2})\b",
        re.IGNORECASE,
    )

    NEGATION_RE = re.compile(
        r"(?:\b(?:sans|pas\s+d[e'’]|non|ni|aucune?)\b|بدون)(?:\s+\S+){0,2}\s*$",
        re.IGNORECASE,
    )

    RENT_STRONG_RE = re.compile(
        r"(?:\b(?:[aà]\s+louer|en\s+location|pour\s+location|location\s+(?:mensuelle|annuelle|estivale|saisonni[eè]re))\b|للكراء|للإيجار|للايجار)",
        re.IGNORECASE,
    )
    SALE_STRONG_RE = re.compile(
        r"(?:\b(?:[aà]\s+vendre|en\s+vente|pour\s+vente)\b|للبيع)",
        re.IGNORECASE,
    )
    RENT_WEAK_RE = re.compile(r"(?:\b(?:location|louer|loyer)\b|كراء)", re.IGNORECASE)
    SALE_WEAK_RE = re.compile(r"(?:\b(?:vente|vendre)\b|بيع)", re.IGNORECASE)

    MENU_NOISE_RE = re.compile(r"\bimmobilier\s+neuf\b", re.IGNORECASE)

    FAUX_AMIS: dict[str, str] = {
        "ain zaghouan": "zaghouan",
        "ain-zaghouan": "zaghouan",
    }

    GOVERNORATES: tuple[str, ...] = (
        "Tunis",
        "Ariana",
        "Ben Arous",
        "La Manouba",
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
    )

    AMENITY_PATTERNS: dict[str, str] = {
        "ascenseur": r"\bascenseurs?\b",
        "parking": r"\b(?:parking|garage|place\s+de\s+parking|abris?\s+voitures?)\b",
        "piscine": r"\bpiscines?\b",
        "climatisation": r"\b(?:climatisation|climatis[eé]e?|climatiseurs?|split|clim)\b",
        "chauffage_central": r"\bchauffage(?:\s+central)?\b",
        "meuble": r"\bmeubl[eé]e?s?\b",
    }

    SIGNAL_PATTERNS: dict[str, str] = {
        "neuf_promoteur": r"\b(?:neuf|neuve|nouvelle\s+construction|promoteur|jamais\s+habit[eé]e?|premi[eè]re\s+main)\b",
        "haut_standing": r"\bhaut\s+standing\b",
        "jardin": r"\bjardins?\b",
        "vue_mer": r"\bvue\s+(?:sur\s+(?:la\s+)?)?mer\b|\bpieds?\s+dans\s+l['’]eau\b",
        "terrasse": r"\bterrasses?\b",
        "cuisine_equipee": r"\bcuisine\s+[eé]quip[eé]e\b",
        "a_renover": (
            r"\b(?:[aà]\s+r[eé]nover|travaux\s+[aà]\s+pr[eé]voir|[aà]\s+refaire|"
            r"non\s+achev[eé]e?|inachev[eé]e?|gros\s+[œo]uvres?)\b|غير\s+مكتمل[ة]?"
        ),
    }

    _GOV_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = ()

    @staticmethod
    def strip_accents(text: str) -> str:
        """Remove diacritical combining marks from text."""
        normalized = unicodedata.normalize("NFKD", text)
        return "".join(ch for ch in normalized if not unicodedata.combining(ch))

    @classmethod
    def _gov_patterns(cls) -> tuple[tuple[str, re.Pattern[str]], ...]:
        if not cls._GOV_PATTERNS:
            compiled: list[tuple[str, re.Pattern[str]]] = []
            for gov in cls.GOVERNORATES:
                plain = cls.strip_accents(gov).lower()
                variants = [re.escape(plain)]
                if plain.startswith("la "):
                    variants.append(re.escape(plain[3:]))
                elif plain.startswith("le "):
                    variants.append(re.escape(plain[3:]))
                pat = re.compile(r"\b(?:" + "|".join(variants) + r")\b", re.IGNORECASE)
                compiled.append((gov, pat))
            cls._GOV_PATTERNS = tuple(compiled)
        return cls._GOV_PATTERNS

    @classmethod
    def has_pii(cls, text: Optional[str]) -> bool:
        """Return True if text contains an email address or Tunisian phone number."""
        if not text:
            return False
        return bool(cls.EMAIL_RE.search(text) or cls.PHONE_RE.search(text))

    @classmethod
    def mask_pii(cls, text: Optional[str]) -> Optional[str]:
        """Replace emails with [email] and Tunisian phone numbers with [tel]."""
        if text is None:
            return None
        masked = cls.EMAIL_RE.sub("[email]", text)
        masked = cls.PHONE_RE.sub("[tel]", masked)
        return masked

    @staticmethod
    def _parse_number(raw: str) -> Optional[float]:
        """Parse French/Tunisian numeric strings with space, dot, or comma separators."""
        cleaned = raw.strip().replace("\u00a0", "").replace("\u202f", "").replace(" ", "")
        if not cleaned:
            return None

        if "." in cleaned and "," in cleaned:
            if cleaned.rfind(",") > cleaned.rfind("."):
                cleaned = cleaned.replace(".", "").replace(",", ".")
            else:
                cleaned = cleaned.replace(",", "")
        elif "." in cleaned:
            parts = cleaned.split(".")
            if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and parts[0].isdigit()):
                cleaned = "".join(parts)
        elif "," in cleaned:
            parts = cleaned.split(",")
            if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and parts[0].isdigit()):
                cleaned = "".join(parts)
            else:
                cleaned = cleaned.replace(",", ".")

        try:
            return float(cleaned)
        except ValueError:
            return None

    @classmethod
    def parse_price(cls, text: str) -> Optional[float]:
        """Extract numeric price in DT/TND, ignoring 'sur demande' / 'prix à consulter'."""
        if not text or cls.NO_PRICE_RE.search(text):
            return None
        match = cls.PRICE_RE.search(text)
        if not match:
            return None
        return cls._parse_number(match.group(1))

    @classmethod
    def parse_surface(cls, text: str) -> Optional[float]:
        """Extract numeric surface in m²."""
        if not text:
            return None
        match = cls.SURFACE_RE.search(text)
        if not match:
            return None
        return cls._parse_number(match.group(1))

    @classmethod
    def parse_sn(cls, text: str) -> Optional[tuple[int, int]]:
        """Parse S+N typology into (nb_chambres, nb_pieces) = (N, N + 1)."""
        if not text:
            return None
        match = cls.SN_RE.search(text)
        if match:
            n = int(match.group(1))
            if 0 <= n <= 15:
                return (n, n + 1)
        if cls.STUDIO_RE.search(text):
            return (0, 1)
        return None

    @classmethod
    def parse_chambres(cls, text: str) -> Optional[int]:
        """Extract bedroom count from explicit text or S+N fallback."""
        if not text:
            return None
        match = cls.CHAMBRES_RE.search(text)
        if match:
            return int(match.group(1) or match.group(2))
        sn = cls.parse_sn(text)
        return sn[0] if sn is not None else None

    @classmethod
    def parse_salles_bain(cls, text: str) -> Optional[int]:
        """Extract bathroom count."""
        if not text:
            return None
        match = cls.SDB_RE.search(text)
        if not match:
            return None
        return int(match.group(1) or match.group(2))

    @classmethod
    def parse_etage(cls, text: str) -> Optional[str]:
        """Extract floor label ('RDC', 'dernier', 'sous-sol', 'mezzanine', or floor number)."""
        if not text:
            return None
        if cls.ETAGE_RDC_RE.search(text):
            return "RDC"
        if cls.ETAGE_SOUS_SOL_RE.search(text):
            return "sous-sol"
        if cls.ETAGE_MEZZ_RE.search(text):
            return "mezzanine"
        if cls.ETAGE_DERNIER_RE.search(text):
            return "dernier"
        match = cls.ETAGE_NUM_RE.search(text)
        if match:
            return match.group(1) or match.group(2)
        return None

    @classmethod
    def parse_governorate(cls, text: str) -> Optional[str]:
        """Match a canonical Tunisian governorate while filtering known faux amis."""
        if not text:
            return None
        cleaned = cls.strip_accents(text).lower()
        for phrase in cls.FAUX_AMIS:
            cleaned = re.sub(r"\b" + re.escape(phrase) + r"\b", " ", cleaned)
        for gov, pat in cls._gov_patterns():
            if pat.search(cleaned):
                return gov
        return None

    @classmethod
    def detect_transaction(cls, text: str) -> str:
        """Detect transaction type ('location', 'vente', or 'inconnu') in FR/AR."""
        if not text:
            return "inconnu"
        if cls.RENT_STRONG_RE.search(text):
            return "location"
        if cls.SALE_STRONG_RE.search(text):
            return "vente"
        if cls.RENT_WEAK_RE.search(text):
            return "location"
        if cls.SALE_WEAK_RE.search(text):
            return "vente"
        return "inconnu"

    @classmethod
    def has_keyword(cls, text: str, pattern: str) -> Optional[int]:
        """Return 1 if matched, 0 if negated, or None if not mentioned."""
        if not text:
            return None
        regex = re.compile(pattern, re.IGNORECASE | re.DOTALL)
        found_negated = False
        for match in regex.finditer(text):
            prefix = text[: match.start()]
            # Restrict negation check to the current clause.
            clause = re.split(r"[,.;!?\n]", prefix)[-1]
            if cls.NEGATION_RE.search(clause):
                found_negated = True
            else:
                return 1
        return 0 if found_negated else None

    @classmethod
    def extract_amenities(cls, text: str) -> dict[str, Optional[int]]:
        """Extract structured amenity indicators (1, 0, or None)."""
        return {
            name: cls.has_keyword(text, pattern)
            for name, pattern in cls.AMENITY_PATTERNS.items()
        }

    @classmethod
    def extract_text_signals(cls, text: str) -> dict[str, Optional[int]]:
        """Extract descriptive text signals after stripping 'immobilier neuf' menu noise."""
        cleaned = cls.MENU_NOISE_RE.sub(" ", text) if text else ""
        return {
            name: cls.has_keyword(cleaned, pattern)
            for name, pattern in cls.SIGNAL_PATTERNS.items()
        }
