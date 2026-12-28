"""Extraction des caractéristiques et normalisation des annonces."""

import re
from typing import Any, Optional

from models import Annonce, RawListing


class ListingProcessor:
    RENT_RE = re.compile(
        r"\bà\s*louer\b|\ba\s+louer\b|\blocation\b|\bloyer\b|/\s*mois\b|"
        r"\bpar\s+mois\b|للكراء|كراء", re.I)
    SALE_RE = re.compile(r"\bà\s*vendre\b|\ba\s+vendre\b|\bvente\b|للبيع|بيع", re.I)
    ROOMS_RE = re.compile(r"\bS\s*\+?\s*(\d)(?!\d)", re.I)
    EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
    PHONE_RE = re.compile(
        r"(?<!\d)(?:(?:\+|00)\s?216[\s.-]?)?[2-9](?:[\s.-]?\d){7}(?!\d)"
        r"(?!\s*(?:DT|TND|dinars?|mill)\b)", re.I)
    MAX_DESCRIPTION = 3000

    def is_rental(self, raw: RawListing) -> bool:
        text = f"{raw.title} {raw.description}"
        return bool(self.RENT_RE.search(text)) and not self.SALE_RE.search(text)

    def process(self, raw: RawListing) -> Annonce:
        a = Annonce(
            id=raw.id, source=raw.source, url=raw.url,
            type_transaction=self._transaction(raw.transaction),
            type_bien=raw.type_bien,
            titre=raw.title, description_brute=raw.description,
            date_publication=raw.published_on)
        self._enrich(a, f"{raw.title}\n{raw.description}")
        self._apply_structured_fields(a, raw)
        # Masquage après extraction, pour ne pas modifier le texte analysé
        a.titre = self._mask_contacts(a.titre)
        a.description_brute = self._mask_contacts(
            a.description_brute)[:self.MAX_DESCRIPTION]
        return a

    def _apply_structured_fields(self, a: Annonce, raw: RawListing) -> None:
        """Les champs structurés du site sont prioritaires sur le texte."""
        a.prix_dt = self._to_number(raw.price)
        a.gouvernorat = raw.governorate or None
        a.ville = raw.city or None
        surface = self._to_number(raw.surface)
        chambres = self._to_number(raw.bedrooms)
        bains = self._to_number(raw.bathrooms)
        if surface:
            a.surface_m2 = surface
        if chambres is not None:
            a.nb_chambres = int(chambres)
        if bains is not None:
            a.nb_salles_bain = int(bains)
        if a.nb_chambres is None:
            a.nb_chambres = a.nb_pieces
        if a.nb_pieces is None:
            a.nb_pieces = a.nb_chambres

    def _enrich(self, a: Annonce, text: str) -> None:
        a.surface_m2 = self._extract_surface(text)
        a.nb_pieces = self._first_int(self.ROOMS_RE.pattern, text)
        a.nb_chambres = self._first_int(r"(\d+)\s*chambres?", text)
        a.nb_salles_bain = self._first_int(r"(\d+)\s*salles?\s+de\s+bains?", text)
        m = re.search(r"rez[- ]de[- ]chauss[ée]e|\bRDC\b|"
                      r"\b\d+\s*(?:er|ère|ème|éme|eme|e)\s+étage", text, re.I)
        a.etage = m.group(0) if m else None
        a.ascenseur = self._has(text, "ascenseur")
        a.parking = self._has(text, "parking", "garage")
        a.piscine = self._has(text, "piscine")
        a.climatisation = self._has(text, "climatisation", "climatiseur", "clim")
        a.chauffage_central = self._has(text, "chauffage central")
        a.meuble = self._has(text, "meublée?")

    @staticmethod
    def _transaction(value: Optional[str]) -> str:
        t = (value or "").lower()
        if "vendre" in t or "vente" in t:
            return "vente"
        if "louer" in t or "location" in t:
            return "location"
        return "inconnu"

    @staticmethod
    def _has(text: str, *words: str) -> Optional[bool]:
        """True si un mot est présent sans être nié ; None si non mentionné."""
        result = None
        for w in words:
            for m in re.finditer(rf"\b{w}\b", text, re.I):
                before = text[max(0, m.start() - 12):m.start()].lower()
                if re.search(r"(sans|pas d['’e]|aucun)\s*$", before):
                    result = False
                else:
                    return True
        return result

    @staticmethod
    def _first_int(pattern: str, text: str) -> Optional[int]:
        m = re.search(pattern, text, re.I)
        return int(m.group(1)) if m else None

    def _extract_surface(self, text: str) -> Optional[float]:
        text = self.ROOMS_RE.sub(" | ", text)  # évite "S+3 120 m²" -> 3120
        m = re.search(
            r"(?<![\d.,])(\d{1,3}(?:[ .\u00a0\u202f]\d{3})+|\d{2,5}(?:[.,]\d+)?)"
            r"\s*m[²2](?!\d)", text, re.I)
        if not m:
            return None
        raw = re.sub(r"[ \u00a0\u202f]|\.(?=\d{3})", "", m.group(1))
        return float(raw.replace(",", "."))

    @staticmethod
    def _to_number(value: Any) -> Optional[float]:
        try:
            return float(re.sub(r"\s", "", str(value)).replace(",", "."))
        except ValueError:
            return None

    def _mask_contacts(self, text: str) -> str:
        return self.PHONE_RE.sub("[tel]", self.EMAIL_RE.sub("[email]", text or ""))