"""Unit tests for TextExtractor regex parsing and PII masking."""

from house_price_prediction.utils.text_extractor import TextExtractor


def test_parse_sn_convention() -> None:
    assert TextExtractor.parse_sn("Appartement S+1 moderne") == (1, 2)
    assert TextExtractor.parse_sn("S3 spacieux") == (3, 4)
    assert TextExtractor.parse_sn("S+0 centre ville") == (0, 1)
    assert TextExtractor.parse_sn("Joli studio meublé") == (0, 1)
    assert TextExtractor.parse_sn("Terrain agricole") is None


def test_parse_price() -> None:
    assert TextExtractor.parse_price("255000DT") == 255000.0
    assert TextExtractor.parse_price("255 000 DT") == 255000.0
    assert TextExtractor.parse_price("255.000 TND") == 255000.0
    assert TextExtractor.parse_price("Prix sur demande") is None
    assert TextExtractor.parse_price("Prix à consulter") is None


def test_parse_surface() -> None:
    assert TextExtractor.parse_surface("Superficie 112m²") == 112.0
    assert TextExtractor.parse_surface("Appartement de 112,5 m2") == 112.5
    assert TextExtractor.parse_surface("Pas de surface") is None


def test_parse_rooms_and_floor() -> None:
    assert TextExtractor.parse_chambres("3 chambres lumineuses") == 3
    assert TextExtractor.parse_chambres("Appartement S+2") == 2
    assert TextExtractor.parse_salles_bain("2 salles de bain") == 2
    assert TextExtractor.parse_salles_bain("1 sdb") == 1
    assert TextExtractor.parse_etage("Rez-de-chaussée avec jardin") == "RDC"
    assert TextExtractor.parse_etage("au 3ème étage") == "3"
    assert TextExtractor.parse_etage("dernier étage") == "dernier"


def test_parse_governorate_faux_amis() -> None:
    assert TextExtractor.parse_governorate("Ain Zaghouan Nord") is None
    assert TextExtractor.parse_governorate("Ain Zaghouan, Tunis") == "Tunis"
    assert TextExtractor.parse_governorate("Villa à Zaghouan") == "Zaghouan"
    assert TextExtractor.parse_governorate("Appartement Béja") == "Béja"


def test_detect_transaction_fr_ar() -> None:
    assert TextExtractor.detect_transaction("Appartement à louer S+2") == "location"
    assert TextExtractor.detect_transaction("شقة للكراء") == "location"
    assert TextExtractor.detect_transaction("Villa à vendre") == "vente"
    assert TextExtractor.detect_transaction("فيلا للبيع") == "vente"
    assert TextExtractor.detect_transaction("Terrain nu") == "inconnu"


def test_has_keyword_and_negation() -> None:
    text = "Résidence avec ascenseur, sans parking ni piscine, بدون مكيف"
    assert TextExtractor.has_keyword(text, r"\bascenseur\b") == 1
    assert TextExtractor.has_keyword(text, r"\bparking\b") == 0
    assert TextExtractor.has_keyword(text, r"\bpiscine\b") == 0
    assert TextExtractor.has_keyword(text, r"مكيف") == 0
    assert TextExtractor.has_keyword(text, r"\bmeubl[eé]\b") is None


def test_extract_amenities_and_signals() -> None:
    amenities = TextExtractor.extract_amenities(
        "Ascenseur, climatisation, sans chauffage central, parking inclus"
    )
    assert amenities["ascenseur"] == 1
    assert amenities["climatisation"] == 1
    assert amenities["parking"] == 1
    assert amenities["chauffage_central"] == 0
    assert amenities["piscine"] is None

    signals = TextExtractor.extract_text_signals(
        "Immobilier neuf - Appartement haut standing avec terrasse et vue mer"
    )
    assert signals["neuf_promoteur"] is None
    assert signals["haut_standing"] == 1
    assert signals["terrasse"] == 1
    assert signals["vue_mer"] == 1
    assert signals["a_renover"] is None


def test_pii_masking_and_price_safety() -> None:
    text = "Contact: agent@immo.tn ou +216 23 888 999 / 216 23 888 999 / 55-12-34-56. Prix: 455 000 TND. Date: 2025-12-26."
    assert TextExtractor.has_pii(text) is True
    masked = TextExtractor.mask_pii(text)
    assert masked is not None
    assert "agent@immo.tn" not in masked
    assert "23 888 999" not in masked
    assert "55-12-34-56" not in masked
    assert masked.count("[email]") == 1
    assert masked.count("[tel]") == 3
    assert "455 000 TND" in masked
    assert "2025-12-26" in masked

    clean = "Prix 12 345 678 DT, surface 180 m²"
    assert TextExtractor.has_pii(clean) is False
    assert TextExtractor.mask_pii(clean) == clean

    assert TextExtractor.mask_pii("Construction 2024-2025") == "Construction 2024-2025"
    assert TextExtractor.mask_pii("WhatsApp: +216 55 123 45\n6") == "WhatsApp: [tel]"
    assert TextExtractor.mask_pii("Tel: 21655 123 456") == "Tel: [tel]"
    assert TextExtractor.mask_pii("Tel: 55123456") == "Tel: [tel]"
