"""Unit tests for wildcard-aware RobotsGuard."""

from house_price_prediction.utils.robots_guard import RobotsGuard


def test_mubawab_wildcard_disallow_blocks_pagination() -> None:
    guard = RobotsGuard()
    robots_txt = """
    User-agent: *
    Disallow: /*:
    """
    base = "https://www.mubawab.tn"
    guard.load_rules_from_text(base, robots_txt)

    assert guard.is_allowed(f"{base}/fr/ct/tunis/immobilier-a-vendre") is True
    assert guard.is_allowed(f"{base}/fr/ct/tunis/immobilier-a-vendre:p:2") is False


def test_longest_rule_wins_allow_vs_disallow() -> None:
    guard = RobotsGuard()
    robots_txt = """
    User-agent: *
    Disallow: /fr/
    Allow: /fr/public/
    Disallow: /fr/public/secret$
    """
    base = "https://example.tn"
    guard.load_rules_from_text(base, robots_txt)

    assert guard.is_allowed(f"{base}/fr/private/item") is False
    assert guard.is_allowed(f"{base}/fr/public/item") is True
    assert guard.is_allowed(f"{base}/fr/public/secret") is False
    assert guard.is_allowed(f"{base}/fr/public/secret-extra") is True


def test_equal_length_tie_favors_allow_and_clear_cache() -> None:
    guard = RobotsGuard()
    robots_txt = """
    User-agent: *
    Disallow: /ads/
    Allow: /ads/
    """
    base = "https://example.tn"
    guard.load_rules_from_text(base, robots_txt)
    assert guard.is_allowed(f"{base}/ads/123") is True

    guard.clear_cache()
    assert guard._cache == {}
