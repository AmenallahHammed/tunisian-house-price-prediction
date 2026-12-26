"""Domain-specific exceptions for the data and scraping layers."""


class InvalidListingError(ValueError):
    """Raised when a listing fails schema or value validation."""


class ScrapingBlockedError(RuntimeError):
    """Raised when scraping is blocked by robots.txt, anti-bot checks, or HTTP errors."""
