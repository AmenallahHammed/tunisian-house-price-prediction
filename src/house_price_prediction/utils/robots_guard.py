"""Wildcard-aware robots.txt guard with per-origin caching."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlsplit

import requests

from house_price_prediction.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class _Rule:
    allow: bool
    raw_pattern: str
    regex: re.Pattern[str]

    @property
    def length(self) -> int:
        return len(self.raw_pattern)


class RobotsGuard:
    """Evaluates robots.txt rules supporting '*' wildcards, '$' anchors, and longest-rule precedence."""

    def __init__(
        self,
        user_agent: str = "TunisianHousePriceBot/1.0",
        timeout: int = 10,
    ) -> None:
        self.user_agent = user_agent
        self.timeout = timeout
        self._cache: dict[str, list[_Rule]] = {}

    @staticmethod
    def _origin(url: str) -> str:
        parts = urlsplit(url)
        return f"{parts.scheme}://{parts.netloc}".lower()

    @staticmethod
    def _compile_pattern(pattern: str) -> re.Pattern[str]:
        end_anchor = pattern.endswith("$")
        body = pattern[:-1] if end_anchor else pattern
        regex_str = "^" + ".*".join(re.escape(chunk) for chunk in body.split("*"))
        if end_anchor:
            regex_str += "$"
        return re.compile(regex_str)

    def _parse_robots(self, text: str) -> list[_Rule]:
        groups: dict[str, list[_Rule]] = {}
        active_agents: list[str] = []
        in_rules = False

        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            directive, value = (part.strip() for part in line.split(":", 1))
            key = directive.lower()

            if key == "user-agent":
                if in_rules:
                    active_agents = []
                    in_rules = False
                agent = value.lower()
                active_agents.append(agent)
                groups.setdefault(agent, [])
            elif key in ("allow", "disallow") and active_agents:
                in_rules = True
                if not value:
                    continue
                rule = _Rule(
                    allow=(key == "allow"),
                    raw_pattern=value,
                    regex=self._compile_pattern(value),
                )
                for agent in active_agents:
                    groups[agent].append(rule)

        target = self.user_agent.lower()
        specific_matches = [
            agent
            for agent in groups
            if agent != "*" and agent and agent in target
        ]
        if specific_matches:
            best_agent = max(specific_matches, key=len)
            return groups[best_agent]
        return groups.get("*", [])

    def load_rules_from_text(self, base_url: str, text: str) -> None:
        """Parse and cache robots.txt rules for base_url's origin without network I/O."""
        origin = self._origin(base_url)
        self._cache[origin] = self._parse_robots(text)

    def _fetch_rules(
        self,
        origin: str,
        session: Optional[requests.Session] = None,
    ) -> list[_Rule]:
        robots_url = f"{origin}/robots.txt"
        client = session or requests
        try:
            response = client.get(
                robots_url,
                timeout=self.timeout,
                headers={"User-Agent": self.user_agent},
            )
            if response.status_code == 200:
                return self._parse_robots(response.text)
            if response.status_code == 404:
                return []
            logger.warning("robots.txt returned %s for %s", response.status_code, origin)
        except requests.RequestException as exc:
            logger.warning("Failed to fetch robots.txt for %s: %s", origin, exc)
        return []

    def is_allowed(
        self,
        url: str,
        session: Optional[requests.Session] = None,
    ) -> bool:
        """Return True if url is allowed by the cached or fetched robots.txt rules."""
        origin = self._origin(url)
        if origin not in self._cache:
            self._cache[origin] = self._fetch_rules(origin, session=session)

        rules = self._cache[origin]
        if not rules:
            return True

        parts = urlsplit(url)
        target_path = parts.path or "/"
        if parts.query:
            target_path = f"{target_path}?{parts.query}"

        best_rule: Optional[_Rule] = None
        for rule in rules:
            if not rule.regex.match(target_path):
                continue
            if best_rule is None:
                best_rule = rule
            elif rule.length > best_rule.length:
                best_rule = rule
            elif rule.length == best_rule.length and rule.allow and not best_rule.allow:
                best_rule = rule

        return True if best_rule is None else best_rule.allow

    def clear_cache(self) -> None:
        """Clear all cached robots.txt rules."""
        self._cache.clear()
