"""Deterministic financial headline sentiment & red-flag risk analyzer."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import re
import xml.etree.ElementTree as ET

import requests

from quantbot.config import assert_tradable_equity
from quantbot.models import NewsItem, NewsRiskSummary

_RSS_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}&region=US&lang=en-US"
_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

POSITIVE_TERMS: tuple[str, ...] = (
    "beat",
    "beats",
    "surge",
    "raises guidance",
    "upgrade",
    "outperform",
    "record revenue",
    "buyback",
    "dividend hike",
    "approval",
    "strong demand",
    "profit jump",
)

NEGATIVE_TERMS: tuple[str, ...] = (
    "miss",
    "misses",
    "plunge",
    "downgrade",
    "lawsuit",
    "probe",
    "recall",
    "cuts guidance",
    "warning",
    "layoffs",
    "loss",
    "slump",
    "investigation",
    "decline",
)

RED_FLAG_PHRASES: tuple[str, ...] = (
    "sec investigation",
    "accounting irregularities",
    "accounting restatement",
    "restatement",
    "fraud",
    "bankruptcy",
    "chapter 11",
    "subpoena",
    "doj probe",
    "clinical trial fail",
    "fda reject",
    "guidance cut",
    "slashes outlook",
    "massive layoff",
    "whistleblower",
    "delisting",
)


def _compile_patterns(terms: tuple[str, ...]) -> tuple[tuple[str, re.Pattern[str]], ...]:
    return tuple(
        (term, re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE))
        for term in terms
    )


_POS_PATTERNS = _compile_patterns(POSITIVE_TERMS)
_NEG_PATTERNS = _compile_patterns(NEGATIVE_TERMS)
_RED_PATTERNS = _compile_patterns(RED_FLAG_PHRASES)


def _match_terms(text: str, patterns: tuple[tuple[str, re.Pattern[str]], ...]) -> list[str]:
    return [term for term, pat in patterns if pat.search(text)]


def score_headlines(symbol: str, raw_items: list[dict[str, str]]) -> NewsRiskSummary:
    """Score headline dicts deterministically and flag severe risk terms."""
    norm_symbol = symbol.strip().upper()
    scored_items: list[NewsItem] = []
    matched_sentiments: list[float] = []

    for raw in raw_items:
        title = str(raw.get("title") or "").strip()
        published = str(raw.get("published") or "").strip()
        link = str(raw.get("link") or "").strip()

        pos_matches = _match_terms(title, _POS_PATTERNS)
        neg_matches = _match_terms(title, _NEG_PATTERNS)
        red_matches = _match_terms(title, _RED_PATTERNS)

        is_red_flag = len(red_matches) > 0
        pos_count = len(pos_matches)
        neg_count = len(neg_matches) + len(red_matches)

        if pos_count == 0 and neg_count == 0:
            sentiment = 0.0
        else:
            sentiment = (pos_count - neg_count) / max(1, pos_count + neg_count)
            sentiment = max(-1.0, min(1.0, float(sentiment)))
            matched_sentiments.append(sentiment)

        matched_terms = list(dict.fromkeys(red_matches + pos_matches + neg_matches))
        scored_items.append(
            NewsItem(
                symbol=norm_symbol,
                title=title,
                published=published,
                link=link,
                sentiment=sentiment,
                red_flag=is_red_flag,
                matched_terms=matched_terms,
            )
        )

    if not matched_sentiments:
        score = 0.0
    else:
        avg_score = sum(matched_sentiments) / len(matched_sentiments)
        if len(matched_sentiments) < 2:
            avg_score *= 0.5
        score = max(-1.0, min(1.0, round(avg_score, 4)))

    alerts = [item for item in scored_items if item.red_flag or item.sentiment != 0.0]
    red_flag = any(item.red_flag for item in scored_items)

    return NewsRiskSummary(
        symbol=norm_symbol,
        score=score,
        red_flag=red_flag,
        headline_count=len(raw_items),
        alerts=alerts,
    )


class YahooRSSNewsAnalyzer:
    """Yahoo Finance RSS news fetcher and deterministic headline risk scorer."""

    def __init__(self, timeout: float = 6.0, lookback_hours: int = 72) -> None:
        self.timeout = float(timeout)
        self.lookback_hours = int(lookback_hours)

    def _is_within_lookback(self, pub_date_str: str, cutoff: datetime) -> bool:
        if not pub_date_str:
            return True
        try:
            dt = parsedate_to_datetime(pub_date_str)
        except (TypeError, ValueError, IndexError):
            return True
        if dt is None:
            return True
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return dt >= cutoff

    def fetch_news_risk(self, symbol: str) -> NewsRiskSummary:
        """Fetch recent RSS headlines for symbol and return scored NewsRiskSummary."""
        norm_symbol = symbol.strip().upper()
        assert_tradable_equity(norm_symbol)

        url = _RSS_URL.format(symbol=norm_symbol)
        try:
            resp = requests.get(
                url,
                timeout=self.timeout,
                headers={"User-Agent": _USER_AGENT},
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
        except (requests.RequestException, ET.ParseError, ValueError):
            return NewsRiskSummary(
                symbol=norm_symbol,
                score=0.0,
                red_flag=False,
                headline_count=0,
                alerts=[],
            )

        cutoff = datetime.now(timezone.utc) - timedelta(hours=self.lookback_hours)
        raw_items: list[dict[str, str]] = []
        for item_el in root.findall(".//item"):
            title = (item_el.findtext("title") or "").strip()
            pub_date = (item_el.findtext("pubDate") or "").strip()
            link = (item_el.findtext("link") or "").strip()
            if not self._is_within_lookback(pub_date, cutoff):
                continue
            raw_items.append({"title": title, "published": pub_date, "link": link})

        return score_headlines(norm_symbol, raw_items)

    def fetch_batch_news_risk(self, symbols: list[str]) -> dict[str, NewsRiskSummary]:
        """Fetch and score recent RSS news risk for each symbol."""
        results: dict[str, NewsRiskSummary] = {}
        for symbol in symbols:
            norm_symbol = symbol.strip().upper()
            results[norm_symbol] = self.fetch_news_risk(norm_symbol)
        return results
