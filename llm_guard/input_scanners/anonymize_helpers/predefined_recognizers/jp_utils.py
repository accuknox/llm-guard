import re
import unicodedata
from typing import Any

import phonenumbers

JP_SEPARATOR_REGEX = r"[ .\-\u2010-\u2015\u2212\u30FC\uFF0D]"
JP_DASH_REGEX = r"[\-\u2010-\u2015\u2212\u30FC\uFF0D]"
JP_SEPARATOR_CHARACTERS = " -.\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u30fc\uff0d"
JP_DASH_CHARACTERS = "-\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u30fc\uff0d"
JP_CONTEXT_PREFIX_CHARS = 20
JP_CONTEXT_SUFFIX_CHARS = 10
JP_CONTEXT_SCORE = 0.85


def normalize_jp_numeric_candidate(
    candidate: str, separators: str = JP_SEPARATOR_CHARACTERS
) -> str:
    normalized = unicodedata.normalize("NFKC", candidate)
    return "".join(char for char in normalized if char not in separators)


def has_jp_context_keyword(text: str, start: int, end: int, keywords: list[str]) -> bool:
    for keyword in keywords:
        normalized = unicodedata.normalize("NFKC", keyword).casefold()
        # Multi-word English phrases are longer than the window, so they only need to end
        # within it (before the match) or start within it (after). Japanese keywords must
        # still fit entirely inside the window.
        is_ascii = normalized.isascii()
        extra = len(normalized) if is_ascii else 0
        # ASCII keywords must be whole words ("VIN" is not context inside "driving"); one
        # extra character on each side lets the boundary check see past the window edge.
        # \b is not used because Japanese characters count as word characters.
        edge = 1 if is_ascii else 0
        prefix = text[max(0, start - JP_CONTEXT_PREFIX_CHARS - extra - edge) : start]
        suffix = text[end : end + JP_CONTEXT_SUFFIX_CHARS + extra + edge]
        windows = (
            unicodedata.normalize("NFKC", prefix).casefold(),
            unicodedata.normalize("NFKC", suffix).casefold(),
        )
        if is_ascii:
            pattern = re.compile(rf"(?<![a-z0-9]){re.escape(normalized)}(?![a-z0-9])")
            if any(pattern.search(window) for window in windows):
                return True
        elif any(normalized in window for window in windows):
            return True
    return False


def score_jp_contextual_results(
    text: str,
    results: list[Any],
    keywords: list[str],
) -> list[Any]:
    contextual_results = []
    for result in results:
        has_context = has_jp_context_keyword(text, result.start, result.end, keywords)
        if has_context:
            result.score = JP_CONTEXT_SCORE
        contextual_results.append(result)
    return contextual_results


def find_jp_phone_spans(text: str, leniency: int = 1) -> list[tuple[int, int]]:
    """Return original-text spans of numbers that are valid Japanese phone numbers."""
    return [
        (match.start, match.end)
        for match in phonenumbers.PhoneNumberMatcher(text, "JP", leniency=leniency)
        if phonenumbers.region_code_for_number(match.number) == "JP"
    ]
