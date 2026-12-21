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
    prefix = unicodedata.normalize(
        "NFKC", text[max(0, start - JP_CONTEXT_PREFIX_CHARS) : start]
    ).casefold()
    suffix = unicodedata.normalize(
        "NFKC", text[end : min(len(text), end + JP_CONTEXT_SUFFIX_CHARS)]
    ).casefold()
    normalized_keywords = [
        unicodedata.normalize("NFKC", keyword).casefold() for keyword in keywords
    ]
    return any(keyword in prefix or keyword in suffix for keyword in normalized_keywords)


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
