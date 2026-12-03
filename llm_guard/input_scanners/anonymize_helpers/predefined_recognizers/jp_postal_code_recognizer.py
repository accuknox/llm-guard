from typing import Any

from presidio_analyzer import Pattern, PatternRecognizer, RecognizerResult

from .jp_utils import (
    JP_CONTEXT_SCORE,
    JP_DASH_REGEX,
    has_jp_context_keyword,
)


class JpPostalCodeRecognizer(PatternRecognizer):
    """Recognizes Japanese postal codes."""

    PATTERNS = [
        Pattern(
            "Japanese Postal Code (Strong)",
            rf"(?<![0-9０-９])〒 ?[0-9０-９]{{3}}{JP_DASH_REGEX}[0-9０-９]{{4}}(?![0-9０-９])",
            0.6,
        ),
        Pattern(
            "Japanese Postal Code (Weak)",
            rf"(?<![0-9０-９])(?<![0-9０-９]{JP_DASH_REGEX})"
            rf"[0-9０-９]{{3}}{JP_DASH_REGEX}[0-9０-９]{{4}}"
            rf"(?![0-9０-９])(?!{JP_DASH_REGEX}[0-9０-９])",
            0.6,
        ),
    ]

    CONTEXT = ["〒", "郵便番号"]

    def __init__(
        self,
        patterns: list[Pattern] | None = None,
        context: list[str] | None = None,
        supported_language: str = "en",
        supported_entity: str = "JP_POSTAL_CODE",
    ):
        self._context_keywords = context or self.CONTEXT
        super().__init__(
            supported_entity=supported_entity,
            patterns=patterns or self.PATTERNS,
            context=[],
            supported_language=supported_language,
        )

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: Any = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        results = super().analyze(text, entities, nlp_artifacts, regex_flags)
        postal_context = [
            keyword for keyword in self._context_keywords if keyword != "〒"
        ]
        for result in results:
            is_marked = text[result.start : result.end].startswith("〒")
            has_context = has_jp_context_keyword(
                text, result.start, result.end, postal_context
            )
            if has_context and not is_marked:
                result.score = JP_CONTEXT_SCORE
        return results
