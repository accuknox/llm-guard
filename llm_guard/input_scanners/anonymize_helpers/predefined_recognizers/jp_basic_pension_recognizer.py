from typing import Any

from presidio_analyzer import Pattern, PatternRecognizer, RecognizerResult

from .jp_utils import JP_DASH_REGEX, score_jp_contextual_results


class JpBasicPensionRecognizer(PatternRecognizer):
    """Recognizes Japanese basic pension numbers."""

    PATTERNS = [
        Pattern(
            "Japanese Basic Pension Number (Weak)",
            rf"(?<![0-9０-９])[0-9０-９]{{4}}{JP_DASH_REGEX}?[0-9０-９]{{6}}(?![0-9０-９])",
            0.6,
        ),
    ]

    CONTEXT = ["基礎年金番号", "年金手帳", "basic pension number"]

    def __init__(
        self,
        patterns: list[Pattern] | None = None,
        context: list[str] | None = None,
        supported_language: str = "en",
        supported_entity: str = "JP_BASIC_PENSION",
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
        return score_jp_contextual_results(
            text, results, self._context_keywords
        )
