from typing import Any

from presidio_analyzer import Pattern, PatternRecognizer, RecognizerResult

from .jp_utils import score_jp_contextual_results


class JpResidenceCardRecognizer(PatternRecognizer):
    """Recognizes Japanese residence card numbers."""

    PATTERNS = [
        Pattern(
            "Japanese Residence Card (Weak)",
            r"(?<![A-Za-z0-9])(?i:[A-Z]{2}[0-9０-９]{8}[A-Z]{2})(?![A-Za-z0-9])",
            0.6,
        ),
    ]

    CONTEXT = ["在留カード", "在留カード番号", "residence card"]

    def __init__(
        self,
        patterns: list[Pattern] | None = None,
        context: list[str] | None = None,
        supported_language: str = "en",
        supported_entity: str = "JP_RESIDENCE_CARD",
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
