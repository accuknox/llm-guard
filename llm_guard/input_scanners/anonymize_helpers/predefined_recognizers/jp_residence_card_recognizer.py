from typing import Any

from presidio_analyzer import Pattern, PatternRecognizer, RecognizerResult

from .jp_utils import has_jp_context_keyword, score_jp_contextual_results


class JpResidenceCardRecognizer(PatternRecognizer):
    """Recognizes Japanese residence card numbers."""

    PATTERNS = [
        Pattern(
            "Japanese Residence Card (Weak)",
            r"(?<![A-Za-zＡ-Ｚａ-ｚ0-9０-９])(?i:[A-ZＡ-Ｚ]{2}[0-9０-９]{8}[A-ZＡ-Ｚ]{2})(?![A-Za-zＡ-Ｚａ-ｚ0-9０-９])",
            0.6,
        ),
    ]

    CONTEXT = [
        "在留カード",
        "在留カード番号",
        "特別永住者証明書",
        "特定在留カード",
        "residence card",
    ]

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
        return score_jp_contextual_results(text, results, self._context_keywords)


class JpSpecifiedResidenceCardRecognizer(JpResidenceCardRecognizer):
    """Recognizes residence card numbers on cards that also serve as a My Number card."""

    CONTEXT = [
        "特定在留カード",
        "特定特別永住者証明書",
        "specified residence card",
    ]
    # Above JP_RESIDENCE_CARD's context score so this label wins when both are enabled.
    SCORE = 0.9

    def __init__(
        self,
        patterns: list[Pattern] | None = None,
        context: list[str] | None = None,
        supported_language: str = "en",
        supported_entity: str = "JP_SPECIFIED_RESIDENCE_CARD",
    ):
        super().__init__(patterns, context, supported_language, supported_entity)

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: Any = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        if self.supported_entities[0] not in entities:
            return []
        results = [
            result
            for result in super().analyze(text, entities, nlp_artifacts, regex_flags)
            if has_jp_context_keyword(text, result.start, result.end, self._context_keywords)
        ]
        for result in results:
            result.score = self.SCORE
        return results
