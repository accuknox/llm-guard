from typing import Any

from presidio_analyzer import Pattern, PatternRecognizer, RecognizerResult

from .jp_utils import score_jp_contextual_results


class JpBankAccountRecognizer(PatternRecognizer):
    """Recognizes Japanese bank account numbers."""

    PATTERNS = [
        Pattern(
            "Japanese Bank Account (Weak)",
            r"(?<![0-9０-９])[0-9０-９]{7,8}(?![0-9０-９])",
            0.6,
        ),
    ]

    CONTEXT = [
        "口座番号",
        "銀行口座",
        "普通口座",
        "当座口座",
        "預金口座",
        "bank account",
    ]

    def __init__(
        self,
        patterns: list[Pattern] | None = None,
        context: list[str] | None = None,
        supported_language: str = "en",
        supported_entity: str = "JP_BANK_ACCOUNT",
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
