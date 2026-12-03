from typing import Any

from presidio_analyzer import Pattern, PatternRecognizer, RecognizerResult

from .jp_utils import (
    normalize_jp_numeric_candidate,
    score_jp_contextual_results,
)


class JpCorporateNumberRecognizer(PatternRecognizer):
    """Recognizes Japanese corporate numbers and validates their check digit."""

    PATTERNS = [
        Pattern(
            "Japanese Corporate Number (Weak)",
            r"(?<![0-9０-９])[1-9１-９][0-9０-９]{12}(?![0-9０-９])",
            0.6,
        ),
    ]

    CONTEXT = ["法人番号", "corporate number"]

    def __init__(
        self,
        patterns: list[Pattern] | None = None,
        context: list[str] | None = None,
        supported_language: str = "en",
        supported_entity: str = "JP_CORPORATE_NUMBER",
    ):
        self._context_keywords = context or self.CONTEXT
        super().__init__(
            supported_entity=supported_entity,
            patterns=patterns or self.PATTERNS,
            context=[],
            supported_language=supported_language,
        )

    def validate_result(self, pattern_text: str) -> None:
        return None

    def invalidate_result(self, pattern_text: str) -> bool:
        return not self._has_valid_checksum(pattern_text)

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

    def _has_valid_checksum(self, pattern_text: str) -> bool:
        digits = normalize_jp_numeric_candidate(pattern_text)
        if (
            len(digits) != 13
            or not digits.isascii()
            or not digits.isdecimal()
            or digits[0] == "0"
        ):
            return False

        return digits[0] == self.calculate_check_digit(digits[1:])

    @staticmethod
    def calculate_check_digit(base_number: str) -> str:
        total = sum(
            int(digit) * (1 if position % 2 == 0 else 2)
            for position, digit in enumerate(reversed(base_number))
        )
        return str(9 - total % 9)
