from typing import Any

from presidio_analyzer import Pattern, PatternRecognizer, RecognizerResult

from .jp_utils import (
    JP_CONTEXT_SCORE,
    has_jp_context_keyword,
    normalize_jp_numeric_candidate,
)


class JpDriverLicenseRecognizer(PatternRecognizer):
    """Recognizes Japanese driver's license numbers and validates their check digit."""

    PATTERNS = [
        Pattern(
            "Japanese Driver's License (Weak)",
            r"(?<![0-9０-９])[0-9０-９]{12}(?![0-9０-９])",
            0.6,
        ),
    ]

    CONTEXT = [
        "運転免許証",
        "運転免許証番号",
        "免許証番号",
        "免許番号",
        "運転経歴証明書番号",
        "driver's license",
    ]

    def __init__(
        self,
        patterns: list[Pattern] | None = None,
        context: list[str] | None = None,
        supported_language: str = "en",
        supported_entity: str = "JP_DRIVER_LICENSE",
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

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: Any = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        results = super().analyze(text, entities, nlp_artifacts, regex_flags)
        for result in results:
            candidate = text[result.start : result.end]
            has_context = has_jp_context_keyword(
                text, result.start, result.end, self._context_keywords
            )
            if has_context:
                result.score = (
                    0.9
                    if self.has_valid_check_digit(candidate)
                    else JP_CONTEXT_SCORE
                )
            else:
                result.score = 0.6
        return results

    @classmethod
    def has_valid_check_digit(cls, pattern_text: str) -> bool:
        digits = normalize_jp_numeric_candidate(pattern_text)
        if len(digits) != 12 or not digits.isascii() or not digits.isdecimal():
            return False

        return cls.calculate_check_digit(digits[:10]) == digits[10]

    @staticmethod
    def calculate_check_digit(first_ten_digits: str) -> str:
        weights = (5, 4, 3, 2, 7, 6, 5, 4, 3, 2)
        total = sum(
            int(digit) * weight for digit, weight in zip(first_ten_digits, weights)
        )
        remainder = total % 11
        return str(0 if remainder <= 1 else 11 - remainder)
