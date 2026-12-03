from typing import Any

from presidio_analyzer import Pattern, PatternRecognizer, RecognizerResult

from .jp_utils import (
    JP_CONTEXT_SCORE,
    JP_SEPARATOR_REGEX,
    has_jp_context_keyword,
    normalize_jp_numeric_candidate,
)


class JpMyNumberRecognizer(PatternRecognizer):
    """Recognizes Japanese My Numbers and validates their check digit."""

    PATTERNS = [
        Pattern(
            "Japanese My Number (Contiguous)",
            r"(?<![0-9０-９])[0-9０-９]{12}(?![0-9０-９])",
            0.6,
        ),
        Pattern(
            "Japanese My Number (Grouped)",
            rf"(?<![0-9０-９])(?<![0-9０-９]{{4}}{JP_SEPARATOR_REGEX})"
            rf"[0-9０-９]{{4}}{JP_SEPARATOR_REGEX}[0-9０-９]{{4}}"
            rf"{JP_SEPARATOR_REGEX}[0-9０-９]{{4}}"
            rf"(?![0-9０-９])(?!{JP_SEPARATOR_REGEX}[0-9０-９]{{4}})",
            0.6,
        ),
    ]

    CONTEXT = [
        "マイナンバー",
        "個人番号",
        "個人番号カード",
        "my number",
    ]

    def __init__(
        self,
        patterns: list[Pattern] | None = None,
        context: list[str] | None = None,
        supported_language: str = "en",
        supported_entity: str = "JP_MY_NUMBER",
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
        digits = normalize_jp_numeric_candidate(pattern_text)
        if len(digits) != 12 or not digits.isascii() or not digits.isdecimal():
            return True

        return self.calculate_check_digit(digits[:11]) != digits[11]

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: Any = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        results = super().analyze(text, entities, nlp_artifacts, regex_flags)
        for result in results:
            if has_jp_context_keyword(
                text, result.start, result.end, self._context_keywords
            ):
                result.score = JP_CONTEXT_SCORE
        return results

    @staticmethod
    def calculate_check_digit(first_eleven_digits: str) -> str:
        weights = (6, 5, 4, 3, 2, 7, 6, 5, 4, 3, 2)
        total = sum(
            int(digit) * weight for digit, weight in zip(first_eleven_digits, weights)
        )
        remainder = total % 11
        return str(0 if remainder <= 1 else 11 - remainder)
