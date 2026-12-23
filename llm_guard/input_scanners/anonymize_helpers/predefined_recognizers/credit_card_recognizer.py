from typing import List, Optional, Tuple

from presidio_analyzer import Pattern, RecognizerResult
from presidio_analyzer.nlp_engine import NlpArtifacts
from presidio_analyzer.predefined_recognizers import (
    CreditCardRecognizer as PresidioCreditCardRecognizer,
)


class CreditCardRecognizer(PresidioCreditCardRecognizer):
    """Recognizes card numbers whose groups are separated by dots.

    Presidio handles dashes and spaces but not ``4111.1111.1111.1111``. The dot is
    added to the pattern and to the replacement pairs so the Luhn check in
    ``validate_result`` still sees a bare digit string.
    """

    PATTERNS = [
        Pattern(
            "All Credit Cards (weak)",
            r"\b((4\d{3})|(5[0-5]\d{2})|(6\d{3})|(1\d{3})|(3\d{3}))[-. ]?(\d{3,4})[-. ]?(\d{3,4})[-. ]?(\d{3,5})\b",  # noqa: E501
            0.3,
        ),
    ]

    def __init__(
        self,
        *args,
        replacement_pairs: Optional[List[Tuple[str, str]]] = None,
        **kwargs,
    ):
        super().__init__(
            *args,
            replacement_pairs=replacement_pairs or [("-", ""), (" ", ""), (".", "")],
            **kwargs,
        )

    def analyze(
        self,
        text: str,
        entities: List[str],
        nlp_artifacts: Optional[NlpArtifacts] = None,
        regex_flags: Optional[int] = None,
    ) -> List[RecognizerResult]:
        results = super().analyze(text, entities, nlp_artifacts, regex_flags)
        if self.supported_entities != ["CREDIT_CARD"] or "JP_CREDIT_CARD_JCB" not in entities:
            return results

        from .jp_additional_recognizers import JpCreditCardJcbRecognizer

        # The generic result yields only where JpCreditCardJcbRecognizer reports the same
        # number at a maskable score; a low-scored or rejected JCB-range number keeps the
        # generic card result so it is still masked.
        jcb_recognizer = JpCreditCardJcbRecognizer(supported_language=self.supported_language)
        jcb_spans = [
            (result.start, result.end)
            for result in jcb_recognizer.analyze(text, ["JP_CREDIT_CARD_JCB"])
            if result.score >= JpCreditCardJcbRecognizer.CONTEXT_SCORE
        ]
        return [
            result
            for result in results
            if not any(result.start < end and start < result.end for start, end in jcb_spans)
        ]
