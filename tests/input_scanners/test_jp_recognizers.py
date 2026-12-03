import re

import pytest
from presidio_analyzer import PatternRecognizer

from llm_guard.input_scanners.anonymize import Anonymize
from llm_guard.input_scanners.anonymize_helpers import get_fake_value
from llm_guard.input_scanners.anonymize_helpers.predefined_recognizers.in_aadhaar_recognizer import (
    InAadhaarRecognizer,
)
from llm_guard.input_scanners.anonymize_helpers.predefined_recognizers.jp_bank_account_recognizer import (
    JpBankAccountRecognizer,
)
from llm_guard.input_scanners.anonymize_helpers.predefined_recognizers.jp_basic_pension_recognizer import (
    JpBasicPensionRecognizer,
)
from llm_guard.input_scanners.anonymize_helpers.predefined_recognizers.jp_corporate_number_recognizer import (
    JpCorporateNumberRecognizer,
)
from llm_guard.input_scanners.anonymize_helpers.predefined_recognizers.jp_driver_license_recognizer import (
    JpDriverLicenseRecognizer,
)
from llm_guard.input_scanners.anonymize_helpers.predefined_recognizers.jp_my_number_recognizer import (
    JpMyNumberRecognizer,
)
from llm_guard.input_scanners.anonymize_helpers.predefined_recognizers.jp_passport_recognizer import (
    JpPassportRecognizer,
)
from llm_guard.input_scanners.anonymize_helpers.predefined_recognizers.jp_postal_code_recognizer import (
    JpPostalCodeRecognizer,
)
from llm_guard.input_scanners.anonymize_helpers.predefined_recognizers.jp_residence_card_recognizer import (
    JpResidenceCardRecognizer,
)
from llm_guard.input_scanners.anonymize_helpers.predefined_recognizers import (
    _get_predefined_recognizers,
)
from llm_guard.input_scanners.anonymize_helpers.predefined_recognizers.phone_recognizer import (
    PhoneRecognizer,
)
from llm_guard.vault import Vault


def _find_candidate(recognizer: PatternRecognizer, text: str) -> str | None:
    for pattern in recognizer.PATTERNS:
        match = re.search(pattern.regex, text)
        if match:
            return match.group()
    return None


@pytest.fixture(scope="module")
def scanner() -> Anonymize:
    return Anonymize(
        Vault(),
        entity_types=[
            "JP_MY_NUMBER",
            "JP_CORPORATE_NUMBER",
            "JP_DRIVER_LICENSE",
            "JP_PASSPORT",
            "JP_RESIDENCE_CARD",
            "JP_BASIC_PENSION",
            "JP_BANK_ACCOUNT",
            "JP_POSTAL_CODE",
            "IN_AADHAAR",
            "PHONE_NUMBER",
        ],
        threshold=0.5,
    )


def test_jp_my_number_checksum_separators_and_unicode() -> None:
    recognizer = JpMyNumberRecognizer()
    candidates = [
        "123456789018",
        "1234-5678-9018",
        "1234 5678 9018",
        "1234－5678－9018",
        "1234.5678.9018",
        "1234‐5678‐9018",
        "1234‑5678‑9018",
        "1234‒5678‒9018",
        "1234–5678–9018",
        "1234—5678—9018",
        "1234―5678―9018",
        "1234−5678−9018",
        "1234ー5678ー9018",
        "１２３４－５６７８－９０１８",
    ]

    for candidate in candidates:
        matched = _find_candidate(recognizer, f"個人番号{candidate}です")
        assert matched == candidate
        assert recognizer.validate_result(matched) is None
        assert not recognizer.invalidate_result(matched)

    assert recognizer.invalidate_result("123456789012")
    assert _find_candidate(recognizer, "1234_5678_9018") is None
    assert _find_candidate(recognizer, "12345678901") is None
    assert _find_candidate(recognizer, "マイナンバー 123456789018 30歳") == "123456789018"
    assert _find_candidate(recognizer, "2024 123456789018") == "123456789018"
    assert _find_candidate(recognizer, "123456789018 1990") == "123456789018"
    assert _find_candidate(recognizer, "1234 5678 9012 3456") is None
    assert _find_candidate(recognizer, "1234 5678 9018 2345") is None
    assert _find_candidate(recognizer, "1234 1234 5678 9018") is None


def test_jp_corporate_number_checksums_and_full_width_digits() -> None:
    recognizer = JpCorporateNumberRecognizer()

    for number in ("8700110005901", "7010401089914"):
        assert recognizer.validate_result(number) is None
        assert not recognizer.invalidate_result(number)

    assert recognizer.invalidate_result("8700110005900")
    assert recognizer.invalidate_result("7010401089915")
    assert not recognizer.invalidate_result("８７００１１０００５９０１")
    assert _find_candidate(recognizer, "法人番号8700110005901です") == "8700110005901"
    assert _find_candidate(recognizer, "870011000590") is None

    standalone = recognizer.analyze(
        "8700110005901", entities=["JP_CORPORATE_NUMBER"]
    )
    assert len(standalone) == 1
    assert standalone[0].score == 0.6
    contextual = recognizer.analyze(
        "法人番号8700110005901", entities=["JP_CORPORATE_NUMBER"]
    )
    assert len(contextual) == 1
    assert contextual[0].score == 0.85


def test_jp_driver_license_checksum_and_full_width_digits() -> None:
    recognizer = JpDriverLicenseRecognizer()

    assert recognizer.validate_result("123456789034") is None
    assert recognizer.has_valid_check_digit("123456789034")
    assert recognizer.has_valid_check_digit("１２３４５６７８９０３４")
    assert not recognizer.has_valid_check_digit("123456789024")
    assert _find_candidate(recognizer, "運転免許証番号123456789034です") == "123456789034"
    assert _find_candidate(recognizer, "12345678903") is None
    standalone = recognizer.analyze(
        "123456789034", entities=["JP_DRIVER_LICENSE"]
    )
    assert len(standalone) == 1
    assert standalone[0].score == 0.6
    assert recognizer.analyze(
        "運転免許証番号123456789034", entities=["JP_DRIVER_LICENSE"]
    )[0].score == 0.9
    assert recognizer.analyze(
        "運転免許証番号123456789024", entities=["JP_DRIVER_LICENSE"]
    )[0].score == 0.85
    assert recognizer.analyze(
        "123456789024", entities=["JP_DRIVER_LICENSE"]
    )[0].score == 0.6


def test_jp_context_window_and_supported_languages() -> None:
    recognizer = JpDriverLicenseRecognizer()
    outside_window = f"運転免許証番号{'x' * 21}123456789034"

    results = recognizer.analyze(outside_window, entities=["JP_DRIVER_LICENSE"])
    assert len(results) == 1
    assert results[0].score == 0.6
    for language in ("en", "zh"):
        registered = _get_predefined_recognizers(language)
        assert JpDriverLicenseRecognizer in registered
        assert JpDriverLicenseRecognizer(
            supported_language=language
        ).supported_language == language


@pytest.mark.parametrize(
    "recognizer,candidate,invalid",
    [
        (JpPassportRecognizer(), "ab1234567", "ab123456"),
        (JpPassportRecognizer(), "ab１２３４５６７", "ab123456"),
        (JpResidenceCardRecognizer(), "AB１２３４５６７８CD", "AB1234567CD"),
        (JpBasicPensionRecognizer(), "1234－567890", "1234 567890"),
        (JpBasicPensionRecognizer(), "1234567890", "1234 567890"),
        (JpBankAccountRecognizer(), "１２３４５６７８", "123456"),
        (JpPostalCodeRecognizer(), "〒 １２３－４５６７", "1234567"),
    ],
)
def test_jp_non_checksum_patterns_match_glued_japanese_text(
    recognizer: PatternRecognizer, candidate: str, invalid: str
) -> None:
    matched = _find_candidate(recognizer, f"個人番号{candidate}です")
    assert matched == candidate
    assert _find_candidate(recognizer, invalid) is None


@pytest.mark.parametrize(
    "recognizer,entity_type,candidate,contextual_text",
    [
        (JpPassportRecognizer(), "JP_PASSPORT", "AB1234567", "旅券AB1234567"),
        (
            JpResidenceCardRecognizer(),
            "JP_RESIDENCE_CARD",
            "AB12345678CD",
            "在留カードAB12345678CD",
        ),
        (
            JpBasicPensionRecognizer(),
            "JP_BASIC_PENSION",
            "1234-567890",
            "基礎年金番号1234-567890",
        ),
        (
            JpBasicPensionRecognizer(),
            "JP_BASIC_PENSION",
            "1234567890",
            "基礎年金番号1234567890",
        ),
        (JpBankAccountRecognizer(), "JP_BANK_ACCOUNT", "12345678", "口座番号12345678"),
        (JpPostalCodeRecognizer(), "JP_POSTAL_CODE", "123-4567", "郵便番号123-4567"),
    ],
)
def test_jp_recognizers_score_standalone_and_contextual_matches(
    recognizer: PatternRecognizer,
    entity_type: str,
    candidate: str,
    contextual_text: str,
) -> None:
    standalone = recognizer.analyze(candidate, entities=[entity_type])
    contextual = recognizer.analyze(contextual_text, entities=[entity_type])

    assert len(standalone) == 1
    assert standalone[0].score == 0.6
    assert len(contextual) == 1
    assert contextual[0].score == 0.85


def test_jp_my_number_context_threshold_and_original_offsets(scanner: Anonymize) -> None:
    prompt, valid, score = scanner.scan("123456789018", entity_types=["JP_MY_NUMBER"])
    assert prompt.startswith("[REDACTED_JP_MY_NUMBER_")
    assert not valid
    assert score == 0.2

    for number in ("123456789018", "１２３４５６７８９０１８"):
        prompt = f"個人番号{number}です"
        redacted, valid, score = scanner.scan(prompt, entity_types=["JP_MY_NUMBER"])
        assert redacted.startswith("個人番号[REDACTED_JP_MY_NUMBER_")
        assert redacted.endswith("です")
        assert not valid
        assert score == 0.7


@pytest.mark.parametrize(
    "entity_type,prompt,expected_entity",
    [
        ("JP_CORPORATE_NUMBER", "法人番号 8700110005901", "JP_CORPORATE_NUMBER"),
        ("JP_DRIVER_LICENSE", "運転免許証番号 123456789034", "JP_DRIVER_LICENSE"),
        ("JP_PASSPORT", "旅券番号 AB1234567", "JP_PASSPORT"),
        ("JP_RESIDENCE_CARD", "在留カード番号 AB12345678CD", "JP_RESIDENCE_CARD"),
        ("JP_BASIC_PENSION", "基礎年金番号 1234-567890", "JP_BASIC_PENSION"),
        ("JP_BASIC_PENSION", "基礎年金番号 1234567890", "JP_BASIC_PENSION"),
        ("JP_BANK_ACCOUNT", "口座番号 12345678", "JP_BANK_ACCOUNT"),
        ("JP_POSTAL_CODE", "〒123-4567", "JP_POSTAL_CODE"),
    ],
)
def test_jp_contextual_entities_are_redacted(
    scanner: Anonymize, entity_type: str, prompt: str, expected_entity: str
) -> None:
    redacted, valid, score = scanner.scan(prompt, entity_types=[entity_type])
    assert f"[REDACTED_{expected_entity}_" in redacted
    assert not valid
    assert score > 0


@pytest.mark.parametrize(
    "entity_type,value",
    [
        ("JP_DRIVER_LICENSE", "123456789034"),
        ("JP_BANK_ACCOUNT", "12345678"),
        ("JP_POSTAL_CODE", "123-4567"),
        ("JP_CORPORATE_NUMBER", "8700110005901"),
        ("JP_BASIC_PENSION", "1234-567890"),
        ("JP_PASSPORT", "AB1234567"),
        ("JP_RESIDENCE_CARD", "AB12345678CD"),
    ],
)
def test_jp_entities_are_redacted_without_context(
    scanner: Anonymize, entity_type: str, value: str
) -> None:
    redacted, valid, score = scanner.scan(value, entity_types=[entity_type])
    assert f"[REDACTED_{entity_type}_" in redacted
    assert not valid
    assert score > 0


def test_jp_numeric_overlap_keeps_one_valid_result(scanner: Anonymize) -> None:
    overlap_cases = [
        ("マイナンバー 123456789018", "JP_MY_NUMBER"),
        ("運転免許証番号 123456789034", "JP_DRIVER_LICENSE"),
        ("Aadhaar 834186525203", "IN_AADHAAR"),
        ("Aadhaar 309772476608", "IN_AADHAAR"),
    ]

    for text, expected_entity in overlap_cases:
        redacted, valid, score = scanner.scan(
            text,
            entity_types=["JP_MY_NUMBER", "JP_DRIVER_LICENSE", "IN_AADHAAR"],
        )
        assert f"[REDACTED_{expected_entity}_" in redacted
        assert not valid
        assert score > 0


def test_jp_random_invalid_number_is_not_flagged(scanner: Anonymize) -> None:
    candidate = "440466489234"
    assert JpMyNumberRecognizer().invalidate_result(candidate)
    assert not JpDriverLicenseRecognizer().has_valid_check_digit(candidate)
    assert not InAadhaarRecognizer().validate_result(candidate)
    driver_results = JpDriverLicenseRecognizer().analyze(
        candidate, entities=["JP_DRIVER_LICENSE"]
    )
    assert len(driver_results) == 1
    assert driver_results[0].score == 0.6

    prompt, valid, score = scanner.scan(
        candidate,
        entity_types=["JP_MY_NUMBER", "IN_AADHAAR"],
    )
    assert (prompt, valid, score) == (candidate, True, -1.0)


def test_jp_invalid_corporate_number_is_not_flagged(scanner: Anonymize) -> None:
    candidate = "8700110005900"
    recognizer = JpCorporateNumberRecognizer()
    assert recognizer.invalidate_result(candidate)

    prompt, valid, score = scanner.scan(
        candidate, entity_types=["JP_CORPORATE_NUMBER"]
    )
    assert (prompt, valid, score) == (candidate, True, -1.0)


def test_jp_full_width_separator_variants_and_phone_postal_conflict() -> None:
    my_number = JpMyNumberRecognizer()
    separators = "-－‐‑‒–—―−ー."
    for separator in separators:
        candidate = f"1234{separator}5678{separator}9018"
        assert my_number.analyze(
            f"個人番号{candidate}", entities=["JP_MY_NUMBER"]
        )[0].score == 0.85

    text = "前置 個人番号：１２３４－５６７８－９０１８です 後置"
    result = my_number.analyze(text, entities=["JP_MY_NUMBER"])[0]
    original_candidate = text[result.start : result.end]
    assert original_candidate == "１２３４－５６７８－９０１８"
    assert len(original_candidate) > len("123456789018")

    postal = JpPostalCodeRecognizer()
    assert postal.analyze(
        "090-1234-5678", entities=["JP_POSTAL_CODE"]
    ) == []
    assert my_number.analyze(
        "1234 5678 9012 3456", entities=["JP_MY_NUMBER"]
    ) == []
    assert postal.analyze(
        "123-4567", entities=["JP_POSTAL_CODE"]
    ) == []
    assert postal.analyze(
        "〒123-4567", entities=["JP_POSTAL_CODE"]
    )[0].score == 0.6
    assert postal.analyze(
        "郵便番号 〒123-4567", entities=["JP_POSTAL_CODE"]
    )[0].score == 0.6
    assert postal.analyze(
        "郵便番号 123-4567", entities=["JP_POSTAL_CODE"]
    )[0].score == 0.85

    pension = JpBasicPensionRecognizer()
    for separator in "-－‐‑‒–—―−ー":
        assert pension.analyze(
            f"基礎年金番号1234{separator}567890",
            entities=["JP_BASIC_PENSION"],
        )[0].score == 0.85
        assert postal.analyze(
            f"郵便番号 123{separator}4567", entities=["JP_POSTAL_CODE"]
        )[0].score == 0.85
    assert _find_candidate(pension, "1234.567890") is None


@pytest.mark.parametrize(
    "phone",
    ["090-1234-5678", "03-1234-5678", "+81 90-1234-5678"],
)
def test_japanese_phone_numbers_use_phone_recognizer(scanner: Anonymize, phone: str) -> None:
    recognizer = PhoneRecognizer(supported_language="en")
    assert recognizer.DEFAULT_SUPPORTED_REGIONS[-1] == "JP"

    redacted, valid, score = scanner.scan(f"電話番号 {phone}", entity_types=["PHONE_NUMBER"])
    assert "[REDACTED_PHONE_NUMBER_" in redacted
    assert not valid
    assert score > 0


def test_jp_faker_values_have_valid_formats_and_checksums() -> None:
    recognizers = {
        "JP_MY_NUMBER": JpMyNumberRecognizer(),
        "JP_CORPORATE_NUMBER": JpCorporateNumberRecognizer(),
        "JP_DRIVER_LICENSE": JpDriverLicenseRecognizer(),
        "JP_PASSPORT": JpPassportRecognizer(),
        "JP_RESIDENCE_CARD": JpResidenceCardRecognizer(),
        "JP_BASIC_PENSION": JpBasicPensionRecognizer(),
        "JP_BANK_ACCOUNT": JpBankAccountRecognizer(),
        "JP_POSTAL_CODE": JpPostalCodeRecognizer(),
    }

    for entity_type, recognizer in recognizers.items():
        value = get_fake_value(entity_type)
        assert value is not None
        assert any(
            re.fullmatch(pattern.regex, value) for pattern in recognizer.PATTERNS
        )
        if entity_type in {
            "JP_MY_NUMBER",
            "JP_CORPORATE_NUMBER",
        }:
            assert recognizer.validate_result(value) is None
            assert not recognizer.invalidate_result(value)
        if entity_type == "JP_DRIVER_LICENSE":
            assert recognizer.validate_result(value) is None
            assert recognizer.has_valid_check_digit(value)
