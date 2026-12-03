from __future__ import annotations

import string
from typing import Any, Callable, cast

from faker import Faker

fake = Faker()
fake.seed_instance(100)


def _fake_emirates_id() -> str:
    # Imported here to keep presidio out of the faker import path.
    from .predefined_recognizers.ae_emirates_id_recognizer import AeEmiratesIdRecognizer

    year = str(fake.random_int(min=1950, max=2020))
    serial = str(fake.random_number(digits=7, fix_len=True))
    check_digit = AeEmiratesIdRecognizer.luhn_check_digit("784" + year + serial)
    return f"784-{year}-{serial}-{check_digit}"


def _fake_indian_driving_license() -> str:
    return fake.bothify(text="??" + "#" * 13).upper()


def _fake_indian_ifsc() -> str:
    return fake.bothify(text="????0??????").upper()


def _fake_indian_tan() -> str:
    return fake.bothify(text="????#####?").upper()


def _fake_jp_my_number() -> str:
    from .predefined_recognizers.jp_my_number_recognizer import JpMyNumberRecognizer

    first_eleven = str(fake.random_number(digits=11, fix_len=True))
    return first_eleven + JpMyNumberRecognizer.calculate_check_digit(first_eleven)


def _fake_jp_corporate_number() -> str:
    from .predefined_recognizers.jp_corporate_number_recognizer import (
        JpCorporateNumberRecognizer,
    )

    base_number = str(fake.random_number(digits=12, fix_len=True))
    return JpCorporateNumberRecognizer.calculate_check_digit(base_number) + base_number


def _fake_jp_driver_license() -> str:
    from .predefined_recognizers.jp_driver_license_recognizer import (
        JpDriverLicenseRecognizer,
    )

    first_ten = str(fake.random_number(digits=10, fix_len=True))
    check_digit = JpDriverLicenseRecognizer.calculate_check_digit(first_ten)
    reissue_digit = str(fake.random_int(min=0, max=9))
    return first_ten + check_digit + reissue_digit


_entity_faker_map: dict[str, Callable[[], Any]] = {
    # Global entities
    "CREDIT_CARD": fake.credit_card_number,
    "EMAIL_ADDRESS": fake.email,
    "IBAN_CODE": fake.iban,
    "IP_ADDRESS": fake.ipv4_public,
    "PERSON": fake.name,
    "PHONE_NUMBER": fake.phone_number,
    "URL": fake.url,
    "CREDIT_CARD_RE": fake.credit_card_number,
    "UUID": fake.uuid4,
    "LOCATION": fake.city,
    "DATE_TIME": fake.date,
    "CRYPTO": cast(
        Callable[[], str],
        lambda _: "bc1"
        + "".join(fake.random_choices(string.ascii_lowercase + string.digits, length=26)),
    ),
    "NRP": cast(Callable[[], str], lambda _: str(fake.random_number(digits=8, fix_len=True))),
    "MEDICAL_LICENSE": cast(Callable[[], str], lambda _: fake.bothify(text="??######").upper()),
    # US-specific entities
    "US_BANK_NUMBER": fake.bban,
    "US_SSN": fake.ssn,
    "US_DRIVER_LICENSE": cast(
        Callable[[], str], lambda _: str(fake.random_number(digits=9, fix_len=True))
    ),
    "US_ITIN": cast(Callable[[], str], lambda _: fake.bothify(text="9##-7#-####")),
    "US_PASSPORT": cast(Callable[[], str], lambda _: fake.bothify(text="#####??").upper()),
    # UK-specific entities
    "UK_NHS": cast(Callable[[], str], lambda _: str(fake.random_number(digits=10, fix_len=True))),
    # Spain-specific entities
    "ES_NIF": cast(Callable[[], str], lambda _: fake.bothify(text="########?").upper()),
    # Italy-specific entities
    "IT_FISCAL_CODE": cast(
        Callable[[], str], lambda _: fake.bothify(text="??????##?##?###?").upper()
    ),
    "IT_DRIVER_LICENSE": cast(Callable[[], str], lambda _: fake.bothify(text="?A#######?").upper()),
    "IT_VAT_CODE": cast(Callable[[], str], lambda _: fake.bothify(text="IT???????????")),
    "IT_PASSPORT": cast(
        Callable[[], str], lambda _: str(fake.random_number(digits=9, fix_len=True))
    ),
    "IT_IDENTITY_CARD": cast(
        Callable[[], str],
        lambda _: lambda _: str(fake.random_number(digits=7, fix_len=True)),
    ),
    # Singapore-specific entities
    "SG_NRIC_FIN": cast(Callable[[], str], lambda _: fake.bothify(text="????####?").upper()),
    # Australia-specific entities
    "AU_ABN": cast(Callable[[], str], lambda _: str(fake.random_number(digits=11, fix_len=True))),
    "AU_ACN": cast(Callable[[], str], lambda _: str(fake.random_number(digits=9, fix_len=True))),
    "AU_TFN": cast(Callable[[], str], lambda _: str(fake.random_number(digits=9, fix_len=True))),
    "AU_MEDICARE": cast(
        Callable[[], str], lambda _: str(fake.random_number(digits=10, fix_len=True))
    ),
    # UAE-specific entities
    "AE_EMIRATES_ID": _fake_emirates_id,
    # India-specific entities
    "IN_DRIVING_LICENSE": _fake_indian_driving_license,
    "IN_BANK_ACCOUNT": cast(
        Callable[[], str], lambda: str(fake.random_number(digits=12, fix_len=True))
    ),
    "IN_IFSC": _fake_indian_ifsc,
    "IN_UPI": cast(Callable[[], str], lambda: fake.bothify(text="user####@okaxis")),
    "IN_TAN": _fake_indian_tan,
    # Japan-specific entities
    "JP_MY_NUMBER": _fake_jp_my_number,
    "JP_CORPORATE_NUMBER": _fake_jp_corporate_number,
    "JP_DRIVER_LICENSE": _fake_jp_driver_license,
    "JP_PASSPORT": cast(Callable[[], str], lambda: fake.bothify(text="??#######").upper()),
    "JP_RESIDENCE_CARD": cast(
        Callable[[], str], lambda: fake.bothify(text="??########??").upper()
    ),
    "JP_BASIC_PENSION": cast(
        Callable[[], str], lambda: fake.bothify(text="####-######")
    ),
    "JP_BANK_ACCOUNT": cast(
        Callable[[], str], lambda: str(fake.random_number(digits=7, fix_len=True))
    ),
    "JP_POSTAL_CODE": cast(
        Callable[[], str],
        lambda: fake.bothify(text="###-####"),
    ),
}


def get_fake_value(entity_type: str) -> str | None:
    if entity_type not in _entity_faker_map:
        return None

    return _entity_faker_map[entity_type]()
