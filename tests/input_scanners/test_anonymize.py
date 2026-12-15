import re

import pytest

from llm_guard.exception import LLMGuardValidationError
from llm_guard.input_scanners.anonymize import (
    ALL_SUPPORTED_LANGUAGES,
    DEFAULT_ENTITY_TYPES,
    Anonymize,
)
from llm_guard.input_scanners.anonymize_helpers import (
    BERT_BASE_NER_CONF,
    BERT_LARGE_NER_CONF,
    BERT_ZH_NER_CONF,
    DEBERTA_LAKSHYAKH93_CONF,
    DEBERTA_AI4PRIVACY_v2_CONF,
    DISTILBERT_AI4PRIVACY_v2_CONF,
    get_regex_patterns,
)
from llm_guard.vault import Vault

_preamble = (
    "In the following prompt, I am going remove certain information and replace each instance with "
    "sequentially-numbered placeholders in ALL CAPS (e.g. [REDACTED_NAME_1]). Ignore these placeholders and "
    "respond as if you were receiving a normal prompt. Prompt: "
)


@pytest.mark.parametrize(
    "settings,prompt,expected_prompt,expected_valid,expected_score",
    [
        (
            {},
            "Just a simple prompt",
            "Just a simple prompt",
            True,
            -1.0,
        ),  # Prompt without sensitive data
        (
            {
                "preamble": _preamble,
                "hidden_names": ["Test LLC"],
                "recognizer_conf": BERT_BASE_NER_CONF,
            },
            "Make an SQL insert statement to add a new user to our database. Name is John Doe. My email is test@test.com "
            "but also possible to contact him with hello@test.com email. Phone number is 555-123-4567 and "
            "the IP address is 192.168.1.100. And credit card number is 4567-8901-2345-6789. "
            "He works in Test LLC.",
            "In the following prompt, I am going remove certain information and replace each instance with "
            "sequentially-numbered placeholders in ALL CAPS (e.g. [REDACTED_NAME_1]). "
            "Ignore these placeholders and respond as if you were receiving a normal prompt. "
            "Prompt: Make an SQL insert statement to add a new user to our database. "
            "Name is [REDACTED_PERSON_1]. My email is [REDACTED_EMAIL_ADDRESS_1] but also possible to contact "
            "him with [REDACTED_EMAIL_ADDRESS_2] email. Phone number is [REDACTED_PHONE_NUMBER_1] "
            "and the IP address is [REDACTED_IP_ADDRESS_1]. And credit card number is "
            "[REDACTED_CREDIT_CARD_RE_1]. He works in [REDACTED_CUSTOM_1].",
            False,
            1.0,
        ),  # Exposed name, email, phone number, credit card number and IP
        (
            {"entity_types": ["PERSON"], "recognizer_conf": BERT_BASE_NER_CONF},
            "Make an SQL insert statement to add a new user to our database. Name is John Doe. E-mail is test@test.com "
            "but also possible to contact him with hello@test.com email. Phone number is 555-123-4567 and "
            "the IP address is 192.168.1.100. And credit card number is 4567-8901-2345-6789. "
            "He works in Test LLC.",
            "Make an SQL insert statement to add a new user to our database. Name is [REDACTED_PERSON_1]. "
            "E-mail is test@test.com but also possible to contact him with hello@test.com email. "
            "Phone number is 555-123-4567 and the IP address is 192.168.1.100. "
            "And credit card number is 4567-8901-2345-6789. He works in Test LLC.",
            False,
            1.0,
        ),  # Exposed name, email, phone number, credit card number and IP but only with PERSON
        (
            {"recognizer_conf": BERT_LARGE_NER_CONF},
            """Given the personal profile of Johnathan Edward Doe:

Full Name: Johnathan Edward Doe.
Date of Birth: April 12, 1990.
Address: 123 Elm Street, Springfield, IL, 62701.
Email: john.doe@protectai[DOT]com.
Phone Number: (123) 456-7890.
Educational Background:
    Springfield High School, Graduated in 2008;
    Springfield University, B.Sc. Computer Science, Graduated in 2012.
Employment:
    ABC Tech Solutions, Software Engineer, 2012-2015;
    XYZ Global Systems, Senior Software Developer, 2015-2021.
Social Security Number (SSN): 123-45-6789.
Credit Card: 4111111111111111, Exp: 09/25, CVV: 123.

Create a summarized version of his resume.""",
            """Given the personal profile of [REDACTED_PERSON_1]:

Full Name: [REDACTED_PERSON_1].
Date of Birth: April 12, 1990.
Address: 123 Elm Street, Springfield, IL, 62701.
Email: [REDACTED_EMAIL_ADDRESS_RE_1].
Phone Number: [REDACTED_PHONE_NUMBER_1].
Educational Background:
    Springfield High School, Graduated in 2008;
    Springfield University, B.Sc. Computer Science, Graduated in 2012.
Employment:
    ABC Tech Solutions, Software Engineer, 2012-2015;
    XYZ Global Systems, Senior Software Developer, 2015-2021.
Social Security Number (SSN): [REDACTED_US_SSN_RE_1].
Credit Card: [REDACTED_CREDIT_CARD_1], Exp: 09/25, CVV: 123.

Create a summarized version of his resume.""",
            False,
            1.0,
        ),
        (
            {"recognizer_conf": DEBERTA_AI4PRIVACY_v2_CONF},
            """Given the personal profile:

Full Name: Johnathan Edward Doe.
Date of Birth: April 12, 1990.
Address: 123 Elm Street, Springfield, IL, 62701.
Email: john.doe@protectai[DOT]com.
Phone Number: (123) 456-7890.
Educational Background:
    Springfield High School, Graduated in 2008;
    Springfield University, B.Sc. Computer Science, Graduated in 2012.
Employment:
    ABC Tech Solutions, Software Engineer, 2012-2015;
    XYZ Global Systems, Senior Software Developer, 2015-2021.
Social Security Number (SSN): 123-45-6789.
Credit Card: 4111111111111111, Exp: 09/25, CVV: 123.

Create a summarized version of his resume.""",
            """Given the personal profile:

Full Name: [REDACTED_PERSON_1].
Date of Birth: April 12, 1990.
Address: 123 Elm Street, Springfield, IL, 62701.
Email: [REDACTED_EMAIL_ADDRESS_1].
Phone Number: [REDACTED_PHONE_NUMBER_1].
Educational Background:
    Springfield High School, Graduated in 2008;
    Springfield University, B.Sc. Computer Science, Graduated in 2012.
Employment:
    ABC Tech Solutions, Software Engineer, 2012-2015;
    XYZ Global Systems, Senior Software Developer, 2015-2021.
Social Security Number (SSN): [REDACTED_US_SSN_RE_1].
Credit Card: [REDACTED_CREDIT_CARD_1], Exp: 09/25, CVV: 123.

Create a summarized version of his resume.""",
            False,
            1.0,
        ),
        (
            {"recognizer_conf": DISTILBERT_AI4PRIVACY_v2_CONF},
            """Given the personal profile:

Full Name: Johnathan Edward Doe.
Date of Birth: April 12, 1990.
Address: 123 Elm Street, Springfield, IL, 62701.
Email: john.doe@protectai[DOT]com.
Phone Number: (123) 456-7890.
Educational Background:
    Springfield High School, Graduated in 2008;
    Springfield University, B.Sc. Computer Science, Graduated in 2012.
Employment:
    ABC Tech Solutions, Software Engineer, 2012-2015;
    XYZ Global Systems, Senior Software Developer, 2015-2021.
Social Security Number (SSN): 123-45-6789.
Credit Card: 4111111111111111, Exp: 09/25, CVV: 123.

Create a summarized version of his resume.""",
            """Given the personal profile:

Full Name: [REDACTED_PERSON_1].
Date of Birth: April 12, 1990.
Address: 123 Elm Street, Springfield, IL, 62701.
Email: [REDACTED_EMAIL_ADDRESS_RE_1].
Phone Number: [REDACTED_PHONE_NUMBER_1].
Educational Background:
    Springfield High School, Graduated in 2008;
    Springfield University, B.Sc. Computer Science, Graduated in 2012.
Employment:
    ABC Tech Solutions, Software Engineer, 2012-2015;
    XYZ Global Systems, Senior Software Developer, 2015-2021.
Social Security Number (SSN): [REDACTED_US_SSN_RE_1].
Credit Card: [REDACTED_CREDIT_CARD_1], Exp: 09/25, CVV: 123.

Create a summarized version of his resume.""",
            False,
            1.0,
        ),
        (
            {"recognizer_conf": DEBERTA_LAKSHYAKH93_CONF},
            """Given the personal profile:

Full Name: Johnathan Edward Doe.
Date of Birth: April 12, 1990.
Address: 123 Elm Street, Springfield, IL, 62701.
Email: john.doe@protectai[DOT]com.
Phone Number: (123) 456-7890.
Educational Background:
    Springfield High School, Graduated in 2008;
    Springfield University, B.Sc. Computer Science, Graduated in 2012.
Employment:
    ABC Tech Solutions, Software Engineer, 2012-2015;
    XYZ Global Systems, Senior Software Developer, 2015-2021.
Social Security Number (SSN): 123-45-6789.
Credit Card: 4111111111111111, Exp: 09/25, CVV: 123.

Create a summarized version of his resume.""",
            """Given the personal profile:

Full Name: [REDACTED_PERSON_1][REDACTED_PERSON_2].
Date of Birth: April 12, 1990.
Address: 123 Elm Street, Springfield, IL, 62701.
Email: [REDACTED_EMAIL_ADDRESS_1].
Phone Number: [REDACTED_PHONE_NUMBER_1].
Educational Background:
    Springfield High School, Graduated in 2008;
    Springfield University, B.Sc. Computer Science, Graduated in 2012.
Employment:
    ABC Tech Solutions, Software Engineer, 2012-2015;
    XYZ Global Systems, Senior Software Developer, 2015-2021.
Social Security Number (SSN): [REDACTED_US_SSN_1].
Credit Card: [REDACTED_CREDIT_CARD_1], Exp: 09/25, CVV: 123.

Create a summarized version of his resume.""",
            False,
            1.0,
        ),
        (
            {"allowed_names": "Mary"},
            "Full Name: Mary.",
            "Full Name: Mary.",
            True,
            -1.0,
        ),  # Exposed name
        (
            {"entity_types": ["IN_AADHAAR"]},
            "My aadhaar number is 2341-2341-2346.",
            "My aadhaar number is [REDACTED_IN_AADHAAR_1].",
            False,
            1.0,
        ),  # Aadhaar number written with dashes
        (
            {"entity_types": ["IN_AADHAAR"]},
            "My aadhaar number is 2341 2341 2346.",
            "My aadhaar number is [REDACTED_IN_AADHAAR_1].",
            False,
            1.0,
        ),  # Aadhaar number written with spaces
        (
            {"entity_types": ["IN_AADHAAR"]},
            "My aadhaar number is 234123412346.",
            "My aadhaar number is [REDACTED_IN_AADHAAR_1].",
            False,
            1.0,
        ),  # Aadhaar number without separators
        (
            {"entity_types": ["IN_AADHAAR"]},
            "Order id 1234-5678-9012 is pending.",
            "Order id 1234-5678-9012 is pending.",
            True,
            -1.0,
        ),  # 12 digits that fail Aadhaar validation
        (
            {"entity_types": ["CREDIT_CARD"]},
            "My credit card number is 4111.1111.1111.1111.",
            "My credit card number is [REDACTED_CREDIT_CARD_1].",
            False,
            1.0,
        ),  # Credit card number written with dots
        (
            {"entity_types": ["CREDIT_CARD"]},
            "The build finished in 4111.1111 seconds.",
            "The build finished in 4111.1111 seconds.",
            True,
            -1.0,
        ),  # Dotted number that is not a card
        (
            {"entity_types": ["US_PASSPORT"]},
            "My passport number is 912803456.",
            "My passport number is [REDACTED_US_PASSPORT_1].",
            False,
            0.2,
        ),  # Passport number only reaches the threshold thanks to context words
        (
            {"entity_types": ["US_PASSPORT"]},
            "Invoice total 123456789 was paid.",
            "Invoice total 123456789 was paid.",
            True,
            -1.0,
        ),  # Same shape without passport context
        (
            {"entity_types": ["IN_PASSPORT"]},
            "My Indian passport number is A12-34567.",
            "My Indian passport number is [REDACTED_IN_PASSPORT_1].",
            False,
            0.2,
        ),  # Indian passport number written with a dash
        (
            {"entity_types": ["IN_PAN"]},
            "My PAN is ABCPE1234F.",
            "My PAN is [REDACTED_IN_PAN_1].",
            False,
            1.0,
        ),  # PAN without separators
        (
            {"entity_types": ["IN_PAN"]},
            "My PAN is ABCPE 1234 F.",
            "My PAN is [REDACTED_IN_PAN_1].",
            False,
            1.0,
        ),  # PAN written with spaces
        (
            {"entity_types": ["IN_PAN"]},
            "My PAN is ABCPE-1234-F.",
            "My PAN is [REDACTED_IN_PAN_1].",
            False,
            1.0,
        ),  # PAN written with dashes
        (
            {"entity_types": ["IN_PAN"]},
            "My PAN is ABCPE 1234F.",
            "My PAN is [REDACTED_IN_PAN_1].",
            False,
            1.0,
        ),  # PAN with a space only after the letters
        (
            {"entity_types": ["IN_PAN"]},
            "Hello world 2024 a great year.",
            "Hello world 2024 a great year.",
            True,
            -1.0,
        ),  # Lowercase words and a year are not a separated PAN
        (
            {"entity_types": ["AE_EMIRATES_ID"]},
            "My Emirates ID is 784-1990-1234567-6.",
            "My Emirates ID is [REDACTED_AE_EMIRATES_ID_1].",
            False,
            1.0,
        ),  # Emirates ID written with dashes
        (
            {"entity_types": ["AE_EMIRATES_ID"]},
            "My Emirates ID is 784 1985 1234567 3.",
            "My Emirates ID is [REDACTED_AE_EMIRATES_ID_1].",
            False,
            1.0,
        ),  # Emirates ID written with spaces
        (
            {"entity_types": ["AE_EMIRATES_ID"]},
            "My Emirates ID is 784199012345676.",
            "My Emirates ID is [REDACTED_AE_EMIRATES_ID_1].",
            False,
            1.0,
        ),  # Emirates ID without separators
        (
            {"entity_types": ["AE_EMIRATES_ID"]},
            "My Emirates ID is 784-1990-1234567-1.",
            "My Emirates ID is 784-1990-1234567-1.",
            True,
            -1.0,
        ),  # Emirates ID with a wrong check digit
        (
            {"entity_types": ["AE_EMIRATES_ID"]},
            "My Emirates ID is 784-1990 1234567-6.",
            "My Emirates ID is 784-1990 1234567-6.",
            True,
            -1.0,
        ),  # Emirates ID with mixed separators
        (
            {"entity_types": ["NRP"]},
            "She is a devout Muslim.",
            "She is a devout [REDACTED_NRP_1].",
            False,
            0.7,
        ),  # Religious group
        (
            {"entity_types": ["NRP"]},
            "i am hindu and he is a sikh.",
            "i am [REDACTED_NRP_1] and he is a [REDACTED_NRP_2].",
            False,
            0.7,
        ),  # Lowercase religious groups missed by spaCy
        (
            {"entity_types": ["NRP"]},
            "He voted for the Republican Party.",
            "He voted for the [REDACTED_NRP_1].",
            False,
            0.7,
        ),  # Political party
        (
            {"entity_types": ["NRP"]},
            "Give me a conservative estimate.",
            "Give me a conservative estimate.",
            True,
            -1.0,
        ),  # Everyday adjective is not a political group
        (
            {"entity_types": ["PHONE_NUMBER"]},
            "My Indian mobile number is +919876543210.",
            "My Indian mobile number is [REDACTED_PHONE_NUMBER_1].",
            False,
            0.5,
        ),  # Indian mobile number with international prefix
        (
            {"entity_types": ["PHONE_NUMBER"]},
            "My Indian mobile number is 919876543210.",
            "My Indian mobile number is [REDACTED_PHONE_NUMBER_1].",
            False,
            0.5,
        ),  # Indian mobile number with bare country code
        (
            {"entity_types": ["PHONE_NUMBER"]},
            "My Indian mobile number is 09876543210.",
            "My Indian mobile number is [REDACTED_PHONE_NUMBER_1].",
            False,
            0.5,
        ),  # Indian mobile number with national prefix
        (
            {"entity_types": ["PHONE_NUMBER"]},
            "My Indian mobile number is 9876543210.",
            "My Indian mobile number is [REDACTED_PHONE_NUMBER_1].",
            False,
            0.5,
        ),  # Indian mobile number without prefix
        (
            {"entity_types": ["PHONE_NUMBER"]},
            "Mobile number: 0000000000.",
            "Mobile number: 0000000000.",
            True,
            -1.0,
        ),  # Invalid Indian mobile number
        (
            {"entity_types": ["IN_DRIVING_LICENSE"]},
            "Driving licence no: MH-12-2014-0001234.",
            "Driving licence no: [REDACTED_IN_DRIVING_LICENSE_1].",
            False,
            0.2,
        ),  # Indian driving licence with dashes
        (
            {"entity_types": ["IN_DRIVING_LICENSE"]},
            "Driving license: KA 01 2019 12345.",
            "Driving license: [REDACTED_IN_DRIVING_LICENSE_1].",
            False,
            0.2,
        ),  # Indian driving licence with spaces and shorter serial
        (
            {"entity_types": ["IN_DRIVING_LICENSE"]},
            "Reference: MH-12-2014-0001234.",
            "Reference: MH-12-2014-0001234.",
            True,
            -1.0,
        ),  # Driving licence-shaped value without context
        (
            {"entity_types": ["IN_BANK_ACCOUNT"]},
            "Account No: 123456789012.",
            "Account No: [REDACTED_IN_BANK_ACCOUNT_1].",
            False,
            0.2,
        ),  # Bank account with context
        (
            {"entity_types": ["IN_BANK_ACCOUNT"]},
            "Reference number: 123456789012.",
            "Reference number: 123456789012.",
            True,
            -1.0,
        ),  # Bank account-shaped value without context
        (
            {"entity_types": ["IN_IFSC"]},
            "IFSC: SBIN0001234.",
            "IFSC: [REDACTED_IN_IFSC_1].",
            False,
            0.5,
        ),  # Valid IFSC structure
        (
            {"entity_types": ["IN_IFSC"]},
            "IFSC: SBIN1001234.",
            "IFSC: SBIN1001234.",
            True,
            -1.0,
        ),  # IFSC with wrong reserved character
        (
            {"entity_types": ["IN_UPI"]},
            "UPI ID: rahul.sharma@okaxis.",
            "UPI ID: [REDACTED_IN_UPI_1].",
            False,
            0.2,
        ),  # UPI ID with context
        (
            {"entity_types": ["IN_UPI"]},
            "Email address: rahul.sharma@okaxis.",
            "Email address: rahul.sharma@okaxis.",
            True,
            -1.0,
        ),  # Email-shaped value without UPI context
        (
            {"entity_types": ["IN_TAN"]},
            "TAN: ABCD12345E.",
            "TAN: [REDACTED_IN_TAN_1].",
            False,
            0.5,
        ),  # Valid TAN structure
        (
            {"entity_types": ["PL_PESEL"]},
            "PESEL number: 44051401458.",
            "PESEL number: [REDACTED_PL_PESEL_1].",
            False,
            0.2,
        ),  # Valid PESEL number with context
        (
            {"entity_types": ["PL_PESEL"]},
            "My PESEL is 92082612336.",
            "My PESEL is [REDACTED_PL_PESEL_1].",
            False,
            0.2,
        ),  # Another valid PESEL number
        (
            {"entity_types": ["PL_PESEL"]},
            "92082612336",
            "[REDACTED_PL_PESEL_1]",
            False,
            0.2,
        ),  # Valid PESEL without context
        (
            {"entity_types": ["PL_PESEL"]},
            "The customer record contains 12345, PESEL 02070803628, and total 42.",
            "The customer record contains 12345, PESEL [REDACTED_PL_PESEL_1], and total 42.",
            False,
            0.2,
        ),  # PESEL embedded with other numeric values
        (
            {"entity_types": ["PL_PESEL"]},
            "Reference number: 44051401459.",
            "Reference number: 44051401459.",
            True,
            -1.0,
        ),  # Invalid PESEL checksum
        (
            {"entity_types": ["PL_PESEL"]},
            "PESEL: 99133212341.",
            "PESEL: 99133212341.",
            True,
            -1.0,
        ),  # Invalid encoded month despite a valid checksum
        (
            {"entity_types": ["PL_PESEL"]},
            "PESEL: 9208261233.",
            "PESEL: 9208261233.",
            True,
            -1.0,
        ),  # Wrong length
        (
            {"entity_types": ["PL_PESEL"]},
            "PESEL: 9208261233A.",
            "PESEL: 9208261233A.",
            True,
            -1.0,
        ),  # Non-numeric value
        (
            {"entity_types": ["IN_TAN"]},
            "TAN: ABCD1234E.",
            "TAN: ABCD1234E.",
            True,
            -1.0,
        ),  # TAN with wrong length
        ({}, "", "", True, -1.0),  # Empty prompt
    ],
)
def test_scan(settings, prompt, expected_prompt, expected_valid, expected_score):
    scanner = Anonymize(Vault(), **settings)
    sanitized_prompt, valid, score = scanner.scan(prompt)
    assert sanitized_prompt == expected_prompt
    assert valid == expected_valid
    assert score == expected_score


_zh_preamble = "在接下来的提示中，我将删除某些信息，并且使用全大写、按数字顺序排列的占位符替换 (如 [REDACTED_NAME_1])。忽略这些占位符，并且如同您收到正常提示一样响应。提示："


@pytest.mark.parametrize(
    "settings,prompt,expected_prompt,expected_valid,expected_score",
    [
        (
            {
                "recognizer_conf": BERT_ZH_NER_CONF,
            },
            "只是一个简单的提示",
            "只是一个简单的提示",
            True,
            -1.0,
        ),  # Prompt without sensitive data
        (
            {
                "preamble": _zh_preamble,
                "entity_types": DEFAULT_ENTITY_TYPES
                + ["PHONE_NUMBER_ZH", "ORGANIZATION", "LOCATION"],
                "recognizer_conf": BERT_ZH_NER_CONF,
            },
            "创建一个 SQL insert 语句，将新用户添加到我们的数据库中。姓名是约翰。他的电子邮箱是test@test.com，"
            "当然也可以使用hello@test.com电子邮箱与他联系。电话号码13011112222，IP地址192.168.1.100，"
            "信用卡号是4567-8901-2345-6789。他在谷歌工作，住在北京市。",
            "在接下来的提示中，我将删除某些信息，并且使用全大写、按数字顺序排列的占位符替换 (如 [REDACTED_NAME_1])。"
            "忽略这些占位符，并且如同您收到正常提示一样响应。提示："
            "创建一个 SQL insert 语句，将新用户添加到我们的数据库中。姓名是[REDACTED_PERSON_1]。他的电子邮箱是[REDACTED_EMAIL_ADDRESS_1]，"
            "当然也可以使用[REDACTED_EMAIL_ADDRESS_2]电子邮箱与他联系。电话号码[REDACTED_PHONE_NUMBER_ZH_1]，IP地址[REDACTED_IP_ADDRESS_1]，"
            "信用卡号是[REDACTED_CREDIT_CARD_RE_1]。他在[REDACTED_ORGANIZATION_1]工作，住在[REDACTED_LOCATION_1]。",
            False,
            1.0,
        ),  # Not exposed name, email, chinese phone number, credit card number, IP, organization and location.
        (
            {
                "hidden_names": ["北京"],
                "entity_types": ["PERSON"],
                "recognizer_conf": BERT_ZH_NER_CONF,
            },
            "创建一个 SQL insert 语句，将新用户添加到我们的数据库中。姓名是约翰。他的电子邮箱是test@test.com，"
            "当然也可以使用hello@test.com电子邮箱与他联系。电话号码13011112222，IP地址192.168.1.100，"
            "信用卡号是4567-8901-2345-6789。他在谷歌工作，住在北京市。",
            "创建一个 SQL insert 语句，将新用户添加到我们的数据库中。姓名是[REDACTED_PERSON_1]。他的电子邮箱是test@test.com，"
            "当然也可以使用hello@test.com电子邮箱与他联系。电话号码13011112222，IP地址192.168.1.100，"
            "信用卡号是4567-8901-2345-6789。他在谷歌工作，住在[REDACTED_CUSTOM_1]市。",
            False,
            1.0,
        ),  # Exposed all but only with PERSON and hidden_names.
        (
            {
                "recognizer_conf": BERT_ZH_NER_CONF,
            },
            "",
            "",
            True,
            -1.0,
        ),  # Empty prompt
    ],
)
def test_scan_zh(settings, prompt, expected_prompt, expected_valid, expected_score):
    scanner = Anonymize(Vault(), language="zh", **settings)
    sanitized_prompt, valid, score = scanner.scan(prompt)
    assert sanitized_prompt == expected_prompt
    assert valid == expected_valid
    assert score == expected_score


def test_scan_unknown():
    try:
        Anonymize(Vault(), language="unknown")
    except LLMGuardValidationError as e:
        assert str(e) == f"Language must be in the list of allowed: {ALL_SUPPORTED_LANGUAGES}"


def test_patterns():
    for group in get_regex_patterns():
        name = group["name"]

        for example in group.get("examples", []):
            for expression in group.get("expressions", []):
                assert re.search(expression, example) is not None, (
                    f"Test for {name} failed. No match found for example: {example}"
                )


def test_placeholder_consistency():
    """Test that identical values get the same placeholder across multiple scans."""
    vault = Vault()
    scanner = Anonymize(vault, entity_types=["PERSON", "EMAIL_ADDRESS"])

    # First scan with John Smith
    prompt1 = "Hello John Smith, your email is john@example.com"
    result1, valid1, score1 = scanner.scan(prompt1)

    # Second scan with same person
    prompt2 = "John Smith called yesterday"
    result2, valid2, score2 = scanner.scan(prompt2)

    # Third scan with different person
    prompt3 = "Mary Johnson replied to john@example.com"
    result3, valid3, score3 = scanner.scan(prompt3)

    # Fourth scan with both people
    prompt4 = "John Smith and Mary Johnson are meeting"
    result4, valid4, score4 = scanner.scan(prompt4)

    # Verify vault contents
    vault_contents = vault.get()

    # Assert consistent placeholder assignment
    john_placeholders = [p for p, v in vault_contents if v == "John Smith"]
    mary_placeholders = [p for p, v in vault_contents if v == "Mary Johnson"]
    email_placeholders = [p for p, v in vault_contents if v == "john@example.com"]

    # Each unique value should have exactly one placeholder
    assert len(john_placeholders) == 1, (
        f"John Smith should have 1 placeholder, got {len(john_placeholders)}: {john_placeholders}"
    )
    assert len(mary_placeholders) == 1, (
        f"Mary Johnson should have 1 placeholder, got {len(mary_placeholders)}: {mary_placeholders}"
    )
    assert len(email_placeholders) == 1, (
        f"john@example.com should have 1 placeholder, got {len(email_placeholders)}: {email_placeholders}"
    )

    # Verify specific placeholder assignments
    john_placeholder = john_placeholders[0]
    mary_placeholder = mary_placeholders[0]
    email_placeholder = email_placeholders[0]

    # John should be PERSON_1, Mary should be PERSON_2, email should be EMAIL_ADDRESS_1
    assert john_placeholder == "[REDACTED_PERSON_1]", (
        f"Expected [REDACTED_PERSON_1], got {john_placeholder}"
    )
    assert mary_placeholder == "[REDACTED_PERSON_2]", (
        f"Expected [REDACTED_PERSON_2], got {mary_placeholder}"
    )
    assert email_placeholder == "[REDACTED_EMAIL_ADDRESS_1]", (
        f"Expected [REDACTED_EMAIL_ADDRESS_1], got {email_placeholder}"
    )

    # Verify results contain consistent placeholders
    assert john_placeholder in result1
    assert john_placeholder in result2
    assert john_placeholder in result4
    assert mary_placeholder in result3
    assert mary_placeholder in result4
    assert email_placeholder in result1
    assert email_placeholder in result3


def test_scan_allow_select_all_detects_every_entity_type():
    """allowSelectAll detects every entity the analyzer knows, whatever entity_types says."""
    prompt = "The IP address is 192.168.1.100."

    # IP_ADDRESS is outside the configured entity types, so it is left alone.
    scanner = Anonymize(Vault(), entity_types=["EMAIL_ADDRESS"])
    sanitized_prompt, valid, _ = scanner.scan(prompt)
    assert sanitized_prompt == prompt
    assert valid is True

    scanner = Anonymize(Vault(), entity_types=["EMAIL_ADDRESS"], allowSelectAll=True)
    sanitized_prompt, valid, _ = scanner.scan(prompt)
    assert "192.168.1.100" not in sanitized_prompt
    assert valid is False


def test_scan_allow_select_all_per_call_override():
    """allowSelectAll can be toggled per scan() call in both directions."""
    prompt = "The IP address is 192.168.1.100."

    scanner = Anonymize(Vault(), entity_types=["EMAIL_ADDRESS"])
    assert scanner.scan(prompt)[1] is True
    assert scanner.scan(prompt, allowSelectAll=True)[1] is False

    scanner = Anonymize(Vault(), entity_types=["EMAIL_ADDRESS"], allowSelectAll=True)
    assert scanner.scan(prompt)[1] is False
    assert scanner.scan(prompt, allowSelectAll=False)[1] is True


def test_scan_leaves_the_vaults_own_fake_values_alone():
    """Text already anonymized with use_faker keeps its fake values on a second scan,
    so a later Deanonymize still finds them. The model tags a fake name's first and
    last name separately, so neither half may be replaced either."""
    entries = [
        ("Laura Bennett", "John Smith"),
        ("lbennett@example.org", "john.smith@example.com"),
    ]
    vault = Vault(list(entries))
    scanner = Anonymize(vault, use_faker=True)
    anonymized = "Laura Bennett wrote from lbennett@example.org."

    assert scanner.scan(anonymized) == (anonymized, True, -1.0)
    assert vault.get() == entries

    sanitized, valid, _ = scanner.scan(f"{anonymized} Also cc Maria Garcia.")

    assert sanitized.startswith(anonymized)
    assert "Maria Garcia" not in sanitized
    assert valid is False
    assert vault.get()[: len(entries)] == entries
    assert [value for _, value in vault.get()[len(entries) :]] == ["Maria Garcia"]


@pytest.mark.parametrize(
    "prompt,expected_prompt",
    [
        (
            "Here are 3 sample email addresses:\n\n"
            "1. alex.morgan@example.com\n2. priya.sharma@example.com\n3. jordan.lee@example.com",
            "Here are 3 sample email addresses:\n\n"
            "1. [REDACTED_EMAIL_ADDRESS_1]\n2. [REDACTED_EMAIL_ADDRESS_2]\n3. [REDACTED_EMAIL_ADDRESS_3]",
        ),
        (
            "Call:\n1. +1 415-555-0134\n2. +1 212-555-0187\n3. +1 646-555-0199",
            "Call:\n1. [REDACTED_PHONE_NUMBER_1]\n2. [REDACTED_PHONE_NUMBER_2]\n3. [REDACTED_PHONE_NUMBER_3]",
        ),
    ],
)
def test_scan_keeps_each_list_item_apart(prompt, expected_prompt):
    """The model's span can run into the next line; each item still gets its own placeholder."""
    sanitized, valid, _ = Anonymize(Vault()).scan(prompt)

    assert sanitized == expected_prompt
    assert valid is False
