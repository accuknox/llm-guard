import random
import time
from importlib import import_module

import pytest
import spacy
from presidio_analyzer import (
    EntityRecognizer,
    PatternRecognizer,
    RecognizerRegistry,
    RecognizerResult,
)
from presidio_analyzer.nlp_engine import SpacyNlpEngine

from llm_guard.input_scanners.anonymize import Anonymize
from llm_guard.input_scanners.anonymize_helpers.analyzer import _add_recognizers
from llm_guard.input_scanners.anonymize_helpers.predefined_recognizers import (
    _get_predefined_recognizers,
)
from llm_guard.input_scanners.anonymize_helpers.predefined_recognizers.credit_card_recognizer import (
    CreditCardRecognizer,
)
from llm_guard.input_scanners.anonymize_helpers.predefined_recognizers.jp_additional_recognizers import (
    JpAddressRecognizer,
    JpConfidentialClassificationRecognizer,
    JpCreditCardJcbRecognizer,
    JpCreditCardRecognizer,
    JpDisabilityCertificateRecognizer,
    JpEmploymentInsuranceNumberRecognizer,
    JpEraDateRecognizer,
    JpHealthInsuranceNumberRecognizer,
    JpHonorificFullNameRecognizer,
    JpInvoiceRegNumberRecognizer,
    JpMeishiBlockRecognizer,
    JpPatentApplicationNumberRecognizer,
    JpPhoneNumberRecognizer,
    JpSecurityClearanceMarkRecognizer,
    JpSocialInsuranceOfficeIdRecognizer,
    JpVehicleVinPlateRecognizer,
    JpYuchoAccountRecognizer,
    JpZenginBankRoutingRecognizer,
)
from llm_guard.input_scanners.anonymize_helpers.predefined_recognizers.jp_residence_card_recognizer import (
    JpResidenceCardRecognizer,
    JpSpecifiedResidenceCardRecognizer,
)
from llm_guard.input_scanners.anonymize_helpers.predefined_recognizers.phone_recognizer import (
    PhoneRecognizer,
)
from llm_guard.input_scanners.anonymize_helpers.regex_patterns import get_regex_patterns
from llm_guard.vault import Vault


def _results(
    recognizer: PatternRecognizer | JpMeishiBlockRecognizer, text: str, entity: str
) -> list[RecognizerResult]:
    return recognizer.analyze(text, entities=[entity])


def _spans(
    recognizer: PatternRecognizer
    | JpMeishiBlockRecognizer
    | JpPhoneNumberRecognizer
    | PhoneRecognizer,
    text: str,
) -> list[str]:
    return [
        text[result.start : result.end]
        for result in recognizer.analyze(text, entities=recognizer.supported_entities)
    ]


def test_health_insurance_insured_symbol_number_and_branch() -> None:
    recognizer = JpHealthInsuranceNumberRecognizer()
    for text, expected in (
        ("健康保険\n記号 1234\n番号 567890\n枝番 01", "記号 1234\n番号 567890\n枝番 01"),
        (
            "保険証の記号：東京１２ 番号：３４５ （枝番）００",
            "記号：東京１２ 番号：３４５ （枝番）００",
        ),
        ("被保険者 記号 12345678・番号 9", "記号 12345678・番号 9"),
        (
            "健康保険証の記号は1234、番号は567890、枝番は01です。",
            "記号は1234、番号は567890、枝番は01",
        ),
    ):
        results = _results(recognizer, text, "JP_HEALTH_INSURANCE_NUMBER")
        assert [text[r.start : r.end] for r in results] == [expected], text
        assert results[0].score == 0.85
    for text in (
        "記号 1234 番号 567890",
        "会員記号 A 番号 1234",
        "健康保険の番号 567890",
    ):
        assert _spans(recognizer, text) == [], text


def test_health_insurer_number_needs_checksum_and_label_or_insured_identifier() -> None:
    recognizer = JpHealthInsuranceNumberRecognizer()
    eight_digit = "38076014"  # MHLW's published checksum example.
    six_digit = "061234"
    insured = "記号 1234 番号 567890"

    for candidate in (eight_digit, six_digit):
        assert not recognizer.invalidate_result(candidate)
        assert _spans(recognizer, f"保険者番号 {candidate}") == [candidate]
        assert _spans(recognizer, f"健康保険 {candidate}") == []
        assert _spans(recognizer, f"雇用保険被保険者番号 {candidate}") == []
        results = _results(
            recognizer, f"保険者番号 {candidate} {insured}", "JP_HEALTH_INSURANCE_NUMBER"
        )
        assert sorted(r.score for r in results) == [0.85, 0.85]
        assert candidate in [f"保険者番号 {candidate} {insured}"[r.start : r.end] for r in results]

    for text, expected in (
        ("健康保険証の保険者番号：06131239 を入力してください。", "06131239"),
        ("被保険者証 保険者番号 131011 の国民健康保険です。", "131011"),
        ("insurer number 34270454 for my health insurance card.", "34270454"),
    ):
        assert _spans(recognizer, text) == [expected], text

    assert _spans(recognizer, "保険者番号 38076015") == []
    assert _spans(recognizer, f"保険者番号38076015です {insured}") == [insured]
    assert _spans(recognizer, f"保険者番号Ａ38076014です {insured}") == [insured]
    assert "３８０７６０１４" in _spans(recognizer, f"保険者番号３８０７６０１４ {insured}")
    assert _spans(recognizer, eight_digit) == []


def test_context_gated_bank_and_employment_identifiers() -> None:
    yucho = JpYuchoAccountRecognizer()
    assert (
        len(
            _results(
                yucho,
                "ゆうちょ銀行 記号 12345 番号 12345671",
                "JP_YUCHO_ACCOUNT",
            )
        )
        == 1
    )
    assert _results(yucho, "12345-12345678", "JP_YUCHO_ACCOUNT") == []
    assert _spans(yucho, "ゆうちょ銀行：０１２３４　ｰ　１２３") == ["０１２３４　ｰ　１２３"]
    assert _spans(yucho, "Japan Post Bank: 9900‑128‑0000011") == ["9900‑128‑0000011"]
    assert _spans(yucho, "Japan Post Bank: 9900‑127‑0000011") == []
    assert _spans(yucho, "ゆうちょ：12345-12345672") == []
    for text, expected in (
        (
            "ゆうちょ銀行 店名：〇一八（ゼロイチハチ） 店番：018 預金種目：普通 口座番号：1234567",
            "店名：〇一八（ゼロイチハチ） 店番：018 預金種目：普通 口座番号：1234567",
        ),
        ("ゆうちょ銀行 〇一九店 当座 0123456", "〇一九店 当座 0123456"),
    ):
        assert _spans(yucho, text) == [expected], text
    for text in (
        "ゆうちょ銀行 店番 018 当座 1234567",
        "ゆうちょ銀行 店名 〇一八 店番 028 普通 1234567",
        "店名 〇一八 普通 1234567",
    ):
        assert _spans(yucho, text) == [], text

    zengin = JpZenginBankRoutingRecognizer()
    assert (
        len(
            _results(
                zengin,
                "銀行コード 0001-001-1-1234567 口座番号",
                "JP_ZENGIN_BANK_ROUTING",
            )
        )
        == 1
    )
    assert _results(zengin, "0001-001-1-1234567", "JP_ZENGIN_BANK_ROUTING") == []
    assert _spans(zengin, "支店コード：９９９９−９９９−４−１２３４５６７です") == [
        "９９９９−９９９−４−１２３４５６７"
    ]
    assert _spans(zengin, "支店コード：9999-999-3-1234567") == []
    assert _spans(zengin, "bank code: 9999-999-9-1234567") == ["9999-999-9-1234567"]

    employment = JpEmploymentInsuranceNumberRecognizer()
    assert (
        len(
            _results(
                employment,
                "雇用保険被保険者番号 1234-567890-1",
                "JP_EMPLOYMENT_INSURANCE_NUMBER",
            )
        )
        == 1
    )
    assert _results(employment, "1234-567890-1", "JP_EMPLOYMENT_INSURANCE_NUMBER") == []
    assert _spans(employment, "雇用保険適用事業所番号：1234-567890-1") == []
    assert _spans(employment, "雇用保険番号：１２３４—５６７８９０—１です") == [
        "１２３４—５６７８９０—１"
    ]
    assert _spans(employment, "雇用保険番号：1234—567890—12") == []


def test_disability_certificate_requires_handbook_and_identifier_label() -> None:
    disability = JpDisabilityCertificateRecognizer()
    for text, expected in (
        ("身体障害者手帳 交付番号 第12345号", "12345"),
        ("障害者手帳の番号は123456です", "123456"),
        ("みどりの手帳 番号 A-1234", "A-1234"),
        ("身体障害者手帳番号：０１２３４５", "０１２３４５"),
        ("愛の手帳 No.98765", "98765"),
        ("精神障害者保健福祉手帳をお持ちの方は、手帳番号 123456 を記入", "123456"),
        ("手帳番号 123456 の身体障害者手帳", "123456"),
    ):
        assert _spans(disability, text) == [expected], text
    for text in (
        "身体障害者手帳 3級",
        "療育手帳　Ｂ２　案内",
        "障害者手帳 2024年に申請",
        "障害者手帳 3枚",
        "障害者手帳の番号は2024年に変わった",
        "身体障害者手帳の利用方法を読む。",
        "番号 123456",
        "障害者手帳について、お問い合わせ番号 123456",
        "障害者手帳の案内。手帳番号 123456",
    ):
        assert _spans(disability, text) == [], text


def test_address_structure_variants_and_prose_rejection() -> None:
    address = JpAddressRecognizer()
    address_text = "東京都架空市架空町1丁目2番3号"
    address_results = _results(address, address_text, "JP_ADDRESS")
    assert len(address_results) == 1
    assert address_results[0].score == 0.65
    assert _spans(address, address_text) == [address_text]
    full_width = "〒０００−００００　東京都架空市架空町１−２−３ 架空ビル ４０５号室"
    assert _spans(address, f"確認：{full_width}に送付") == [full_width]
    for text in (
        "北海道札幌市中央区北1条西2丁目",
        "京都府京都市中京区寺町通御池上る上本能寺前町488",
        "東京都千代田区霞が関一丁目1番2号",
    ):
        assert _spans(address, text) == [text]
    labeled = _results(address, "所在地：千代田区霞が関1-1-2", "JP_ADDRESS")
    assert [(r.start, r.score) for r in labeled] == [(4, 0.7)]
    assert _spans(address, "住所：札幌市中央区南3条西4丁目1-1") == ["札幌市中央区南3条西4丁目1-1"]
    assert _spans(address, "送付先：大阪市北区梅田３丁目１番１号") == [
        "大阪市北区梅田３丁目１番１号"
    ]
    for text in ("横浜市西区みなとみらい2-2-1", "港区芝公園4丁目2-8"):
        assert [r.score for r in _results(address, text, "JP_ADDRESS")] == [0.55], text
        assert _spans(address, text) == [text]
    for text in (
        "東京都の区の人口は増えた。",
        "東京都の港区に1号店を出す",
        "東京都港区に1号店を出す",
        "東京都港区では3号機の点検",
        "東京都の港区に店舗があります",
        "大阪市北区に店舗",
        "豊中市新千里東町1-1-1",
        "会議室は3-1-1です",
    ):
        assert _spans(address, text) == [], text


def test_classification_marks_require_document_marking_position() -> None:
    confidential = JpConfidentialClassificationRecognizer()
    assert len(_results(confidential, "社外秘", "JP_CONFIDENTIAL_CLASSIFICATION")) == 1
    assert _results(confidential, "秘書と秘密の話", "JP_CONFIDENTIAL_CLASSIFICATION") == []
    assert len(_results(confidential, "〔秘〕", "JP_CONFIDENTIAL_CLASSIFICATION")) == 1
    assert _spans(confidential, "㊙、【極秘文書】") == ["㊙", "【極秘文書】"]
    assert _spans(confidential, "機密性を見直した。 NotConfidential") == []
    for text, expected in (
        ("【社外秘】\n本資料は", ["社外秘"]),
        ("機密性3情報", ["機密性3情報"]),
        ("区分：機密性２情報", ["機密性２情報"]),
        ("要機密", ["要機密"]),
        ("社外秘・複製禁止", ["社外秘", "複製禁止"]),
        ("持出禁止\n配布禁止\n読後廃棄", ["持出禁止", "配布禁止", "読後廃棄"]),
        ("CONFIDENTIAL - internal draft", ["CONFIDENTIAL"]),
        ("INTERNAL USE ONLY\n本文", ["INTERNAL USE ONLY"]),
        ("【秘】", ["【秘】"]),
    ):
        assert _spans(confidential, text) == expected, text
    for text in (
        "社外秘の資料を送るのはNG",
        "極秘裏に進める",
        "社内限りの話ですが",
        "Confidential Computing is popular",
        "This is a CONFIDENTIAL document",
        "【社外秘】の資料",
        "取扱注意の案件です",
        "For internal use only, see the wiki",
    ):
        assert _spans(confidential, text) == [], text

    security = JpSecurityClearanceMarkRecognizer()
    assert len(_results(security, "特定秘密", "JP_SECURITY_CLEARANCE_MARK")) == 1
    for text, expected in (
        ("重要経済安保情報\n本文", ["重要経済安保情報"]),
        ("【特別防衛秘密】", ["特別防衛秘密"]),
        ("省秘", ["省秘"]),
        ("TOP SECRET", ["TOP SECRET"]),
    ):
        assert _spans(security, text) == expected, text
    assert [r.score for r in _results(security, "防衛秘密", "JP_SECURITY_CLEARANCE_MARK")] == [0.6]
    for text in (
        "特定秘密の保護に関する法律について",
        "防衛秘密の漏えい事件のニュース",
        "「特定秘密」の漏えい",
        "I watched Top Secret yesterday",
        "【秘】",
    ):
        assert _spans(security, text) == [], text


def test_honorific_names_exclude_generic_phrases_and_titles() -> None:
    honorific = JpHonorificFullNameRecognizer()
    assert _spans(honorific, "宛名：宇宙　花子 様") == ["宇宙　花子 様"]
    assert _spans(honorific, "宛名：営業部長 山田花子様") == ["山田花子様"]
    assert _spans(honorific, "山田太郎様、お世話になっております") == ["山田太郎様"]
    assert _spans(honorific, "御手洗花子様\nいつもお世話になっております") == ["御手洗花子様"]
    assert _spans(honorific, "部長 山田花子様") == ["山田花子様"]
    assert _spans(honorific, "鈴木 花子さん") == ["鈴木 花子さん"]
    for text in (
        "氏名：宇宙花子部長",
        "担当者：営業部長",
        "お客様から連絡がありました。",
        "宛名：お客様",
        "宛名：ご担当者様",
        "宛名：関係者各位",
        "宛名：取引先御中",
        "宛名：関係者様",
        "神様",
        "ご苦労様でした",
        "お疲れ様です",
        "皆様、こんにちは",
        "社長さん、どうも",
        "今日は山田さんと会議です",
    ):
        assert _spans(honorific, text) == [], text


def test_meishi_block_requires_person_organization_and_contact() -> None:
    meishi = JpMeishiBlockRecognizer()
    block = "㍿青空\r\n営業部 部長　宇宙 太郎\r\nＴＥＬ：０３－１２３４－５６７８"
    assert _spans(meishi, f"前置\r\n\r\n{block}\r\n\r\n後置") == [block]
    assert [r.score for r in _results(meishi, block, "JP_MEISHI_BLOCK")] == [0.85]
    signature = "宇宙 太郎\n株式会社サンプル\nsora@example.co.jp"
    assert _spans(meishi, f"本文です。\n-- \n{signature}") == [signature]
    unspaced = "宇宙太郎\nSample Co., Ltd.\nsora@example.co.jp"
    assert [r.score for r in _results(meishi, f"--\n{unspaced}", "JP_MEISHI_BLOCK")] == [0.75]
    with_address = "宇宙太郎\n株式会社サンプル\n東京都千代田区千代田1-1"
    assert _spans(meishi, with_address) == [with_address]
    for text in (
        "宇宙 太郎\n株式会社サンプル",
        "株式会社サンプル\n営業部\n部長",
        "総務部\n株式会社サンプル\n03-1234-5678",
        "株式会社青空\n営業部\n代表取締役",
        "株式会社青空\n営業部 部長\n総務部 課長",
        "株式会社青空\nTEL 03-1234-5678",
        "宇宙 太郎\nTEL 03-1234-5678",
        "株式会社青空では部長が各部と会議をした。",
        block + "\n" + "あ\n" * 14,
    ):
        assert _spans(meishi, text) == [], text


def test_zengin_routing_supports_labeled_and_named_transfer_formats() -> None:
    zengin = JpZenginBankRoutingRecognizer()
    for text, expected in (
        (
            "振込先：三井住友銀行(0009) 東京営業部(001) 普通 1234567",
            "三井住友銀行(0009) 東京営業部(001) 普通 1234567",
        ),
        (
            "銀行コード：０００５ 支店コード：００１ 当座 1234567",
            "銀行コード：０００５ 支店コード：００１ 当座 1234567",
        ),
        ("金融機関コード 0001 店番 001", "金融機関コード 0001 店番 001"),
        (
            "みずほ銀行 東京営業部 普通預金 口座番号 1234567",
            "みずほ銀行 東京営業部 普通預金 口座番号 1234567",
        ),
        ("振込先 0009-001-1-1234567", "0009-001-1-1234567"),
        (
            "銀行コード：0005 支店コード：001 口座番号：1234567",
            "銀行コード：0005 支店コード：001 口座番号：1234567",
        ),
        ("三菱UFJ銀行 本店 当座 7654321", "三菱UFJ銀行 本店 当座 7654321"),
    ):
        assert _spans(zengin, text) == [expected], text
    for text in (
        "銀行コード：0005",
        "2024 001 1 1234567",
        "全銀 0009-001-3-1234567",
        "注文番号 1234567",
    ):
        assert _spans(zengin, text) == [], text


def test_invoice_number_only_uses_corporate_checksum_as_a_boost() -> None:
    recognizer = JpInvoiceRegNumberRecognizer()

    result = _results(
        recognizer,
        "適格請求書登録番号 Ｔ８７００１１０００５９０１",
        "JP_INVOICE_REG_NUMBER",
    )
    assert len(result) == 1
    assert result[0].score == 0.85

    non_corporate = "1234567890123"
    result = _results(
        recognizer,
        f"インボイス登録番号 T{non_corporate}",
        "JP_INVOICE_REG_NUMBER",
    )
    assert len(result) == 1
    assert result[0].score == 0.65
    assert _spans(recognizer, "登録番号：ＡＴ1234567890123") == []
    assert _spans(recognizer, "T1234567890123") == []


def test_social_identifiers_era_dates_vehicle_and_patent() -> None:
    social = JpSocialInsuranceOfficeIdRecognizer()
    assert (
        len(
            _results(
                social,
                "労働保険番号 13-3-01-123456-000",
                "JP_SOCIAL_INSURANCE_OFFICE_ID",
            )
        )
        == 1
    )
    assert _spans(social, "労働保険番号：９９－３－０１－１２３４５６－０００") == []
    assert _spans(social, "雇用保険適用事業所番号：1234-567890-1") == ["1234-567890-1"]
    assert _spans(social, "雇用保険被保険者番号：1234-567890-1") == []
    assert _spans(social, "事業所整理記号：１２－ｶﾞｷ　事業所番号：１２３４５") == [
        "１２－ｶﾞｷ　事業所番号：１２３４５"
    ]

    era = JpEraDateRecognizer()
    assert len(_results(era, "生年月日：令和元年5月1日", "JP_DATE_OF_BIRTH")) == 1
    assert _results(era, "生年月日：令和元年2月30日", "JP_DATE_OF_BIRTH") == []
    assert _results(era, "令和元年5月1日", "JP_DATE_OF_BIRTH") == []
    assert _spans(era, "生年月日：㋿六年二月二十九日") == ["㋿六年二月二十九日"]
    assert _spans(era, "date of birth: Ｒ６．２．２９") == ["Ｒ６．２．２９"]
    assert _spans(era, "誕生日：平成三十一年五月一日") == []
    assert _spans(era, "誕生日：平成二十五年二月二十九日") == []
    assert _spans(era, "誕生日：明治五年１２月３日") == []
    assert _spans(era, "誕生日：明治六年１月１日") == ["明治六年１月１日"]
    assert _spans(era, "誕生日：平成二〇年三月二十九日") == ["平成二〇年三月二十九日"]
    assert _spans(era, "誕生日：平成二九十年二月一日") == []

    vehicle = JpVehicleVinPlateRecognizer()
    assert _results(vehicle, "VIN: AAAAAAAA1AAAAAAAA", "JP_VEHICLE_VIN_PLATE")[0].score == 0.85
    assert _results(vehicle, "VIN: AAAAAAAA0AAAAAAAA", "JP_VEHICLE_VIN_PLATE")[0].score == 0.7
    assert _results(vehicle, "AAAAAAAAAAAAAAAAA", "JP_VEHICLE_VIN_PLATE") == []
    assert _spans(vehicle, "VIN: AAAAAAAA0AAAAAAAI") == []
    plate = "品川　３ＡＸ　さ　１２−３４"
    assert _spans(vehicle, f"ナンバープレート：{plate}です") == [plate]
    assert _spans(vehicle, "license plate: 袖ケ浦 300 わ ・・・1") == ["袖ケ浦 300 わ ・・・1"]
    assert _spans(vehicle, "license plate: 架空 300 さ 12-34") == []
    assert _spans(vehicle, "license plate: 品川 300 お 12-34") == []
    assert _spans(vehicle, "license plate: 品川 3BQ さ 12-34") == []

    patent = JpPatentApplicationNumberRecognizer()
    assert len(_results(patent, "特願9999-123456", "JP_PATENT_APPLICATION_NUMBER")) == 1
    assert _results(patent, "2024-123456", "JP_PATENT_APPLICATION_NUMBER") == []
    assert _spans(patent, "特開平成９−１２３及びＰＣＴ／ＪＰ２０２４／１２３４５６") == [
        "特開平成９−１２３",
        "ＰＣＴ／ＪＰ２０２４／１２３４５６",
    ]
    assert _spans(patent, "特許第1234号と特願2024-1234567") == ["特許第1234号"]
    assert _spans(patent, "平成１１年特許願第１２３４５６号、PCT/JP00/12345") == [
        "平成１１年特許願第１２３４５６号",
        "PCT/JP00/12345",
    ]


def test_jcb_pattern_reuses_generic_credit_card_entity() -> None:
    recognizer = JpCreditCardRecognizer()
    generic_card = CreditCardRecognizer()
    assert _spans(generic_card, "カード番号 3528000000000007") == ["3528000000000007"]
    assert _spans(generic_card, "カード番号3528000000000007です") == []
    assert _spans(recognizer, "カード番号3528000000000007です") == ["3528000000000007"]
    candidate = "３５２８－００００−００００ｰ０００７"
    text = f"カード番号：{candidate}を確認"
    assert _spans(recognizer, text) == [candidate]
    results = _results(recognizer, text, "CREDIT_CARD")
    assert results[0].score == 0.85
    assert _spans(recognizer, candidate) == []
    assert _spans(recognizer, "カード番号：３５２８０００００００００００８") == []
    assert _spans(recognizer, "カード番号：３５２８０００００００００００７０") == []
    assert _spans(recognizer, "カード番号：Ａ３５２８０００００００００００７") == []


def test_jcb_entity_requires_card_context_and_rejects_other_number_labels() -> None:
    jcb = JpCreditCardJcbRecognizer()

    def scored(text: str) -> list[tuple[str, float]]:
        return [(text[r.start : r.end], r.score) for r in _results(jcb, text, "JP_CREDIT_CARD_JCB")]

    assert scored("JCB 3589 0000 0000 0003") == [("3589 0000 0000 0003", 0.85)]
    assert scored("カード番号 3528 0000 0000 0007 有効期限 12/28") == [
        ("3528 0000 0000 0007", 0.85)
    ]
    assert scored("有効期限 12/28\n３５２８ ００００ ００００ ０００７") == [
        ("３５２８ ００００ ００００ ０００７", 0.85)
    ]
    for text in (
        "3528-0000-0000-0008",  # Luhn failure
        "3590-0000-0000-0001",  # outside the JCB IIN range
        "4111 1111 1111 1111",  # Visa
        "注文番号 35280000000000070",  # 17-digit run
        "注文番号 3528000000000007",
        "会員番号 3528000000000007 (JCB)",
        "伝票番号 3528000000000007 クレジットカード",
    ):
        assert scored(text) == [], text
    # Bare numbers stay below the default 0.5 Anonymize threshold.
    assert scored("3528-0000-0000-0007") == [("3528-0000-0000-0007", 0.4)]
    # The generic CREDIT_CARD reuse still requires Japanese card context.
    assert _spans(JpCreditCardRecognizer(), "3528-0000-0000-0007") == []


@pytest.mark.parametrize(
    "text",
    [
        "3528-0000-0000-0007 shipped",
        "order no 3528 0000 0000 0007",
        "注文番号 3528000000000007",
        "please charge 3530 1113 3330 0000 today",
        "Member ID 3530111333300000",
    ],
)
def test_generic_credit_card_kept_when_jcb_scores_low_or_rejects(text: str) -> None:
    entities = ["CREDIT_CARD", "JP_CREDIT_CARD_JCB"]
    generic = CreditCardRecognizer()
    jcb_scores = [r.score for r in JpCreditCardJcbRecognizer().analyze(text, entities)]
    assert all(score < 0.5 for score in jcb_scores)
    assert [(r.entity_type, r.score) for r in generic.analyze(text, entities)] == [
        ("CREDIT_CARD", 1.0)
    ]


def test_generic_credit_card_steps_aside_when_jcb_reports_with_context() -> None:
    entities = ["CREDIT_CARD", "JP_CREDIT_CARD_JCB"]
    text = "JCBカード番号 3528-0000-0000-0007, Visa 4111 1111 1111 1111"
    assert [text[r.start : r.end] for r in CreditCardRecognizer().analyze(text, entities)] == [
        "4111 1111 1111 1111"
    ]
    assert _spans(JpCreditCardJcbRecognizer(), text) == ["3528-0000-0000-0007"]


def test_chinese_credit_card_reuse_keeps_generic_and_japanese_patterns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = RecognizerRegistry(supported_languages=["en", "zh"])
    get_recognizers = registry.get_recognizers

    def japanese_first_for_unordered_lookup(
        *, language: str, all_fields: bool = False, entities: list[str] | None = None
    ) -> list[EntityRecognizer]:
        recognizers = get_recognizers(language=language, all_fields=all_fields, entities=entities)
        if entities == ["CREDIT_CARD"]:
            return sorted(
                recognizers, key=lambda recognizer: recognizer.name != "JpCreditCardRecognizer"
            )
        return recognizers

    monkeypatch.setattr(registry, "get_recognizers", japanese_first_for_unordered_lookup)
    _add_recognizers(registry, get_regex_patterns(), [], ["en", "zh"])
    cards = get_recognizers(language="zh", entities=["CREDIT_CARD"])
    assert sorted(recognizer.name for recognizer in cards) == [
        "CreditCardRecognizer",
        "JpCreditCardRecognizer",
    ]


def test_aliases_and_registration_use_existing_entity_names() -> None:
    for language in ("en", "zh"):
        registered = _get_predefined_recognizers(language)
        assert JpHealthInsuranceNumberRecognizer in registered
        assert JpSecurityClearanceMarkRecognizer in registered
        assert JpCreditCardRecognizer in registered
        assert JpCreditCardJcbRecognizer in registered
        assert JpPhoneNumberRecognizer in registered
        assert JpSpecifiedResidenceCardRecognizer in registered

    residence = JpResidenceCardRecognizer()
    result = _results(residence, "特別永住者証明書 ＡＢ１２３４５６７８ＣＤ", "JP_RESIDENCE_CARD")[
        0
    ]
    assert result.score == 0.85
    assert _spans(residence, "特定在留カード ＡAB１２３４５６７８CDZ") == []


@pytest.mark.parametrize(
    "sample",
    [
        "070-1234-5678",
        "080-1234-5678",
        "090-1234-5678",
        "050-1234-5678",
        "0120-123-456",
        "0800-123-4567",
        "0570-123-456",
        "03-1234-5678",
        "+81 3 1234 5678",
    ],
)
def test_default_phone_recognizers_detect_japanese_numbers(sample: str) -> None:
    text = f"電話番号：{sample}です"
    assert _spans(PhoneRecognizer(), text) == [sample]
    assert _spans(JpPhoneNumberRecognizer(), text) == [sample]


def test_specified_residence_card_requires_its_own_context() -> None:
    specified = JpSpecifiedResidenceCardRecognizer()
    for label in ("特定在留カード", "特定特別永住者証明書"):
        result = _results(
            specified, f"{label} ＡＢ１２３４５６７８ＣＤ", "JP_SPECIFIED_RESIDENCE_CARD"
        )
        assert [(result[0].start, result[0].end, result[0].score)] == [
            (len(label) + 1, len(label) + 13, 0.9)
        ]
    assert _spans(specified, "在留カード AB12345678CD") == []
    assert _spans(specified, "特別永住者証明書 AB12345678CD") == []


def test_generic_recognizers_defer_to_japan_specific_entities() -> None:
    entities = ["PHONE_NUMBER", "JP_PHONE_NUMBER", "CREDIT_CARD", "JP_CREDIT_CARD_JCB"]
    phone_text = "Call 03-1234-5678 or +1 212-555-0100"
    assert _spans(JpPhoneNumberRecognizer(), phone_text) == ["03-1234-5678"]
    assert [
        phone_text[result.start : result.end]
        for result in PhoneRecognizer().analyze(phone_text, entities)
    ] == ["+1 212-555-0100"]

    card_text = "JCB card number 3528 0000 0000 0007, Visa 4111 1111 1111 1111"
    assert _spans(JpCreditCardJcbRecognizer(), card_text) == ["3528 0000 0000 0007"]
    assert JpCreditCardRecognizer().analyze(card_text, entities) == []
    assert [
        card_text[result.start : result.end]
        for result in CreditCardRecognizer().analyze(card_text, entities)
    ] == ["4111 1111 1111 1111"]


def _anonymize(monkeypatch: pytest.MonkeyPatch, vault: Vault, **kwargs: object) -> Anonymize:
    engine = SpacyNlpEngine()
    engine.nlp = {"en": spacy.blank("en")}
    analyzer_module = import_module("llm_guard.input_scanners.anonymize_helpers.analyzer")
    scanner_module = import_module("llm_guard.input_scanners.anonymize")
    monkeypatch.setattr(analyzer_module, "_get_nlp_engine", lambda languages: engine)
    monkeypatch.setattr(
        scanner_module,
        "get_transformers_recognizer",
        lambda **_: PatternRecognizer(supported_entity="UNUSED", deny_list=["unused"]),
    )
    return Anonymize(vault, **kwargs)  # type: ignore[arg-type]


def test_anonymize_redacts_original_full_width_spans_at_default_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault = Vault()
    scanner = _anonymize(
        monkeypatch,
        vault,
        entity_types=["JP_INVOICE_REG_NUMBER", "JP_DATE_OF_BIRTH", "CREDIT_CARD"],
    )
    source = "適格請求書登録番号：Ｔ１２３４５６７８９０１２３／生年月日：㋿元年５月１日／カード番号：３５２８−００００−００００−０００７"
    redacted, valid, score = scanner.scan(source)
    assert redacted == (
        "適格請求書登録番号：[REDACTED_JP_INVOICE_REG_NUMBER_1]"
        "／生年月日：[REDACTED_JP_DATE_OF_BIRTH_1]／カード番号：[REDACTED_CREDIT_CARD_1]"
    )
    assert not valid and score > 0
    assert {original for _, original in vault.get()} == {
        "Ｔ１２３４５６７８９０１２３",
        "㋿元年５月１日",
        "３５２８−００００−００００−０００７",
    }


def test_anonymize_default_config_redacts_japanese_phone_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault = Vault()
    scanner = _anonymize(monkeypatch, vault)
    redacted, valid, _ = scanner.scan(
        "電話：０３－１２３４－５６７８、フリーダイヤル 0120-123-456、IP電話 050-1234-5678"
    )
    assert not valid
    assert redacted.count("[REDACTED_PHONE_NUMBER_") == 3
    assert {original for _, original in vault.get()} == {
        "０３－１２３４－５６７８",
        "0120-123-456",
        "050-1234-5678",
    }


def test_anonymize_labels_japan_specific_entities_when_generic_ones_are_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scanner = _anonymize(
        monkeypatch,
        Vault(),
        entity_types=[
            "PHONE_NUMBER",
            "JP_PHONE_NUMBER",
            "JP_RESIDENCE_CARD",
            "JP_SPECIFIED_RESIDENCE_CARD",
            "CREDIT_CARD",
            "JP_CREDIT_CARD_JCB",
        ],
    )
    redacted, _, _ = scanner.scan(
        "電話 03-1234-5678\n"
        "特定在留カード AB12345678CD\n"
        "在留カード CD87654321AB\n"
        "JCBカード番号 3528-0000-0000-0007"
    )
    assert redacted == (
        "電話 [REDACTED_JP_PHONE_NUMBER_1]\n"
        "特定在留カード [REDACTED_JP_SPECIFIED_RESIDENCE_CARD_1]\n"
        "在留カード [REDACTED_JP_RESIDENCE_CARD_1]\n"
        "JCBカード番号 [REDACTED_JP_CREDIT_CARD_JCB_1]"
    )


def test_address_combinations_labels_and_building_details() -> None:
    address = JpAddressRecognizer()
    for text, expected, score in (
        ("〒105-0011 東京都港区芝公園4-2-8", "〒105-0011 東京都港区芝公園4-2-8", 0.8),
        ("東京都港区芝公園4-2-8", "東京都港区芝公園4-2-8", 0.65),
        ("港区芝公園4-2-8", "港区芝公園4-2-8", 0.55),
        ("住所は港区芝公園4-2-8です", "港区芝公園4-2-8", 0.7),
        (
            "勤務先：豊中市新千里東町1-5-3 千里朝日阪急ビル11F",
            "豊中市新千里東町1-5-3 千里朝日阪急ビル11F",
            0.75,
        ),
        (
            "送付先は新宿区西新宿2-8-1 都庁第一本庁舎5階",
            "新宿区西新宿2-8-1 都庁第一本庁舎5階",
            0.75,
        ),
        ("東京都港区芝公園四丁目二番八号", "東京都港区芝公園四丁目二番八号", 0.65),
        ("茨城県つくば市大字小野川16番地", "茨城県つくば市大字小野川16番地", 0.65),
        (
            "住所：栃木県那須郡那須町大字湯本字新林212",
            "栃木県那須郡那須町大字湯本字新林212",
            0.8,
        ),
        (
            "京都市中京区寺町通御池上る上本能寺前町488",
            "京都市中京区寺町通御池上る上本能寺前町488",
            0.55,
        ),
    ):
        results = _results(address, text, "JP_ADDRESS")
        assert [(text[r.start : r.end], r.score) for r in results] == [(expected, score)], text
    for text in ("港区", "渋谷区の天気", "今日は数字1-2-3を", "勤務先は港区の会社です"):
        assert _spans(address, text) == [], text


def test_zengin_multi_line_transfer_fields() -> None:
    zengin = JpZenginBankRoutingRecognizer()
    for text, score in (
        ("三菱UFJ銀行\n新宿支店\n普通\n口座番号 1234567", 0.8),
        ("みずほ銀行 渋谷支店（店番号：123）普通預金 口座番号 1234567", 0.8),
        (
            "銀行名：三井住友銀行\n支店名：銀座支店\n口座種別：普通\n口座番号：7654321\n"
            "口座名義：カ）サンプル",
            0.8,
        ),
        ("銀行コード:0005\n支店コード:001\n口座番号:1234567", 0.8),
    ):
        results = _results(zengin, text, "JP_ZENGIN_BANK_ROUTING")
        assert [(text[r.start : r.end], r.score) for r in results] == [(text, score)], text
    bank_only = "振込先：りそな銀行\n普通 1234567"
    results = _results(zengin, bank_only, "JP_ZENGIN_BANK_ROUTING")
    assert [(bank_only[r.start : r.end], r.score) for r in results] == [
        ("りそな銀行\n普通 1234567", 0.7)
    ]
    for text in (
        "口座番号 1234567",
        "三菱UFJ銀行の新宿支店に行きました。注文番号 1234567",
        "みずほ銀行の株価は普通 1234567円",
        "三菱UFJ銀行\n\n\n口座番号 1234567",
    ):
        assert _spans(zengin, text) == [], text


def test_zengin_label_and_value_on_separate_lines() -> None:
    zengin = JpZenginBankRoutingRecognizer()
    text = "銀行名:\n三菱UFJ銀行\n\n支店名:\n新宿支店\n\n口座種別:\n普通\n\n口座番号:\n1234567"
    results = _results(zengin, text, "JP_ZENGIN_BANK_ROUTING")
    assert [(text[r.start : r.end], r.score) for r in results] == [
        (text[text.index("三菱") :], 0.8)
    ]
    for text in (
        "振込口座：りそな銀行 東京営業部 当座 1234567 口座名義 カ）エービーシー",
        "振込先：三井住友銀行 本店営業部 普通 7654321",
    ):
        assert len(_results(zengin, text, "JP_ZENGIN_BANK_ROUTING")) == 1, text
    assert _spans(zengin, "三菱UFJ銀行の件。\n注文番号:\n1234567") == []


def test_second_pass_disability_meishi_and_honorific() -> None:
    disability = JpDisabilityCertificateRecognizer()
    assert _spans(disability, "身体障害者手帳を所持しています。手帳番号 第12345号") == ["12345"]
    assert _spans(disability, "身体障害者手帳（2級）を所持しています。手帳番号：第 012345 号") == [
        "012345"
    ]
    assert _spans(disability, "身体障害者手帳を所持しています。番号 12345") == []
    assert _spans(disability, "療育手帳A2を持っています。") == []

    meishi = JpMeishiBlockRecognizer()
    for text in (
        "--\n山田太郎\nABC株式会社\nTEL: 03-1234-5678\nEmail: taro@example.co.jp",
        "山田太郎\n(Yamada Taro)\n有限会社サンプル\nyamada@example.jp",
        "合同会社サンプル\n営業部 部長\n山田太郎\nTEL 03-1234-5678",
        "株式会社サンプル\n山田太郎（Yamada Taro）\nyamada@example.jp",
    ):
        assert len(_results(meishi, text, "JP_MEISHI_BLOCK")) == 1, text
    assert _spans(meishi, "株式会社サンプル\n営業部\n部長\nTEL 03-1234-5678") == []
    assert _spans(meishi, "株式会社サンプル\n新製品発表\nTEL 03-1234-5678") == []

    honorific = JpHonorificFullNameRecognizer()
    for text, expected in (
        ("山田様、お世話になっております。", "山田様"),
        ("山田太郎殿", "山田太郎殿"),
        ("山田太郎先生", "山田太郎先生"),
        ("お世話になっております。株式会社ABCの山田です。", "山田"),
        ("ABC株式会社 営業部の鈴木です。", "鈴木"),
        ("お世話になっております。営業部の田中です。", "田中"),
        ("山田と申します。", "山田"),
        ("私、営業部の佐藤花子と申します。", "佐藤花子"),
    ):
        assert _spans(honorific, text) == [expected], text
    for text in (
        "株式会社ABCの方針です。",
        "営業部の判断です。",
        "営業部の担当です。",
        "これは問題です。",
        "株式会社ABCと申します。",
    ):
        assert _spans(honorific, text) == [], text


def test_second_pass_declarations_vehicle_and_office_identifiers() -> None:
    confidential = JpConfidentialClassificationRecognizer()
    for text, expected in (
        ("本書は社外秘です。", "本書は社外秘です"),
        ("本資料は機密情報です。", "本資料は機密情報です"),
        ("This document is confidential.", "This document is confidential"),
    ):
        assert _spans(confidential, text) == [expected], text
    assert _spans(confidential, "競合の資料は社外秘です。") == []

    security = JpSecurityClearanceMarkRecognizer()
    assert _spans(security, "重要経済安保情報 取扱者以外閲覧禁止") == ["重要経済安保情報"]

    vehicle = JpVehicleVinPlateRecognizer()
    assert _spans(vehicle, "車台番号：ZVW30-1234567") == ["ZVW30-1234567"]
    assert _spans(vehicle, "車台番号 HGC14-12345") == ["HGC14-12345"]
    assert _spans(vehicle, "型番 ZVW30-1234567") == []
    assert _spans(vehicle, "登録番号 ZVW30-1234567") == []

    employment = JpEmploymentInsuranceNumberRecognizer()
    assert _spans(employment, "雇用保険の被保険者番号は1234-567890-1です") == ["1234-567890-1"]
    assert _spans(employment, "雇用保険適用事業所番号 1234-567890-1") == []

    social = JpSocialInsuranceOfficeIdRecognizer()
    assert _spans(social, "事業所整理記号 01イロハ") == ["01イロハ"]
    assert _spans(social, "事業所整理記号：12-ｱｲｳｴ") == ["12-ｱｲｳｴ"]


def test_japanese_detectors_ignore_random_digits_and_unrelated_prose() -> None:
    random_source = random.Random(1729)
    recognizers = [
        JpHealthInsuranceNumberRecognizer(),
        JpYuchoAccountRecognizer(),
        JpZenginBankRoutingRecognizer(),
        JpEmploymentInsuranceNumberRecognizer(),
        JpSocialInsuranceOfficeIdRecognizer(),
        JpInvoiceRegNumberRecognizer(),
        JpVehicleVinPlateRecognizer(),
        JpEraDateRecognizer(),
        JpCreditCardRecognizer(),
        JpCreditCardJcbRecognizer(),
        JpResidenceCardRecognizer(),
        JpPatentApplicationNumberRecognizer(),
        JpAddressRecognizer(),
        JpDisabilityCertificateRecognizer(),
        JpConfidentialClassificationRecognizer(),
        JpSecurityClearanceMarkRecognizer(),
        JpHonorificFullNameRecognizer(),
        JpMeishiBlockRecognizer(),
    ]
    samples = [
        "".join(str(random_source.randrange(10)) for _ in range(length))
        for length in (6, 8, 10, 11, 13, 14, 16, 17)
        for _ in range(10)
    ]
    samples.extend(
        [
            "Please review the deployment schedule and send your comments.",
            "The discussion was not confidentially recorded.",
            "新しい契約について来週もう一度確認します。",
            "この資料には個人を識別する情報は含まれていません。",
            "お客様から電話があったので、機密性について確認した。",
            "社外秘の資料を送るのはNGです。極秘裏に進めましょう。",
            "特定秘密の保護に関する法律についてのニュースを読んだ。",
            "東京都の港区に1号店を出す予定です。",
            "障害者手帳 2024年に申請しました。",
            "お疲れ様です。皆様によろしくお伝えください。",
            "障害者手帳について、お問い合わせ番号 123456 までご連絡ください。",
            "東京都の港区に店舗があります。",
            "株式会社サンプル\n営業部\n部長",
            "For internal use only, see the wiki.",
            "障害者手帳の案内。手帳番号の記入例をご覧ください。",
            "株式会社ABCの方針です。営業部の判断です。",
            "三菱UFJ銀行の新宿支店に行きました。",
            "競合の資料は社外秘です。",
            "雇用保険被保険者番号 38076014 を確認してください。",
            "渋谷区の天気は晴れです。",
        ]
    )

    hit_counts = {
        type(recognizer).__name__: sum(len(_spans(recognizer, sample)) for sample in samples)
        for recognizer in recognizers
    }
    phone = PhoneRecognizer(supported_regions=("JP",))
    phone_count = sum(len(_spans(phone, sample)) for sample in samples)
    print(
        f"False-positive audit: {len(samples)} samples per entry: {hit_counts}; PHONE_NUMBER: {phone_count}"
    )
    assert not any(hit_counts.values()), hit_counts


def test_final_hardening_false_positive_regressions() -> None:
    honorific = JpHonorificFullNameRecognizer()
    for text in (
        "営業部様",
        "人事部様",
        "渋谷店様",
        "新宿支店様",
        "経理課様",
        "東京様",
        "神様仏様",
        "仏様",
    ):
        assert _spans(honorific, text) == [], text
    for text, expected in (
        ("山田太郎様", "山田太郎様"),
        ("田中さん", "田中さん"),
        ("佐藤先生", "佐藤先生"),
        ("物流センター 山田様", "山田様"),
        ("センター長 山田様", "山田様"),
        ("グループ長 佐藤様", "佐藤様"),
        ("阿部様", "阿部様"),
        ("服部様", "服部様"),
        ("千葉様", "千葉様"),
        ("宛名：山田花子様", "山田花子様"),
        ("総務部 鈴木様", "鈴木様"),
        ("株式会社ABCの山田です。", "山田"),
        ("山田と申します。", "山田"),
    ):
        assert _spans(honorific, text) == [expected], text

    confidential = JpConfidentialClassificationRecognizer()
    for text in (
        "この資料は社外秘ですか？",
        "極秘ですか？",
        "社外秘とは何ですか？",
        "社外秘って何？",
    ):
        assert _spans(confidential, text) == [], text
    for text, expected in (
        ("【社外秘】", "社外秘"),
        ("件名：【極秘】人事異動", "【極秘】"),
        ("INTERNAL USE ONLY", "INTERNAL USE ONLY"),
        ("本書は機密です", "本書は機密です"),
        ("本資料は社外秘ですから取扱注意", "本資料は社外秘です"),
    ):
        assert _spans(confidential, text) == [expected], text
    assert _spans(JpSecurityClearanceMarkRecognizer(), "特定秘密ですか？") == []

    phone = JpPhoneNumberRecognizer()
    for text in (
        "注文番号 0312345678",
        "管理番号：0312345678",
        "伝票番号0312345678",
        "請求番号 0312345678",
        "追跡番号 09012345678",
        "型番 0312345678",
        "合計 0312345678円",
    ):
        assert _spans(phone, text) == [], text
    for text, expected in (
        ("電話: 03-1234-5678", "03-1234-5678"),
        ("TEL:03-1234-5678", "03-1234-5678"),
        ("携帯：090-1234-5678", "090-1234-5678"),
        ("+81 90-1234-5678", "+81 90-1234-5678"),
        ("電話番号 0312345678", "0312345678"),
    ):
        assert _spans(phone, text) == [expected], text

    address = JpAddressRecognizer()
    for text in (
        "送付先：〒105-0011 東京都港区芝公園4-2-8 東京タワービル3F",
        "東京都港区芝公園4-2-8 森ビルディング 12F 1201号室",
        "渋谷区道玄坂1-2-3 渋谷ビル5階",
    ):
        assert _spans(address, text) == [text.removeprefix("送付先：")], text


def test_long_english_context_phrase_only_needs_to_end_near_the_match() -> None:
    for recognizer, text, expected in (
        (
            JpSpecifiedResidenceCardRecognizer(),
            "specified residence card number: JK55555555LM",
            "JK55555555LM",
        ),
        (
            JpEmploymentInsuranceNumberRecognizer(),
            "employment insurance insured number 3456-789012-3",
            "3456-789012-3",
        ),
        (
            JpSocialInsuranceOfficeIdRecognizer(),
            "labour insurance number 27-3-01-654321-000",
            "27-3-01-654321-000",
        ),
        (
            JpVehicleVinPlateRecognizer(),
            "vehicle identification number JHMGE8H303AC12345",
            "JHMGE8H303AC12345",
        ),
    ):
        assert _spans(recognizer, text) == [expected], text
    # The phrase must still end within the 20-character window before the match.
    assert (
        _spans(
            JpEmploymentInsuranceNumberRecognizer(),
            "employment insurance insured number was printed on the card 3456-789012-3",
        )
        == []
    )


def test_vehicle_plate_may_follow_a_hiragana_particle() -> None:
    plate = JpVehicleVinPlateRecognizer()
    assert _spans(plate, "ナンバープレート番号は品川300さ12-34です。") == ["品川300さ12-34"]
    assert _spans(plate, "ナンバープレートを品川300さ12-34に変更") == ["品川300さ12-34"]
    # A region name inside a longer word is still not a plate.
    assert _spans(plate, "ナンバープレートは東品川300さ12-34です。") == []
    assert _spans(plate, "ナンバープレートはおか品川300さ12-34です。") == []


def test_invoice_registration_number_english_label() -> None:
    invoice = JpInvoiceRegNumberRecognizer()
    assert _spans(invoice, "invoice registration number T7123456789012") == ["T7123456789012"]
    assert _spans(invoice, "registration number T7123456789012") == []


def test_meishi_fields_on_one_line_separated_by_commas_or_wide_spaces() -> None:
    meishi = JpMeishiBlockRecognizer()
    for text in (
        "山田太郎、株式会社サンプル、営業部 部長、TEL 03-1234-5678、Email yamada@example.co.jp",
        "鈴木一郎、有限会社ABC、代表取締役、FAX 03-5678-1234、Email suzuki@abc.co.jp",
        "山田太郎  株式会社サンプル  yamada@example.co.jp",
    ):
        assert _spans(meishi, text) == [text], text
    # Person, organization and contact are still all required.
    for text in (
        "株式会社サンプル、営業部 部長、TEL 03-1234-5678",
        "山田太郎、株式会社サンプルに入社しました。",
    ):
        assert _spans(meishi, text) == [], text


def test_self_introduction_does_not_backtrack_on_long_whitespace() -> None:
    honorific = JpHonorificFullNameRecognizer()
    started = time.perf_counter()
    assert _results(honorific, " " * 5000 + "foo", "JP_HONORIFIC_FULL_NAME") == []
    assert time.perf_counter() - started < 1
    for text in ("　 私は 株式会社ABCの山田です。", "お世話になっております。営業部の山田です。"):
        assert "山田" in _spans(honorific, text), text


def test_phone_kept_when_jp_phone_rejects_or_after_contact_label() -> None:
    entities = ["PHONE_NUMBER", "JP_PHONE_NUMBER"]
    jp_phone = JpPhoneNumberRecognizer()
    for text, number in (
        ("お問い合わせ番号 03-1234-5678", "03-1234-5678"),
        ("電話 090-1234-5678 個人携帯", "090-1234-5678"),
        ("電話 090-1234-5678 件名: 見積", "090-1234-5678"),
    ):
        assert [text[r.start : r.end] for r in jp_phone.analyze(text, entities)] == [number]
        assert PhoneRecognizer().analyze(text, entities) == [], text
    # Numbers JpPhoneNumberRecognizer rejects fall back to the generic PHONE_NUMBER entity.
    text = "注文番号 03-1234-5678"
    assert jp_phone.analyze(text, entities) == []
    assert [r.entity_type for r in PhoneRecognizer().analyze(text, entities)] == ["PHONE_NUMBER"]
    assert jp_phone.analyze("0120000000円", entities) == []
    assert jp_phone.analyze("0120000000 枚", entities) == []


def test_honorific_and_self_intro_reject_ordinary_words() -> None:
    honorific = JpHonorificFullNameRecognizer()
    for text in (
        "製品仕様\n",
        "前回と同様、よろしくお願いします。",
        "今日はたくさん",
        "添付は株式会社サンプルの見積書です。",
        "株式会社ABCの新製品です。",
        "お世話になっております。営業部の会議です。",
    ):
        assert _spans(honorific, text) == [], text
    assert _spans(honorific, "株式会社ABCの田中です。") == ["田中"]


def test_address_town_names_with_particle_like_hiragana() -> None:
    address = JpAddressRecognizer()
    for text, expected in (
        ("住所: 大阪府羽曳野市はびきの3-7-1", "大阪府羽曳野市はびきの3-7-1"),
        ("住所: 茨城県つくば市みどりの1-2-3", "茨城県つくば市みどりの1-2-3"),
        ("住所: 愛知県長久手市はなみずき通1-2-3", "愛知県長久手市はなみずき通1-2-3"),
        ("大阪府和泉市はつが野1-2-3", "大阪府和泉市はつが野1-2-3"),
    ):
        assert _spans(address, text) == [expected], text
    # Without a prefecture or label, or without a full lot, the particle checks still apply.
    for text in ("羽曳野市はびきの3-7-1", "大阪府羽曳野市はびきの3"):
        assert _spans(address, text) == [], text


def test_vehicle_chassis_labels_and_ascii_context_word_boundaries() -> None:
    vehicle = JpVehicleVinPlateRecognizer()
    assert _spans(vehicle, "車体番号 HGC14-12345") == ["HGC14-12345"]
    assert _spans(vehicle, "frame number HGC14-12345") == ["HGC14-12345"]
    assert _spans(vehicle, "The driving log id ABC12345678901234 ok") == []
    assert _spans(vehicle, "VIN:ABC12345678901234") == ["ABC12345678901234"]


def test_meishi_full_ten_line_signature() -> None:
    signature = (
        "株式会社サンプル\n営業本部 第一営業部\n部長\n山田 太郎\n〒100-0001\n"
        "東京都千代田区千代田1-1-1\nTEL 03-1234-5678\nFAX 03-1234-5679\n"
        "yamada@example.co.jp\nhttps://example.co.jp"
    )
    assert _spans(JpMeishiBlockRecognizer(), signature) == [signature]


def test_bracketed_confidential_marks_before_ordinary_words() -> None:
    confidential = JpConfidentialClassificationRecognizer()
    for text in ("【社外秘】法務部", "【極秘】はじめに", "【社外秘】とりまとめ"):
        assert len(_results(confidential, text, "JP_CONFIDENTIAL_CLASSIFICATION")) == 1, text
    assert _spans(confidential, "【社外秘】の資料") == []


def test_zengin_fields_must_be_on_adjacent_field_lines() -> None:
    zengin = JpZenginBankRoutingRecognizer()
    text = (
        "昨日みずほ銀行に行きました。\n会議は明日です。\n資料を確認してください。\n"
        "売上は好調です。\n来週は休みです。\n普通 1234567"
    )
    assert _spans(zengin, text) == []
    text = "お振込先\nみずほ銀行\n渋谷支店\n普通 1234567"
    assert _spans(zengin, text) == ["みずほ銀行\n渋谷支店\n普通 1234567"]


def test_era_birth_dates_with_bare_sei_and_more_separators() -> None:
    era = JpEraDateRecognizer()
    for text, expected in (
        ("山田太郎 昭和50年4月1日生", "昭和50年4月1日"),
        ("昭和50年4月1日生 男", "昭和50年4月1日"),
        ("生年月日：昭和50.4.1", "昭和50.4.1"),
        ("生年月日：昭和50/4/1", "昭和50/4/1"),
        ("生年月日：S50-4-1", "S50-4-1"),
    ):
        assert _spans(era, text) == [expected], text
    for text in ("昭和50年4月1日生産開始", "生年月日：S50-4/1"):
        assert _spans(era, text) == [], text


def test_health_insurance_dashed_symbol_and_combined_label() -> None:
    insurance = JpHealthInsuranceNumberRecognizer()
    for text, expected in (
        ("健康保険証 記号 12-34 番号 567", "記号 12-34 番号 567"),
        ("健康保険証 記号・番号 1234・567", "記号・番号 1234・567"),
        ("健康保険証 記号番号: 1234-567", "記号番号: 1234-567"),
    ):
        assert _spans(insurance, text) == [expected], text


def test_disability_certificate_english_labels() -> None:
    disability = JpDisabilityCertificateRecognizer()
    for text in (
        "disability certificate number 12345",
        "Disability handbook ID: 12345",
        "disability certificate #12345",
    ):
        assert _spans(disability, text) == ["12345"], text
    assert _spans(disability, "disability handbook holder, phone number 12345") == []
