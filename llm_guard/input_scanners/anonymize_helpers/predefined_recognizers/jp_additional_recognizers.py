import re
import unicodedata
from datetime import date

from phonenumbers import PhoneNumberMatcher
from presidio_analyzer import (
    EntityRecognizer,
    LocalRecognizer,
    Pattern,
    PatternRecognizer,
    RecognizerResult,
)
from presidio_analyzer.nlp_engine import NlpArtifacts

from .credit_card_recognizer import CreditCardRecognizer
from .jp_corporate_number_recognizer import JpCorporateNumberRecognizer
from .jp_utils import (
    JP_CONTEXT_PREFIX_CHARS,
    JP_DASH_CHARACTERS,
    find_jp_phone_spans,
    has_jp_context_keyword,
    normalize_jp_numeric_candidate,
)

_DIGIT = r"[0-9０-９]"
_ALNUM = r"[A-Za-zＡ-Ｚａ-ｚ0-9０-９]"
_SPACE = r"[ \t　]"
_DASH = f"[{re.escape(JP_DASH_CHARACTERS + 'ｰ')}]"
_SEP = rf"(?:{_SPACE}*{_DASH}{_SPACE}*|{_SPACE}+)"
_KATAKANA = r"[ァ-ヺｦ-ﾝ][ﾞﾟ゙゚]?"


def _bounded(pattern: str, boundary: str = _ALNUM) -> str:
    return rf"(?<!{boundary})(?:{pattern})(?!{boundary})"


class _JpPatternRecognizer(PatternRecognizer):
    ENTITY: str
    PATTERNS: list[Pattern]

    def __init__(self, supported_language: str = "en") -> None:
        super().__init__(
            supported_entity=self.ENTITY,
            patterns=self.PATTERNS,
            context=[],
            supported_language=supported_language,
        )


class _JpContextualRecognizer(_JpPatternRecognizer):
    CONTEXT: list[str] = []
    CONTEXT_SCORE = 0.85

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        if self.ENTITY not in entities:
            return []
        results = [
            result
            for result in super().analyze(text, entities, nlp_artifacts, regex_flags)
            if self._has_context(text, result)
        ]
        for result in results:
            result.score = self.CONTEXT_SCORE
        return results

    def _has_context(self, text: str, result: RecognizerResult) -> bool:
        return has_jp_context_keyword(text, result.start, result.end, self.CONTEXT)


_INSURED_SEP = rf"(?:{_SPACE}|[\r\n・,、，/／])*"
# Labels may be followed by a colon or a topic/subject particle ("記号は1234").
_INSURED_LABEL_GAP = rf"{_SPACE}*(?:[:：]|は|が)?{_SPACE}*"
_INSURED_SYMBOL_CHAR = r"[0-9０-９A-Za-zＡ-Ｚａ-ｚ一-龯々ぁ-んァ-ヺ]"
_INSURED_BRANCH = (
    rf"(?:{_INSURED_SEP}[(（]?枝番[)）]?{_INSURED_LABEL_GAP}{_DIGIT}{{2}}(?!{_DIGIT}))?"
)
_INSURED_SYMBOL_PATTERN = (
    rf"記号{_INSURED_LABEL_GAP}{_INSURED_SYMBOL_CHAR}(?:{_DASH}?{_INSURED_SYMBOL_CHAR}){{0,7}}?"
    rf"{_INSURED_SEP}番号{_INSURED_LABEL_GAP}{_DIGIT}{{1,10}}(?!{_DIGIT})"
    rf"{_INSURED_BRANCH}"
)
# One label for both fields, then "symbol・number" or "symbol-number": 記号・番号 1234・567.
_INSURED_COMBINED_PATTERN = (
    rf"記号{_SPACE}*[・･/／]?{_SPACE}*番号{_INSURED_LABEL_GAP}"
    rf"[0-9０-９A-Za-zＡ-Ｚａ-ｚ]{{1,8}}{_SPACE}*(?:[・･/／,、，]|{_DASH}){_SPACE}*"
    rf"{_DIGIT}{{1,10}}(?!{_DIGIT}){_INSURED_BRANCH}"
)
_INSURER_PAIR_WINDOW = 80
# 被保険者番号 is the insured person's number (e.g. employment insurance), not the insurer's.
_INSURER_LABEL = re.compile(r"(?<!被)保険者番号|insurer\s*number", re.IGNORECASE)


class JpHealthInsuranceNumberRecognizer(_JpContextualRecognizer):
    """Detect a health-insurance insured person's 記号・番号・枝番.

    記号 and 番号 are assigned per insurer with no national length, so they are taken only
    from labeled fields in health-insurance context (枝番 is two digits). The 保険者番号
    is reported only when its MHLW check digit is valid and it is either explicitly
    labeled (保険者番号 / insurer number) or a labeled insured symbol/number appears on
    the same card text.
    """

    ENTITY = "JP_HEALTH_INSURANCE_NUMBER"
    PATTERNS = [
        Pattern("Japanese Insured Person Symbol and Number", _INSURED_SYMBOL_PATTERN, 0.35),
        Pattern(
            "Japanese Insured Person Combined Symbol-Number Label",
            _INSURED_COMBINED_PATTERN,
            0.35,
        ),
        Pattern(
            "Japanese Health Insurer Number",
            _bounded(rf"{_DIGIT}{{8}}|{_DIGIT}{{6}}"),
            0.35,
        ),
    ]
    CONTEXT = [
        "保険者番号",
        "健康保険",
        "保険証",
        "被保険者",
        "資格確認書",
        "国民健康保険",
        "後期高齢者",
        "insurer number",
        "health insurance",
    ]

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        results = super().analyze(text, entities, nlp_artifacts, regex_flags)
        insured = [result for result in results if text[result.start] == "記"]
        insurers = [
            result
            for result in results
            if text[result.start] != "記"
            and not any(result.start < other.end and other.start < result.end for other in insured)
            and (
                any(abs(result.start - other.start) <= _INSURER_PAIR_WINDOW for other in insured)
                or self._has_insurer_label(text, result.start)
            )
        ]
        return insured + insurers

    @staticmethod
    def _has_insurer_label(text: str, start: int) -> bool:
        prefix = unicodedata.normalize(
            "NFKC", text[max(0, start - JP_CONTEXT_PREFIX_CHARS) : start]
        )
        return _INSURER_LABEL.search(prefix) is not None

    def invalidate_result(self, pattern_text: str) -> bool:
        if pattern_text.startswith("記号"):
            return False
        value = normalize_jp_numeric_candidate(pattern_text)
        if not value.isascii() or not value.isdecimal() or len(value) not in (6, 8):
            return True

        prefecture = value[2:4] if len(value) == 8 else value[:2]
        if not 1 <= int(prefecture) <= 47:
            return True

        checksum = 0
        for index, digit in enumerate(reversed(value[:-1])):
            product = int(digit) * (2 if index % 2 == 0 else 1)
            checksum += product // 10 + product % 10
        expected = (10 - checksum % 10) % 10
        return expected != int(value[-1])


def _yucho_pair(separator: str) -> str:
    return _bounded(
        rf"[1１]{_DIGIT}{{4}}{separator}{_DIGIT}{{0,7}}[1１]"
        rf"|[0０]{_DIGIT}{{4}}{separator}{_DIGIT}{{1,6}}"
    )


_YUCHO_KANJI_DIGITS = "〇一二三四五六七八九零"
_YUCHO_BRANCH_NAME = rf"[{_YUCHO_KANJI_DIGITS}]{{3}}"
_YUCHO_READING = r"(?:[(（][ァ-ヺー]{1,12}[)）])?"


class JpYuchoAccountRecognizer(_JpContextualRecognizer):
    """Detect context-labeled Japan Post Bank symbol/number pairs and transfer details."""

    ENTITY = "JP_YUCHO_ACCOUNT"
    _LABEL_GAP = rf"{_SPACE}*[:：]?{_SPACE}*"
    _LABELED_SEPARATOR = rf"[^\r\n]{{0,20}}?番号{_LABEL_GAP}"
    PATTERNS = [
        Pattern(
            "Japan Post Bank Account",
            _yucho_pair(rf"{_SEP}(?:{_DIGIT}{_SEP})?"),
            0.3,
        ),
        Pattern(
            "Japan Post Bank Labeled Account",
            rf"記号{_LABEL_GAP}{_yucho_pair(_LABELED_SEPARATOR)}",
            0.3,
        ),
        Pattern(
            "Japan Post Bank Transfer Account",
            _bounded(rf"[9９][9９][0０][0０]{_SEP}?{_DIGIT}{{2}}[89８９]{_SEP}?{_DIGIT}{{7}}"),
            0.3,
        ),
        Pattern(
            "Japan Post Bank Transfer Branch and Account",
            rf"(?:店名{_LABEL_GAP}{_YUCHO_BRANCH_NAME}店?{_YUCHO_READING}"
            rf"(?:[^\r\n0-9０-９]{{0,6}}?店番号?{_LABEL_GAP}{_DIGIT}{{3}})?"
            rf"|{_YUCHO_BRANCH_NAME}店{_YUCHO_READING}"
            rf"|店番号?{_LABEL_GAP}{_DIGIT}{{3}})"
            rf"(?!{_DIGIT})[^\r\n0-9０-９]{{0,16}}?(?:普通|当座|貯蓄)(?:預金)?"
            rf"[^\r\n0-9０-９]{{0,10}}?{_DIGIT}{{7}}(?!{_DIGIT})",
            0.3,
        ),
    ]
    CONTEXT = ["ゆうちょ", "Japan Post Bank", "振替口座"]
    CONTEXT_SCORE = 0.7

    def invalidate_result(self, pattern_text: str) -> bool:
        """Check transfer-format branch details against Japan Post Bank's conversion rule.

        The transfer branch number is the symbol's 2nd-3rd digits plus 8 for ordinary or
        savings accounts and 9 for current (振替) accounts; the branch name spells it in kanji.
        """
        text = unicodedata.normalize("NFKC", pattern_text)
        if "店" not in text:
            return False
        codes = re.findall(r"店番号?\s*[:：]?\s*([0-9]{3})", text)
        name = re.search(rf"({_YUCHO_BRANCH_NAME})店?", text)
        if name:
            codes.append("".join(str(_YUCHO_KANJI_DIGITS.index(char) % 10) for char in name[1]))
        expected = "9" if "当座" in text else "8"
        return len(set(codes)) != 1 or codes[0][-1] != expected


_ACCOUNT_TYPE = r"(?:普通|当座|貯蓄|その他|総合)(?:預金)?"
_BANK_LABEL = r"(?:銀行コード|金融機関コード|金融機関番号|全銀協?コード|銀行番号|bank code)"
_BRANCH_LABEL = r"(?:支店コード|支店番号|店舗番号|店番号?|branch code)"
_LABEL_SEP = rf"{_SPACE}*[:：]?{_SPACE}*"
_ACCOUNT_TAIL = (
    rf"(?:[^\r\n]{{0,12}}?(?:{_ACCOUNT_TYPE}|口座番号|[1249１２４９])"
    rf"[^\r\n0-9０-９]{{0,8}}?{_DIGIT}{{7}}(?!{_DIGIT}))?"
)
_BANK_NAME = r"[一-龯々ぁ-んァ-ヺーA-Za-zＡ-Ｚａ-ｚ]{1,12}?"
_BANK_SUFFIX = r"(?:銀行|信用金庫|信用組合|労働金庫|農業協同組合|信金)"
_BRANCH_NAME = r"[一-龯々ぁ-んァ-ヺーA-Za-zＡ-Ｚａ-ｚ]{1,12}?"
_BRANCH = rf"(?:{_BRANCH_NAME}(?:支店|営業部|本店|出張所)|本店|営業部)"


def _code_in_brackets(digits: int) -> str:
    return rf"{_SPACE}*[(（]{_SPACE}*{_DIGIT}{{{digits}}}{_SPACE}*[)）]"


class JpZenginBankRoutingRecognizer(_JpPatternRecognizer):
    """Detect Japanese bank-transfer routing details without claiming master validation.

    Bare digit tuples need nearby context; labeled code fields and bank/branch names with
    account type are themselves transfer context.
    """

    ENTITY = "JP_ZENGIN_BANK_ROUTING"
    PATTERNS = [
        Pattern(
            "Japanese Bank Routing Tuple",
            _bounded(
                rf"{_DIGIT}{{4}}{_SEP}?{_DIGIT}{{3}}{_SEP}?[1249１２４９]{_SEP}?{_DIGIT}{{7}}"
            ),
            0.25,
        ),
        Pattern(
            "Japanese Labeled Bank and Branch Codes",
            rf"{_BANK_LABEL}{_LABEL_SEP}{_DIGIT}{{4}}(?!{_DIGIT})[^\r\n]{{0,20}}?"
            rf"{_BRANCH_LABEL}{_LABEL_SEP}{_DIGIT}{{3}}(?!{_DIGIT}){_ACCOUNT_TAIL}",
            0.75,
        ),
        Pattern(
            "Japanese Bank and Branch Names With Codes",
            rf"{_BANK_NAME}{_BANK_SUFFIX}{_code_in_brackets(4)}"
            rf"{_SPACE}*{_BRANCH}"
            rf"{_code_in_brackets(3)}{_ACCOUNT_TAIL}",
            0.75,
        ),
        Pattern(
            "Japanese Bank and Branch Names With Account",
            rf"{_BANK_NAME}{_BANK_SUFFIX}{_SPACE}*{_BRANCH}{_SPACE}*"
            rf"{_ACCOUNT_TYPE}[^\r\n0-9０-９]{{0,8}}?{_DIGIT}{{7}}(?!{_DIGIT})",
            0.7,
        ),
    ]
    CONTEXT = [
        "銀行コード",
        "金融機関コード",
        "金融機関番号",
        "支店コード",
        "全銀",
        "振込先",
        "振込口座",
        "口座番号",
        "bank code",
        "branch code",
    ]
    CONTEXT_SCORE = 0.6
    FIELD_SCORE = 0.7
    FULL_FIELD_SCORE = 0.8
    # Non-blank lines before / after an account number that may hold its bank and branch
    # fields; "label on one line, value on the next" layouts use two lines per field.
    _LINES_BEFORE, _LINES_AFTER = 8, 3
    _FIELD_GAP = rf"{_SPACE}*[:：]?{_SPACE}*"
    _ACCOUNT_FIELD = re.compile(
        rf"(?:口座番号|口座No[.．]?|account (?:number|no\.?)){_FIELD_GAP}(?:\r?\n{_SPACE}*)?"
        rf"{_DIGIT}{{7}}"
        rf"(?![0-9０-９])"
        rf"|(?<![一-龯々ぁ-んァ-ヺ]){_ACCOUNT_TYPE}(?:口座)?{_SPACE}*[:：]?{_SPACE}*{_DIGIT}{{7}}"
        rf"(?![0-9０-９]|{_SPACE}*[円件人個回年月日])",
        re.IGNORECASE,
    )
    _BANK_FIELD = re.compile(
        rf"(?:銀行名|金融機関名?){_FIELD_GAP}[^\r\n:：]{{1,20}}?(?={_SPACE}|$|[(（])"
        rf"|{_BANK_LABEL}{_FIELD_GAP}{_DIGIT}{{4}}(?![0-9０-９])"
        rf"|[一-龯々ァ-ヺーA-Za-zＡ-Ｚａ-ｚ0-9０-９&＆・ぁ-ん]{{1,12}}?{_BANK_SUFFIX}",
        re.IGNORECASE | re.MULTILINE,
    )
    _BRANCH_FIELD = re.compile(
        rf"(?:支店名|店名){_FIELD_GAP}[^\r\n:：]{{1,20}}?(?={_SPACE}|$|[(（])"
        rf"|{_BRANCH_LABEL}{_FIELD_GAP}{_DIGIT}{{3}}(?![0-9０-９])"
        rf"|[一-龯々ァ-ヺーA-Za-zＡ-Ｚａ-ｚ]{{1,12}}?(?:支店|出張所)|本店営業部|本店|営業部",
        re.IGNORECASE | re.MULTILINE,
    )
    _HOLDER_FIELD = re.compile(
        rf"(?:口座名義人?|名義人?|受取人(?:名)?){_FIELD_GAP}[^\r\n]{{1,40}}", re.MULTILINE
    )
    _TYPE_FIELD = re.compile(rf"(?:口座種別|預金種目|種目|科目){_FIELD_GAP}{_ACCOUNT_TYPE}")
    # A line holding only a field label; its value is on the next line.
    _LABEL_ONLY_LINE = re.compile(
        rf"^{_SPACE}*[【\[［]?(?:お?振込先|振込口座|銀行名|金融機関名?|支店名|店名|口座種別|預金種目"
        rf"|種目|科目|口座番号|口座名義人?|名義人?|受取人名?|{_BANK_LABEL}|{_BRANCH_LABEL})"
        rf"[】\]］]?{_FIELD_GAP}$",
        re.IGNORECASE,
    )
    _TYPE_ONLY_LINE = re.compile(rf"^{_SPACE}*{_ACCOUNT_TYPE}{_SPACE}*$")

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        if self.ENTITY not in entities:
            return []
        results = []
        for result in super().analyze(text, entities, nlp_artifacts, regex_flags):
            if unicodedata.normalize("NFKC", text[result.start]).isdecimal():
                if not has_jp_context_keyword(text, result.start, result.end, self.CONTEXT):
                    continue
                result.score = self.CONTEXT_SCORE
            results.append(result)
        results.extend(self._labeled_transfer_fields(text))
        return EntityRecognizer.remove_duplicates(results)

    def _labeled_transfer_fields(self, text: str) -> list[RecognizerResult]:
        """Join bank, branch, type, account and holder fields written across nearby lines.

        Invoices and transfer instructions often put each field on its own line. A result
        needs an account number (labeled, or after an account type) plus a bank or branch
        field within the same block. The block grows from the account line only through
        adjacent field-like lines (a field, a bare label, or the value under a bare
        label); a prose sentence or two consecutive blank lines end it.
        """
        results = []
        line_starts = [0] + [match.end() for match in re.finditer(r"\n", text)]

        def line(index: int) -> str:
            return text[line_starts[index] : _line_end(text, line_starts[index])].rstrip("\r")

        def is_blank(index: int) -> bool:
            return not line(index).strip()

        def is_label_only(index: int) -> bool:
            return bool(self._LABEL_ONLY_LINE.match(line(index)))

        def previous_content(index: int) -> int | None:
            index -= 1
            while index >= 0 and is_blank(index):
                index -= 1
            return index if index >= 0 else None

        def is_field_line(index: int) -> bool:
            content = line(index)
            if "。" in content:
                return False
            if is_label_only(index) or self._TYPE_ONLY_LINE.match(content):
                return True
            if any(
                pattern.search(content)
                for pattern in (
                    self._ACCOUNT_FIELD,
                    self._BANK_FIELD,
                    self._BRANCH_FIELD,
                    self._TYPE_FIELD,
                    self._HOLDER_FIELD,
                )
            ):
                return True
            above = previous_content(index)
            return above is not None and is_label_only(above)

        def block_edge(line_index: int, step: int, limit: int) -> int:
            edge, seen, index = line_index, 0, line_index + step
            while 0 <= index < len(line_starts) and seen < limit:
                if not is_blank(index):
                    if not is_field_line(index):
                        break
                    edge, seen = index, seen + 1
                elif 0 <= index + step < len(line_starts) and is_blank(index + step):
                    break
                index += step
            return edge

        for account in self._ACCOUNT_FIELD.finditer(text):
            first = block_edge(text.count("\n", 0, account.start()), -1, self._LINES_BEFORE)
            last = block_edge(text.count("\n", 0, account.end()), 1, self._LINES_AFTER)
            window_start = line_starts[first]
            window_end = _line_end(text, line_starts[last])
            window = text[window_start:window_end]
            banks = list(self._BANK_FIELD.finditer(window))
            branches = list(self._BRANCH_FIELD.finditer(window))
            if not banks and not branches:
                continue
            fields = [
                *banks,
                *branches,
                *self._TYPE_FIELD.finditer(window),
                *self._HOLDER_FIELD.finditer(window),
            ]
            start = min([account.start()] + [window_start + field.start() for field in fields])
            end = max([account.end()] + [window_start + field.end() for field in fields])
            results.append(
                RecognizerResult(
                    entity_type=self.ENTITY,
                    start=start,
                    end=end,
                    score=self.FULL_FIELD_SCORE if banks and branches else self.FIELD_SCORE,
                    recognition_metadata={
                        RecognizerResult.RECOGNIZER_NAME_KEY: self.name,
                        RecognizerResult.RECOGNIZER_IDENTIFIER_KEY: self.id,
                    },
                )
            )
        return results


def _line_end(text: str, start: int) -> int:
    end = text.find("\n", start)
    return len(text) if end == -1 else end


_DISABILITY_CERTIFICATE = re.compile(
    r"身体障害者手帳|精神障害者保健福祉手帳|療育手帳|愛の手帳|愛護手帳|みどりの手帳|障害者手帳"
    r"|disability (?:certificate|handbook)",
    re.IGNORECASE,
)
_DISABILITY_WINDOW = 40
_DISABILITY_POSSESSION = re.compile(r"所持|持って|お持ち|交付を受け|交付され|取得し|保有")
# Generic labels that name some other number (inquiry, phone, order...) are not handbook IDs.
_DISABILITY_FOREIGN_LABEL = re.compile(
    r"(?:問い?合わ?せ|電話|受付|注文|会員|郵便|管理|整理|予約|申込|口座|保険者?"
    r"|(?<![a-z])(?:phone|tel|order|member|inquiry|account|postal|zip|tracking)[ \t]*)$",
    re.IGNORECASE,
)


class JpDisabilityCertificateRecognizer(_JpPatternRecognizer):
    """Detect disability-handbook identifiers near a handbook name and identifier label.

    Numbering is set locally, so there is no national format to validate. A handbook name
    must appear within a short window before or after a labeled identifier in the same
    sentence; only the identifier itself is reported. Grades alone and numbers followed by
    date or count units are not identifiers.
    """

    ENTITY = "JP_DISABILITY_CERTIFICATE_ID"
    _IDENTIFIER = (
        rf"(?P<label>交付番号|手帳番号|番号"
        rf"|(?<![A-Za-zＡ-Ｚａ-ｚ])(?:No[.．]?|number|ID)(?![A-Za-zＡ-Ｚａ-ｚ])|[#＃]|第)"
        rf"{_SPACE}*[:：]?{_SPACE}*(?:は|が)?{_SPACE}*(?:第{_SPACE}*)?"
        rf"(?P<id>(?:[A-ZＡ-Ｚ]{{1,2}}{_DASH}?)?{_DIGIT}{{3,12}})(?:{_SPACE}*号)?"
        rf"(?!{_ALNUM}|[年月日件人枚円回個歳級度])"
    )
    # Labels that only ever name a handbook number may refer back to the previous sentence.
    _HANDBOOK_LABELS = ("交付番号", "手帳番号")
    PATTERNS = [Pattern("Japanese Disability Certificate Identifier", _IDENTIFIER, 0.85)]

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        results = []
        for result in super().analyze(text, entities, nlp_artifacts, regex_flags):
            match = re.match(self._IDENTIFIER, text[result.start : result.end], re.IGNORECASE)
            if match is None:
                continue
            label_start = result.start
            id_start, id_end = result.start + match.start("id"), result.start + match.end("id")
            before = text[max(0, label_start - _DISABILITY_WINDOW) : id_start]
            after = text[result.end : result.end + _DISABILITY_WINDOW]
            sentences = re.split(r"(?<=[。！？!?])", before)
            before = sentences[-1]
            # A handbook-number label may refer back to the previous sentence when that
            # sentence says the person holds or was issued the handbook.
            if (
                match["label"] in self._HANDBOOK_LABELS
                and len(sentences) > 1
                and _DISABILITY_POSSESSION.search(sentences[-2])
            ):
                before = sentences[-2] + before
            after = re.split(r"[。！？!?]", after)[0]
            if match["label"] not in (
                "交付番号",
                "手帳番号",
                "第",
            ) and _DISABILITY_FOREIGN_LABEL.search(text[max(0, label_start - 12) : label_start]):
                continue
            if not (
                _DISABILITY_CERTIFICATE.search(before) or _DISABILITY_CERTIFICATE.search(after)
            ):
                continue
            result.start, result.end = id_start, id_end
            results.append(result)
        return results


_PREFECTURES = (
    "北海道|東京都|京都府|大阪府|青森県|岩手県|宮城県|秋田県|山形県|福島県|"
    "茨城県|栃木県|群馬県|埼玉県|千葉県|神奈川県|新潟県|富山県|石川県|福井県|"
    "山梨県|長野県|岐阜県|静岡県|愛知県|三重県|滋賀県|兵庫県|奈良県|和歌山県|"
    "鳥取県|島根県|岡山県|広島県|山口県|徳島県|香川県|愛媛県|高知県|福岡県|"
    "佐賀県|長崎県|熊本県|大分県|宮崎県|鹿児島県|沖縄県"
)
_PARTICLE = r"[のにでをはがとへも]"
# Ordinance-designated cities (政令指定都市, 20) and Tokyo's 23 special wards: municipalities
# that are commonly written without a prefecture.
_DESIGNATED_CITIES = (
    "札幌|仙台|さいたま|千葉|横浜|川崎|相模原|新潟|静岡|浜松|名古屋|京都|大阪|堺|神戸|"
    "岡山|広島|北九州|福岡|熊本"
)
_TOKYO_WARDS = (
    "千代田|中央|港|新宿|文京|台東|墨田|江東|品川|目黒|大田|世田谷|渋谷|中野|杉並|豊島|北|"
    "荒川|板橋|練馬|足立|葛飾|江戸川"
)
_WELL_KNOWN_MUNICIPALITY = re.compile(rf"(?:{_DESIGNATED_CITIES})市|(?:{_TOKYO_WARDS})区")
_FULL_LOT = re.compile(
    r"丁目|[0-9０-９一二三四五六七八九十〇]番地?|通[^0-9０-９]{0,12}?(?:上る|下る|上ル|下ル|入る|入ル)|"
    r"字[^0-9０-９]{1,10}[0-9０-９]|"
    rf"[0-9０-９]{_DASH}[0-9０-９]{{1,4}}{_DASH}[0-9０-９]"
)


class JpAddressRecognizer(_JpPatternRecognizer):
    """Detect line-local Japanese addresses with municipality and street-level parts.

    Prefecture-anchored addresses match alone. Municipality-anchored ones need an address
    label, or a designated city / Tokyo special ward with a full street lot. Particles
    between components reject ordinary sentences. The score adds up structural evidence:
    prefecture, full block/lot, address label or 〒, and building/floor/room details.
    """

    ENTITY = "JP_ADDRESS"
    PREFECTURE_BASE_SCORE = 0.55
    MUNICIPALITY_BASE_SCORE = 0.45
    FULL_LOT_BONUS = 0.1
    CONTEXT_BONUS = 0.15
    BUILDING_BONUS = 0.05
    MAX_SCORE = 0.9
    _LABELS = r"現住所|自宅住所|住所|本社所在地|所在地|送付先|お?届け先|勤務先|勤務地|address"
    CONTEXT = [
        "住所",
        "所在地",
        "送付先",
        "届け先",
        "勤務先",
        "勤務地",
        "郵便番号",
        "〒",
        "address",
    ]
    _LABEL_PREFIX = re.compile(rf"^(?:{_LABELS}){_SPACE}*(?:[:：]|は|が)?{_SPACE}*", re.IGNORECASE)
    _PROSE = re.compile(r"では|には|にて|について|から|まで|ので|ため")
    _PLACE = r"[一-龯々〆ヶケが之ぁ-んァ-ヺｦ-ﾟー]"
    _NUM = r"[0-9０-９一二三四五六七八九十〇]"
    _MUNICIPALITY = rf"(?:{_PLACE}{{1,10}}?[市区郡町村](?!{_PARTICLE})){{1,3}}"
    _JO = rf"{_NUM}{{1,3}}条(?:[東西南北]{_NUM}{{1,3}}丁目)?"
    _CHOME = rf"{_NUM}{{1,4}}丁目"
    _BANCHI = (
        rf"{_NUM}{{1,4}}(?:番地?(?:{_SPACE}*{_NUM}{{1,4}}号?)?"
        rf"|(?:{_SPACE}*{_DASH}{_SPACE}*{_DIGIT}{{1,4}}){{1,2}}号?"
        rf"|号(?![店機線車館便口]))"
    )
    _LOT = (
        rf"(?:(?:{_JO}|{_CHOME}){_SPACE}*{_BANCHI}|{_BANCHI}|{_JO}|{_CHOME})"
        rf"(?![0-9０-９])"
    )
    _KYOTO_STREET = (
        rf"{_PLACE}{{1,10}}?通{_PLACE}{{0,10}}?"
        rf"(?:上る|下る|上ル|下ル|西入る?|東入る?|西入ル|東入ル)"
        rf"{_PLACE}{{0,15}}?{_SPACE}*{_DIGIT}{{1,4}}(?:番地?)?"
        rf"(?:{_SPACE}*{_DASH}{_SPACE}*{_DIGIT}{{1,4}}){{0,2}}(?![0-9０-９])"
    )
    _DISTRICT = rf"{_SPACE}*{_PLACE}{{0,20}}?(?<!{_PARTICLE}){_SPACE}*"
    _BUILDING_SUFFIX = r"(?:ビル(?:ディング)?|マンション|ハイツ|号棟|号館|棟|タワー|レジデンス|コーポ|アパート|ハウス|荘)"
    _BUILDING = (
        rf"{_SPACE}*(?:{_PLACE}|{_ALNUM}){{1,25}}?"
        rf"{_BUILDING_SUFFIX}(?:(?:{_PLACE}|{_ALNUM}){{0,12}}?{_BUILDING_SUFFIX})?"
    )
    _FLOOR = rf"{_SPACE}*(?:{_DIGIT}{{1,3}}(?:階|[FＦ](?!{_ALNUM})))"
    _ROOM = rf"{_SPACE}*{_DIGIT}{{1,5}}号室"
    # Any building name (no hiragana, so no prose) counts when a floor number follows it.
    _NAMED_FLOOR = rf"{_SPACE}*[一-龯々ァ-ヺーA-Za-zＡ-Ｚａ-ｚ0-9０-９]{{1,25}}?(?={_FLOOR})"
    _TAIL = rf"(?:{_BUILDING}|{_NAMED_FLOOR})?(?:{_FLOOR})?(?:{_ROOM})?"
    _HAS_BUILDING = re.compile(rf"{_BUILDING}|{_FLOOR}|{_ROOM}")
    # Rural 大字/字 addresses often end in a bare lot number: "大字湯本字新林212".
    _AZA_LOT = (
        rf"{_DISTRICT}字{_PLACE}{{1,10}}?{_SPACE}*{_DIGIT}{{1,5}}"
        rf"(?:{_SPACE}*{_DASH}{_SPACE}*{_DIGIT}{{1,4}}){{0,2}}(?![0-9０-９])"
    )
    _STREET = rf"(?:{_KYOTO_STREET}|{_DISTRICT}{_LOT}|{_AZA_LOT})"
    # Town names may begin or end with particle-like hiragana (羽曳野市はびきの, つくば市みどりの).
    # This variant drops the particle checks, so analyze() accepts it only when a
    # prefecture or address label anchors it and a full block/lot number follows.
    _LOOSE_PATTERN_NAME = "Japanese Anchored Address Without Particle Checks"
    _LOOSE_MUNICIPALITY = rf"(?:{_PLACE}{{1,10}}?[市区郡町村]){{1,3}}"
    _LOOSE_DISTRICT = rf"{_SPACE}*{_PLACE}{{0,20}}?{_SPACE}*"
    PATTERNS = [
        Pattern(
            "Japanese Prefecture-Anchored Address",
            rf"(?:〒{_SPACE}*{_DIGIT}{{3}}{_DASH}?{_DIGIT}{{4}}{_SPACE}*)?"
            rf"(?:{_PREFECTURES})(?!{_PARTICLE}){_SPACE}*{_MUNICIPALITY}{_STREET}{_TAIL}",
            0.6,
        ),
        Pattern(
            "Japanese Municipality-Anchored Address",
            rf"(?<![一-龯々ぁ-んァ-ヺｦ-ﾟー]){_MUNICIPALITY}{_STREET}{_TAIL}",
            0.6,
        ),
        Pattern(
            _LOOSE_PATTERN_NAME,
            rf"(?:〒{_SPACE}*{_DIGIT}{{3}}{_DASH}?{_DIGIT}{{4}}{_SPACE}*)?"
            rf"(?:(?:{_PREFECTURES})(?!{_PARTICLE}){_SPACE}*|(?<![一-龯々ぁ-んァ-ヺｦ-ﾟー]))"
            rf"{_LOOSE_MUNICIPALITY}{_LOOSE_DISTRICT}{_LOT}{_TAIL}",
            0.6,
        ),
    ]

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        results = []
        for result in super().analyze(text, entities, nlp_artifacts, regex_flags):
            span = text[result.start : result.end]
            if self._PROSE.search(span):
                continue
            has_context = text[result.start] == "〒" or has_jp_context_keyword(
                text, result.start, result.end, self.CONTEXT
            )
            label = self._LABEL_PREFIX.match(span)
            if label:
                has_context = True
                result.start += label.end()
                span = text[result.start : result.end]
            has_full_lot = bool(_FULL_LOT.search(span))
            prefecture_anchored = bool(re.match(rf"〒|{_PREFECTURES}", span))
            explanation = result.analysis_explanation
            if (
                explanation is not None
                and explanation.pattern_name == self._LOOSE_PATTERN_NAME
                and not ((prefecture_anchored or has_context) and has_full_lot)
            ):
                continue
            if not (prefecture_anchored or has_context) and not (
                _WELL_KNOWN_MUNICIPALITY.match(span) and has_full_lot
            ):
                continue
            score = (
                self.PREFECTURE_BASE_SCORE if prefecture_anchored else self.MUNICIPALITY_BASE_SCORE
            )
            score += self.FULL_LOT_BONUS if has_full_lot else 0
            score += self.CONTEXT_BONUS if has_context else 0
            score += self.BUILDING_BONUS if self._HAS_BUILDING.search(span) else 0
            result.score = round(min(score, self.MAX_SCORE), 2)
            results.append(result)
        return EntityRecognizer.remove_duplicates(results)


_OPEN_BRACKETS = "【〔［[（(《＜<"
_CLOSE_BRACKETS = "】〕］]）)》＞>"
_BOXED_SECRET = (
    r"(?:〔(?:極)?秘〕|［(?:極)?秘］|【(?:極)?秘(?:文書)?】|\((?:極)?秘\)|（(?:極)?秘）)"
)
_SECRET_MARK = rf"(?:{_BOXED_SECRET}|極秘(?!密))"
_CONFIDENTIAL_TERMS = (
    rf"{_SECRET_MARK}|{_bounded(r'Confidential')}|{_bounded(r'INTERNAL USE ONLY')}|社外秘|部外秘|社内限り|関係者外秘|マル秘|㊙"
    r"|機密性[1-3１-３]情報|要機密|複製禁止|持ち?出し?禁止|配布禁止|読後廃棄|取扱注意|機密(?!性)"
)
_SECURITY_TERMS = (
    rf"特定秘密|特別防衛秘密|重要経済安保情報|省秘|取扱厳重注意"
    rf"|{_bounded(r'TOP SECRET')}|{_bounded(r'FOR OFFICIAL USE ONLY')}"
)
_ANY_MARK = re.compile(
    rf"{_CONFIDENTIAL_TERMS}|{_SECURITY_TERMS}|防衛秘密"
    r"|(?:取扱者以外|関係者以外)?(?:閲覧|開示|転載|複写)禁止|取扱者限り|無断転載禁止",
    re.IGNORECASE,
)
_MARK_FILLER = re.compile(
    rf"[\s・/／|｜、，,。.:：{re.escape(JP_DASH_CHARACTERS)}"
    rf"{re.escape(_OPEN_BRACKETS + _CLOSE_BRACKETS)}]+"
)
_MARK_LABEL = re.compile(
    r"^\s*[^\s:：]{0,10}?(?:区分|分類|格付け?|指定|表示|classification|marking)\s*[:：]\s*$",
    re.IGNORECASE,
)
_MARK_PROSE_SUFFIX = re.compile(
    r"^(?:の|を|が|は|に|で|と|も|について|として|保護法|法|制度|事件|報道|漏えい|漏洩)"
)
_BRACKETED_MARK_PROSE_SUFFIX = re.compile(r"^(?:の|を|が|について|として)")


def _is_document_marking(text: str, start: int, end: int) -> bool:
    """Return True when a span is placed like a document marking, not used in prose."""
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    line_end = len(text) if line_end == -1 else line_end
    before = text[line_start:start]
    after = text[end:line_end].rstrip("\r")
    span = text[start:end]

    stripped_before = before.rstrip(" \t　")
    stripped_after = after.lstrip(" \t　")
    bracketed = (
        span[0] in _OPEN_BRACKETS
        or span == "㊙"
        or (
            stripped_before[-1:] in tuple(_OPEN_BRACKETS)
            and stripped_after[:1] in tuple(_CLOSE_BRACKETS)
        )
    )
    following = stripped_after
    if stripped_after[:1] in tuple(_CLOSE_BRACKETS):
        following = stripped_after[1:].lstrip(" \t　")
    # A bracketed stamp (【社外秘】) is a marking unless a modifying particle shows it is
    # talked about ("【社外秘】の資料"). Single characters that begin ordinary words (法務部,
    # はじめに, とりまとめ) do not count there.
    if bracketed:
        return not _BRACKETED_MARK_PROSE_SUFFIX.match(following)
    if _MARK_PROSE_SUFFIX.match(following):
        return False

    if not _MARK_FILLER.sub("", _ANY_MARK.sub("", before + after)):
        return True
    if not before.strip() and stripped_after[:1] in (":", "："):
        return True
    if _MARK_LABEL.match(before):
        return True
    return span.isascii() and span.isupper() and not before.strip()


class _JpDocumentMarkingRecognizer(_JpPatternRecognizer):
    # Self-declarations ("本書は社外秘です") are markings even though they read as sentences.
    _DECLARATION: re.Pattern[str] | None = None
    # Questions and definitions ("社外秘ですか？", "社外秘とは") talk about a marking.
    _QUESTION_AFTER = re.compile(
        r"[ \t　]*(?:(?:です|でしょう|でした)?(?:か(?![らわ])|[？?])|とは|って(?:何|なに))"
    )

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        return [
            result
            for result in super().analyze(text, entities, nlp_artifacts, regex_flags)
            if not self._QUESTION_AFTER.match(text, result.end)
            and (
                (
                    self._DECLARATION is not None
                    and self._DECLARATION.fullmatch(text[result.start : result.end])
                )
                or _is_document_marking(text, result.start, result.end)
            )
        ]


_DECLARED_SUBJECT = (
    r"(?:本|この|当|添付の?)(?:書|文書|資料|書類|メール|ファイル|ドキュメント|議事録|報告書|"
    r"情報|内容|ページ)(?:の内容)?(?:は|につきましては)"
)
_DECLARED_CLASS = r"(?:社外秘|部外秘|極秘|社内限り|関係者外秘|機密情報|秘密情報|機密文書|機密)"
_DECLARATION_PATTERN = (
    rf"{_DECLARED_SUBJECT}{_SPACE}*{_DECLARED_CLASS}(?:扱い|事項)?"
    rf"(?:です|となります|であり|のため|につき|に該当します|に当たります)"
    rf"|{_bounded(r'This (?:document|e-?mail|message|material|file) (?:is|contains) (?:strictly )?(?:confidential|proprietary)')}"
)


class JpConfidentialClassificationRecognizer(_JpDocumentMarkingRecognizer):
    """Detect confidential markings placed as document labels, headers, or stamps.

    Also reports explicit self-declarations about the current document, such as
    "本書は社外秘です"; mentions of other material ("社外秘の資料を送る") are not reported.
    """

    ENTITY = "JP_CONFIDENTIAL_CLASSIFICATION"
    PATTERNS = [
        Pattern("Japanese Confidential Classification", _CONFIDENTIAL_TERMS, 0.8),
        Pattern("Japanese Confidentiality Declaration", _DECLARATION_PATTERN, 0.75),
    ]
    _DECLARATION = re.compile(_DECLARATION_PATTERN, re.IGNORECASE)


_HONORIFIC_EXCLUSIONS = frozenset(
    {
        "客",
        "皆",
        "みな",
        "みんな",
        "各位",
        "関係者",
        "関係各位",
        "担当",
        "担当者",
        "神",
        "仏",
        "疲れ",
        "苦労",
        "世話",
        "先生方",
        "様方",
        "奥",
        "家族",
        "利用者",
        "会員",
        "皆々",
        "どなた",
        "あなた",
        "貴殿",
    }
)
# Organization units addressed with 様 ("渋谷店様", "人事課様"). 部 and 室 are not listed
# alone because they end common surnames (阿部, 服部, 氷室); see _HONORIFIC_DEPARTMENT.
_HONORIFIC_ORG_SUFFIXES = (
    "店",
    "支店",
    "支社",
    "本社",
    "営業所",
    "事業所",
    "センター",
    "課",
    "局",
    "係",
)
_HONORIFIC_DEPARTMENT = re.compile(
    r"(?:営業|人事|総務|経理|財務|法務|開発|技術|企画|広報|管理|製造|購買|資材|品質|事業|"
    r"経営|業務|販売|物流|生産|研究|設計|監査|秘書|庶務|調達|情報|社長|本)(?:本?部|室)$"
)
# Place names that are not also common surnames (千葉, 渋谷, 山口 etc. stay detectable).
_HONORIFIC_PLACE_NAMES = frozenset(
    {"日本", "東京", "東京都", "大阪", "大阪府", "京都", "京都府", "北海道", "神奈川", "埼玉"}
    | {"愛知", "兵庫", "横浜", "名古屋", "新宿", "池袋", "札幌", "神戸", "博多"}
)
# Ordinary words that merely end in an honorific character: 製品仕様, 同様, たくさん.
_HONORIFIC_WORD_ENDINGS = ("仕様", "同様", "多様", "模様", "異様", "一様", "たくさん")
# A particle between kanji ("前回と同", "東京の田中") means the span is a phrase, not a name.
_HONORIFIC_PARTICLE = re.compile(r"[一-龯々][のはをにがとでもへ][一-龯々]")
_JOB_TITLES = (
    "代表取締役社長",
    "代表取締役",
    "取締役",
    "執行役員",
    "副社長",
    "社長",
    "会長",
    "専務",
    "常務",
    "本部長",
    "事業部長",
    "部長",
    "次長",
    "課長",
    "係長",
    "主任",
    "室長",
    "支店長",
    "所長",
    "店長",
    "センター長",
    "グループ長",
    "チーム長",
    "マネージャー",
    "リーダー",
    "担当",
)


class JpHonorificFullNameRecognizer(_JpPatternRecognizer):
    """Detect Japanese-script names followed by honorifics in labeled or salutation context."""

    ENTITY = "JP_HONORIFIC_FULL_NAME"
    _NAME = r"[一-龯々ぁ-んァ-ヺｦ-ﾟ]"
    _HONORIFIC = re.compile(rf"{_SPACE}*(?:様|さま|殿|氏|先生|さん|君)$")
    PATTERNS = [
        Pattern(
            "Japanese Honorific Name",
            _bounded(
                rf"(?:{_NAME}{{2,8}}|{_NAME}{{1,4}}{_SPACE}+{_NAME}{{1,5}})"
                rf"{_SPACE}*(?:様|さま|殿|氏|先生|さん|君)(?!方)",
                _NAME,
            ),
            0.35,
        )
    ]
    CONTEXT = ["氏名", "宛名", "担当者", "お名前", "full name", "attention", "recipient"]
    CONTEXT_SCORE = 0.6
    _SALUTATION_END = re.compile(rf"^{_SPACE}*(?:[、,，]|\r?$)")
    # A department plus job title before the name, e.g. "営業部長 山田花子様".
    _TITLE_PREFIX = re.compile(rf"[一-龯々ァ-ヺー]{{0,8}}?(?:{'|'.join(_JOB_TITLES)})")
    # Self-introductions: "株式会社ABCの山田です", "営業部の山田太郎です", "山田と申します".
    # The leading whitespace is a single run and org starts with a non-space character, so
    # long whitespace cannot be split between several optional parts (catastrophic
    # backtracking on padded prompts).
    _SELF_INTRO = re.compile(
        r"(?:^|(?<=[。、！!\n]))[ \t　、]*(?:(?:私は?|わたくし(?:は)?|弊社)[ \t　、]*)?"
        r"(?:(?P<org>(?=[^\s、。の])(?:[^、。の\n]{0,30}?(?:株式会社|有限会社|合同会社)"
        r"[^、。の\n]{0,30}?"
        r"|[^、。の\n]{0,30}?(?:[部課室]|チーム|事務所|センター|グループ|[^\s、。の]社)))の)?"
        r"(?P<name>[一-龯々]{1,4}(?:[ \t　]?[一-龯々ぁ-んァ-ヺ]{1,4})?)"
        r"(?P<tail>と申します|と申しま|です(?=[。、！!\s]|$))",
        re.MULTILINE,
    )
    _SELF_INTRO_NON_NAMES = frozenset(
        {"担当", "代表", "窓口", "方針", "予定", "資料", "製品", "商品", "回答", "対応", "内容"}
        | {"結果", "案内", "所属", "一員", "社員", "以上", "本日", "今回", "前回", "次回", "当社"}
        | {"連絡", "報告", "確認", "提案", "依頼", "請求", "見積", "納品", "発注", "注文", "相談"}
        | {"質問", "件名", "用件", "目的", "理由", "問題", "課題", "状況", "詳細", "概要", "日程"}
    )
    _SELF_INTRO_NON_NAME_SUFFIX = tuple("者員長部課室社所店局") + _JOB_TITLES
    # Common noun endings for the "<org>の<noun>です" form: 見積書, 新製品, 会議. 中 and 目
    # are left out because they end common surnames (田中, 夏目).
    _SELF_INTRO_NOUN_SUFFIX = tuple(
        "書品議料案表票類物図版器機件費額量式性的等化帳誌紙稿集録会策題点"
    )
    # "〇〇部の山田です" is ambiguous on its own ("営業部の判断です"); it needs a company
    # name or an e-mail opening greeting before it.
    _LEGAL_ENTITY = re.compile(r"株式会社|有限会社|合同会社")
    _GREETING = re.compile(r"お世話になって|初めまして|はじめまして|突然のご連絡|失礼いたします")

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        if self.ENTITY not in entities:
            return []
        results = []
        for result in super().analyze(text, entities, nlp_artifacts, regex_flags):
            if not self._trim_and_check_name(text, result):
                continue
            line_start = text.rfind("\n", 0, result.start) + 1
            line_end = text.find("\n", result.end)
            after = text[result.end : len(text) if line_end == -1 else line_end]
            prefix = text[line_start : result.start].strip(" \t　")
            is_salutation = (
                not prefix
                or bool(self._TITLE_PREFIX.fullmatch(prefix))
                or bool(_HONORIFIC_DEPARTMENT.search(prefix))
                or prefix.endswith(_HONORIFIC_ORG_SUFFIXES)
            ) and self._SALUTATION_END.match(after)
            if is_salutation or has_jp_context_keyword(
                text, result.start, result.end, self.CONTEXT
            ):
                result.score = self.CONTEXT_SCORE
                results.append(result)
        results.extend(self._self_introductions(text))
        return EntityRecognizer.remove_duplicates(results)

    def _self_introductions(self, text: str) -> list[RecognizerResult]:
        results = []
        for match in self._SELF_INTRO.finditer(text):
            name = re.sub(rf"{_SPACE}+", "", match["name"])
            if match["tail"] == "です" and not (
                match["org"]
                and (
                    self._LEGAL_ENTITY.search(match["org"])
                    or self._GREETING.search(text[max(0, match.start() - 30) : match.start()])
                )
            ):
                continue
            if (
                len(name) < 2
                or name in self._SELF_INTRO_NON_NAMES
                or name in _HONORIFIC_EXCLUSIONS
                or name.endswith(self._SELF_INTRO_NON_NAME_SUFFIX)
                or (match["tail"] == "です" and name.endswith(self._SELF_INTRO_NOUN_SUFFIX))
            ):
                continue
            results.append(
                RecognizerResult(
                    entity_type=self.ENTITY,
                    start=match.start("name"),
                    end=match.end("name"),
                    score=self.CONTEXT_SCORE,
                    recognition_metadata={
                        RecognizerResult.RECOGNIZER_NAME_KEY: self.name,
                        RecognizerResult.RECOGNIZER_IDENTIFIER_KEY: self.id,
                    },
                )
            )
        return results

    def _trim_and_check_name(self, text: str, result: RecognizerResult) -> bool:
        span = text[result.start : result.end]
        if re.sub(rf"{_SPACE}+", "", span).endswith(_HONORIFIC_WORD_ENDINGS):
            return False
        name = self._HONORIFIC.sub("", span)
        # _NAME excludes "ー", so "センター長 山田様" matches from "長"; include the katakana
        # word before the match when looking for a job title.
        lead_match = re.search(r"[ァ-ヺーｦ-ﾟ]+$", text[: result.start])
        lead = lead_match.group() if lead_match else ""
        title_end = max(
            (
                (lead + name).rfind(title) + len(title) - len(lead)
                for title in _JOB_TITLES
                if title in lead + name
            ),
            default=0,
        )
        if title_end > 0:
            trimmed = name[title_end:]
            result.start += len(span) - len(span[title_end:].lstrip(" \t　"))
            name = trimmed
        # A department before the name ("総務部 鈴木様") is not part of the name.
        parts = re.split(rf"({_SPACE}+)", name, maxsplit=1)
        if len(parts) == 3 and (
            _HONORIFIC_DEPARTMENT.search(parts[0]) or parts[0].endswith(_HONORIFIC_ORG_SUFFIXES)
        ):
            result.start += len(parts[0]) + len(parts[1])
            name = parts[2]
        compact = re.sub(rf"{_SPACE}+", "", name)
        if len(compact) < 2 or compact[0] in "おご" or "様" in compact:
            return False
        return not (
            compact in _HONORIFIC_EXCLUSIONS
            or compact in _HONORIFIC_PLACE_NAMES
            or compact.endswith(_HONORIFIC_ORG_SUFFIXES)
            or _HONORIFIC_DEPARTMENT.search(compact)
            or _HONORIFIC_PARTICLE.search(compact)
        )


_MEISHI_TITLES = "|".join(_JOB_TITLES[:-1])
_MEISHI_NON_NAME_SUFFIX = tuple("部課室社局所店会都道府県市区町村係班科院校館") + _JOB_TITLES


class JpMeishiBlockRecognizer(LocalRecognizer):
    """Detect business-card or e-mail signature blocks naming a person and organization.

    A block must name a person and an organization and carry contact details (phone,
    e-mail, postal code, or a prefecture-led address). A department, job title, or postal
    code raises confidence. Fields may be on separate lines or on one line separated by 、
    or runs of two or more spaces. There is no official business-card layout, so this is a
    co-occurrence heuristic.
    """

    ENTITY = "JP_MEISHI_BLOCK"
    _ORGANIZATION = re.compile(
        r"株式会社|有限会社|合同会社|合資会社|合名会社|(?:一般|公益)(?:社団|財団)法人"
        r"|\([ \t]*株[ \t]*\)|\b(?:Co\.,? ?Ltd\.?|Inc\.|Corporation|K\.K\.)",
        re.IGNORECASE,
    )
    _TITLED_NAME = re.compile(
        rf"(?:{_MEISHI_TITLES})[ \t:]+([一-龯々]{{1,4}})[ \t]?([一-龯々ぁ-んァ-ヺ]{{1,4}})"
        r"(?![一-龯々ぁ-んァ-ヺ])"
    )
    _ROMAJI = r"(?:[ \t]*[(（][ \t]*[A-Za-z][A-Za-z .'-]{1,40}[)）])?"
    _SPACED_NAME = re.compile(
        rf"(?m)^[ \t]*([一-龯々]{{1,4}})[ \t]+([一-龯々ぁ-んァ-ヺ]{{1,4}}){_ROMAJI}[ \t]*$"
    )
    _LABELED_NAME = re.compile(
        r"(?:氏名|担当者?|名前)[ \t]*[:：][ \t]*([一-龯々]{1,4})[ \t]?([一-龯々ぁ-んァ-ヺ]{1,4})"
    )
    _FIRST_LINE_NAME = re.compile(rf"^[ \t]*([一-龯々]{{2,6}}){_ROMAJI}[ \t]*$")
    # Any other line holding just a 3-5 kanji name, optionally with its romaji reading.
    _NAME_LINE = re.compile(rf"(?m)^[ \t]*([一-龯々]{{3,5}}){_ROMAJI}[ \t]*$")
    _ROMAJI_LINE = re.compile(r"(?m)^[ \t]*[(（]?[A-Z][a-z]+ [A-Z][A-Za-z]+[)）]?[ \t]*$")
    _DEPARTMENT = re.compile(
        r"[一-龯々ァ-ヺー]{1,10}(?:本部|部|課|室|グループ|センター)(?![一-龯々])"
    )
    _TITLE = re.compile(_MEISHI_TITLES)
    _ADDRESS = re.compile(rf"(?:{_PREFECTURES})[^\n]{{1,20}}?[市区町村郡]")
    _EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
    _POSTAL = re.compile(rf"〒[ \t]*[0-9]{{3}}{_DASH}?[0-9]{{4}}(?![0-9])")
    _PHONE_LABEL = re.compile(r"(?:TEL|FAX|電話|携帯|Mobile|Phone)[ \t:]*([^\r\n]+)", re.IGNORECASE)
    _DELIMITER = re.compile(r"^[ \t　]*(?:[-‐―ー=_*━─~〜]{2,}[ \t　]*)?$")
    _SEGMENT_SEPARATOR = re.compile(r"(、|[ \t　]{2,})")
    # A full signature (company, department, title, name, postal code, address, building,
    # TEL, FAX, mobile, e-mail, URL) runs to about 12 lines; MAX_BLOCK_CHARS bounds size.
    MAX_BLOCK_SEGMENTS = 16
    MAX_BLOCK_CHARS = 400

    def __init__(self, supported_language: str = "en") -> None:
        super().__init__(supported_entities=[self.ENTITY], supported_language=supported_language)

    def load(self) -> None:
        pass

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
    ) -> list[RecognizerResult]:
        if self.ENTITY not in entities:
            return []

        results: list[RecognizerResult] = []
        block: list[tuple[int, int]] = []
        offset = 0
        for line in text.splitlines(keepends=True):
            content = line.rstrip("\r\n")
            if self._DELIMITER.match(content):
                self._append_block_result(text, block, results)
                block = []
            else:
                # One-line cards list their fields with 、 or wide spaces instead of newlines.
                position = offset
                for index, part in enumerate(self._SEGMENT_SEPARATOR.split(content)):
                    if index % 2 == 0 and part.strip(" \t　"):
                        block.append((position, position + len(part)))
                    position += len(part)
            offset += len(line)
        self._append_block_result(text, block, results)
        return results

    def _has_person(self, normalized: str) -> bool:
        first_line = self._FIRST_LINE_NAME.match(normalized.split("\n", 1)[0])
        if first_line and self._is_name(first_line[1]):
            return True
        lines = normalized.split("\n")
        for index, line in enumerate(lines):
            name_line = self._NAME_LINE.match(line)
            if not name_line or not self._is_name(name_line[1]):
                continue
            # A mid-block kanji line counts when it carries or is followed by a romaji
            # reading, or sits directly below a department or job-title line.
            neighbours = lines[max(0, index - 1) : index] + lines[index + 1 : index + 2]
            if (
                "(" in line
                or "（" in line
                or any(self._ROMAJI_LINE.match(other) for other in lines[index + 1 : index + 2])
                or any(
                    self._DEPARTMENT.search(other) or self._TITLE.search(other)
                    for other in neighbours
                )
            ):
                return True
        for pattern in (self._TITLED_NAME, self._SPACED_NAME, self._LABELED_NAME):
            for match in pattern.finditer(normalized):
                if not any(
                    part.endswith(_MEISHI_NON_NAME_SUFFIX) or part in _JOB_TITLES
                    for part in match.groups()
                ):
                    return True
        return False

    def _is_name(self, candidate: str) -> bool:
        return not (
            candidate.endswith(_MEISHI_NON_NAME_SUFFIX) or self._ORGANIZATION.search(candidate)
        )

    def _has_contact(self, normalized: str) -> bool:
        return bool(
            self._EMAIL.search(normalized)
            or self._POSTAL.search(normalized)
            or self._ADDRESS.search(normalized)
            or find_jp_phone_spans(normalized)
        ) or any(
            any(PhoneNumberMatcher(match[1], "JP"))
            for match in self._PHONE_LABEL.finditer(normalized)
        )

    def _append_block_result(
        self, text: str, lines: list[tuple[int, int]], results: list[RecognizerResult]
    ) -> None:
        if not lines or len(lines) > self.MAX_BLOCK_SEGMENTS:
            return
        start, end = lines[0][0], lines[-1][1]
        if end - start > self.MAX_BLOCK_CHARS:
            return
        normalized = "\n".join(unicodedata.normalize("NFKC", text[s:e]) for s, e in lines)
        if not (
            self._ORGANIZATION.search(normalized)
            and self._has_person(normalized)
            and self._has_contact(normalized)
        ):
            return
        boosted = (
            self._DEPARTMENT.search(normalized)
            or self._TITLE.search(normalized)
            or self._POSTAL.search(normalized)
        )
        results.append(
            RecognizerResult(
                entity_type=self.ENTITY,
                start=start,
                end=end,
                score=0.85 if boosted else 0.75,
                recognition_metadata={
                    RecognizerResult.RECOGNIZER_NAME_KEY: self.name,
                    RecognizerResult.RECOGNIZER_IDENTIFIER_KEY: self.id,
                },
            )
        )


class JpInvoiceRegNumberRecognizer(_JpContextualRecognizer):
    """Detect invoice registration numbers; corporate-number checksum is only a booster."""

    ENTITY = "JP_INVOICE_REG_NUMBER"
    PATTERNS = [
        Pattern(
            "Japanese Invoice Registration Number",
            _bounded(rf"[TＴ]{_DIGIT}{{13}}"),
            0.35,
        )
    ]
    CONTEXT = ["登録番号", "適格請求書", "invoice", "インボイス", "invoice registration number"]
    CONTEXT_SCORE = 0.65

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        results = super().analyze(text, entities, nlp_artifacts, regex_flags)
        for result in results:
            digits = normalize_jp_numeric_candidate(text[result.start + 1 : result.end])
            if digits[0] == JpCorporateNumberRecognizer.calculate_check_digit(digits[1:]):
                result.score = 0.85
        return results


_EMPLOYMENT_NUMBER = _bounded(rf"{_DIGIT}{{4}}{_SEP}?{_DIGIT}{{6}}{_SEP}?{_DIGIT}")
_LABOR_NUMBER = _bounded(
    rf"{_DIGIT}{{2}}{_SEP}?[13１３]{_SEP}?{_DIGIT}{{2}}{_SEP}?{_DIGIT}{{6}}{_SEP}?{_DIGIT}{{3}}"
)


class JpEmploymentInsuranceNumberRecognizer(_JpContextualRecognizer):
    """Detect 4-6-1 employment-insurance numbers without unverified checksum rejection."""

    ENTITY = "JP_EMPLOYMENT_INSURANCE_NUMBER"
    PATTERNS = [Pattern("Japanese Employment Insurance Number", _EMPLOYMENT_NUMBER, 0.3)]
    CONTEXT = [
        "雇用保険被保険者番号",
        "雇用保険番号",
        "雇用保険被保険者証",
        "雇用保険",
        "被保険者番号",
        "資格取得等確認通知書",
        "離職票",
        "employment insurance insured number",
    ]
    CONTEXT_SCORE = 0.65
    # The office number shares the 4-6-1 shape; it is JP_SOCIAL_INSURANCE_OFFICE_ID.
    _OFFICE_LABEL = re.compile(r"事業所番号|適用事業所|office number", re.IGNORECASE)

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        return [
            result
            for result in super().analyze(text, entities, nlp_artifacts, regex_flags)
            if not self._OFFICE_LABEL.search(text[max(0, result.start - 15) : result.start])
        ]


class JpSocialInsuranceOfficeIdRecognizer(_JpPatternRecognizer):
    """Detect context-labeled Japanese labor and social-insurance office identifiers."""

    ENTITY = "JP_SOCIAL_INSURANCE_OFFICE_ID"
    _LABOR_CONTEXT = ["労働保険番号", "labor insurance number", "labour insurance number"]
    _EMPLOYMENT_CONTEXT = ["雇用保険適用事業所番号", "employment insurance office number"]
    _PENSION_CONTEXT = ["事業所整理記号", "pension office symbol", "pension office number"]
    PATTERNS = [
        Pattern("Japanese Labor Insurance Number", _LABOR_NUMBER, 0.3),
        Pattern("Japanese Employment Insurance Office Number", _EMPLOYMENT_NUMBER, 0.3),
        Pattern(
            "Japanese Pension Office Identifier",
            _bounded(
                rf"{_DIGIT}{{1,2}}{_SEP}?(?:{_KATAKANA}){{1,4}}(?![ァ-ヺｦ-ﾟ])"
                rf"(?:{_SEP}(?:事業所番号{_SPACE}*[:：]?{_SPACE}*)?{_DIGIT}{{1,5}})?"
            ),
            0.25,
        ),
    ]

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        if self.ENTITY not in entities:
            return []
        results = []
        for result in super().analyze(text, entities, nlp_artifacts, regex_flags):
            candidate = text[result.start : result.end]
            if re.fullmatch(_LABOR_NUMBER, candidate):
                if not 1 <= int(candidate[:2]) <= 47:
                    continue
                context, score = self._LABOR_CONTEXT, 0.75
            elif re.fullmatch(_EMPLOYMENT_NUMBER, candidate):
                context, score = self._EMPLOYMENT_CONTEXT, 0.65
            else:
                context, score = self._PENSION_CONTEXT, 0.6
            if has_jp_context_keyword(text, result.start, result.end, context):
                result.score = score
                results.append(result)
        return results


_KANJI_DIGIT = "〇零一二三四五六七八九壱弐参"
_ERA_NUMBER = rf"(?:{_DIGIT}{{1,4}}|[{_KANJI_DIGIT}十百千]{{1,4}})"
_ERA_NAME = r"明治|大正|昭和|平成|令和|㍾|㍽|㍼|㍻|㋿|[MTSHRＭＴＳＨＲ]"
_ERA_DATE = (
    rf"(?P<era>{_ERA_NAME}){_SPACE}*(?P<year>元|{_ERA_NUMBER}){_SPACE}*年{_SPACE}*"
    rf"(?P<month>{_ERA_NUMBER}){_SPACE}*月{_SPACE}*(?P<day>{_ERA_NUMBER}){_SPACE}*日"
)
_ERA_DOTTED_DATE = (
    rf"(?P<era>{_ERA_NAME}){_SPACE}*(?P<year>{_ERA_NUMBER})(?P<sep>[.．/／]|{_DASH})"
    rf"(?P<month>{_ERA_NUMBER})(?P=sep)(?P<day>{_ERA_NUMBER})"
)


class JpEraDateRecognizer(_JpContextualRecognizer):
    """Detect valid Japanese-era dates only when birth-date context is present."""

    ENTITY = "JP_DATE_OF_BIRTH"
    PATTERNS = [
        Pattern("Japanese Era Date", _bounded(_ERA_DATE), 0.35),
        Pattern("Abbreviated Japanese Era Date", _bounded(_ERA_DOTTED_DATE), 0.35),
    ]
    CONTEXT = ["生年月日", "生まれ", "誕生日", "date of birth", "born"]
    CONTEXT_SCORE = 0.8
    # "昭和50年4月1日生" (born); 生 followed by another kanji is a different word (生産).
    _BIRTH_SUFFIX = re.compile(r"生(?![一-龯々])")

    def _has_context(self, text: str, result: RecognizerResult) -> bool:
        return bool(self._BIRTH_SUFFIX.match(text, result.end)) or super()._has_context(
            text, result
        )

    ERA_RANGES = {
        "明治": (1868, date(1873, 1, 1), date(1912, 7, 30)),
        "大正": (1912, date(1912, 7, 30), date(1926, 12, 25)),
        "昭和": (1926, date(1926, 12, 25), date(1989, 1, 8)),
        "平成": (1989, date(1989, 1, 8), date(2019, 5, 1)),
        "令和": (2019, date(2019, 5, 1), None),
    }
    ABBREVIATIONS = {"M": "明治", "T": "大正", "S": "昭和", "H": "平成", "R": "令和"}

    def invalidate_result(self, pattern_text: str) -> bool:
        candidate = unicodedata.normalize("NFKC", pattern_text).upper()
        match = re.fullmatch(_ERA_DATE, candidate) or re.fullmatch(_ERA_DOTTED_DATE, candidate)
        if not match:
            return True
        era = self.ABBREVIATIONS.get(match["era"], match["era"])
        era_year = 1 if match["year"] == "元" else _parse_japanese_number(match["year"])
        if era_year is None or era_year < 1:
            return True
        month = _parse_japanese_number(match["month"])
        day = _parse_japanese_number(match["day"])
        if month is None or day is None:
            return True
        first_year, start, end = self.ERA_RANGES[era]
        try:
            converted = date(first_year + era_year - 1, month, day)
        except ValueError:
            return True
        return (
            converted < start or (end is not None and converted >= end) or converted > date.today()
        )


def _parse_japanese_number(value: str) -> int | None:
    if value.isascii() and value.isdecimal():
        return int(value)
    digits = dict(zip(_KANJI_DIGIT, (0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3)))
    units = {"十": 10, "百": 100, "千": 1000}
    if all(char in digits for char in value):
        return int("".join(str(digits[char]) for char in value))
    total, previous_unit = 0, 10000
    current: int | None = None
    for char in value:
        if char in digits:
            if current is not None or digits[char] == 0:
                return None
            current = digits[char]
        else:
            unit = units[char]
            if unit >= previous_unit:
                return None
            total += (current or 1) * unit
            previous_unit, current = unit, None
    return total + (current or 0)


class JpVehicleVinPlateRecognizer(_JpContextualRecognizer):
    """Detect labeled 17-character VINs and structurally complete Japanese plates."""

    ENTITY = "JP_VEHICLE_VIN_PLATE"
    # MLIT's 2025 inventory lists 富士山 twice, once for each issuing jurisdiction.
    _REGIONS = (
        "札幌 函館 旭川 室蘭 苫小牧 釧路 知床 帯広 十勝 北見 "
        "青森 弘前 八戸 岩手 盛岡 平泉 宮城 仙台 秋田 山形 庄内 福島 会津 郡山 白河 いわき "
        "水戸 土浦 つくば 宇都宮 とちぎ 日光 那須 群馬 前橋 高崎 大宮 所沢 川越 熊谷 春日部 川口 越谷 "
        "千葉 成田 習志野 袖[ケヶ]浦 市川 船橋 市原 野田 柏 松戸 "
        "品川 練馬 足立 多摩 八王子 世田谷 杉並 板橋 江東 葛飾 江戸川 横浜 川崎 湘南 相模 山梨 富士山 "
        "新潟 長岡 上越 富山 石川 金沢 福井 長野 松本 諏訪 南信州 安曇野 "
        "岐阜 飛騨 静岡 浜松 沼津 伊豆 名古屋 豊橋 三河 尾張小牧 豊田 岡崎 一宮 春日井 三重 四日市 伊勢志摩 鈴鹿 "
        "滋賀 京都 大阪 なにわ 和泉 堺 神戸 姫路 奈良 飛鳥 和歌山 "
        "鳥取 島根 出雲 岡山 倉敷 広島 福山 山口 下関 徳島 香川 高松 愛媛 高知 "
        "福岡 北九州 久留米 筑豊 佐賀 長崎 佐世保 熊本 大分 宮崎 鹿児島 奄美 沖縄"
    )
    _KANA = "さすせそたちつてとなにぬねのはひふほまみむめもやゆらりるろれわあいうえかきくけこを"
    _CLASS_LETTERS = "ACFHKLMPXYＡＣＦＨＫＬＭＰＸＹ"
    _VIN = r"[A-HJ-NPR-Z0-9Ａ-ＨＪ-ＮＰＲ-Ｚ０-９]{17}"
    # Domestic 車台番号: model designation + hyphen + serial (e.g. MLIT's example HGC14-12345).
    _DOMESTIC_CHASSIS = (
        rf"[A-ZＡ-Ｚ]{{1,5}}[0-9０-９]{{1,3}}[A-ZＡ-Ｚ]{{0,3}}{_DASH}{_DIGIT}{{5,8}}"
    )
    _CHASSIS_CONTEXT = ["車台番号", "車体番号", "chassis number", "frame number"]
    _VIN_LETTERS = dict(zip("ABCDEFGHJKLMNPRSTUVWXYZ", map(int, "12345678123457923456789")))
    _VIN_WEIGHTS = (8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2)
    PATTERNS = [
        Pattern("17 Character VIN", _bounded(_VIN), 0.3),
        Pattern("Japanese Domestic Chassis Number", _bounded(_DOMESTIC_CHASSIS), 0.3),
        Pattern(
            "Japanese Vehicle Plate",
            rf"(?:(?<![一-龯ぁ-ん])|(?<=[はがをのでに]))(?:{'|'.join(_REGIONS.split())}){_SPACE}*"
            rf"{_DIGIT}[0-9０-９{_CLASS_LETTERS}]{{2}}{_SPACE}*[{_KANA}]{_SPACE}*"
            rf"(?:{_DIGIT}{{2}}{_DASH}{_DIGIT}{{2}}|[・･]{{1,3}}{_DIGIT}{{1,3}}|{_DIGIT}{{1,4}})"
            rf"(?!{_ALNUM}|{_DASH}{_DIGIT})",
            0.3,
        ),
    ]
    CONTEXT = [
        "車台番号",
        "車体番号",
        "車両番号",
        "登録番号",
        "ナンバープレート",
        "VIN",
        "車検証",
        "license plate",
        "chassis number",
        "frame number",
        "vehicle identification number",
    ]
    CONTEXT_SCORE = 0.7

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        results = []
        for result in super().analyze(text, entities, nlp_artifacts, regex_flags):
            vin = unicodedata.normalize("NFKC", text[result.start : result.end]).upper()
            if re.fullmatch(self._DOMESTIC_CHASSIS, vin, re.IGNORECASE):
                if has_jp_context_keyword(text, result.start, result.end, self._CHASSIS_CONTEXT):
                    results.append(result)
                continue
            results.append(result)
            if not re.fullmatch(self._VIN, vin):
                continue
            checksum = (
                sum(
                    (int(char) if char.isdecimal() else self._VIN_LETTERS[char]) * weight
                    for char, weight in zip(vin, self._VIN_WEIGHTS)
                )
                % 11
            )
            if vin[8] == "0123456789X"[checksum]:
                result.score = 0.85
        return results


class JpPatentApplicationNumberRecognizer(_JpPatternRecognizer):
    """Detect patent, utility-model, design, trademark, and PCT/JP identifiers."""

    ENTITY = "JP_PATENT_APPLICATION_NUMBER"
    _ERA = rf"(?:明治|大正|昭和|平成|令和)(?:元|{_DIGIT}{{1,2}})"
    _SHORT_ERA = rf"(?:{_ERA}|(?:[MTSHRＭＴＳＨＲ]|平|昭|令)(?:元|{_DIGIT}{{1,2}}))"
    PATTERNS = [
        Pattern(
            "Japanese Patent Identifier",
            _bounded(
                rf"(?:特願|特許願|実願|意願|商願|特開){_SPACE}*"
                rf"(?:{_DIGIT}{{4}}|{_SHORT_ERA}){_SPACE}*{_DASH}{_SPACE}*{_DIGIT}{{1,6}}"
                rf"|{_ERA}年{_SPACE}*(?:特許願|実用新案登録願|意匠登録願|商標登録願)"
                rf"第{_SPACE}*{_DIGIT}{{1,6}}号"
                rf"|特許第{_SPACE}*{_DIGIT}{{1,7}}号?"
                rf"|[PＰ][CＣ][TＴ][/／][JＪ][PＰ](?:{_DIGIT}{{4}}[/／]{_DIGIT}{{1,6}}"
                rf"|{_DIGIT}{{2}}[/／]{_DIGIT}{{1,5}})"
            ),
            0.8,
        ),
    ]


class JpSecurityClearanceMarkRecognizer(_JpDocumentMarkingRecognizer):
    """Detect statutory security markings placed as document labels, headers, or stamps.

    Generic secret marks (極秘, 【秘】) are reported only as JP_CONFIDENTIAL_CLASSIFICATION.
    """

    ENTITY = "JP_SECURITY_CLEARANCE_MARK"
    PATTERNS = [
        Pattern(
            "Japanese Security Classification",
            rf"特定秘密|特別防衛秘密|重要経済安保情報|省秘|{_bounded(r'TOP SECRET')}",
            0.9,
        ),
        Pattern(
            "Restricted Handling Mark",
            rf"{_bounded(r'FOR OFFICIAL USE ONLY')}|取扱厳重注意",
            0.75,
        ),
        # The 防衛秘密 regime was folded into 特定秘密 in 2014; treat it as a legacy marking.
        Pattern("Legacy Defense Secret Mark", r"(?<!特別)防衛秘密", 0.6),
    ]


# Labels naming a different kind of number; a phone- or card-shaped value right after one
# of them ("注文番号 0312345678") is that identifier, not a phone or card number.
_OTHER_NUMBER_LABEL = re.compile(
    r"(?:(?:注文|管理|伝票|請求書?|追跡|お?問い?合わせ|受付|予約|(?<!カード)会員|顧客|お客様|社員|"
    r"商品|製品|部品|整理|申込|契約|発注|受注|取引|配送|シリアル|オーダー)(?:番号|No\.?|ＮＯ|ID)"
    r"|型番|品番|型式|(?:order|tracking|invoice|serial|member)[ _-]?(?:no\.?|number|id))"
    rf"{_SPACE}*(?:[:：#＃]|は)?{_SPACE}*$",
    re.IGNORECASE,
)


def _follows_other_number_label(text: str, start: int) -> bool:
    line_start = text.rfind("\n", 0, start) + 1
    return bool(_OTHER_NUMBER_LABEL.search(text[max(line_start, start - 20) : start]))


class JpCreditCardRecognizer(CreditCardRecognizer):
    """Recognize Japanese-labeled 35-prefixed card numbers as generic credit cards."""

    ENTITY = "CREDIT_CARD"

    _PREFIX = r"(?:[3３][5５][2２][89８９]|[3３][5５][3-8３-８][0-9０-９])"
    _CARD_SEP = rf"(?:{_SPACE}|{_DASH}|[.．])"
    PATTERNS = [
        Pattern(
            "Japanese Card Number",
            _bounded(rf"{_PREFIX}(?:{_CARD_SEP}?{_DIGIT}{{4}}){{3}}(?!{_DASH}{_DIGIT})"),
            0.3,
        )
    ]
    _CONTEXT = [
        "カード番号",
        "クレジット",
        "JCB",
        "有効期限",
        "セキュリティコード",
        "カード名義",
        "card number",
        "credit card",
        "expiry",
        "cardholder",
    ]
    CONTEXT_SCORE = 0.85
    # Score without card context; None drops the match. Must stay below the Anonymize
    # default threshold (0.5) so bare numbers are reported but not masked.
    NO_CONTEXT_SCORE: float | None = None

    def __init__(self, supported_language: str = "en") -> None:
        super().__init__(supported_language=supported_language, supported_entity=self.ENTITY)

    def validate_result(self, pattern_text: str) -> bool:
        normalized = unicodedata.normalize("NFKC", pattern_text)
        return super().validate_result(re.sub(self._CARD_SEP, "", normalized))

    def _validated_matches(
        self,
        text: str,
        nlp_artifacts: NlpArtifacts | None = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        return super().analyze(text, [self.ENTITY], nlp_artifacts, regex_flags)

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
        regex_flags: int | None = None,
    ) -> list[RecognizerResult]:
        if self.ENTITY not in entities:
            return []
        if self.ENTITY == "CREDIT_CARD" and JpCreditCardJcbRecognizer.ENTITY in entities:
            return []
        results = []
        for result in self._validated_matches(text, nlp_artifacts, regex_flags):
            if _follows_other_number_label(text, result.start):
                continue
            if has_jp_context_keyword(text, result.start, result.end, self._CONTEXT):
                result.score = self.CONTEXT_SCORE
            elif self.NO_CONTEXT_SCORE is not None:
                result.score = self.NO_CONTEXT_SCORE
            else:
                continue
            results.append(result)
        return results


class JpCreditCardJcbRecognizer(JpCreditCardRecognizer):
    """Report Luhn-valid 16-digit numbers in the 3528-3589 range as JCB.

    Card context scores 0.85; bare numbers score 0.4 (below the default threshold) and
    numbers after another identifier label ("注文番号") are dropped. The generic
    CREDIT_CARD recognizer steps aside only for spans reported here at the context score,
    so a number this recognizer scores low or rejects is still masked as CREDIT_CARD.
    """

    ENTITY = "JP_CREDIT_CARD_JCB"
    NO_CONTEXT_SCORE = 0.4


class JpPhoneNumberRecognizer(LocalRecognizer):
    """Report numbers valid for Japan's phone numbering plan under a Japan-specific entity."""

    ENTITY = "JP_PHONE_NUMBER"
    SCORE = 0.75
    # Money units always mean an amount. 件/個/枚 only count when they end the word, so
    # "090-1234-5678 個人携帯" and "件名" are not read as counts.
    _AMOUNT_AFTER = re.compile(
        rf"{_SPACE}*(?:円|万円|ドル|yen\b|(?:件|個|枚)(?![一-龯々]))", re.IGNORECASE
    )
    # "お問い合わせ番号" introduces a contact phone as often as an inquiry ID.
    _CONTACT_LABEL = re.compile(rf"問い?合わ?せ(?:先)?(?:番号)?{_SPACE}*(?:[:：]|は)?{_SPACE}*$")

    def __init__(self, supported_language: str = "en") -> None:
        super().__init__(supported_entities=[self.ENTITY], supported_language=supported_language)

    def load(self) -> None:
        pass

    def analyze(
        self,
        text: str,
        entities: list[str],
        nlp_artifacts: NlpArtifacts | None = None,
    ) -> list[RecognizerResult]:
        if self.ENTITY not in entities:
            return []
        return [
            RecognizerResult(
                entity_type=self.ENTITY,
                start=start,
                end=end,
                score=self.SCORE,
                recognition_metadata={
                    RecognizerResult.RECOGNIZER_NAME_KEY: self.name,
                    RecognizerResult.RECOGNIZER_IDENTIFIER_KEY: self.id,
                },
            )
            for start, end in find_jp_phone_spans(text)
            if not self._is_other_number(text, start) and not self._AMOUNT_AFTER.match(text, end)
        ]

    def _is_other_number(self, text: str, start: int) -> bool:
        if not _follows_other_number_label(text, start):
            return False
        line_start = text.rfind("\n", 0, start) + 1
        return not self._CONTACT_LABEL.search(text[max(line_start, start - 20) : start])
