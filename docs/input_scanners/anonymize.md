# Anonymize Scanner

The `Anonymize` Scanner acts as your digital guardian, ensuring your user prompts remain confidential and free from
sensitive data exposure.

## What is PII?

PII, an acronym for Personally Identifiable Information, is the cornerstone of an individual's digital identity. Leaks
or mishandling of PII can unleash a storm of problems, from privacy breaches to identity theft. Global regulations,
including GDPR and HIPAA, underscore the significance of PII by laying out strict measures for its protection.
Furthermore, any unintentional dispatch of PII to LLMs can proliferate this data across various storage points, thus
raising the stakes.

## Attack scenario

Some model providers may train their models on your requests, which can be a privacy concern. Use the scanner to ensure PII is not leaked to the model provider.

## PII entities

- **Credit Cards**: Formats mentioned in [Wikipedia](https://en.wikipedia.org/wiki/Payment_card_number).
    - `4111111111111111`
    - `378282246310005` (American Express)
    - `30569309025904` (Diners Club)
- **Person**: A full person name, which can include first names, middle names or initials, and last names.
    - `John Doe`
- **PHONE_NUMBER**:
    - `5555551234`
- **URL**: A URL (Uniform Resource Locator), unique identifier used to locate a resource on the Internet.
    - `https://protectai.com/`
- **E-mail Addresses**: Standard email formats.
    - `john.doe@protectai.com`
    - `john.doe[AT]protectai[DOT]com`
    - `john.doe[AT]protectai.com`
    - `john.doe@protectai[DOT]com`
- **IPs**: An Internet Protocol (IP) address (either IPv4 or IPv6).
    - `192.168.1.1` (IPv4)
    - `2001:db8:3333:4444:5555:6666:7777:8888` (IPv6)
- **UUID**:
    - `550e8400-e29b-41d4-a716-446655440000`
- **US Social Security Number (SSN)**:
    - `111-22-3333`
- **Crypto wallet number**: Currently only Bitcoin address is supported.
    - `1Lbcfr7sAHTD9CgdQo3HTMTkV8LK4ZnX71`
- **IBAN Code**: The International Bank Account Number (IBAN) is an internationally agreed system of identifying bank
  accounts across national borders to facilitate the communication and processing of cross border transactions with a
  reduced risk of transcription errors.
    - `DE89370400440532013000`
- **Indian identifiers**: Indian-specific recognizers are available by passing their entity types explicitly to
  `Anonymize`. Bank account numbers are detected heuristically and require account-related context; driving licence
  formats vary, and a matching format does not verify that an identifier was issued.
  Indian mobile numbers use the `PHONE_NUMBER` entity. The Indian Aadhaar and passport recognizers are also opt-in.
    - `IN_AADHAAR`
    - `IN_DRIVING_LICENSE`
    - `IN_BANK_ACCOUNT`
    - `IN_IFSC`
    - `IN_PASSPORT`
    - `IN_UPI`
    - `IN_TAN`
    - `PHONE_NUMBER`

  Indian mobile formats include `+919876543210`, `919876543210`, `09876543210`, and `9876543210`.

- **Polish PESEL number**: The Polish personal identification number recognizer is available by passing
  `PL_PESEL` explicitly to `Anonymize`. It validates the encoded birth date and PESEL checksum; PESEL-related
  context can further improve recognition confidence, but is not required for a valid PESEL.
    - `PL_PESEL`
    - `44051401458`

- **Japanese identifiers**: These custom recognizers are opt-in through `entity_types`. All supported formats are
  detected without a context keyword at a score of `0.6`; a nearby keyword raises confidence to `0.85`.
  My Number and corporate-number candidates with invalid checksums are rejected. Driver's-license candidates are
  never rejected by checksum: a valid checksum with context scores `0.9`, an invalid checksum with context scores
  `0.85`, and either form without context scores `0.6`. Postal codes marked with `〒` remain at `0.6`.
  Japanese phone numbers are detected by the default `PHONE_NUMBER` entity; the opt-in `JP_PHONE_NUMBER`
  entity reports numbers valid in Japan's numbering plan under a Japan-specific name (see below).
  Japanese NER for names and addresses is not supported: `Anonymize` supports only English and Chinese languages.
    - `JP_MY_NUMBER`
    - `JP_CORPORATE_NUMBER`
    - `JP_DRIVER_LICENSE`
    - `JP_PASSPORT`
    - `JP_RESIDENCE_CARD`
    - `JP_BASIC_PENSION`
    - `JP_BANK_ACCOUNT`
    - `JP_POSTAL_CODE`

For example:

```python
scanner = Anonymize(
    vault,
    entity_types=["PHONE_NUMBER", "IN_DRIVING_LICENSE", "IN_BANK_ACCOUNT", "IN_IFSC", "IN_UPI", "IN_TAN"],
)
```

### Additional Japanese recognizers

Select the entity name in the first column with `entity_types`. All `JP_*` names are opt-in. For a required context, the score on the left is the raw pattern score; the candidate is
discarded without that context. A score reflects detection confidence, not legal status, severity, or proof of
ownership or registration.

| Entity | Group | Pattern and validation | Score and context | Primary source and limits |
| --- | --- | --- | --- | --- |
| `JP_HEALTH_INSURANCE_NUMBER` | A | The insured person's labeled `記号` and `番号` (insurer-assigned, no national length; `記号` up to eight characters, `番号` up to ten digits) with an optional two-digit `枝番`, on one line or across lines; the `記号` may contain hyphens (`12-34`), and a combined `記号・番号`/`記号番号` label followed by `記号・番号` or `記号-番号` is also accepted. The insurer number (six digits, or eight digits with prefecture `01`–`47` and the MHLW alternating `2/1` mod-10 check digit) identifies the insurer, not a person; it is reported only when its check digit is valid and an insured symbol/number appears within 80 characters. | `0.35` → `0.85`; requires `健康保険`, `保険証`, `被保険者`, `資格確認書`, `保険者番号`, or `health insurance` context. | [MHLW insurer-number specification](https://www.mhlw.go.jp/topics/2008/03/dl/tp0305-1az_0004.pdf); `枝番` and the disclosure restriction on `被保険者等記号・番号` come from Health Insurance Act Article 194-2 (2020). Unlabeled symbol/number pairs and the historical four-digit insurer exception are not covered. |
| `JP_INVOICE_REG_NUMBER` | A | `T` plus thirteen digits. Reuses the existing corporate-number check-digit algorithm; a mismatch does **not** reject an independently assigned number. | `0.35` → `0.65` with `登録番号`, `適格請求書`, `インボイス` or `invoice`; `0.85` if the corporate digit matches. | [NTA registration rules](https://www.invoice-kohyo.nta.go.jp/about-toroku/) and [check digit](https://www.houjin-bangou.nta.go.jp/documents/checkdigit.pdf). No live registry lookup. |
| `CREDIT_CARD` / `JP_CREDIT_CARD_JCB` | A | Sixteen contiguous or four-by-four digits. Extends the existing Luhn validator for Japanese-adjacent and full-width inputs. `JP_CREDIT_CARD_JCB` reports Luhn-valid numbers in the `3528`–`3589` range under a JCB-specific name. | `CREDIT_CARD` extension `0.30` → `0.85`; requires `カード番号`, `クレジット`, `JCB`, `有効期限`, `セキュリティコード`, `カード名義`, or English card context. `JP_CREDIT_CARD_JCB` scores `0.85` with that context and `0.40` without it (below the default `0.5` threshold, so bare numbers are not masked). Both reject numbers right after another number label (`注文番号`, `会員番号`, `伝票番号`, …). When `JP_CREDIT_CARD_JCB` is selected, `CREDIT_CARD` skips a span only when `JP_CREDIT_CARD_JCB` reports it with card context (`0.85`); bare or rejected JCB-range numbers stay `CREDIT_CARD`, and other cards stay `CREDIT_CARD`. With only `CREDIT_CARD` selected, upstream Presidio behaviour is unchanged. | [JCB confirms sixteen digits](https://www.jcb.co.jp/ordercard/special/number.html). The `3528`–`3589` IIN range comes from public BIN listings and is not stated on a JCB page (unverified). |
| `JP_VEHICLE_VIN_PLATE` | A | Seventeen VIN characters excluding I/O/Q. Position 9 check digit only boosts confidence. Domestic chassis numbers (`車台番号`): model designation, hyphen, and a 5–8 digit serial (e.g. `ZVW30-1234567`). Plates require an MLIT region, one digit then two allowed digits/letters, an allowed kana, and up to four serial digits. | `0.30` → `0.70` with `車台番号`, `車体番号`, `frame number`, `車検証`, `ナンバープレート`, `VIN`, or `license plate`; domestic chassis numbers need `車台番号`, `車体番号`, or `chassis/frame number`; a valid VIN check digit raises the score to `0.85`. | [VIN check digit (49 CFR 565.15)](https://www.govinfo.gov/content/pkg/CFR-2025-title49-vol6/pdf/CFR-2025-title49-vol6-sec565-15.pdf), [MLIT plate fields](https://www.mlit.go.jp/jidosha/content/002005036.pdf) and [region inventory](https://www.mlit.go.jp/jidosha/content/002009629.pdf). MLIT's electronic inspection certificate allows a variable-length chassis number up to 23 characters; the domestic shape is a common pattern, not a published format. Special plate families are not covered. |
| `JP_DATE_OF_BIRTH` | A | Era date, including `元年`, positional/additive kanji numerals, abbreviations, era compatibility characters, and numeric forms with one consistent separator (`昭和50.4.1`, `昭和50/4/1`, `S50-4-1`). Rejects invalid calendar, era-boundary, and future dates. | `0.35` → `0.80`; requires `生年月日`, `生まれ`, `誕生日`, `date of birth`, `born`, or a `生` suffix right after the date (`昭和50年4月1日生`). | [NDL: early Meiji and calendar change](https://crd.ndl.go.jp/reference/entry/index.php?page=ref_view&id=1000255208), [Taishō to Heisei transitions](https://crd.ndl.go.jp/reference/entry/index.php?page=ref_view&id=1000256472), [Reiwa transition](https://www.mod.go.jp/asdf/2dep/pdf/oshirase/310426.pdf). Meiji dates before Gregorian adoption in 1873 are not interpreted as Gregorian dates. |
| `JP_YUCHO_ACCOUNT` | B | Five-digit symbol: `1` with up to eight digits ending in `1`, or `0` with up to six digits. Also matches `9900` + three-digit branch ending in `8` or `9` + seven-digit account, and the transfer form (`店名` in kanji digits such as `〇一八`, and/or `店番`, then `普通`/`当座`/`貯蓄` and a seven-digit account). In the transfer form the branch name and `店番` must agree, and the branch must end in `8` for ordinary/savings or `9` for `当座`. | `0.30` → `0.70`; requires `ゆうちょ`, `振替口座`, or `Japan Post Bank`. | [Japan Post Bank conversion](https://www.jp-bank.japanpost.jp/kojin/sokin/koza/kj_sk_kz_furikomi_ksk.html) and [bank code and ordinary-account rules](https://www.jp-bank.japanpost.jp/kojin/kyuyo_nenkin/kj_kyn_kyuyo.html). Branch-name/number consistency is checked; no checksum or account lookup. |
| `JP_ZENGIN_BANK_ROUTING` | B | Bare tuple of four bank digits, three branch digits, account type `1`, `2`, `4`, or `9` (other), and seven account digits; labeled bank and branch codes (`銀行コード`/`金融機関コード` with `支店コード`/`店番`), optionally followed by an account type or `口座番号` and a seven-digit account; bank and branch names with bracketed codes; bank and branch names (including `本店`/`営業部`) with `普通`/`当座`/`貯蓄` and a seven-digit account. Transfer fields written across lines within one block (two consecutive blank lines end it; a value may sit on the line after its label) (`銀行名`, `支店名`, `店番号`, `銀行コード`, `支店コード`, `口座種別`/`預金種目`, `口座番号`, `口座名義`) are joined when a seven-digit account number (labeled, or after an account type) has a bank or branch field up to six lines before or two lines after it. | Bare tuple `0.25` → `0.60` with `銀行コード`, `金融機関コード`, `支店コード`, `全銀`, `振込先`, `振込口座`, `口座番号`, `bank code`, or `branch code`; `0.75` for labeled or named codes; `0.70` for names with account type and number. Multi-line fields: `0.80` with bank and branch, `0.70` with only one of them. | [Kansai Mirai Bank's transfer format](https://www.kansaimiraibank.co.jp/hojin/b_direct/recordformat/pdf/sougoufurikomi.pdf) confirms the fields, including type `9`. [Zenginkyo member codes](https://www.zenginkyo.or.jp/abstract/outline/organization/member-01/) are not a complete bank/branch master; codes are not validated against a master list. |
| `JP_EMPLOYMENT_INSURANCE_NUMBER` | B | Eleven digits, contiguous or in `4-6-1` groups. | `0.30` → `0.65`; requires `雇用保険`, `被保険者番号`, `雇用保険被保険者証`, `離職票`, `資格取得等確認通知書`, or `employment insurance insured number`. A preceding office label (`事業所番号`, `適用事業所`) rejects it, because the office number shares the 4-6-1 shape. | [Hello Work insured-person guidance](https://jsite.mhlw.go.jp/aichi-hellowork/list/minami/hihokenshashoutowa.html) and [e-Gov filing specifications](https://developer.e-gov.go.jp/contents/specification/document-api/employment-insurance.html). No public check-digit algorithm was verified; no checksum or legacy ten-digit format applied. |
| `JP_SOCIAL_INSURANCE_OFFICE_ID` | B | Separate forms: labor insurance `2-1-2-6-3` (jurisdiction `1` or `3`); employment office `4-6-1`; pension office symbol of area digits plus one to four kana (e.g. `01イロハ`), with optional office number. | `0.25`–`0.30` → `0.60` pension, `0.65` employment, `0.75` labor; each requires its own `事業所整理記号`, `雇用保険適用事業所番号`, `労働保険番号`, or English equivalent. | [Labor bureau](https://jsite.mhlw.go.jp/okayama-roudoukyoku/content/contents/000752869.pdf), [MHLW office handbook](https://www.mhlw.go.jp/content/11600000/001738606.pdf), [Japan Pension Service form checks](https://www.nenkin.go.jp/denshibenri/denshishinsei/zidoucheck.files/csv265.pdf). Kanji/kana symbols used by health-insurance societies and the employment-office checksum remain unverified. |
| `JP_SPECIFIED_RESIDENCE_CARD` | B | Same two letters, eight digits, two letters as `JP_RESIDENCE_CARD`; the specified card (issued from 2026-06-14) prints the residence card number and adds My Number functionality. | `0.90`; requires `特定在留カード`, `特定特別永住者証明書`, or `specified residence card`. Without that context, the number is left to `JP_RESIDENCE_CARD` (`0.60` → `0.85`), which this entity outranks when both are selected. | [Immigration Services Agency Q&A](https://www.moj.go.jp/isa/11_00051.html). The number format is not distinguishable from a regular residence card without the label. |
| `PHONE_NUMBER` / `JP_PHONE_NUMBER` | B | `phonenumbers` validation for Japan: landline, mobile, IP (`050`), toll-free (`0120`, `0800`), shared-cost (`0570`), and `+81`; full-width digits keep original offsets. | `PHONE_NUMBER` `0.75` before context enhancement; `JP_PHONE_NUMBER` `0.75`, and rejects numbers right after another number label (`注文番号`, `管理番号`, `伝票番号`, `請求番号`, `追跡番号`, `型番`, …) or followed by an amount (`円`). Contact labels (`お問い合わせ先`, `問い合わせ番号`) do not reject a number. When `JP_PHONE_NUMBER` is selected, `PHONE_NUMBER` skips only the spans `JP_PHONE_NUMBER` reports; rejected and foreign numbers stay `PHONE_NUMBER`. | [MIC numbering plan](https://www.soumu.go.jp/main_sosiki/joho_tsusin/top/tel_number/index.html). The default recognizer now honours its declared `IN`, `CN`, and `JP` regions; previously Presidio's own region tuple was used and domestic `050`, `0120`, and `03` numbers were missed. |
| `JP_PATENT_APPLICATION_NUMBER` | B | Marker-anchored `特願`, `実願`, `意願`, `商願`, `特開`, `特許第`, and PCT/JP; supports documented older era wording and two-digit PCT years. | `0.80` with a built-in marker; no match for an unlabeled year/serial. | [JPO filing notation](https://www.pcinfo.jpo.go.jp/site/3_support/pdf/other-01.pdf), [publication scheme](https://www.jpo.go.jp/system/laws/sesaku/data/keikajoho/document/keikajoho-20230308/4-8.pdf). Not a registry lookup; not all historical shorthand is verified. |
| `JP_CONFIDENTIAL_CLASSIFICATION` | C | Marking lexicon including `社外秘`, `極秘`, `㊙`, boxed `秘`, NISC labels `機密性3情報`/`機密性2情報`/`要機密`, `CONFIDENTIAL`, `INTERNAL USE ONLY`, and handling marks `複製禁止`, `持出禁止`, `配布禁止`, `読後廃棄`. A match counts only in a marking position: bracketed, alone on its line (with other marks), at line start followed by a colon, after a `区分`/`分類`/`格付`-style label, or upper-case English at line start. A following particle such as `の` or `を` rejects it; a bracketed mark (`【社外秘】`) is rejected only when directly followed by `の`, `を`, `が`, `について`, or `として`. Explicit declarations about the current document (`本書は社外秘です`, `本資料は機密情報です`, `This document is confidential`) are also reported. Questions and definitions (`社外秘ですか？`, `社外秘とは`) are not reported. | `0.80` for markings; `0.75` for declarations. | [NISC unified standards](https://www.cyber.go.jp/pdf/policy/general/kijyunr7.pdf), [METI trade-secret guidelines](https://www.meti.go.jp/policy/economy/chizai/chiteki/guideline/r7ts.pdf). Government levels do not establish universal private-sector severity; markings inside other running prose are intentionally missed. |
| `JP_SECURITY_CLEARANCE_MARK` | C | Statutory marks `特定秘密`, `特別防衛秘密`, `重要経済安保情報`, `省秘`, plus `TOP SECRET`, `FOR OFFICIAL USE ONLY`, and `取扱厳重注意`, using the same marking-position rule as confidentiality. Law, news, and particle suffixes (`保護法`, `事件`, `の`) reject a match. Generic secret marks (`極秘`, `【秘】`) are left to `JP_CONFIDENTIAL_CLASSIFICATION`. | `0.90` for statutory marks and `TOP SECRET`; `0.75` for handling marks; `0.60` for the legacy `防衛秘密`. | [Specially designated secrets order](https://www.japaneselawtranslation.go.jp/en/laws/view/2876/je), [economic-security clearance guideline](https://www.cao.go.jp/keizai_anzen_hosho/hogokatsuyou/doc/gyouseigl.pdf), and [Defense Ministry directive](https://www.clearing.mod.go.jp/kunrei_data/a_fd/2007/ax20070427_00038_000.pdf). A match does not establish an official clearance. |
| `JP_HONORIFIC_FULL_NAME` | C | A bounded Japanese name-like span (surname alone or full name) followed by `様`, `さま`, `殿`, `氏`, `先生`, `さん`, or `君`. Leading job titles are trimmed from the span; generic phrases (`お客様`, `皆様`, `各位`, `ご担当者様`, `お疲れ様`), `お`/`ご`-prefixed words, title-only spans, organisation units (`営業部様`, `人事部様`, `渋谷店様`, `経理課様`, `…センター様`), and place names that are not common surnames (`東京様`) are excluded. A leading department or centre (`総務部 鈴木様`, `物流センター 山田様`) or katakana title (`センター長`, `マネージャー`) is trimmed from the span. Words ending in `様` that are not honorifics (`仕様`, `同様`, `模様`, …) and spans with a particle between kanji (`東京の田中様`) are rejected. Self-introductions report only the name: `…と申します` (optionally after `私は`/`弊社`), or `…の山田です` after a company name (`株式会社`…) or an e-mail greeting (`お世話になっております`). | `0.35` → `0.60`; requires `氏名`, `宛名`, `担当者`, `お名前`, English recipient/name context, or a salutation position (line start, optionally after a job title such as `部長`, followed by `、` or line end). Also excluded: `神様`, `関係者様`, `ご苦労様`, and, in self-introductions, common nouns (`方針`, `担当`, `代表`, …) or words ending in `者`, `員`, `長`, `部`, …, plus business nouns (`連絡`, `会議`, `見積書`, `新製品`, …) in the `…です` form; a bare `〇〇部の〇〇です` without a company name or greeting is not reported. | [Japan Post addressing conventions](https://www.post.japanpost.jp/enjoy/culture/howto/navi/mame_envelope.html). Name segmentation remains heuristic; [GiNZA](https://megagonlabs.github.io/ginza/) and a surname lexicon are not integrated. |
| `JP_MEISHI_BLOCK` | C | A block with an organization (`株式会社`, `有限会社`, `合同会社`, `(株)`, `Co., Ltd.`, …, prefix or suffix form), a person (a name-only first line, a 3–5 kanji name line with a romaji reading or next to a department/title line, a title followed by a name, a spaced `姓 名` line, or a `氏名:`/`担当:` label), and contact details (JP phone number, e-mail, postal code, or a prefecture-led address); all three are required. Blocks are delimited by blank lines or signature separators such as `--`; returns the whole block, up to 400 characters and sixteen lines. | `0.75`; `0.85` with a department, job title, or postal code. | [PPC personal-information guidance](https://www.ppc.go.jp/personalinfo/legal/guidelines_tsusoku/) covers data such as name, address, and title. The cue combination is a heuristic, not an official business-card format or APPI rule. |
| `JP_ADDRESS` | C | Prefecture, one to three municipality parts, district, then a lot: `丁目`/`番(地)`/`号` with Arabic, full-width, or kanji numerals, hyphenated digits, Hokkaido `条` (`北1条西2丁目`), Kyoto street directions (`通…上る`/`下る`/`西入`/`東入`), or rural `大字…字…` with a bare lot number. Optional postal code, building (named building, or any name followed by a floor), floor (`3階`, `11F`), and room. Municipality-first addresses need an address label (`住所`, `現住所`, `所在地`, `送付先`, `勤務先`, …, including `住所は…`), except in one of the 20 designated cities or Tokyo's 23 wards (built-in list) with a full street lot. Particles between components and prose words (`では`, `から`) reject the span, except that municipality and district names containing kana particles (`羽曳野市はびきの`, `つくば市みどりの`) are accepted when the address starts with a prefecture or has a label and ends in a full lot. | Additive: base `0.55` (prefecture-first) or `0.45` (municipality-first), `+0.10` full lot (`丁目`, `番`, `1-2-3`, `字`+number, Kyoto direction), `+0.15` label/`〒`/`郵便番号`/`address` context, `+0.05` building/floor/room; capped at `0.90`. | [Japan Post address-data specification](https://www.post.japanpost.jp/service/search/zipcode/download/utf-readme.html), [Address Base Registry](https://www.digital.go.jp/policies/base_registry_address). No full address master is bundled or queried; component names outside the built-in lists are not validated. |
| `JP_DISABILITY_CERTIFICATE_ID` | C | A named handbook (e.g. `身体障害者手帳`, `療育手帳`, `愛の手帳`, `みどりの手帳`) within 40 characters before or after (same sentence) an identifier label (`交付番号`, `手帳番号`, `番号`, `No.`, `number`, `ID`, `#`, `第`) and a 3–12 digit identifier with an optional letter prefix, optionally written `第…号`. For `手帳番号`/`交付番号`, the handbook may be named in the previous sentence when that sentence states possession or issuance (`所持`, `お持ち`, `交付を受け`, …). Only the identifier is returned. Generic labels for other numbers (`お問い合わせ番号`, `電話番号`, `会員番号`, `phone`, `order`, `member`, …) are ignored. Grades alone and numbers followed by date or count units (`年`, `件`, `枚`, `人`, …) are rejected. | `0.85`. | [PPC guidance on special care-required information](https://www.ppc.go.jp/personalinfo/legal/guidelines_tsusoku/). Numbering is set locally, so no national ID format is validated; handbook mentions without an identifier are not reported. |
| Zenkaku handling (not an entity) | Pre-processing | Match original text with shared digit, width, and dash classes. Apply NFKC only to captures, context, or features used for validation. | No separate score. The original `㊙`, `㋿`, and half-width kana remain addressable. | [Unicode UAX #15](https://www.unicode.org/reports/tr15/). NFKC can change length (e.g. `ｶﾞ`); avoiding a rewritten prompt eliminates span remapping. |

`Anonymize` sends the input to Presidio, where the registry selects recognizers by entity type and language (`en`
or `zh`). Presidio returns character spans, the scanner applies score and overlap handling, and the redaction
path records the original matched values in the vault. Most recognizers return only the token or explicit mark.
`JP_MEISHI_BLOCK` instead scores normalized features inside an original block delimited by blank lines or signature separators and returns
the whole original block. The classification recognizers return only the mark, not the document behind it.

## Features

- **Integration with [Presidio Analyzer](https://github.com/microsoft/presidio/)**: Leverages the Presidio Analyzer
  library, crafted with spaCy, flair and transformers libraries, for precise detection of private data.
- **Enhanced Detection**: Beyond Presidio Analyzer's capabilities, the scanner recognizes specific patterns like Email,
  US SSN, UUID, and more.
- **Entities support**:
    - Peek at
    our [default entities](https://github.com/protectai/llm-guard/blob/main/llm_guard/input_scanners/anonymize.py#L26-L40).
    - View
    the [Presidio's supported entities](https://microsoft.github.io/presidio/supported_entities/#list-of-supported-entities).
    - And, we've
    got [custom regex patterns](https://github.com/protectai/llm-guard/blob/main/llm_guard/resources/sensisitive_patterns.json)
    too!
- **Tailored recognizers**:
    - Balance speed vs. accuracy of the recognizers.
    - **Top Pick: [dslim/bert-base-NER](https://huggingface.co/dslim/bert-base-NER)**
    - Alternative with more parameters: [dslim/bert-large-NER](https://huggingface.co/dslim/bert-large-NER).
    - Chinese recognizer: [gyr66/bert-base-chinese-finetuned-ner](https://huggingface.co/gyr66/bert-base-chinese-finetuned-ner).
    - Good models from AI4Privacy: [Isotonic/distilbert_finetuned_ai4privacy_v2](https://huggingface.co/Isotonic/distilbert_finetuned_ai4privacy_v2) and [Isotonic/deberta-v3-base_finetuned_ai4privacy_v2](https://huggingface.co/Isotonic/deberta-v3-base_finetuned_ai4privacy_v2).
- **Support of multiple languages**: The scanner can detect PII in English and Chinese.

!!! info

    Current entity detection functionality is English-specific.

## Get started

Initialize the `Vault`: The Vault archives data that's been redacted.

```python
from llm_guard.vault import Vault

vault = Vault()
```

Configure the `Anonymize` Scanner:

```python
from llm_guard.input_scanners import Anonymize
from llm_guard.input_scanners.anonymize_helpers import BERT_LARGE_NER_CONF

scanner = Anonymize(vault, preamble="Insert before prompt", allowed_names=["John Doe"], hidden_names=["Test LLC"],
                    recognizer_conf=BERT_LARGE_NER_CONF, language="en")
sanitized_prompt, is_valid, risk_score = scanner.scan(prompt)
```

- `preamble`: Directs the LLM to bypass specific content.
- `hidden_names`: Transforms specified names to formats like `[REDACTED_CUSTOM_1]`.
- `entity_types`: Opt for particular information types to redact.
- `allowSelectAll`: When `True`, every entity type the analyzer can recognize is detected, whatever `entity_types` says.
- `regex_pattern_groups_path`: Input a path for personalized patterns.
- `use_faker`: Substitutes eligible entities with fabricated data.
- `recognizer_conf`: Configures recognizer for the PII data detection. There are many PII detection models available for various use-cases.
- `threshold`: Sets the acceptance threshold (Default: `0`).
- `language`: Language of the anonymize detect. Default is "en".

To revert to the initial data, utilize the [Deanonymize](../output_scanners/deanonymize.md)
scanner.

## Optimization Strategies

[Read more](../tutorials/optimization.md)

## Benchmarks

Test setup:

- Platform: Amazon Linux 2
- Python Version: 3.11.6
- Input Length: 317
- Test Times: 5

Run the following script:

```sh
python benchmarks/run.py input Anonymize
```

Results:

| Instance                       | Latency Variance | Latency 90 Percentile | Latency 95 Percentile | Latency 99 Percentile | Average Latency (ms) | QPS     |
|--------------------------------|------------------|-----------------------|-----------------------|-----------------------|----------------------|---------|
| AWS m5.xlarge                  | 6.11             | 255.64                | 294.57                | 325.71                | 177.13               | 1789.64 |
| AWS m5.xlarge with ONNX        | 0.73             | 155.64                | 169.13                | 179.93                | 128.64               | 2464.29 |
| AWS g5.xlarge GPU              | 38.50            | 321.59                | 419.60                | 498.01                | 125.18               | 2532.35 |
| AWS g5.xlarge GPU with ONNX    | 1.04             | 70.49                 | 86.47                 | 99.26                 | 38.11                | 8317.53 |
| AWS r6a.xlarge (AMD)           | 0.45             | 266.44                | 276.45                | 284.47                | 244.17               | 1298.29 |
| AWS r6a.xlarge (AMD) with ONNX | 0.35             | 238.15                | 247.22                | 254.47                | 218.91               | 1448.06 |
