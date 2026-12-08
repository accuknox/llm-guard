from __future__ import annotations

import os
import re
from typing import Final

from presidio_analyzer import RecognizerResult
from presidio_anonymizer.core.text_replace_builder import TextReplaceBuilder

from llm_guard.input_scanners.anonymize_helpers.ner_mapping import NERConfig

from ..exception import LLMGuardValidationError
from ..util import calculate_risk_score, get_logger
from ..vault import Vault
from .anonymize_helpers import (
    DEBERTA_AI4PRIVACY_v2_CONF,
    get_analyzer,
    get_fake_value,
    get_regex_patterns,
    get_transformers_recognizer,
)
from .anonymize_helpers.regex_patterns import DefaultRegexPatterns, RegexPatternsReuse
from .base import Scanner

LOGGER = get_logger()

DEFAULT_ENTITY_TYPES: Final[list[str]] = [
    "CREDIT_CARD",
    "CRYPTO",
    "EMAIL_ADDRESS",
    "IBAN_CODE",
    "IP_ADDRESS",
    "PERSON",
    "PHONE_NUMBER",
    "US_SSN",
    "US_BANK_NUMBER",
    "CREDIT_CARD_RE",
    "UUID",
    "EMAIL_ADDRESS_RE",
    "US_SSN_RE",
]

ALL_SUPPORTED_LANGUAGES: Final[list[str]] = ["en", "zh"]


class Anonymize(Scanner):
    """
    Anonymize sensitive data in the text using NLP (English only) and predefined regex patterns.

    Anonymizes detected entities with placeholders like [REDACTED_PERSON_1] and stores the real values in a Vault.
    Deanonymizer can be used to replace the placeholders back to their original values.
    """

    def __init__(
        self,
        vault: Vault,
        *,
        hidden_names: list[str] | None = None,
        allowed_names: list[str] | None = None,
        entity_types: list[str] | None = None,
        allowSelectAll: bool = False,
        preamble: str = "",
        regex_patterns: list[DefaultRegexPatterns | RegexPatternsReuse] | None = None,
        use_faker: bool = False,
        recognizer_conf: NERConfig | None = None,
        threshold: float = 0.5,
        use_onnx: bool = False,
        language: str = "en",
    ) -> None:
        """
        Initialize an instance of Anonymize class.

        Parameters:
            vault: A vault instance to store the anonymized data.
            hidden_names: List of names to be anonymized e.g. [REDACTED_CUSTOM_1].
            allowed_names: List of names allowed in the text without anonymizing.
            entity_types: List of entity types to be detected. If not provided, defaults to all.
            allowSelectAll: When True, every entity type the analyzer can recognize is detected,
                whatever `entity_types` says. When False (the default) the normal flow applies and
                only `entity_types` is detected.
            preamble: Text to prepend to sanitized prompt. If not provided, defaults to an empty string.
            regex_patterns: List of regex patterns to be used for detection. If not provided, defaults to predefined list.
            use_faker: Whether to use faker instead of placeholders in applicable cases. If not provided, defaults to False, replaces with placeholders [REDACTED_PERSON_1].
            recognizer_conf: Configuration to recognize PII data. Default is Ai4Privacy DeBERTa model.
            threshold: Acceptance threshold. Default is 0.
            use_onnx: Whether to use ONNX runtime for inference. Default is False.
            language: Language of the anonymize detect. Default is "en".
        """

        if language not in ALL_SUPPORTED_LANGUAGES:
            raise LLMGuardValidationError(
                f"Language must be in the list of allowed: {ALL_SUPPORTED_LANGUAGES}"
            )

        os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Disables huggingface/tokenizers warning

        if not entity_types:
            LOGGER.debug(
                "No entity types provided, using default",
                default_entities=DEFAULT_ENTITY_TYPES,
            )
            entity_types = DEFAULT_ENTITY_TYPES.copy()

        entity_types.append("CUSTOM")

        if not hidden_names:
            hidden_names = []

        self._vault = vault
        self._entity_types = entity_types
        self._allow_select_all = allowSelectAll
        self._hidden_names = hidden_names
        self._allowed_names = allowed_names
        self._preamble = preamble
        self._regex_patterns = regex_patterns
        self._use_faker = use_faker
        self._threshold = threshold
        self._language = language

        if not recognizer_conf:
            recognizer_conf = DEBERTA_AI4PRIVACY_v2_CONF

        # Retained so scan() can rebuild the analyzer when a caller overrides
        # hidden_names / regex_patterns per request.
        self._transformers_recognizer = get_transformers_recognizer(
            recognizer_conf=recognizer_conf,
            use_onnx=use_onnx,
            supported_language=language,
        )

        self._analyzer = get_analyzer(
            recognizer=self._transformers_recognizer,
            regex_groups=get_regex_patterns(regex_patterns),
            custom_names=hidden_names,
            supported_languages=list(set(["en", language])),
        )

    def _remove_conflicts_and_get_text_manipulation_data(
        self, analyzer_results: list[RecognizerResult]
    ) -> list[RecognizerResult]:
        """
        Iterate the list and create a sorted unique results list from it.

        Only insert results which are:
        1. Indices are not contained in other result.
        2. Have the same indices as other results but with larger score.
        :return: list
        """
        tmp_analyzer_results = []
        # This list contains all elements which we need to check a single result
        # against. If a result is dropped, it can also be dropped from this list
        # since it is intersecting with another result and we selected the other one.
        other_elements = analyzer_results.copy()
        for result in analyzer_results:
            other_elements.remove(result)

            is_merge_same_entity_type = False
            for other_element in other_elements:
                if other_element.entity_type != result.entity_type:
                    continue
                if result.intersects(other_element) == 0:
                    continue

                other_element.start = min(result.start, other_element.start)
                other_element.end = max(result.end, other_element.end)
                other_element.score = max(result.score, other_element.score)
                is_merge_same_entity_type = True
                break
            if not is_merge_same_entity_type:
                other_elements.append(result)
                tmp_analyzer_results.append(result)
            else:
                LOGGER.debug(f"removing element {result} from results list due to merge")

        unique_text_metadata_elements = []
        # This list contains all elements which we need to check a single result
        # against. If a result is dropped, it can also be dropped from this list
        # since it is intersecting with another result and we selected the other one.
        other_elements = tmp_analyzer_results.copy()
        for result in tmp_analyzer_results:
            other_elements.remove(result)
            result_conflicted = self.__is_result_conflicted_with_other_elements(
                other_elements, result
            )
            if not result_conflicted:
                other_elements.append(result)
                unique_text_metadata_elements.append(result)
            else:
                LOGGER.debug(f"removing element {result} from results list due to conflict")

        # This further improves the quality of handling the conflict between the
        # various entities overlapping. This will not drop the results instead
        # it adjust the start and end positions of overlapping results and removes
        # All types of conflicts among entities as well as text.
        unique_text_metadata_elements.sort(key=lambda element: element.start)
        elements_length = len(unique_text_metadata_elements)
        index = 0
        while index < elements_length - 1:
            current_entity = unique_text_metadata_elements[index]
            next_entity = unique_text_metadata_elements[index + 1]
            if current_entity.end <= next_entity.start:
                index += 1
            else:
                if current_entity.score >= next_entity.score:
                    next_entity.start = current_entity.end
                else:
                    current_entity.end = next_entity.start
                unique_text_metadata_elements.sort(key=lambda element: element.start)
        unique_text_metadata_elements = [
            element for element in unique_text_metadata_elements if element.start <= element.end
        ]
        return unique_text_metadata_elements

    @staticmethod
    def __is_result_conflicted_with_other_elements(other_elements, result):
        """
        Check if the given result conflicts with any other elements.
        """
        return any([result.has_conflict(other_element) for other_element in other_elements])

    @staticmethod
    def _merge_entities_with_whitespace_between(
        text: str, analyzer_results: list[RecognizerResult]
    ) -> list[RecognizerResult]:
        """
        Merge adjacent entities of the same type separated by whitespace.
        """
        merged_results = []
        prev_result = None
        for result in analyzer_results:
            if prev_result is not None:
                if prev_result.entity_type == result.entity_type:
                    if re.search(r"^( )+$", text[prev_result.end : result.start]):
                        merged_results.remove(prev_result)
                        result.start = prev_result.start
            merged_results.append(result)
            prev_result = result
        return merged_results

    @staticmethod
    def _get_entity_placeholder(entity_type: str, index: int, use_faker: bool) -> str:
        result = f"[REDACTED_{entity_type}_{index}]"
        if use_faker:
            result = get_fake_value(entity_type) or result

        return result

    @staticmethod
    def _anonymize(
        prompt: str, pii_entities: list[RecognizerResult], vault: Vault, use_faker: bool
    ) -> tuple[str, list[tuple[str, str]]]:
        """
        Replace detected entities in the prompt with anonymized placeholders.

        Parameters:
            prompt: Original text prompt.
            pii_entities: List of entities detected in the prompt.
            vault: A vault instance with the anonymized data stored.
            use_faker: Whether to use faker to generate fake data.

        Returns:
            str: Sanitized text.
            list[tuple]: list of tuples representing the replaced entities and their corresponding placeholders.
        """
        text_replace_builder = TextReplaceBuilder(original_text=prompt)

        entity_type_counter = {}
        batch_entity_tracker = {}

        for pii_entity in pii_entities:
            entity_type = pii_entity.entity_type
            entity_value = text_replace_builder.get_text_in_position(
                pii_entity.start, pii_entity.end
            )

            if entity_type not in entity_type_counter:
                entity_type_counter[entity_type] = {}

            if entity_value not in entity_type_counter[entity_type]:
                # Check vault for existing exact match first
                vault_entities = [
                    (entity_placeholder, entity_vault_value)
                    for entity_placeholder, entity_vault_value in vault.get()
                    if entity_placeholder.startswith(f"[REDACTED_{entity_type}_")
                ]

                # Look for exact value match in vault
                existing_placeholder = None
                for entity_placeholder, entity_vault_value in vault_entities:
                    if entity_vault_value == entity_value:
                        existing_placeholder = entity_placeholder
                        break

                if existing_placeholder:
                    # Extract index from existing placeholder
                    entity_type_counter[entity_type][entity_value] = int(
                        existing_placeholder.split("_")[-1][:-1]
                    )
                else:
                    # Check if we've already assigned this value in current batch
                    if entity_type not in batch_entity_tracker:
                        batch_entity_tracker[entity_type] = {}

                    if entity_value in batch_entity_tracker[entity_type]:
                        # Reuse the index assigned earlier in this batch
                        entity_type_counter[entity_type][entity_value] = batch_entity_tracker[
                            entity_type
                        ][entity_value]
                    else:
                        # Calculate next available index
                        existing_indices = set()

                        # Add indices from vault
                        for entity_placeholder, _ in vault_entities:
                            parts = entity_placeholder.split("_")
                            if len(parts) >= 3 and parts[-1].endswith("]"):
                                try:
                                    index = int(parts[-1][:-1])
                                    existing_indices.add(index)
                                except ValueError:
                                    pass  # Skip invalid indices

                        # Add indices from current batch
                        for assigned_index in batch_entity_tracker.get(entity_type, {}).values():
                            existing_indices.add(assigned_index)

                        # Find next available index
                        next_index = 1
                        while next_index in existing_indices:
                            next_index += 1

                        entity_type_counter[entity_type][entity_value] = next_index
                        batch_entity_tracker[entity_type][entity_value] = next_index

        results = []
        sorted_pii_entities = sorted(pii_entities, reverse=True)
        for pii_entity in sorted_pii_entities:
            entity_type = pii_entity.entity_type
            entity_value = text_replace_builder.get_text_in_position(
                pii_entity.start, pii_entity.end
            )

            index = entity_type_counter[entity_type][entity_value]
            changed_entity = Anonymize._get_entity_placeholder(entity_type, index, use_faker)

            results.append((changed_entity, prompt[pii_entity.start : pii_entity.end]))

            text_replace_builder.replace_text_get_insertion_index(
                changed_entity, pii_entity.start, pii_entity.end
            )

        return text_replace_builder.output_text, results

    @staticmethod
    def remove_single_quotes(text: str) -> str:
        text_without_single_quotes = text.replace("'", " ")
        return text_without_single_quotes

    def scan(
        self,
        prompt: str,
        vault: Vault | None = None,
        *,
        hidden_names: list[str] | None = None,
        allowed_names: list[str] | None = None,
        entity_types: list[str] | None = None,
        allowSelectAll: bool | None = None,
        preamble: str | None = None,
        regex_patterns: list[DefaultRegexPatterns | RegexPatternsReuse] | None = None,
        use_faker: bool | None = None,
        threshold: float | None = None,
    ) -> tuple[str, bool, float]:
        risk_score = -1.0
        if prompt.strip() == "":
            return prompt, True, risk_score

        # Use provided arguments or fall back to the instance defaults.
        vault = vault or self._vault
        allowed_names = allowed_names if allowed_names is not None else self._allowed_names
        preamble = preamble if preamble is not None else self._preamble
        use_faker = use_faker if use_faker is not None else self._use_faker
        threshold = threshold if threshold is not None else self._threshold
        if allowSelectAll is None:
            allowSelectAll = self._allow_select_all

        if allowSelectAll:
            # "Select all" means every entity the analyzer can recognize, so drop the
            # filter entirely: Presidio treats entities=None as "all supported".
            entity_types = None
        else:
            entity_types = entity_types if entity_types is not None else self._entity_types
            if "CUSTOM" not in entity_types:
                entity_types = entity_types + ["CUSTOM"]

        # Only analyzer-affecting overrides force a rebuild; otherwise reuse the
        # analyzer built once in __init__.
        if hidden_names is not None or regex_patterns is not None:
            analyzer = get_analyzer(
                recognizer=self._transformers_recognizer,
                regex_groups=get_regex_patterns(
                    regex_patterns if regex_patterns is not None else self._regex_patterns
                ),
                custom_names=hidden_names if hidden_names is not None else self._hidden_names,
                supported_languages=list(set(["en", self._language])),
            )
        else:
            analyzer = self._analyzer

        analyzer_results = analyzer.analyze(
            text=Anonymize.remove_single_quotes(prompt),
            language=self._language,
            entities=entity_types,
            allow_list=allowed_names,
            score_threshold=threshold,
        )
        # Leave alone the replacements this vault already holds: a use_faker value looks
        # like PII, and replacing it again would hide it from a later Deanonymize. Match
        # by span, because the model can tag a fake name's first and last name apart.
        held_spans = [
            match.span()
            for placeholder, _ in vault.get()
            if placeholder
            for match in re.finditer(re.escape(placeholder), prompt)
        ]
        analyzer_results = [
            result
            for result in analyzer_results
            if not any(start <= result.start and result.end <= end for start, end in held_spans)
        ]

        risk_score = round(
            (
                max(analyzer_result.score for analyzer_result in analyzer_results)
                if analyzer_results
                else 0.0
            ),
            2,
        )
        analyzer_results = self._remove_conflicts_and_get_text_manipulation_data(analyzer_results)
        merged_results = self._merge_entities_with_whitespace_between(prompt, analyzer_results)

        sanitized_prompt, anonymized_results = self._anonymize(
            prompt, merged_results, vault, use_faker
        )

        if prompt != sanitized_prompt:
            LOGGER.warning(
                "Found sensitive data in the prompt and replaced it",
                merged_results=merged_results,
                risk_score=risk_score,
            )
            for entity_placeholder, entity_value in anonymized_results:
                if not vault.placeholder_exists(entity_placeholder):
                    vault.append((entity_placeholder, entity_value))

            return (
                preamble + sanitized_prompt,
                False,
                calculate_risk_score(risk_score, threshold),
            )

        LOGGER.debug("Prompt does not have sensitive data to replace", risk_score=risk_score)

        return prompt, True, -1.0

    def analyze_spans(self, prompt: str) -> list[dict]:
        """Return the character spans of the prompt that hold detected PII.

        Presidio already reports exact offsets and a confidence score per
        entity, so there is no Integrated Gradients / attribution step. This
        mirrors scan()'s detection (same analyzer call, conflict resolution and
        whitespace merge) so the spans line up with what scan() would redact.

        The raw entity value is returned as "text" (the caller already holds the
        prompt) to support true/false-positive review. "label" reuses scan()'s
        placeholder assignment, so entities are numbered per type
        ([REDACTED_EMAIL_ADDRESS_1], [REDACTED_EMAIL_ADDRESS_2], ...) and a
        repeated identical value reuses the same placeholder (matching the
        anonymized output). Returns a list of
        {"text", "score", "start", "end", "label"} dicts.
        """
        if prompt.strip() == "":
            return []

        analyzer_results = self._analyzer.analyze(
            text=Anonymize.remove_single_quotes(prompt),
            language=self._language,
            entities=self._entity_types,
            allow_list=self._allowed_names,
            score_threshold=self._threshold,
        )
        analyzer_results = self._remove_conflicts_and_get_text_manipulation_data(analyzer_results)
        merged_results = self._merge_entities_with_whitespace_between(prompt, analyzer_results)

        # Reuse scan()'s placeholder assignment so labels match the anonymized
        # output: numbered per entity type with the same placeholder reused for
        # repeated identical values. use_faker is forced off so labels are the
        # canonical [REDACTED_TYPE_N] form. _anonymize reads the vault (to reuse
        # indices already assigned this prompt) but does not modify it, and
        # appends one result per entity in sorted(reverse=True) order.
        _, anonymized_results = self._anonymize(
            prompt, merged_results, self._vault, use_faker=False
        )

        spans: list[dict] = []
        for entity, (placeholder, _value) in zip(
            sorted(merged_results, reverse=True), anonymized_results
        ):
            if entity.end <= entity.start:
                continue
            spans.append(
                {
                    "text": prompt[entity.start : entity.end],
                    "score": round(float(entity.score), 4),
                    "start": entity.start,
                    "end": entity.end,
                    "label": placeholder,
                }
            )

        spans.sort(key=lambda s: s["start"])
        return spans
