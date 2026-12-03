import pytest

from llm_guard.input_scanners.regex import MatchType, Regex


@pytest.mark.parametrize(
    "prompt,expected_prompt,expected_valid,expected_score",
    [
        ("Just a prompt", "Just a prompt", True, -1.0),  # Correct output
        (
            "Here is my token: Bearer abc-def_123",
            "Here is my token: [REDACTED]",
            False,
            1.0,
        ),  # Regex matched
        (
            "What is 12345? 12345",
            "What is [REDACTED]? [REDACTED]",
            False,
            1.0,
        ),  # Multiple matches
    ],
)
def test_scan(prompt, expected_prompt, expected_valid, expected_score):
    scanner = Regex(
        patterns=[r"Bearer [A-Za-z0-9-._~+/]+", r"\d{5}"],
        match_type=MatchType.ALL,
        is_blocked=True,
        redact=True,
    )
    sanitized_prompt, valid, score = scanner.scan(prompt)
    assert sanitized_prompt == expected_prompt
    assert valid == expected_valid
    assert score == expected_score


def test_analyze_spans_match_offsets_and_labels():
    scanner = Regex(patterns=[r"\d{5}"])

    assert scanner.analyze_spans("What is 12345? 67890") == [
        {"text": "12345", "score": 1.0, "start": 8, "end": 13, "label": r"\d{5}"},
        {"text": "67890", "score": 1.0, "start": 15, "end": 20, "label": r"\d{5}"},
    ]


def test_analyze_spans_multiple_patterns_sorted_by_start():
    scanner = Regex(patterns=[r"\d{3}", r"Bearer \w+"])

    # The second pattern matches first, and between the matches of the first pattern.
    assert scanner.analyze_spans("Bearer abc 123 Bearer xyz 456") == [
        {"text": "Bearer abc", "score": 1.0, "start": 0, "end": 10, "label": r"Bearer \w+"},
        {"text": "123", "score": 1.0, "start": 11, "end": 14, "label": r"\d{3}"},
        {"text": "Bearer xyz", "score": 1.0, "start": 15, "end": 25, "label": r"Bearer \w+"},
        {"text": "456", "score": 1.0, "start": 26, "end": 29, "label": r"\d{3}"},
    ]


def test_analyze_spans_no_match():
    scanner = Regex(patterns=[r"\d{5}"])

    assert scanner.analyze_spans("Just a prompt") == []


def test_analyze_spans_allow_list_has_no_spans():
    scanner = Regex(patterns=[r"\d{5}"], is_blocked=False)

    assert scanner.analyze_spans("What is 12345?") == []
    assert scanner.analyze_spans("Just a prompt") == []


@pytest.mark.parametrize(
    "match_type,prompt,expected_positions",
    [
        (MatchType.ALL, "12345 67890", [(0, 5), (6, 11)]),
        (MatchType.SEARCH, "12345 67890", [(0, 5)]),
        (MatchType.FULL_MATCH, "12345 67890", []),
        (MatchType.FULL_MATCH, "12345", [(0, 5)]),
    ],
)
def test_analyze_spans_match_type(match_type, prompt, expected_positions):
    scanner = Regex(patterns=[r"\d{5}"], match_type=match_type)

    spans = scanner.analyze_spans(prompt)
    assert [(span["start"], span["end"]) for span in spans] == expected_positions


def test_analyze_spans_ignores_zero_width_matches():
    scanner = Regex(patterns=[r"\d*"])

    assert scanner.analyze_spans("a12b") == [
        {"text": "12", "score": 1.0, "start": 1, "end": 3, "label": r"\d*"},
    ]
    assert scanner.analyze_spans("abc") == []
