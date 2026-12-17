from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lm_polygraph.stat_calculators.extract_claims import ClaimsExtractor


class CharacterTokenizer:
    """A deterministic tokenizer with one token per Unicode character."""

    def decode(self, tokens):
        if isinstance(tokens, int):
            return chr(tokens)
        return "".join(chr(token) for token in tokens)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("أبوظبي عاصمة الإمارات؟", ["أبوظبي عاصمة الإمارات"]),
        ("أبوظبي عاصمة الإمارات؟ جملة غير مكتملة", ["أبوظبي عاصمة الإمارات"]),
        (
            "أبوظبي عاصمة الإمارات؟دبي مدينة ساحلية.",
            ["أبوظبي عاصمة الإمارات", "دبي مدينة ساحلية"],
        ),
        ("أبوظبي عاصمة الإمارات.", ["أبوظبي عاصمة الإمارات"]),
        ("أبوظبي عاصمة الإمارات", []),
        ("Is Abu Dhabi the capital?", ["Is Abu Dhabi the capital"]),
    ],
)
def test_split_to_sentences(text, expected):
    tokenizer = CharacterTokenizer()
    extractor = ClaimsExtractor(Mock(), language="ar")

    sentences, tokens, offsets = extractor.split_to_sentences(
        text, list(map(ord, text)), tokenizer
    )

    assert sentences == expected
    assert [tokenizer.decode(chunk) for chunk in tokens] == expected
    assert [
        text[offset : offset + len(sentence)]
        for offset, sentence in zip(offsets, expected)
    ] == expected
    assert len(offsets) == len(expected)


@pytest.mark.parametrize(
    "language, claim, separator_reply",
    [
        ("ar", "أبوظبي عاصمة الإمارات", "أبوظبي، عاصمة، الإمارات"),
        ("ar", "أبوظبي عاصمة الإمارات", "أبوظبي, عاصمة، الإمارات"),
        ("ar", "أبوظبي عاصمة الإمارات", "أبوظبي, عاصمة, الإمارات"),
        ("en", "Abu Dhabi is the capital", "Abu, Dhabi, is, the, capital"),
        ("zh", "北京是中国首都", "北京 是 中国 首都"),
    ],
)
def test_claim_alignment_with_language_punctuation(language, claim, separator_reply):
    chat = Mock()
    chat.ask.side_effect = [f"- {claim}", separator_reply]
    tokenizer = CharacterTokenizer()
    extractor = ClaimsExtractor(chat, language=language)

    result = extractor(
        {
            "greedy_texts": [claim + "."],
            "greedy_tokens": [list(map(ord, claim + "."))],
        },
        ["prompt"],
        SimpleNamespace(tokenizer=tokenizer),
    )

    assert len(result["claims"][0]) == 1
    extracted = result["claims"][0][0]
    assert extracted.claim_text == claim
    assert extracted.sentence == claim
    assert extracted.aligned_token_ids == [
        i for i, character in enumerate(claim) if not character.isspace()
    ]
    assert chat.ask.call_count == 2


def test_custom_sentence_separators_are_preserved():
    extractor = ClaimsExtractor(Mock(), sent_separators=".", language="ar")
    text = "أبوظبي عاصمة الإمارات؟"
    assert extractor.split_to_sentences(
        text, list(map(ord, text)), CharacterTokenizer()
    ) == ([], [], [])
