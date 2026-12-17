from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from lm_polygraph.generation_metrics import openai_fact_check


@pytest.mark.parametrize(
    "language, reply, expected",
    [
        ("ar", "صحيح", 0),
        ("ar", "خطأ", 1),
        ("ar", "غير معروف", np.nan),
        ("ar", ' "صحيح" ', 0),
        ("ar", "خطأ.", 1),
        ("ar", "غير صحيح", np.nan),
        ("ar", "لا أعرف", np.nan),
        ("ar", "نعم أو لا", np.nan),
        ("ar", "", np.nan),
        ("ar", "نعم", 0),
        ("ar", "لا", 1),
        ("ar", "True", 0),
        ("ar", "False", 1),
        ("ar", "Not known", np.nan),
        ("en", "True", 0),
        ("en", "False", 1),
        ("en", "Not known", np.nan),
        ("zh", "是", 0),
        ("zh", "否", 1),
    ],
)
def test_fact_check_label(monkeypatch, language, reply, expected):
    chat = Mock()
    chat.ask.side_effect = ["verification response", reply]
    monkeypatch.setattr(openai_fact_check, "OpenAIChat", Mock(return_value=chat))
    metric = openai_fact_check.OpenAIFactCheck(language=language)
    result = metric._score_single(("claim", "question"))
    if np.isnan(expected):
        assert np.isnan(result)
    else:
        assert result == expected
    assert chat.ask.call_count == 2


def test_arabic_claim_labels_preserve_sample_grouping(monkeypatch):
    chat = Mock()
    chat.ask.side_effect = [
        "verification response",
        "صحيح",
        "verification response",
        "خطأ",
        "verification response",
        "غير معروف",
    ]
    monkeypatch.setattr(openai_fact_check, "OpenAIChat", Mock(return_value=chat))
    metric = openai_fact_check.OpenAIFactCheck(language="ar")
    result = metric(
        {
            "input_texts": ["first", "empty", "third"],
            "claims": [
                [
                    SimpleNamespace(claim_text="أبوظبي عاصمة الإمارات"),
                    SimpleNamespace(claim_text="أبوظبي عاصمة اليابان"),
                ],
                [],
                [SimpleNamespace(claim_text="ادعاء غير معروف")],
            ],
        },
        ["", "", ""],
    )
    assert result[0] == [0, 1]
    assert result[1] == []
    assert len(result[2]) == 1
    assert np.isnan(result[2][0])
    assert chat.ask.call_count == 6
