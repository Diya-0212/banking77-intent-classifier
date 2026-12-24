import pytest

from src import config
from src.intent_descriptions import INTENT_DESCRIPTIONS
from src.preprocessing import build_label_list, clean_text, encode_labels


def test_clean_text_lowercases_and_fixes_spaces():
    assert clean_text("  My CARD \n was   declined ") == "my card was declined"


def test_clean_text_keeps_meaningful_words_and_punctuation():
    assert clean_text("Why can't I top up?") == "why can't i top up?"


def test_clean_text_standardises_apostrophes():
    assert clean_text("I can\u2019t") == "i can't"


def test_clean_text_rejects_non_text():
    with pytest.raises(TypeError):
        clean_text(None)


def test_labels_have_a_stable_order():
    label_list = build_label_list(["b", "a", "b"])
    assert label_list == ["a", "b"]
    assert encode_labels(["b", "a"], label_list) == [1, 0]


def test_unknown_label_is_an_error():
    with pytest.raises(KeyError):
        encode_labels(["unknown"], ["a"])


def test_every_intent_has_a_description():
    assert len(INTENT_DESCRIPTIONS) == config.NUMBER_OF_CLASSES
