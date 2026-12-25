"""Tests for routing and the saved models."""
import pytest

from src import config
from src.intent_descriptions import INTENT_DESCRIPTIONS
from src.predict import MODEL_NAMES, load_models, predict
from src.routing import DEPARTMENT_INTENTS, INTENT_TO_DEPARTMENT


@pytest.fixture(scope="module")
def loaded():
    if not config.LABELS_FILE.exists():
        pytest.skip("Train the models first")
    return load_models()


def test_every_intent_is_routed_exactly_once():
    listed = sum(len(intents) for intents in DEPARTMENT_INTENTS.values())
    assert listed == config.NUMBER_OF_CLASSES
    assert set(INTENT_TO_DEPARTMENT) == set(INTENT_DESCRIPTIONS)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_top_three_predictions(loaded, model_name):
    result = predict(loaded, model_name, "My card payment was declined")
    assert len(result) == 3
    assert len({item["intent"] for item in result}) == 3
    scores = [item["score"] for item in result]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@pytest.mark.parametrize("text", ["", "   ", "zzzz qqqq"])
def test_unusable_input_is_rejected(loaded, model_name, text):
    with pytest.raises(ValueError):
        predict(loaded, model_name, text)
