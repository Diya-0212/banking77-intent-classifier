"""Runs the Streamlit app without a browser."""
import pytest
from streamlit.testing.v1 import AppTest

from src import config


@pytest.fixture
def app():
    if not config.LABELS_FILE.exists():
        pytest.skip("Train the models first")
    return AppTest.from_file("../app/streamlit_app.py", default_timeout=120).run()


def test_app_starts(app):
    assert not app.exception
    assert not app.error


def test_prediction_is_shown(app):
    app.text_area[0].input("my card has not arrived yet")
    app.button[0].click().run()
    assert not app.exception
    assert app.code[0].value


def test_empty_input_shows_warning(app):
    app.button[0].click().run()
    assert app.warning[0].value == "Please enter a question."
