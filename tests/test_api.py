import logging

import pytest
from fastapi.testclient import TestClient

from src import api
from src.inference import EmptyTextError

RESULT = {"label_id": 0, "label": "non_suicide", "confidence": 0.9, "device": "cpu"}


class StubClassifier:
    device = "cpu"

    def predict(self, text):
        if text == "123":
            raise EmptyTextError("empty")
        return RESULT


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "load_classifier", StubClassifier)
    with TestClient(api.app) as client:
        yield client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "device": "cpu"}


def test_predict(client):
    response = client.post("/predict", json={"text": "The weather is good"})

    assert response.status_code == 200
    assert response.json() == RESULT


@pytest.mark.parametrize("body", [{}, {"text": ""}, {"text": None}, {"text": "123"}, {"text": "a" * 10_001}])
def test_invalid_input_returns_422(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_text_of_maximum_length_is_accepted(client):
    assert client.post("/predict", json={"text": "a" * 10_000}).status_code == 200


def test_text_is_not_logged(client, caplog):
    caplog.set_level(logging.DEBUG)
    client.post("/predict", json={"text": "private words"})

    assert "13 characters" in caplog.text
    assert "private words" not in caplog.text
