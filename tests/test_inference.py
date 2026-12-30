from types import SimpleNamespace

import pytest
import torch

from src.inference import Classifier, EmptyTextError


class StubTokenizer:
    def __call__(self, text, **kwargs):
        self.text = text
        self.kwargs = kwargs
        return {"input_ids": torch.tensor([[0, 5, 2]])}


def stub_model(input_ids):
    return SimpleNamespace(logits=torch.tensor([[0.0, 2.0]]))


def test_predict_returns_label_and_score():
    result = Classifier(StubTokenizer(), stub_model).predict("some text")

    assert result["label_id"] == 1
    assert result["label"] == "suicide"
    assert result["confidence"] == pytest.approx(0.8808, abs=1e-4)
    assert result["device"] == "cpu"


def test_model_gets_the_same_cleaned_text_as_in_training():
    tokenizer = StubTokenizer()
    Classifier(tokenizer, stub_model).predict("HELLO 42 https://example.com World")

    assert tokenizer.text == "hello world"
    assert tokenizer.kwargs["truncation"] is True
    assert tokenizer.kwargs["max_length"] == 512


def test_text_that_is_empty_after_cleaning_is_rejected():
    with pytest.raises(EmptyTextError):
        Classifier(StubTokenizer(), stub_model).predict("https://example.com 123")
