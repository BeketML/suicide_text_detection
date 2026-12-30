"""Load the fine-tuned model and classify one text."""

import os
from threading import Lock

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.preprocessing import clean_text

DEFAULT_MODEL = "BeketML/suicide-detection-text"
ID2LABEL = {0: "non_suicide", 1: "suicide"}
MAX_TOKENS = 512


class EmptyTextError(ValueError):
    """The text has no content after cleaning, for example when it is only a link."""


class Classifier:
    def __init__(self, tokenizer, model, device: str = "cpu"):
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        self._lock = Lock()  # the API calls predict from several threads

    def predict(self, text: str) -> dict:
        """Return the label and the softmax score of the predicted class."""
        text = clean_text(text)
        if not text:
            raise EmptyTextError("The text is empty after cleaning")

        with self._lock, torch.no_grad():
            encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
            encoded = {name: tensor.to(self.device) for name, tensor in encoded.items()}
            probabilities = torch.softmax(self.model(**encoded).logits, dim=-1)[0]

        label_id = int(probabilities.argmax())
        return {
            "label_id": label_id,
            "label": ID2LABEL[label_id],
            "confidence": float(probabilities[label_id]),
            "device": self.device,
        }


def load_classifier() -> Classifier:
    """Load the model from SUICIDE_MODEL_PATH (a folder or a Hub id), or the published model by default."""
    model_path = os.getenv("SUICIDE_MODEL_PATH") or DEFAULT_MODEL
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device).eval()
    return Classifier(tokenizer, model, device)
