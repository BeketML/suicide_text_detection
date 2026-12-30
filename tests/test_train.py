import json

import numpy as np
import pandas as pd
import pytest

from src.train import compute_metrics, load_and_split, per_class_metrics

LABELS = [0, 0, 0, 1]
PREDICTIONS = [0, 0, 1, 1]


def test_compute_metrics():
    logits = np.eye(2)[PREDICTIONS]
    metrics = compute_metrics((logits, np.array(LABELS)))

    assert metrics["accuracy"] == 0.75
    assert metrics["precision"] == pytest.approx(0.875)
    assert metrics["recall"] == pytest.approx(0.75)


def test_per_class_metrics():
    metrics = per_class_metrics(LABELS, PREDICTIONS)

    assert metrics["confusion_matrix"] == [[2, 1], [0, 1]]
    assert metrics["per_class"]["suicide"]["precision"] == pytest.approx(0.5)
    assert metrics["per_class"]["suicide"]["recall"] == pytest.approx(1.0)
    json.dumps(metrics)  # it is saved as JSON


def test_split_is_80_10_10_and_stratified(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"clean_text": [f"text {i}" for i in range(100)], "label": [0, 1] * 50}).to_csv(path, index=False)

    splits = load_and_split(path)

    assert [len(texts) for texts, _ in splits] == [80, 10, 10]
    assert [sum(labels) for _, labels in splits] == [40, 5, 5]
    assert len({text for texts, _ in splits for text in texts}) == 100
