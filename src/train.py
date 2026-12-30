"""Fine-tune XLM-RoBERTa. Example: `python -m src.train --data data/all_data_cleaned.csv`."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    XLMRobertaForSequenceClassification,
    XLMRobertaTokenizer,
)

from src.inference import ID2LABEL, MAX_TOKENS

logger = logging.getLogger(__name__)


class SuicideTextDataset(Dataset):
    """Tokenizes texts on demand. The data collator adds the padding for each batch."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int = MAX_TOKENS):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        encoding = self.tokenizer(self.texts[idx], truncation=True, max_length=self.max_length)
        return {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def compute_metrics(eval_pred) -> dict:
    """Accuracy and weighted averages, used for early stopping and for the choice of the checkpoint."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="weighted", zero_division=0)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1,
        "precision": precision,
        "recall": recall,
    }


def per_class_metrics(labels, predictions) -> dict:
    """Precision, recall and F1 of each class, and the confusion matrix (rows: true class, columns: predicted)."""
    label_ids = list(ID2LABEL)
    return {
        "per_class": classification_report(
            labels,
            predictions,
            labels=label_ids,
            target_names=list(ID2LABEL.values()),
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=label_ids).tolist(),
    }


def load_and_split(
    csv_path: Path, text_column: str = "clean_text", label_column: str = "label", seed: int = 42
) -> tuple[tuple[list[str], list[int]], ...]:
    """Return (texts, labels) for train, validation and test: a stratified 80/10/10 split."""
    df = pd.read_csv(csv_path)
    logger.info("%d rows, labels: %s", len(df), df[label_column].value_counts().to_dict())
    texts = df[text_column].fillna("").astype(str).tolist()
    labels = df[label_column].astype(int).tolist()

    # shortcut: near-duplicates can be in both train and test, split by groups of similar texts to measure honestly
    train_texts, rest_texts, train_labels, rest_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=seed, stratify=labels
    )
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        rest_texts, rest_labels, test_size=0.5, random_state=seed, stratify=rest_labels
    )
    logger.info("Train: %d, validation: %d, test: %d", len(train_texts), len(val_texts), len(test_texts))
    return (train_texts, train_labels), (val_texts, val_labels), (test_texts, test_labels)


def train(args: argparse.Namespace) -> None:
    train_split, val_split, test_split = load_and_split(args.data, args.text_column, args.label_column)

    tokenizer = XLMRobertaTokenizer.from_pretrained(args.base_model)
    model = XLMRobertaForSequenceClassification.from_pretrained(
        args.base_model,
        id2label=ID2LABEL,
        label2id={label: label_id for label_id, label in ID2LABEL.items()},
    )

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=500,
        weight_decay=0.01,
        logging_steps=100,
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=SuicideTextDataset(*train_split, tokenizer, args.max_length),
        eval_dataset=SuicideTextDataset(*val_split, tokenizer, args.max_length),
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    trainer.train()

    # Save first, so that an error in the test step does not lose the model.
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)

    output = trainer.predict(SuicideTextDataset(*test_split, tokenizer, args.max_length))
    metrics = output.metrics | per_class_metrics(output.label_ids, output.predictions.argmax(axis=1))
    metrics_path = args.output_dir / "test_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    logger.info("Test metrics, saved to %s:\n%s", metrics_path, json.dumps(metrics, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/all_data_cleaned.csv"), help="CSV from notebook 01")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--base-model", default="FacebookAI/xlm-roberta-base")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=MAX_TOKENS, help="maximum number of tokens")
    parser.add_argument("--text-column", default="clean_text")
    parser.add_argument("--label-column", default="label")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"file not found: {args.data}")
    return args


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train(parse_args())
