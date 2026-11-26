"""Fine-tune and evaluate BERT for lifestyle-disease sentiment classification."""

import argparse
from pathlib import Path
import sys

from datasets import Dataset
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_DIR, ID2LABEL, LABEL2ID, MODELS_DIR, ensure_clean_and_labels  # noqa: E402


def compute_metrics(eval_pred) -> dict:
    """Compute accuracy, precision, recall, and macro F1."""
    preds = np.argmax(eval_pred.predictions, axis=1)
    labels = eval_pred.label_ids
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, average="macro", zero_division=0),
        "recall": recall_score(labels, preds, average="macro", zero_division=0),
        "f1": f1_score(labels, preds, average="macro", zero_division=0),
    }


def load_splits(data_csv: Path, train_csv: Path | None, val_csv: Path | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load pre-split CSVs or split a single cleaned CSV 80/20."""
    if train_csv and val_csv:
        train_df = ensure_clean_and_labels(pd.read_csv(train_csv))
        val_df = ensure_clean_and_labels(pd.read_csv(val_csv))
        return train_df, val_df

    if not data_csv.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{data_csv}'. Place full_cleaned.csv in data/ or run src/collect_reddit.py first."
        )

    full_df = ensure_clean_and_labels(pd.read_csv(data_csv))
    stratify = full_df["label"] if full_df["label"].nunique() > 1 and full_df["label"].value_counts().min() >= 2 else None
    train_df, val_df = train_test_split(full_df, test_size=0.2, random_state=42, stratify=stratify)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune BERT on lifestyle-disease social posts.")
    parser.add_argument("--data-csv", type=Path, default=DATA_DIR / "full_cleaned.csv")
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument("--val-csv", type=Path, default=None)
    parser.add_argument("--model-name", type=str, default="bert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    train_df, val_df = load_splits(args.data_csv, args.train_csv, args.val_csv)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize_batch(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)

    train_ds = Dataset.from_pandas(train_df[["clean_text", "label"]].rename(columns={"clean_text": "text"}))
    val_ds = Dataset.from_pandas(val_df[["clean_text", "label"]].rename(columns={"clean_text": "text"}))
    train_ds = train_ds.map(tokenize_batch, batched=True)
    val_ds = val_ds.map(tokenize_batch, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(ID2LABEL),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    output_dir = MODELS_DIR / "bert_checkpoints"
    save_dir = MODELS_DIR / "bert_finetuned_model"
    save_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        num_train_epochs=args.epochs,
        logging_steps=100,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        do_eval=True,
        do_train=True,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    print("\nBERT Evaluation Metrics:", metrics)

    trainer.save_model(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    print(f"Saved fine-tuned BERT model to {save_dir}")


if __name__ == "__main__":
    main()
