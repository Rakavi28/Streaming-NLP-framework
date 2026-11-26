"""Fine-tune and evaluate PEGASUS for abstractive summarization of health posts."""

import argparse
from pathlib import Path
import sys

from datasets import Dataset
import evaluate
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from transformers import (
    PegasusForConditionalGeneration,
    PegasusTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_DIR, MODELS_DIR, ensure_clean_and_labels  # noqa: E402


def evaluate_rouge(model, tokenizer, texts: list[str], references: list[str], device: str) -> dict:
    """Generate summaries and compute ROUGE scores."""
    rouge = evaluate.load("rouge")
    predictions = []
    model.eval()
    for text in texts:
        inputs = tokenizer(text, truncation=True, padding="longest", return_tensors="pt", max_length=256).to(device)
        with torch.no_grad():
            ids = model.generate(inputs["input_ids"], max_length=60, num_beams=4, early_stopping=True)
        predictions.append(tokenizer.decode(ids[0], skip_special_tokens=True))
    return rouge.compute(predictions=predictions, references=references)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune or evaluate PEGASUS on health posts.")
    parser.add_argument("--data-csv", type=Path, default=DATA_DIR / "full_cleaned.csv")
    parser.add_argument("--model-name", type=str, default="google/pegasus-xsum")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--evaluate-only", action="store_true", help="Skip fine-tuning and evaluate ROUGE directly.")
    args = parser.parse_args()

    if not args.data_csv.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{args.data_csv}'. Place full_cleaned.csv in data/ or run src/collect_reddit.py first."
        )

    df = ensure_clean_and_labels(pd.read_csv(args.data_csv))
    if "summary" not in df.columns:
        df["summary"] = df["clean_text"].astype(str).str[:200]

    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = PegasusTokenizer.from_pretrained(args.model_name)
    model = PegasusForConditionalGeneration.from_pretrained(args.model_name).to(device)

    if not args.evaluate_only:
        def tokenize_seq2seq(batch):
            inputs = tokenizer(batch["text"], truncation=True, padding="max_length", max_length=512)
            targets = tokenizer(batch["summary"], truncation=True, padding="max_length", max_length=128)
            inputs["labels"] = targets["input_ids"]
            return inputs

        train_ds = Dataset.from_pandas(train_df[["clean_text", "summary"]].rename(columns={"clean_text": "text"}))
        val_ds = Dataset.from_pandas(val_df[["clean_text", "summary"]].rename(columns={"clean_text": "text"}))
        train_ds = train_ds.map(tokenize_seq2seq, batched=True)
        val_ds = val_ds.map(tokenize_seq2seq, batched=True)

        save_dir = MODELS_DIR / "pegasus_finetuned_model"
        save_dir.mkdir(parents=True, exist_ok=True)

        training_args = Seq2SeqTrainingArguments(
            output_dir=str(MODELS_DIR / "pegasus_checkpoints"),
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            predict_with_generate=True,
            logging_steps=50,
            save_total_limit=2,
            num_train_epochs=args.epochs,
            fp16=torch.cuda.is_available(),
            report_to="none",
        )

        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
        )
        trainer.train()
        trainer.save_model(str(save_dir))
        tokenizer.save_pretrained(str(save_dir))
        print(f"Saved fine-tuned PEGASUS model to {save_dir}")

    sample_df = val_df.sample(n=min(20, len(val_df)), random_state=1)
    sample_texts = sample_df["clean_text"].tolist()
    refs = [" ".join(t.split()[:40]) for t in sample_texts]
    rouge_scores = evaluate_rouge(model, tokenizer, sample_texts, refs, device)
    print("\nROUGE Evaluation:", rouge_scores)


if __name__ == "__main__":
    main()
