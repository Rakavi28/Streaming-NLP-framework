"""Run inference (BERT + PEGASUS) and generate disease/sentiment visualizations."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PegasusForConditionalGeneration,
    PegasusTokenizer,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_DIR, ID2LABEL, MODELS_DIR, OUTPUTS_DIR, ensure_clean_and_labels  # noqa: E402


def save_or_show_plot(filename: str, show_plots: bool) -> None:
    """Save figure to outputs/ and optionally display interactively."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / filename
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot: {out_path}")
    if show_plots:
        plt.show()
    plt.close()


def generate_eda_plots(df: pd.DataFrame, show_plots: bool) -> None:
    """Plot disease mention frequency, sentiment distribution, and sentiment by disease."""
    counts = {
        "Diabetes": int(df["contains_diabetes"].sum()),
        "Hypertension": int(df["contains_hypertension"].sum()),
        "Obesity": int(df["contains_obesity"].sum()),
    }
    plt.figure(figsize=(7, 5))
    plt.bar(counts.keys(), counts.values(), color=["#6baed6", "#9ecae1", "#c6dbef"])
    plt.title("Frequency of Lifestyle Disease Mentions in Social Media Posts")
    plt.ylabel("Number of Posts")
    plt.xlabel("Disease")
    save_or_show_plot("disease_mentions.png", show_plots)

    label_counts = df["label"].value_counts().sort_index()
    pie_labels = [ID2LABEL.get(int(idx), str(idx)).title() for idx in label_counts.index]
    plt.figure(figsize=(6, 6))
    plt.pie(label_counts.values, labels=pie_labels, autopct="%1.1f%%")
    plt.title("Sentiment Distribution in Health-Related Posts")
    save_or_show_plot("sentiment_distribution.png", show_plots)

    melted = df.melt(
        id_vars=["label"],
        value_vars=["contains_diabetes", "contains_hypertension", "contains_obesity"],
        var_name="Disease",
        value_name="Mentioned",
    )
    filtered = melted[melted["Mentioned"]]
    if not filtered.empty:
        filtered = filtered.copy()
        filtered["Sentiment"] = filtered["label"].map(lambda x: ID2LABEL.get(int(x), str(x)).title())
        plt.figure(figsize=(8, 5))
        sns.countplot(x="Disease", hue="Sentiment", data=filtered)
        plt.title("Sentiment Trends Across Lifestyle Diseases")
        plt.xlabel("Disease")
        plt.ylabel("Post Count")
        save_or_show_plot("sentiment_by_disease.png", show_plots)


def run_transformer_inference(df: pd.DataFrame, max_rows: int = 25) -> pd.DataFrame:
    """Predict sentiment with BERT and summarize posts with PEGASUS."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    bert_dir = MODELS_DIR / "bert_finetuned_model"
    bert_source = str(bert_dir) if bert_dir.exists() else "bert-base-uncased"
    bert_tok = AutoTokenizer.from_pretrained(bert_source)
    bert_model = AutoModelForSequenceClassification.from_pretrained(bert_source).to(device)
    bert_model.eval()

    pegasus_dir = MODELS_DIR / "pegasus_finetuned_model"
    pegasus_source = str(pegasus_dir) if pegasus_dir.exists() else "google/pegasus-xsum"
    pegasus_tok = PegasusTokenizer.from_pretrained(pegasus_source)
    pegasus_model = PegasusForConditionalGeneration.from_pretrained(pegasus_source).to(device)
    pegasus_model.eval()

    subset = df.head(max_rows).copy()
    texts = subset["clean_text"].astype(str).tolist()

    sentiments = []
    summaries = []
    for text in texts:
        enc = bert_tok(text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
        with torch.no_grad():
            logits = bert_model(**enc).logits
        pred_idx = int(torch.argmax(logits, dim=1).item())
        sentiments.append(ID2LABEL.get(pred_idx, f"LABEL_{pred_idx}"))

        sum_enc = pegasus_tok(text, truncation=True, padding="longest", return_tensors="pt", max_length=256).to(device)
        with torch.no_grad():
            sum_ids = pegasus_model.generate(
                sum_enc["input_ids"],
                max_length=50,
                min_length=10,
                num_beams=2,
                early_stopping=True,
            )
        summaries.append(pegasus_tok.decode(sum_ids[0], skip_special_tokens=True))

    subset["predicted_sentiment"] = sentiments
    subset["summary"] = summaries
    out_csv = DATA_DIR / "live_analyzed.csv"
    subset.to_csv(out_csv, index=False)
    print(f"Saved analyzed predictions and summaries to {out_csv}")
    return subset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EDA plots and run BERT + PEGASUS inference.")
    parser.add_argument("--input-csv", type=Path, default=DATA_DIR / "live_cleaned.csv")
    parser.add_argument("--skip-inference", action="store_true", help="Only generate EDA plots.")
    parser.add_argument("--max-rows", type=int, default=20, help="Maximum rows for BERT + PEGASUS inference.")
    parser.add_argument("--show-plots", action="store_true", help="Display plots interactively.")
    args = parser.parse_args()

    if not args.input_csv.exists():
        raise FileNotFoundError(
            f"Input CSV not found at '{args.input_csv}'. Run src/collect_reddit.py or place a CSV in data/."
        )

    df = ensure_clean_and_labels(pd.read_csv(args.input_csv))
    generate_eda_plots(df, args.show_plots)

    if not args.skip_inference and not df.empty:
        analyzed = run_transformer_inference(df, max_rows=args.max_rows)
        print(analyzed[["clean_text", "predicted_sentiment", "summary"]].head())


if __name__ == "__main__":
    main()
