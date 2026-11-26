"""Configuration, path management, text cleaning, and weak-labeling helpers."""

import os
from pathlib import Path
import re
from dotenv import load_dotenv
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

load_dotenv(PROJECT_ROOT / ".env")
os.environ.setdefault("WANDB_DISABLED", os.getenv("WANDB_DISABLED", "true"))

POSITIVE_WORDS = ("good", "great", "improved", "better", "helped", "love", "happy", "controlled")
NEGATIVE_WORDS = ("bad", "worse", "pain", "hate", "angry", "lost", "problem", "suffer")

DISEASE_KEYWORDS = {
    "contains_diabetes": ("diabetes", "sugar level", "glucose"),
    "contains_hypertension": ("hypertension", "blood pressure", "bp", "high bp"),
    "contains_obesity": ("obesity", "overweight", "weight gain", "fat", "weight issue"),
}

ID2LABEL = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}
LABEL2ID = {label: idx for idx, label in ID2LABEL.items()}


def get_env_required(key: str) -> str:
    """Return a required environment variable or raise a clear setup error."""
    value = os.getenv(key, "").strip()
    if not value:
        raise EnvironmentError(
            f"Missing required environment variable '{key}'. "
            "Copy .env.example to .env and fill in your Reddit API credentials."
        )
    return value


def get_reddit_config() -> dict:
    """Return Reddit PRAW configuration loaded from .env."""
    return {
        "client_id": get_env_required("REDDIT_CLIENT_ID"),
        "client_secret": get_env_required("REDDIT_CLIENT_SECRET"),
        "user_agent": os.getenv("REDDIT_USER_AGENT", "HealthStreamApp/1.0").strip(),
        "subreddits": os.getenv("REDDIT_SUBREDDITS", "diabetes+hypertension+obesity").strip(),
        "post_limit": int(os.getenv("REDDIT_POST_LIMIT", "100")),
    }


def clean_text(text: str) -> str:
    """Remove URLs, mentions, hashtags, and non-alphabetic characters."""
    cleaned = re.sub(r"http\S+", "", str(text))
    cleaned = re.sub(r"@\w+", "", cleaned)
    cleaned = re.sub(r"#\w+", "", cleaned)
    cleaned = re.sub(r"[^A-Za-z\s]", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).lower().strip()


def infer_weak_sentiment(text: str) -> int:
    """Infer weak sentiment label (0=Negative, 1=Neutral, 2=Positive)."""
    lowered = str(text).lower()
    pos_hits = sum(lowered.count(word) for word in POSITIVE_WORDS)
    neg_hits = sum(lowered.count(word) for word in NEGATIVE_WORDS)
    if pos_hits > neg_hits:
        return 2
    if neg_hits > pos_hits:
        return 0
    return 1


def ensure_clean_and_labels(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Ensure clean_text, disease indicators, and sentiment labels exist."""
    df = df.copy()
    if "clean_text" not in df.columns:
        source_col = text_col if text_col in df.columns else df.columns[0]
        df["clean_text"] = df[source_col].astype(str).apply(clean_text)

    df = df.dropna(subset=["clean_text"])
    df = df[df["clean_text"].astype(str).str.len() > 0].reset_index(drop=True)

    for col_name, keywords in DISEASE_KEYWORDS.items():
        if col_name not in df.columns:
            pattern = "|".join(re.escape(k) for k in keywords)
            df[col_name] = df["clean_text"].str.contains(pattern, case=False, na=False)

    if "label" not in df.columns or df["label"].isnull().all():
        df["label"] = df["clean_text"].apply(infer_weak_sentiment)
    else:
        df["label"] = df["label"].astype(int)

    return df
