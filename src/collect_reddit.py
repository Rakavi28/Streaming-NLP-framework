"""Collect and preprocess live lifestyle-disease posts from Reddit via PRAW."""

import argparse
from pathlib import Path
import sys

import pandas as pd
import praw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_DIR, ensure_clean_and_labels, get_reddit_config  # noqa: E402


def fetch_reddit_posts(limit: int | None = None) -> pd.DataFrame:
    """Fetch hot submissions from lifestyle-disease subreddits."""
    cfg = get_reddit_config()
    post_limit = limit if limit is not None else cfg["post_limit"]

    reddit = praw.Reddit(
        client_id=cfg["client_id"],
        client_secret=cfg["client_secret"],
        user_agent=cfg["user_agent"],
    )

    posts = []
    for submission in reddit.subreddit(cfg["subreddits"]).hot(limit=post_limit):
        combined_text = f"{submission.title} {submission.selftext}".strip()
        posts.append(
            {
                "title": submission.title,
                "text": combined_text,
                "score": submission.score,
                "comments": submission.num_comments,
            }
        )

    return pd.DataFrame(posts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect and clean Reddit posts for lifestyle diseases.")
    parser.add_argument("--limit", type=int, default=None, help="Number of posts to fetch.")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = fetch_reddit_posts(limit=args.limit)
    raw_path = DATA_DIR / "live_reddit_posts.csv"
    raw_df.to_csv(raw_path, index=False)
    print(f"Saved {len(raw_df)} raw Reddit posts to {raw_path}")

    cleaned_df = ensure_clean_and_labels(raw_df, text_col="text")
    cleaned_path = DATA_DIR / "live_cleaned.csv"
    cleaned_df.to_csv(cleaned_path, index=False)
    print(f"Saved cleaned dataset to {cleaned_path}")
    print(cleaned_df[["title", "contains_diabetes", "contains_hypertension", "contains_obesity"]].head())


if __name__ == "__main__":
    main()
