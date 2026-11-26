# Streaming NLP Framework for Mining Lifestyle Disease Recovery

An NLP pipeline for collecting, cleaning, classifying, and summarizing social media discussions about lifestyle diseases (**diabetes**, **hypertension**, and **obesity**) using **Reddit (PRAW)**, **BERT**, and **PEGASUS**.

## Project Structure

```text
NLP-Project/
├── .gitignore
├── .env.example                 # Template for Reddit API credentials
├── requirements.txt             # Python dependencies
├── README.md
├── data/                        # Local CSVs (ignored in Git except .gitkeep)
├── docs/
│   └── NLP_PROJECT_REPORT_final.docx
├── notebooks/
│   └── nlp_lifestyle_disease_pipeline.ipynb
└── src/
    ├── __init__.py
    ├── config.py                # Paths, .env config, cleaning & labeling helpers
    ├── collect_reddit.py        # Fetch & clean live Reddit posts via PRAW
    ├── train_bert.py            # Fine-tune & evaluate BERT sentiment/disease classifier
    ├── train_pegasus.py         # Fine-tune & evaluate PEGASUS summarizer (ROUGE)
    └── analyze_and_visualize.py # EDA charts + BERT/PEGASUS inference pipeline
```

## Setup in VS Code

1. **Open the `NLP-Project` folder in VS Code.**
2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once.)*
3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
4. **Configure Reddit API credentials (never commit `.env`):**
   ```powershell
   Copy-Item .env.example .env
   ```
   Open `.env` and fill in `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, and `REDDIT_USER_AGENT`.

## How to Run

### 1. Collect & Clean Live Reddit Posts
Fetches posts from `r/diabetes`, `r/hypertension`, and `r/obesity` and saves `data/live_reddit_posts.csv` and `data/live_cleaned.csv`:
```powershell
python src/collect_reddit.py --limit 50
```

### 2. Fine-Tune BERT
Place `full_cleaned.csv` (or pass `--train-csv` / `--val-csv`) in `data/`, then run:
```powershell
python src/train_bert.py
```

### 3. Fine-Tune or Evaluate PEGASUS
Run full fine-tuning or ROUGE evaluation (`--evaluate-only`):
```powershell
python src/train_pegasus.py --evaluate-only
```

### 4. Generate Plots & Run End-to-End Inference
Saves charts to `outputs/` and predictions/summaries to `data/live_analyzed.csv`:
```powershell
python src/analyze_and_visualize.py --input-csv data/live_cleaned.csv
```

### 5. Run the Notebook
Open `notebooks/nlp_lifestyle_disease_pipeline.ipynb` in VS Code and select the `.venv` Python kernel.
