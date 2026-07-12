"""
Dataset preparation script.
Converts the three raw downloads (IMDB / Sentiment140 / Amazon) into the
schema preprocessing.load_dataset() expects by default:
    columns: "review" (raw text), "label" (0=negative, 1=positive)

Usage:
    python prepare_datasets.py imdb   raw_imdb.csv          datasets/imdb.csv
    python prepare_datasets.py s140   raw_sentiment140.csv  datasets/sentiment140.csv
    python prepare_datasets.py amazon raw_amazon_train.txt  datasets/amazon.csv
"""
import sys
import pandas as pd


def prepare_imdb(raw_path: str, out_path: str):
    """
    Kaggle: 'IMDB Dataset of 50K Movie Reviews' (lakshmi25npathi).
    Raw columns: review, sentiment ('positive'/'negative').
    """
    df = pd.read_csv(raw_path)
    df = df.rename(columns={"sentiment": "label"})
    df["label"] = df["label"].map({"positive": 1, "negative": 0})
    df = df[["review", "label"]].dropna()
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows -> {out_path}")


def prepare_sentiment140(raw_path: str, out_path: str):
    """
    Kaggle: 'sentiment140' dataset, 1.6M tweets, no header row.
    Raw columns (positional): target, id, date, flag, user, text.
    target: 0=negative, 2=neutral, 4=positive -- we drop neutral and binarize.
    """
    cols = ["target", "id", "date", "flag", "user", "text"]
    df = pd.read_csv(raw_path, encoding="latin-1", names=cols)
    df = df[df["target"] != 2]  # drop neutral
    df["label"] = df["target"].map({0: 0, 4: 1})
    df = df.rename(columns={"text": "review"})
    df = df[["review", "label"]].dropna()
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows -> {out_path}")


def prepare_amazon(raw_path: str, out_path: str):
    """
    Kaggle: 'Amazon Reviews for Sentiment Analysis' (bittlingmayer),
    fastText format .txt: each line is '__label__1 <text>' (negative)
    or '__label__2 <text>' (positive).
    """
    rows = []
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            label_str, text = line.split(" ", 1)
            label = 0 if label_str == "__label__1" else 1
            rows.append((text, label))
    df = pd.DataFrame(rows, columns=["review", "label"])
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows -> {out_path}")


CONVERTERS = {"imdb": prepare_imdb, "s140": prepare_sentiment140, "amazon": prepare_amazon}

if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in CONVERTERS:
        print(__doc__)
        sys.exit(1)
    _, kind, raw_path, out_path = sys.argv
    CONVERTERS[kind](raw_path, out_path)
