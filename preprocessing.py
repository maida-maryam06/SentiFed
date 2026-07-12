"""
Module 2: Data Collection & Preprocessing.
Loads review datasets (IMDB / Sentiment140 / Amazon), cleans text, removes
stopwords, tokenizes, vectorizes into fixed-length integer sequences, and
partitions the corpus across federated clients (IID or non-IID by domain).
"""
import re
import pickle
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split

from config import VOCAB_SIZE, MAX_SEQ_LEN

for pkg, kind in [("punkt", "tokenizers"), ("punkt_tab", "tokenizers"), ("stopwords", "corpora")]:
    try:
        nltk.data.find(f"{kind}/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

STOPWORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """Function: Remove special characters."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_and_filter(text: str) -> list:
    """Functions: Tokenization + Remove stop words."""
    tokens = word_tokenize(text)
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def preprocess_corpus(texts: list) -> list:
    cleaned = [clean_text(t) for t in texts]
    return [tokenize_and_filter(t) for t in cleaned]


class Vocabulary:
    """Function: Text vectorization (word -> integer id, with padding)."""

    def __init__(self, max_size: int = VOCAB_SIZE):
        self.max_size = max_size
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}

    def build(self, tokenized_texts: list) -> "Vocabulary":
        freq = {}
        for tokens in tokenized_texts:
            for tok in tokens:
                freq[tok] = freq.get(tok, 0) + 1
        ranked = sorted(freq.items(), key=lambda x: x[1], reverse=True)[: self.max_size - 2]
        for i, (word, _) in enumerate(ranked, start=2):
            self.word2idx[word] = i
            self.idx2word[i] = word
        return self

    def encode(self, tokens: list, max_len: int = MAX_SEQ_LEN) -> list:
        ids = [self.word2idx.get(t, 1) for t in tokens][:max_len]
        ids += [0] * (max_len - len(ids))
        return ids

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.word2idx, f)

    def load(self, path: str) -> "Vocabulary":
        with open(path, "rb") as f:
            self.word2idx = pickle.load(f)
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        return self


def load_dataset(path: str, text_col: str = "review", label_col: str = "label") -> pd.DataFrame:
    """
    Function: Load review dataset.
    Works for IMDB / Sentiment140 / Amazon once the caller has renamed the
    source-specific text/label columns to match `text_col`/`label_col`
    (e.g. Sentiment140's raw columns are positional and need renaming first).
    Expects label_col values 0=negative, 1=positive.
    """
    df = pd.read_csv(path)
    df = df[[text_col, label_col]].dropna()
    df.columns = ["text", "label"]
    df["label"] = df["label"].astype(int)
    return df


def vectorize_dataset(df: pd.DataFrame, vocab: Vocabulary = None, fit_vocab: bool = False):
    tokenized = preprocess_corpus(df["text"].tolist())
    if fit_vocab or vocab is None:
        vocab = Vocabulary().build(tokenized)
    sequences = np.array([vocab.encode(t) for t in tokenized])
    labels = df["label"].values
    return sequences, labels, vocab


def partition_among_clients(sequences, labels, num_clients: int,
                             strategy: str = "iid", domain_labels: np.ndarray = None):
    """
    strategy='iid'     -> random shuffle + equal split (classic FedAvg assumption).
    strategy='non_iid' -> split by `domain_labels` (e.g. imdb/sentiment140/amazon)
                          so each client mostly sees one review domain. This is
                          the heterogeneous setting that stresses Adaptive-FedAvg.
    """
    n = len(sequences)
    indices = np.arange(n)

    if strategy == "non_iid" and domain_labels is not None:
        domains = np.unique(domain_labels)
        clients_per_domain = max(1, num_clients // len(domains))
        partitions = []
        for d in domains:
            domain_idx = indices[domain_labels == d]
            np.random.shuffle(domain_idx)
            chunks = np.array_split(domain_idx, clients_per_domain)
            partitions.extend(chunks)
        while len(partitions) < num_clients:
            partitions.append(np.array([], dtype=int))
        partitions = partitions[:num_clients]
    else:
        np.random.shuffle(indices)
        partitions = np.array_split(indices, num_clients)

    client_data = []
    for idx in partitions:
        if len(idx) == 0:
            client_data.append((np.empty((0, sequences.shape[1]), dtype=int), np.empty((0,), dtype=int)))
            continue
        client_data.append((sequences[idx], labels[idx]))
    return client_data


def train_val_split(sequences, labels, val_ratio: float = 0.15):
    stratify = labels if len(set(labels)) > 1 else None
    return train_test_split(sequences, labels, test_size=val_ratio,
                             random_state=42, stratify=stratify)
