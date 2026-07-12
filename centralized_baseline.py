"""
Centralized baseline trainer -- used purely as the comparison point for
"Federated Learning vs Centralized Learning" (Module 7 requirement).
Trains the same SentimentLSTM architecture on the full pooled dataset with
no federation, so accuracy / training-time / communication-cost are
directly comparable against the AT-FedAvg run.
"""
import time
import torch
from model import SentimentLSTM, train_local
from metrics import compute_classification_metrics


def train_centralized(X_train, y_train, X_val, y_val, epochs: int = 5) -> tuple:
    model = SentimentLSTM()

    start = time.time()
    for _ in range(epochs):
        train_local(model, X_train, y_train, epochs=1)
    duration = time.time() - start

    model.eval()
    with torch.no_grad():
        logits = model(torch.LongTensor(X_val))
        probs = torch.softmax(logits, dim=1).numpy()
        preds = probs.argmax(axis=1)

    metrics = compute_classification_metrics(y_val, preds, probs)
    metrics["training_time"] = round(duration, 2)
    metrics["communication_cost"] = 0  # no network transfer in the centralized setting
    return metrics, model
