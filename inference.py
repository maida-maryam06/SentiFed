"""
Module 6: Sentiment Prediction Module.
Loads the trained global model + vocabulary and runs inference on new,
unseen review text, returning the predicted label and confidence.
"""
import os
import torch
import torch.nn.functional as F

from model import SentimentLSTM
from preprocessing import Vocabulary, clean_text, tokenize_and_filter
from config import MODEL_DIR

LABELS = {0: "Negative", 1: "Positive"}


class SentimentPredictor:
    def __init__(self, model_path: str = None, vocab_path: str = None):
        model_path = model_path or os.path.join(MODEL_DIR, "global_model.pt")
        vocab_path = vocab_path or os.path.join(MODEL_DIR, "vocab.pkl")

        if not os.path.exists(model_path) or not os.path.exists(vocab_path):
            raise FileNotFoundError(
                "Global model/vocab not found. Train the federated model first "
                "(run_simulation.py) which calls save_global_checkpoint()."
            )

        self.vocab = Vocabulary().load(vocab_path)
        self.model = SentimentLSTM()
        self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.model.eval()

    def predict(self, text: str) -> dict:
        """Functions: Accept user review, run inference, display sentiment."""
        cleaned = clean_text(text)
        tokens = tokenize_and_filter(cleaned)
        encoded = self.vocab.encode(tokens)
        tensor = torch.LongTensor([encoded])

        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).squeeze().tolist()

        pred_idx = int(probs.index(max(probs)))
        return {
            "input": text,
            "sentiment": LABELS[pred_idx],
            "confidence": round(max(probs) * 100, 2),
            "probabilities": {LABELS[i]: round(p * 100, 2) for i, p in enumerate(probs)},
        }


def save_global_checkpoint(model, vocab, model_dir: str = MODEL_DIR):
    """Persists the final aggregated global model + vocab for Module 6 to load."""
    torch.save(model.state_dict(), os.path.join(model_dir, "global_model.pt"))
    vocab.save(os.path.join(model_dir, "vocab.pkl"))
