"""
Module 3: Local Sentiment Analysis Model.
Defines the Embedding -> BiLSTM -> Dense architecture and the local
train/validate routines that run on each simulated client device.
"""
import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from config import (VOCAB_SIZE, EMBED_DIM, HIDDEN_DIM, NUM_LSTM_LAYERS,
                     BIDIRECTIONAL, NUM_CLASSES, LOCAL_LR, LOCAL_BATCH_SIZE, LOCAL_EPOCHS)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SentimentLSTM(nn.Module):
    """Input Layer -> Embedding -> LSTM -> Dense -> Positive/Negative."""

    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
                 num_layers=NUM_LSTM_LAYERS, bidirectional=BIDIRECTIONAL, num_classes=NUM_CLASSES):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                             bidirectional=bidirectional, batch_first=True)
        lstm_out_dim = hidden_dim * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(lstm_out_dim, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        _, (h_n, _) = self.lstm(embedded)
        if self.lstm.bidirectional:
            final = torch.cat((h_n[-2], h_n[-1]), dim=1)
        else:
            final = h_n[-1]
        return self.fc(self.dropout(final))


class ReviewDataset(Dataset):
    def __init__(self, sequences, labels):
        self.X = torch.LongTensor(sequences)
        self.y = torch.LongTensor(labels)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def get_model_parameters(model: nn.Module) -> list:
    """Output: Local model weights, as a list of numpy arrays (Flower's format)."""
    return [val.detach().cpu().numpy() for val in model.state_dict().values()]


def set_model_parameters(model: nn.Module, parameters: list):
    keys = list(model.state_dict().keys())
    new_state = {k: torch.tensor(v) for k, v in zip(keys, parameters)}
    model.load_state_dict(new_state, strict=True)


def train_local(model, X_train, y_train, epochs=LOCAL_EPOCHS,
                 batch_size=LOCAL_BATCH_SIZE, lr=LOCAL_LR):
    """Function: Local training."""
    model.to(device)
    model.train()
    loader = DataLoader(ReviewDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    start = time.time()
    total_loss, total_samples = 0.0, 0
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
            total_samples += xb.size(0)
    duration = time.time() - start
    avg_loss = total_loss / max(total_samples, 1)
    return avg_loss, duration


def evaluate_local(model, X_val, y_val, batch_size=LOCAL_BATCH_SIZE):
    """Function: Local validation. Output: Local accuracy."""
    model.to(device)
    model.eval()
    loader = DataLoader(ReviewDataset(X_val, y_val), batch_size=batch_size)
    criterion = nn.CrossEntropyLoss()

    correct, total, total_loss = 0, 0, 0.0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = criterion(out, yb)
            total_loss += loss.item() * xb.size(0)
            preds = out.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += xb.size(0)

    acc = correct / max(total, 1)
    avg_loss = total_loss / max(total, 1)
    return acc, avg_loss
