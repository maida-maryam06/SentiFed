"""
Central configuration for the Federated Learning Sentiment Analysis System.
All modules import constants from here so there is a single source of truth.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_store")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
DB_PATH = os.path.join(BASE_DIR, "fl_system.db")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------- Federated learning config ----------------
NUM_CLIENTS = int(os.environ.get("NUM_CLIENTS", 3))     # supports 3 / 5 / 8
NUM_ROUNDS = int(os.environ.get("NUM_ROUNDS", 10))
LOCAL_EPOCHS = 2
LOCAL_BATCH_SIZE = 32
LOCAL_LR = 1e-3

# ---------------- AT-FedAvg (research novelty) hyperparameters ----------------
# Novelty 1: Adaptive FedAvg -> softmax(val_acc / tau) reweighting
ADAPTIVE_TEMPERATURE = 1.0

# Novelty 2: Trust-Based Aggregation -> EMA of cosine-similarity-derived trust
TRUST_BETA = 0.65                  # weight given to *this* round's similarity signal
TRUST_MIN_CLIP = 0.0
TRUST_MAX_CLIP = 1.0
TRUST_BLACKLIST_THRESHOLD = 0.15   # clients whose trust falls below this get zero weight
ISOLATION_FOREST_CHECK_EVERY = 3   # rounds between anomaly sweeps over trust history

# ---------------- Model architecture (Module 3) ----------------
VOCAB_SIZE = 20000
EMBED_DIM = 128
HIDDEN_DIM = 128
NUM_LSTM_LAYERS = 1
BIDIRECTIONAL = True
MAX_SEQ_LEN = 100
NUM_CLASSES = 2  # Positive / Negative

# ---------------- Security (Module 4) ----------------
FERNET_KEY_PATH = os.path.join(BASE_DIR, "secret.key")

# ---------------- Networking ----------------
FLOWER_SERVER_ADDRESS = "0.0.0.0:8080"
API_HOST = "0.0.0.0"
API_PORT = 8000
