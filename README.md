# SentiFed — Adaptive Trust-Aware Federated Learning for Sentiment Analysis

[![Python](https://img.shields.io/badge/Python-3.10%2B-a855f7?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-a855f7?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Flower](https://img.shields.io/badge/Flower-1.8.0-a855f7?style=flat-square)](https://flower.dev)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110-a855f7?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-MIT-a855f7?style=flat-square)](LICENSE)

A research-grade **federated learning system** for sentiment analysis on heterogeneous, non-IID review data — implementing **AT-FedAvg**, a novel aggregation strategy that combines adaptive performance-based client weighting with cosine-similarity trust scoring to resist Byzantine/noisy clients.

Trained across three real-world review datasets: **IMDB**, **Sentiment140**, and **Amazon Product Reviews**, partitioned in a non-IID fashion across 3, 5, and 8 federated clients.

---

## Research Novelty — AT-FedAvg

Most federated learning papers assume IID client data and benign participants. Neither holds in real-world multi-platform review scenarios. **AT-FedAvg** (Adaptive Trust-Aware Federated Averaging) addresses both simultaneously in a single aggregation rule:

**Novelty 1 — Adaptive FedAvg**
Clients are weighted by validation performance (softmax over local accuracy), not just data size. Rewards clients whose update actually generalizes — critical when one client holds only tweets and another holds long-form movie reviews.

```
adaptive_k = softmax(val_acc_k / τ)
```

**Novelty 2 — Trust-Based Aggregation**
Each client's update direction is compared via cosine similarity to the previous global update. An EMA of this signal becomes a persistent trust score — clients that diverge (noisy labels, Byzantine behaviour) are down-weighted or excluded.

```
trust_k^t = β · cos_sim(Δw_k^t, Δw_ref) + (1−β) · trust_k^{t−1}
```

**Combined AT-FedAvg Rule**
```
final_weight_k = normalize( data_weight_k · adaptive_k · trust_k )
w_global = Σ_k final_weight_k · w_local_k
```

---

## Experimental Results

All experiments run on 3 datasets × 3 client configurations × with/without label-flip attack injection.

### Normal Runs (No Attack)

| Clients | Accuracy | Precision | Recall | F1-Score | Training Time |
|---------|----------|-----------|--------|----------|---------------|
| 3       | 74.89%   | 76.48%    | 72.52% | 74.45%   | 1801s         |
| 5       | 73.22%   | 74.91%    | 70.54% | 72.66%   | 1178s         |
| 8       | 75.53%   | 77.16%    | 73.13% | 75.09%   | 1100s         |

### Robustness to Label-Flip Attack

| Clients | Clean Acc. | Attacked Acc. | Drop   | Attacker Ratio |
|---------|------------|---------------|--------|----------------|
| 3       | 74.89%     | 68.64%        | −6.25% | 33%            |
| 5       | 73.22%     | 75.53%        | +2.31% | 20%            |
| 8       | 75.53%     | 74.64%        | −0.89% | 12.5%          |

> **Key finding:** As federation size grows, AT-FedAvg's trust mechanism better isolates the attacker — accuracy drop shrinks from 6.25% (3 clients) to 0.89% (8 clients), demonstrating that robustness scales with client count.

### Convergence Speed (Rounds to reach 70% accuracy)

| 3 Clients | 5 Clients | 8 Clients |
|-----------|-----------|-----------|
| Round 4   | Round 3   | Round 4   |

---

## Architecture

```
Dataset (IMDB + Sentiment140 + Amazon)
              │
              ▼
   Data Preprocessing (NLTK + Sklearn)
              │
              ▼
   Non-IID Partition across N Clients
              │
     ┌────────┼────────┐
     ▼        ▼        ▼
  Client 0  Client 1  Client 2
  BiLSTM    BiLSTM    BiLSTM
  Local     Local     Local
  Train     Train     Train
     └────────┼────────┘
              │
              ▼
   AT-FedAvg Aggregation Server
   (Adaptive × Trust weighting)
              │
              ▼
      Global Sentiment Model
              │
         ┌────┴────┐
         ▼         ▼
     Prediction  Dashboard
     API         (FastAPI +
     /predict    Streamlit)
```

### Model — BiLSTM

```
Input (padded token IDs, max_len=100)
        ↓
Embedding Layer (vocab=20000, dim=128)
        ↓
Bidirectional LSTM (hidden=128, 2×128 output)
        ↓
Dropout (0.3)
        ↓
Dense → Positive / Negative
```

---

## Module Map

| Module | File(s) | Purpose |
|--------|---------|---------|
| 1 — Client Management | `auth.py`, `database.py` | Registration, auth, status tracking |
| 2 — Preprocessing | `preprocessing.py` | Clean, tokenize, vectorize, partition |
| 3 — Local Model | `model.py` | BiLSTM, local train/eval |
| 4 — FL Communication | `fl_client.py`, `security.py` | Flower client, encrypted weight transfer |
| 5 — Aggregation Server | `strategy.py`, `fl_server.py` | **AT-FedAvg novelty** |
| 6 — Prediction | `inference.py` | Global model inference |
| 7 — Evaluation | `metrics.py`, `centralized_baseline.py` | Metrics, charts, FL vs centralized |
| 8 — Dashboard | `api_server.py`, `dashboard.py` | FastAPI + Streamlit |

---

## Setup

```bash
git clone https://github.com/maida-maryam06/SentiFed.git
cd SentiFed

python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### Datasets

Download from Kaggle and place raw files in `datasets/`:

| Dataset | Kaggle Slug |
|---------|-------------|
| IMDB 50K Movie Reviews | `lakshmi25npathi/imdb-dataset-of-50k-movie-reviews` |
| Sentiment140 | `kazanova/sentiment140` |
| Amazon Reviews | `bittlingmayer/amazonreviews` |

Convert to unified format:
```bash
python prepare_datasets.py imdb     "datasets/IMDB Dataset.csv"          datasets/imdb.csv
python prepare_datasets.py s140     datasets/training.1600000....csv      datasets/sentiment140.csv
python prepare_datasets.py amazon   datasets/train.ft.txt                 datasets/amazon.csv
```

---

## Running Experiments

```bash
# 3 clients, non-IID (one dataset domain per client group)
python run_simulation.py --clients 3 --rounds 10 --mode non_iid

# 5 clients with label-flip attack on last client
python run_simulation.py --clients 5 --rounds 10 --mode non_iid --inject-attack

# 8 clients
python run_simulation.py --clients 8 --rounds 10 --mode non_iid
```

### API + Dashboard

```bash
# Terminal 1
uvicorn api_server:app --reload --port 8000

# Terminal 2
streamlit run streamlit_app.py
```

### Sentiment Prediction

```python
from inference import SentimentPredictor
p = SentimentPredictor()
print(p.predict("The service was absolutely excellent!"))
# → {'sentiment': 'Positive', 'confidence': 94.2, ...}
```

---

## Results Visualizations

<table>
<tr>
<td><img src="data_store/accuracy_curve.png" width="380"/></td>
<td><img src="data_store/trust_scores.png" width="380"/></td>
</tr>
<tr>
<td align="center"><em>Global accuracy per round</em></td>
<td align="center"><em>Per-client trust score evolution</em></td>
</tr>
<tr>
<td><img src="data_store/client_config_comparison.png" width="380"/></td>
<td><img src="data_store/fl_vs_centralized.png" width="380"/></td>
</tr>
<tr>
<td align="center"><em>3 vs 5 vs 8 clients</em></td>
<td align="center"><em>FL vs Centralized comparison</em></td>
</tr>
</table>

---

## Tech Stack

- **Model:** PyTorch · BiLSTM
- **Federated Learning:** Flower (flwr)
- **NLP:** NLTK · Scikit-learn
- **API:** FastAPI · Uvicorn
- **Dashboard:** Streamlit · Plotly
- **Security:** Cryptography (Fernet/AES)
- **Database:** SQLite
- **Frontend:** [SentiFed-Frontend](https://github.com/maida-maryam06/SentiFed-Frontend) (Next.js)

---

## Project Structure

```
SentiFed/
├── config.py                  # Central configuration
├── database.py                # SQLite persistence layer
├── auth.py                    # Module 1: Client management
├── preprocessing.py           # Module 2: Data pipeline
├── model.py                   # Module 3: BiLSTM architecture
├── security.py                # Module 4: Encrypted weight transfer
├── fl_client.py               # Module 4: Flower client
├── strategy.py                # Module 5: AT-FedAvg (novelty)
├── fl_server.py               # Module 5: Aggregation server
├── inference.py               # Module 6: Prediction engine
├── metrics.py                 # Module 7: Evaluation & charts
├── centralized_baseline.py    # Module 7: FL vs Centralized
├── api_server.py              # Module 8: FastAPI backend
├── dashboard.py               # Module 8: Streamlit dashboard
├── run_simulation.py          # End-to-end experiment runner
├── prepare_datasets.py        # Dataset conversion utility
├── streamlit_app.py           # Standalone Streamlit (cloud deploy)
├── datasets/                  # Raw + processed datasets
├── saved_models/              # Trained global model + vocab
└── data_store/                # Generated charts + CSVs
```

---

## Related

- [SentiFed-Frontend](https://github.com/maida-maryam06/SentiFed-Frontend) — Next.js dashboard
- [SecureFL](https://github.com/maida-maryam06/SecureFL) — Byzantine-robust FL with SOC monitoring

---

## Author

**Maida Maryam** — BS Computer Science, Bahria University Lahore (2026)
AI/ML · Federated Learning · NLP · AI Security

[![GitHub](https://img.shields.io/badge/GitHub-maida--maryam06-a855f7?style=flat-square&logo=github)](https://github.com/maida-maryam06)
