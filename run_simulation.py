"""
End-to-end FL experiment runner — Windows compatible (no Ray required).
Runs the full federated loop manually: each round calls every client's
fit() directly in-process, then passes updates to AT-FedAvg aggregation.

Usage:
  python run_simulation.py --clients 3 --rounds 10 --mode non_iid
  python run_simulation.py --clients 5 --rounds 10 --mode non_iid --inject-attack
  python run_simulation.py --clients 8 --rounds 10 --mode non_iid
"""
import argparse
import time
import numpy as np

from config import NUM_ROUNDS
from database import init_db, log_event
from model import SentimentLSTM, get_model_parameters, set_model_parameters
from preprocessing import load_dataset, vectorize_dataset, partition_among_clients, train_val_split
from model import train_local, evaluate_local
from inference import save_global_checkpoint

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def inject_label_flip_attack(y: np.ndarray, flip_ratio: float = 0.5, seed: int = 0) -> np.ndarray:
    """Simulates a malicious client by flipping a fraction of its labels."""
    rng = np.random.RandomState(seed)
    y_attacked = y.copy()
    n_flip = int(len(y) * flip_ratio)
    if n_flip == 0:
        return y_attacked
    idx = rng.choice(len(y), size=n_flip, replace=False)
    y_attacked[idx] = 1 - y_attacked[idx]
    return y_attacked


def flatten(ndarrays):
    return np.concatenate([a.ravel() for a in ndarrays])


def cosine_similarity(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def softmax(x, tau=1.0):
    x = np.array(x) / tau
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()


def at_fedavg_aggregate(client_updates, n_samples_list, val_accs,
                         trust_scores, prev_global_flat, tau=1.0, beta=0.65,
                         blacklist_threshold=0.15):
    """
    AT-FedAvg aggregation (research novelty):
      final_weight = normalize(data_weight * adaptive_weight * trust_weight)
    """
    n_total = sum(n_samples_list)
    data_weight = np.array([n / n_total for n in n_samples_list])
    adaptive_weight = softmax(val_accs, tau=tau)

    trust_weight = np.array(trust_scores)

    # Update trust scores using cosine similarity of update directions
    new_trust_scores = trust_scores.copy()
    flat_updates = [flatten(u) for u in client_updates]

    if prev_global_flat is not None:
        for i in range(len(client_updates)):
            delta = flat_updates[i] - prev_global_flat
            sim = cosine_similarity(delta, prev_global_flat)
            sim_unit = (sim + 1) / 2  # map [-1,1] -> [0,1]
            new_t = beta * sim_unit + (1 - beta) * trust_scores[i]
            new_trust_scores[i] = float(np.clip(new_t, 0.0, 1.0))
        trust_weight = np.array(new_trust_scores)

    # Zero out blacklisted clients
    trust_weight = np.array([
        w if w >= blacklist_threshold else 0.0
        for w in trust_weight
    ])

    combined = data_weight * adaptive_weight * trust_weight
    if combined.sum() == 0:
        combined = data_weight  # fallback
    else:
        combined = combined / combined.sum()

    # Weighted average of model parameters
    agg = [np.zeros_like(layer) for layer in client_updates[0]]
    for w, params in zip(combined, client_updates):
        for i, layer in enumerate(params):
            agg[i] += w * layer

    new_global_flat = flatten(agg)
    return agg, new_trust_scores, combined, new_global_flat


def evaluate_global(model, X_val, y_val):
    model.eval()
    with torch.no_grad():
        logits = model(torch.LongTensor(X_val))
        probs = F.softmax(logits, dim=1).numpy()
        preds = probs.argmax(axis=1)
    acc = accuracy_score(y_val, preds)
    prec = precision_score(y_val, preds, zero_division=0)
    rec = recall_score(y_val, preds, zero_division=0)
    f1 = f1_score(y_val, preds, zero_division=0)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def run_experiment(num_clients, num_rounds, dataset_paths,
                    strategy_mode="non_iid", malicious_client_ids=None):
    init_db()
    log_event("INFO", f"Starting experiment: clients={num_clients}, mode={strategy_mode}, "
                       f"attack_clients={malicious_client_ids}")
    print(f"\n{'='*60}")
    print(f"  SentiFed — AT-FedAvg Experiment")
    print(f"  Clients: {num_clients} | Rounds: {num_rounds} | Mode: {strategy_mode}")
    if malicious_client_ids:
        print(f"  Attack injected into client(s): {malicious_client_ids}")
    print(f"{'='*60}\n")

    # ── Load + vectorize datasets ──────────────────────────────────────────────
    print("Loading datasets...")
    all_sequences, all_labels, all_domains = [], [], []
    vocab = None
    for domain, path in dataset_paths.items():
        print(f"  [{domain}] {path}")
        df = load_dataset(path)
        seqs, labels, vocab = vectorize_dataset(df, vocab=vocab, fit_vocab=(vocab is None))
        all_sequences.append(seqs)
        all_labels.append(labels)
        all_domains.extend([domain] * len(labels))

    sequences = np.vstack(all_sequences)
    labels = np.concatenate(all_labels)
    domains = np.array(all_domains)
    print(f"  Total samples: {len(sequences)}\n")

    # ── Partition across clients ───────────────────────────────────────────────
    print(f"Partitioning data across {num_clients} clients ({strategy_mode})...")
    partitions = partition_among_clients(sequences, labels, num_clients,
                                          strategy=strategy_mode, domain_labels=domains)

    if malicious_client_ids:
        for cid in malicious_client_ids:
            X, y = partitions[cid]
            if len(y) > 0:
                partitions[cid] = (X, inject_label_flip_attack(y))
                print(f"  ⚠️  Label-flip attack injected into client_{cid}")

    # Build per-client train/val splits
    clients = []
    for i, (X, y) in enumerate(partitions):
        if len(X) == 0:
            continue
        X_train, X_val, y_train, y_val = train_val_split(X, y)
        clients.append({
            "id": f"client_{i}",
            "X_train": X_train, "y_train": y_train,
            "X_val": X_val,   "y_val": y_val,
            "n_samples": len(X_train),
        })
        print(f"  client_{i}: {len(X_train)} train, {len(X_val)} val samples")

    # ── Initialize global model ────────────────────────────────────────────────
    global_model = SentimentLSTM()
    global_params = get_model_parameters(global_model)
    trust_scores = [1.0] * len(clients)
    prev_global_flat = None
    experiment_start = time.time()

    print(f"\nStarting {num_rounds} federated rounds...\n")

    for round_num in range(1, num_rounds + 1):
        round_start = time.time()
        print(f"── Round {round_num}/{num_rounds} ──────────────────────────────")

        client_updates, n_samples_list, val_accs = [], [], []

        # ── Local training on each client ──────────────────────────────────────
        for client in clients:
            local_model = SentimentLSTM()
            set_model_parameters(local_model, global_params)

            train_loss, duration = train_local(
                local_model, client["X_train"], client["y_train"]
            )
            val_acc, val_loss = evaluate_local(
                local_model, client["X_val"], client["y_val"]
            )

            updated_params = get_model_parameters(local_model)
            client_updates.append(updated_params)
            n_samples_list.append(client["n_samples"])
            val_accs.append(val_acc)

            print(f"  {client['id']}: loss={train_loss:.4f}  val_acc={val_acc:.4f}  "
                  f"trust={trust_scores[clients.index(client)]:.4f}")

        # ── AT-FedAvg aggregation ──────────────────────────────────────────────
        global_params, trust_scores, final_weights, prev_global_flat = at_fedavg_aggregate(
            client_updates, n_samples_list, val_accs,
            trust_scores, prev_global_flat
        )

        # Load aggregated params into the global model
        set_model_parameters(global_model, global_params)

        # Global evaluation
        all_X_val = np.vstack([c["X_val"] for c in clients])
        all_y_val = np.concatenate([c["y_val"] for c in clients])
        global_metrics = evaluate_global(global_model, all_X_val, all_y_val)

        round_duration = time.time() - round_start
        print(f"\n  ✅ Global — acc={global_metrics['accuracy']:.4f}  "
              f"prec={global_metrics['precision']:.4f}  "
              f"rec={global_metrics['recall']:.4f}  "
              f"f1={global_metrics['f1']:.4f}  "
              f"({round_duration:.1f}s)\n")

        log_event("INFO", f"Round {round_num} | acc={global_metrics['accuracy']:.4f} | "
                           f"clients={len(clients)}")

    # ── Save final global model ────────────────────────────────────────────────
    total_time = time.time() - experiment_start
    print(f"{'='*60}")
    print(f"  Training complete in {total_time:.1f}s")
    print(f"  Final accuracy: {global_metrics['accuracy']*100:.2f}%")
    print(f"{'='*60}\n")

    save_global_checkpoint(global_model, vocab)
    print("  Global model saved to saved_models/")
    log_event("INFO", f"Experiment finished. Total time: {total_time:.1f}s")

    return global_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clients", type=int, default=3, choices=[3, 5, 8])
    parser.add_argument("--rounds", type=int, default=NUM_ROUNDS)
    parser.add_argument("--mode", default="non_iid", choices=["iid", "non_iid"])
    parser.add_argument("--inject-attack", action="store_true",
                         help="Flip labels on the last client to test Trust-Based Aggregation")
    parser.add_argument("--imdb", default="datasets/imdb.csv")
    parser.add_argument("--sentiment140", default="datasets/sentiment140.csv")
    parser.add_argument("--amazon", default="datasets/amazon.csv")
    args = parser.parse_args()

    dataset_paths = {
        "imdb": args.imdb,
        "sentiment140": args.sentiment140,
        "amazon": args.amazon,
    }
    malicious = [args.clients - 1] if args.inject_attack else None

    run_experiment(args.clients, args.rounds, dataset_paths,
                    strategy_mode=args.mode, malicious_client_ids=malicious)