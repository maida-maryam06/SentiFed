"""
Module 7: Performance Evaluation Module.
Computes accuracy/precision/recall/F1/loss, training time, and communication
overhead; renders graphs/tables, including the required FL-vs-Centralized
and 3-vs-5-vs-8-client comparisons.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, log_loss

from database import get_conn
from config import DATA_DIR


def compute_classification_metrics(y_true, y_pred, y_prob=None) -> dict:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None:
        metrics["loss"] = log_loss(y_true, y_prob)
    return {k: round(v, 4) for k, v in metrics.items()}


def fetch_round_history() -> pd.DataFrame:
    with get_conn() as conn:
        return pd.read_sql_query("SELECT * FROM rounds ORDER BY round_number", conn)


def fetch_client_history() -> pd.DataFrame:
    with get_conn() as conn:
        return pd.read_sql_query("SELECT * FROM client_round_metrics ORDER BY round_number", conn)


def plot_accuracy_curve(save_path: str = None):
    df = fetch_round_history()
    if df.empty:
        return None
    plt.figure(figsize=(8, 5))
    plt.plot(df["round_number"], df["global_accuracy"], marker="o", color="#a855f7")
    plt.xlabel("Federated Round")
    plt.ylabel("Global Accuracy")
    plt.title("Global Model Accuracy per Round (AT-FedAvg)")
    plt.grid(alpha=0.3)
    save_path = save_path or os.path.join(DATA_DIR, "accuracy_curve.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def plot_communication_overhead(save_path: str = None):
    df = fetch_round_history()
    if df.empty:
        return None
    plt.figure(figsize=(8, 5))
    plt.bar(df["round_number"], df["communication_bytes"] / 1024, color="#06040f", edgecolor="#a855f7")
    plt.xlabel("Federated Round")
    plt.ylabel("Communication Overhead (KB)")
    plt.title("Per-Round Communication Cost")
    save_path = save_path or os.path.join(DATA_DIR, "comm_overhead.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def plot_client_trust_scores(save_path: str = None):
    df = fetch_client_history()
    if df.empty or "trust_score" not in df.columns or df["trust_score"].isna().all():
        return None
    plt.figure(figsize=(8, 5))
    for cid, group in df.groupby("client_id"):
        plt.plot(group["round_number"], group["trust_score"], marker="o", label=cid)
    plt.xlabel("Federated Round")
    plt.ylabel("Trust Score")
    plt.title("Per-Client Trust Score Evolution (Trust-Based Aggregation)")
    plt.legend()
    plt.grid(alpha=0.3)
    save_path = save_path or os.path.join(DATA_DIR, "trust_scores.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def compare_client_configs(results: dict, save_path: str = None):
    """results = {3: {"accuracy":0.88,...}, 5: {...}, 8: {...}} -> 3 vs 5 vs 8 comparison."""
    df = pd.DataFrame(results).T
    df.index.name = "num_clients"
    csv_path = os.path.join(DATA_DIR, "client_config_comparison.csv")
    df.to_csv(csv_path)

    plt.figure(figsize=(8, 5))
    df["accuracy"].plot(kind="bar", color="#a855f7")
    plt.ylabel("Final Global Accuracy")
    plt.title("Accuracy vs Number of Clients (3 vs 5 vs 8)")
    save_path = save_path or os.path.join(DATA_DIR, "client_config_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return csv_path, save_path


def compare_fl_vs_centralized(fl_metrics: dict, centralized_metrics: dict, save_path: str = None):
    df = pd.DataFrame({"Federated (AT-FedAvg)": fl_metrics, "Centralized": centralized_metrics})
    csv_path = os.path.join(DATA_DIR, "fl_vs_centralized.csv")
    df.to_csv(csv_path)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric in zip(axes, ["accuracy", "training_time", "communication_cost"]):
        if metric in df.index:
            df.loc[metric].plot(kind="bar", ax=ax, color=["#a855f7", "#06040f"])
            ax.set_title(metric)
    plt.tight_layout()
    save_path = save_path or os.path.join(DATA_DIR, "fl_vs_centralized.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return csv_path, save_path


def export_metrics_json(metrics: dict, filename: str = "evaluation_summary.json") -> str:
    path = os.path.join(DATA_DIR, filename)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    return path
