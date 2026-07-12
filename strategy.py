"""
Module 5: Federated Aggregation Server.
Implements AT-FedAvg (Adaptive Trust-Aware Federated Averaging) -- the
research novelty combining:

  1. Adaptive FedAvg: clients are weighted by validation performance
     (softmax(val_acc / tau)), not just by data size. Rewards clients whose
     local update actually generalizes -- important when client domains
     differ (IMDB vs Sentiment140 vs Amazon).

  2. Trust-Based Aggregation: each client's weight update is compared via
     cosine similarity to the previous global update direction. An EMA of
     this similarity becomes a persistent trust score; clients that drift
     too far (noisy labels / Byzantine behaviour) are down-weighted or
     dropped entirely. A periodic Isolation Forest sweep flags clients
     whose trust trajectory looks anomalous relative to the cohort.

Final weight = data_size_weight * adaptive_weight * trust_weight (renormalized).
"""
import time
from typing import List, Tuple, Dict, Optional, Union

import numpy as np
import flwr as fl
from flwr.common import FitIns, parameters_to_ndarrays, ndarrays_to_parameters
from flwr.server.client_proxy import ClientProxy
from sklearn.ensemble import IsolationForest

from config import (ADAPTIVE_TEMPERATURE, TRUST_BETA, TRUST_MIN_CLIP, TRUST_MAX_CLIP,
                     TRUST_BLACKLIST_THRESHOLD, ISOLATION_FOREST_CHECK_EVERY)
from database import get_conn, log_event
from security import payload_size_bytes


def _flatten(ndarrays: List[np.ndarray]) -> np.ndarray:
    return np.concatenate([a.ravel() for a in ndarrays])


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


class ATFedAvg(fl.server.strategy.FedAvg):
    """Custom Flower Strategy implementing the AT-FedAvg novelty."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trust_history: Dict[str, float] = {}
        self.trust_score_log: Dict[str, List[float]] = {}
        self.prev_global_flat: Optional[np.ndarray] = None
        self.prev_round_params_flat: Optional[np.ndarray] = None

    def configure_fit(self, server_round, parameters, client_manager):
        """Function: Redistribute global model + tag each client with the round number."""
        fit_configs = super().configure_fit(server_round, parameters, client_manager)
        tagged = []
        for client, fit_ins in fit_configs:
            cfg = dict(fit_ins.config)
            cfg["round"] = server_round
            tagged.append((client, FitIns(fit_ins.parameters, cfg)))
        return tagged

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, "fl.common.FitRes"]],
        failures: List[Union[Tuple[ClientProxy, "fl.common.FitRes"], BaseException]],
    ):
        """Function: Receive client weights + Perform AT-FedAvg (novelty) -> Global model."""
        if not results:
            return None, {}

        start = time.time()

        client_ids, ndarrays_list, n_samples_list, val_accs = [], [], [], []
        for client, fit_res in results:
            cid = fit_res.metrics.get("client_id", client.cid)
            client_ids.append(cid)
            ndarrays_list.append(parameters_to_ndarrays(fit_res.parameters))
            n_samples_list.append(fit_res.num_examples)
            val_accs.append(fit_res.metrics.get("val_accuracy", 0.0))

        n_samples = np.array(n_samples_list, dtype=np.float64)
        data_weight = n_samples / n_samples.sum()

        # ---------- Novelty 1: Adaptive weighting by validation performance ----------
        adaptive_weight = _softmax(np.array(val_accs) / ADAPTIVE_TEMPERATURE)

        # ---------- Novelty 2: Trust-based weighting by update-direction similarity ----------
        flat_updates = [_flatten(nds) for nds in ndarrays_list]
        trust_weight = np.ones(len(results))

        if self.prev_global_flat is not None:
            for i, cid in enumerate(client_ids):
                delta = flat_updates[i] - self.prev_global_flat
                ref_delta = (self.prev_round_params_flat - self.prev_global_flat
                             if self.prev_round_params_flat is not None else delta)
                sim = _cosine_similarity(delta, ref_delta)            # in [-1, 1]
                sim_unit = (sim + 1) / 2                               # mapped to [0, 1]
                prev_trust = self.trust_history.get(cid, 1.0)
                t = TRUST_BETA * sim_unit + (1 - TRUST_BETA) * prev_trust
                t = float(np.clip(t, TRUST_MIN_CLIP, TRUST_MAX_CLIP))
                self.trust_history[cid] = t
                trust_weight[i] = t
                self.trust_score_log.setdefault(cid, []).append(t)
        else:
            for cid in client_ids:
                self.trust_history[cid] = 1.0
                self.trust_score_log.setdefault(cid, []).append(1.0)

        if server_round % ISOLATION_FOREST_CHECK_EVERY == 0:
            self._isolation_forest_flag()

        # Hard cut: clients whose trust has collapsed are excluded this round
        trust_weight = np.array([
            w if self.trust_history.get(cid, 1.0) >= TRUST_BLACKLIST_THRESHOLD else 0.0
            for w, cid in zip(trust_weight, client_ids)
        ])

        # ---------- Combine: data size * adaptive performance * trust ----------
        combined = data_weight * adaptive_weight * trust_weight
        if combined.sum() == 0:
            combined = data_weight  # fail-safe fallback to plain FedAvg weighting
        else:
            combined = combined / combined.sum()

        agg_ndarrays = [np.zeros_like(layer) for layer in ndarrays_list[0]]
        for w, nds in zip(combined, ndarrays_list):
            for layer_idx, layer in enumerate(nds):
                agg_ndarrays[layer_idx] += w * layer

        self.prev_round_params_flat = flat_updates[int(np.argmax(combined))]
        self.prev_global_flat = _flatten(agg_ndarrays)

        duration = time.time() - start
        self._log_round(server_round, client_ids, n_samples_list, val_accs,
                         adaptive_weight, trust_weight, combined, duration, ndarrays_list)

        aggregated_metrics = {"avg_val_accuracy": float(np.average(val_accs, weights=n_samples))}
        return ndarrays_to_parameters(agg_ndarrays), aggregated_metrics

    def _isolation_forest_flag(self):
        """Periodic anomaly sweep over trust-score trajectories (Module 5 robustness)."""
        cids = [c for c, hist in self.trust_score_log.items() if len(hist) >= 2]
        if len(cids) < 3:
            return
        X = np.array([
            self.trust_score_log[c][-3:] if len(self.trust_score_log[c]) >= 3
            else [self.trust_score_log[c][-1]] * 3
            for c in cids
        ])
        try:
            iso = IsolationForest(contamination=0.2, random_state=42).fit(X)
            preds = iso.predict(X)
            for cid, p in zip(cids, preds):
                if p == -1:
                    log_event("WARNING",
                              f"IsolationForest flagged client {cid} as anomalous "
                              f"(trust trajectory: {self.trust_score_log[cid][-3:]})")
        except Exception as e:
            log_event("ERROR", f"IsolationForest check failed: {e}")

    def _log_round(self, round_num, client_ids, n_samples_list, val_accs,
                    adaptive_weight, trust_weight, combined, duration, ndarrays_list):
        total_comm_bytes = sum(payload_size_bytes(nds) for nds in ndarrays_list)
        global_acc = float(np.average(val_accs, weights=n_samples_list))

        with get_conn() as conn:
            conn.execute(
                """INSERT INTO rounds (round_number, global_accuracy, num_participating_clients,
                                       communication_bytes, duration_seconds)
                   VALUES (?,?,?,?,?)""",
                (round_num, global_acc, len(client_ids), total_comm_bytes, duration),
            )
            for cid, aw, tw, fw in zip(client_ids, adaptive_weight, trust_weight, combined):
                conn.execute(
                    """UPDATE client_round_metrics SET adaptive_weight=?, trust_score=?, final_weight=?
                       WHERE client_id=? AND round_number=?""",
                    (float(aw), float(tw), float(fw), cid, round_num),
                )

        log_event("INFO", f"Round {round_num} aggregated | global_acc={global_acc:.4f} "
                           f"| clients={len(client_ids)} | comm={total_comm_bytes}B")
