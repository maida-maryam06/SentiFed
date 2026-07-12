"""
Module 4: Federated Learning Communication Layer.
Wraps the Module-3 model in a Flower NumPyClient so it can receive the
global model, train locally, and send updates back to the server.
Reports validation accuracy each round -- the signal Module 5's Adaptive
weighting consumes -- and its weight delta is what Trust-Based Aggregation
checks for divergence from the consensus direction.
"""
import datetime
import flwr as fl

from model import SentimentLSTM, get_model_parameters, set_model_parameters, train_local, evaluate_local
from security import payload_size_bytes
from database import get_conn


class SentimentClient(fl.client.NumPyClient):
    def __init__(self, client_id: str, X_train, y_train, X_val, y_val):
        self.client_id = client_id
        self.model = SentimentLSTM()
        self.X_train, self.y_train = X_train, y_train
        self.X_val, self.y_val = X_val, y_val

    def get_parameters(self, config):
        """Function: Receive global model (initial pull)."""
        return get_model_parameters(self.model)

    def fit(self, parameters, config):
        """Functions: Receive global model, local training, send local updates."""
        set_model_parameters(self.model, parameters)
        train_loss, duration = train_local(self.model, self.X_train, self.y_train)
        val_acc, val_loss = evaluate_local(self.model, self.X_val, self.y_val)
        new_params = get_model_parameters(self.model)

        comm_bytes = payload_size_bytes(new_params)
        round_num = config.get("round", -1)
        self._log_round(round_num, val_acc, val_loss)

        metrics = {
            "client_id": self.client_id,
            "val_accuracy": float(val_acc),
            "val_loss": float(val_loss),
            "train_loss": float(train_loss),
            "comm_bytes": int(comm_bytes),
            "duration": float(duration),
        }
        return new_params, len(self.X_train), metrics

    def evaluate(self, parameters, config):
        """Function: Local validation against the current global model."""
        set_model_parameters(self.model, parameters)
        val_acc, val_loss = evaluate_local(self.model, self.X_val, self.y_val)
        return float(val_loss), len(self.X_val), {"accuracy": float(val_acc)}

    def _log_round(self, round_num, val_acc, val_loss):
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO client_round_metrics
                   (round_number, client_id, local_accuracy, local_loss, num_samples, created_at)
                   VALUES (?,?,?,?,?,?)""",
                (round_num, self.client_id, val_acc, val_loss, len(self.X_train),
                 datetime.datetime.utcnow().isoformat()),
            )


def start_client(client_id, X_train, y_train, X_val, y_val, server_address="127.0.0.1:8080"):
    """Synchronize federated rounds: connects this client to the running server."""
    client = SentimentClient(client_id, X_train, y_train, X_val, y_val)
    fl.client.start_numpy_client(server_address=server_address, client=client)
