"""
Module 5 launcher: starts a real Flower aggregation server using AT-FedAvg.
Use this when running clients as separate processes/devices. For research
experiments in a single process, use run_simulation.py instead.
"""
import argparse
import flwr as fl
from flwr.common import ndarrays_to_parameters

from strategy import ATFedAvg
from model import SentimentLSTM, get_model_parameters
from config import NUM_ROUNDS, FLOWER_SERVER_ADDRESS
from database import init_db, log_event


def main(num_rounds: int = NUM_ROUNDS, min_clients: int = 3):
    init_db()
    init_model = SentimentLSTM()
    initial_parameters = ndarrays_to_parameters(get_model_parameters(init_model))

    strategy = ATFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
        initial_parameters=initial_parameters,
    )

    log_event("INFO", f"Starting FL server | rounds={num_rounds} | min_clients={min_clients}")
    fl.server.start_server(
        server_address=FLOWER_SERVER_ADDRESS,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=NUM_ROUNDS)
    parser.add_argument("--min-clients", type=int, default=3, choices=[3, 5, 8])
    args = parser.parse_args()
    main(num_rounds=args.rounds, min_clients=args.min_clients)
