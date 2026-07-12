"""
FastAPI backend exposing:
  - Module 1: client registration / authentication / status / listing
  - Module 6: sentiment prediction endpoint
  - Module 8: dashboard data endpoints (consumed by dashboard.py / Streamlit)

Run with: uvicorn api_server:app --reload --port 8000
"""
from typing import Optional

from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel

from database import init_db
from auth import register_client, authenticate_client, set_client_status, list_clients
from inference import SentimentPredictor
from metrics import fetch_round_history, fetch_client_history

app = FastAPI(title="Federated Sentiment Analysis API", version="1.0.0")
init_db()

_predictor: Optional[SentimentPredictor] = None


def get_predictor() -> SentimentPredictor:
    global _predictor
    if _predictor is None:
        _predictor = SentimentPredictor()
    return _predictor


# ==================== Module 1: Client Management ====================

class ClientRegisterRequest(BaseModel):
    client_id: str
    client_secret: str
    device_info: dict = {}


class ClientLoginRequest(BaseModel):
    client_id: str
    client_secret: str


@app.post("/clients/register")
def api_register_client(req: ClientRegisterRequest):
    try:
        return register_client(req.client_id, req.client_secret, req.device_info)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/clients/login")
def api_login_client(req: ClientLoginRequest):
    if not authenticate_client(req.client_id, req.client_secret):
        raise HTTPException(status_code=401, detail="Invalid client credentials")
    set_client_status(req.client_id, "active")
    return {"client_id": req.client_id, "status": "authenticated"}


@app.post("/clients/{client_id}/disconnect")
def api_disconnect_client(client_id: str):
    set_client_status(client_id, "disconnected")
    return {"client_id": client_id, "status": "disconnected"}


@app.get("/clients")
def api_list_clients():
    return list_clients()


# ==================== Module 6: Sentiment Prediction ====================

class PredictRequest(BaseModel):
    text: str


@app.post("/predict")
def api_predict(req: PredictRequest, predictor: SentimentPredictor = Depends(get_predictor)):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text must not be empty")
    return predictor.predict(req.text)


# ==================== Module 8: Dashboard Data ====================

@app.get("/dashboard/rounds")
def api_dashboard_rounds():
    return fetch_round_history().to_dict(orient="records")


@app.get("/dashboard/client-metrics")
def api_dashboard_client_metrics():
    return fetch_client_history().to_dict(orient="records")


@app.get("/dashboard/summary")
def api_dashboard_summary():
    df = fetch_round_history()
    clients = list_clients()
    active = [c for c in clients if c["status"] == "active"]
    if df.empty:
        return {
            "rounds_completed": 0,
            "latest_accuracy": None,
            "connected_clients": len(active),
            "total_registered_clients": len(clients),
        }
    latest = df.iloc[-1]
    return {
        "rounds_completed": int(latest["round_number"]),
        "latest_accuracy": float(latest["global_accuracy"]),
        "connected_clients": len(active),
        "total_registered_clients": len(clients),
    }


@app.get("/health")
def health():
    return {"status": "ok"}
