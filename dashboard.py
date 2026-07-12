"""
Module 8: Visualization Dashboard.
Run with: streamlit run dashboard.py
(api_server.py must be running on http://localhost:8000)
"""
import requests
import streamlit as st
import plotly.express as px

API_BASE = "http://localhost:8000"

st.set_page_config(page_title="Federated Sentiment Dashboard", layout="wide")
st.title("Federated Learning Sentiment Analysis — Live Dashboard")

try:
    summary = requests.get(f"{API_BASE}/dashboard/summary", timeout=5).json()
except Exception:
    st.error("Could not reach the API server. Start it with: uvicorn api_server:app --reload")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Connected Clients", summary.get("connected_clients", 0))
col2.metric("Registered Clients", summary.get("total_registered_clients", 0))
col3.metric("Rounds Completed", summary.get("rounds_completed", 0))
acc = summary.get("latest_accuracy")
col4.metric("Global Accuracy", f"{acc * 100:.2f}%" if acc else "—")

st.divider()

rounds = requests.get(f"{API_BASE}/dashboard/rounds", timeout=5).json()
client_metrics = requests.get(f"{API_BASE}/dashboard/client-metrics", timeout=5).json()

c1, c2 = st.columns(2)
with c1:
    st.subheader("Global Accuracy per Round")
    if rounds:
        st.plotly_chart(
            px.line(rounds, x="round_number", y="global_accuracy", markers=True, template="plotly_dark"),
            use_container_width=True,
        )
    else:
        st.info("No completed rounds yet.")

with c2:
    st.subheader("Communication Overhead per Round")
    if rounds:
        st.plotly_chart(
            px.bar(rounds, x="round_number", y="communication_bytes", template="plotly_dark"),
            use_container_width=True,
        )
    else:
        st.info("No completed rounds yet.")

st.subheader("Per-Client Trust Score (Trust-Based Aggregation)")
if client_metrics:
    st.plotly_chart(
        px.line(client_metrics, x="round_number", y="trust_score", color="client_id",
                markers=True, template="plotly_dark"),
        use_container_width=True,
    )
else:
    st.info("No client metrics yet.")

st.subheader("Per-Client Final Aggregation Weight (Adaptive x Trust)")
if client_metrics:
    st.plotly_chart(
        px.bar(client_metrics, x="round_number", y="final_weight", color="client_id",
               barmode="group", template="plotly_dark"),
        use_container_width=True,
    )

st.subheader("Recent Client Round Metrics")
if client_metrics:
    st.dataframe(client_metrics[-20:], use_container_width=True)
