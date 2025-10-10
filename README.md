# 🌩️ OGNimbus — Predictive Analytics Platform

**OGNimbus** is an end-to-end oilfield production forecasting and visualization platform.  
It combines robust statistical decline-curve models, continuity anchoring, and bootstrap uncertainty estimation into an easy-to-use web dashboard.  
Built entirely with **FastAPI + React + ECharts**, it enables engineers and executives to view **Oil, Gas, and Water** forecasts with calibrated probabilistic bands.

---

## 🚀 Overview

OGNimbus provides:

### 🔹 Automatic production data normalization
Converts raw gauge readings from the ogPumper service into clean, continuous time series for **Oil, Gas, and Water**.

### 🔹 Model-driven decline forecasting
Fits **Exponential**, **Hyperbolic**, and **Two-Phase Hyperbolic+Exponential** models with robust Huber regression and AIC model selection.

### 🔹 Forecast bands (P10–P90)
Derived from log-space residual bootstraps for probabilistic prediction intervals.

### 🔹 Anomaly detection
Flags significant deviations (> 2.5σ) during training to highlight operational anomalies.

### 🔹 Interactive overlay UI
Real-time visualization of actual vs forecast streams with dynamic toggles, log scaling, and time horizon control.

---

## 🧠 Core Architecture

| Layer | Technology | Description |
|-------|-------------|-------------|
| **Backend** | FastAPI | Hosts `/api/series`, `/api/forecast`, and `/api/overlay` endpoints |
| **Modeling Engine** | NumPy-based statistical DCA (decline-curve analysis) | Fits decline models and generates p10/p50/p90 forecasts |
| **Data Client** | HTTPX + in-memory TTL cache | Pulls data from ogPumper via API key-authenticated requests |
| **Frontend** | React + ECharts | Displays production overlays and forecast bands interactively |

---

## 🧩 API Endpoints

### `GET /api/series`
Fetch normalized production history.

**Params:**  
`from`, `thru`, `lease`

**Returns:**  
```json
{ "lease": "...", "actual": [...] }


