# OGNimbus

**OGNimbus** is an end-to-end oilfield production forecasting and visualization platform.  
It combines robust statistical decline-curve models, continuity anchoring, and bootstrap uncertainty estimation into an easy-to-use web dashboard.  
Built entirely with **FastAPI + React + ECharts**, it enables engineers and executives to view **Oil, Gas, and Water** forecasts with calibrated probabilistic bands.
<img width="1014" height="629" alt="image" src="https://github.com/user-attachments/assets/726522e6-9b09-4e4c-8e92-edf59e1b0ad5" />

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
|------:|------------|-------------|
| **Backend** | FastAPI | Hosts `/api/series`, `/api/forecast`, and `/api/overlay` endpoints |
| **Modeling Engine** | NumPy-based statistical DCA (decline-curve analysis) | Fits decline models and generates p10/p50/p90 forecasts |
| **Data Client** | HTTPX + in-memory TTL cache | Pulls data from ogPumper via API key-authenticated requests |
| **Frontend** | React + ECharts | Displays production overlays and forecast bands interactively |

---

## 🧩 API Endpoints

### `GET /api/series`
Fetch normalized production history.

**Query params**
```
from, thru, lease
```

**Returns**
```json
{
  "lease": "LEASE_ID",
  "actual": [
    { "date": "YYYY-MM-DD", "Oil": 0, "Gas": 0, "Water": 0 }
  ]
}
```

<details>
<summary><strong>Example</strong> (curl)</summary>

```bash
curl -G "http://127.0.0.1:8000/api/series" \
  --data-urlencode "lease=ACME-42" \
  --data-urlencode "from=2022-01-01" \
  --data-urlencode "thru=2024-12-31"
```
</details>

---

### `GET /api/forecast`
Run model fitting and forecast generation.

**Query params**
```
from, thru, lease, horizon, streams
```

**Returns**
```json
{
  "params": {
    "lease": "LEASE_ID",
    "from": "YYYY-MM-DD",
    "thru": "YYYY-MM-DD",
    "horizon": "P12M",
    "streams": ["Oil", "Gas", "Water"]
  },
  "forecast": {
    "Oil":   [{ "date": "YYYY-MM-DD", "p10": 0, "p50": 0, "p90": 0 }],
    "Gas":   [{ "date": "YYYY-MM-DD", "p10": 0, "p50": 0, "p90": 0 }],
    "Water": [{ "date": "YYYY-MM-DD", "p10": 0, "p50": 0, "p90": 0 }]
  },
  "anomalies": {
    "Oil":   [{ "date": "YYYY-MM-DD", "score": 0.0, "label": "low|high" }],
    "Gas":   [{ "date": "YYYY-MM-DD", "score": 0.0, "label": "low|high" }],
    "Water": [{ "date": "YYYY-MM-DD", "score": 0.0, "label": "low|high" }]
  },
  "metrics": {
    "train":   { "rmse_log": 0.0, "mape": 0.0 },
    "holdout": { "rmse_log": 0.0, "mape": 0.0 }
  }
}
```

<details>
<summary><strong>Example</strong> (curl)</summary>

```bash
curl -G "http://127.0.0.1:8000/api/forecast" \
  --data-urlencode "lease=ACME-42" \
  --data-urlencode "from=2022-01-01" \
  --data-urlencode "thru=2024-12-31" \
  --data-urlencode "horizon=P18M" \
  --data-urlencode "streams=Oil,Gas,Water"
```
</details>

---

### `GET /api/overlay`
Unified endpoint returning both actuals and forecasts for quick plotting.

**Query params**
```
from, thru, lease, horizon, streams
```

**Returns**
```json
{
  "params": { "...": "..." },
  "actual": {
    "Oil":   [{ "date": "YYYY-MM-DD", "value": 0 }],
    "Gas":   [{ "date": "YYYY-MM-DD", "value": 0 }],
    "Water": [{ "date": "YYYY-MM-DD", "value": 0 }]
  },
  "forecast": {
    "Oil":   [{ "date": "YYYY-MM-DD", "p10": 0, "p50": 0, "p90": 0 }],
    "Gas":   [{ "date": "YYYY-MM-DD", "p10": 0, "p50": 0, "p90": 0 }],
    "Water": [{ "date": "YYYY-MM-DD", "p10": 0, "p50": 0, "p90": 0 }]
  },
  "metrics": {
    "train":   { "rmse_log": 0.0, "mape": 0.0 },
    "holdout": { "rmse_log": 0.0, "mape": 0.0 }
  },
  "meta": {
    "yScale": "log",
    "api_version": "3",
    "units": { "Oil": "bbl", "Gas": "mcf", "Water": "bbl" },
    "note": "forecast bands are p10/p50/p90; metrics include train/holdout rmse_log,mape"
  }
}
```

<details>
<summary><strong>Example</strong> (curl)</summary>

```bash
curl -G "http://127.0.0.1:8000/api/overlay" \
  --data-urlencode "lease=ACME-42" \
  --data-urlencode "from=2022-01-01" \
  --data-urlencode "thru=2024-12-31" \
  --data-urlencode "horizon=P12M" \
  --data-urlencode "streams=Oil,Gas,Water"
```
</details>

---

## 💻 Frontend Features

- Live chart with Actual vs Forecast overlays (Oil, Gas, Water)
- Toggle log scale, forecast horizon, and stream visibility
- Lightweight, single-page React UI powered by ECharts  
  💡 **Tip:** right-click → **Save image as…** to export charts

---

## ⚙️ Local Development

### 1️⃣ Backend (FastAPI)
```bash
cd backend
cp .env.example .env    # Set your OGP_API_KEY inside .env
uvicorn main:app --reload
```

### 2️⃣ Frontend (React)
```bash
cd frontend
npm install
npm start
```

**Default URLs**
- Dashboard → `http://localhost:3000`
- API server → `http://127.0.0.1:8000`
