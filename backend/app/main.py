from fastapi import FastAPI, Query, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional, Tuple
import os
from dotenv import load_dotenv

# Load .env from backend dir explicitly
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

from .ogp_client import fetch_daily
from .series import normalize_series
from .dca import fit_streams_and_forecast

app = FastAPI(title="OGP Forecast API", version="3.4.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SeriesResponse(BaseModel):
    lease: str
    actual: List[Dict[str, Any]]

class StreamScore(BaseModel):
    rmse_log: Optional[float] = None
    mape: Optional[float] = None

class MetricsBundle(BaseModel):
    train: StreamScore
    holdout: StreamScore
    aic: Optional[float] = None

class ForecastResponse(BaseModel):
    lease: str
    params: Dict[str, Dict[str, Any]]
    forecast: Dict[str, List[Dict[str, Any]]]
    anomalies: Optional[Dict[str, List[Dict[str, Any]]]] = None
    metrics: Optional[Dict[str, MetricsBundle]] = None
    meta: Optional[Dict[str, Any]] = None

class OverlayResponse(BaseModel):
    lease: str
    actual: Dict[str, List[Dict[str, Any]]]
    forecast: Dict[str, List[Dict[str, Any]]]
    anomalies: Optional[Dict[str, List[Dict[str, Any]]]] = None
    params: Optional[Dict[str, Dict[str, Any]]] = None
    metrics: Optional[Dict[str, MetricsBundle]] = None
    meta: Dict[str, Any]

def _fit_wrapper(actual_list: List[Dict[str, Any]], streams_list: List[str], horizon: int) -> Tuple[Dict, Dict, Dict, Dict]:
    result = fit_streams_and_forecast(actual_list, streams_list, horizon_days=horizon)
    if not isinstance(result, tuple):
        raise RuntimeError("fit_streams_and_forecast returned non-tuple result")
    if len(result) == 4:
        return result
    if len(result) == 2:
        params, forecast = result
        return params, forecast, {}, {}
    raise RuntimeError(f"fit_streams_and_forecast returned {len(result)} values; expected 2 or 4")

@app.get("/health")
def health():
    return {"ok": True, "version": "3.4.0"}

@app.get("/api/series", response_model=SeriesResponse)
async def get_series(from_: str = Query(..., alias="from"),
                     thru: str = Query(..., alias="thru"),
                     lease: str = Query("~ALL~"),
                     response: Response = None):
    try:
        raw = await fetch_daily(from_, thru, lease)
        if not isinstance(raw, list):
            raise RuntimeError("Upstream returned non-list payload for series")
        normalized = normalize_series(raw)
        if response is not None:
            response.headers["Cache-Control"] = "public, max-age=60"
        return {"lease": lease, "actual": normalized}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/forecast", response_model=ForecastResponse)
async def get_forecast(from_: str = Query(..., alias="from"),
                       thru: str = Query(..., alias="thru"),
                       lease: str = Query("~ALL~"),
                       horizon: int = 60,
                       streams: str = "Oil,Gas,Water",
                       response: Response = None,
                       debug: int = 0):
    try:
        raw = await fetch_daily(from_, thru, lease)
        if not isinstance(raw, list):
            raise RuntimeError("Upstream returned non-list payload for forecast")
        actual = normalize_series(raw)
        streams_list = [s.strip() for s in streams.split(",") if s.strip()]
        params, forecast, anomalies, metrics = _fit_wrapper(actual, streams_list, horizon)
        if response is not None:
            response.headers["Cache-Control"] = "public, max-age=60"
        meta: Dict[str, Any] = {
            "api_version": "3.4.0",
            "yScale": "log",
            "calibration_targets": {"coverage80": [0.78, 0.82]},
            "guardrails": {"anchor_tolerance": 0.5, "D_bounds": [0.0, 1.0], "qi_to_mean_bound": 2.0},
            "notes": "Holt ETS (log) trend fallback; day-of-week residual bootstraps; Water occurrence uses recency+weekday with misclassification fix.",
        }
        if debug:
            meta["debug"] = {"upstream_rows": len(raw), "first_keys": list(raw[0].keys()) if raw else []}
        return {"lease": lease, "params": params, "forecast": forecast, "anomalies": anomalies, "metrics": metrics, "meta": meta}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/overlay", response_model=OverlayResponse)
async def get_overlay(from_: str = Query(..., alias="from"),
                      thru: str = Query(..., alias="thru"),
                      lease: str = Query("~ALL~"),
                      horizon: int = 60,
                      streams: str = "Oil,Gas,Water",
                      response: Response = None,
                      debug: int = 0):
    try:
        raw = await fetch_daily(from_, thru, lease)
        if not isinstance(raw, list):
            raise RuntimeError("Upstream returned non-list payload for overlay")
        actual_list = normalize_series(raw)
        actual_by_stream: Dict[str, List[Dict[str, Any]]] = {"Oil": [], "Gas": [], "Water": []}
        for row in actual_list:
            d = row.get("date")
            if row.get("oil")   is not None: actual_by_stream["Oil"].append({"date": d, "q": row["oil"]})
            if row.get("gas")   is not None: actual_by_stream["Gas"].append({"date": d, "q": row["gas"]})
            if row.get("water") is not None: actual_by_stream["Water"].append({"date": d, "q": row["water"]})
        streams_list = [s.strip() for s in streams.split(",") if s.strip()]
        params, forecast, anomalies, metrics = _fit_wrapper(actual_list, streams_list, horizon)
        if response is not None:
            response.headers["Cache-Control"] = "public, max-age=60"
        meta: Dict[str, Any] = {
            "api_version": "3.4.0",
            "yScale": "log",
            "units": {"Oil": "bbl", "Gas": "mcf", "Water": "bbl"},
            "calibration_targets": {"coverage80": [0.78, 0.82]},
            "note": "Bands are p10/p50/p90; continuity anchoring at t0; ETS Holt trend fallback protects against flat/overgrowth.",
        }
        if debug: meta["debug"] = {"first_keys": list(raw[0].keys()) if raw else []}
        return {"lease": lease,
                "actual": {k: v for k, v in actual_by_stream.items() if k in streams_list},
                "forecast": {k: v for k, v in forecast.items() if k in streams_list},
                "anomalies": {k: v for k, v in anomalies.items() if k in streams_list},
                "params": {k: v for k, v in params.items() if k in streams_list},
                "metrics": {k: v for k, v in metrics.items() if k in streams_list},
                "meta": meta}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/_debug/upstream")
async def debug_upstream(from_: str = Query(..., alias="from"),
                         thru: str = Query(..., alias="thru"),
                         lease: str = Query("~ALL~")):
    raw = await fetch_daily(from_, thru, lease)
    return {"count": len(raw) if isinstance(raw, list) else -1,
            "first_keys": list(raw[0].keys())[:64] if isinstance(raw, list) and raw else [],
            "sample": raw[:3] if isinstance(raw, list) else raw}
