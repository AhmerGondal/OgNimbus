# Backend (FastAPI)

This service proxies ogPumper, normalizes daily series, and computes decline-curve forecasts.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
cp .env.example .env  # set OGP_API_KEY
uvicorn app.main:app --reload --port 8000
```

### Environment
- `OGP_BASE_URL` e.g. `https://peak10.ogpumper.net`
- `OGP_API_KEY` the `Authorization: ApiKey <hex>` secret (per tenant). Rotate if you shared it.
- `OGP_ENDPOINT` defaults to `service_testprod.php`

### Endpoints
- `GET /health`
- `GET /api/series?from=YYYY-MM-DD&thru=YYYY-MM-DD&lease=~ALL~` → normalized actuals
- `GET /api/forecast?from=YYYY-MM-DD&thru=YYYY-MM-DD&lease=<id or ~ALL~>&horizon=365&streams=Oil,Gas,Water`
- `GET /api/overlay?...` → actual + forecast in one payload

### Notes
- Water daily is derived from `WaterTotal` delta day-over-day; negatives (hauls) floored to 0.
- Negative oil/gas values are clipped to 0 for fitting.
- Robust DCA fit (hyperbolic/exponential/harmonic) with AIC selection and Huber loss on log-rate.
