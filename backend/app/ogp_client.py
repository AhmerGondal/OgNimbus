import os
import time
import httpx
from typing import Any, Dict, List, Tuple
from urllib.parse import urlencode

BASE_URL = os.getenv("OGP_BASE_URL", "https://peak10.ogpumper.net")
ENDPOINT = os.getenv("OGP_ENDPOINT", "service_testprod.php")
API_KEY  = os.getenv("OGP_API_KEY", "")

# In-memory TTL cache (key -> (expires_at, data))
_CACHE: Dict[Tuple[str, str, str], Tuple[float, List[Dict[str, Any]]]] = {}
_TTL = 60.0  # seconds

async def fetch_daily(from_date: str, thru_date: str, lease: str = "~ALL~") -> List[Dict[str, Any]]:
    if not API_KEY or API_KEY == "REPLACE_WITH_TENANT_HEX_KEY":
        raise RuntimeError("OGP_API_KEY not set. Copy .env.example to .env and set your key.")

    key = (from_date, thru_date, lease)
    now = time.time()
    if key in _CACHE:
        exp, data = _CACHE[key]
        if now < exp:
            return data

    params = {
        "Rpt":  "CD",
        "QD":   "30",
        "LeaseID": lease,
        "From": from_date,
        "Thru": thru_date,
        "Tag":  "All",
    }
    url = f"{BASE_URL.rstrip('/')}/{ENDPOINT}?{urlencode(params)}"
    headers = {"Authorization": f"ApiKey {API_KEY}", "Accept": "application/json"}

    async with httpx.AsyncClient(timeout=60, http2=True) as client:
        r = await client.get(url, headers=headers)
        try:
            r.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise RuntimeError(f"OGP upstream {r.status_code}: {r.text}") from e

        data = r.json()
        if not isinstance(data, list):
            raise RuntimeError(f"OGP returned non-list payload: {str(data)[:240]}")

        _CACHE[key] = (now + _TTL, data)
        return data
