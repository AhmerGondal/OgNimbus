
from typing import List, Dict, Any, Optional

def _f(x) -> Optional[float]:
    try:
        if x is None or (isinstance(x, str) and x.strip() == ""):
            return None
        return float(x)
    except Exception:
        try:
            if isinstance(x, str):
                cleaned = x.replace(",", "").strip()
                return float(cleaned) if cleaned != "" else None
        except Exception:
            pass
        return None

def _choose_key(candidates, row) -> Optional[str]:
    for k in candidates:
        if k in row:
            return k
    return None

def normalize_series(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Convert ogPumper payload into normalized rows:
      {date, oil, gas, water, tbg, csg, oil_total?, gas_total?, water_total?}
    Robust field sniffing and daily-from-totals.
    """
    if not rows:
        return []

    first = next((r for r in rows if isinstance(r, dict) and r), {})

    date_key = _choose_key(
        ["GaugeDate", "gaugeDate", "Date", "date", "ProductionDate", "prod_date", "Production Day", "Prod Date", "Day"],
        first
    )
    tbg_key = _choose_key(["tbg", "TBG", "TubingPressure", "Tubing", "TubingPSI", "Tubing_PSI"], first)
    csg_key = _choose_key(["csg", "CSG", "CasingPressure", "Casing", "CasingPSI", "Casing_PSI"], first)

    oil_daily_key = _choose_key(
        ["Produced", "Oil", "OilDaily", "OilProduction", "OilProd", "DailyOil", "OilProduced", "BO", "OIL", "Oil_Bbls"],
        first
    )
    oil_total_key = _choose_key(
        ["ProducedOilTotal", "OilTotal", "OilCum", "OilCumulative", "CumulativeOil", "CumOil", "TotalOil"],
        first
    )

    gas_daily_key = _choose_key(
        ["Gas", "GasDaily", "GasProduction", "GasProd", "DailyGas", "ProducedGas", "MCF"],
        first
    )
    gas_total_key = _choose_key(
        ["GasTotal", "GasCum", "GasCumulative", "CumulativeGas", "CumGas", "TotalGas", "ProducedGasTotal"],
        first
    )

    water_total_key = _choose_key(
        ["ProducedWaterTotal", "WaterTotal", "WaterCum", "WaterCumulative", "CumulativeWater", "CumWater", "TotalWater", "ProducedWaterCumulative"],
        first
    )
    water_daily_key = _choose_key(
        ["Water", "WaterDaily", "ProducedWater", "WaterProd", "DailyWater", "ProducedWaterDaily"],
        first
    )

    def sort_key(r: Dict[str, Any]):
        if date_key and date_key in r and r[date_key] is not None:
            return str(r[date_key])
        return str(r.get("GaugeDate") or r.get("date") or "")

    rows_sorted = sorted(rows, key=sort_key)

    out: List[Dict[str, Any]] = []

    prev_oil_total = None
    prev_gas_total = None
    prev_water_total = None

    for r in rows_sorted:
        d = r.get(date_key) if date_key else (r.get("GaugeDate") or r.get("date"))

        # Oil
        oil = _f(r.get(oil_daily_key)) if oil_daily_key else None
        oil_total = _f(r.get(oil_total_key)) if oil_total_key else None
        if oil is None and oil_total is not None:
            if prev_oil_total is not None:
                oil = max(0.0, oil_total - prev_oil_total)
            prev_oil_total = oil_total if oil_total is not None else prev_oil_total
        if oil is not None:
            oil = max(0.0, oil)

        # Gas
        gas = _f(r.get(gas_daily_key)) if gas_daily_key else None
        gas_total = _f(r.get(gas_total_key)) if gas_total_key else None
        if gas is None and gas_total is not None:
            if prev_gas_total is not None:
                gas = max(0.0, gas_total - prev_gas_total)
            prev_gas_total = gas_total if gas_total is not None else prev_gas_total
        if gas is not None:
            gas = max(0.0, gas)

        # Water (prefer totals)
        water_total = _f(r.get(water_total_key)) if water_total_key else None
        water = None
        if water_total is not None:
            if prev_water_total is not None:
                water = max(0.0, water_total - prev_water_total)
            prev_water_total = water_total if water_total is not None else prev_water_total
        if water is None and water_daily_key:
            w = _f(r.get(water_daily_key))
            water = max(0.0, w) if w is not None else None

        tbg = _f(r.get(tbg_key)) if tbg_key else None
        csg = _f(r.get(csg_key)) if csg_key else None

        row_out = {"date": d, "oil": oil, "gas": gas, "water": water, "tbg": tbg, "csg": csg}
        if oil_total is not None: row_out["oil_total"] = oil_total
        if gas_total is not None: row_out["gas_total"] = gas_total
        if water_total is not None: row_out["water_total"] = water_total

        out.append(row_out)

    return out
