// src/api.ts
export type Num = number | null;

export type Point = { date: string; q: Num };
export type Series = Point[];
export type SeriesMap = Record<string, Series>;

/**
 * Forecast can come as:
 *  - simple array:   forecast["Oil"] = Point[]   (interpreted as p50/median)
 *  - bands object:   forecast["Oil"] = { p10: Point[], p50: Point[], p90: Point[] }
 * Also allow 'mean'/'median' just in case upstream naming varies.
 */
export type Bands = {
  p10?: Series;
  p50?: Series;
  p90?: Series;
  mean?: Series;
  median?: Series;
};
export type ForecastEntry = Series | Bands;
export type ForecastMap = Record<string, ForecastEntry>;

export interface AnomalyPoint { date: string; q: number; resid?: number }
export type AnomalyMap = Record<string, AnomalyPoint[]>;

export interface MetricsBlock {
  train?: { rmse_log?: number; mape?: number };
  holdout?: { rmse_log?: number; mape?: number };
  aic?: number;
}
export type MetricsMap = Record<string, MetricsBlock>;

export interface OverlayResponse {
  lease: string;
  actual: SeriesMap;
  forecast: ForecastMap;            // union type above
  anomalies?: AnomalyMap;           // optional
  metrics?: MetricsMap;             // optional
  meta?: {
    yScale?: 'log' | 'linear';
    source?: string;
    version?: string;
    api_version?: string;
    units?: Record<string, string>; // e.g., { Oil:"bbl", Gas:"mcf", Water:"bbl" }
    note?: string;                  // e.g., "forecast bands are p10/p50/p90; ..."
    counts?: {
      upstream_rows?: number;
      normalized_rows?: number;
      actual_non_null?: Record<string, number>;
    }
  };
}

export interface OverlayParams {
  from: string;     // ISO yyyy-mm-dd
  thru: string;     // ISO yyyy-mm-dd
  lease: string;    // "~ALL~" etc.
  horizon: number;  // days
  streams: string;  // "Oil,Gas,Water"
}

export async function fetchOverlay(
  params: OverlayParams,
  signal?: AbortSignal
): Promise<OverlayResponse> {
  const base = (window as any).__API_BASE__ || ''; // allow env proxy or same-origin
  const url = new URL('/api/overlay', window.location.origin + base);
  Object.entries(params).forEach(([k, v]) => url.searchParams.set(k, String(v)));

  const res = await fetch(url.toString(), { signal, headers: { 'Accept': 'application/json' } });
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(`Overlay API ${res.status}: ${text || res.statusText}`);
  }
  const json = (await res.json()) as OverlayResponse;

  // Light normalization to keep the UI resilient.
  json.actual    = json.actual    || {};
  json.forecast  = json.forecast  || {};
  json.anomalies = json.anomalies || {};
  json.metrics   = json.metrics   || {};
  json.meta      = json.meta      || {};
  return json;
}
