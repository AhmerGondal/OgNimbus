// src/App.tsx
import React, { useEffect, useMemo, useRef, useState } from 'react';
import ReactECharts from 'echarts-for-react';
import type {
  OverlayResponse,
  OverlayParams,
  SeriesMap,
  Point,
  ForecastEntry,
  Bands,
} from './api';
import { fetchOverlay } from './api';

// ---------- Constants & helpers ----------
const COMPANY = 'Peak10';
const STREAMS = ['Oil', 'Gas', 'Water'] as const;
type Stream = typeof STREAMS[number];

const COLORS: Record<Stream, string> = {
  Oil:   '#2563eb', // blue-600
  Gas:   '#ef4444', // red-500
  Water: '#10b981', // emerald-500
};

// New: external reference API for leases/tags
const LEASES_API = 'https://peak10.ogfieldticket.ogpumper.net/api/leases.php?onlylease=1';

type LeaseRef = { LeaseID: string; LeaseName: string };
type TagRef   = { TagID: number | string; TagDesc: string };
type LeaseTagResponse = {
  Leases?: LeaseRef[];
  Wells?: { LeaseID: string; WellID: string }[];
  Tags?: TagRef[];
};

const fmt  = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });
const pct  = new Intl.NumberFormat(undefined, { style: 'percent', maximumFractionDigits: 1 });
const iso  = (d: Date) => d.toISOString().slice(0, 10);

function parseISO(s: string) { return new Date(s + (s.length === 10 ? 'T00:00:00Z' : '')); }
function definedNum(n: number | null | undefined): n is number { return Number.isFinite(n as number); }
function toPair(p: Point) { return definedNum(p.q) ? [p.date, p.q as number] : null; }

function movingAverage(points: Point[], window = 7): [string, number][] {
  const arr = points
    .filter(p => definedNum(p.q))
    .map(p => ({ t: +parseISO(p.date), d: p.date, v: p.q as number }))
    .sort((a, b) => a.t - b.t);
  const out: [string, number][] = [];
  const q: number[] = [];
  for (let i = 0; i < arr.length; i++) {
    q.push(arr[i].v);
    if (q.length > window) q.shift();
    const avg = q.reduce((s, x) => s + x, 0) / q.length;
    out.push([arr[i].d, avg]);
  }
  return out;
}

// Tukey IQR outlier indices (returns set of dates for outliers)
function outlierDates(points: Point[]): Set<string> {
  const vals = points.filter(p => definedNum(p.q)).map(p => p.q as number).sort((a,b)=>a-b);
  if (vals.length < 12) return new Set();
  const q1 = vals[Math.floor(vals.length * 0.25)];
  const q3 = vals[Math.floor(vals.length * 0.75)];
  const iqr = q3 - q1;
  const lo = q1 - 1.5 * iqr;
  const hi = q3 + 1.5 * iqr;
  return new Set(points.filter(p => definedNum(p.q) && ((p.q as number) < lo || (p.q as number) > hi)).map(p => p.date));
}

function latest(points?: Point[]) {
  if (!points || !points.length) return undefined;
  return [...points].filter(p => definedNum(p.q)).sort((a,b)=> +parseISO(b.date)-+parseISO(a.date))[0];
}

function averageOfLast(points: Point[], days = 7) {
  const sorted = [...points].filter(p => definedNum(p.q)).sort((a,b)=> +parseISO(b.date)-+parseISO(a.date));
  const tail = sorted.slice(0, days).map(p => p.q as number);
  if (!tail.length) return null;
  return tail.reduce((s,x)=>s+x,0)/tail.length;
}

function sumOfLast(points: Point[], days = 7) {
  const sorted = [...points].filter(p => definedNum(p.q)).sort((a,b)=> +parseISO(b.date)-+parseISO(a.date));
  const tail = sorted.slice(0, days).map(p => p.q as number);
  if (!tail.length) return null;
  return tail.reduce((s,x)=>s+x,0);
}

function gatherDates(series: SeriesMap) {
  const set = new Set<string>();
  Object.values(series).forEach(arr => arr?.forEach?.(p => set.add(p.date)));
  return [...set].sort((a,b)=> +parseISO(a)-+parseISO(b));
}

function csvEscape(s: string) {
  return /[",\n]/.test(s) ? `"${s.replace(/"/g,'""')}"` : s;
}

function hexToRgba(hex: string, alpha = 1) {
  const h = hex.replace('#','');
  const bigint = parseInt(h, 16);
  const r = (bigint >> 16) & 255;
  const g = (bigint >> 8) & 255;
  const b = bigint & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function cumulative(series: Point[]): Point[] {
  let acc = 0;
  return [...series]
    .sort((a,b)=> +parseISO(a.date)-+parseISO(b.date))
    .map(p => {
      const v = definedNum(p.q) ? (p.q as number) : 0;
      acc += v;
      return { date: p.date, q: acc };
    });
}

/** Is Array<{date,p10|p50|p90,...}> form? */
function isQuantilePointArray(entry: any): boolean {
  if (!Array.isArray(entry) || entry.length === 0) return false;
  const x = entry[0];
  return x && typeof x === 'object' && 'date' in x && ('p50' in x || 'p10' in x || 'p90' in x || 'mean' in x || 'median' in x);
}

/** Robust date collector across actual + any forecast shape */
function gatherAllDates(actual: SeriesMap, forecast: any): string[] {
  const dates = new Set<string>();
  Object.values(actual || {}).forEach(arr => arr?.forEach?.((p: Point) => dates.add(p.date)));

  for (const s of STREAMS) {
    const f: any = forecast?.[s];
    if (!f) continue;
    if (Array.isArray(f)) {
      if (isQuantilePointArray(f)) {
        f.forEach((p: any) => dates.add(p.date));
      } else {
        (f as Point[]).forEach(p => dates.add(p.date));
      }
    } else if (typeof f === 'object') {
      (f.p10 || []).forEach((p: Point) => dates.add(p.date));
      (f.p50 || f.median || f.mean || []).forEach((p: Point) => dates.add(p.date));
      (f.p90 || []).forEach((p: Point) => dates.add(p.date));
    }
  }
  return [...dates].sort((a,b)=> +parseISO(a)-+parseISO(b));
}

/** CSV export that understands quantile-per-point arrays */
function toCSV(resp: OverlayResponse) {
  const allDates = new Set<string>();
  STREAMS.forEach(s => {
    (resp.actual[s] as Point[]|undefined)?.forEach(p => allDates.add(p.date));
    const f: any = (resp.forecast as any)?.[s];
    if (!f) return;
    if (Array.isArray(f)) {
      if (isQuantilePointArray(f)) {
        f.forEach((p: any) => allDates.add(p.date));
      } else {
        (f as Point[]).forEach(p => allDates.add(p.date));
      }
    } else if (typeof f === 'object') {
      (f.p10 || []).forEach((p: Point) => allDates.add(p.date));
      (f.p50 || f.median || f.mean || []).forEach((p: Point) => allDates.add(p.date));
      (f.p90 || []).forEach((p: Point) => allDates.add(p.date));
    }
  });

  const dates = [...allDates].sort((a,b)=> +parseISO(a)-+parseISO(b));
  const header = ['date', ...STREAMS.flatMap(s => [`${s} Actual`, `${s} Forecast(p50)`])];
  const rows = [header.join(',')];

  for (const d of dates) {
    const row: (string|number)[] = [d];
    for (const s of STREAMS) {
      const a = (resp.actual[s]||[]).find(p=>p.date===d)?.q ?? '';

      const fRaw: any = (resp.forecast as any)?.[s];
      let f: number | '' = '';
      if (Array.isArray(fRaw)) {
        if (isQuantilePointArray(fRaw)) {
          const hit = fRaw.find((p: any) => p.date === d);
          if (hit) f = (hit.p50 ?? hit.median ?? hit.mean ?? '') as number | '';
        } else {
          f = (fRaw as Point[]).find(p=>p.date===d)?.q ?? '';
        }
      } else if (fRaw && typeof fRaw === 'object') {
        const p50 = (fRaw.p50 || fRaw.median || fRaw.mean || []) as Point[];
        f = p50.find(p=>p.date===d)?.q ?? '';
      }

      row.push(a as any, f as any);
    }
    rows.push(row.map(x => typeof x === 'string' ? csvEscape(x) : x).join(','));
  }
  return rows.join('\n');
}

function datesIntersection(a: [string, number][], b: [string, number][]) {
  const mb = new Map(b.map(([d, v]) => [d, v]));
  const outA: [string, number][] = [];
  const outB: [string, number][] = [];
  for (const [d, va] of a) {
    if (mb.has(d)) {
      outA.push([d, va]);
      outB.push([d, mb.get(d)!]);
    }
  }
  return { a: outA, b: outB };
}

/** Extract forecast mid + optional p10/p90 bands for any entry shape. */
function extractForecast(entry?: ForecastEntry) {
  const empty: { mid: [string, number][], p10: [string, number][], p90: [string, number][], hasBand: boolean } =
    { mid: [], p10: [], p90: [], hasBand: false };
  if (!entry) return empty;

  // Case A: Array of Points [{date,q}]
  if (Array.isArray(entry) && !isQuantilePointArray(entry)) {
    return { ...empty, mid: (entry as Point[]).map(toPair).filter(Boolean) as [string, number][] };
  }

  // Case B: quantile-per-point array [{date,p10,p50,p90}]
  if (Array.isArray(entry) && isQuantilePointArray(entry)) {
    const arr = entry as any[];
    const mid = arr
      .map(p => (definedNum(p.p50 ?? p.median ?? p.mean) ? [p.date, Number(p.p50 ?? p.median ?? p.mean)] : null))
      .filter(Boolean) as [string, number][];
    const p10 = arr
      .map(p => (definedNum(p.p10) ? [p.date, Number(p.p10)] : null))
      .filter(Boolean) as [string, number][];
    const p90 = arr
      .map(p => (definedNum(p.p90) ? [p.date, Number(p.p90)] : null))
      .filter(Boolean) as [string, number][];
    return { mid, p10, p90, hasBand: p10.length > 0 && p90.length > 0 };
  }

  // Case C: bands-as-arrays { p10: Point[], p50: Point[], p90: Point[] }
  const obj = entry as Bands;
  const midSrc = obj.p50 || obj.median || obj.mean || [];
  const mid = (midSrc as Point[]).map(toPair).filter(Boolean) as [string, number][];
  const p10 = (obj.p10 || []).map(toPair).filter(Boolean) as [string, number][];
  const p90 = (obj.p90 || []).map(toPair).filter(Boolean) as [string, number][];
  return { mid, p10, p90, hasBand: p10.length > 0 && p90.length > 0 };
}

/** Format helper for units inside tooltips/cards */
function withUnits(val: number | null | undefined, unit?: string) {
  if (!definedNum(val as number)) return '—';
  return unit ? `${fmt.format(val as number)} ${unit}` : fmt.format(val as number);
}

// ---------- App ----------
export default function App() {
  // Defaults keep your previous behavior but are URL-overridable
  const url = new URL(window.location.href);
  // IMPORTANT: lease now stores LeaseID (or ~ALL~), not LeaseName
  const [from, setFrom]       = useState(url.searchParams.get('from') ?? '2025-09-10');
  const [thru, setThru]       = useState(url.searchParams.get('thru') ?? '2025-10-09');
  const [lease, setLease]     = useState(url.searchParams.get('lease') ?? '~ALL~'); // LeaseID | "~ALL~"
  const [horizon, setHorizon] = useState<number>(parseInt(url.searchParams.get('horizon') || '60', 10));
  const [streams, setStreams] = useState<Stream[]>(
    (url.searchParams.get('streams')?.split(',').filter(Boolean) as Stream[]) || ['Oil','Gas','Water']
  );
  const [logScale, setLogScale] = useState((url.searchParams.get('scale') ?? 'log') === 'log');
  const [dark, setDark] = useState(url.searchParams.get('theme') === 'dark');

  const [showMA, setShowMA] = useState(true);
  const [maWindow, setMaWindow] = useState(7);
  const [showOutliers, setShowOutliers] = useState(false);
  const [showBands, setShowBands] = useState(true);
  const [zeroAsNull, setZeroAsNull] = useState(true);
  const [cumulativeMode, setCumulativeMode] = useState<'off' | 'on'>('off');

  const [data, setData] = useState<OverlayResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [runAt, setRunAt] = useState<string | null>(null);

  // NEW: leases/tags options state
  const [leaseOptions, setLeaseOptions] = useState<LeaseRef[]>([]);
  const [tagOptions, setTagOptions]     = useState<TagRef[]>([]);
  const [ltLoading, setLtLoading]       = useState(false);
  const [ltError, setLtError]           = useState<string | null>(null);
  // store TagID list as strings
  const [selectedTags, setSelectedTags] = useState<string[]>(
    (url.searchParams.get('tags')?.split(',').filter(Boolean)) || []
  );

  const chartRef = useRef<ReactECharts>(null);
  const abortRef = useRef<AbortController | null>(null);

  // Persist to query string for shareable URLs (ogPumper-style deep links)
  useEffect(() => {
    const q = new URLSearchParams({
      from, thru, lease,
      horizon: String(horizon),
      streams: streams.join(','),
      scale: logScale ? 'log' : 'linear',
      theme: dark ? 'dark' : 'light',
      bands: String(showBands),
      zeroAsNull: String(zeroAsNull),
      cumulative: cumulativeMode,
      // NEW: persist tags (IDs)
      tags: selectedTags.join(','),
    });
    history.replaceState({}, '', `${location.pathname}?${q.toString()}`);
  }, [from, thru, lease, horizon, streams, logScale, dark, showBands, zeroAsNull, cumulativeMode, selectedTags]);

  // NEW: Fetch Lease + Tag options from external API
  useEffect(() => {
    let alive = true;
    const ctrl = new AbortController();
    setLtLoading(true); setLtError(null);

    fetch(LEASES_API, { signal: ctrl.signal })
      .then(async (r) => {
        if (!r.ok) throw new Error(`Options API ${r.status}`);
        const json: LeaseTagResponse = await r.json();
        if (!alive) return;

        // Leases: sort by display name; keep ID for data param
        const leases = (json.Leases || []).slice().sort((a,b)=>a.LeaseName.localeCompare(b.LeaseName));
        setLeaseOptions(leases);

        // Tags: display TagDesc; value is TagID (string). Dedup by TagID|TagDesc combo to be robust.
        const dedup = new Map<string, TagRef>();
        (json.Tags || []).forEach(t => {
          const key = `${String(t.TagID)}|${(t.TagDesc || '').trim()}`;
          if (!dedup.has(key) && t.TagDesc) dedup.set(key, { TagID: String(t.TagID), TagDesc: (t.TagDesc || '').trim() });
        });
        setTagOptions(Array.from(dedup.values()).sort((a,b)=>a.TagDesc.localeCompare(b.TagDesc)));
      })
      .catch((e: any) => {
        if (e?.name !== 'AbortError') setLtError(e?.message || 'Failed to load leases/tags');
      })
      .finally(() => setLtLoading(false));

    return () => { alive = false; ctrl.abort(); };
  }, []);

  async function load() {
    abortRef.current?.abort();
    abortRef.current = new AbortController();
    setLoading(true); setError(null);
    setLatencyMs(null); setRunAt(null);
    try {
      const t0 = performance.now();
      // NEW: include tags (IDs) in overlay params (comma-separated) + lease is LeaseID
      const params = {
        from, thru, lease, horizon, streams: streams.join(','),
        ...(selectedTags.length ? { tags: selectedTags.join(',') } : {}),
      } as OverlayParams & { tags?: string };

      const res = await fetchOverlay(
        params,
        abortRef.current.signal
      );
      const t1 = performance.now();
      setLatencyMs(Math.round(t1 - t0));
      setRunAt(new Date().toLocaleString());
      setData(res);
      // Respect API's default y-scale if provided and no manual toggle has occurred
      if (res?.meta?.yScale) setLogScale(res.meta.yScale === 'log');
    } catch (e: any) {
      if (e?.name !== 'AbortError') setError(e?.message || 'Failed to load overlay');
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => { load(); /* initial load */ }, []); // eslint-disable-line

  // -------- Derived & presentation helpers --------
  const unitsByStream = (data?.meta?.units || {}) as Record<string, string>;

  const preparedActual = useMemo(() => {
    if (!data) return {} as Record<Stream, Point[]>;
    const out = {} as Record<Stream, Point[]>;
    for (const s of STREAMS) {
      const arr = (data.actual[s] || []).map(p => {
        // Optional: treat q=0 as missing, useful for Water shut-ins
        if (zeroAsNull && p.q === 0) return { ...p, q: null };
        return p;
      });
      out[s] = cumulativeMode === 'on' ? cumulative(arr) : arr;
    }
    return out;
  }, [data, zeroAsNull, cumulativeMode]);

  // Maps for displaying names from IDs
  const leaseNameById = useMemo(() => {
    const m = new Map<string, string>();
    leaseOptions.forEach(l => m.set(l.LeaseID, l.LeaseName));
    return m;
  }, [leaseOptions]);

  const tagDescById = useMemo(() => {
    const m = new Map<string, string>();
    tagOptions.forEach(t => m.set(String(t.TagID), t.TagDesc));
    return m;
  }, [tagOptions]);

  // Metrics & headline cards
  const cards = useMemo(() => {
    const out: {
      stream: Stream;
      last?: number;
      lastDate?: string;
      avg7?: number;
      delta?: number;
      next7?: number; // forecast p50 sum next 7d
    }[] = [];
    if (!data) return out;

    for (const s of STREAMS) {
      const lastPt = latest(preparedActual[s]);
      const last = lastPt?.q as number | undefined;
      const lastDate = lastPt?.date;
      const avg7 = averageOfLast(preparedActual[s] || [], 7) ?? undefined;
      const delta = (definedNum(last) && definedNum(avg7)) ? ((last as number) - (avg7 as number)) / (avg7 as number) : undefined;

      // Forecast 7-day sum (p50/median if present)
      const fEntry = (data.forecast as any)?.[s] as ForecastEntry | undefined;
      let next7: number | undefined;
      if (fEntry) {
        // Build series of mid as Point-like
        let fMidPairs: [string, number][] = [];
        const { mid } = extractForecast(fEntry);
        fMidPairs = mid;

        if (fMidPairs?.length) {
          const startAfter = thru || iso(new Date());
          const filtered = fMidPairs
            .filter(([d]) => d >= startAfter)
            .slice(0, 7)
            .map(([,v]) => v || 0);
          if (filtered.length) next7 = filtered.reduce((a,b)=>a+(b||0),0);
        }
      }

      out.push({ stream: s, last, lastDate, avg7, delta, next7 });
    }
    return out;
  }, [data, preparedActual, thru]);

  function minForYAxis() {
    if (!data) return logScale ? 0.1 : 'dataMin';
    const values: number[] = [];
    for (const s of STREAMS) {
      (preparedActual[s] || []).forEach(p => definedNum(p.q) && values.push(p.q as number));
      const fEntry = (data.forecast as any)?.[s] as ForecastEntry | undefined;
      const { mid, p10, p90 } = extractForecast(fEntry);
      [...mid, ...p10, ...p90].forEach(([,v]) => definedNum(v) && values.push(v));
    }
    const min = Math.min(...values.filter(v => v > 0));
    if (!Number.isFinite(min)) return logScale ? 0.1 : 'dataMin';
    if (!logScale) return Math.max(0, Math.floor(min - 0.1 * Math.abs(min)));
    return Math.max(0.01, min * 0.8);
  }

  // Compute full date domain across actual + forecast (any shape)
  const domain = useMemo(() => {
    if (!data) return { min: from, max: thru };
    const all = gatherAllDates(preparedActual as any, data.forecast as any);
    return {
      min: all[0] || from,
      max: all[all.length - 1] || thru,
    };
  }, [data, preparedActual, from, thru]);

  // -------- ECharts option --------
  const option = useMemo(() => {
    const themeText = dark ? '#e5e7eb' : '#111827';
    const themeGrid = dark ? '#1f2937' : '#e5e7eb';
    const series: any[] = [];

    if (data) {
      // Determine forecast window for shading (earliest forecast date across shapes)
      const allF = gatherAllDates({} as any, data.forecast as any);
      const forecastStart = allF[0];
      const lastDate = domain.max;

      // Shaded forecast area (attached to a silent dummy series)
      if (forecastStart && lastDate) {
        series.push({
          name: 'Forecast Window',
          type: 'line',
          data: [],
          silent: true,
          markArea: {
            itemStyle: { color: dark ? 'rgba(99,102,241,0.12)' : 'rgba(99,102,241,0.10)' },
            data: [[{ xAxis: forecastStart }, { xAxis: lastDate }]],
          },
          tooltip: { show: false },
        });
      }

      // "Today" marker (visual anchor)
      const today = iso(new Date());
      series.push({
        name: 'Today',
        type: 'line',
        data: [],
        silent: true,
        markLine: {
          symbol: 'none',
          label: { show: true, formatter: 'Today', color: themeText, backgroundColor: 'transparent' },
          lineStyle: { type: 'dotted', color: dark ? '#9ca3af' : '#6b7280' },
          data: [{ xAxis: today }],
        },
        tooltip: { show: false },
      });

      // Build series per stream
      for (const s of STREAMS) {
        if (!streams.includes(s)) continue;

        const color = COLORS[s];
        const ptsA = (preparedActual[s] || []).map(toPair).filter(Boolean) as [string, number][];

        // Confidence bands (p10/p90) + forecast mid (p50)
        const fEntry = (data.forecast as any)?.[s] as ForecastEntry | undefined;
        const { mid: fMid, p10, p90, hasBand } = extractForecast(fEntry);

        // Actual scatter
        series.push({
          name: `${s} Actual`,
          type: 'scatter',
          symbolSize: 5,
          data: ptsA,
          itemStyle: { color },
          emphasis: { itemStyle: { borderColor: dark ? '#000' : '#000', borderWidth: 1 } },
          animation: false,
          z: 3,
        });

        // Optional moving average line
        if (showMA) {
          series.push({
            name: `${s} ${maWindow}D Avg`,
            type: 'line',
            showSymbol: false,
            smooth: true,
            lineStyle: { width: 2, opacity: 0.95 },
            itemStyle: { color },
            data: movingAverage(preparedActual[s] || [], maWindow),
            z: 2,
          });
        }

        // Confidence band filled area using stacked technique (p90 - p10)
        if (showBands && hasBand && p10.length && p90.length) {
          const { a: lo, b: hi } = datesIntersection(p10, p90);
          const diff = lo.map(([d, v], i) => [d, (hi[i][1] as number) - v]) as [string, number][];
          const bandStack = `${s}-band`;

          // base (p10) invisible
          series.push({
            name: `${s} p10`,
            type: 'line',
            showSymbol: false,
            lineStyle: { opacity: 0 },
            itemStyle: { color },
            data: lo,
            stack: bandStack,
            tooltip: { show: false },
            z: 1,
          });

          // diff (p90 - p10) as filled area
          const bandColor = hexToRgba(color, dark ? 0.18 : 0.16);
          series.push({
            name: `${s} p10–p90`,
            type: 'line',
            showSymbol: false,
            lineStyle: { opacity: 0 },
            areaStyle: { opacity: 1, color: bandColor },
            itemStyle: { color },
            data: diff,
            stack: bandStack,
            z: 1,
          });
        }

        // Forecast dashed line (p50 or simple forecast)
        if (fMid.length) {
          series.push({
            name: `${s} Forecast (p50)`,
            type: 'line',
            showSymbol: false,
            data: fMid,
            lineStyle: { type: 'dashed', width: 2 },
            itemStyle: { color },
            z: 2,
          });
        }

        // Outliers (local Tukey IQR) & API anomalies (pin)
        if (showOutliers) {
          const outs = outlierDates(preparedActual[s] || []);
          if (outs.size) {
            const outPts = (preparedActual[s] || [])
              .filter(p => outs.has(p.date) && definedNum(p.q))
              .map(p => [p.date, p.q as number]);
            series.push({
              name: `${s} Outliers`,
              type: 'scatter',
              symbol: 'triangle',
              symbolSize: 9,
              data: outPts,
              itemStyle: { color: dark ? '#fbbf24' : '#b45309' },
              z: 4,
            });
          }
        }

        const apiAnoms = (data.anomalies || {})[s] || [];
        if (apiAnoms.length) {
          const anPts = apiAnoms
            .filter(a => definedNum(a.q))
            .map(a => [a.date, a.q as number, (a as any).resid] as [string, number, number | undefined]);
          series.push({
            name: `${s} Anomalies`,
            type: 'scatter',
            symbol: 'pin',
            symbolSize: (val: any[]) => {
              const resid = Math.abs(val?.[2] ?? 0);
              return Math.max(10, Math.min(20, 10 + resid * 10));
            },
            data: anPts,
            itemStyle: { color: dark ? '#f87171' : '#dc2626' },
            z: 5,
          });
        }
      }
    }

    return {
      backgroundColor: dark ? '#0b1220' : '#ffffff',
      textStyle: { color: dark ? '#e5e7eb' : '#111827' },
      grid: { left: 64, right: 24, top: 64, bottom: 64, containLabel: true },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'cross' },
        backgroundColor: dark ? 'rgba(17,24,39,0.92)' : 'rgba(255,255,255,0.96)',
        textStyle: { color: dark ? '#e5e7eb' : '#111827' },
        confine: true,
        formatter: (params: any[]) => {
          if (!params?.length) return '';
          const d = params[0].axisValueLabel;
          const lines = [`<div style="font-weight:700;margin-bottom:4px">${d}</div>`];
          for (const p of params) {
            // Try to append units by stream name from legend item
            const stream = STREAMS.find(s => p.seriesName?.startsWith(s));
            const unit = stream ? (unitsByStream[stream] || '') : '';
            const bullet = `<span style="display:inline-block;margin-right:6px;border-radius:50%;width:8px;height:8px;background:${p.color}"></span>`;
            const val = p.data?.[1] ?? p.value ?? null;
            lines.push(`${bullet}${p.seriesName}: <b>${withUnits(Number(val), unit)}</b>`);
          }
          return lines.join('<br/>');
        },
      },
      legend: {
        top: 8,
        type: 'scroll',
        textStyle: { color: dark ? '#e5e7eb' : '#111827' },
        pageIconColor: dark ? '#e5e7eb' : '#111827',
        data: undefined, // auto from series names
      },
      xAxis: {
        type: 'time',
        min: from || domain.min,
        max: domain.max,
        axisLine: { lineStyle: { color: dark ? '#1f2937' : '#e5e7eb' } },
        axisLabel: { color: dark ? '#e5e7eb' : '#111827' },
        splitLine: { lineStyle: { color: dark ? '#1f2937' : '#e5e7eb', opacity: 0.3 } },
      },
      yAxis: {
        type: logScale ? 'log' : 'value',
        min: minForYAxis(),
        minorTick: { show: logScale },
        minorSplitLine: { show: logScale },
        axisLabel: {
          color: dark ? '#e5e7eb' : '#111827',
          formatter: (v: any) => (v >= 1000 ? `${fmt.format(v)}` : fmt.format(v)),
        },
        splitLine: { lineStyle: { color: dark ? '#1f2937' : '#e5e7eb', opacity: 0.3 } },
      },
      dataZoom: [
        { type: 'inside', throttle: 50, start: 0, end: 100 },
        { type: 'slider', height: 22, bottom: 24, start: 0, end: 100 },
      ],
      series,
      animation: false,
    };
  }, [data, logScale, streams, showMA, maWindow, showOutliers, showBands, dark, preparedActual, from, domain, unitsByStream]);

  // -------- Actions --------
  function handleExportPNG() {
    const inst = chartRef.current?.getEchartsInstance?.();
    if (!inst) return;
    const url = inst.getDataURL({
      type: 'png',
      pixelRatio: 3,
      backgroundColor: dark ? '#0b1220' : '#ffffff',
    });
    const a = document.createElement('a');
    a.href = url;
    a.download = `${COMPANY.toLowerCase()}_production_${lease}_${iso(new Date())}.png`;
    a.click();
  }

  function handleExportCSV() {
    if (!data) return;
    const blob = new Blob([toCSV(data)], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${COMPANY.toLowerCase()}_production_${lease}_${iso(new Date())}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function handleExportJSON() {
    if (!data) return;
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${COMPANY.toLowerCase()}_production_${lease}_${iso(new Date())}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function toggleStream(s: Stream) {
    setStreams(prev => prev.includes(s) ? prev.filter(x => x !== s) : [...prev, s]);
  }

  function resetZoom() {
    const inst = chartRef.current?.getEchartsInstance?.();
    inst?.dispatchAction({ type: 'dataZoom', start: 0, end: 100 });
  }

  async function copyLink() {
    try {
      await navigator.clipboard.writeText(window.location.href);
    } catch { /* ignore */ }
  }

  function onTagsChange(e: React.ChangeEvent<HTMLSelectElement>) {
    const values = Array.from(e.target.selectedOptions).map(o => o.value).filter(Boolean);
    setSelectedTags(values);
  }

  // Subtitle shows LeaseName for display, but uses LeaseID for data
  const subtitle = `Lease: ${lease === '~ALL~' ? '~ALL~' : (leaseNameById.get(lease) || lease)}${
    selectedTags.length ? ` • Tags: ${
      selectedTags.map(id => tagDescById.get(id) || id).join(', ')
    }` : ''
  }`;

  // ---------- UI ----------
  return (
    <div className="app-root" data-theme={dark ? 'dark' : 'light'}>
      {/* In-component theme (no external CSS needed) */}
      <style>{`
        :root {
          --bg: #ffffff; --panel: #f8fafc; --text: #111827; --muted: #6b7280;
          --ring: #3b82f6; --border: #e5e7eb; --chip: #eef2ff;
          --brand: #111827;
        }
        [data-theme="dark"] {
          --bg: #0b1220; --panel: #0f172a; --text: #e5e7eb; --muted: #9ca3af;
          --ring: #60a5fa; --border: #1f2937; --chip: #111827;
          --brand: #e5e7eb;
        }
        .app-root { font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, 'Helvetica Neue', Arial, 'Noto Sans', 'Apple Color Emoji', 'Segoe UI Emoji'; background: var(--bg); color: var(--text); min-height: 100vh; }
        .topbar { display:flex; align-items:center; justify-content:space-between; padding:12px 16px; border-bottom:1px solid var(--border); position: sticky; top:0; background: var(--bg); z-index: 40;}
        .brand { display:flex; align-items:center; gap:10px; }
        .logo { width:20px; height:20px; border-radius:5px; background: linear-gradient(135deg, #2563eb 0%, #10b981 100%); box-shadow: 0 0 0 2px rgba(37,99,235,0.15);}
        .title { font-weight: 800; letter-spacing:.2px; font-size: 14px; color: var(--brand); }
        .subtitle { color: var(--muted); font-size: 12px; }
        .layout { display:grid; grid-template-columns: 340px 1fr; gap: 0; }
        @media (max-width: 980px){ .layout { grid-template-columns: 1fr; } }
        .panel { background: var(--panel); border-right: 1px solid var(--border); padding: 12px; }
        .panel h3 { margin: 8px 0 6px; font-size: 12px; text-transform: uppercase; color: var(--muted); letter-spacing:.08em; }
        .row { display:flex; gap:8px; align-items:center; margin: 8px 0; flex-wrap: wrap; }
        .row label { font-size: 12px; color: var(--muted); }
        .row input[type="date"], .row input[type="number"], .row select {
          background: var(--bg); border:1px solid var(--border); color: var(--text); border-radius:8px; padding:6px 8px;
        }
        /* NEW: make multi-select tags tall enough */
        .row select[multiple] { min-height: 96px; }
        .chips { display:flex; gap:8px; flex-wrap:wrap; }
        .chip { border:1px solid var(--border); background: var(--chip); padding:6px 10px; border-radius:999px; cursor:pointer; font-weight:600; font-size:12px; }
        .chip.on { outline: 2px solid var(--ring); }
        .actions { display:flex; gap:8px; flex-wrap:wrap; }
        .btn { background: var(--bg); border:1px solid var(--border); border-radius:8px; padding:8px 12px; cursor:pointer; }
        .btn.primary { background:#3b82f6; border-color:#2563eb; color:white; }
        .btn.ghost { background: transparent; border-style: dashed; }
        .btn:disabled { opacity:.6; cursor:default; }
        .content { padding: 8px 12px; }
        .cards { display:grid; grid-template-columns: repeat(3, minmax(220px, 1fr)); gap: 8px; margin: 8px 0 12px; }
        @media (max-width: 980px){ .cards{ grid-template-columns: 1fr; } }
        .card { background: var(--panel); border:1px solid var(--border); border-radius: 12px; padding: 12px; }
        .card h4 { margin: 0 0 4px; font-size: 12px; text-transform: uppercase; letter-spacing:.08em; color: var(--muted); }
        .card .val { font-weight: 700; font-size: 18px; }
        .card .sub { color: var(--muted); font-size: 12px; }
        .footnote { color: var(--muted); font-size: 12px; margin-top: 6px; }
        .err { color: #ef4444; }
        .skeleton { height: 520px; border:1px dashed var(--border); border-radius: 10px; display:flex; align-items:center; justify-content:center; color: var(--muted); }
        details.metrics { margin-top: 8px; background: var(--panel); border:1px solid var(--border); border-radius: 12px; padding: 8px 10px; }
        details.metrics summary { cursor: pointer; font-weight: 600; }
        table.kpi { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 12px; }
        table.kpi th, table.kpi td { border-bottom: 1px solid var(--border); padding: 6px 8px; text-align: left; }
        .badge { display:inline-flex; align-items:center; gap:6px; padding:4px 8px; border-radius:999px; border:1px solid var(--border); background: var(--bg); font-size: 12px; }
        .footer { display:flex; align-items:center; justify-content:space-between; margin-top: 6px; color: var(--muted); font-size: 12px; }
      `}</style>

      <div className="topbar" role="banner">
        <div className="brand">
          <div className="logo" aria-hidden="true" />
          <div>
            <div className="title">{COMPANY} • Production Forecasts</div>
            <div className="subtitle">{subtitle}</div>
          </div>
        </div>
        <div className="actions" role="toolbar" aria-label="Top actions">
          <button className="btn" onClick={()=>setDark(d=>!d)} aria-label="Toggle theme">
            {dark ? 'Light' : 'Dark'} mode
          </button>
          <button className="btn" onClick={resetZoom} aria-label="Reset zoom">Reset zoom</button>
          <button className="btn" onClick={copyLink} aria-label="Copy shareable link">Copy link</button>
          <button className="btn" onClick={handleExportCSV} disabled={!data} aria-label="Export CSV">Export CSV</button>
          <button className="btn" onClick={handleExportPNG} disabled={!data} aria-label="Export PNG">Export PNG</button>
          <button className="btn" onClick={handleExportJSON} disabled={!data} aria-label="Export JSON">Export JSON</button>
        </div>
      </div>

      <div className="layout">
        {/* Control Panel */}
        <aside className="panel">
          <h3>Time</h3>
          <div className="row">
            <label>From</label>
            <input type="date" value={from} onChange={e=>setFrom(e.target.value)} />
          </div>
          <div className="row">
            <label>Thru</label>
            <input type="date" value={thru} onChange={e=>setThru(e.target.value)} />
          </div>
          <div className="row">
            <label>Horizon (days)</label>
            <input
              type="number" min={7} max={730} step={1} value={horizon}
              onChange={e=>setHorizon(parseInt(e.target.value||'0',10))}
              style={{width:100}}
            />
          </div>
          <div className="row actions">
            <button className="btn primary" onClick={load} disabled={loading}>Run</button>
            <button className="btn" onClick={()=>{
              // quick presets: last 90d ending at thru
              const end = thru || iso(new Date());
              const d = new Date(end + 'T00:00:00Z'); d.setUTCDate(d.getUTCDate() - 89);
              setFrom(iso(d));
            }}>Last 90d</button>
            <button className="btn" onClick={()=>{
              const end = iso(new Date());
              const d = new Date(end + 'T00:00:00Z'); d.setUTCDate(d.getUTCDate() - 364);
              setThru(end); setFrom(iso(d));
            }}>Last 1y</button>
            <button className="btn ghost" onClick={()=>{
              // Fit chart domain to available actual + forecast
              if (!data) return;
              const dates = gatherAllDates(preparedActual as any, data.forecast as any);
              if (!dates.length) return;
              setFrom(dates[0]);
              setThru(dates[Math.max(0, dates.length-1)]);
            }}>Fit to data</button>
          </div>

          <h3>Lease & Streams</h3>
          {/* UPDATED: Lease dropdown ONLY (display LeaseName, send LeaseID) */}
          <div className="row">
            <label>Lease</label>
            <select
              aria-label="Lease (display by name, value is ID)"
              value={lease}
              onChange={e => setLease(e.target.value)}
            >
              <option value="~ALL~">~ALL~</option>
              {leaseOptions.map(l => (
                <option key={l.LeaseID} value={l.LeaseID}>{l.LeaseName}</option>
              ))}
            </select>
            {ltLoading && <span className="subtitle">Loading…</span>}
            {ltError && <span className="err" title={ltError}>Lease/Tag list error</span>}
          </div>

          {/* UPDATED: Tags multi-select dropdown (display TagDesc, send TagID) */}
          <div className="row" style={{ alignItems: 'flex-start' }}>
            <label style={{ marginTop: 4 }}>Tags</label>
            <select
              multiple
              aria-label="Tags (display by description, values are IDs)"
              value={selectedTags}
              onChange={onTagsChange}
            >
              {tagOptions.map(tag => (
                <option key={`${tag.TagID}|${tag.TagDesc}`} value={String(tag.TagID)}>{tag.TagDesc}</option>
              ))}
            </select>
            <button className="btn" onClick={() => setSelectedTags([])}>Clear</button>
          </div>

          <div className="chips" role="group" aria-label="Stream visibility">
            {STREAMS.map(s => (
              <button key={s} className={`chip ${streams.includes(s) ? 'on' : ''}`}
                      onClick={() => toggleStream(s)}
                      aria-pressed={streams.includes(s)}
                      aria-label={`Toggle ${s}`}>
                <span style={{ display:'inline-block', width:8, height:8, borderRadius:99, background: COLORS[s], marginRight:6 }} />
                {s}
              </button>
            ))}
          </div>

          <h3>Chart Options</h3>
          <div className="row">
            <label><input type="checkbox" checked={logScale} onChange={()=>setLogScale(v=>!v)} /> Log scale</label>
          </div>
          <div className="row">
            <label><input type="checkbox" checked={showMA} onChange={()=>setShowMA(v=>!v)} /> {maWindow}-day average</label>
            <input type="number" min={2} max={60} value={maWindow}
                   onChange={e=>setMaWindow(Math.max(2, Math.min(60, parseInt(e.target.value||'7',10))))}
                   style={{width:70}} />
          </div>
          <div className="row">
            <label><input type="checkbox" checked={showOutliers} onChange={()=>setShowOutliers(v=>!v)} /> Highlight outliers</label>
          </div>
          <div className="row">
            <label><input type="checkbox" checked={showBands} onChange={()=>setShowBands(v=>!v)} /> Show forecast p10–p90 band</label>
          </div>
          <div className="row">
            <label><input type="checkbox" checked={zeroAsNull} onChange={()=>setZeroAsNull(v=>!v)} /> Treat zeros as missing</label>
          </div>
          <div className="row">
            <label>Aggregation</label>
            <select value={cumulativeMode} onChange={e=>setCumulativeMode(e.target.value as any)}>
              <option value="off">Daily</option>
              <option value="on">Cumulative</option>
            </select>
          </div>

          {/* Data quality summary */}
          {data?.meta?.counts && (
            <>
              <h3>Data Quality</h3>
              <div className="row" style={{gap:6, flexWrap:'wrap'}}>
                <span className="badge" title="Rows arriving from upstream before normalization">
                  <strong>{data.meta.counts.upstream_rows ?? '—'}</strong> upstream rows
                </span>
                <span className="badge" title="Rows used after normalization">
                  <strong>{data.meta.counts.normalized_rows ?? '—'}</strong> normalized
                </span>
                {STREAMS.map(s => (
                  <span key={s} className="badge" title={`${s} actual non-null values`}>
                    <span style={{ display:'inline-block', width:8, height:8, borderRadius:99, background: COLORS[s] }} />
                    <strong>{data.meta?.counts?.actual_non_null?.[s] ?? '—'}</strong> {s} points
                  </span>
                ))}
              </div>
            </>
          )}
        </aside>

        {/* Main */}
        <main className="content">
          {/* Summary cards */}
          <div className="cards" aria-live="polite">
            {STREAMS.map((s, i) => {
              const card = cards.find(c => c.stream === s);
              const deltaColor = (card?.delta ?? 0) >= 0
                ? (dark ? '#34d399' : '#059669')
                : (dark ? '#f87171' : '#b91c1c');
              const unit = unitsByStream[s] || '';
              return (
                <div key={i} className="card">
                  <h4>{s}</h4>
                  <div className="val">
                    {card?.last != null ? withUnits(card.last, unit) : '—'}
                    {card?.lastDate ? <span className="sub"> &nbsp;• {card.lastDate}</span> : null}
                  </div>
                  <div className="sub">
                    7-day avg {card?.avg7 != null ? withUnits(card.avg7, unit) : '—'} ·{' '}
                    {card?.delta != null ? <span style={{ color: deltaColor }}>{pct.format(card.delta)}</span> : '—'}
                    {card?.next7 != null ? <> · next 7d p50 {withUnits(card.next7, unit)}</> : null}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Chart / states */}
          {error && <div className="err">Error: {error}</div>}
          {loading && <div className="skeleton" role="status" aria-live="polite">Loading…</div>}
          {!loading && data && (
            <ReactECharts
              ref={chartRef as any}
              style={{ height: 560, width: '100%', border: `1px solid var(--border)`, borderRadius: 10 }}
              option={option}
              notMerge={true}
              lazyUpdate={true}
            />
          )}
          <div className="footnote">
            Tip: use mouse wheel or pinch to zoom, drag the bottom slider for a quick brush, click legend to toggle series.
          </div>

          {/* Metrics drawer */}
          {(data?.metrics && Object.keys(data.metrics).length > 0) && (
            <details className="metrics">
              <summary>Model metrics & notes</summary>
              <table className="kpi" role="table" aria-label="Model metrics">
                <thead>
                  <tr>
                    <th>Stream</th>
                    <th>Train RMSE(log)</th>
                    <th>Train MAPE</th>
                    <th>Holdout RMSE(log)</th>
                    <th>Holdout MAPE</th>
                    <th>AIC</th>
                  </tr>
                </thead>
                <tbody>
                  {STREAMS.map(s => {
                    const m = (data.metrics || {})[s] || {};
                    return (
                      <tr key={s}>
                        <td><strong>{s}</strong></td>
                        <td>{definedNum(m?.train?.rmse_log) ? fmt.format(m!.train!.rmse_log!) : '—'}</td>
                        <td>{definedNum(m?.train?.mape) ? pct.format(m!.train!.mape!) : '—'}</td>
                        <td>{definedNum(m?.holdout?.rmse_log) ? fmt.format(m!.holdout!.rmse_log!) : '—'}</td>
                        <td>{definedNum(m?.holdout?.mape) ? pct.format(m!.holdout!.mape!) : '—'}</td>
                        <td>{definedNum(m?.aic) ? fmt.format(m!.aic!) : '—'}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              {data?.meta?.note && <div className="footnote" style={{ marginTop: 8 }}>{data.meta.note}</div>}
              {(data?.meta?.source || data?.meta?.api_version) && (
                <div className="footnote">
                  Source: {data.meta.source || COMPANY} · API {data.meta.api_version || data.meta.version || '—'}
                </div>
              )}
            </details>
          )}

          <div className="footer">
            <div>© {new Date().getFullYear()} {COMPANY}</div>
            <div>
              {latencyMs != null && <span className="footnote">API {latencyMs} ms</span>}
              {runAt && <span className="footnote"> &nbsp;· Ran at {runAt}</span>}
            </div>
          </div>
        </main>
      </div>
    </div>
  );
}
