from typing import List, Dict, Any, Tuple, Optional, Union
import numpy as np
from datetime import date

# ============================================================
# Pro Model Forecaster v3.6
# - Residual-centering so p50 == yhat_future
# - Gas/Oil: monotonic p50 for decline families; only intervals vary
# - Water: damped Holt (log) + occurrence hurdle + variance caps
# - DoW-aware residual pools; coverage calibration to 80%
# - Continuity anchoring at t0; parameter guardrails
# - Performance/stability upgrades (v3.6 notes inline)
# ============================================================

# ----------------------------
# Utilities
# ----------------------------

EPS = 1e-9
def _log(x: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(x, EPS))

def _to_t(dates: List[str]) -> np.ndarray:
    dts = np.array([np.datetime64(d) for d in dates])
    return (dts - dts.min()).astype("timedelta64[D]").astype(float)

def _extract(points: List[Dict[str, Any]], key: str):
    ds = [p.get("date") for p in points]
    ys = [p.get(key) for p in points]
    yv = np.array([float(v) if (v is not None) else np.nan for v in ys], float)
    return ds, yv

def _clean(points: List[Dict[str, Any]], key: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    # strictly positive observations for modeling on log/link
    ds = [p["date"] for p in points if p.get(key) is not None and p.get(key) > 0]
    ys = [float(p[key]) for p in points if p.get(key) is not None and p.get(key) > 0]
    if len(ds) < 8:
        return np.array([]), np.array([]), []
    return _to_t(ds), np.array(ys, float), ds

def _winsorize_pos(y: np.ndarray, upper_q: float = 0.995) -> np.ndarray:
    if y.size == 0:
        return y
    qhi = float(np.quantile(y, upper_q))
    if not np.isfinite(qhi) or qhi <= 0:
        return y
    return np.clip(y, 0.0, qhi)

def _weekday(d: str) -> int:
    y, m, dd = map(int, str(d)[:10].split("-"))
    return date(y, m, dd).weekday()  # 0=Mon..6=Sun

def _recent_mean_nonzero(y: np.ndarray, k: int = 7) -> Optional[float]:
    if y.size == 0:
        return None
    tail = y[-k:]
    pos = tail[tail > 0]
    if pos.size == 0:
        pos = y[y > 0]
        if pos.size == 0:
            return None
        return float(np.mean(pos[-min(k, pos.size):]))
    return float(np.mean(pos))

def _rolling_nonzero_quantile(y_all: np.ndarray, q: float, lookback: int, default: float) -> float:
    if y_all.size == 0:
        return default
    tail = y_all[-min(lookback, len(y_all)):]
    tail = tail[tail > 0]
    if tail.size == 0:
        return default
    return float(np.quantile(tail, q))

# ----------------------------
# Models
# ----------------------------

def exp_rate(t, qi, D): return qi * np.exp(-D * t)
def hyp_rate(t, qi, Di, b): return qi * np.power(1.0 + b * Di * t, -1.0 / b)

# ----------------------------
# Fitting (robust)
# ----------------------------

def _hub_log_resid(y, yhat, delta=1.0):
    r = _log(y) - _log(yhat)
    m = np.abs(r) <= delta
    loss = np.where(m, 0.5 * r * r, delta * (np.abs(r) - 0.5 * delta))
    return r, loss

def _aic(n: int, rss: float, k: int) -> float:
    eps = 1e-12
    n = max(1, int(n)); rss = max(float(rss), eps)
    return n * np.log(rss / n) + 2 * k

def fit_exponential_irls(t: np.ndarray, y: np.ndarray, iters: int = 12) -> Tuple[float, float, float, np.ndarray]:
    # v3.6 perf: use sqrt(w)*X with lstsq; avoid np.diag/pinv each iter
    x = np.c_[np.ones_like(t), -t]
    a1, a0 = np.polyfit(t, _log(y), 1)           # slope, intercept
    beta = np.array([a0, -a1], dtype=float)      # [a, D]
    logy = _log(y)
    for _ in range(iters):
        yhat_l = x @ beta
        r = logy - yhat_l
        delta = 1.0
        w = np.ones_like(r)
        big = np.abs(r) > delta
        w[big] = delta / (np.abs(r[big]) + 1e-12)
        W = np.sqrt(w)[:, None]
        beta = np.linalg.lstsq(W * x, W[:, 0] * logy, rcond=None)[0]
    a, D = float(beta[0]), float(beta[1])
    # enforce decline and sanity bounds
    D = float(np.clip(D if np.isfinite(D) else 0.0, 1e-6, 1.0))
    qi = float(np.exp(a))
    yhat_rate = exp_rate(t, qi, D)
    _, loss = _hub_log_resid(y, yhat_rate)
    return qi, D, float(np.sum(loss)), yhat_rate

def fit_hyperbolic_grid(t: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float, np.ndarray]:
    qi0 = max(1e-3, float(np.percentile(y, 90)))
    best = (np.inf, qi0, 0.2, 0.8, None)
    def refine(qi_c, Di_c, b_c, s=24):
        qi_grid = np.geomspace(max(1e-3, qi_c*0.3), max(1e-3, qi_c*3), s)
        Di_grid = np.geomspace(1e-4, 1.5, s)
        b_grid  = np.linspace(0.2, 1.4, s)
        return qi_grid, Di_grid, b_grid
    for S in (22, 30):
        qi_grid, Di_grid, b_grid = refine(best[1], best[2], best[3], S)
        for qi in qi_grid:
            for Di in Di_grid:
                for b in b_grid:
                    yhat = hyp_rate(t, qi, Di, b)
                    # v3.6: skip non-finite or rising tails (unphysical in decline)
                    if (not np.all(np.isfinite(yhat))) or (yhat[-1] > yhat[0]):
                        continue
                    _, loss = _hub_log_resid(y, yhat)
                    rss = float(np.sum(loss))
                    if rss < best[0]:
                        best = (rss, float(qi), float(Di), float(b), yhat)
    rss, qi, Di, b, yhat = best
    return float(qi), float(Di), float(b), float(rss), yhat

def _last_stable_segment(t: np.ndarray, y: np.ndarray, min_len: int = 12) -> Tuple[np.ndarray, np.ndarray, int]:
    n = len(y); best = (np.inf, 0)
    for i in range(0, max(1, n - min_len)):
        tt, yy = t[i:], y[i:]
        if len(yy) < min_len: break
        qi, D, rss, _ = fit_exponential_irls(tt, yy)
        yhat = exp_rate(tt, qi, D)
        rmse = float(np.sqrt(np.mean((_log(yy) - _log(yhat)) ** 2)))
        score = rmse + 0.01 * i
        if score < best[0]: best = (score, i)
    i = best[1]
    return t[i:], y[i:], i

def fit_two_phase_hyp_exp(t: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float, int, float, np.ndarray]:
    n = len(y); best_idx = max(1, n // 2); best = (np.inf, 0, 0, 0, 0, None)
    for idx in range(max(6, n // 6), n - 6):
        t_early, y_early = t[:idx+1], y[:idx+1]
        qi1, Di1, b1, rss1, yhat_early = fit_hyperbolic_grid(t_early, y_early)
        t0_abs = t[idx]
        q_trans = hyp_rate(np.array([t0_abs]), qi1, Di1, b1)[0]
        # C¹-consistent exponential seed: D2 = Di1/(1 + b1*Di1*t0)
        D2_c1 = max(1e-4, min(1.5, Di1 / (1.0 + b1 * Di1 * t0_abs)))
        D2_best, rss2_best = D2_c1, np.inf
        for D2 in np.geomspace(max(1e-4, D2_c1*0.5), min(1.5, D2_c1*2.0), 60):
            yhat_late = q_trans * np.exp(-D2 * (t[idx:] - t0_abs))
            _, loss2 = _hub_log_resid(y[idx:], yhat_late)
            rss2 = float(np.sum(loss2))
            if rss2 < rss2_best:
                rss2_best, D2_best = rss2, float(D2)
        yhat_full = np.r_[yhat_early[:-1], q_trans * np.exp(-D2_best * (t[idx:] - t0_abs))]
        _, loss_full = _hub_log_resid(y, yhat_full)
        rss = float(np.sum(loss_full))
        if rss < best[0]:
            best = (rss, float(qi1), float(Di1), float(b1), float(D2_best), yhat_full)
            best_idx = idx
    rss, qi1, Di1, b1, D2, yhat_full = best
    return float(qi1), float(Di1), float(b1), float(D2), int(best_idx), float(rss), yhat_full

# ----------------------------
# ETS on log scale (level, Holt, damped Holt)
# ----------------------------

def _ets_log_one_step_preds_and_level(y: np.ndarray, alpha: float) -> Tuple[np.ndarray, float]:
    m = _log(y[0])
    preds = []
    for i in range(len(y)):
        preds.append(np.exp(m))
        m = alpha * _log(y[i]) + (1.0 - alpha) * m
    return np.array(preds, float), float(m)

def _fit_ets_log_holt(y: np.ndarray) -> Tuple[float, float, np.ndarray, float, float]:
    def _holt(alpha: float, beta: float) -> Tuple[np.ndarray, float, float]:
        l = _log(y[0])
        b = (_log(y[1]) - _log(y[0])) if len(y) > 1 else 0.0
        preds = []
        for t in range(len(y)):
            preds.append(np.exp(l + b))
            x = _log(y[t])
            l_new = alpha * x + (1 - alpha) * (l + b)
            b_new = beta * (l_new - l) + (1 - beta) * b
            l, b = l_new, b_new
        return np.array(preds, float), float(l), float(b)
    best = (np.inf, 0.3, 0.05, None, 0.0, 0.0)
    for alpha in np.linspace(0.05, 0.95, 19):
        for beta in np.linspace(0.01, 0.6, 20):
            preds, l_last, b_last = _holt(alpha, beta)
            rmse = float(np.sqrt(np.mean((_log(y) - _log(preds)) ** 2)))
            if rmse < best[0]:
                best = (rmse, float(alpha), float(beta), preds, float(l_last), float(b_last))
    _, a, b, preds, l_last, tr_last = best
    return a, b, preds, l_last, tr_last

def _fit_ets_log_damped_holt(y: np.ndarray) -> Tuple[float, float, float, np.ndarray, float, float]:
    """Return alpha, beta, phi, preds_in_sample, last_level, last_trend (log space)."""
    def _dholt(alpha: float, beta: float, phi: float) -> Tuple[np.ndarray, float, float]:
        l = _log(y[0])
        b = (_log(y[1]) - _log(y[0])) if len(y) > 1 else 0.0
        preds = []
        for t in range(len(y)):
            preds.append(np.exp(l + phi * b))
            x = _log(y[t])
            l_new = alpha * x + (1 - alpha) * (l + phi * b)
            b_new = beta * (l_new - l) + (1 - beta) * phi * b
            l, b = l_new, b_new
        return np.array(preds, float), float(l), float(b)
    best = (np.inf, 0.3, 0.05, 0.95, None, 0.0, 0.0)
    for alpha in np.linspace(0.05, 0.95, 10):
        for beta in np.linspace(0.01, 0.6, 12):
            for phi in np.linspace(0.85, 0.98, 8):
                preds, l_last, b_last = _dholt(alpha, beta, phi)
                rmse = float(np.sqrt(np.mean((_log(y) - _log(preds)) ** 2)))
                if rmse < best[0]:
                    best = (rmse, float(alpha), float(beta), float(phi), preds, float(l_last), float(b_last))
    _, a, b, phi, preds, l_last, tr_last = best
    return a, b, phi, preds, l_last, tr_last

# ----------------------------
# Bands, calibration & metrics
# ----------------------------

def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Optional[float]]:
    if y_true.size == 0 or y_pred.size == 0:
        return {"rmse_log": None, "mape": None}
    rmse = float(np.sqrt(np.mean((_log(y_true) - _log(y_pred))**2)))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(EPS, y_true))))
    return {"rmse_log": rmse, "mape": mape}

def _pinball_loss_p50(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    if y_true.size == 0 or y_pred.size == 0:
        return None
    return float(0.5 * np.mean(np.abs(y_true - y_pred)))

def _pinball_p50_log(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    if y_true.size == 0 or y_pred.size == 0:
        return None
    e = np.abs(_log(y_true) - _log(y_pred))
    return float(0.5 * np.median(e))

def _dow_pool(ds_seg: List[str], resid: np.ndarray, future_dates: List[str]) -> List[np.ndarray]:
    idx_by_dow = {i: [] for i in range(7)}
    for i, d in enumerate(ds_seg):
        idx_by_dow[_weekday(d)].append(i)
    pools = []
    for d in future_dates:
        wd = _weekday(d); idx = idx_by_dow[wd]
        if len(idx) >= 6:
            pools.append(resid[idx])
        else:
            pools.append(resid[-max(6, min(len(resid), 28)):])
    return pools

def _calibration_scale(resid_full: np.ndarray, k_eval: int = 21, target_cov: float = 0.80) -> Tuple[float, float]:
    if resid_full.size < (k_eval + 6):
        return 1.0, np.nan
    resid_calib = resid_full[:-k_eval]
    resid_eval  = resid_full[-k_eval:]
    if resid_calib.size < 6:
        return 1.0, np.nan
    q10, q90 = np.percentile(resid_calib, [10, 90])
    cover = float(np.mean((resid_eval >= q10) & (resid_eval <= q90)))
    scale = (target_cov / max(0.05, cover)) ** 0.35
    return float(np.clip(scale, 0.7, 1.6)), cover

def _centered_residuals(y_seg: np.ndarray, yhat_seg: np.ndarray) -> np.ndarray:
    r = _log(y_seg) - _log(yhat_seg)
    med = float(np.median(r)) if r.size else 0.0
    return r - med  # <-- center: p50 stays at yhat

def _bootstrap_bands_dow_centered(
    ds_seg: List[str],
    y_seg: np.ndarray,
    yhat_seg: np.ndarray,
    future_dates: List[str],
    yhat_future: np.ndarray,
    n_boot: int = 400,
    seed: int = 42
):
    """DoW-aware residual draws on centered log-residuals -> p50 == yhat_future."""
    if len(y_seg) == 0:
        p50 = yhat_future.clip(min=0.0)
        return [{"date": d, "p10": float(0.9*m), "p50": float(m), "p90": float(1.1*m)} for d, m in zip(future_dates, p50)], {"band_scale": 1.0, "coverage80_recent": np.nan}
    resid_full = _centered_residuals(y_seg, yhat_seg)
    # v3.6: extremely short residual history -> Gaussian fallback to avoid band collapse
    if resid_full.size < 6:
        mu, sd = float(np.mean(resid_full)), float(np.std(resid_full) or 0.25)
        pools = [np.random.default_rng(seed + j).normal(mu, sd, size=64) for j in range(len(future_dates))]
        band_scale, cover_recent = 1.0, np.nan
    else:
        recent = resid_full[-min(len(resid_full), 28):]
        pools = _dow_pool(ds_seg[-len(recent):], recent, future_dates)
        band_scale, cover_recent = _calibration_scale(resid_full, k_eval=min(21, len(resid_full)//3), target_cov=0.80)
    rng = np.random.default_rng(seed)
    cols = len(yhat_future)
    S = np.empty((n_boot, cols), float)
    for j in range(cols):
        pool_j = pools[j]
        draw = rng.choice(pool_j, size=n_boot, replace=True) * band_scale
        S[:, j] = yhat_future[j] * np.exp(draw)
    p10 = np.percentile(S, 10, axis=0).clip(min=0.0)
    # Centering guarantees median == yhat_future
    p50 = yhat_future.clip(min=0.0)
    p90 = np.percentile(S, 90, axis=0).clip(min=0.0)
    bands = [{"date": d, "p10": float(a), "p50": float(m), "p90": float(b)} for d, a, m, b in zip(future_dates, p10, p50, p90)]
    return bands, {"band_scale": float(band_scale), "coverage80_recent": float(cover_recent)}

# ----------------------------
# Water occurrence (recency + weekday + misclass fix)
# ----------------------------

def _soft_occurrence(ds_all: List[str], y_all: np.ndarray, lookback: int = 28, emph_recent: int = 14) -> Tuple[float, Dict[int, float]]:
    n = len(y_all); win = min(lookback, n)
    if win <= 0:
        return 0.5, {i: 0.5 for i in range(7)}
    tail_y = y_all[-win:]; tail_ds = ds_all[-win:]
    nz = (tail_y > 0).astype(float)
    # treat isolated zeros between positives as half-credit nonzero
    for i in range(1, win-1):
        if tail_y[i] == 0 and (tail_y[i-1] > 0 or tail_y[i+1] > 0):
            nz[i] = 0.5
    # EWMA
    lam = 2.0 / (emph_recent + 1.0)
    p_rec = 0.0; w = 0.0
    for i in range(win):
        p_rec = (1 - lam) * p_rec + lam * nz[i]
        w = (1 - lam) * w + lam
    p_rec = p_rec / (w + 1e-9)
    # Overall Beta(2,2) prior
    p_all = (nz.sum() + 2.0) / (win + 4.0)
    # Weekday shrinkage to overall
    by_w = {k: {"nz": 0.0, "n": 0.0} for k in range(7)}
    for d, v in zip(tail_ds, nz):
        wd = _weekday(d); by_w[wd]["nz"] += float(v); by_w[wd]["n"] += 1.0
    p_dow = {}
    for wd in range(7):
        nwd = by_w[wd]["n"]
        if nwd <= 0:
            p_dow[wd] = p_all
        else:
            p_raw = (by_w[wd]["nz"] + 2.0) / (nwd + 4.0)
            shrink = min(1.0, nwd / 14.0)
            p_dow[wd] = shrink * p_raw + (1 - shrink) * p_all
    start_p = float(np.clip(0.6 * p_rec + 0.4 * p_all, 0.05, 0.95))
    return start_p, p_dow

# ----------------------------
# Public API
# ----------------------------

def fit_stream(points: List[Dict[str, Any]], key: str, horizon_days: int = 60):
    method_reason = "aic_win"

    # Modeling set
    t_raw, y_raw, ds_raw = _clean(points, key)
    if len(ds_raw) == 0:
        return None
    y_w = _winsorize_pos(y_raw, upper_q=0.995)
    t, y, ds = t_raw, y_w, ds_raw

    # Full series (anchoring & anomalies)
    ds_all, y_all = _extract(points, key)
    y_all = np.array([0.0 if np.isnan(v) else float(v) for v in y_all], float)
    total_key = f"{key}_total"; _, total_all = _extract(points, total_key)

    # Segment
    tseg, yseg, offset = _last_stable_segment(t, y)
    ds_seg = ds[offset:]

    # Candidates
    qi_e, D_e, rss_e, yhat_e = fit_exponential_irls(tseg, yseg); aic_e = _aic(len(yseg), rss_e, 2)
    qi_h, Di_h, b_h, rss_h, yhat_h = fit_hyperbolic_grid(tseg, yseg); aic_h = _aic(len(yseg), rss_h, 3)
    qi1, Di1, b1, D2, idx_trans, rss_2p, yhat_2p = fit_two_phase_hyp_exp(tseg, yseg); aic_2p = _aic(len(yseg), rss_2p, 5)  # v3.6: penalize transition index

    # Select best
    if aic_2p < min(aic_e, aic_h):
        method = "hyperbolic+exp"
        params = {"qi1": qi1, "Di1": Di1, "b1": b1, "D2": D2, "t_trans_idx": int(idx_trans)}
        yhat_seg = yhat_2p
    elif aic_h < aic_e:
        method = "hyperbolic"
        params = {"qi": qi_h, "Di": Di_h, "b": b_h}
        yhat_seg = yhat_h
    else:
        method = "exponential"
        params = {"qi": qi_e, "D": D_e}
        yhat_seg = yhat_e

    # v3.6: for decline families, enforce non-increasing fitted tail to avoid last-step upticks
    if key.lower() in ("gas", "oil") and method in ("exponential", "hyperbolic", "hyperbolic+exp"):
         # clip only future points downward
        yhat_seg = np.minimum.accumulate(yhat_seg)


    # Train/holdout
    n = len(yseg); h = max(6, int(0.15 * n))
    t_train, y_train = tseg[:-h], yseg[:-h]
    t_hold,  y_hold  = tseg[-h:], yseg[-h:]

    # Predictors
    def _predict_absT(absT: np.ndarray):
        if method == "exponential":
            rel = absT - tseg[0]; return exp_rate(rel, params["qi"], params["D"])
        if method == "hyperbolic":
            rel = absT - tseg[0]; return hyp_rate(rel, params["qi"], params["Di"], params["b"])
        if method == "hyperbolic+exp":
            ti = params["t_trans_idx"]; t0 = tseg[ti]
            q_trans = hyp_rate(np.array([t0 - tseg[0]]), params["qi1"], params["Di1"], params["b1"])[0]
            yhat = np.empty_like(absT)
            mask_early = absT <= t0
            yhat[mask_early] = hyp_rate(absT[mask_early] - tseg[0], params["qi1"], params["Di1"], params["b1"])
            yhat[~mask_early] = q_trans * np.exp(-params["D2"] * (absT[~mask_early] - t0))
            return yhat
        if method == "ets_log_trend":
            level = float(params["ets_level"]); trend = float(params["ets_trend"])
            k = absT - absT[0]; return np.exp(level + trend * k)
        if method == "ets_log_damped":
            level = float(params["ets_level"]); trend = float(params["ets_trend"]); phi = float(params["phi"])
            k = absT - absT[0]
            damp = (1.0 - np.power(phi, k+1)) / (1.0 - phi) - 1.0  # sum 1..k
            return np.exp(level + trend * damp)
        if method == "ets_log_fallback":
            level = float(params["ets_level"]); return np.full_like(absT, np.exp(level), dtype=float)
        return np.full_like(absT, np.nan, dtype=float)

    def _predict_relT(relT: np.ndarray):
        if method in ("exponential", "hyperbolic", "hyperbolic+exp"):
            return _predict_absT(relT + tseg[0])
        if method == "ets_log_trend":
            level = float(params["ets_level"]); trend = float(params["ets_trend"])
            return np.exp(level + trend * relT)
        if method == "ets_log_damped":
            level = float(params["ets_level"]); trend = float(params["ets_trend"]); phi = float(params["phi"])
            damp = (1.0 - np.power(phi, relT+1)) / (1.0 - phi) - 1.0
            return np.exp(level + trend * damp)
        if method == "ets_log_fallback":
            level = float(params["ets_level"]); return np.full_like(relT, np.exp(level), dtype=float)
        return np.full_like(relT, np.nan, dtype=float)

    yhat_tr = _predict_relT(t_train - tseg[0]) if len(t_train) else np.array([])
    yhat_ho = _predict_relT(t_hold  - tseg[0]) if len(t_hold)  else np.array([])
    train_metrics = _metrics(y_train, yhat_tr)
    hold_metrics  = _metrics(y_hold,  yhat_ho)
    pinball_p50   = _pinball_loss_p50(y_hold, yhat_ho) if len(y_hold) else None

    # Continuity anchoring
    anchor_recent = _recent_mean_nonzero(y_all, k=7)
    scale = 1.0; guardrail = None
    if anchor_recent is not None:
        yhat_last = _predict_absT(np.array([tseg[-1]]))[0]
        if yhat_last > 0:
            scale = float(anchor_recent / yhat_last)
            # v3.6: stream-aware bounds (gas noisier)
            lo, hi = (0.5, 1.6) if key.lower()=="gas" else (0.6, 1.5)
            if (scale < lo) or (scale > hi):
                # Fallback: Water -> damped Holt; others -> Holt
                if key.lower() == "water":
                    a, b, phi, preds, lvl, tr = _fit_ets_log_damped_holt(yseg)
                    method = "ets_log_damped"; params = {"alpha": float(a), "beta": float(b), "phi": float(phi), "ets_level": float(lvl), "ets_trend": float(tr)}
                else:
                     # Oil/Gas: prefer damped Holt on log scale; do not allow positive trend
                    a, b, phi, preds, lvl, tr = _fit_ets_log_damped_holt(yseg)
                    tr = min(float(tr), 0.0)
                    method = "ets_log_damped"
                    params = {"alpha": float(a), "beta": float(b), "phi": float(phi),
                               "ets_level": float(lvl), "ets_trend": float(tr)}
                yhat_seg = preds; train_metrics = _metrics(yseg, yhat_seg); hold_metrics = {"rmse_log": None, "mape": None}
                pinball_p50 = None; scale = 1.0; guardrail = "fallback_ets"; method_reason = "continuity_scale_out_of_bounds"
        yhat_seg = yhat_seg * scale

    # Param sanity (Gas/Oil)
    if method in ("exponential", "hyperbolic", "hyperbolic+exp") and anchor_recent is not None:
        chk = _predict_absT(np.array([tseg[-1]]))[0] * scale
        ratio = (chk / (anchor_recent + 1e-9))
        if (not np.isfinite(ratio)) or (ratio < 0.5) or (ratio > 2.0):
            a, b, phi, preds, lvl, tr = _fit_ets_log_damped_holt(yseg)
            tr = min(float(tr), 0.0)
            method = "ets_log_damped"; params = {"alpha": float(a), "beta": float(b), "phi": float(phi),
                                                 "ets_level": float(lvl), "ets_trend": float(tr)}
            yhat_seg = preds; train_metrics = _metrics(yseg, yhat_seg); hold_metrics = {"rmse_log": None, "mape": None}
            pinball_p50 = None; scale = 1.0; guardrail = "fallback_ets_param"; method_reason = "param_guardrail"

    # Horizon
    last_date = np.datetime64(max(ds))
    future_dates = [str((last_date + np.timedelta64(i, "D"))) for i in range(1, horizon_days + 1)]
    t_all = _to_t(ds + future_dates); t_future_abs = t_all[-horizon_days:]

    # Future predictions
    yhat_future = _predict_absT(t_future_abs) * scale

    # ---- Gas/Oil: enforce monotonic p50 if decline family chosen ----
    if key.lower() in ("gas", "oil"):
        yhat_future = np.minimum.accumulate(yhat_future)

    # ---- Water: always prefer damped trend for magnitude path if non-decline ----
    if key.lower() == "water" and method not in ("exponential", "hyperbolic", "hyperbolic+exp", "ets_log_damped"):
        a, b, phi, preds, lvl, tr = _fit_ets_log_damped_holt(yseg)
        method = "ets_log_damped"; params = {"alpha": float(a), "beta": float(b), "phi": float(phi), "ets_level": float(lvl), "ets_trend": float(tr)}
        # re-anchor magnitude fit to preserve continuity
        yhat_seg = preds
        yhat_last = _predict_absT(np.array([tseg[-1]]))[0]
        if yhat_last > 0:
            scale = float((anchor_recent or yhat_last) / yhat_last)
        yhat_future = np.exp(lvl + ((1.0 - np.power(phi, (t_future_abs - t_future_abs[0]) + 1)) / (1.0 - phi) - 1.0) * tr) * scale

    # ----- Bands (centered residuals -> p50 == yhat_future) -----
    bands, calib_info = _bootstrap_bands_dow_centered(ds_seg, yseg, yhat_seg, future_dates, yhat_future, n_boot=400)

    # ----- Water hurdle (occurrence × magnitude), with variance caps -----
    if key.lower() == "water":
        start_p, p_dow = _soft_occurrence(ds_all, y_all, lookback=28, emph_recent=14)
        # build per-day occurrence with slow AR to avoid sharp drop→spike
        p_arr = []
        p_now = start_p
        last_nz = 1.0 if (len(y_all) and y_all[-1] > 0) else 0.0
        for d in future_dates:
            wd = _weekday(d); pdow = p_dow.get(wd, start_p)
            p_now = 0.70 * p_now + 0.20 * pdow + 0.10 * (0.6 * start_p + 0.4 * last_nz)
            p_now = float(np.clip(p_now, 0.08, 0.97))  # slight widening vs v3.4
            p_arr.append(p_now); last_nz = p_now

        # Re-simulate with hurdle (occurrence mask) using centered pools
        resid_full = _centered_residuals(yseg, yhat_seg)
        recent = resid_full[-min(len(resid_full), 28):]
        pools = _dow_pool(ds_seg[-len(recent):], recent, future_dates)
        band_scale = calib_info.get("band_scale", 1.0)
        rng = np.random.default_rng(101)
        n_boot = 400; cols = len(yhat_future)
        S = np.empty((n_boot, cols), float)
        for j in range(cols):
            pool_j = pools[j]
            draw = rng.choice(pool_j, size=n_boot, replace=True) * band_scale
            nz   = rng.binomial(1, p_arr[j], size=n_boot)
            S[:, j] = yhat_future[j] * np.exp(draw) * nz
        p10 = np.percentile(S, 10, axis=0).clip(min=0.0)
        # v3.6: make unconditional median p50 monotone to avoid sawtooth when p<0.5
        p50_raw = yhat_future.clip(min=0.0) * np.array(p_arr)
        p50 = np.maximum.accumulate(p50_raw[::-1])[::-1]
        p90 = np.percentile(S, 90, axis=0).clip(min=0.0)

        # Variance caps: keep Water p90 within recent 99.5% nonzero * 2.0 (soft)
        cap_hi = _rolling_nonzero_quantile(y_all, q=0.995, lookback=60, default=float(np.nanmax(y_all) if y_all.size else 0.0))
        if np.isfinite(cap_hi) and cap_hi > 0:
            p90 = np.minimum(p90, 2.0 * cap_hi)

        bands = [{"date": d, "p10": float(a), "p50": float(m), "p90": float(b)} for d, a, m, b in zip(future_dates, p10, p50, p90)]

    # ----- Oil soft ceiling to avoid rebound explosions -----
    if key.lower() == "oil":
        recent_pos = y_all[-min(30, len(y_all)):]
        cap = float((np.nanmax(recent_pos) if recent_pos.size else np.nanmax(y_all)) * 1.25) if np.any(~np.isnan(y_all)) else None
        if np.isfinite(cap):
            for rec in bands:
                rec["p90"] = float(min(rec["p90"], cap))

    # ----- Anomalies -----
    anomalies = _build_anomalies(ds_all, y_all, total_all, ds_seg, yseg, yhat_seg)

    # Package
    metrics_all = {
        "train": train_metrics,
        "holdout": hold_metrics,
        "aic": float(min(aic_e, aic_h, aic_2p)),
        "pinball_p50_log": _pinball_p50_log(y_hold, yhat_ho) if len(y_hold) else None
    }
    params_out: Dict[str, Any] = {
        **locals().get("params", {}),
        "scale": float(scale),
        "anchor_mean7": float(anchor_recent) if anchor_recent is not None else None,
        "guardrail": guardrail,
        "method_reason": method_reason,
        "transition_date": (ds_seg[int(params["t_trans_idx"])] if (locals().get("params") and "t_trans_idx" in params) else None),
        "calibration": {
            "band_scale": calib_info.get("band_scale"),
            "coverage80_recent": calib_info.get("coverage80_recent"),
            "pinball_p50": pinball_p50,
            "targets": {"coverage80": [0.78, 0.82]}
        }
    }

    return {"method": method, "params": params_out, "offset": int(offset),
            "metrics": metrics_all, "future": bands, "anomalies": anomalies}

# ----------------------------
# Anomaly helpers
# ----------------------------

def _mad(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    if x.size == 0: return 0.0
    med = np.median(x); return float(np.median(np.abs(x - med)))

def _rolling_median(x: np.ndarray, window: int) -> np.ndarray:
    if x.size == 0: return x.copy()
    w = max(1, min(window, x.size))
    pad_l = w // 2; pad_r = w - 1 - pad_l
    xp = np.pad(x, (pad_l, pad_r), mode="edge")
    try:
        from numpy.lib.stride_tricks import sliding_window_view
        V = sliding_window_view(xp, w); med = np.nanmedian(V, axis=1)
    except Exception:
        med = np.array([np.nanmedian(xp[i:i+w]) for i in range(x.size)], float)
    return med

def _anoms_residuals(ds_seg: List[str], y_seg: np.ndarray, yhat_seg: np.ndarray) -> List[Dict[str, Any]]:
    res, _ = _hub_log_resid(y_seg, yhat_seg); sd = float(np.std(res)) if res.size else 0.0
    out = []
    if res.size == 0: return out
    thr = 2.5 * (sd if sd > 0 else 1.0)
    for d, yv, rv in zip(ds_seg, y_seg, res):
        if abs(rv) > thr:
            out.append({"date": d, "q": float(yv), "type": "residual", "sigma": float(abs(rv) / (sd + 1e-9))})
    return out

def _anoms_robust_full(ds_all: List[str], y_all: np.ndarray, window: int = 14, zthr: float = 3.0) -> List[Dict[str, Any]]:
    y = y_all.copy(); y[np.isnan(y)] = 0.0
    z = np.log1p(y); med = _rolling_median(z, window)
    dev = np.abs(z - med); mad = _mad(dev)
    robstd = (1.4826 * mad) if mad > 0 else float(np.std(dev))
    if robstd <= 0: return []
    score = dev / (robstd + 1e-9); idx = np.where(score > zthr)[0]
    return [{"date": ds_all[i], "q": float(y[i]), "type": "robust_z", "sigma": float(score[i])} for i in idx]

def _anoms_spikes(ds_all: List[str], y_all: np.ndarray, window: int = 7, ratio: float = 5.0) -> List[Dict[str, Any]]:
    y = y_all.copy(); y[np.isnan(y)] = 0.0
    med = _rolling_median(y, window); eps = 1e-6; r = y / (med + eps)
    idx = np.where(r > ratio)[0]
    return [{"date": ds_all[i], "q": float(y[i]), "type": "spike", "ratio": float(r[i])} for i in idx]

def _anoms_dropouts(ds_all: List[str], y_all: np.ndarray, window: int = 7, frac: float = 0.1) -> List[Dict[str, Any]]:
    y = y_all.copy(); y[np.isnan(y)] = 0.0
    med = _rolling_median(y, window)
    idx = np.where((y <= (med * frac)) & (med > 0))[0]
    return [{"date": ds_all[i], "q": float(y[i]), "type": "dropout", "ratio": float((y[i]+1e-9)/(med[i]+1e-9))} for i in idx]

def _anoms_totals(ds_all: List[str], total_all: np.ndarray, daily_all: np.ndarray) -> List[Dict[str, Any]]:
    if total_all is None or total_all.size == 0 or np.all(np.isnan(total_all)): return []
    t = total_all.copy(); diffs = np.diff(t); mask = ~np.isnan(diffs); diffs = diffs[mask]
    if diffs.size == 0: return []
    pos = diffs[diffs > 0]; med_pos = float(np.median(pos)) if pos.size else 0.0
    thr_reset = 3.0 * (med_pos if med_pos > 0 else (np.nanmedian(daily_all) if np.any(~np.isnan(daily_all)) else 1.0))
    out = []
    for i in range(1, len(t)):
        if np.isnan(t[i]) or np.isnan(t[i-1]): continue
        dj = t[i] - t[i-1]
        if dj < -thr_reset:
            out.append({"date": ds_all[i], "q": float(daily_all[i]) if i < len(daily_all) and not np.isnan(daily_all[i]) else 0.0,
                        "type": "reset", "jump": float(dj), "severity": float(-dj / (thr_reset + 1e-9))})
        if dj > 6.0 * (med_pos if med_pos > 0 else 1.0):
            out.append({"date": ds_all[i], "q": float(daily_all[i]) if i < len(daily_all) and not np.isnan(daily_all[i]) else 0.0,
                        "type": "backfill", "jump": float(dj), "severity": float(dj / ((6.0*med_pos) + 1e-9))})
    return out

def _dedup(anoms: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_date: Dict[str, Dict[str, Any]] = {}
    for a in anoms:
        d = a.get("date"); 
        if not d: continue
        sc = a.get("sigma") or a.get("severity") or a.get("ratio") or 0.0
        if d not in by_date:
            by_date[d] = {**a, "types": [a.get("type")], "score": float(sc)}
        else:
            by_date[d]["types"] = list(sorted(set(by_date[d]["types"] + [a.get("type")])))
            by_date[d]["score"] = float(max(by_date[d]["score"], sc))
            if by_date[d].get("q", 0.0) == 0.0 and a.get("q", 0.0) > 0.0:
                by_date[d]["q"] = float(a["q"])
    out = []
    for v in by_date.values():
        v.pop("type", None); v.pop("sigma", None); v.pop("severity", None); v.pop("ratio", None)
        out.append(v)
    out.sort(key=lambda x: x.get("date"))
    return out

def _build_anomalies(ds_all, y_all, total_all, ds_seg, yseg, yhat_seg):
    anom_resid  = _anoms_residuals(ds_seg, yseg, yhat_seg)
    anom_robust = _anoms_robust_full(ds_all, y_all, window=14, zthr=3.0)
    anom_spike  = _anoms_spikes(ds_all, y_all, window=7, ratio=5.0)
    anom_drop   = _anoms_dropouts(ds_all, y_all, window=7, frac=0.1)
    anom_total  = _anoms_totals(ds_all, total_all, y_all)
    return _dedup(anom_resid + anom_robust + anom_spike + anom_drop + anom_total)

# ----------------------------
# Multi-stream API
# ----------------------------

def fit_streams_and_forecast(actual: List[Dict[str, Any]], streams: List[str], horizon_days: int = 60):
    params_out: Dict[str, Dict[str, Any]] = {}
    forecast_out: Dict[str, List[Dict[str, Any]]] = {}
    anomalies_out: Dict[str, List[Dict[str, Any]]] = {}
    metrics_out: Dict[str, Dict[str, Any]] = {}
    for s in streams:
        key = s.lower()
        res = fit_stream(actual, key, horizon_days=horizon_days)
        if not res:
            continue
        clean_params: Dict[str, Any] = {"method": res["method"]}
        for k, v in res["params"].items():
            clean_params[k] = float(v) if isinstance(v, (int, float, np.floating)) else v
        params_out[s] = clean_params
        forecast_out[s] = res["future"]
        anomalies_out[s] = res["anomalies"]
        metrics_out[s] = res["metrics"]
    return params_out, forecast_out, anomalies_out, metrics_out
