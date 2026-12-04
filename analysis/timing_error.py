"""Beat-timing error series of PPG against the ECG reference.

For every window, detected PPG beats are paired one-to-one with ECG R-peaks
(after removing the window's delay).  The pairing error
``e_i = t_ppg,i - t_ecg,i - delay`` (ms) is a *timing error series*:

* ``sigma`` - its SD within the window (static offset removed);
* ``rho1`` - lag-1 autocorrelation (smoothness of the error);
* ``eps_rmssd`` - RMS of its second differences ``e[i+2] - 2 e[i+1] + e[i]``.
  This is exactly the contribution of the timing error to the successive
  differences of the PPG inter-beat intervals, so for uncorrelated
  (white) timing errors ``eps_rmssd = sqrt(6) * sigma``;
* ``whiteness`` - ``eps_rmssd / (sqrt(6) * sigma)``: 1 for white errors,
  <1 when errors drift smoothly (e.g. beat-to-beat pulse arrival time
  variation), because smooth errors cancel in second differences.

The decomposition ``RMSSD_ppg^2 ~ RMSSD_ecg^2 + eps_rmssd^2`` holds when the
timing error is uncorrelated with the ECG's own successive differences.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.validation import pair_beats


def _runs(ref_idx: np.ndarray, det_idx: np.ndarray) -> list[np.ndarray]:
    """Index groups of pairs that are consecutive in both beat trains."""
    if len(ref_idx) == 0:
        return []
    breaks = np.where((np.diff(ref_idx) != 1) | (np.diff(det_idx) != 1))[0] + 1
    return np.split(np.arange(len(ref_idx)), breaks)


def window_timing_error(detected_s: np.ndarray, ecg_s: np.ndarray, lag_s: float,
                        segments: list[tuple[float, float]] | None = None,
                        tolerance_s: float = 0.10, min_run: int = 8) -> dict[str, float]:
    """Timing-error statistics of one window (restricted to accepted segments if given)."""
    det = np.sort(np.asarray(detected_s, dtype=float))
    ecg = np.sort(np.asarray(ecg_s, dtype=float))
    out = {"n_beats": 0, "sigma_ms": np.nan, "rho1": np.nan, "eps_rmssd_ms": np.nan, "whiteness": np.nan}
    if len(det) < 10 or len(ecg) < 10 or not np.isfinite(lag_s):
        return out
    pairs = pair_beats(ecg, det - lag_s, tolerance_s)
    if len(pairs) < min_run:
        return out
    if segments:
        t = det[pairs[:, 1]]
        keep = np.zeros(len(pairs), dtype=bool)
        for a, b in segments:
            keep |= (t >= a - 1e-6) & (t <= b + 1e-6)
        pairs = pairs[keep]
    if len(pairs) < min_run:
        return out
    err = (det[pairs[:, 1]] - lag_s - ecg[pairs[:, 0]]) * 1000.0
    second, products, firsts, count = [], [], [], 0
    centred = err - np.mean(err)
    for run in _runs(pairs[:, 0], pairs[:, 1]):
        if len(run) < min_run:
            continue
        e = err[run]
        count += len(run)
        second.append(e[2:] - 2 * e[1:-1] + e[:-2])
        c = centred[run]
        products.append(c[1:] * c[:-1])
        firsts.append(c[:-1] ** 2)
    if not second:
        return out
    second = np.concatenate(second)
    sigma = float(np.std(centred, ddof=1))
    eps = float(np.sqrt(np.mean(second ** 2)))
    out.update({
        "n_beats": int(count), "sigma_ms": sigma, "eps_rmssd_ms": eps,
        "rho1": float(np.sum(np.concatenate(products)) / max(np.sum(np.concatenate(firsts)), 1e-9)),
        "whiteness": eps / (np.sqrt(6.0) * sigma) if sigma > 0 else np.nan,
    })
    return out


def cache_timing_errors(cache: dict, combined: pd.DataFrame) -> pd.DataFrame:
    """Timing-error table for every cached window, joined with the HRV results.

    Args:
        cache: Beat cache from ``analysis.figures.load_beat_cache``.
        combined: ``combined_results.csv`` (``load_combined``).

    Returns:
        One row per participant x device x activity with timing-error
        statistics and the PPG / ECG RMSSD of the accepted spans.
    """
    rows = []
    for participant, data in cache.items():
        for (device, activity), w in data["windows"].items():
            stats = window_timing_error(w["detected_s"], w["ecg_s"], w["lag_s"], w.get("segments") or None)
            rows.append({"participant": participant, "split": data["split"], "device": device,
                         "activity": activity, **stats})
    frame = pd.DataFrame(rows)
    keep = combined[combined["device"].isin(["E4", "GalaxyWatch"])][
        ["participant", "device", "activity", "condition", "rmssd", "ecg_rmssd", "n_segments"]]
    return frame.merge(keep, on=["participant", "device", "activity"], how="left")


def window_delay_drift(detected_s: np.ndarray, ecg_s: np.ndarray, lag_s: float,
                       tolerance_s: float = 0.10, min_pairs: int = 30) -> dict[str, float]:
    """Linear drift of the PPG-ECG delay within one window.

    The matched timing error is regressed on time. The slope (ms per minute) combines the relative drift
    of the two device clocks and slow physiological changes of the pulse arrival time; ``drift_ms`` is
    the change over the matched span. A constant offset does not affect inter-beat intervals and a linear
    drift cancels in their successive differences, so both leave the HRV indices unchanged; they only
    matter for the matching of beats within the tolerance.
    """
    det = np.sort(np.asarray(detected_s, dtype=float))
    ecg = np.sort(np.asarray(ecg_s, dtype=float))
    out = {"n_pairs": 0, "slope_ms_per_min": np.nan, "drift_ms": np.nan, "sd_ms": np.nan, "sd_detrended_ms": np.nan}
    if len(det) < min_pairs or len(ecg) < min_pairs or not np.isfinite(lag_s):
        return out
    pairs = pair_beats(ecg, det - lag_s, tolerance_s)
    if len(pairs) < min_pairs:
        return out
    t = ecg[pairs[:, 0]]
    err = (det[pairs[:, 1]] - lag_s - t) * 1000.0
    centred = t - t.mean()
    slope, intercept = np.polyfit(centred, err, 1)
    out.update({"n_pairs": int(len(pairs)), "slope_ms_per_min": float(slope * 60.0),
                "drift_ms": float(slope * (t[-1] - t[0])), "sd_ms": float(np.std(err)),
                "sd_detrended_ms": float(np.std(err - (slope * centred + intercept)))})
    return out


def delay_drift_summary(cache: dict, df: pd.DataFrame, condition: str = "rest",
                        consistent_share: float = 0.8, search_range_ms: float = 1000.0) -> pd.DataFrame:
    """Drift of the PPG-ECG delay within windows, per device (:func:`window_delay_drift`).

    A constant rate difference between two time bases gives a drift of the same sign and size in every
    window of a participant; slow physiological changes of the pulse arrival time do not. The table gives
    the median absolute drift, the median over participants of the signed per-participant median, and the
    number of participants in whom at least ``consistent_share`` of the windows share the sign of the
    participant's median. ``drift_s_per_hour`` converts the signed median to seconds per hour.

    ``minutes_to_limit_median`` is the time after which the delay of a participant, starting from its median
    value and changing at its median rate, would leave the search range of the delay estimate
    (``+-search_range_ms`` around zero); the delay is not centred in that range, so the distance to the limit
    in the direction of the drift is used. The value is meaningful only where the drift has a consistent sign.
    ``delay_median_ms`` and ``margin_median_ms`` are the medians over participants of that delay and of that
    distance, and ``hours_to_limit_centred`` is the time the cohort rate would need for the whole half-range,
    i.e. for a delay that started in the centre of the search range.
    """
    rows = [{"participant": p, "device": device, "activity": activity,
             **window_delay_drift(w["detected_s"], w["ecg_s"], w["lag_s"])}
            for p, data in cache.items() for (device, activity), w in data["windows"].items()]
    drift = pd.DataFrame(rows).merge(df[["participant", "device", "activity", "condition", "lag_ms"]],
                                     on=["participant", "device", "activity"])
    drift = drift[(drift["condition"] == condition)].dropna(subset=["slope_ms_per_min"])
    out = []
    for device, g in drift.groupby("device", observed=True):
        per_participant = g.groupby("participant", observed=True)["slope_ms_per_min"]
        medians = per_participant.median()
        share = per_participant.apply(lambda s: float(max((s > 0).mean(), (s < 0).mean())))
        signed = float(medians.median())
        delays = g.groupby("participant", observed=True)["lag_ms"].median().reindex(medians.index)
        room = np.where(medians > 0, search_range_ms - delays, search_range_ms + delays)
        with np.errstate(divide="ignore", invalid="ignore"):
            minutes = room / medians.abs().to_numpy()
        out.append({"device": str(device), "condition": condition, "n_windows": int(len(g)),
                    "n_participants": int(len(medians)),
                    "abs_slope_median": float(g["slope_ms_per_min"].abs().median()),
                    "drift_in_window_median_ms": float(g["drift_ms"].abs().median()),
                    "signed_slope_median": signed,
                    "n_consistent_sign": int((share >= consistent_share).sum()),
                    "n_positive": int((medians > 0).sum()),
                    "minutes_to_limit_median": float(np.nanmedian(minutes)),
                    "delay_median_ms": float(delays.median()),
                    "margin_median_ms": float(np.nanmedian(room)),
                    "hours_to_limit_centred": search_range_ms / abs(signed) / 60.0 if signed else np.nan,
                    "drift_s_per_hour": abs(signed) * 60.0 / 1000.0})
    return pd.DataFrame(out)


def offset_borrowing_summary(cache: dict, df: pd.DataFrame, far_min: float = 10.0) -> pd.DataFrame:
    """How far, in time, windows without a supported clock offset of their own were from the window that lent
    them its offset, and how well they were matched.

    The window time is the midpoint between its first and last ECG beat (reference clock). Per device the
    table gives the number of windows with a borrowed offset, the largest distance to the lending window, the
    windows further than ``far_min`` minutes away with their matching quality (beat F1, timing SD, largest
    distance of the delay from the participant's median delay) and the longest stretch of consecutive windows
    without a supported estimate of their own (first to last ECG beat of the stretch).
    """
    times = pd.DataFrame([
        {"participant": p, "device": device, "activity": activity,
         "t_start": float(np.min(w["ecg_s"])), "t_end": float(np.max(w["ecg_s"]))}
        for p, data in cache.items() for (device, activity), w in data["windows"].items() if len(w["ecg_s"])])
    columns = ["participant", "device", "activity", "clock_offset_source", "f1_vs_ecg", "timing_sd_ms_vs_ecg", "lag_ms"]
    frame = df[columns].merge(times, on=["participant", "device", "activity"])
    frame = frame.assign(t_mid=(frame["t_start"] + frame["t_end"]) / 2.0)
    out = []
    for device, g in frame.groupby("device", observed=True):
        borrowed, stretches = [], []
        for _, h in g.groupby("participant", observed=True):
            h = h.sort_values("t_start")
            own = h[h["clock_offset_source"] == "local"]
            delay_dev = (h["lag_ms"] - h["lag_ms"].median()).abs()
            start, longest = None, 0.0
            for (_, row), dev in zip(h.iterrows(), delay_dev, strict=True):
                if row["clock_offset_source"] == "local":
                    start = None
                    continue
                start = row["t_start"] if start is None else start
                longest = max(longest, (row["t_end"] - start) / 60.0)
                if len(own):
                    borrowed.append({"participant": row["participant"], "f1": row["f1_vs_ecg"],
                                     "timing_sd": row["timing_sd_ms_vs_ecg"], "delay_dev": dev,
                                     "distance_min": float(np.abs(own["t_mid"] - row["t_mid"]).min()) / 60.0})
            stretches.append(longest)
        b = pd.DataFrame(borrowed, columns=["participant", "f1", "timing_sd", "delay_dev", "distance_min"])
        far = b[b["distance_min"] > far_min]
        out.append({"device": str(device), "n_borrowed": int(len(b)),
                    "distance_median_min": float(b["distance_min"].median()) if len(b) else np.nan,
                    "distance_max_min": float(b["distance_min"].max()) if len(b) else np.nan,
                    "far_min": far_min, "n_far": int(len(far)), "n_participants_far": int(far["participant"].nunique()),
                    "f1_far_median": float(far["f1"].median()) if len(far) else np.nan,
                    "timing_sd_far_median": float(far["timing_sd"].median()) if len(far) else np.nan,
                    "delay_dev_far_max": float(far["delay_dev"].max()) if len(far) else np.nan,
                    "longest_stretch_median_min": float(np.median(stretches)),
                    "longest_stretch_max_min": float(np.max(stretches))})
    return pd.DataFrame(out)
