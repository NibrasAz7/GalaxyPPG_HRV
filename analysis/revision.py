"""Additional cohort statistics (first revision of the manuscript).

Every function takes the cohort table of ``analysis.common.load_combined`` (all devices, one row per
participant x device x activity window) and returns one summary table. They are registered in
``analysis.stats.build_tables`` and therefore written for the ``all``, ``test`` and ``dev`` splits.

* :func:`yield_table` - HRV yield with a participant-level confidence interval and distribution;
* :func:`window_agreement_table` - share of accepted windows inside the equivalence bound;
* :func:`sync_support_table` - origin of the applied clock offset and spread of the residual delay;
* :func:`vendor_hr_table` - heart rate of the pipeline and of the device outputs on identical windows;
* :func:`hrv_level_table` - dependence of the RMSSD ratio on the level of the ECG RMSSD.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis.agreement import cluster_bootstrap, cluster_bootstrap_mean
from analysis.common import ACTIVITY_ORDER, CONDITION_ORDER, PPG_DEVICES, ppg_only

# Equivalence bounds on the log-ratio scale (same values as ``analysis.stats.DEFAULT_BOUNDS``).
WINDOW_BOUNDS = {"sdnn": 0.10, "rmssd": 0.10, "sd1": 0.10, "sd2": 0.10,
                 "hf_power": 0.20, "lf_power": 0.20, "lf_hf_ratio": 0.20}


def zero_event_upper_bound(n: int, alpha: float = 0.05) -> float:
    """One-sided ``1 - alpha`` upper confidence bound of a proportion when 0 of *n* units show the event.

    Exact (Clopper-Pearson): the largest proportion p with ``(1 - p) ** n >= alpha``.
    """
    return float(1.0 - alpha ** (1.0 / n)) if n > 0 else np.nan


def _by_condition(ppg: pd.DataFrame):
    for device in PPG_DEVICES:
        for condition in CONDITION_ORDER:
            g = ppg[(ppg["device"] == device) & (ppg["condition"] == condition)]
            if len(g):
                yield device, condition, g


def yield_table(df: pd.DataFrame) -> pd.DataFrame:
    """HRV yield per device and condition with participant-level uncertainty.

    The yield is the share of windows with at least one accepted segment. Its 95 % confidence interval
    resamples participants (windows of one participant are not independent). The per-participant yield
    (share of a participant's windows that are accepted) is summarised by its quartiles and by the number
    of participants without any and with only accepted windows. Where no window is accepted the bootstrap
    interval is degenerate; ``any_upper95_pct`` then gives the exact one-sided 95 % upper bound of the
    share of participants who would yield at least one accepted window.
    """
    rows = []
    for device, condition, g in _by_condition(ppg_only(df)):
        g = g.assign(accepted=(g["n_segments"].fillna(0) > 0).astype(float))
        estimate, low, high = cluster_bootstrap_mean(g, "accepted")
        per_participant = 100.0 * g.groupby("participant", observed=True)["accepted"].mean()
        n_any = int((per_participant > 0).sum())
        rows.append({
            "device": device, "condition": condition, "n_windows": int(len(g)),
            "n_participants": int(len(per_participant)), "n_accepted": int(g["accepted"].sum()),
            "yield_pct": 100.0 * estimate, "yield_ci_low": 100.0 * low, "yield_ci_high": 100.0 * high,
            "pp_q25": float(per_participant.quantile(0.25)), "pp_median": float(per_participant.median()),
            "pp_q75": float(per_participant.quantile(0.75)),
            "n_pp_none": int((per_participant == 0).sum()), "n_pp_all": int((per_participant == 100).sum()),
            "n_pp_any": n_any,
            "any_upper95_pct": 100.0 * zero_event_upper_bound(len(per_participant)) if n_any == 0 else np.nan,
        })
    return pd.DataFrame(rows)


def window_agreement_table(df: pd.DataFrame, bounds: dict[str, float] | None = None) -> pd.DataFrame:
    """Share of accepted windows whose index lies inside the equivalence bound of the mean ratio.

    A window is inside the bound when ``|ln(PPG / ECG)| <= bound`` (0.10 for amplitude-like indices, 0.20
    for spectral power). Equivalence of the mean ratio does not imply that single windows agree; this
    share and its participant-bootstrap interval describe the agreement of individual windows.
    """
    bounds = bounds or WINDOW_BOUNDS
    rows = []
    ppg = ppg_only(df)
    ppg = ppg[ppg["n_segments"].fillna(0) > 0]
    for device, condition, g in _by_condition(ppg):
        for metric, bound in bounds.items():
            reference = f"ecg_{metric}"
            if metric not in g or reference not in g:
                continue
            h = g[np.isfinite(g[metric]) & np.isfinite(g[reference]) & (g[metric] > 0) & (g[reference] > 0)]
            if len(h) < 3:
                continue
            log_ratio = np.log(h[metric] / h[reference])
            inside = h.assign(inside=(log_ratio.abs() <= bound).astype(float))
            estimate, low, high = cluster_bootstrap_mean(inside, "inside")
            rows.append({"device": device, "condition": condition, "metric": metric, "bound": bound,
                         "n": int(len(h)), "n_participants": int(h["participant"].nunique()),
                         "within_pct": 100.0 * estimate, "within_ci_low": 100.0 * low,
                         "within_ci_high": 100.0 * high,
                         "abs_log_ratio_median": float(log_ratio.abs().median()),
                         "abs_log_ratio_p90": float(log_ratio.abs().quantile(0.9))})
    return pd.DataFrame(rows)


def sync_support_table(df: pd.DataFrame) -> pd.DataFrame:
    """Origin of the clock offset applied to each window and spread of the residual PPG-ECG delay.

    ``own`` windows use their own accelerometer-based estimate (supported by other windows); ``borrowed``
    windows take the offset of the nearest supported window; ``session`` windows the session offset. The
    residual delay is the beat-based delay estimated after clock synchronisation; its distance from the
    participant's median delay shows how much offset the accelerometer synchronisation left in a window.
    """
    rows = []
    ppg = ppg_only(df)
    if "clock_offset_source" not in ppg:
        return pd.DataFrame()
    ppg = ppg.assign(delay_dev=(ppg["lag_ms"] - ppg.groupby(["participant", "device"], observed=True)["lag_ms"]
                                .transform("median")).abs())
    groups = list(_by_condition(ppg)) + [(d, "all", ppg[ppg["device"] == d]) for d in PPG_DEVICES]
    for device, condition, g in groups:
        if g.empty:
            continue
        source = g["clock_offset_source"]
        own, borrowed = g[source == "local"], g[source == "neighbour"]
        near, far = g[g["delay_dev"] <= 100], g[g["delay_dev"] > 250]
        rows.append({
            "device": device, "condition": condition, "n_windows": int(len(g)),
            "own_pct": float(100 * (source == "local").mean()),
            "borrowed_pct": float(100 * (source == "neighbour").mean()),
            "session_pct": float(100 * (source == "session").mean()),
            "unsynchronised_pct": float(100 * (source == "none").mean()),
            "f1_own_median": float(own["f1_vs_ecg"].median()) if len(own) else np.nan,
            "f1_borrowed_median": float(borrowed["f1_vs_ecg"].median()) if len(borrowed) else np.nan,
            "delay_within_100ms_pct": float(100 * (g["delay_dev"] <= 100).mean()),
            "n_delay_over_250ms": int((g["delay_dev"] > 250).sum()),
            "f1_delay_over_250ms_median": float(far["f1_vs_ecg"].median()),
            # A pairing with the neighbouring beat would widen both quantities to the size of the
            # inter-beat-interval variability; equal values in the two groups show correct pairing.
            "timing_sd_near_median": _median(near, "timing_sd_ms_vs_ecg"),
            "timing_sd_far_median": _median(far, "timing_sd_ms_vs_ecg"),
            "ibi_mae_near_median": _median(near, "beat_ibi_mae_vs_ecg"),
            "ibi_mae_far_median": _median(far, "beat_ibi_mae_vs_ecg"),
            "n_delay_at_search_limit": int((g["lag_ms"].abs() >= 990).sum()),
        })
    return pd.DataFrame(rows)


def _median(frame: pd.DataFrame, column: str) -> float:
    return float(frame[column].median()) if column in frame and len(frame) else np.nan


def clock_step_table(df: pd.DataFrame) -> pd.DataFrame:
    """Largest change of the applied clock offset between consecutive sessions, per device.

    For the participant with the largest step the table gives the step and the beat F1 of the window
    before and after it: where a device clock changes, the beat-level comparison of the adjacent windows
    cannot be attributed to detection alone.
    """
    rows = []
    ppg = ppg_only(df)
    if "clock_offset_s" not in ppg:
        return pd.DataFrame()
    rank = {a: i for i, a in enumerate(ACTIVITY_ORDER)}
    for device in PPG_DEVICES:
        best = None
        for participant, g in ppg[ppg["device"] == device].groupby("participant", observed=True):
            g = g.assign(order=g["activity"].astype(str).map(rank)).dropna(subset=["order", "clock_offset_s"])
            g = g.sort_values("order")
            if len(g) < 2:
                continue
            step = g["clock_offset_s"].diff().abs()
            i = int(np.nanargmax(step.to_numpy()))
            if best is None or step.iloc[i] > best["step_s"]:
                before, after = g.iloc[i - 1], g.iloc[i]
                best = {"device": device, "participant": participant, "step_s": float(step.iloc[i]),
                        "activity_before": str(before["activity"]), "activity_after": str(after["activity"]),
                        "condition_before": str(before["condition"]), "condition_after": str(after["condition"]),
                        "f1_before": float(before["f1_vs_ecg"]), "f1_after": float(after["f1_vs_ecg"]),
                        "n_steps_over_1s": int((step > 1.0).sum())}
        if best is not None:
            best["n_participants_step_over_1s"] = int(sum(
                (g.assign(order=g["activity"].astype(str).map(rank)).sort_values("order")["clock_offset_s"]
                 .diff().abs() > 1.0).any()
                for _, g in ppg[ppg["device"] == device].groupby("participant", observed=True)))
            rows.append(best)
    return pd.DataFrame(rows)


def vendor_hr_table(df: pd.DataFrame) -> pd.DataFrame:
    """Window heart rate of the pipeline and of the two device outputs, on identical windows.

    ``ibi``: heart rate from the median of the device's own inter-beat intervals in the window (the
    estimator the pipeline applies to its detected beats). ``hr``: mean of the heart-rate values the
    device reports at 1 Hz. Both are compared with the ECG heart rate of the window, and the pipeline
    error is given for exactly the windows in which the respective device output exists.
    """
    rows = []
    ppg = ppg_only(df)
    if "device_hr" in ppg and "ecg_hr" in ppg:
        ppg = ppg.assign(device_hr_error=(ppg["device_hr"] - ppg["ecg_hr"]).abs())
    per_beat_columns = {"vendor_n_ibis", "duration_sec", "ecg_hr"} <= set(ppg.columns)
    if per_beat_columns:
        # A window without any device interval counts as zero, but only for participants whose device
        # recorded an interval stream at all (the file is missing for some participants).
        has_stream = ppg.groupby(["device", "participant"], observed=True)["vendor_n_ibis"].transform(
            lambda x: x.notna().any())
        ppg = ppg.assign(vendor_per_beat=(ppg["vendor_n_ibis"].fillna(0.0)
                                          / (ppg["duration_sec"] * ppg["ecg_hr"] / 60.0)).where(has_stream))
    for device, condition, every in _by_condition(ppg):
        g = every[np.isfinite(every["hr_error_vs_ecg"])]
        row = {"device": device, "condition": condition, "n_windows": int(len(g)),
               "pipeline_mae": float(g["hr_error_vs_ecg"].mean()),
               "pipeline_median_ae": float(g["hr_error_vs_ecg"].median())}
        if per_beat_columns:
            # intervals delivered by the device per ECG beat of the window (ECG beats: duration x median rate),
            # and the share of windows without any interval; both for participants with a recorded stream
            per_beat = every["vendor_per_beat"].dropna()
            row["vendor_ibi_per_beat_median"] = float(per_beat.median()) if len(per_beat) else np.nan
            row["n_stream_windows"] = int(len(per_beat))
            row["vendor_ibi_none_pct"] = float(100 * (per_beat == 0).mean()) if len(per_beat) else np.nan
        if "vendor_ibi_coverage_pct" in every:
            # windows in which at least one device interval could be registered to the ECG (all windows)
            row["n_windows_all"] = int(len(every))
            row["n_ibi_registered"] = int((every["vendor_ibi_coverage_pct"].fillna(0.0) > 0).sum())
        for key, column in (("ibi", "vendor_hr_error_vs_ecg"), ("hr", "device_hr_error")):
            s = g[np.isfinite(g[column])] if column in g else g.iloc[0:0]
            row.update({f"n_{key}": int(len(s)), f"n_participants_{key}": int(s["participant"].nunique()),
                        f"vendor_{key}_mae": float(s[column].mean()) if len(s) else np.nan,
                        f"vendor_{key}_median_ae": float(s[column].median()) if len(s) else np.nan,
                        f"vendor_{key}_within5_pct": float(100 * (s[column] <= 5).mean()) if len(s) else np.nan,
                        f"pipeline_mae_{key}_windows": float(s["hr_error_vs_ecg"].mean()) if len(s) else np.nan,
                        f"pipeline_median_ae_{key}_windows": float(s["hr_error_vs_ecg"].median()) if len(s) else np.nan,
                        f"pipeline_within5_pct_{key}_windows": float(100 * (s["hr_error_vs_ecg"] <= 5).mean())
                        if len(s) else np.nan})
        rows.append(row)
    return pd.DataFrame(rows)


def hrv_level_table(df: pd.DataFrame, condition: str = "rest") -> pd.DataFrame:
    """RMSSD ratio (PPG / ECG) of accepted windows as a function of the ECG RMSSD level.

    An additive timing error inflates a small RMSSD more than a large one. The table gives the Spearman
    correlation between the log ratio and the ECG RMSSD (participant bootstrap), the same correlation
    with the geometric mean of the PPG and ECG values as the level (``rho_gm``), and the geometric-mean
    ratio in the lower, middle and upper third of the ECG RMSSD.
    """
    rows = []
    ppg = ppg_only(df)
    ppg = ppg[(ppg["n_segments"].fillna(0) > 0) & (ppg["condition"] == condition)]
    for device in PPG_DEVICES:
        g = ppg[ppg["device"] == device]
        g = g[np.isfinite(g["rmssd"]) & np.isfinite(g["ecg_rmssd"]) & (g["rmssd"] > 0) & (g["ecg_rmssd"] > 0)]
        if len(g) < 9:
            continue
        g = g.assign(log_ratio=np.log(g["rmssd"] / g["ecg_rmssd"]), level_gm=np.sqrt(g["rmssd"] * g["ecg_rmssd"]))
        rho = cluster_bootstrap(g, lambda f: spearmanr(f["log_ratio"], f["ecg_rmssd"])[0])
        # The ECG value appears in the ratio and as the level, which by itself produces a negative
        # correlation when the reference is noisy. The geometric mean of the two values is free of this
        # coupling (Bland-Altman argument); a correlation that persists is not an artefact of the division.
        rho_gm = cluster_bootstrap(g, lambda f: spearmanr(f["log_ratio"], f["level_gm"])[0])
        row = {"device": device, "condition": condition, "n": int(len(g)),
               "rho": rho[0], "rho_ci_low": rho[1], "rho_ci_high": rho[2],
               "rho_gm": rho_gm[0], "rho_gm_ci_low": rho_gm[1], "rho_gm_ci_high": rho_gm[2]}
        third = pd.qcut(g["ecg_rmssd"].rank(method="first"), 3, labels=["low", "mid", "high"])
        for name, part in g.groupby(third, observed=True):
            row.update({f"ecg_rmssd_{name}": float(part["ecg_rmssd"].median()),
                        f"ratio_{name}": float(np.exp(part["log_ratio"].mean())), f"n_{name}": int(len(part))})
        rows.append(row)
    return pd.DataFrame(rows)


def compare_runs(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Per-window comparison of two cohort runs (for example leave-one-subject-out and development-fixed).

    Returns one row per window that differs in the selected detector or in any numeric result, with the
    detector of both runs; an empty table means that the two runs are identical.
    """
    keys = ["participant", "device", "activity"]
    merged = a.merge(b, on=keys, suffixes=("_a", "_b"))
    numeric = [c[:-2] for c in merged.columns
               if c.endswith("_a") and c[:-2] + "_b" in merged and pd.api.types.is_numeric_dtype(merged[c])
               and pd.api.types.is_numeric_dtype(merged[c[:-2] + "_b"])]
    left = merged[[c + "_a" for c in numeric]].to_numpy(dtype=float)
    right = merged[[c + "_b" for c in numeric]].to_numpy(dtype=float)
    differs = ((np.abs(left - right) > 1e-9) | (np.isnan(left) != np.isnan(right))).any(axis=1)
    differs |= (merged["method_used_a"].astype(str) != merged["method_used_b"].astype(str)).to_numpy()
    out = merged.loc[differs, [*keys, "method_used_a", "method_used_b"]].copy()
    for column in ("split", "condition", "motion_level", "f1_vs_ecg", "hr_error_vs_ecg", "n_segments"):
        for suffix in ("_a", "_b"):
            if column + suffix in merged:
                out[column + suffix] = merged.loc[differs, column + suffix]
    return out.reset_index(drop=True)
