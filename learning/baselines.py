#!/usr/bin/env python
"""Baseline peak detectors for the method-comparison table (contribution 5).

Runs NeuroKit2 (Elgendi), HeartPy and the pipeline's single threshold detector
(SciPy adaptive percentile) on the test recordings **at each device's native
sampling rate** (E4 64 Hz, Galaxy Watch 5 25 Hz) and scores them with exactly
the metrics used for BeatNet, so all methods are directly comparable.

Running the baselines on resampled 64 Hz GalaxyWatch data is not valid — the
upsampling low-pass filters the 25 Hz signal and materially stabilises peak
detection (jogging HR MAE 23 → 73 bpm), so this script always uses the raw
device signal.

Usage::

    learning/.venv/bin/python -m learning.baselines
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from learning.data import split_participants
from learning.evaluate import evaluate_recording
from src.data_loader import load_device_data
from src.utils import load_config


def activity_window(events: pd.DataFrame, activity: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    session = events[events["session"] == activity]
    enter = session[session["status"] == "ENTER"]["datetime"].min()
    exit_ = session[session["status"] == "EXIT"]["datetime"].max()
    return enter, exit_


def neurokit2_peaks(ppg: np.ndarray, fs: float) -> np.ndarray:
    """Elgendi peaks via NeuroKit2 at the native rate."""
    import neurokit2 as nk

    try:
        _, info = nk.ppg_peaks(pd.Series(ppg), sampling_rate=int(round(fs)), method="elgendi")
        return np.asarray(info["PPG_Peaks"], dtype=int)
    except Exception:
        return np.array([], dtype=int)


def heartpy_peaks(ppg: np.ndarray, fs: float) -> np.ndarray:
    """HeartPy peaks on a band-passed copy (HeartPy expects filtered input)."""
    import heartpy as hp

    try:
        filtered = hp.filter_signal(ppg, filtertype="bandpass", cutoff=[0.5, 4.0],
                                    sample_rate=fs, order=3)
        working, _ = hp.process(filtered, sample_rate=fs, report_time=False)
        peaks = np.asarray(working["peaklist"], dtype=int)
        return peaks[(peaks >= 0) & (peaks < len(ppg))]
    except Exception:
        return np.array([], dtype=int)


def threshold_peaks(ppg: np.ndarray, device: str, fs: float, config: dict) -> np.ndarray:
    """The pipeline's SciPy adaptive-percentile detector as a standalone method."""
    from src.peak_detection import detect_peaks_scipy
    from src.signal_processing import adaptive_bandpass_filter, estimate_signal_quality

    motion_class = "moderate"
    filtered = adaptive_bandpass_filter(ppg.astype(float), device, motion_class,
                                        "rest-1", config)
    quality = estimate_signal_quality(filtered, fs)
    return detect_peaks_scipy(filtered, fs, device, motion_class, quality, config)


def load_native_recording(data_root: str, participant: str, device: str, activity: str,
                          config: dict):
    """Load the raw device signal for one activity window (native sampling rate)."""
    events_path = os.path.join(data_root, participant, "Event.csv")
    if not os.path.exists(events_path):
        return None
    events = pd.read_csv(events_path)
    events["datetime"] = pd.to_datetime(events["timestamp"], unit="ms")
    try:
        start, end = activity_window(events, activity)
    except Exception:
        return None
    if pd.isna(start) or pd.isna(end):
        return None

    data = load_device_data(os.path.join(data_root, participant), device, config)
    if "signal" not in data or data["signal"].empty:
        return None
    segment = data["signal"].loc[(data["signal"].index >= start) & (data["signal"].index <= end)]
    if len(segment) < 100:
        return None
    signal_col = config["devices"][device]["signal_col"]
    ppg = np.nan_to_num(segment[signal_col].to_numpy(dtype=float))
    fs = float(config["devices"][device]["fs"])
    return ppg, fs


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline detectors at native sampling rates")
    parser.add_argument("--data-root", default="Dataset")
    parser.add_argument("--cache", default="learning/cache")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--classical", default="paper_results/combined_results.csv")
    parser.add_argument("--out", default="learning/runs/baselines_test.csv")
    parser.add_argument("--split", default="test", choices=["test", "val", "all"])
    args = parser.parse_args()

    config = load_config(args.config)
    manifest = pd.read_csv(os.path.join(args.cache, "manifest.csv"))
    splits = split_participants(manifest["participant"].unique())
    participants = (
        sorted(manifest["participant"].unique()) if args.split == "all" else splits[args.split]
    )
    manifest = manifest[manifest["participant"].isin(participants)]
    classical = pd.read_csv(args.classical) if os.path.exists(args.classical) else pd.DataFrame()
    print(f"{len(manifest)} recordings from {participants}")

    methods = {"neurokit2-elgendi": neurokit2_peaks, "heartpy": heartpy_peaks,
               "threshold-scipy": None}

    rows = []
    for record in tqdm(manifest.to_dict("records"), desc="baselines"):
        loaded = load_native_recording(args.data_root, record["participant"],
                                       record["device"], record["activity"], config)
        if loaded is None:
            continue
        ppg, fs = loaded

        # ECG labels: cache stores 64 Hz sample positions -> native positions.
        try:
            with np.load(os.path.join(args.cache, f"{record['recording']}.npz")) as cached:
                ecg_beats = cached["beats"].astype(float) / 64.0 * fs
        except Exception:
            continue

        device_hr = np.nan
        if not classical.empty:
            match = classical[
                (classical["participant"] == record["participant"])
                & (classical["device"] == record["device"])
                & (classical["activity"] == record["activity"])
            ]
            if not match.empty:
                device_hr = float(match.iloc[0].get("device_hr", np.nan))

        entry = {"meta": record, "ppg": ppg, "beats": ecg_beats}
        for method, function in methods.items():
            if function is None:
                peaks = threshold_peaks(ppg, record["device"], fs, config)
            else:
                peaks = function(ppg, fs)
            curve = np.zeros(len(ppg), dtype=np.float32)
            curve[peaks[peaks < len(curve)]] = 1.0
            metrics = evaluate_recording(curve, entry, config, device_hr,
                                         snap=False, refine=False, fs=fs)
            metrics.pop("recording", None)
            metrics["method"] = method
            metrics["fs"] = fs
            rows.append(metrics)

    frame = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    frame.to_csv(args.out, index=False)
    summary = frame.groupby(["method", "activity", "device"]).agg(
        n=("hr_abs_error", "size"), hr_mae=("hr_abs_error", "mean"),
        recall=("recall", "mean"), precision=("precision", "mean"), f1=("f1", "mean"),
        n_segments=("n_segments", "mean"), rmssd_ratio=("rmssd_ratio", "mean"),
    ).round(2)
    print(summary.to_string())
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
