#!/usr/bin/env python
"""Build the aligned PPG + ACC + ECG window cache for the learned beat detector.

Each recording (participant x device x activity) becomes one ``.npz`` under
``learning/cache``:

    ppg    float32[n]     PPG/BVP resampled to ``--fs`` (default 64 Hz)
    acc    float32[4, n]  x, y, z and magnitude (g), resampled to ``--fs``
    beats  float32[k]     ECG beat positions in samples on the same grid

Beat labels come from the Polar H10 IBI file (device-reported R-peak
timestamps), which is independent of the pipeline's own ECG peak chain.
A manifest CSV records the inventory for train/val/test splitting.

Usage::

    .venv/bin/python learning/prepare_data.py --data-root Dataset
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import timedelta

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scipy.signal import butter, filtfilt  # noqa: E402

from src.data_loader import load_device_data  # noqa: E402
from src.utils import load_config  # noqa: E402

logger = logging.getLogger("prepare_data")

PPG_DEVICES = ["E4", "GalaxyWatch"]


def ppg_peak_labels(ppg: np.ndarray, ecg_beats: np.ndarray, fs: float,
                    min_delay_s: float = 0.05, max_delay_s: float = 0.45) -> np.ndarray:
    """Systolic-peak labels for every ECG beat, taken from the PPG itself.

    Pulse transit time varies beat to beat, so an ECG R-peak cannot be
    localised in the PPG.  For each ECG beat the local maximum of the
    band-passed PPG inside the plausible transit window is used instead; this
    gives the model a consistent morphological fiducial point (the same one
    the classical pipeline detects), which is what HRV/ RMSSD agreement needs.
    """
    if len(ppg) < int(2 * fs) or len(ecg_beats) == 0:
        return np.array([], dtype=np.float32)

    nyquist = fs / 2.0
    b, a = butter(4, [0.5 / nyquist, 4.0 / nyquist], btype="band")
    filtered = filtfilt(b, a, np.asarray(ppg, dtype=float))

    labels: list[float] = []
    for beat in np.asarray(ecg_beats, dtype=float):
        lo = int(round(beat + min_delay_s * fs))
        hi = int(round(beat + max_delay_s * fs)) + 1
        lo, hi = max(0, lo), min(len(filtered), hi)
        if hi - lo < 3:
            continue
        index = lo + int(np.argmax(filtered[lo:hi]))
        if 0 < index < len(filtered) - 1:
            y0, y1, y2 = filtered[index - 1], filtered[index], filtered[index + 1]
            denominator = y0 - 2.0 * y1 + y2
            offset = 0.5 * (y0 - y2) / denominator if denominator != 0 else 0.0
            labels.append(index + float(np.clip(offset, -0.5, 0.5)))
        else:
            labels.append(float(index))

    labels = np.sort(np.asarray(labels, dtype=float))
    if len(labels) < 2:
        return np.array([], dtype=np.float32)
    # Drop labels closer than 250 ms (two beats sharing one systolic peak).
    keep = np.ones(len(labels), dtype=bool)
    for i in range(1, len(labels)):
        if labels[i] - labels[i - 1] < 0.25 * fs:
            keep[i] = False
    return labels[keep].astype(np.float32)


def activity_window(events: pd.DataFrame, activity: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the ENTER/EXIT window of one activity from Event.csv."""
    session = events[events["session"] == activity]
    enter = session[session["status"] == "ENTER"]["datetime"].min()
    exit_ = session[session["status"] == "EXIT"]["datetime"].max()
    return enter, exit_


def resample_to_grid(values: np.ndarray, times_s: np.ndarray, fs: float, n: int) -> np.ndarray:
    """Linear-interpolate ``values`` onto a uniform ``fs`` grid of length ``n``."""
    grid = np.arange(n, dtype=np.float64) / fs
    return np.interp(grid, times_s, values).astype(np.float32)


def load_ecg_beats(participant_dir: str, start: pd.Timestamp, end: pd.Timestamp, config: dict) -> np.ndarray:
    """Beat times (seconds after ``start``) from the Polar H10 IBI file."""
    path = os.path.join(participant_dir, "PolarH10", "IBI.csv")
    if not os.path.exists(path):
        return np.array([], dtype=np.float32)
    ibi = pd.read_csv(path)
    if "phoneTimestamp" not in ibi.columns or "duration" not in ibi.columns:
        return np.array([], dtype=np.float32)
    times = pd.to_datetime(ibi["phoneTimestamp"], unit="ms") - timedelta(hours=9)
    durations = ibi["duration"].astype(float).to_numpy()
    low, high = config["processing"]["ibi_range"]
    keep = (durations >= low) & (durations <= high)
    times = times[keep]
    times = times[(times >= start) & (times <= end)]
    return np.array([(t - start).total_seconds() for t in times], dtype=np.float32)


def build_recording(
    data_root: str,
    participant: str,
    device: str,
    activity: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    config: dict,
    fs: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Load and align one recording; return ``(ppg, acc, beats)`` or ``None``."""
    participant_dir = os.path.join(data_root, participant)
    data = load_device_data(participant_dir, device, config)
    if "signal" not in data or data["signal"].empty:
        return None

    signal = data["signal"]
    signal = signal.loc[(signal.index >= start) & (signal.index <= end)]
    if len(signal) < 5 * fs:
        return None

    signal_col = config["devices"][device]["signal_col"]
    values = np.nan_to_num(signal[signal_col].to_numpy(dtype=float))
    times = (signal.index - start).total_seconds().to_numpy()
    n = int(np.floor(times[-1] * fs)) + 1
    if n < 5 * fs:
        return None
    ppg = resample_to_grid(values, times, fs, n)

    acc = np.zeros((4, n), dtype=np.float32)
    acc_df = data.get("acc", pd.DataFrame())
    if not acc_df.empty:
        acc_df = acc_df.loc[(acc_df.index >= start) & (acc_df.index <= end)]
        if len(acc_df) > 1:
            acc_times = (acc_df.index - start).total_seconds().to_numpy()
            for index, column in enumerate(("acc_x_g", "acc_y_g", "acc_z_g")):
                if column in acc_df.columns:
                    axis = np.nan_to_num(acc_df[column].to_numpy(dtype=float))
                    acc[index] = resample_to_grid(axis, acc_times, fs, n)
            acc[3] = np.sqrt(np.sum(acc[:3] ** 2, axis=0))

    beats_s = load_ecg_beats(participant_dir, start, end, config)
    beats = beats_s * fs
    beats = beats[(beats >= 0) & (beats < n)].astype(np.float32)
    beats_ppg = ppg_peak_labels(ppg, beats, fs)
    return ppg, acc, beats, beats_ppg


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the learned-detector data cache")
    parser.add_argument("--data-root", default="Dataset")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out", default="learning/cache")
    parser.add_argument("--fs", type=float, default=64.0, help="Common resampling rate (Hz)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Reuse recordings already present in the cache (validated on load)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    config = load_config(args.config)
    os.makedirs(args.out, exist_ok=True)
    activities = config.get("activities", ["baseline", "keyboard-typing", "rest-1", "walking", "jogging"])

    participants = sorted(
        entry.name for entry in os.scandir(args.data_root)
        if entry.is_dir() and entry.name.startswith("P") and entry.name[1:].isdigit()
    )

    rows: list[dict] = []
    for participant in participants:
        events_path = os.path.join(args.data_root, participant, "Event.csv")
        if not os.path.exists(events_path):
            logger.warning("%s: no Event.csv — skipped", participant)
            continue
        events = pd.read_csv(events_path)
        events["datetime"] = pd.to_datetime(events["timestamp"], unit="ms")

        for activity in activities:
            try:
                start, end = activity_window(events, activity)
            except Exception:
                logger.warning("%s/%s: no event window", participant, activity)
                continue
            if pd.isna(start) or pd.isna(end):
                continue
            for device in PPG_DEVICES:
                name = f"{participant}_{device}_{activity}"
                path = os.path.join(args.out, f"{name}.npz")
                if args.skip_existing and os.path.exists(path):
                    try:
                        with np.load(path) as cached:
                            n_cached = int(len(cached["ppg"]))
                            n_beats = int(len(cached["beats"]))
                            n_beats_ppg = int(len(cached["beats_ppg"]))
                            if cached["acc"].shape != (4, n_cached):
                                raise ValueError("acc shape mismatch")
                        rows.append({
                            "recording": name, "participant": participant, "device": device,
                            "activity": activity, "fs": args.fs, "n_samples": n_cached,
                            "duration_s": round(n_cached / args.fs, 2), "n_beats": n_beats,
                            "n_beats_ppg": n_beats_ppg,
                        })
                        logger.info("%s: cached (%.0f s, %d beats, %d PPG labels)",
                                    name, n_cached / args.fs, n_beats, n_beats_ppg)
                        continue
                    except Exception as exc:  # corrupt/partial/stale file
                        logger.warning("%s: cache invalid (%s) — rebuilding", name, exc)
                        os.remove(path)

                built = build_recording(args.data_root, participant, device, activity,
                                        start, end, config, args.fs)
                if built is None:
                    logger.warning("%s/%s/%s: no usable data", participant, device, activity)
                    continue
                ppg, acc, beats, beats_ppg = built
                np.savez_compressed(path, ppg=ppg, acc=acc, beats=beats, beats_ppg=beats_ppg)
                rows.append({
                    "recording": name, "participant": participant, "device": device,
                    "activity": activity, "fs": args.fs, "n_samples": int(len(ppg)),
                    "duration_s": round(len(ppg) / args.fs, 2), "n_beats": int(len(beats)),
                    "n_beats_ppg": int(len(beats_ppg)),
                })
                logger.info("%s: %.0f s, %d beats, %d PPG labels",
                            name, len(ppg) / args.fs, len(beats), len(beats_ppg))

    manifest = pd.DataFrame(rows)
    manifest_path = os.path.join(args.out, "manifest.csv")
    manifest.to_csv(manifest_path, index=False)
    with open(os.path.join(args.out, "cache_meta.json"), "w", encoding="utf-8") as handle:
        json.dump({"fs": args.fs, "activities": activities, "n_recordings": len(manifest)}, handle, indent=2)
    logger.info("Wrote %d recordings → %s", len(manifest), manifest_path)


if __name__ == "__main__":
    main()
