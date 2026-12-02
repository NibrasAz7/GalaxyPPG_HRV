"""Evaluate a trained BeatNet checkpoint against ECG and the classical pipeline.

Reports, per recording: HR error versus the ECG label series, peak matching
(recall/precision/F1, 0.5 s tolerance), and HRV agreement computed with the
same ``src.hrv_metrics`` machinery the pipeline uses, so the learned detector
can be compared like-for-like on the held-out participants.

Usage::

    learning/.venv/bin/python -m learning.evaluate
    learning/.venv/bin/python -m learning.evaluate --split val --neurokit2
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, filtfilt
from tqdm import tqdm

from learning.data import FS, load_records, normalise_ppg, split_participants
from learning.model import BeatNet, decode_peaks, predict_probabilities
from learning.train import hr_from_beats, peak_scores
from src.hrv_metrics import aggregate_hrv_metrics, build_nn_segments, calculate_ibi
from src.peak_detection import refine_peaks_parabolic
from src.utils import load_config

ORIGIN = pd.Timestamp("2000-01-01")


def hrv_from_beats(beats: np.ndarray, config: dict, reference_hr: float = np.nan,
                   fs: float = FS) -> dict:
    """Run the pipeline's IBI/segmentation/HRV chain on a beat series."""
    positions = np.asarray(beats, dtype=float)
    if len(positions) < 5:
        return {"n_segments": 0, "rmssd": np.nan, "sdnn": np.nan, "mean_nn": np.nan}
    peak_times = ORIGIN + pd.to_timedelta(positions / fs, unit="s")
    ibis = calculate_ibi(positions, fs)
    segments, reasons = build_nn_segments(ibis, peak_times, config, reference_hr=reference_hr)
    metrics = aggregate_hrv_metrics(segments, reasons, config)
    metrics["n_segments"] = len(segments)
    return metrics


def snap_to_ppg(peaks: np.ndarray, ppg: np.ndarray, fs: float = FS,
                search_s: float = 0.20) -> np.ndarray:
    """Pin each detected beat to the local PPG systolic peak.

    The model is trained on ECG R-peak times, but a PPG beat cannot predict
    the R-peak instant precisely: pulse transit time varies beat to beat, so
    raw model positions carry ~200 ms of jitter that destroys RMSSD.  Snapping
    to the systolic maximum inside a +/-200 ms window restores a consistent
    fiducial point (the same one the classical pipeline uses), with parabolic
    refinement for sub-sample precision.
    """
    if len(peaks) == 0:
        return np.asarray(peaks, dtype=float)
    nyquist = fs / 2.0
    b, a = butter(4, [0.5 / nyquist, 4.0 / nyquist], btype="band")
    filtered = filtfilt(b, a, np.asarray(ppg, dtype=float))
    window = int(round(search_s * fs))

    positions = []
    for peak in np.asarray(peaks, dtype=int):
        lo = max(0, peak - window)
        hi = min(len(filtered), peak + window + 1)
        if hi <= lo:
            positions.append(float(peak))
            continue
        index = lo + int(np.argmax(filtered[lo:hi]))
        if 0 < index < len(filtered) - 1:
            y0, y1, y2 = filtered[index - 1], filtered[index], filtered[index + 1]
            denominator = y0 - 2.0 * y1 + y2
            offset = 0.5 * (y0 - y2) / denominator if denominator != 0 else 0.0
            positions.append(index + float(np.clip(offset, -0.5, 0.5)))
        else:
            positions.append(float(index))

    # Enforce a minimum separation after snapping (duplicates otherwise
    # produce zero-length intervals).
    positions = np.sort(np.asarray(positions, dtype=float))
    keep = np.ones(len(positions), dtype=bool)
    for i in range(1, len(positions)):
        if positions[i] - positions[i - 1] < 0.25 * fs:
            keep[i] = False
    return positions[keep]


def evaluate_recording(probabilities: np.ndarray, record: dict, config: dict,
                       device_hr: float, refine: bool = True,
                       snap: bool = True, fs: float = FS) -> dict:
    """Metrics for one decoded probability curve.

    Peaks are optionally snapped to the PPG systolic peak and refined to
    sub-sample precision, mirroring the pipeline's fiducial point; without
    that, transit-time jitter inflates RMSSD by an order of magnitude.

    ``fs`` is the sampling rate of ``probabilities``/``record`` so that
    baselines can be evaluated at each device's native rate instead of the
    64 Hz learned-detector grid.
    """
    peaks = decode_peaks(probabilities, fs)
    if snap and len(peaks):
        detected = snap_to_ppg(peaks, record["ppg"], fs)
    elif refine and len(peaks):
        detected = refine_peaks_parabolic(probabilities.astype(float), peaks)
    else:
        detected = peaks.astype(float)
    scores = peak_scores(record["beats"], detected, fs)
    hr_model = hr_from_beats(detected, fs)
    hr_ecg = hr_from_beats(record["beats"], fs)
    model_hrv = hrv_from_beats(detected, config, reference_hr=device_hr, fs=fs)
    ecg_hrv = hrv_from_beats(record["beats"], config, reference_hr=device_hr, fs=fs)

    def ratio(key):
        denominator = ecg_hrv.get(key, np.nan)
        numerator = model_hrv.get(key, np.nan)
        if np.isfinite(denominator) and denominator not in (0, None):
            return float(numerator / denominator) if np.isfinite(numerator) else np.nan
        return np.nan

    return {
        "recording": record["meta"]["recording"],
        "participant": record["meta"]["participant"],
        "device": record["meta"]["device"],
        "activity": record["meta"]["activity"],
        "motion_level": record["meta"].get("motion_level", np.nan),
        "hr_ecg": hr_ecg, "hr_model": hr_model,
        "hr_abs_error": abs(hr_model - hr_ecg) if np.isfinite(hr_model) else np.nan,
        "recall": scores["recall"], "precision": scores["precision"], "f1": scores["f1"],
        "peak_offset_ms": scores["median_absolute_offset_ms"],
        "n_peaks": len(peaks),
        "n_segments": model_hrv.get("n_segments", 0),
        "ecg_n_segments": ecg_hrv.get("n_segments", 0),
        "rmssd": model_hrv.get("rmssd", np.nan), "ecg_rmssd": ecg_hrv.get("rmssd", np.nan),
        "sdnn": model_hrv.get("sdnn", np.nan), "ecg_sdnn": ecg_hrv.get("sdnn", np.nan),
        "rmssd_ratio": ratio("rmssd"), "sdnn_ratio": ratio("sdnn"),
        "mean_nn_error": (
            model_hrv.get("mean_nn", np.nan) - ecg_hrv.get("mean_nn", np.nan)
            if np.isfinite(model_hrv.get("mean_nn", np.nan)) else np.nan
        ),
    }


def neurokit2_probabilities(ppg: np.ndarray, fs: float) -> np.ndarray:
    """Elgendi peak positions from NeuroKit2 expressed as a 0/1 curve."""
    import neurokit2 as nk

    try:
        _, info = nk.ppg_peaks(pd.Series(ppg), sampling_rate=int(round(fs)), method="elgendi")
        peaks = np.asarray(info["PPG_Peaks"], dtype=int)
    except Exception:
        peaks = np.array([], dtype=int)
    curve = np.zeros(len(ppg), dtype=np.float32)
    curve[peaks[peaks < len(curve)]] = 1.0
    return curve


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BeatNet on held-out participants")
    parser.add_argument("--checkpoint", default="learning/runs/beatnet/best.pt")
    parser.add_argument("--cache", default="learning/cache")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--classical", default="paper_results/combined_results.csv")
    parser.add_argument("--out", default="learning/runs/beatnet/test_metrics.csv")
    parser.add_argument("--split", default="test", choices=["test", "val", "train", "all"])
    parser.add_argument("--neurokit2", action="store_true",
                        help="Also evaluate NeuroKit2 on the 64 Hz learned grid; for the "
                             "manuscript comparison use learning.baselines instead, which "
                             "runs every baseline at the device's native rate")
    parser.add_argument("--no-refine", action="store_true",
                        help="Disable sub-sample peak refinement (for ablation)")
    parser.add_argument("--no-snap", action="store_true",
                        help="Disable systolic-peak snapping (for ablation)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = BeatNet(width=checkpoint["args"]["width"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(f"loaded {args.checkpoint} (epoch {checkpoint.get('epoch')}, "
          f"val HR MAE {checkpoint.get('val', {}).get('hr_mae', float('nan')):.2f} bpm)")

    manifest = pd.read_csv(os.path.join(args.cache, "manifest.csv"))
    splits = split_participants(manifest["participant"].unique())
    if args.split == "all":
        participants = sorted(manifest["participant"].unique())
    else:
        participants = splits[args.split]
    records = load_records(args.cache, participants=participants)
    print(f"evaluating {len(records)} recordings from {args.split} participants: {participants}")

    classical = pd.read_csv(args.classical) if os.path.exists(args.classical) else pd.DataFrame()
    rows = []
    for record in tqdm(records, desc="evaluate"):
        meta = record["meta"]
        x = np.vstack([record["ppg"][None, :], record["acc"]]).astype(np.float32)
        x[0] = normalise_ppg(x[0])
        probabilities = predict_probabilities(model, x, device)

        device_hr = np.nan
        if not classical.empty:
            match = classical[
                (classical["participant"] == meta["participant"])
                & (classical["device"] == meta["device"])
                & (classical["activity"] == meta["activity"])
            ]
            if not match.empty and "device_hr" in match.columns:
                device_hr = float(match.iloc[0]["device_hr"])

        row = evaluate_recording(probabilities, record, config, device_hr,
                                 refine=not args.no_refine, snap=not args.no_snap)

        if not classical.empty and not match.empty:
            reference = match.iloc[0]
            row["pipeline_hr_error"] = reference.get("hr_error_vs_ecg", np.nan)
            row["pipeline_recall"] = reference.get("pmr_recall_vs_ecg", np.nan)
            row["pipeline_f1"] = reference.get("pmr_f1_vs_ecg", np.nan)
            row["pipeline_n_segments"] = reference.get("n_segments", np.nan)
            row["pipeline_rmssd_ratio"] = reference.get("rmssd_ratio_vs_ecg", np.nan)
            row["pipeline_sdnn_ratio"] = reference.get("sdnn_ratio_vs_ecg", np.nan)
            row["pipeline_device_hr"] = reference.get("device_hr", np.nan)
            row["pipeline_ecg_hr"] = reference.get("ecg_hr", np.nan)

        if args.neurokit2:
            nk_curve = neurokit2_probabilities(record["ppg"], FS)
            row["nk_hr_error"] = abs(hr_from_beats(np.flatnonzero(nk_curve)) - row["hr_ecg"])
            nk_scores = peak_scores(record["beats"], np.flatnonzero(nk_curve), FS)
            row["nk_recall"] = nk_scores["recall"]
            row["nk_f1"] = nk_scores["f1"]
            nk_hrv = hrv_from_beats(np.flatnonzero(nk_curve), config, reference_hr=device_hr)
            row["nk_n_segments"] = nk_hrv.get("n_segments", 0)

        rows.append(row)

    frame = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    frame.to_csv(args.out, index=False)

    print("\n=== per device x activity ===")
    summary = frame.groupby(["activity", "device"]).agg(
        n=("hr_abs_error", "size"),
        hr_mae=("hr_abs_error", "mean"),
        recall=("recall", "mean"), precision=("precision", "mean"), f1=("f1", "mean"),
        n_segments=("n_segments", "mean"), rmssd_ratio=("rmssd_ratio", "mean"),
        pipeline_hr_mae=("pipeline_hr_error", "mean"),
        pipeline_recall=("pipeline_recall", "mean"),
        pipeline_segments=("pipeline_n_segments", "mean"),
    ).round(2)
    print(summary.to_string())

    print("\n=== overall by device ===")
    overall = frame.groupby("device").agg(
        n=("hr_abs_error", "size"),
        hr_mae=("hr_abs_error", "mean"), median_ae=("hr_abs_error", "median"),
        recall=("recall", "mean"), precision=("precision", "mean"), f1=("f1", "mean"),
        n_segments=("n_segments", "mean"), rmssd_ratio=("rmssd_ratio", "mean"),
        pipeline_hr_mae=("pipeline_hr_error", "mean"),
        pipeline_recall=("pipeline_recall", "mean"),
        pipeline_segments=("pipeline_n_segments", "mean"),
    ).round(2)
    print(overall.to_string())
    overall.to_csv(args.out.replace(".csv", "_summary.csv"))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
