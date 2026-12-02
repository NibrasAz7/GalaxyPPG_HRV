#!/usr/bin/env python
"""Merge the classical pipeline and learned-detector results into one table.

Restricts the classical pipeline rows to the test participants used by the
learned models, so all methods are compared on identical held-out recordings.

Usage::

    learning/.venv/bin/python -m learning.compare
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

from learning.data import TEST_PARTICIPANTS


def summarise(frame: pd.DataFrame, method: str) -> pd.DataFrame:
    summary = frame.groupby(["activity", "device"]).agg(
        n=("hr_error", "size"),
        hr_mae=("hr_error", "mean"),
        recall=("recall", "mean"),
        precision=("precision", "mean"),
        f1=("f1", "mean"),
        n_segments=("n_segments", "mean"),
        rmssd_ratio=("rmssd_ratio", "mean"),
    ).reset_index()
    summary.insert(0, "method", method)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare classical and learned detectors")
    parser.add_argument("--classical", default="paper_results/combined_results.csv")
    parser.add_argument("--beatnet-ppg", default="learning/runs/beatnet_ppg/test_metrics.csv")
    parser.add_argument("--beatnet-ecg", default="learning/runs/beatnet_ecg/test_metrics.csv")
    parser.add_argument("--baselines", default="learning/runs/baselines_test.csv")
    parser.add_argument("--out", default="learning/runs/comparison_test.csv")
    args = parser.parse_args()

    frames = []

    classical = pd.read_csv(args.classical)
    classical = classical[
        classical["participant"].isin(TEST_PARTICIPANTS)
        & classical["device"].isin(["E4", "GalaxyWatch"])
    ].rename(columns={
        "hr_error_vs_ecg": "hr_error",
        "pmr_recall_vs_ecg": "recall",
        "pmr_precision_vs_ecg": "precision",
        "pmr_f1_vs_ecg": "f1",
        "rmssd_ratio_vs_ecg": "rmssd_ratio",
    })
    classical["n_segments"] = classical["n_segments"].fillna(0)
    frames.append(summarise(classical, "classical-pipeline"))

    motion = classical[["participant", "device", "activity", "motion_level"]]
    variants = {}
    for path, method in [(args.beatnet_ppg, "beatnet-ppg"), (args.beatnet_ecg, "beatnet-ecg")]:
        if os.path.exists(path):
            frame = pd.read_csv(path).rename(columns={"hr_abs_error": "hr_error"})
            frame = frame.drop(columns=["motion_level"], errors="ignore")
            frame = frame.merge(motion, on=["participant", "device", "activity"], how="left")
            variants[method] = frame
            frames.append(summarise(frame, method))

    # Principled rule, fixed in advance: under severe motion the PPG systolic
    # fiducial is often not identifiable (label coverage drops to ~75 %), so
    # the occurrence model (BeatNet-ecg) is used; otherwise the fiducial-
    # consistent model (BeatNet-ppg) is used.
    if "beatnet-ppg" in variants and "beatnet-ecg" in variants:
        ppg_frame = variants["beatnet-ppg"].copy()
        ecg_frame = variants["beatnet-ecg"].copy()
        severe = ppg_frame["motion_level"] == "severe"
        for column in ("hr_error", "recall", "precision", "f1", "n_segments", "rmssd_ratio"):
            ppg_frame.loc[severe, column] = ecg_frame.loc[severe, column].to_numpy()
        ppg_frame["method"] = "beatnet-adaptive"
        frames.append(summarise(ppg_frame, "beatnet-adaptive"))

    if os.path.exists(args.baselines):
        base = pd.read_csv(args.baselines).rename(columns={"hr_abs_error": "hr_error"})
        for method, group in base.groupby("method"):
            frames.append(summarise(group, method))

    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(args.out, index=False)
    overall = combined.groupby(["method", "device"]).agg(
        hr_mae=("hr_mae", "mean"), recall=("recall", "mean"),
        n_segments=("n_segments", "mean"), rmssd_ratio=("rmssd_ratio", "mean"),
    ).round(2)
    print(combined.round(2).to_string(index=False))
    print("\n=== overall by method x device ===")
    print(overall.to_string())
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
