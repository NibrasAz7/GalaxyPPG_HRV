#!/usr/bin/env python
"""Paired significance tests for the detector comparison (contribution 5).

Aligns every method on the same held-out test recordings and compares
BeatNet-adaptive against the classical pipeline, NeuroKit2, HeartPy and the
single-threshold detector with Wilcoxon signed-rank tests, matched-pairs
rank-biserial effect sizes and Benjamini-Hochberg correction.

Usage::

    learning/.venv/bin/python -m learning.method_stats
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from learning.data import TEST_PARTICIPANTS

# metric -> "lower" (smaller is better), "higher" (larger is better) or
# "unity" (closer to 1 is better)
METRICS = {
    "hr_error": "lower",
    "recall": "higher",
    "f1": "higher",
    "n_segments": "higher",
    "rmssd_ratio": "unity",
}
PPG = ["E4", "GalaxyWatch"]


def rank_biserial(differences: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation from signed differences."""
    nonzero = differences[differences != 0]
    if len(nonzero) == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero))
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    total = positive + negative
    return (positive - negative) / total if total > 0 else 0.0


def orient(values: np.ndarray, direction: str) -> np.ndarray:
    """Map a metric to a 'higher is better' orientation for effect signs."""
    values = np.asarray(values, dtype=float)
    if direction == "lower":
        return -values
    if direction == "unity":
        return -np.abs(values - 1.0)
    return values


def load_frames(classical_path: str, ppg_path: str, ecg_path: str, baselines_path: str):
    frames: dict[str, pd.DataFrame] = {}

    classical = pd.read_csv(classical_path)
    classical = classical[
        classical["participant"].isin(TEST_PARTICIPANTS) & classical["device"].isin(PPG)
    ].rename(columns={
        "hr_error_vs_ecg": "hr_error", "pmr_recall_vs_ecg": "recall",
        "pmr_f1_vs_ecg": "f1", "rmssd_ratio_vs_ecg": "rmssd_ratio",
    })
    frames["classical-pipeline"] = classical[
        ["participant", "device", "activity", "motion_level", *METRICS]
    ]

    variant_frames = {}
    for path, method in [(ppg_path, "beatnet-ppg"), (ecg_path, "beatnet-ecg")]:
        frame = pd.read_csv(path).rename(columns={"hr_abs_error": "hr_error"})
        frame = frame.drop(columns=["motion_level"], errors="ignore").merge(
            classical[["participant", "device", "activity", "motion_level"]],
            on=["participant", "device", "activity"], how="left",
        )
        variant_frames[method] = frame

    if "beatnet-ppg" in variant_frames and "beatnet-ecg" in variant_frames:
        adaptive = variant_frames["beatnet-ppg"].copy()
        severe = adaptive["motion_level"] == "severe"
        for metric in METRICS:
            adaptive.loc[severe, metric] = variant_frames["beatnet-ecg"].loc[severe, metric].to_numpy()
        frames["beatnet-adaptive"] = adaptive[
            ["participant", "device", "activity", "motion_level", *METRICS]
        ]

    if os.path.exists(baselines_path):
        baselines = pd.read_csv(baselines_path).rename(columns={"hr_abs_error": "hr_error"})
        for method, group in baselines.groupby("method"):
            frames[method] = group[["participant", "device", "activity", *METRICS]]

    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired method comparison statistics")
    parser.add_argument("--classical", default="paper_results/combined_results.csv")
    parser.add_argument("--beatnet-ppg", default="learning/runs/beatnet_ppg/test_metrics.csv")
    parser.add_argument("--beatnet-ecg", default="learning/runs/beatnet_ecg/test_metrics.csv")
    parser.add_argument("--baselines", default="learning/runs/baselines_test.csv")
    parser.add_argument("--reference", default="beatnet-adaptive")
    parser.add_argument("--out", default="learning/runs/method_stats.csv")
    args = parser.parse_args()

    frames = load_frames(args.classical, args.beatnet_ppg, args.beatnet_ecg, args.baselines)
    if args.reference not in frames:
        raise SystemExit(f"reference method {args.reference!r} not found in {list(frames)}")

    keys = ["participant", "device", "activity"]
    reference = frames[args.reference].set_index(keys)

    rows = []
    for method, frame in frames.items():
        if method == args.reference:
            continue
        other = frame.set_index(keys)
        joined = reference.join(other, lsuffix="_ref", rsuffix="_cmp", how="inner")
        for metric, direction in METRICS.items():
            if f"{metric}_ref" not in joined or f"{metric}_cmp" not in joined:
                continue
            a = joined[f"{metric}_ref"].to_numpy(dtype=float)
            b = joined[f"{metric}_cmp"].to_numpy(dtype=float)
            valid = np.isfinite(a) & np.isfinite(b)
            a, b = a[valid], b[valid]
            if len(a) < 5:
                continue
            differences = orient(a, direction) - orient(b, direction)
            try:
                _, p_value = wilcoxon(a, b, zero_method="wilcox")
            except ValueError:
                p_value = np.nan
            rows.append({
                "metric": metric,
                "comparison": f"{args.reference} vs {method}",
                "n_pairs": len(a),
                "median_ref": float(np.median(a)),
                "median_cmp": float(np.median(b)),
                "median_difference": float(np.median(a - b)),
                "rank_biserial": rank_biserial(differences),
                "p_value": float(p_value),
            })

    table = pd.DataFrame(rows)
    table["p_adj_bh"] = np.nan
    for _metric, group in table.groupby("metric"):
        order = group["p_value"].sort_values().index
        m = len(order)
        adjusted = np.minimum.accumulate(
            (group.loc[order, "p_value"].to_numpy() * m / np.arange(1, m + 1))[::-1]
        )[::-1]
        table.loc[order, "p_adj_bh"] = np.clip(adjusted, 0, 1)

    table = table.sort_values(["metric", "p_adj_bh"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.round(4).to_string(index=False))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
