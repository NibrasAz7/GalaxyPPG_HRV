"""Cache loading, windowing, targets and participant-wise splits.

The cache built by :mod:`learning.prepare_data` stores one ``.npz`` per
recording (participant x device x activity) with ``ppg`` ``[n]``, ``acc``
``[4, n]`` and ``beats`` ``[k]`` on a common 64 Hz grid.  The whole cohort is
only ~50 MB of float32 arrays, so everything is kept in RAM.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

FS = 64.0

# Participant-wise split (P01 has no annotations).  Test participants are
# never seen during training or model selection.
VAL_PARTICIPANTS = ("P17", "P18", "P19")
TEST_PARTICIPANTS = ("P20", "P21", "P22", "P23", "P24")


def split_participants(participants) -> dict[str, list[str]]:
    """Split participant IDs into train / val / test (disjoint)."""
    participants = sorted(set(participants))
    val = [p for p in participants if p in VAL_PARTICIPANTS]
    test = [p for p in participants if p in TEST_PARTICIPANTS]
    train = [p for p in participants if p not in val and p not in test]
    return {"train": train, "val": val, "test": test}


def load_records(
    cache_dir: str,
    participants=None,
    devices=None,
    activities=None,
) -> list[dict]:
    """Load selected recordings from the cache into memory."""
    manifest = pd.read_csv(os.path.join(cache_dir, "manifest.csv"))
    if participants is not None:
        manifest = manifest[manifest["participant"].isin(participants)]
    if devices is not None:
        manifest = manifest[manifest["device"].isin(devices)]
    if activities is not None:
        manifest = manifest[manifest["activity"].isin(activities)]

    records: list[dict] = []
    for row in manifest.to_dict("records"):
        path = os.path.join(cache_dir, f"{row['recording']}.npz")
        with np.load(path) as cached:
            beats = cached["beats"].astype(np.float32)
            beats_ppg = (
                cached["beats_ppg"].astype(np.float32)
                if "beats_ppg" in cached.files else beats
            )
            records.append({
                "meta": row,
                "ppg": cached["ppg"].astype(np.float32),
                "acc": cached["acc"].astype(np.float32),
                "beats": beats,
                "beats_ppg": beats_ppg,
            })
    return records


def normalise_ppg(ppg: np.ndarray) -> np.ndarray:
    """Robust per-window scaling of the PPG channel (median and IQR)."""
    median = float(np.median(ppg))
    iqr = float(np.percentile(ppg, 75) - np.percentile(ppg, 25))
    return ((ppg - median) / (iqr + 1e-6)).astype(np.float32)


def _add_gaussian(target: np.ndarray, beats: np.ndarray, sigma: float) -> None:
    radius = int(np.ceil(3.0 * sigma))
    for beat in np.asarray(beats, dtype=float):
        index = int(round(beat))
        lo, hi = max(0, index - radius), min(len(target), index + radius + 1)
        if lo >= hi:
            continue
        grid = np.arange(lo, hi, dtype=np.float32)
        target[lo:hi] = np.maximum(
            target[lo:hi], np.exp(-0.5 * ((grid - beat) / sigma) ** 2)
        )


def gaussian_target(n: int, beats: np.ndarray, fs: float = FS, sigma_s: float = 0.04) -> np.ndarray:
    """Smooth beat impulses into a Gaussian target curve for BCE training."""
    target = np.zeros(n, dtype=np.float32)
    if len(beats):
        _add_gaussian(target, beats, sigma_s * fs)
    return target


def weighted_target(n: int, beats_ppg: np.ndarray, beats_ecg: np.ndarray,
                    fs: float = FS, sigma_ppg_s: float = 0.04,
                    sigma_ecg_s: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    """Two-tier target kept for reference (not used by the default training).

    Mixing precise PPG kernels with weak ECG anchors was evaluated and
    rejected: down-weighting the negatives around unknown beats made the model
    over-detect (precision 78 %), so the two label sets are trained as separate
    variants instead (``--target ppg|ecg``).
    """
    target = np.zeros(n, dtype=np.float32)
    weight = np.ones(n, dtype=np.float32)
    _add_gaussian(target, beats_ppg, sigma_ppg_s * fs)
    _add_gaussian(target, beats_ecg, sigma_ecg_s * fs)
    return target, weight


def make_input(ppg_crop: np.ndarray, acc_crop: np.ndarray) -> np.ndarray:
    """Stack normalised PPG and the four accelerometer channels → ``[5, L]``."""
    return np.vstack([normalise_ppg(ppg_crop)[None, :], acc_crop]).astype(np.float32)


class CropSampler:
    """Random training crops drawn from the in-memory recordings.

    ``target_key`` selects the supervision series: ``"beats_ppg"`` teaches the
    PPG systolic fiducial point (needed for HRV agreement) while ``"beats"``
    teaches ECG beat occurrence (better HR/PMR under severe motion, where the
    PPG fiducial point is often not identifiable).
    """

    def __init__(self, records: list[dict], crop_s: float = 15.0,
                 crops_per_record: int = 8, fs: float = FS, seed: int = 0,
                 target_key: str = "beats_ppg"):
        self.records = records
        self.length = int(round(crop_s * fs))
        self.crops_per_record = crops_per_record
        self.fs = fs
        self.seed = seed
        self.target_key = target_key

    def __len__(self) -> int:
        return len(self.records) * self.crops_per_record

    def sample(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        record = self.records[index // self.crops_per_record]
        rng = np.random.default_rng((self.seed, index))
        n = len(record["ppg"])
        length = min(self.length, n)
        if n <= length:
            start = 0
        else:
            start = int(rng.integers(0, n - length + 1))
        sl = slice(start, start + length)
        x = make_input(record["ppg"][sl], record["acc"][:, sl])
        beats = record.get(self.target_key, record["beats"]) - start
        beats = beats[(beats >= 0) & (beats < length)]
        y = gaussian_target(length, beats, self.fs)
        return x, y
