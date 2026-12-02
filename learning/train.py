"""Train BeatNet on the cached cohort with a participant-wise split.

Validation uses full recordings (not crops) decoded to peaks, so model
selection optimises the same quantities the pipeline is judged on: HR error
and peak-matching F1 against ECG.  Test participants are never touched here.

Usage::

    learning/.venv/bin/python -m learning.train --epochs 60
    learning/.venv/bin/python -m learning.train --max-steps 20 --epochs 1   # smoke test
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from learning.data import FS, CropSampler, load_records, normalise_ppg, split_participants
from learning.model import BeatNet, decode_peaks, predict_probabilities
from src.validation import match_peaks

ORIGIN = pd.Timestamp("2000-01-01")


def hr_from_beats(beats: np.ndarray, fs: float = FS,
                  low: float = 300.0, high: float = 2000.0) -> float:
    """Robust HR (bpm) from a beat series, using in-range IBIs only."""
    if len(beats) < 3:
        return np.nan
    ibis = np.diff(np.asarray(beats, dtype=float)) / fs * 1000.0
    ibis = ibis[(ibis >= low) & (ibis <= high)]
    if len(ibis) < 3:
        return np.nan
    return float(60000.0 / np.median(ibis))


def peak_scores(reference_beats: np.ndarray, detected_samples: np.ndarray,
                fs: float = FS) -> dict:
    """Peak recall/precision/F1 with the pipeline's 0.5 s tolerance."""
    reference_times = ORIGIN + pd.to_timedelta(np.asarray(reference_beats, dtype=float) / fs, unit="s")
    detected_times = ORIGIN + pd.to_timedelta(np.asarray(detected_samples, dtype=float) / fs, unit="s")
    return match_peaks(reference_times, detected_times, tolerance_s=0.5)


@torch.no_grad()
def validate(model: nn.Module, records: list[dict], device: torch.device) -> dict:
    """Decode every validation recording and aggregate HR / peak metrics."""
    model.eval()
    rows = []
    for record in records:
        x = np.vstack([record["ppg"][None, :], record["acc"]])
        x[0] = normalise_ppg(x[0])
        probabilities = predict_probabilities(model, x.astype(np.float32), device)
        peaks = decode_peaks(probabilities, FS)
        scores = peak_scores(record["beats"], peaks, FS)
        hr_reference = hr_from_beats(record["beats"])
        hr_model = hr_from_beats(peaks)
        rows.append({
            "recording": record["meta"]["recording"],
            "activity": record["meta"]["activity"],
            "device": record["meta"]["device"],
            "hr_ecg": hr_reference,
            "hr_model": hr_model,
            "hr_abs_error": abs(hr_model - hr_reference) if np.isfinite(hr_model) else np.nan,
            "recall": scores["recall"],
            "precision": scores["precision"],
            "f1": scores["f1"],
            "n_peaks": len(peaks),
        })
    frame = pd.DataFrame(rows)
    return {
        "hr_mae": float(frame["hr_abs_error"].mean()),
        "hr_median_ae": float(frame["hr_abs_error"].median()),
        "recall": float(frame["recall"].mean()),
        "precision": float(frame["precision"].mean()),
        "f1": float(frame["f1"].mean()),
        "frame": frame,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BeatNet")
    parser.add_argument("--cache", default="learning/cache")
    parser.add_argument("--out", default="learning/runs/beatnet")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--crop-s", type=float, default=15.0)
    parser.add_argument("--crops-per-record", type=int, default=8)
    parser.add_argument("--pos-weight", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--select-metric", default="f1", choices=["f1", "hr_mae"],
                        help="Checkpoint selection metric (F1 keeps beat coverage, which HRV needs)")
    parser.add_argument("--target", default="ppg", choices=["ppg", "ecg"],
                        help="Supervision series: ppg = systolic fiducial (HRV), ecg = R-peak (HR/PMR)")
    parser.add_argument("--max-steps", type=int, default=0, help="Smoke test: stop after N steps")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)

    manifest = pd.read_csv(os.path.join(args.cache, "manifest.csv"))
    participants = sorted(manifest["participant"].unique())
    splits = split_participants(participants)
    print(f"split: train={len(splits['train'])} {splits['train']}")
    print(f"       val={splits['val']}  test={splits['test']} (test held out)")

    train_records = load_records(args.cache, participants=splits["train"])
    val_records = load_records(args.cache, participants=splits["val"])
    print(f"loaded {len(train_records)} train / {len(val_records)} val recordings")

    target_key = "beats_ppg" if args.target == "ppg" else "beats"
    sampler = CropSampler(train_records, crop_s=args.crop_s,
                          crops_per_record=args.crops_per_record, seed=args.seed,
                          target_key=target_key)
    print(f"target supervision: {target_key}")
    model = BeatNet(width=args.width).to(device)
    n_parameters = sum(p.numel() for p in model.parameters())
    print(f"BeatNet width={args.width}: {n_parameters/1e3:.0f}k parameters")

    pos_weight = torch.tensor(args.pos_weight, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.max_steps or int(np.ceil(len(sampler) / args.batch)) * args.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    rng = np.random.default_rng(args.seed)

    history: list[dict] = []
    best_score = -float("inf")
    global_step = 0
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(sampler))
        epoch_losses = []
        progress = tqdm(range(0, len(order), args.batch), desc=f"epoch {epoch}/{args.epochs}",
                        leave=False)
        for start in progress:
            indices = order[start:start + args.batch]
            samples = [sampler.sample(i) for i in indices]
            batch_x = np.stack([sample[0] for sample in samples])
            batch_y = np.stack([sample[1] for sample in samples])
            x = torch.from_numpy(batch_x).to(device)
            y = torch.from_numpy(batch_y).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_losses.append(float(loss.detach()))
            global_step += 1
            progress.set_postfix(loss=f"{np.mean(epoch_losses[-20:]):.4f}")
            if args.max_steps and global_step >= args.max_steps:
                print(f"smoke test: reached {args.max_steps} steps")
                break

        metrics = validate(model, val_records, device)
        record = {
            "epoch": epoch, "loss": float(np.mean(epoch_losses)),
            "hr_mae": metrics["hr_mae"], "recall": metrics["recall"],
            "precision": metrics["precision"], "f1": metrics["f1"],
            "lr": scheduler.get_last_lr()[0], "elapsed_s": time.time() - started,
        }
        history.append(record)
        print(f"epoch {epoch}: loss={record['loss']:.4f} val HR MAE={record['hr_mae']:.1f} bpm "
              f"recall={record['recall']:.1f}% precision={record['precision']:.1f}% f1={record['f1']:.1f}%")

        if args.select_metric == "f1":
            score = metrics["f1"] if np.isfinite(metrics["f1"]) else -np.inf
        else:
            score = -metrics["hr_mae"] if np.isfinite(metrics["hr_mae"]) else -np.inf

        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "epoch": epoch, "val": {k: v for k, v in metrics.items() if k != "frame"}},
                       os.path.join(args.out, "best.pt"))
            metrics["frame"].to_csv(os.path.join(args.out, "best_val_recordings.csv"), index=False)

        pd.DataFrame(history).to_csv(os.path.join(args.out, "history.csv"), index=False)
        if args.max_steps and global_step >= args.max_steps:
            break

    torch.save({"model": model.state_dict(), "args": vars(args), "epoch": args.epochs},
               os.path.join(args.out, "last.pt"))
    with open(os.path.join(args.out, "train_meta.json"), "w", encoding="utf-8") as handle:
        json.dump({"args": vars(args), "splits": splits, "best_score": best_score,
                   "n_parameters": n_parameters}, handle, indent=2)
    print(f"done: best {args.select_metric}={best_score:.2f}, checkpoints in {args.out}")


if __name__ == "__main__":
    main()
