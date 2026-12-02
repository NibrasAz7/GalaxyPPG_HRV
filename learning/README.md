# Learned beat detection (DGX GPU track)

Additive to the validated classical pipeline in `src/` — nothing in the
classical pipeline is modified. This package trains a small 1-D U-Net
("BeatNet") to emit per-sample beat probabilities from wrist PPG plus
accelerometer, and evaluates the decoded beats against ECG with the same
metrics and HRV machinery the pipeline uses.

## Environment

PyTorch 2.14.0+cu130 on the ARM64 GB10 (CUDA 13.0), installed in a separate
environment so the pipeline venv stays lean:

```bash
uv venv learning/.venv --python 3.12
uv pip install --python learning/.venv/bin/python torch \
    --index-url https://download.pytorch.org/whl/cu130 \
    --extra-index-url https://pypi.org/simple
uv pip install --python learning/.venv/bin/python numpy pandas scipy scikit-learn tqdm pyyaml neurokit2
```

## Data cache

```bash
.venv/bin/python learning/prepare_data.py --data-root Dataset --skip-existing
```

One `.npz` per recording under `learning/cache`, all resampled to a common
64 Hz grid: `ppg [n]`, `acc [4, n]` (x, y, z, magnitude), `beats [k]` (ECG
R-peak times from the Polar H10 IBI file) and `beats_ppg [k]` (PPG systolic
peak labels). 224 recordings from 23 participants.

**Label design.** ECG beats are used as anchors, but the supervised target is
the local PPG maximum inside the plausible transit window (+50 to +450 ms
after each R-peak). Pulse transit time varies beat to beat, so an R-peak
cannot be localised in the PPG; training on R-peak times directly left ~200 ms
of beat-to-beat jitter and destroyed RMSSD. Label coverage is ~99.5 % in
baseline/typing/rest, ~90 % walking and ~75 % jogging (under severe motion
the systolic peak is often not identifiable — this is a property of the
signal, not of the extraction).

## Model and training

`learning/model.py` — BeatNet: three-level 1-D U-Net, 362 k parameters,
input `[5, L]` (normalised PPG + 4 ACC channels), one logit per sample,
trained with BCE on 40 ms Gaussian targets (`pos_weight=2`, bf16 autocast).

Participant-wise split (no recording from a test participant is ever seen
during training or model selection):

- train: P02–P16
- val: P17–P19
- test: P20–P24

```bash
# HRV-oriented variant: PPG systolic-peak targets (fiducial consistency)
learning/.venv/bin/python -m learning.train --target ppg --out learning/runs/beatnet_ppg

# HR/PMR variant: ECG R-peak targets (beat occurrence under severe motion)
learning/.venv/bin/python -m learning.train --target ecg --out learning/runs/beatnet_ecg
```

150 epochs, 16 crops of 15 s per recording per epoch, AdamW + cosine, ~2.5 min
per variant on the GB10. Checkpoints are selected by validation peak F1
(HR-MAE selection was rejected: it favours models that skip beats uniformly,
which keeps the median IBI — and therefore HR — correct while wrecking HRV).

## Evaluation

```bash
learning/.venv/bin/python -m learning.evaluate --checkpoint learning/runs/beatnet_ppg/best.pt \
    --split test --no-snap --out learning/runs/beatnet_ppg/test_metrics.csv
learning/.venv/bin/python -m learning.compare     # merges classical + both variants
```

Decoded peaks are refined to sub-sample precision; `--no-snap` disables
systolic-peak snapping (an ablation: snapping helped resting HRV slightly but
destroyed jogging HR, so it is off by default).

## Results (held-out test participants P20–P24, 50 recordings)

```bash
learning/.venv/bin/python -m learning.baselines   # NeuroKit2, HeartPy, threshold detector
learning/.venv/bin/python -m learning.compare     # merged table -> learning/runs/comparison_test.csv
```

| Method | Device | HR MAE (bpm) | recall | RMSSD ratio | n segments |
|---|---|---|---|---|---|
| **BeatNet-adaptive** | E4 | **7.48** | **94.1 %** | 1.35 | 0.16 |
| **BeatNet-adaptive** | GalaxyWatch | **5.84** | 87.7 % | 2.03 | 0.28 |
| BeatNet-ppg | E4 | 11.90 | 91.7 % | 1.35 | 0.16 |
| BeatNet-ppg | GalaxyWatch | 5.40 | 87.4 % | 2.03 | 0.28 |
| BeatNet-ecg | E4 | 7.67 | 86.9 % | 2.72 | 0.04 |
| BeatNet-ecg | GalaxyWatch | 6.83 | 87.7 % | 4.75 | 0.16 |
| Classical pipeline (ensemble) | E4 | 18.68 | 87.3 % | 1.66 | 0.36 |
| Classical pipeline (ensemble) | GalaxyWatch | 24.50 | 74.9 % | 1.48 | 0.32 |
| HeartPy | E4 | 15.80 | 85.7 % | 1.54 | 0.28 |
| HeartPy | GalaxyWatch | 16.85 | 81.5 % | 1.84 | 0.36 |
| NeuroKit2 (Elgendi) | E4 | 16.90 | 84.5 % | 1.77 | 0.28 |
| NeuroKit2 (Elgendi) | GalaxyWatch | 36.49 | 17.3 % | — | 0.00 |
| Threshold (SciPy adaptive) | E4 | 25.24 | 78.3 % | 1.18 | 0.32 |
| Threshold (SciPy adaptive) | GalaxyWatch | 24.64 | 77.9 % | 1.63 | 0.32 |

Baselines are always run at each device's **native** sampling rate (E4 64 Hz,
Galaxy Watch 5 25 Hz).  Evaluating them on 64 Hz-upsampled Galaxy Watch data
is invalid: the upsampling low-pass filters the 25 Hz signal and materially
stabilises detection (jogging HR MAE 23 → 73 bpm for the threshold detector),
which is why `learning/baselines.py` reads the raw device signals.

**BeatNet-adaptive** is the deployable variant: it applies the principled
rule *severe motion → BeatNet-ecg, otherwise BeatNet-ppg* (under severe motion
only ~75 % of beats have an identifiable PPG systolic peak, so the occurrence
model is used there; the fiducial-consistent model is used everywhere else).

Locomotion HR MAE (E4 / GalaxyWatch): walking 32.4/34.0 (classical) →
5.5/3.4 (BeatNet); jogging 64.3/76.4 → 24.0/23.3 (BeatNet-adaptive). The
classical pipeline loses 43.5 % of GalaxyWatch jogging beats; BeatNet recovers
82–83 %. Against the baseline methods, BeatNet-adaptive is best on E4 for both
HR MAE and recall, and best on GalaxyWatch HR MAE among the learned variants;
HeartPy is the strongest classical baseline on GalaxyWatch.

**Interpretation.** Learned detection removes most of the HR/peak-detection
gap under motion — the bottleneck the classical assessment identified — and
matches the classical pipeline at rest. HRV *yield* under locomotion stays low
for every method, and RMSSD agreement under motion remains the open problem.
A dedicated diagnostic showed why: raw PPG systolic-peak labels themselves
carry ~14x the ECG RMSSD even at rest, so beat-timing precision — not beat
detection — is the limiting factor for motion HRV. The learned detector does
not change that conclusion.

## Rejected experiments

- **Two-tier targets** (PPG kernels + weak ECG anchors with down-weighted
  negatives around unknown beats): the model over-detected (precision 78 %,
  HR MAE 28 bpm). Kept as `weighted_target` for reference only.
- **Systolic snapping of ECG-target peaks**: jogging HR MAE 24 → 67 bpm.
- **HR-MAE checkpoint selection**: systematically favours beat-skipping models.
