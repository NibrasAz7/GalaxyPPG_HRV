# GalaxyPPG HRV: beat-level validation of wrist-PPG heart rate variability

Code, configuration, results and figures for

> *Assessment of PPG-Based Heart Rate Variability Extraction from Wrist-Worn
> Wearables: A Multi-Device, Multi-Activity Benchmarking Study* (submitted to
> MDPI *Sensors*).

The repository contains an open pipeline that extracts heart rate and pulse
rate variability (PRV) from wrist photoplethysmography (PPG) without any
vendor output, and a beat-level validation protocol against a chest-strap
ECG. It is evaluated on the public
[GalaxyPPG dataset](https://doi.org/10.1038/s41597-025-05152-z)
(Park et al., 2025): Empatica E4 (BVP, 64 Hz), Samsung Galaxy Watch 5
(PPG, 25 Hz) and Polar H10 (ECG, 130 Hz; reference), 23 analysable
participants (P01 has no event log) and all 20 protocol sessions, grouped
into six reporting conditions (seated rest, seated task, hand activity,
standing, post-exercise recovery, locomotion).

Every number, table and figure in the manuscript is generated from the
result files in this repository by `analysis/paper_assets.py`; no value is
typed by hand. The whole analysis chain reruns in about five minutes.

## What the pipeline does

The pipeline itself (rows *Time base* to *HRV*) uses only the PPG and the
accelerometer of one wrist device. The rows *Clock sync* and *Validate* need
the chest strap (its accelerometer and its ECG); they evaluate the pipeline
and are not part of what would run on a wearable.

| Stage | Module | Summary |
|---|---|---|
| Load | `src/data_loader.py` | Vectorised timestamp conversion; Galaxy Watch status/sentinel samples masked; vendor IBI streams reconstructed |
| Clock sync | `src/sync.py` | Offset of each wrist device vs the Polar from accelerometer activity envelopes (cross-correlation), per session and per activity window; a local estimate is kept only when two other windows of the same participant agree within 1 s |
| Time base | `src/timebase.py` | Piecewise-linear sample clock fitted to the recorded timestamps (true rates, packet-loss gaps preserved) |
| Repair | `src/signal_processing.py` | Missing-sample bridging, removal of optical-gain level shifts, unreliable-region marking |
| Motion | `src/motion_detection.py` | Accelerometer motion class (low / moderate / severe) and periodicity (cadence) |
| Filter | `src/signal_processing.py` | Zero-phase Butterworth (second-order sections), band chosen by motion state; accelerometer-referenced NLMS noise cancellation for the E4 under motion |
| Polarity | `config.yaml` | Fixed per device (E4 upright, Galaxy Watch inverted), verified by the pulse rise/fall asymmetry |
| Detect | `src/peak_detection.py` | NeuroKit2 (Elgendi), SciPy, slope-sum and template detectors; consensus ensemble; detector chosen by a device x motion-class priority table that ranks the detectors by their beat F1 against the ECG (see "Evaluation modes") |
| Timing | `src/peak_detection.py` | Beats detected as pulse onsets and timed at the intersecting-tangent foot on a wide-band signal |
| Beat QC | `src/artifacts.py` | Template-matching quality index per beat; Lipponen-Tarvainen classification with time-conserving correction; signal-based recovery of missed beats before interpolation; recovered and synthetic beats excluded from successive-difference indices |
| Segment | `src/hrv_metrics.py` | Gap-aware segments gated on correction burden, residual jitter, mean beat quality and cadence lock |
| HRV | `src/hrv_metrics.py` | Time domain, Poincare, SampEn/ApEn; spectral indices from a cubic-spline tachogram with a fixed 64-s Welch window |
| Validate | `src/validation.py` | Per-window PPG-ECG delay from the beat cross-correlogram, one-to-one matching within +-100 ms, chance-level surrogate, beat-to-beat IBI agreement, ECG HRV over the identical accepted spans, vendor IBI registration by value |

Statistics (`analysis/agreement.py`, `analysis/stats.py`): ICC(A,1) on
participant means with participant-bootstrap CIs, Bland-Altman limits for
repeated measures (log-ratio limits for HRV indices), TOST equivalence
against a-priori bounds, participant-clustered bootstrap CIs, Friedman tests
across conditions, Wilcoxon tests between devices with Benjamini-Hochberg
correction. Added in the first revision (`analysis/revision.py`): HRV yield
with a participant-bootstrap confidence interval and its distribution over
participants, share of single windows inside the equivalence bound, origin of
the applied clock offset and spread of the residual delay, heart rate of the
pipeline and of the device outputs on identical windows, and the dependence
of the RMSSD ratio on the RMSSD level.

## Evaluation modes

The detector priority is the only pipeline setting that is ranked against the
ECG. It is obtained in three ways, and the `evaluation` column of every
result file says which one was used.

| Mode | Priority table | Used for | Output |
|---|---|---|---|
| `loso` | re-derived for each participant from the other 22 participants | results of the whole cohort (cross-validated with respect to the detector ranking) | `paper_results/` |
| `devfixed` | derived by program from the development participants (P02-P16) only, applied unchanged | evaluation of the held-out test participants (P17-P24) | `paper_results/devfixed/` |
| `frozen` | the table stored in `config.yaml` | ablations and external baselines | `paper_results/ablation*`, `paper_results/baselines.csv` |

The stored table equals the development ranking in five of the six
device x motion cells. In the sixth (Galaxy Watch, moderate motion) the two
best detectors are almost tied on the development participants (mean F1 52.03
against 51.95 % on 14 windows) and the stored table has them in the order
obtained from all 23 participants. `run_method_selection.py` prints a warning
when the stored table and the ranking differ, and
`run_all_participants.py --priority-from` refuses a score file that contains
test participants. The three modes select the same detector in all windows
except the 22 Galaxy Watch walking windows (moderate motion), none of which
yields HRV; `loso` and `frozen` agree in every window.

## Installation

Python 3.12 is used for the reported results (3.10+ should work). With
[uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt -r requirements-dev.txt
```

The EPS figures require Ghostscript (`gs`) on the PATH.

## Data

The GalaxyPPG dataset is not redistributed here. Download it from
<https://doi.org/10.1038/s41597-025-05152-z> and unpack it so that the
participant folders are at `Dataset/P01`, `Dataset/P02`, ... next to
`Dataset/Meta.csv`. The `Dataset/` folder is ignored by git.

## Reproducing the paper

```bash
./run_all.sh            # everything below; 5-11 min on 20 cores, depending on the load of the machine
```

Individual steps:

```bash
# Detector priority (development participants) and the per-participant scores used for LOSO
.venv/bin/python run_method_selection.py --jobs 16
.venv/bin/python run_method_selection.py --split all --jobs 16 \
    --output paper_results/method_selection_all.csv \
    --summary paper_results/tables/method_selection_all_summary.csv

# Cohort run with leave-one-subject-out detector priority -> paper_results/combined_results.csv
.venv/bin/python run_all_participants.py --data-root Dataset --jobs 16 --force \
    --loso paper_results/method_selection_all.csv

.venv/bin/python run_stats.py              # -> paper_results/tables/*.csv

# Same cohort with the detector priority derived on the development participants only
.venv/bin/python run_all_participants.py --data-root Dataset --jobs 16 --force \
    --priority-from paper_results/method_selection.csv --results-dir paper_results/devfixed
.venv/bin/python run_stats.py --csv paper_results/devfixed/combined_results.csv \
    --output-dir paper_results/devfixed/tables

.venv/bin/python run_ablation.py --jobs 16 # design-choice ablations -> paper_results/ablation_summary.csv
.venv/bin/python run_window_analysis.py --jobs 16
.venv/bin/python run_fiducial_study.py --jobs 16
.venv/bin/python -W ignore run_baselines.py --jobs 16        # HeartPy, NeuroKit2, MSPTDfast, vendor IBI
.venv/bin/python -W ignore -m analysis.vendor_control --jobs 16
.venv/bin/python generate_figures.py --rebuild-cache --jobs 16   # -> fig/*.eps and fig/*.png

# Manuscript macros, tables and figure copies (PAPER=<manuscript folder> ./run_all.sh does the same)
.venv/bin/python -W ignore -m analysis.paper_assets --paper-dir <manuscript folder>

# Tests (synthetic data; the dataset is not required)
.venv/bin/python -m pytest
```

Thresholds, gates, the fiducial point and the noise-cancellation setting were
selected on participants P02-P16 and frozen before the test participants
P17-P24 were evaluated; both splits are reported in the result tables. For
the detector priority see "Evaluation modes".

Every result file is reproduced byte for byte by a re-run. The column order
of `combined_results.csv` is fixed by `src/result_columns.txt`, so that it
does not depend on the order in which the parallel workers finish.

## Results included in the repository

```
paper_results/
  combined_results.csv       one row per participant x device x activity window (all metrics)
  P??_results.csv            the same, per participant
  tables/                    cohort statistics used by the manuscript (agreement, beat
                             detection, HRV, clock sync, reference consistency, baselines,
                             yield, window_agreement, sync_support, clock_step, vendor_hr,
                             hrv_level, ...)
  devfixed/                  the same cohort run and tables with the detector priority
                             derived on the development participants only
  ablation_summary.csv       effect of every design choice (dev and test participants)
  baselines.csv              external detectors and vendor streams on identical windows
  window_analysis/           HRV error vs analysis window length
  fiducial_study.csv, method_selection*.csv, vendor_control.csv
fig/                         manuscript figures (EPS for the manuscript, PNG previews)
```

Regenerable caches (`paper_results/cache/`, the per-window ablation re-runs
in `paper_results/ablation/*.csv`) are not tracked; `./run_all.sh` recreates
them.

## Repository layout

```
config.yaml                all pipeline parameters (device-specific sections)
run_pipeline.py            one participant: pipeline + validation
run_all_participants.py    cohort runner (parallel; --loso, --priority-from)
run_method_selection.py    detector priority study
run_ablation.py            design-choice ablations
run_window_analysis.py     window-length study
run_fiducial_study.py      fiducial-point study
run_baselines.py           external baselines on identical windows
run_stats.py               statistics tables
generate_figures.py        figures
run_all.sh                 full reproducible chain
src/                       pipeline modules; result_columns.txt = column order of the result table
analysis/                  statistics (stats.py, revision.py), figures, manuscript assets
                           (paper_assets.py, paper_assets_r1.py)
tests/                     unit and regression tests (156)
learning/                  learned beat detector developed on the same data (separate
                           study, not part of the manuscript)
```

## Citation

If you use this code, please cite the manuscript above and the GalaxyPPG
dataset paper:

> Park, S., Zheng, D., Lee, U. A PPG Signal Dataset Collected in
> Semi-Naturalistic Settings Using Galaxy Watch. *Scientific Data* 12, 892 (2025).
> https://doi.org/10.1038/s41597-025-05152-z

## License

The code is released under the MIT License (see `LICENSE`). The GalaxyPPG
dataset is subject to the licence of its authors.
