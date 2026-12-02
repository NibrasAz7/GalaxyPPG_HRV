"""Learned beat detection for wrist PPG (DGX GPU track).

This package is additive: it does not modify the validated classical pipeline
under ``src/``.  It builds aligned PPG + accelerometer + ECG windows from the
GalaxyPPG dataset, trains a small 1D U-Net to emit per-sample beat
probabilities, and evaluates the decoded beats with the same metrics and HRV
machinery used by the pipeline.

Modules:
    prepare_data  — build the ``learning/cache`` npz + manifest
    data          — cache loading, windowing, target construction, splits
    model         — BeatNet architecture, inference and peak decoding
    train         — participant-wise training with GPU support
    evaluate      — test-split metrics, HRV comparison and baselines
"""
