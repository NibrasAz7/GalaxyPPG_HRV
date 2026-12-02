"""BeatNet: a small 1-D U-Net emitting per-sample beat probabilities.

Input is ``[batch, 5, length]`` (normalised PPG + acc x/y/z/magnitude at
64 Hz); output is one logit per sample.  The receptive field spans several
seconds, which is what lets the model use rhythm context (not just local
peak sharpness) to resolve the half-rate failures of classical detectors.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

FS = 64.0


class ConvBlock(nn.Module):
    """Two same-padded convolutions with batch norm and ReLU."""

    def __init__(self, channels_in: int, channels_out: int, kernel: int = 7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels_in, channels_out, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(channels_out),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels_out, channels_out, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(channels_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BeatNet(nn.Module):
    """Three-level 1-D U-Net for beat-probability regression."""

    def __init__(self, in_channels: int = 5, width: int = 24):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, width)
        self.enc2 = ConvBlock(width, 2 * width)
        self.enc3 = ConvBlock(2 * width, 4 * width)
        self.pool = nn.MaxPool1d(2)
        self.bottleneck = ConvBlock(4 * width, 4 * width)
        self.up3 = nn.ConvTranspose1d(4 * width, 2 * width, 2, stride=2)
        self.dec3 = ConvBlock(6 * width, 2 * width)
        self.up2 = nn.ConvTranspose1d(2 * width, width, 2, stride=2)
        self.dec2 = ConvBlock(3 * width, width)
        self.up1 = nn.ConvTranspose1d(width, width, 2, stride=2)
        self.dec1 = ConvBlock(2 * width, width)
        self.head = nn.Conv1d(width, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        bottleneck = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(bottleneck), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1).squeeze(1)


@torch.no_grad()
def predict_probabilities(model: nn.Module, x: np.ndarray, device: torch.device,
                          chunk: int = 8192, overlap: int = 512) -> np.ndarray:
    """Run the model over a full recording ``[C, N]`` and return ``P(beat)``."""
    model.eval()
    _, n = x.shape
    out = np.zeros(n, dtype=np.float32)
    counts = np.zeros(n, dtype=np.float32)
    step = max(1, chunk - overlap)
    for start in range(0, n, step):
        end = min(n, start + chunk)
        segment = x[:, start:end]
        pad = (-segment.shape[1]) % 8
        if pad:
            segment = np.pad(segment, ((0, 0), (0, pad)))
        batch = torch.from_numpy(segment[None]).to(device)
        probabilities = torch.sigmoid(model(batch))[0].cpu().numpy()[: end - start]
        out[start:end] += probabilities
        counts[start:end] += 1.0
        if end == n:
            break
    return out / np.maximum(counts, 1.0)


def decode_peaks(probabilities: np.ndarray, fs: float = FS,
                 threshold: float = 0.5, min_distance_s: float = 0.30) -> np.ndarray:
    """Threshold + local-maxima decoding of the probability curve."""
    from scipy.signal import find_peaks

    distance = max(1, int(round(min_distance_s * fs)))
    peaks, _ = find_peaks(probabilities, height=threshold, distance=distance)
    return peaks.astype(np.int64)
