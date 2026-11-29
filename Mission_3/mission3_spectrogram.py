# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)

import numpy as np
import matplotlib.pyplot as plt
from team_audio import get_clip

TEAM = 8
FS = 16000
WIN = 480
HOP = 320
NFFT = 512
MELS = 40

clips = {
    0: "on",
    24: "off",
    48: "stop",
    72: "go",
    96: "_unknown",
    120: "_silence"
}

window = np.hanning(WIN)


# Mel filter bank
def hz2mel(f):
    return 2595 * np.log10(1 + f / 700)


def mel2hz(m):
    return 700 * (10 ** (m / 2595) - 1)


edges = mel2hz(
    np.linspace(hz2mel(20), hz2mel(FS / 2), MELS + 2)
)

freqs = np.arange(NFFT // 2 + 1) * FS / NFFT
filters = np.zeros((MELS, len(freqs)))

for m in range(MELS):
    lo, ce, hi = edges[m:m + 3]

    filters[m] = np.maximum(
        0, np.minimum(
            (freqs - lo) / (ce - lo),
            (hi - freqs) / (hi - ce)
        )
    )


# Extract log-mel features
def extract_features(audio):
    features = []

    for start in range(0, len(audio) - WIN + 1, HOP):

        frame = audio[start:start + WIN] * window

        spectrum = np.fft.rfft(frame, n=NFFT)

        power = np.abs(spectrum) ** 2 / NFFT

        mel = filters @ power

        features.append(
            10 * np.log10(np.maximum(mel, 1e-10))
        )

    return np.array(features)


# Generate spectrograms
fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 9),
    constrained_layout=True
)

print("===== LOG-MEL SPECTROGRAMS =====")

for ax, (clip_id, label) in zip(axes.flat, clips.items()):

    audio = get_clip(
        TEAM, clip_id, fs=FS, antialias=True
    )

    samples = np.round(audio * 32767).astype("<i2")

    features = extract_features(
        samples.astype(np.float64) / 32767
    )

    print(f"{label}: {features.shape}")

    image = ax.imshow(
        features.T,
        origin="lower",
        aspect="auto",
        cmap="inferno",
        vmin=-100,
        vmax=10,
        extent=[
            (WIN - HOP) / (2 * FS),
            (WIN + (2 * len(features) - 1) * HOP)
            / (2 * FS),
            -0.5,
            MELS - 0.5
        ]
    )

    ax.set_title(f"{label} (Clip {clip_id})")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Mel band")


# Main title
fig.suptitle(
    "Mission 3 - Log-Mel Spectrograms",
    fontsize=18
)


# Common colour bar
fig.colorbar(
    image,
    ax=axes.ravel().tolist(),
    label="Log-Mel Energy (dB)",
    shrink=0.85,
    pad=0.03
)


# Save graph
plt.savefig(
    "mission3_spectrograms.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nSUCCESS: All six spectrograms saved!")

plt.show()