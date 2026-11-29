# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)


import numpy as np

FS = 16000
WIN = 480
HOP = 320
NFFT = 512
MELS = 40

# Load dataset
data = np.load("mission5_dataset.npz")
audio_data = data["audio"]
labels = data["labels"]
clip_ids = data["clip_ids"]

# Hann window
window = np.hanning(WIN)

def hz2mel(f):
    return 2595 * np.log10(1 + f / 700)

def mel2hz(m):
    return 700 * (10 ** (m / 2595) - 1)

# Create Mel filter bank
edges = mel2hz(np.linspace(
    hz2mel(20),
    hz2mel(FS / 2),
    MELS + 2
))

freqs = np.arange(NFFT // 2 + 1) * FS / NFFT

mel_filters = np.zeros((MELS, len(freqs)))

for m in range(MELS):
    lo, ce, hi = edges[m:m+3]

    mel_filters[m] = np.maximum(
        0,
        np.minimum(
            (freqs - lo) / (ce - lo),
            (hi - freqs) / (hi - ce)
        )
    )

def extract_features(samples):

    audio = samples.astype(np.float64) / 32767.0
    features = []

    for start in range(0, len(audio) - WIN + 1, HOP):

        frame = audio[start:start + WIN] * window

        spectrum = np.fft.rfft(frame, n=NFFT)

        power = np.abs(spectrum) ** 2 / NFFT

        mel_energy = mel_filters @ power

        log_mel = 10 * np.log10(
            np.maximum(mel_energy, 1e-10)
        )

        features.append(log_mel)

    return np.array(features)


all_frames = []
all_features = []

print("===== LAPTOP FEATURE EXTRACTION =====")

for i, samples in enumerate(audio_data):

    frames = extract_features(samples)

    mean = np.mean(frames, axis=0)
    std = np.std(frames, axis=0)

    feature_vector = np.concatenate([mean, std])

    all_frames.append(frames)
    all_features.append(feature_vector)

    if (i + 1) % 24 == 0:
        print(f"Processed {i + 1}/144 clips")

all_frames = np.array(all_frames)
all_features = np.array(all_features)

np.savez(
    "mission5_laptop_features.npz",
    frames=all_frames,
    features=all_features,
    labels=labels,
    clip_ids=clip_ids
)

print("\n===== FINAL RESULTS =====")
print("Total clips:", len(all_features))
print("Raw feature shape:", all_frames.shape)
print("Classification feature shape:", all_features.shape)
print("NaN values:", np.isnan(all_features).sum())
print("Infinite values:", np.isinf(all_features).sum())

print("\nSUCCESS: Laptop features extracted!")
