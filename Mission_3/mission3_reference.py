# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)


import numpy as np
from team_audio import get_clip

TEAM = 8
CLIP_ID = 0

FS = 16000
WIN = 480
HOP = 320
NFFT = 512
MELS = 40

# Generate Team 8 audio
audio = get_clip(TEAM, CLIP_ID, fs=FS, antialias=True)

# Quantise to int16
samples = np.round(audio * 32767).astype("<i2")
audio = samples.astype(np.float64) / 32767.0

# Hann window
window = np.hanning(WIN)

# Frequency conversion functions
def hz2mel(f):
    return 2595 * np.log10(1 + f / 700)

def mel2hz(m):
    return 700 * (10 ** (m / 2595) - 1)

# Create Mel filter bank
edges = mel2hz(
    np.linspace(hz2mel(20), hz2mel(FS / 2), MELS + 2)
)

freqs = np.arange(NFFT // 2 + 1) * FS / NFFT

mel_filters = np.zeros((MELS, len(freqs)))

for m in range(MELS):
    lo, ce, hi = edges[m:m + 3]

    for k, f in enumerate(freqs):
        if lo < f <= ce:
            mel_filters[m, k] = (f - lo) / (ce - lo)
        elif ce < f < hi:
            mel_filters[m, k] = (hi - f) / (hi - ce)

# Extract Log-Mel features
features = []

for start in range(0, len(audio) - WIN + 1, HOP):

    frame = audio[start:start + WIN]

    # Windowing
    frame = frame * window

    # FFT
    spectrum = np.fft.rfft(frame, n=NFFT)

    # Power spectrum
    power = np.abs(spectrum) ** 2 / NFFT

    # Mel filter bank
    mel_energy = mel_filters @ power

    # Log-Mel conversion
    log_mel = 10 * np.log10(
        np.maximum(mel_energy, 1e-10)
    )

    features.append(log_mel)

features = np.array(features)

# Display results
print("===== LAPTOP FEATURE EXTRACTION =====")
print("Team:", TEAM)
print("Clip ID:", CLIP_ID)
print("Audio samples:", len(audio))
print("Number of frames:", features.shape[0])
print("Features per frame:", features.shape[1])
print("Feature matrix shape:", features.shape)

print("\nFirst frame features:")
print(features[0])

# Save reference features
np.save("mission3_reference.npy", features)

print("\nReference features saved successfully!")
