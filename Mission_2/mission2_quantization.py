
# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)

import numpy as np

fs = 16000
duration = 1
t = np.arange(fs * duration) / fs

# Original audio signal
original = 0.8 * np.sin(2 * np.pi * 440 * t)


# Calculate SQNR
def sqnr(original, reconstructed):
    noise = original - reconstructed
    signal_power = np.mean(original ** 2)
    noise_power = np.mean(noise ** 2)

    return 10 * np.log10(signal_power / noise_power)


# Float32
float_audio = original.astype(np.float32)


# Int16 quantisation with correct clipping limits
int16_audio = np.clip(
    np.round(original * 32767),
    -32768,
    32767
).astype(np.int16)

int16_reconstructed = (
    int16_audio.astype(np.float64) / 32767
)


# Int8 quantisation with correct clipping limits
int8_audio = np.clip(
    np.round(original * 127),
    -128,
    127
).astype(np.int8)

int8_reconstructed = (
    int8_audio.astype(np.float64) / 127
)


# Display results
print("===== QUANTISATION RESULTS =====")

for name, audio, reconstructed in [
    ("float32", float_audio, float_audio.astype(np.float64)),
    ("int16", int16_audio, int16_reconstructed),
    ("int8", int8_audio, int8_reconstructed),
]:
    print(f"\nFormat: {name}")
    print(f"Storage: {audio.nbytes} bytes")
    print(f"SQNR: {sqnr(original, reconstructed):.2f} dB")
