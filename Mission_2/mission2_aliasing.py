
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

team = 8
clip_id = 120

# Load audio at different sampling rates
audio_48k = get_clip(
    team, clip_id, fs=48000, antialias=False
)

audio_8k = get_clip(
    team, clip_id, fs=8000, antialias=False
)

audio_8k_filtered = get_clip(
    team, clip_id, fs=8000, antialias=True
)

print("48 kHz samples:", len(audio_48k))
print("8 kHz samples:", len(audio_8k))
print("8 kHz filtered samples:", len(audio_8k_filtered))

# Calculate frequency bins
freq_48k = np.fft.rfftfreq(len(audio_48k), d=1/48000)
freq_8k = np.fft.rfftfreq(len(audio_8k), d=1/8000)

# Calculate linear FFT magnitude
fft_48k = np.abs(np.fft.rfft(audio_48k)) / len(audio_48k)

fft_8k = np.abs(np.fft.rfft(audio_8k)) / len(audio_8k)

fft_8k_filtered = (
    np.abs(np.fft.rfft(audio_8k_filtered))
    / len(audio_8k_filtered)
)

# Convert magnitude to decibels
epsilon = 1e-12

db_48k = 20 * np.log10(np.maximum(fft_48k, epsilon))

db_8k = 20 * np.log10(np.maximum(fft_8k, epsilon))

db_8k_filtered = 20 * np.log10(
    np.maximum(fft_8k_filtered, epsilon)
)

# Common y-axis limits
y_min = min(
    db_48k.min(),
    db_8k.min(),
    db_8k_filtered.min()
)

y_max = max(
    db_48k.max(),
    db_8k.max(),
    db_8k_filtered.max()
) + 5

# Graph 1: Original 48 kHz audio
plt.figure(figsize=(10, 4))
plt.plot(freq_48k, db_48k)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (dB, ref. 1)")
plt.title("48 kHz - Original Silence Clip")
plt.ylim(y_min, y_max)
plt.grid(True)
plt.tight_layout()
plt.savefig("mission2_original_48k.png", dpi=300)

# Graph 2: Without anti-aliasing
plt.figure(figsize=(10, 4))
plt.plot(freq_8k, db_8k)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (dB, ref. 1)")
plt.title("8 kHz - Without Anti-Aliasing")
plt.ylim(y_min, y_max)
plt.grid(True)
plt.tight_layout()
plt.savefig("mission2_without_antialiasing.png", dpi=300)

# Graph 3: With anti-aliasing
plt.figure(figsize=(10, 4))
plt.plot(freq_8k, db_8k_filtered)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (dB, ref. 1)")
plt.title("8 kHz - With Anti-Aliasing")
plt.ylim(y_min, y_max)
plt.grid(True)
plt.tight_layout()
plt.savefig("mission2_with_antialiasing.png", dpi=300)

# Numerical verification
peak_48k = np.argmax(fft_48k)
peak_8k = np.argmax(fft_8k)
peak_filtered = np.argmax(fft_8k_filtered)

print("\n===== ALIASING RESULTS =====")

print("Original peak:", freq_48k[peak_48k], "Hz")
print("Aliased peak:", freq_8k[peak_8k], "Hz")
print("Filtered dominant peak:",
      freq_8k[peak_filtered], "Hz")

before = fft_8k[peak_8k]
after = fft_8k_filtered[peak_8k]

print("Alias magnitude before filtering:", before)
print("Alias magnitude after filtering:", after)

# Calculate predicted alias frequency
original_frequency = freq_48k[peak_48k]
predicted_alias = abs(
    (original_frequency + 4000) % 8000 - 4000
)

print("Predicted alias frequency:", predicted_alias, "Hz")

# Calculate filtering effectiveness
reduction = (1 - after / before) * 100

print("Alias magnitude reduction:",
      f"{reduction:.2f}%")

# Calculate magnitude in dB
before_db = 20 * np.log10(max(before, epsilon))
after_db = 20 * np.log10(max(after, epsilon))

suppression_db = before_db - after_db

print("Alias magnitude before filtering (dB):",
      f"{before_db:.2f}")

print("Alias magnitude after filtering (dB):",
      f"{after_db:.2f}")

print("Alias suppression:",
      f"{suppression_db:.2f} dB")

print("\nSUCCESS: All three dB graphs saved!")

plt.show()
