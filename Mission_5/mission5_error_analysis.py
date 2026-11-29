# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)

import numpy as np
from team_audio import get_clip, clip_list

TEAM = 8
FS = 16000
WIN = 480
HOP = 320
NFFT = 512
MELS = 40

# Load existing dataset and board features
data = np.load("mission5_dataset.npz")
board_data = np.load("mission5_board_features.npz")

audio_data = data["audio"]
labels = data["labels"]
clip_ids = data["clip_ids"]

board_frames = board_data["frames"]

# Verify matching clip IDs and labels
assert np.array_equal(clip_ids, board_data["clip_ids"])
assert np.array_equal(labels, board_data["labels"])

metadata = dict(clip_list(TEAM))

assert all(
    metadata[int(cid)] == label
    for cid, label in zip(clip_ids, labels)
)

# Parameterised feature extraction function
def features(x, fs, win, hop, nfft, mels, mfcc=0):

    x = np.asarray(x, dtype=np.float64)
    window = np.hanning(win)

    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    edges = mel2hz(np.linspace(
        hz2mel(20),
        hz2mel(fs / 2),
        mels + 2
    ))

    freqs = np.arange(nfft // 2 + 1) * fs / nfft

    mel_filters = np.zeros((mels, len(freqs)))

    for m in range(mels):

        lo, ce, hi = edges[m:m+3]

        mel_filters[m] = np.maximum(
            0,
            np.minimum(
                (freqs - lo) / (ce - lo),
                (hi - freqs) / (hi - ce)
            )
        )

    output = []

    for start in range(0, len(x) - win + 1, hop):

        frame = x[start:start + win] * window

        spectrum = np.fft.rfft(frame, n=nfft)

        power = np.abs(spectrum) ** 2 / nfft

        mel_energy = mel_filters @ power

        log_mel = 10 * np.log10(
            np.maximum(mel_energy, 1e-10)
        )

        output.append(log_mel)

    output = np.array(output)

    # Optional MFCC extraction
    if mfcc > 0:

        q = np.arange(mfcc)[:, None]
        m = np.arange(mels)[None, :]

        dct = np.cos(
            np.pi * q * (2 * m + 1) / (2 * mels)
        )

        dct[0] *= np.sqrt(1 / mels)
        dct[1:] *= np.sqrt(2 / mels)

        output = output @ dct.T

    return output


original_frames = []
quantised_frames = []

print("===== MISSION 5: FEATURE ERROR ANALYSIS =====")

for i, clip_id in enumerate(clip_ids):

    # Original float32 audio
    original = get_clip(
        TEAM,
        int(clip_id),
        fs=FS,
        antialias=True
    ).astype(np.float32)

    # Verify saved quantised samples
    expected_samples = np.round(
        original * 32767
    ).astype("<i2")

    assert np.array_equal(
        expected_samples, audio_data[i]
    ), f"Audio mismatch in clip {clip_id}"

    # Reconstruct quantised audio
    quantised = audio_data[i].astype(
        np.float64
    ) / 32767.0

    # Original laptop features
    original_frames.append(
        features(original, FS, WIN, HOP, NFFT, MELS)
    )

    # Quantised laptop features
    quantised_frames.append(
        features(quantised, FS, WIN, HOP, NFFT, MELS)
    )

    if (i + 1) % 24 == 0:
        print(f"Processed {i + 1}/144 clips")


original_frames = np.array(original_frames)
quantised_frames = np.array(quantised_frames)

assert original_frames.shape == (144, 49, 40)
assert original_frames.shape == quantised_frames.shape
assert original_frames.shape == board_frames.shape

assert np.all(np.isfinite(original_frames))
assert np.all(np.isfinite(quantised_frames))
assert np.all(np.isfinite(board_frames))

# Calculate three types of error
quantisation_error = np.abs(
    original_frames - quantised_frames
)

computation_error = np.abs(
    quantised_frames - board_frames
)

total_error = np.abs(
    original_frames - board_frames
)

def report_error(name, error):

    print(f"\n===== {name} =====")

    print("Mean absolute error:", np.mean(error), "dB")
    print("Maximum absolute error:", np.max(error), "dB")
    print("RMSE:", np.sqrt(np.mean(error ** 2)), "dB")
    print("Values exceeding 0.05 dB:",
          np.sum(error > 0.05))


report_error(
    "QUANTISATION ERROR",
    quantisation_error
)

report_error(
    "COMPUTATION ERROR",
    computation_error
)

report_error(
    "TOTAL ERROR",
    total_error
)

# Class-wise error analysis
print("\n===== CLASS-WISE ERROR ANALYSIS =====")

for label in np.unique(labels):

    mask = labels == label

    print("\nClass:", label)

    print("Quantisation MAE:",
          np.mean(quantisation_error[mask]))

    print("Quantisation maximum:",
          np.max(quantisation_error[mask]))

    print("Computation MAE:",
          np.mean(computation_error[mask]))

    print("Computation maximum:",
          np.max(computation_error[mask]))

    print("Total MAE:",
          np.mean(total_error[mask]))

    print("Total maximum:",
          np.max(total_error[mask]))


# Save all results for further analysis
np.savez_compressed(
    "mission5_error_results.npz",
    original_frames=original_frames,
    quantised_frames=quantised_frames,
    board_frames=board_frames,
    quantisation_error=quantisation_error,
    computation_error=computation_error,
    total_error=total_error,
    labels=labels,
    clip_ids=clip_ids
)

print("\n===== FINAL VERIFICATION =====")
print("Total clips:", len(clip_ids))
print("Feature shape:", original_frames.shape)
print("Total feature values:", original_frames.size)

print("\nResults saved: mission5_error_results.npz")
print("SUCCESS: Feature error analysis completed!")