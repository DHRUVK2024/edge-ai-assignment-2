# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)


import numpy as np
from team_audio import get_clip
from board_link import Board

TEAM = 8
FS = 16000
WIN = 480
HOP = 320
NFFT = 512
MELS = 40
MFCC = 13

window = np.hanning(WIN)

# Create Mel filter bank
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

# Create DCT matrix
dct = np.zeros((MFCC, MELS))

for q in range(MFCC):
    for m in range(MELS):
        norm = np.sqrt(1 / MELS) if q == 0 else np.sqrt(2 / MELS)

        dct[q, m] = norm * np.cos(
            np.pi * q * (2 * m + 1) / (2 * MELS)
        )

def extract_mfcc(audio):
    features = []

    for start in range(0, len(audio) - WIN + 1, HOP):
        frame = audio[start:start + WIN] * window
        spectrum = np.fft.rfft(frame, n=NFFT)
        power = np.abs(spectrum) ** 2 / NFFT
        mel = filters @ power
        log_mel = 10 * np.log10(np.maximum(mel, 1e-10))
        features.append(dct @ log_mel)

    return np.array(features)

board = Board("COM12", 921600)
passed = 0

try:
    print("===== MFCC VALIDATION =====")

    for clip_id in [0, 24, 48, 72, 96, 120]:

        audio = get_clip(
            TEAM, clip_id, fs=FS, antialias=True
        )

        samples = np.round(audio * 32767).astype("<i2")

        reference = extract_mfcc(
            samples.astype(np.float64) / 32767
        )

        result = board.stream(
            samples.tobytes(),
            fs=FS,
            fmt="i16",
            win=WIN,
            hop=HOP,
            nfft=NFFT,
            mels=MELS,
            mfcc=MFCC,
            feat=True,
            store="none",
            speed=1,
            samples_per_packet=320
        )

        features = result["features"]

        print(f"\nClip ID: {clip_id}")
        print("Laptop shape:", reference.shape)
        print("ESP32 shape:", features.shape)
        print("Lost frames:", result["lost_features"])

        if (
            reference.shape != features.shape
            or not np.array_equal(
                result["first_sample"],
                np.arange(len(reference)) * HOP
            )
            or result["bad_crc_back"] != 0
            or result["board"] is None
        ):
            print("FAIL: Invalid feature data")
            continue

        error = np.abs(reference - features)

        print(f"Mean error: {np.mean(error):.8f}")
        print(f"Maximum error: {np.max(error):.8f}")
        print(f"Average compute time: {np.mean(result['compute_us']) / 1000:.4f} ms")

        if np.max(error) <= 0.05:
            print("PASS")
            passed += 1
        else:
            print("FAIL")

    print("\n===== FINAL RESULT =====")
    print(f"Clips passed: {passed}/6")

finally:
    board.close()
