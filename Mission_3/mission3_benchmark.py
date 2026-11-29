# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)

import numpy as np
import time
from team_audio import get_clip
from board_link import Board

TEAM = 8
FS = 16000
PORT = "COM12"
BAUD = 921600
IMPLEMENTATION = "FFT_25ms_10ms_MFCC13"

WIN = 400
HOP = 160
NFFT = 512
MELS = 40

# Combine 10 one-second audio clips
audio = np.concatenate([
    get_clip(TEAM, clip_id, fs=FS, antialias=True)
    for clip_id in range(10)
])

samples = np.round(audio * 32767).astype("<i2")
payload = samples.tobytes()

expected = 1 + (len(samples) - WIN) // HOP

print("===== BENCHMARK CONFIGURATION =====")
print("Implementation:", IMPLEMENTATION)
print("Port:", PORT)
print("Audio duration:", len(samples) / FS, "seconds")
print("Total samples:", len(samples))
print("Payload bytes:", len(payload))
print("Expected frames:", expected)
print("Hop budget:", HOP / FS * 1000, "ms")

board = Board(PORT, BAUD, timeout=120)

try:
    print("\nStreaming audio... Please wait.", flush=True)

    start = time.perf_counter()

    result = board.stream(
        payload,
        fs=FS,
        fmt="i16",
        scale=1.0,
        win=WIN,
        hop=HOP,
        nfft=NFFT,
        mels=MELS,
        mfcc=13,
        feat=True,
        store="none",
        speed=1.0,
        samples_per_packet=320
    )

    elapsed = time.perf_counter() - start

    features = result["features"]

    print("\n===== STREAM RESULTS =====")
    print("Expected frames:", result["expected_features"])
    print("Received frames:", len(features))
    print("Lost frames:", result["lost_features"])
    print("Return CRC errors:", result["bad_crc_back"])
    print("Feature matrix shape:", features.shape)
    print("Elapsed time:", elapsed, "seconds")

    print("\n===== BOARD SUMMARY =====")
    print(result["board"])

    if len(features) > 0:

        compute_ms = result["compute_us"] / 1000
        lag_ms = result["lag_s"] * 1000
        budget = HOP / FS * 1000

        print("\n===== COMPUTATION TIME =====")
        print("Average (ms):", np.mean(compute_ms))
        print("Minimum (ms):", np.min(compute_ms))
        print("Maximum (ms):", np.max(compute_ms))
        print("Hop budget (ms):", budget)

        print("Frames exceeding budget:",
              np.count_nonzero(compute_ms > budget))

        print("\n===== FEATURE LATENCY =====")
        print("Average latency (ms):", np.mean(lag_ms))
        print("Maximum latency (ms):", np.max(lag_ms))

        filename = f"mission3_{IMPLEMENTATION}_{PORT}.npz"

        np.savez(
            filename,
            features=features,
            first_sample=result["first_sample"],
            compute_us=result["compute_us"],
            lag_s=result["lag_s"]
        )

        print("\nResults saved:", filename)

    else:
        print("\nNo features received.")

finally:
    board.close()