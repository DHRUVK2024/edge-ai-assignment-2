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
TOTAL_CLIPS = 144
WIN = 480
HOP = 320
PACKET_SIZE = 320
SKIP = (10, 11, 200)

# Generate all 144 audio clips
audio = np.concatenate([
    get_clip(TEAM, i, fs=FS, antialias=True)
    for i in range(TOTAL_CLIPS)
])

samples = np.round(audio * 32767).astype("<i2")

# Load successful baseline results
baseline = np.load("mission4_full_baseline.npz")
baseline_indices = baseline["first_sample"]
baseline_features = baseline["features"]

# Predict missing samples and feature frames
missing_samples = len(SKIP) * PACKET_SIZE

expected_missing = []

for start in baseline_indices:
    for packet in SKIP:
        missing_start = packet * PACKET_SIZE
        missing_end = missing_start + PACKET_SIZE

        if start < missing_end and start + WIN > missing_start:
            expected_missing.append(start)
            break

expected_missing = np.array(expected_missing)

expected_indices = np.setdiff1d(
    baseline_indices,
    expected_missing
)

board = Board("COM12", 921600, timeout=120)

try:
    print("===== MISSION 4: FULL PACKET LOSS TEST =====")
    print("Total clips:", TOTAL_CLIPS)
    print("Packets intentionally dropped:", SKIP)
    print("Predicted missing samples:", missing_samples)
    print("Predicted missing frames:", len(expected_missing))
    print("Predicted missing indices:", expected_missing)

    print("\nStreaming all 144 clips... Please wait.")

    result = board.stream(
        samples.tobytes(),
        fs=FS,
        fmt="i16",
        win=WIN,
        hop=HOP,
        nfft=512,
        mels=40,
        mfcc=0,
        feat=True,
        store="none",
        speed=1.0,
        samples_per_packet=PACKET_SIZE,
        skip=SKIP
    )

    summary = result["board"]
    features = result["features"]
    indices = result["first_sample"]

    print("\n===== STREAM RESULTS =====")
    print("Original samples:", len(samples))
    print("Packets sent:", result["packets_sent"])
    print("Expected features without loss:", result["expected_features"])
    print("Received features:", len(features))
    print("Lost features:", result["lost_features"])
    print("Return CRC errors:", result["bad_crc_back"])

    print("\n===== BOARD SUMMARY =====")
    print(summary)

    print("\n===== FRAME ALIGNMENT =====")

    actual_missing = np.setdiff1d(
        baseline_indices,
        indices
    )

    print("Expected missing indices:", expected_missing)
    print("Actual missing indices:", actual_missing)

    aligned = np.array_equal(indices, expected_indices)

    print("Correct frame alignment:", aligned)

    # Compare matching feature frames
    common, base_idx, loss_idx = np.intersect1d(
        baseline_indices,
        indices,
        return_indices=True
    )

    print("\n===== FEATURE ACCURACY =====")
    print("Matching frames:", len(common))

    if len(common) > 0:
        errors = np.abs(
            baseline_features[base_idx] -
            features[loss_idx]
        )

        mean_error = np.mean(errors)
        max_error = np.max(errors)

        print("Mean absolute error:", mean_error)
        print("Maximum absolute error:", max_error)
        print("Values exceeding 0.05 dB:",
              np.sum(errors > 0.05))
    else:
        max_error = float("inf")

    print("\n===== FINAL VERIFICATION =====")

    if (
        summary is not None
        and summary["why"] == "end"
        and summary["seq_gaps"] == 3
        and summary["samples"] == len(samples) - missing_samples
        and summary["frames_ok"] == 7198
        and summary["bad_crc"] == 0
        and summary["bad_len"] == 0
        and summary["dup"] == 0
        and summary["uart_errors"] == 0
        and result["packets_sent"] == 7197
        and result["bad_crc_back"] == 0
        and result["lost_features"] == 5
        and features.shape == (7194, 40)
        and aligned
        and max_error <= 0.05
    ):
        print("PASS: Packet loss correctly handled!")
    else:
        print("FAIL: Unexpected errors detected")

    np.savez(
        "mission4_full_loss.npz",
        features=features,
        first_sample=indices,
        missing_indices=actual_missing,
        compute_us=result["compute_us"],
        lag_s=result["lag_s"]
    )

    print("\nResults saved: mission4_full_loss.npz")

finally:
    board.close()