# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)

import numpy as np
import csv
from team_audio import get_clip
from board_link import Board

TEAM = 8
FS = 16000
BAUD = 921600
WIN = 480
HOP = 320

audio = np.concatenate([
    get_clip(TEAM, i, fs=FS, antialias=True)
    for i in range(5)
])

samples = np.round(audio * 32767).astype("<i2")
payload = samples.tobytes()

expected_frames = 1 + (len(samples) - WIN) // HOP
expected_indices = np.arange(expected_frames) * HOP

configurations = [
    ("COM11", False, [1, 2, 2.5, 2.75, 3, 4, 0]),
    ("COM11", True, [1, 2, 2.5, 2.75, 3, 4, 0]),
    ("COM12", False, [1, 2, 4, 5, 6, 7, 8, 0]),
    ("COM12", True, [1, 2, 4, 5, 6, 7, 8, 0])
]

all_results = []
best_results = []

for port, feat, speeds in configurations:

    mode = "ON" if feat else "OFF"

    print(f"\n===== {port} | FEATURES {mode} =====")

    successful = []

    board = Board(port, BAUD, timeout=30)

    try:
        for speed in speeds:

            speed_label = "Unlimited" if speed == 0 else f"{speed}x"

            print(f"\n--- Speed: {speed_label} ---")

            result = board.stream(
                payload,
                fs=FS,
                fmt="i16",
                scale=1.0,
                win=WIN,
                hop=HOP,
                nfft=512,
                mels=40,
                mfcc=0,
                feat=feat,
                store="none",
                speed=speed,
                samples_per_packet=320
            )

            summary = result["board"]
            received = len(result["features"])

            throughput = len(payload) / result["send_seconds"]
            actual_speed = throughput / (FS * 2)

            expected = expected_frames if feat else 0

            alignment = (
                np.array_equal(
                    result["first_sample"],
                    expected_indices
                ) if feat else True
            )

            passed = (
                summary is not None
                and summary["why"] == "end"
                and summary["samples"] == len(samples)
                and summary["frames_ok"] == 251
                and all(summary[k] == 0 for k in [
                    "seq_gaps",
                    "bad_crc",
                    "bad_len",
                    "dup",
                    "uart_errors"
                ])
                and received == expected
                and result["lost_features"] == 0
                and result["bad_crc_back"] == 0
                and alignment
                and (
                    not feat
                    or (
                        result["features"].shape == (expected, 40)
                        and np.all(np.isfinite(result["features"]))
                    )
                )
            )

            status = "PASS" if passed else "FAIL"

            print(f"Throughput: {throughput:.2f} B/s")
            print(f"Actual speed: {actual_speed:.2f}x")
            print("Expected features:", expected)
            print("Received features:", received)
            print("Correct alignment:", alignment)
            print("Board summary:", summary)
            print("Result:", status)

            row = [
                port,
                BAUD,
                mode,
                speed_label,
                round(throughput, 2),
                round(actual_speed, 2),
                expected,
                received,
                status
            ]

            all_results.append(row)

            if passed:
                successful.append(row)
            else:
                break

    finally:
        board.close()

    if successful:
        best = max(successful, key=lambda x: x[4])
        best_results.append(best)

        print("\nBest successful setting:", best[3])
        print("Maximum verified throughput:", best[4], "B/s")


headers = [
    "Port",
    "Baud",
    "Features",
    "Requested Speed",
    "Host Sending Rate (B/s)",
    "Actual Speed",
    "Expected Features",
    "Received Features",
    "Status"
]

with open("mission3_speed_comparison.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(headers)
    writer.writerows(all_results)

with open("mission3_best_speeds.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(headers)
    writer.writerows(best_results)

print("\n===== FINAL SPEED COMPARISON =====")

for row in best_results:
    print(
        f"{row[0]} | Features {row[2]} | "
        f"{row[4]} B/s | {row[5]}x"
    )

print("\nResults saved:")
print("mission3_speed_comparison.csv")
print("mission3_best_speeds.csv")