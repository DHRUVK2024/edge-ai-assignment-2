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
PORT = "COM11"
BAUD = 2000000

SPEEDS = [1, 2, 4, 5, 6, 7, 8, 0]

WIN = 480
HOP = 320
NFFT = 512
MELS = 40

audio = np.concatenate([
    get_clip(TEAM, i, fs=FS, antialias=True)
    for i in range(5)
])

samples = np.round(audio * 32767).astype("<i2")
payload = samples.tobytes()

expected_frames = 1 + (len(samples) - WIN) // HOP

expected_indices = np.arange(expected_frames) * HOP

successful_results = []

board = Board(PORT, BAUD, timeout=120)

try:
    print("===== MAXIMUM ZERO-LOSS SPEED TEST =====")
    print("Port:", PORT, "(UART)")
    print("Baud rate:", BAUD)
    print("Features: ON")
    print("Audio duration:", len(samples) / FS, "seconds")
    print("Expected frames:", expected_frames)

    for speed in SPEEDS:

        speed_label = "Unlimited" if speed == 0 else f"{speed}x"

        print(f"\n===== SPEED: {speed_label} =====")

        result = board.stream(
            payload,
            fs=FS,
            fmt="i16",
            scale=1.0,
            win=WIN,
            hop=HOP,
            nfft=NFFT,
            mels=MELS,
            mfcc=0,
            feat=True,
            store="none",
            speed=speed,
            samples_per_packet=320
        )

        summary = result["board"]

        received_features = result["features"]

        print("Expected features:", expected_frames)
        print("Received features:", len(received_features))
        print("Lost features:", result["lost_features"])
        print("Return CRC errors:", result["bad_crc_back"])

        throughput = len(payload) / result["send_seconds"]
        actual_speed = throughput / (FS * 2)

        print(f"Throughput: {throughput:.2f} bytes/sec")
        print(f"Actual streaming speed: {actual_speed:.2f}x")
        print("Board summary:", summary)

        # Verify feature frame alignment
        aligned = np.array_equal(
            result["first_sample"],
            expected_indices
        )

        print("Correct frame alignment:", aligned)

        # Measure computation time
        if len(received_features) > 0:

            compute_ms = np.asarray(
                result["compute_us"]
            ) / 1000

            print(
                "Average computation time:",
                np.mean(compute_ms),
                "ms"
            )

            print(
                "Maximum computation time:",
                np.max(compute_ms),
                "ms"
            )

            print(
                "Frames exceeding 20 ms:",
                np.sum(compute_ms > 20)
            )

        if summary is None:
            print("FAIL: Board summary missing")
            break

        if (
            summary["why"] == "end"
            and summary["samples"] == len(samples)
            and summary["seq_gaps"] == 0
            and summary["bad_crc"] == 0
            and summary["bad_len"] == 0
            and summary["dup"] == 0
            and summary["uart_errors"] == 0
            and result["lost_features"] == 0
            and result["bad_crc_back"] == 0
            and received_features.shape == (expected_frames, MELS)
            and np.all(np.isfinite(received_features))
            and aligned
        ):

            print("PASS: Zero-loss streaming")

            successful_results.append(
                (speed_label, throughput, actual_speed)
            )

        else:
            print("FAIL: Streaming errors detected")
            break

    print("\n===== FINAL RESULT =====")

    if successful_results:

        best = max(
            successful_results,
            key=lambda x: x[1]
        )

        print("Best speed setting:", best[0])

        print(
            f"Maximum throughput: {best[1]:.2f} bytes/sec"
        )

        print(
            f"Maximum actual speed: {best[2]:.2f}x"
        )

    else:
        print("No successful speed found")

finally:
    board.close()