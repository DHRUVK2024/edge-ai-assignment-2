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
SPEEDS = [1, 2, 2.5, 2.75, 3, 4, 0]

audio = np.concatenate([
    get_clip(TEAM, i, fs=FS, antialias=True)
    for i in range(5)
])

samples = np.round(audio * 32767).astype("<i2")
payload = samples.tobytes()

successful_results = []

board = Board("COM11", 921600)

try:
    print("===== MAXIMUM ZERO-LOSS SPEED TEST =====")
    print("Port: COM11 (UART)")
    print("Baud rate: 921600")
    print("Features: OFF")

    for speed in SPEEDS:

        speed_label = "Unlimited" if speed == 0 else f"{speed}x"

        print(f"\n===== SPEED: {speed_label} =====")

        result = board.stream(
            payload,
            fs=FS,
            fmt="i16",
            win=480,
            hop=320,
            nfft=512,
            mels=40,
            mfcc=0,
            feat=False,
            store="none",
            speed=speed,
            samples_per_packet=320
        )

        summary = result["board"]

        print("Expected features:", result["expected_features"])
        print("Received features:", len(result["features"]))
        print("Lost features:", result["lost_features"])
        print("Return CRC errors:", result["bad_crc_back"])

        throughput = len(payload) / result["send_seconds"]
        actual_speed = throughput / (FS * 2)

        print(f"Throughput: {throughput:.2f} bytes/sec")
        print(f"Actual streaming speed: {actual_speed:.2f}x")
        print("Board summary:", summary)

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
            and len(result["features"]) == 0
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

        best = max(successful_results, key=lambda x: x[1])

        print("Best speed setting:", best[0])
        print(f"Maximum throughput: {best[1]:.2f} bytes/sec")
        print(f"Maximum actual speed: {best[2]:.2f}x")

    else:
        print("No successful speed found")

finally:
    board.close()