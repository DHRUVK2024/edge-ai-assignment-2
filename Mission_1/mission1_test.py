# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)

import numpy as np
from board_link import Board

# Audio settings
fs = 16000
duration = 5

# Generate 5 seconds of silent audio (float32)
samples = np.zeros(fs * duration, dtype="<f4")
payload = samples.tobytes()

# Connect to ESP32 using UART
board = Board("COM12",921600)

try:
    result = board.stream(
        payload,
        fs=fs,
        fmt="f32",
        feat=False,
        store="none",
        speed=1.0,
        samples_per_packet=320
    )

    # Transfer statistics
    bytes_sent = result["bytes_sent"]
    seconds = result["send_seconds"]
    throughput = bytes_sent / seconds

    print("\n===== TRANSFER RESULTS =====")
    print("Bytes sent:", bytes_sent)
    print("Transfer time:", round(seconds, 3), "seconds")
    print("Throughput:", round(throughput, 2), "bytes/second")
    print("Packets sent:", result["packets_sent"])

    # Feature debugging
    print("\n===== FEATURE RESULTS =====")
    print("Expected features:", result["expected_features"])
    print("Received features:", len(result["features"]))
    print("Lost features:", result["lost_features"])
    print("Return CRC errors:", result["bad_crc_back"])

    # Board summary
    print("\n===== BOARD SUMMARY =====")
    print(result["board"])

finally:
    board.close()