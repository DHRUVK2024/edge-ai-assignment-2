# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)


import numpy as np
import zlib
from board_link import Board

fs = 16000
duration = 1

# Generate a 440 Hz audio signal
t = np.arange(fs * duration) / fs
audio = 0.8 * np.sin(2 * np.pi * 440 * t)

# Convert to int16
samples = np.round(audio * 32767).astype("<i2")
payload = samples.tobytes()

# Calculate laptop CRC
crc = zlib.crc32(payload)

board = Board("COM12", 921600)

try:
    result = board.stream(
        payload,
        fs=fs,
        fmt="i16",
        feat=False,
        store="psram",
        speed=1,
        samples_per_packet=320
    )

    print("\n===== STREAM RESULTS =====")
    print(result["board"])

    print("\n===== FLASH SAVE RESULTS =====")
    saved = board.save()
    print(saved)

    print("\n===== LAPTOP CRC =====")
    print(f"{crc:08x}")

finally:
    board.close()
