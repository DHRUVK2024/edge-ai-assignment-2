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
CLIP_ID = 0
FS = 16000

# Generate the same audio used on the laptop
audio = get_clip(TEAM, CLIP_ID, fs=FS, antialias=True)

# Convert to int16
samples = np.round(audio * 32767).astype("<i2")
payload = samples.tobytes()

# Connect to ESP32
board = Board("COM12", 921600)

try:
    print("Sending audio to ESP32...")

    result = board.stream(
        payload,
        fs=FS,
        fmt="i16",
        scale=1.0,
        win=480,
        hop=320,
        nfft=512,
        mels=40,
        mfcc=0,
        feat=True,
        store="none",
        speed=1.0,
        samples_per_packet=320
    )

    features = result["features"]

    print("\n===== ESP32 FEATURE EXTRACTION =====")
    print("Expected frames:", result["expected_features"])
    print("Received frames:", len(features))
    print("Lost frames:", result["lost_features"])
    print("Return CRC errors:", result["bad_crc_back"])
    print("Feature matrix shape:", features.shape)

    print("\n===== BOARD SUMMARY =====")
    print(result["board"])

    if len(features) > 0:
        print("\nFirst frame features:")
        print(features[0])

        print("\n===== COMPUTATION TIME =====")
        print("Average (ms):", np.mean(result["compute_us"]) / 1000)
        print("Maximum (ms):", np.max(result["compute_us"]) / 1000)

        np.save("mission3_board.npy", features)
        np.save("mission3_frame_indices.npy", result["first_sample"])
        np.save("mission3_compute_us.npy", result["compute_us"])
        np.save("mission3_lag.npy", result["lag_s"])

        print("\nBoard features and timing saved!")

finally:
    board.close()
