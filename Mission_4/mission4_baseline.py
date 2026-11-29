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

# Generate all 144 seconds of audio
audio = np.concatenate([
    get_clip(TEAM, i, fs=FS, antialias=True)
    for i in range(TOTAL_CLIPS)
])

samples = np.round(audio * 32767).astype("<i2")
payload = samples.tobytes()

expected_packets = (len(samples) + 319) // 320
expected_frames = 1 + (len(samples) - WIN) // HOP
expected_indices = np.arange(expected_frames) * HOP

board = Board("COM12", 921600, timeout=120)

try:
    print("===== MISSION 4: FULL BASELINE TEST =====")
    print("Total clips:", TOTAL_CLIPS)
    print("Audio duration:", len(samples) / FS)
    print("Total samples:", len(samples))
    print("Payload bytes:", len(payload))
    print("Predicted packets:", expected_packets)
    print("Predicted features:", expected_frames)

    print("\nStreaming all 144 clips... Please wait.")

    result = board.stream(
        payload,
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
        samples_per_packet=320,
        skip=()
    )

    summary = result["board"]
    features = result["features"]

    print("\n===== STREAM RESULTS =====")
    print("Packets sent:", result["packets_sent"])
    print("Expected features:", expected_frames)
    print("Received features:", len(features))
    print("Lost features:", result["lost_features"])
    print("Return CRC errors:", result["bad_crc_back"])
    print("Feature matrix shape:", features.shape)

    print("\n===== BOARD SUMMARY =====")
    print(summary)

    print("\n===== FRAME INDICES =====")
    print("First 10:", result["first_sample"][:10])
    print("Last 10:", result["first_sample"][-10:])

    aligned = np.array_equal(
        result["first_sample"],
        expected_indices
    )

    print("Correct frame alignment:", aligned)

    print("\n===== VERIFICATION =====")

    if (
        summary is not None
        and summary["why"] == "end"
        and summary["samples"] == len(samples)
        and summary["frames_ok"] == expected_packets + 1
        and summary["seq_gaps"] == 0
        and summary["bad_crc"] == 0
        and summary["bad_len"] == 0
        and summary["dup"] == 0
        and summary["uart_errors"] == 0
        and result["packets_sent"] == expected_packets
        and result["lost_features"] == 0
        and result["bad_crc_back"] == 0
        and features.shape == (expected_frames, 40)
        and np.all(np.isfinite(features))
        and aligned
    ):
        print("PASS: Full dataset streamed without loss!")
    else:
        print("FAIL: Streaming errors detected")

    np.savez(
        "mission4_full_baseline.npz",
        features=features,
        first_sample=result["first_sample"],
        compute_us=result["compute_us"],
        lag_s=result["lag_s"]
    )

    print("\nResults saved: mission4_full_baseline.npz")

finally:
    board.close()