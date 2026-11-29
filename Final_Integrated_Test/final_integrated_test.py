# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)

import numpy as np
import zlib
from team_audio import get_clip
from board_link import Board

TEAM = 8
FS = 16000
WIN = 480
HOP = 320
MELS = 40

print("===== FINAL INTEGRATED TEST =====")

audio = np.concatenate([
    get_clip(TEAM, i, fs=FS, antialias=True)
    for i in range(144)
])

samples = np.round(audio * 32767).astype("<i2")
payload = samples.tobytes()

expected_crc = zlib.crc32(payload)
expected_packets = len(samples) // HOP
expected_frames = 1 + (len(samples) - WIN) // HOP

print("Total clips: 144")
print("Audio duration:", len(samples) / FS)
print("Total samples:", len(samples))
print("Payload bytes:", len(payload))
print("Expected packets:", expected_packets)
print("Expected features:", expected_frames)
print(f"Laptop CRC: {expected_crc:08x}")

board = Board("COM12", 921600, timeout=120)

try:
    print("\nStreaming audio with features and storage ON...")

    result = board.stream(
        payload,
        fs=FS,
        fmt="i16",
        scale=1.0,
        win=WIN,
        hop=HOP,
        nfft=512,
        mels=MELS,
        mfcc=0,
        feat=True,
        store="psram",
        max_bytes=len(payload),
        speed=1.0,
        samples_per_packet=320
    )

    summary = result["board"]

    print("\n===== STREAMING RESULTS =====")
    print("Board summary:", summary)
    print("Packets sent:", result["packets_sent"])
    print("Features received:", len(result["features"]))
    print("Lost features:", result["lost_features"])
    print("Return CRC errors:", result["bad_crc_back"])

    aligned = np.array_equal(
        result["first_sample"],
        np.arange(expected_frames) * HOP
    )

    print("Correct frame alignment:", aligned)

    assert summary is not None
    assert summary["why"] == "end"
    assert summary["samples"] == len(samples)
    assert summary["stored"] == len(payload)
    assert summary["store_full"] == 0
    assert result["packets_sent"] == expected_packets
    assert summary["frames_ok"] == expected_packets + 1

    for key in [
        "seq_gaps", "bad_crc", "bad_len",
        "dup", "uart_errors"
    ]:
        assert summary[key] == 0, key

    assert result["lost_features"] == 0
    assert result["bad_crc_back"] == 0
    assert result["features"].shape == (expected_frames, MELS)
    assert np.all(np.isfinite(result["features"]))
    assert aligned

    compute_ms = np.asarray(result["compute_us"]) / 1000

    print("Average computation time:", np.mean(compute_ms), "ms")
    print("Maximum computation time:", np.max(compute_ms), "ms")
    print("Frames exceeding 20 ms:", np.sum(compute_ms > 20))

    assert np.all(compute_ms <= 20)

    print("PASS: Streaming and feature extraction")

    print("\n===== SAVING TO FLASH =====")

    save_result = board.save()

    print("Save result:", save_result)

    assert save_result["n"] == len(payload)
    assert save_result["crc"] == expected_crc

    print("PASS: Flash save and CRC verification")

    np.savez_compressed(
        "final_integrated_features.npz",
        features=result["features"],
        first_sample=result["first_sample"],
        compute_us=result["compute_us"],
        lag_s=result["lag_s"]
    )

    print("\n===== INTEGRATED TEST PASSED =====")
    print("Next step: Power-cycle and verify flash data")

finally:
    board.close()