# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)


import numpy as np
import time
from board_link import Board

FS = 16000
WIN = 480
HOP = 320
NFFT = 512
MELS = 40

# Load the same dataset
data = np.load("mission5_dataset.npz")

audio_data = data["audio"]
labels = data["labels"]
clip_ids = data["clip_ids"]

all_frames = []
all_features = []
all_compute_us = []

expected_indices = np.arange(49) * HOP

board = Board("COM12", 921600)

start_time = time.perf_counter()

try:
    print("===== ESP32 FEATURE EXTRACTION =====")

    for i, samples in enumerate(audio_data):

        result = board.stream(
            samples.tobytes(),
            fs=FS,
            fmt="i16",
            win=WIN,
            hop=HOP,
            nfft=NFFT,
            mels=MELS,
            mfcc=0,
            feat=True,
            store="none",
            speed=1.0,
            samples_per_packet=320
        )

        frames = result["features"]
        summary = result["board"]

        # Verify successful transmission
        if (
            summary is None
            or summary["why"] != "end"
            or summary["samples"] != len(samples)
            or summary["seq_gaps"] != 0
            or summary["bad_crc"] != 0
            or summary["bad_len"] != 0
            or summary["dup"] != 0
            or summary["uart_errors"] != 0
            or result["bad_crc_back"] != 0
            or result["lost_features"] != 0
            or frames.shape != (49, 40)
            or not np.all(np.isfinite(frames))
            or not np.array_equal(
                result["first_sample"],
                expected_indices
            )
        ):
            raise RuntimeError(
                f"Streaming failed for clip {clip_ids[i]}"
            )

        mean = np.mean(frames, axis=0)
        std = np.std(frames, axis=0)

        feature_vector = np.concatenate([mean, std])

        all_frames.append(frames)
        all_features.append(feature_vector)
        all_compute_us.extend(result["compute_us"])

        print(
            f"Clip {i + 1}/144 | "
            f"Class: {labels[i]} | "
            f"Frames: {len(frames)} | PASS"
        )

    all_frames = np.array(all_frames)
    all_features = np.array(all_features)
    all_compute_us = np.array(all_compute_us)

    np.savez(
        "mission5_board_features.npz",
        frames=all_frames,
        features=all_features,
        labels=labels,
        clip_ids=clip_ids,
        compute_us=all_compute_us
    )

    print("\n===== FINAL RESULTS =====")
    print("Total clips:", len(all_features))
    print("Raw feature shape:", all_frames.shape)
    print("Classification feature shape:", all_features.shape)
    print("NaN values:", np.isnan(all_features).sum())
    print("Infinite values:", np.isinf(all_features).sum())

    print("Average compute time (ms):",
          np.mean(all_compute_us) / 1000)

    print("Maximum compute time (ms):",
          np.max(all_compute_us) / 1000)

    print("Total execution time (seconds):",
          round(time.perf_counter() - start_time, 2))

    print("\nSUCCESS: ESP32 features extracted!")

finally:
    board.close()
