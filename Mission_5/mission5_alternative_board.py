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
from team_audio import get_clip, clip_list

TEAM = 8
PORT = "COM12"
BAUD = 921600
MELS = 40

configurations = [
    {
        "name": "int8_scale1",
        "fs": 16000,
        "fmt": "i8",
        "scale": 1.0,
        "antialias": True,
        "win": 480,
        "hop": 320,
        "nfft": 512
    },
    {
        "name": "int8_scale01",
        "fs": 16000,
        "fmt": "i8",
        "scale": 0.1,
        "antialias": True,
        "win": 480,
        "hop": 320,
        "nfft": 512
    },
    {
        "name": "8khz_no_antialias",
        "fs": 8000,
        "fmt": "i16",
        "scale": 1.0,
        "antialias": False,
        "win": 240,
        "hop": 160,
        "nfft": 256
    }
]

metadata = clip_list(TEAM)

clip_ids = np.array([c[0] for c in metadata])
labels = np.array([c[1] for c in metadata])

board = Board(PORT, BAUD, timeout=120)

try:

    for cfg in configurations:

        print("\n" + "=" * 50)
        print("EXPERIMENT:", cfg["name"])
        print("Configuration:", cfg)
        print("=" * 50)

        start_time = time.perf_counter()

        all_frames = []
        all_features = []
        all_compute_us = []
        all_audio = []
        all_clipped = []

        expected_frames = (
            1 + (cfg["fs"] - cfg["win"]) // cfg["hop"]
        )

        expected_indices = (
            np.arange(expected_frames) * cfg["hop"]
        )

        for i, clip_id in enumerate(clip_ids):

            # Load original audio
            audio = get_clip(
                TEAM,
                int(clip_id),
                fs=cfg["fs"],
                antialias=cfg["antialias"]
            )

            # Select quantisation format
            if cfg["fmt"] == "i8":

                qmax = 127
                qmin = -128
                dtype = "i1"

            else:

                qmax = 32767
                qmin = -32768
                dtype = "<i2"

            # Quantise audio
            scaled = np.round(
                audio / cfg["scale"] * qmax
            )

            clipped = np.sum(
                (scaled < qmin) | (scaled > qmax)
            )

            samples = np.clip(
                scaled, qmin, qmax
            ).astype(dtype)

            # Stream audio to ESP32
            result = board.stream(
                samples.tobytes(),
                fs=cfg["fs"],
                fmt=cfg["fmt"],
                scale=cfg["scale"],
                win=cfg["win"],
                hop=cfg["hop"],
                nfft=cfg["nfft"],
                mels=MELS,
                mfcc=0,
                feat=True,
                store="none",
                speed=1.0,
                samples_per_packet=cfg["hop"]
            )

            frames = result["features"]
            summary = result["board"]

            # Verify successful streaming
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
                or frames.shape != (expected_frames, MELS)
                or not np.all(np.isfinite(frames))
                or not np.array_equal(
                    result["first_sample"],
                    expected_indices
                )
            ):

                print("Board summary:", summary)

                raise RuntimeError(
                    f"Streaming failed for clip {clip_id}"
                )

            # Classification feature vector
            feature_vector = np.concatenate([
                np.mean(frames, axis=0),
                np.std(frames, axis=0)
            ])

            all_frames.append(frames)
            all_features.append(feature_vector)
            all_compute_us.extend(result["compute_us"])
            all_audio.append(samples)
            all_clipped.append(clipped)

            if (i + 1) % 24 == 0:

                print(
                    f"Processed {i + 1}/144 clips | "
                    f"Class: {labels[i]} | PASS"
                )

        all_frames = np.array(all_frames)
        all_features = np.array(all_features)
        all_compute_us = np.array(all_compute_us)
        all_audio = np.array(all_audio)
        all_clipped = np.array(all_clipped)

        filename = (
            f"mission5_{cfg['name']}_board.npz"
        )

        np.savez_compressed(
            filename,
            frames=all_frames,
            features=all_features,
            audio=all_audio,
            labels=labels,
            clip_ids=clip_ids,
            compute_us=all_compute_us,
            clipped_samples=all_clipped,
            fs=cfg["fs"],
            fmt=cfg["fmt"],
            scale=cfg["scale"],
            antialias=cfg["antialias"],
            win=cfg["win"],
            hop=cfg["hop"],
            nfft=cfg["nfft"],
            mels=MELS
        )

        print("\n===== EXPERIMENT RESULTS =====")

        print("Configuration:", cfg["name"])
        print("Total clips:", len(all_frames))
        print("Feature shape:", all_frames.shape)
        print("Classification shape:", all_features.shape)

        print("Audio payload bytes:", all_audio.nbytes)

        print("Clipped samples:", np.sum(all_clipped))

        print(
            "Clipping percentage:",
            100 * np.sum(all_clipped) / all_audio.size
        )

        print(
            "Average compute time (ms):",
            np.mean(all_compute_us) / 1000
        )

        print(
            "Maximum compute time (ms):",
            np.max(all_compute_us) / 1000
        )

        print(
            "Frames exceeding 20 ms:",
            np.sum(all_compute_us > 20000)
        )

        print(
            "Execution time (seconds):",
            round(time.perf_counter() - start_time, 2)
        )

        print("Saved:", filename)
        print("SUCCESS: Experiment completed!")

    print("\nALL THREE EXPERIMENTS COMPLETED!")

finally:

    board.close() 