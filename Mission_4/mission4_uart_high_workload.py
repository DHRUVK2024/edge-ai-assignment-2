# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)

import csv
import numpy as np
from team_audio import get_clip
from board_link import Board

TEAM = 8
FS = 16000
PORT = "COM11"
BAUD = 2000000

PACKET_SIZES = [320, 160, 64, 32, 16, 8]

WIN = 480
HOP = 160
NFFT = 512
MELS = 40

# Load five seconds of audio
audio = np.concatenate([
    get_clip(TEAM, i, fs=FS, antialias=True)
    for i in range(5)
])

samples = np.clip(
    np.round(audio * 32767),
    -32768,
    32767
).astype("<i2")

payload = samples.tobytes()

expected_frames = 1 + (len(samples) - WIN) // HOP
expected_indices = np.arange(expected_frames) * HOP

results = []

board = Board(PORT, BAUD, timeout=120)

try:

    print("===== UART HIGH WORKLOAD STRESS TEST =====")
    print("Window: 30 ms")
    print("Hop: 10 ms")
    print("Feature budget: 10 ms")
    print("Port:", PORT)
    print("Baud rate:", BAUD)
    print("Features: ON")
    print("Speed: Unlimited")
    print("Audio duration:", len(samples) / FS)
    print("Expected features:", expected_frames)

    for packet_size in PACKET_SIZES:

        expected_packets = (
            len(samples) + packet_size - 1
        ) // packet_size

        print(f"\n===== PACKET SIZE: {packet_size} =====")
        print("Expected packets:", expected_packets)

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
            speed=0,
            samples_per_packet=packet_size
        )

        summary = result["board"]
        features = result["features"]

        throughput = len(payload) / result["send_seconds"]
        actual_speed = throughput / (FS * 2)

        aligned = np.array_equal(
            result["first_sample"],
            expected_indices
        )

        print("Packets sent:", result["packets_sent"])
        print("Expected features:", expected_frames)
        print("Received features:", len(features))
        print("Lost features:", result["lost_features"])
        print("Return CRC errors:", result["bad_crc_back"])
        print("Correct alignment:", aligned)
        print(f"Host sending rate: {throughput:.2f} bytes/sec")
        print(f"Host sending speed: {actual_speed:.2f}x")
        print("Board summary:", summary)

        compute_ms = np.asarray(
            result["compute_us"]
        ) / 1000

        avg_ms = (
            float(np.mean(compute_ms))
            if len(compute_ms) else None
        )

        max_ms = (
            float(np.max(compute_ms))
            if len(compute_ms) else None
        )

        print("Average computation time:", avg_ms, "ms")
        print("Maximum computation time:", max_ms, "ms")

        passed = (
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
            and features.shape == (expected_frames, MELS)
            and np.all(np.isfinite(features))
            and aligned
        )

        status = "PASS" if passed else "FAIL"

        results.append({
            "Port": PORT,
            "Baud": BAUD,
            "Window Samples": WIN,
            "Hop Samples": HOP,
            "Requested Speed": "Unlimited",
            "Packet Size": packet_size,
            "Expected Packets": expected_packets,
            "Packets Sent": result["packets_sent"],
            "Frames OK": summary.get("frames_ok") if summary else None,
            "Samples Received": summary.get("samples") if summary else None,
            "Sequence Gaps": summary.get("seq_gaps") if summary else None,
            "Bad CRC": summary.get("bad_crc") if summary else None,
            "Bad Length": summary.get("bad_len") if summary else None,
            "Duplicates": summary.get("dup") if summary else None,
            "UART Errors": summary.get("uart_errors") if summary else None,
            "Board End Reason": summary.get("why") if summary else None,
            "Expected Features": expected_frames,
            "Received Features": len(features),
            "Lost Features": result["lost_features"],
            "Return CRC Errors": result["bad_crc_back"],
            "Host Sending Rate B/s": throughput,
            "Host Sending Speed": actual_speed,
            "Average Compute ms": avg_ms,
            "Maximum Compute ms": max_ms,
            "Correct Alignment": aligned,
            "Status": status
        })

        if passed:
            print("PASS: Zero-loss streaming")
        else:
            print("FAIL: Streaming errors detected")
            break

finally:
    board.close()

    if results:
        with open(
            "mission4_uart_high_workload_results.csv",
            "w",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys()
            )

            writer.writeheader()
            writer.writerows(results)

        print("\nResults saved to CSV")

print("\n===== FINAL STRESS TEST RESULT =====")

failed = [r for r in results if r["Status"] == "FAIL"]

if failed:
    print("First failed packet size:",
          failed[0]["Packet Size"])
    print("Inspect error counters to determine failure type.")

elif len(results) == len(PACKET_SIZES):
    print("All packet sizes passed.")
    print("No natural UART packet loss observed.")

else:
    print("Test incomplete.")