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

WIN = 480
HOP = 160
NFFT = 512
MELS = 40
PACKET_SIZE = 320
TOLERANCE = 0.05

SPEEDS = [1, 2, 3, 4, 5]

# Same audio and quantization as previous experiment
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

expected_packets = (
    len(samples) + PACKET_SIZE - 1
) // PACKET_SIZE

results = []
reference = None
fastest_pass = None
first_failure = None

np.save("mission4_hop160_quantized_audio.npy", samples)


def run_test(speed):

    speed_name = "unlimited" if speed == 0 else str(speed)

    print(f"\n===== SPEED: {speed_name} =====")

    board = Board(PORT, BAUD, timeout=120)

    try:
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
            samples_per_packet=PACKET_SIZE
        )
    finally:
        board.close()

    summary = result["board"] or {}
    features = np.asarray(result["features"])
    indices = np.asarray(result["first_sample"])

    aligned = np.array_equal(
        indices, expected_indices
    )

    throughput = len(payload) / result["send_seconds"]
    actual_speed = throughput / (FS * 2)

    passed = (
        summary.get("why") == "end"
        and summary.get("samples") == len(samples)
        and summary.get("frames_ok") == expected_packets + 1
        and summary.get("seq_gaps") == 0
        and summary.get("bad_crc") == 0
        and summary.get("bad_len") == 0
        and summary.get("dup") == 0
        and summary.get("uart_errors") == 0
        and result["packets_sent"] == expected_packets
        and result["lost_features"] == 0
        and result["bad_crc_back"] == 0
        and features.shape == (expected_frames, MELS)
        and np.all(np.isfinite(features))
        and aligned
    )

    np.savez_compressed(
        f"mission4_hop160_speed_{speed_name}.npz",
        features=features,
        first_sample=indices,
        compute_us=result["compute_us"]
    )

    print("Board summary:", summary)
    print("Packets sent:", result["packets_sent"])
    print("Expected samples:", len(samples))
    print("Expected features:", expected_frames)
    print("Received features:", len(features))
    print("Lost features:", result["lost_features"])
    print("Return CRC errors:", result["bad_crc_back"])
    print("Full alignment:", aligned)
    print(f"Host sending rate: {throughput:.2f} B/s")
    print(f"Actual host speed: {actual_speed:.2f}x")
    print("Status:", "PASS" if passed else "FAIL")

    row = {
        "Requested Speed": speed_name,
        "Actual Host Speed": actual_speed,
        "Host Sending Rate B/s": throughput,
        "Baud": BAUD,
        "Hop": HOP,
        "Packet Size": PACKET_SIZE,
        "Packets Sent": result["packets_sent"],
        "Frames OK": summary.get("frames_ok"),
        "Expected Samples": len(samples),
        "Received Samples": summary.get("samples"),
        "Expected Features": expected_frames,
        "Received Features": len(features),
        "Lost Features": result["lost_features"],
        "Sequence Gaps": summary.get("seq_gaps"),
        "Bad CRC": summary.get("bad_crc"),
        "Bad Length": summary.get("bad_len"),
        "Duplicates": summary.get("dup"),
        "UART Errors": summary.get("uart_errors"),
        "Return CRC Errors": result["bad_crc_back"],
        "End Reason": summary.get("why"),
        "Full Alignment": aligned,
        "Status": "PASS" if passed else "FAIL"
    }

    results.append(row)

    return passed, features, indices


def compare_surviving_frames(ref, features, indices, name):

    print(f"\n===== ALIGNMENT CHECK: {name} =====")

    ref_features, ref_indices = ref

    reference_map = {
        int(index): feature
        for index, feature in zip(
            ref_indices, ref_features
        )
    }

    matched = 0
    unmatched = 0
    correct = 0
    incorrect = 0
    errors = []
    comparison_rows = []

    for index, feature in zip(indices, features):

        index = int(index)

        if index not in reference_map:
            unmatched += 1

            comparison_rows.append({
                "First Sample": index,
                "Maximum Error dB": "",
                "Status": "UNMATCHED"
            })

            continue

        matched += 1

        difference = np.abs(
            feature - reference_map[index]
        )

        max_error = float(np.max(difference))
        errors.extend(difference.tolist())

        frame_pass = (
            np.all(np.isfinite(difference))
            and max_error <= TOLERANCE
        )

        if frame_pass:
            correct += 1
        else:
            incorrect += 1

        comparison_rows.append({
            "First Sample": index,
            "Maximum Error dB": max_error,
            "Status": "PASS" if frame_pass else "FAIL"
        })

    duplicate_indices = (
        len(indices) - len(np.unique(indices))
    )

    print("Surviving frames:", len(features))
    print("Matched frames:", matched)
    print("Unmatched frames:", unmatched)
    print("Duplicate indices:", duplicate_indices)
    print("Correct frames:", correct)
    print("Incorrect frames:", incorrect)

    if errors:
        print("Mean absolute error:", np.mean(errors), "dB")
        print("Maximum absolute error:", np.max(errors), "dB")

    alignment_pass = (
        len(features) > 0
        and len(features) == len(indices)
        and matched == len(features)
        and unmatched == 0
        and incorrect == 0
        and duplicate_indices == 0
    )

    print(
        "Surviving-frame verification:",
        "PASS" if alignment_pass else "FAIL"
    )

    with open(
        f"mission4_alignment_{name}.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "First Sample",
                "Maximum Error dB",
                "Status"
            ]
        )

        writer.writeheader()
        writer.writerows(comparison_rows)


try:

    print("===== UART SPEED AND ALIGNMENT TEST =====")
    print("Port:", PORT)
    print("Baud:", BAUD)
    print("Hop:", HOP)
    print("Packet size:", PACKET_SIZE)
    print("Expected samples:", len(samples))
    print("Expected features:", expected_frames)
    print("Tolerance:", TOLERANCE, "dB")

    # Part 1: Find fastest tested zero-loss speed
    for speed in SPEEDS:

        passed, features, indices = run_test(speed)

        if passed:

            fastest_pass = speed

            if reference is None:
                reference = (
                    features.copy(),
                    indices.copy()
                )

        else:

            first_failure = speed

            if reference is not None:
                compare_surviving_frames(
                    reference,
                    features,
                    indices,
                    str(speed)
                )

            break

    # Part 2: Repeat unlimited-speed loss condition
    # and compare surviving features with reference
    if reference is not None:

        print("\n===== UNLIMITED SPEED ALIGNMENT TEST =====")

        passed, features, indices = run_test(0)

        compare_surviving_frames(
            reference,
            features,
            indices,
            "unlimited"
        )

    else:
        print("No lossless reference available.")
        print("Alignment verification cannot proceed.")

finally:

    if results:

        with open(
            "mission4_uart_speed_alignment_results.csv",
            "w",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys()
            )

            writer.writeheader()
            writer.writerows(results)

        print("\nSpeed results saved to CSV")

print("\n===== FINAL RESULTS =====")
print("Fastest tested zero-loss speed:", fastest_pass)
print("First failed scheduled speed:", first_failure)