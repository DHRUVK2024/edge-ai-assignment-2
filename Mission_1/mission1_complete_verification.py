import sys
import csv
import math
import time
import json
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
from board_link import Board

UART = "COM11"
USB = "COM12"
DEFAULT_BAUD = 921600
DURATION = 5

BAUD_RATES = [921600, 115200, 2000000]
PACKET_SIZES = [8, 64, 320, 1024]
USB_SPEEDS = [1, 2, 4, 6, 8, 0]

CONFIGS = [
    (16000, "f32"),
    (16000, "i16"),
    (16000, "i8"),
    (8000, "i16"),
    (8000, "i8")
]

DTYPES = {
    "f32": "<f4",
    "i16": "<i2",
    "i8": "i1"
}

COUNTERS = [
    "bad_crc",
    "bad_len",
    "seq_gaps",
    "dup",
    "uart_errors"
]

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

CSV_PATH = OUT / f"mission1_new_results_{RUN_ID}.csv"
JSON_PATH = OUT / f"mission1_new_raw_{RUN_ID}.jsonl"

results = []


def save_results(row):
    results.append(row)

    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)


def test(board, experiment, port, baud,
         fs=16000, fmt="i16",
         packet_size=320, speed=1):

    samples = np.zeros(
        fs * DURATION,
        dtype=DTYPES[fmt]
    )

    payload = samples.tobytes()

    expected_samples = len(samples)
    expected_packets = math.ceil(
        expected_samples / packet_size
    )

    required_rate = fs * samples.itemsize

    speed_name = "Unlimited" if speed == 0 else speed

    print("\n" + "=" * 60)
    print("Experiment:", experiment)
    print("Port:", port)
    print("Baud:", baud)
    print("Sampling rate:", fs)
    print("Format:", fmt)
    print("Packet size:", packet_size)
    print("Requested speed:", speed_name)
    print("Expected samples:", expected_samples)
    print("Expected packets:", expected_packets)

    summary = {}
    result = {}
    error = ""

    try:
        result = board.stream(
            payload,
            fs=fs,
            fmt=fmt,
            scale=1.0,
            feat=False,
            store="none",
            speed=speed,
            samples_per_packet=packet_size
        )

        summary = result["board"] or {}

    except Exception as exc:
        error = repr(exc)
        print("EXCEPTION:", error)

    seconds = result.get("send_seconds")

    throughput = (
        len(payload) / seconds
        if seconds and seconds > 0
        else None
    )

    actual_speed = (
        throughput / required_rate
        if throughput is not None
        else None
    )

    integrity_pass = (
        not error
        and summary.get("why") == "end"
        and summary.get("samples") == expected_samples
        and summary.get("frames_ok") == expected_packets + 1
        and result.get("packets_sent") == expected_packets
        and result.get("bytes_sent") == len(payload)
        and all(summary.get(k) == 0 for k in COUNTERS)
        and result.get("bad_crc_back") == 0
    )

    # Allow 2% timing tolerance for paced tests.
    pacing_pass = (
        None if speed == 0 or actual_speed is None
        else actual_speed >= speed * 0.98
    )

    passed = (
        integrity_pass
        and (speed == 0 or pacing_pass is True)
    )

    received = summary.get("samples")

    missing = (
        expected_samples - received
        if received is not None
        else None
    )

    row = {
        "Run Type": "NEW VERIFICATION RUN",
        "Run ID": RUN_ID,
        "Experiment": experiment,
        "Port": port,
        "Baud": baud,
        "Sampling Rate": fs,
        "Format": fmt,
        "Packet Size": packet_size,
        "Requested Speed": speed_name,
        "Required B/s": required_rate,
        "Payload Bytes": len(payload),
        "Sending Seconds": seconds,
        "Host Sending B/s": throughput,
        "Actual Host Speed": actual_speed,
        "Expected Samples": expected_samples,
        "Received Samples": received,
        "Missing Samples": missing,
        "Expected Packets": expected_packets,
        "Packets Sent": result.get("packets_sent"),
        "Frames OK": summary.get("frames_ok"),
        "Bad CRC": summary.get("bad_crc"),
        "Bad Length": summary.get("bad_len"),
        "Sequence Gaps": summary.get("seq_gaps"),
        "Duplicates": summary.get("dup"),
        "UART Errors": summary.get("uart_errors"),
        "Return CRC Errors": result.get("bad_crc_back"),
        "End Reason": summary.get("why"),
        "Board Time ms": summary.get("ms"),
        "Integrity Pass": integrity_pass,
        "Pacing Pass": pacing_pass,
        "Status": "PASS" if passed else "FAIL",
        "Exception": error
    }

    print("Board summary:", summary)
    print("Received samples:", received)
    print("Missing samples:", missing)
    print("Packets sent:", result.get("packets_sent"))
    print("Return CRC errors:", result.get("bad_crc_back"))
    print("Transfer seconds:", seconds)
    print("Host sending rate:", throughput)
    print("Actual host speed:", actual_speed)
    print("Integrity:", "PASS" if integrity_pass else "FAIL")
    print("Pacing:", pacing_pass)
    print("Result:", row["Status"])

    save_results(row)

    with open(JSON_PATH, "a") as f:
        json.dump({
            "measurement": row,
            "board_summary": summary,
            "ready": result.get("ready")
        }, f)
        f.write("\n")

    time.sleep(0.5)

    return passed


print("===== MISSION 1: NEW VERIFICATION RUNS =====")
print("Run ID:", RUN_ID)
print("Duration:", DURATION, "seconds")
print("Feature extraction: OFF")
print("Storage: OFF")
print("Artificial packet loss: OFF")

# --------------------------------------------------
# PART 1: UART EXPERIMENTS
# --------------------------------------------------

board = Board(UART, DEFAULT_BAUD, timeout=5)
current_baud = DEFAULT_BAUD

try:
    if not board.ping():
        raise RuntimeError("UART initial PING failed")

    print("UART board info:", board.info())

    for baud in BAUD_RATES:

        if baud != current_baud:
            board.set_baud(baud)
            current_baud = baud

        if not board.ping():
            raise RuntimeError(
                f"UART PING failed at {baud}"
            )

        # UART baud-rate comparison
        test(
            board, "UART baud comparison",
            UART, baud,
            packet_size=1024,
            speed=0
        )

        # Packet-size comparison at 921600
        if baud == 921600:
            for packet_size in PACKET_SIZES:
                test(
                    board, "UART packet size",
                    UART, baud,
                    packet_size=packet_size,
                    speed=0
                )

        # Real-time audio format comparison
        for fs, fmt in CONFIGS:
            test(
                board, "UART real-time",
                UART, baud,
                fs=fs,
                fmt=fmt,
                speed=1
            )

        # Maximum UART throughput
        if baud == 2000000:
            for fmt in ["i8", "i16", "f32"]:
                test(
                    board, "UART maximum throughput",
                    UART, baud,
                    fmt=fmt,
                    packet_size=1024,
                    speed=0
                )

finally:
    try:
        if current_baud != DEFAULT_BAUD:
            board.set_baud(DEFAULT_BAUD)

        print("\nUART restored to:", DEFAULT_BAUD)
        print("UART restoration PING:", board.ping())

    except Exception as exc:
        print("UART restoration failed:", repr(exc))

    finally:
        board.close()


# --------------------------------------------------
# PART 2: NATIVE USB EXPERIMENTS
# --------------------------------------------------

board = Board(USB, DEFAULT_BAUD, timeout=5)

try:
    if not board.ping():
        raise RuntimeError("USB initial PING failed")

    print("USB board info:", board.info())

    # USB real-time tests
    for fs, fmt in CONFIGS:
        test(
            board, "USB real-time",
            USB, DEFAULT_BAUD,
            fs=fs,
            fmt=fmt,
            speed=1
        )

    # Full USB speed sweep
    for speed in USB_SPEEDS:
        test(
            board, "USB speed sweep",
            USB, DEFAULT_BAUD,
            speed=speed
        )

finally:
    board.close()


# --------------------------------------------------
# PART 3: USB NOMINAL BAUD COMPARISON
# --------------------------------------------------

for baud in [115200, 921600, 2000000]:

    board = Board(USB, baud, timeout=5)

    try:
        test(
            board, "USB nominal baud",
            USB, baud,
            speed=4
        )

    finally:
        board.close()


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n===== FINAL MISSION 1 SUMMARY =====")

print("Total tests:", len(results))

print("Passed:", sum(
    r["Status"] == "PASS" for r in results
))

print("Failed:", sum(
    r["Status"] == "FAIL" for r in results
))

print("CSV results:", CSV_PATH)
print("Raw JSON results:", JSON_PATH)

print("All measurements are NEW VERIFICATION RUNS.")