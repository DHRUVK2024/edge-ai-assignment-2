import sys
import csv
import json
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
from board_link import Board

FS = 16000
DURATION = 5
PORT = "COM12"
PACKET_SIZE = 1024
BAUD_RATES = [115200, 921600, 2000000]

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

samples = np.zeros(FS * DURATION, dtype="<i2")
payload = samples.tobytes()

expected_packets = (
    len(samples) + PACKET_SIZE - 1
) // PACKET_SIZE

results = []

csv_path = OUT / f"mission1_usb_unlimited_{RUN_ID}.csv"
json_path = OUT / f"mission1_usb_unlimited_{RUN_ID}.jsonl"

print("===== NEW USB UNLIMITED BAUD TESTS =====")
print("Packet size:", PACKET_SIZE)
print("Expected samples:", len(samples))
print("Expected packets:", expected_packets)

for baud in BAUD_RATES:

    print(f"\n===== NOMINAL BAUD: {baud} =====")

    board = Board(PORT, baud, timeout=5)

    try:
        result = board.stream(
            payload,
            fs=FS,
            fmt="i16",
            feat=False,
            store="none",
            speed=0,
            samples_per_packet=PACKET_SIZE
        )

        summary = result["board"] or {}

        seconds = result["send_seconds"]
        received = summary.get("samples")
        board_ms = summary.get("ms")

        host_rate = len(payload) / seconds

        received_rate = (
            received * 2 / (board_ms / 1000)
            if received is not None and board_ms
            else None
        )

        missing = (
            len(samples) - received
            if received is not None
            else None
        )

        passed = (
            summary.get("why") == "end"
            and received == len(samples)
            and summary.get("frames_ok") == expected_packets + 1
            and result["packets_sent"] == expected_packets
            and all(summary.get(k) == 0 for k in [
                "bad_crc", "bad_len", "seq_gaps",
                "dup", "uart_errors"
            ])
            and result["bad_crc_back"] == 0
        )

        row = {
            "Run Type": "NEW VERIFICATION RUN",
            "Nominal Baud": baud,
            "Packet Size": PACKET_SIZE,
            "Requested Speed": "Unlimited",
            "Expected Samples": len(samples),
            "Received Samples": received,
            "Missing Samples": missing,
            "Sample Loss Percent": (
                missing / len(samples) * 100
                if missing is not None else None
            ),
            "Expected Packets": expected_packets,
            "Packets Sent": result["packets_sent"],
            "Frames OK": summary.get("frames_ok"),
            "Host Sending Seconds": seconds,
            "Host Sending B/s": host_rate,
            "Board Time ms": board_ms,
            "Accepted Payload B/s": received_rate,
            "Bad CRC": summary.get("bad_crc"),
            "Bad Length": summary.get("bad_len"),
            "Sequence Gaps": summary.get("seq_gaps"),
            "Duplicates": summary.get("dup"),
            "UART Errors": summary.get("uart_errors"),
            "Return CRC Errors": result["bad_crc_back"],
            "End Reason": summary.get("why"),
            "Status": "PASS" if passed else "FAIL"
        }

        results.append(row)

        print("Board summary:", summary)
        print("Expected samples:", len(samples))
        print("Received samples:", received)
        print("Missing samples:", missing)
        print("Host sending rate:", host_rate, "B/s")
        print("Accepted payload rate:", received_rate, "B/s")
        print("Return CRC errors:", result["bad_crc_back"])
        print("Result:", row["Status"])

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=results[0].keys()
            )
            writer.writeheader()
            writer.writerows(results)

        with open(json_path, "a") as f:
            json.dump({
                "measurement": row,
                "board_summary": summary
            }, f)
            f.write("\n")

    finally:
        board.close()

print("\n===== FINAL SUMMARY =====")
print("Tests completed:", len(results))
print("CSV:", csv_path)
print("JSONL:", json_path)