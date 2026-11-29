# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)

import numpy as np
from board_link import Board

FS = 16000
DURATION = 5
PORT = "COM12"

BAUD_RATES = [115200, 921600, 2000000]

samples = np.zeros(FS * DURATION, dtype="<i2")
payload = samples.tobytes()

for baud in BAUD_RATES:

    print(f"\n===== USB BAUD: {baud} =====")

    board = Board(PORT, baud, timeout=30)

    try:
        result = board.stream(
            payload,
            fs=FS,
            fmt="i16",
            feat=False,
            store="none",
            speed=4.0,
            samples_per_packet=320
        )

        summary = result["board"]
        seconds = result["send_seconds"]

        print("Bytes sent:", len(payload))
        print("Transfer time:", round(seconds, 3))
        print("Host sending rate:", round(len(payload) / seconds, 2))
        print("Board summary:", summary)

        passed = (
            summary is not None
            and summary["why"] == "end"
            and summary["samples"] == len(samples)
            and all(summary[k] == 0 for k in [
                "bad_crc", "bad_len", "seq_gaps",
                "dup", "uart_errors"
            ])
            and result["bad_crc_back"] == 0
        )

        print("Result:", "PASS" if passed else "FAIL")

    finally:
        board.close()