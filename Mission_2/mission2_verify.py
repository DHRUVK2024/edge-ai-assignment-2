# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)

import zlib
from board_link import Board

EXPECTED_CRC = 0xe1b87b0f
EXPECTED_BYTES = 4608000

board = Board("COM11", 921600, timeout=120)


def verify_dump(board):
    print("\n===== FULL FLASH DUMP VERIFICATION =====")
    print("Downloading recording... Please wait.")

    data = board.dump("flash")

    actual_bytes = len(data)
    actual_crc = zlib.crc32(data)

    print("Expected bytes:", EXPECTED_BYTES)
    print("Actual bytes:", actual_bytes)

    print("Expected CRC:", f"{EXPECTED_CRC:08x}")
    print("Actual CRC:", f"{actual_crc:08x}")

    if (actual_bytes == EXPECTED_BYTES
            and actual_crc == EXPECTED_CRC):
        print("\nSUCCESS: Full flash dump verified!")
    else:
        print("\nFAILED: Flash dump mismatch!")


try:
    print("===== BOARD INFORMATION =====")
    print(board.info())

    result = board.crc("flash")

    print("\n===== POWER CYCLE VERIFICATION =====")

    print("Expected bytes:", EXPECTED_BYTES)
    print("Actual bytes:", result["n"])

    print("Expected CRC:", f"{EXPECTED_CRC:08x}")
    print("Actual CRC:", f"{result['crc']:08x}")

    if (result["n"] == EXPECTED_BYTES
            and result["crc"] == EXPECTED_CRC):
        print("\nSUCCESS: Dataset survived power cycle!")
    else:
        print("\nFAILED: Data mismatch!")

    verify_dump(board)

finally:
    board.close()