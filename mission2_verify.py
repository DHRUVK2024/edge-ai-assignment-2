
from board_link import Board

EXPECTED_CRC = 0xe1b87b0f
EXPECTED_BYTES = 4608000

board = Board("COM12", 921600, timeout=60)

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

finally:
    board.close()
