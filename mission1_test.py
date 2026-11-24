
import numpy as np
from board_link import Board

# Audio settings
fs = 16000
duration = 1

# Generate 1 second of silent audio (int16)
samples = np.zeros(fs * duration, dtype="<i2")
payload = samples.tobytes()

# Connect to ESP32 using native USB
board = Board("COM11", 921600)

try:
    result = board.stream(
        payload,
        fs=fs,
        fmt="i16",
        mels=10,
        feat=True,
        store="none",
        speed=0.25,
        samples_per_packet=320
    )

    # Transfer statistics
    bytes_sent = result["bytes_sent"]
    seconds = result["send_seconds"]
    throughput = bytes_sent / seconds

    print("\n===== TRANSFER RESULTS =====")
    print("Bytes sent:", bytes_sent)
    print("Transfer time:", round(seconds, 3), "seconds")
    print("Throughput:", round(throughput, 2), "bytes/second")
    print("Packets sent:", result["packets_sent"])

    # Feature debugging
    print("\n===== FEATURE RESULTS =====")
    print("Expected features:", result["expected_features"])
    print("Received features:", len(result["features"]))
    print("Lost features:", result["lost_features"])
    print("Return CRC errors:", result["bad_crc_back"])

    # Board summary
    print("\n===== BOARD SUMMARY =====")
    print(result["board"])

finally:
    board.close()
