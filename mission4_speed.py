
import numpy as np
from team_audio import get_clip
from board_link import Board

TEAM = 8
FS = 16000
SPEEDS = [4, 4.5, 5, 5.5, 6]

audio = np.concatenate([
    get_clip(TEAM, i, fs=FS, antialias=True)
    for i in range(5)
])

samples = np.round(audio * 32767).astype("<i2")
payload = samples.tobytes()

expected_indices = np.arange(249) * 320
successful_speeds = []

board = Board("COM12", 921600)

try:
    print("===== MAXIMUM ZERO-LOSS SPEED TEST =====")

    for speed in SPEEDS:

        print(f"\n===== SPEED: {speed}x =====")

        result = board.stream(
            payload,
            fs=FS,
            fmt="i16",
            win=480,
            hop=320,
            nfft=512,
            mels=40,
            mfcc=0,
            feat=True,
            store="none",
            speed=speed,
            samples_per_packet=320
        )

        summary = result["board"]

        print("Expected features:", result["expected_features"])
        print("Received features:", len(result["features"]))
        print("Lost features:", result["lost_features"])
        print("Return CRC errors:", result["bad_crc_back"])

        throughput = len(payload) / result["send_seconds"]

        print(f"Throughput: {throughput:.2f} bytes/sec")
        print("Board summary:", summary)

        aligned = np.array_equal(
            result["first_sample"],
            expected_indices
        )

        print("Correct frame alignment:", aligned)

        if summary is None:
            print("FAIL: Board summary missing")
            break

        if (
            summary["why"] == "end"
            and summary["samples"] == len(samples)
            and summary["seq_gaps"] == 0
            and summary["bad_crc"] == 0
            and summary["bad_len"] == 0
            and summary["dup"] == 0
            and summary["uart_errors"] == 0
            and result["lost_features"] == 0
            and result["bad_crc_back"] == 0
            and aligned
        ):
            print("PASS: Zero-loss streaming")
            successful_speeds.append(speed)
        else:
            print("FAIL: Streaming errors detected")
            break

    print("\n===== FINAL RESULT =====")

    if successful_speeds:
        print("Highest verified zero-loss speed:",
              max(successful_speeds), "x")
    else:
        print("No successful speed found")

finally:
    board.close()
