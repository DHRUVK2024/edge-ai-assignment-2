
import numpy as np
from team_audio import get_clip
from board_link import Board

TEAM = 8
FS = 16000

# Generate five seconds of audio
audio = np.concatenate([
    get_clip(TEAM, i, fs=FS, antialias=True)
    for i in range(5)
])

samples = np.round(audio * 32767).astype("<i2")

board = Board("COM12", 921600)

try:
    print("===== MISSION 4: BASELINE TEST =====")

    result = board.stream(
        samples.tobytes(),
        fs=FS,
        fmt="i16",
        win=480,
        hop=320,
        nfft=512,
        mels=40,
        mfcc=0,
        feat=True,
        store="none",
        speed=1.0,
        samples_per_packet=320,
        skip=()
    )

    print("\n===== STREAM RESULTS =====")
    print("Total samples:", len(samples))
    print("Packets sent:", result["packets_sent"])
    print("Expected features:", result["expected_features"])
    print("Received features:", len(result["features"]))
    print("Lost features:", result["lost_features"])
    print("Return CRC errors:", result["bad_crc_back"])

    print("\n===== BOARD SUMMARY =====")
    print(result["board"])

    print("\n===== FRAME INDICES =====")
    print("First 10:", result["first_sample"][:10])
    print("Last 10:", result["first_sample"][-10:])

    np.save(
        "mission4_baseline_indices.npy",
        result["first_sample"]
    )

finally:
    board.close()
