# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)


import numpy as np
import zlib
from team_audio import clip_list, get_clip
from board_link import Board

TEAM = 8
FS = 16000

clips = clip_list(TEAM)
audio_clips = []

print("Generating Team 8 audio dataset...")

for clip_id, label in clips:
    audio = get_clip(
        TEAM, clip_id, fs=FS, antialias=True
    )

    samples = np.round(audio * 32767).astype("<i2")
    audio_clips.append(samples)

payload = np.concatenate(audio_clips).tobytes()
crc = zlib.crc32(payload)

print("\n===== DATASET DETAILS =====")
print("Team:", TEAM)
print("Total clips:", len(clips))
print("Total bytes:", len(payload))
print("Laptop CRC:", f"{crc:08x}")

board = Board("COM12", 921600)

try:
    print("\nTransferring dataset to ESP32...")

    result = board.stream(
        payload,
        fs=FS,
        fmt="i16",
        feat=False,
        store="psram",
        max_bytes=len(payload),
        speed=4,
        samples_per_packet=320
    )

    print("\n===== STREAM RESULTS =====")
    print(result["board"])

    if result["board"] is None:
        raise RuntimeError("Board summary missing")

    if result["board"]["stored"] != len(payload):
        raise RuntimeError("Incomplete dataset transfer")

    print("\nSaving dataset to LittleFS...")
    saved = board.save()

    print("\n===== FLASH SAVE RESULTS =====")
    print(saved)

    if saved["crc"] == crc and saved["n"] == len(payload):
        print("SUCCESS: Saved bytes and CRC match!")
    else:
        print("ERROR: Verification failed!")

finally:
    board.close()
