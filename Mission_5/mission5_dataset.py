# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)


import numpy as np
from collections import Counter
from team_audio import clip_list, get_clip

TEAM = 8
FS = 16000

clips = clip_list(TEAM)

audio_data = []
labels = []
clip_ids = []

for clip_id, label in clips:

    audio = get_clip(
        TEAM,
        clip_id,
        fs=FS,
        antialias=True
    )

    samples = np.round(audio * 32767).astype("<i2")

    audio_data.append(samples)
    labels.append(label)
    clip_ids.append(clip_id)

audio_data = np.array(audio_data)
labels = np.array(labels)
clip_ids = np.array(clip_ids)

print("===== MISSION 5: DATASET =====")
print("Team:", TEAM)
print("Total clips:", len(audio_data))
print("Sampling rate:", FS)
print("Audio shape:", audio_data.shape)
print("Data type:", audio_data.dtype)

print("\n===== CLASS DISTRIBUTION =====")

for label, count in Counter(labels).items():
    print(label, ":", count)

np.savez(
    "mission5_dataset.npz",
    audio=audio_data,
    labels=labels,
    clip_ids=clip_ids
)

print("\nSUCCESS: Dataset prepared!")
