# Project path configuration
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(Path(__file__).resolve().parent)

import numpy as np
from team_audio import clip_list

TEAM = 8
FS = 16000
WIN = 480
TOTAL_CLIPS = 144

# Load baseline features
data = np.load("mission4_full_baseline.npz")

features = data["features"]
first_sample = data["first_sample"].astype(np.int64)

# Load original clip IDs and labels
clips = clip_list(TEAM)

print("Clip metadata example:", clips[0])

# Identify the clip belonging to each frame
clip_ids = first_sample // FS

# Identify windows crossing clip boundaries
end_sample = first_sample + WIN - 1
end_clip = end_sample // FS

valid = (clip_ids == end_clip) & (clip_ids < TOTAL_CLIPS)

# Remove frames crossing clip boundaries
final_features = features[valid]
final_indices = first_sample[valid]
final_clip_ids = clip_ids[valid]

# Assign labels directly from clip metadata
label_map = dict(clips)

classes = list(dict.fromkeys(label_map.values()))

labels = np.array([
    label_map[int(clip_id)]
    for clip_id in final_clip_ids
])

print("\n===== MISSION 4: LABELLED DATASET =====")

print("Original frames:", len(features))
print("Discarded boundary frames:", np.sum(~valid))
print("Final labelled frames:", len(final_features))
print("Feature matrix shape:", final_features.shape)
print("Total unique clips:", len(np.unique(final_clip_ids)))

print("\n===== CLASS DISTRIBUTION =====")

for label in classes:
    count = np.sum(labels == label)
    print(label, ":", count)

print("\n===== DATASET VERIFICATION =====")

if (
    final_features.shape == (7056, 40)
    and len(np.unique(final_clip_ids)) == 144
    and np.all(np.isfinite(final_features))
    and np.all(np.bincount(final_clip_ids) == 49)
    and all(np.sum(labels == c) == 1176 for c in classes)
):
    print("PASS: Labelled dataset successfully generated!")

    np.savez_compressed(
        "mission4_labelled_dataset.npz",
        features=final_features,
        labels=labels,
        clip_ids=final_clip_ids,
        first_sample=final_indices
    )

    print("\nDataset saved: mission4_labelled_dataset.npz")

else:
    print("FAIL: Dataset verification failed")