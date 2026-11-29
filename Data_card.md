# Dataset Card — Team 08

### Dataset Source
The dataset is generated from 144 one-second audio clips provided for Team 08 in the Edge AI assignment. Features were extracted in real time using the ESP32-S3-DevKitC-1.

### Configuration
- Sampling rate: 16,000 Hz
- Anti-aliasing filter: Enabled
- Quantisation: int16, scale 1.0
- Communication: Native USB (COM12)
- Streaming speed: 1×
- Window size: 480 samples (30 ms)
- Hop size: 320 samples (20 ms)
- FFT size: 512
- Features: 40 Log-Mel coefficients

### Dataset Distribution

| Class | Clips | Feature frames |
|---|---:|---:|
| on | 24 | 1,176 |
| off | 24 | 1,176 |
| stop | 24 | 1,176 |
| go | 24 | 1,176 |
| _unknown | 24 | 1,176 |
| _silence | 24 | 1,176 |
| Total | 144 | 7,056 |

### Dataset Structure
The dataset is stored in `mission4_labelled_dataset.npz` and contains features, labels, clip IDs and original starting sample indices.

### Packet Loss and Data Quality
The baseline experiment successfully transmitted all 7,200 audio packets and received 7,199 feature frames without packet loss or CRC errors. A separate experiment intentionally dropped three packets, resulting in five missing feature frames. All remaining 7,194 frames matched the baseline exactly, with zero numerical error.

A total of 143 windows crossing clip boundaries were discarded to prevent ambiguous labels, resulting in 7,056 labelled frames.

### Known Limitations
The dataset contains only 144 clips across six classes and includes team-specific background noise. Its performance may vary under different recording conditions, speakers and environmental noise.

### Intended Usage
The dataset is suitable for educational keyword classification, edge feature extraction evaluation and communication reliability experiments. It is not suitable for safety-critical applications or general-purpose speech recognition.