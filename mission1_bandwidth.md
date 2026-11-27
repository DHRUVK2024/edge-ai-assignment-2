# Mission 1 – Feature Return Bandwidth Calculation

## 1. Configuration

- Sampling rate: 16000 Hz
- Window size: 480 samples
- Hop size: 320 samples
- Log-Mel features: 40
- MFCC features: 13
- Float32 size: 4 bytes
- Packet overhead: 13 bytes
- Feature metadata: 8 bytes

## 2. Frames per Second

Frames per second = Sampling rate / Hop size

= 16000 / 320

= 50 frames/second

## 3. Log-Mel Feature Bandwidth

Feature size = 40 × 4 = 160 bytes

Total packet size = 160 + 13 + 8 = 181 bytes

Required bandwidth = 181 × 50

**Log-Mel bandwidth = 9050 bytes/second**

## 4. MFCC Feature Bandwidth

Feature size = 13 × 4 = 52 bytes

Total packet size = 52 + 13 + 8 = 73 bytes

Required bandwidth = 73 × 50

**MFCC bandwidth = 3650 bytes/second**

## 5. Bandwidth Comparison

| Data Format | Bandwidth (B/s) |
|---|---:|
| Raw audio – float32 | 64000 |
| Raw audio – int16 | 32000 |
| Raw audio – int8 | 16000 |
| 40 Log-Mel features | 9050 |
| 13 MFCC features | 3650 |

## 6. Bandwidth Reduction

Reduction = ((9050 − 3650) / 9050) × 100

= 59.67%

## 7. Conclusion

MFCC features require approximately 59.67% less return bandwidth than Log-Mel features. Therefore, MFCC is more bandwidth-efficient.

These are theoretical steady-state calculations at a sampling rate of 16 kHz. Raw audio bandwidth excludes packet overhead, while feature return bandwidth includes packet overhead and metadata.