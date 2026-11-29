# Commitment Memo: The Doorbell's Ears
## Team 08 – Twelve Labs

**To:** The Client

**From:** Team 08 (Dhruv Kumar, Abhinav Vats,
Aarush Luthra, Manas Singh Rajput)

**Date:** 29 November 2026

We commit to the design below based on the experiments conducted on our ESP32-S3 using our team's 144 audio clips and the successful final integrated hardware test.

## Sampling, Filter, Format and Scale

- 16 kHz sampling with anti-alias low-pass filtering before downsampling.
- Int16 samples with a fixed scale **S = 1.0**.
- Why 16 kHz: it preserves audio frequencies up to the 8 kHz Nyquist limit.
- Why the filter: at 8 kHz without filtering, an unwanted alias appeared at 1,270 Hz. Filtering reduced the alias magnitude by **99.86% (approximately 57.06 dB)**.
- Without anti-alias filtering, classification accuracy at 8 kHz dropped to **31.25%**.
- What Int16 buys: classification accuracy of **77.08%**,compared with 58.33% for Int8 at S = 1.0 and 45.83% for Int8 at S = 0.1.
- How S is chosen: a fixed scale of 1.0 is selected before streaming to preserve the normalized audio range and reduce the risk of clipping.

## Port, Speed and Margin

- We use the native USB port (COM12), with a nominal baud setting of 921600, streaming at **1x real time**, with 320 samples per packet.
- The measured UART throughput was:
  - 11,524 B/s at 115,200 baud.
  - 91,913 B/s at 921,600 baud.
  - 196,109 B/s at 2,000,000 baud.
- Native USB achieved approximately **191,519 B/s** at 6x real-time streaming.
- The required audio throughput, including packet overhead,is approximately **32,650 B/s**.
- The measured USB throughput provides approximately  **5.87x headroom** relative to the real-time audio  transmission requirement.
- We select 1x streaming to prioritise reliable operation  over maximum transmission speed.

## Where the Recording Lives

- During streaming, audio samples are stored in PSRAM.
- After streaming, the SAVE command transfers the recording  to persistent flash storage using LittleFS.
- 144 seconds of audio contains **2,304,000 samples** and occupies **4,608,000 bytes**.
- The recording survived a power cycle, with CRC **e1b87b0f** matching before and after reconnecting the board.
- PSRAM provides temporary recording storage, while LittleFS  provides persistent storage after power is removed.

### Storage Capacity

| Parameter | Capacity |
|---|---:|
| Total LittleFS capacity | 13,565,952 bytes |
| Recording size | 4,608,000 bytes |
| Used LittleFS capacity | 4,628,480 bytes |
| Remaining LittleFS capacity | 8,937,472 bytes |
| Available storage | 65.88% |

Approximately **8.52 MiB** of LittleFS storage remains available after saving the complete recording.

### Arduino Tools Settings

| Setting | Selected Configuration |
|---|---|
| CPU Frequency | 240 MHz |
| Flash Size | 16 MB |
| Flash Mode | QIO 80 MHz |
| PSRAM | OPI PSRAM |
| Partition Scheme | Custom |
| USB CDC On Boot | Enabled |
| Upload Speed | 921600 |
| Core Debug Level | None |
| Arduino Runs On | Core 1 |
| Events Run On | Core 1 |
| USB DFU On Boot | Disabled |
| USB Firmware MSC On Boot | Disabled |
| JTAG Adapter | Disabled |
| Erase All Flash Before Upload | Disabled |
| Upload Mode | UART0 / Hardware CDC |

The complete configuration and screenshot are documented
in `ARDUINO_TOOLS_SETTINGS.md`.

## Features

- Settings: 30 ms window, 20 ms hop, FFT size 512 and 40 log-Mel bands, computed directly on the ESP32-S3.
- Window size: 480 samples.
- Hop size: 320 samples.
- The original DFT implementation required approximately 1,863 ms per frame.
- The optimised FFT reduced this to **1.624 ms per frame**, achieving approximately **1,147x speedup**.
- During the final integrated test, the average computation time was 1.626 ms and the maximum was 1.838 ms.
- Feature extraction consumes approximately **8.1% of the available 20 ms frame-processing budget**.
- The maximum measured computation difference against the NumPy reference was **0.008261 dB**, below the permitted tolerance of 0.05 dB.

### Feature Transmission Bandwidth

- Each feature frame contains 40 Float32 log-Mel values.
- Feature generation rate: 50 frames per second.
- Raw feature payload: 40 × 4 × 50 = 8,000 B/s.
- Feature return bandwidth, including protocol overhead:
  **9,050 B/s**.

## What Was Lost, and How We Know

- During normal real-time streaming, no packet loss or CRC errors were observed.
- All **7,200 audio packets** were received successfully, producing **7,199 continuous feature frames**.
- Deliberately dropping three packets resulted in the loss of five feature frames, while the remaining 7,194 frames matched the reference.
- Packet sequence numbers, CRC checks and absolute sample indices were used to detect and account for data loss.
- The final clip-wise labelled dataset contained **7,056 feature frames**, with zero incorrect labels.
- Additional UART stress testing was performed, but a natural packet-loss threshold was not observed within the tested conditions.
- The final integrated hardware test successfully verified streaming, feature extraction and persistent storage.

## Laptop vs Board

### Feature Error Comparison

| Error Metric | Measured Value |
|---|---:|
| Mean computation error | 0.00001380 dB |
| Maximum computation error | 0.008261 dB |
| Mean total feature error | 0.005008 dB |
| Maximum total feature error | 0.137989 dB |
| Total feature RMSE | 0.007863 dB |

The computation error remains below the permitted tolerance of 0.05 dB. Total feature error also includes the effect of audio quantisation.

### Classification Performance

| Configuration | Accuracy |
|---|---:|
| Filtered 16 kHz Int16, S = 1.0 | 77.08% |
| Int8, S = 1.0 | 58.33% |
| Int8, S = 0.1 | 45.83% |
| Unfiltered 8 kHz | 31.25% |

- Both laptop-generated and board-generated features achieved **77.08% classification accuracy (37/48)**.
- Both produced identical classification predictions, giving 100% prediction agreement.
- Feature extraction was performed on the ESP32-S3, while classification was performed on the laptop.
- **The difference between laptop and board features does not materially affect classification with our selected configuration on the tested dataset.**

## The One Thing Most Likely to Break This Design

- Excessive input levels or incorrect microphone calibration could cause clipping and distort the extracted features.
- Our quantisation experiments demonstrated that using Int8 with an inappropriate scale of S = 0.1 reduced classification accuracy by **31.25 percentage points** compared with the selected Int16 configuration.
- Before real-world deployment, the microphone must be calibrated at the actual door, with sufficient headroom for loud sounds and changing environmental conditions.

## Final Committed Configuration

| Parameter | Selected Value |
|---|---|
| Sampling Rate | 16 kHz |
| Anti-alias Filtering | Enabled |
| Audio Format | Int16 |
| Scale | 1.0 |
| Communication Interface | Native USB (COM12) |
| Nominal Baud Setting | 921600 |
| Streaming Speed | 1x Real Time |
| Packet Size | 320 Samples |
| Temporary Storage | PSRAM |
| Persistent Storage | LittleFS |
| Window Duration | 30 ms |
| Hop Duration | 20 ms |
| FFT Size | 512 |
| Log-Mel Bands | 40 |
| Feature Return Bandwidth | 9,050 B/s |
| Mean Integrated Compute Time | 1.626 ms |
| Maximum Integrated Compute Time | 1.838 ms |
| Normal Streaming Packet Loss | 0 |
| Labelled Feature Frames | 7,056 |
| Classification Accuracy | 77.08% |
| Prediction Agreement | 100% |
| Recording CRC | e1b87b0f |

This configuration provides a reliable balance between audio fidelity, communication bandwidth, computational efficiency and persistent storage, as verified through the final integrated hardware experiment.