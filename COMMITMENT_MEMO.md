# Commitment Memo: The Doorbell's Ears
## Team 08 – Twelve Labs

**To:** The Client  
**From:** Dhruv Kumar, Abhinav Vats, Aarush Luthra, Manas Singh Rajput  
**Date:** 30 November 2026

We commit to the following design based on our ESP32-S3 experiments using 144 synthetic audio clips streamed from the laptop.

## 1. Sampling, Filter, Format and Scale

We select 16 kHz sampling with anti-alias low-pass filtering, Int16 samples and a fixed scale of S = 1.0. The scale is selected before streaming, without listening to individual clips, to preserve the normalized audio range and reduce clipping risk.

Anti-alias filtering reduced the unwanted 1,270 Hz alias magnitude by 99.86% (57.06 dB). The selected Int16 configuration achieved 77.08% classification accuracy, compared with 58.33% for Int8 at S = 1.0, 45.83% for Int8 at S = 0.1 and 31.25% for unfiltered 8 kHz audio.

## 2. Port, Speed and Margin

We use native USB (COM12), nominal baud setting 921600, at 1× real-time streaming with 320 samples per packet.

The new Mission 1 verification measured UART payload throughput of approximately 11,498 B/s, 91,964 B/s and 196,212 B/s at 115200, 921600 and 2000000 baud, respectively.

With feature extraction disabled, native USB successfully streamed at 6×, achieving a host payload sending rate of approximately 191,543 B/s. This is a communication-only result and is not the operating margin of the complete feature-extraction system.

With feature extraction enabled and the selected 20 ms hop, the highest tested successful requested speed was 5×, corresponding to approximately 4.24× real-time processing at the board.

The real-time audio transmission requirement is 32,650 B/s, including packet overhead. We select 1× operation to maintain a reliable operating margin.

## 3. Recording and Storage

Audio is temporarily stored in PSRAM and transferred to LittleFS flash using SAVE.

- Recording duration: 144 seconds.
- Total samples: 2,304,000.
- Recording size: 4,608,000 bytes.
- PSRAM capacity: 8 MiB.
- LittleFS capacity: 13,565,952 bytes.
- Remaining LittleFS capacity: 8,937,472 bytes.

The final flash rehearsal successfully saved the complete recording in approximately 25.727 seconds. After unplugging and reconnecting the board, a full flash dump over COM11/UART returned all 4,608,000 bytes with the matching CRC32 of `e1b87b0f`.

The earlier incomplete native USB dump remains unexplained; therefore, UART is selected for full flash retrieval.

Arduino configuration: 240 MHz CPU, 16 MB flash, QIO 80 MHz, OPI PSRAM, custom partition scheme, USB CDC enabled and upload speed 921600. Complete settings are documented in `Documentation/ARDUINO_TOOLS_SETTINGS.md`.

## 4. Feature Extraction

The ESP32-S3 computes 40 log-Mel features using a 30 ms window (480 samples), 20 ms hop (320 samples) and 512-point FFT.

The optimised FFT reduced computation time from approximately 1,863 ms to 1.624 ms per frame. The latest integrated rehearsal measured an average of 1.626 ms and a maximum of 1.837 ms, comfortably within the 20 ms processing budget.

Feature generation produces approximately 50 frames per second, requiring 8,000 B/s of raw feature payload and 9,050 B/s including protocol overhead.

## 5. What Was Lost and How We Know

Normal real-time streaming received all 7,200 audio packets and generated 7,199 continuous feature frames, with zero packet loss, CRC errors or sequence gaps.

Deliberately dropping three audio packets caused five feature frames to be lost. The remaining 7,194 feature frames matched the lossless reference.

No natural packet loss was observed during the original 20 ms hop UART sweep. However, additional testing at 2,000,000 baud with a 10 ms hop demonstrated natural packet loss.

The fastest tested zero-loss speed was 4×. At 5×, only 390 of the expected 498 feature frames were received, resulting in 108 missing feature frames. Unlimited-speed streaming received 288 of 498 feature frames.

All 678 surviving frames across the 5× and unlimited-speed tests matched the lossless reference at their corresponding absolute sample indices, with a maximum difference of 0.0 dB.

Packet sequence numbers, CRC checks and absolute sample indices were used to identify and account for losses.

After excluding 143 boundary-crossing frames from the normal continuous stream, the final labelled dataset contained 7,056 frames, with 1,176 frames per class and zero incorrect labels.

## 6. Laptop vs Board

| Error metric | Measured value |
|---|---:|
| Mean computation error | 0.00001380 dB |
| Maximum computation error | 0.008261 dB |
| Mean total feature error | 0.005008 dB |
| Maximum total feature error | 0.137989 dB |
| Total feature RMSE | 0.007863 dB |

The computation-only error remains below the 0.05 dB tolerance. Total feature error also includes quantisation effects.

Both laptop-generated and ESP32-generated features achieved 77.08% classification accuracy (37/48), with 100% prediction agreement. Classification was performed on the laptop.

The measured feature differences did not affect classification predictions on the tested dataset.

## 7. The One Thing Most Likely to Break This Design

Excessive input levels or incorrect microphone calibration could cause clipping and distort extracted features. The Int8 experiment with S = 0.1 reduced classification accuracy by 31.25 percentage points compared with the selected configuration.

Before real-world deployment, microphone calibration and sufficient amplitude headroom are necessary. Our current results are based on synthetic audio and simulated room conditions rather than recordings from a physical doorbell microphone.

## Final Commitment

We commit to filtered 16 kHz Int16 audio with S = 1.0, native USB streaming at 1× real time, 320 samples per packet, PSRAM recording followed by LittleFS storage, and 40 log-Mel features using a 30 ms window, 20 ms hop and 512-point FFT.

The final integrated hardware rehearsal verified lossless streaming, feature extraction, persistent storage and complete UART flash retrieval with matching CRC.