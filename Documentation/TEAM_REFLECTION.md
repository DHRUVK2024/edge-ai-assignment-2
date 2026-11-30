# Team Reflection – Team 08 (Twelve Labs)

## Assignment 2 – The Doorbell's Ears

## Team Members

- Aarush Luthra
- Dhruv Kumar
- Abhinav Vats
- Manas Singh Rajput

## Role Rotation

| Mission | Builder | Measurer | Skeptic | Scribe |
|---|---|---|---|---|
| Mission 1 | Dhruv | Aarush | Abhinav | Manas |
| Mission 2 | Aarush | Abhinav | Manas | Dhruv |
| Mission 3 | Abhinav | Manas | Dhruv | Aarush |
| Mission 4 | Manas | Dhruv | Aarush | Abhinav |
| Mission 5 | Dhruv | Abhinav | Aarush | Manas |

## Key Learnings

- **Mission 1:** Understood UART and native USB communication, bandwidth limitations, packet overhead and real-time streaming. Additional verification taught us to distinguish host sending speed from successful board reception and to validate sample counts, CRC errors and sequence gaps.

- **Mission 2:** Understood sampling, anti-aliasing, quantisation, scaling, PSRAM allocation and persistent flash storage. Learned how to verify recording integrity using a full flash dump and CRC comparison after power cycling.

- **Mission 3:** Learned how replacing the DFT with an optimised FFT enables efficient real-time feature extraction within the available processing budget.

- **Mission 4:** Understood deliberate and natural packet-loss detection, CRC verification, feature loss accounting, absolute sample alignment and accurate dataset labelling.

- **Mission 5:** Learned how quantisation, aliasing and computational differences affect domain shift and classification accuracy. Understood the importance of clip-level train-test separation and standardisation using training data only.

## Challenges and Unexpected Results

- Communication errors occurred during high-speed native USB streaming. Additional Mission 1 verification included 42 new test cases, with sample counts, error counters and measured throughput recorded.
- Insufficient flash capacity with the initial partition scheme required a custom partition configuration.
- The high computational cost of the original DFT implementation was addressed using an optimised FFT.
- Overlapping feature windows caused the deliberate loss of three audio packets to affect five feature frames.
- No natural UART packet loss was observed during the original 20 ms hop sweep. However, additional testing at 2,000,000 baud with a 10 ms hop successfully demonstrated natural packet loss.
- The fastest tested zero-loss UART speed under the increased workload was 4×. At 5×, 108 of the expected 498 feature frames were lost.
- All 678 surviving feature frames across the 5× and unlimited-speed tests matched the lossless reference at their corresponding absolute sample indices, with a maximum difference of 0.0 dB.
- An earlier native USB flash dump was incomplete, and its exact cause was not established. A subsequent full UART flash dump after power cycling successfully returned all 4,608,000 bytes with the matching CRC32 of `e1b87b0f`.

## LLM Assistance

ChatGPT was used for conceptual explanations, code generation, debugging, experimental analysis and documentation.

Hardware experiments were executed, and conclusions were based on measured board outputs, recorded results and experimental comparisons rather than relying solely on LLM-generated predictions.

The mission records document LLM assistance and distinguish retrospective reconstructions from original pre-experiment predictions where contemporaneous records are unavailable.

## Overall Reflection

This assignment helped us understand the practical challenges of implementing audio-processing systems on resource-constrained edge devices.

We learned the importance of communication reliability, memory management, numerical precision, computational efficiency and reproducible experimental evidence.

The final integrated hardware test successfully streamed all 144 audio clips, received all 7,200 audio packets and generated 7,199 continuous feature frames without packet loss or CRC errors.

The final labelled dataset contained 7,056 feature frames with zero incorrect labels. Laptop-generated and ESP32-generated features achieved identical classification predictions and an accuracy of 77.08%.

The complete recording was successfully saved to LittleFS flash, retained after power cycling and retrieved through UART with matching byte counts and CRC32.

The assignment demonstrated the importance of validating design decisions through actual hardware measurements and recognising the limitations of synthetic audio experiments before real-world deployment.