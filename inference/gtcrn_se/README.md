# GTCRN: speech enhancement

GTCRN is a very small speech-enhancement model (under 50 K parameters) that removes noise from 16 kHz speech. On AM62D it runs FP32 on the Arm CPU through ONNX Runtime and is already faster than real time, so it is not offloaded to TIDL.

## At a glance

| Item              | Value                                                                                                          |
| ----------------- | -------------------------------------------------------------------------------------------------------------- |
| Task              | Monaural speech enhancement (complex mask)                                                                     |
| Artifact          | `ase-0100_onnxrt_speech_enhancement_voicebank_demand_16k_gtcrn_dns3_onnx`                                      |
| Parameters        | 48,768 (48.8 K), of which 24,576 are the fixed (not trained) ERB band-mapping matrices                         |
| MACs              | 26.4 M per second of audio. Scales linearly with length: 0.42 M per STFT frame, 256 M for the 9.77 s demo clip |
| Input             | `input` [1, 257, T, 2]: 257 frequency bins, T time frames, real/imag                                           |
| Output            | `output` [1, 257, T, 2]: enhanced STFT, same layout                                                            |
| Audio per call    | Variable: T is dynamic, and the demo passes the whole file in one call                                         |
| Precision         | FP32                                                                                                           |
| Runtime on AM62D  | Upstream ONNX Runtime, `CPUExecutionProvider` on the Arm Cortex-A53 (no TIDL offload)                          |
| ONNX opset / size | 11 / 0.29 MB                                                                                                   |

## Origin

- Upstream repository: [Xiaobin-Rong/gtcrn](https://github.com/Xiaobin-Rong/gtcrn)
- Paper: X. Rong et al., "GTCRN: A Speech Enhancement Model Requiring Ultralow Computational Resources," ICASSP 2024.
- Checkpoint: the upstream checkpoint trained on DNS3 (`gtcrn_dns3`), used as-is.

## Architecture

- Input compression: the 257 STFT bins are compressed into ERB bands by a fixed linear map (192 high bins to 64 bands), and subband features are extracted.
- Encoder: 2 strided 1 × 5 convolutions, then 3 grouped temporal-convolution (GT-conv) blocks with 1 × 1 and depthwise 3 × 3 convolutions.
- Bottleneck: 2 grouped dual-path GRU (DPGRNN) blocks, which run GRUs across frequency (intra-frame) and across time (inter-frame). GRU hidden sizes range from 4 to 16.
- Decoder: mirrors the encoder with transposed convolutions; the ERB bands are expanded back to 257 bins.
- Output: a complex mask applied to the noisy STFT.

See the paper for the full design.

## Pre-processing

These run on the Arm CPU in the demo, outside the model:

- Sample rate 16 kHz.
- STFT: n_fft 512, hop 256, window length 512, square-root Hann window, not centered. This gives 257 frequency bins; one second of audio is about 63 frames.
- The model output goes through the inverse STFT with the same settings.

## TI modifications

None. The upstream ONNX model is used as-is.

## Reference accuracy

| Dataset                 | PESQ  | STOI  | SI-SDR  |
| ----------------------- | ----- | ----- | ------- |
| VoiceBank-DEMAND 16 kHz | 2.508 | 0.915 | 15.7 dB |

These are the reference metrics recorded in the model's compile config (`config.yaml`, `metric_reference`). The evaluation pipeline and dataset handling live in [edgeai-tidlrunner](https://github.com/TexasInstruments/edgeai-tidlrunner); this repository does not reproduce them.

## Performance and demo

- Latency and RTF on AM62D: see [Performance Benchmarks](../../README.md#performance-benchmarks).
- Notebook: [gtcrn_inference.ipynb](gtcrn_inference.ipynb). Script: [gtcrn_infer_audio.py](gtcrn_infer_audio.py).

MACs count Conv, ConvTranspose, Gemm, MatMul and GRU layers from the ONNX graph; element-wise ops, BatchNorm and activations are not counted. The upstream repository reports 33.0 MMACs per second and 48.2 K parameters (23.7 K trainable in the paper), counted with its own method.
