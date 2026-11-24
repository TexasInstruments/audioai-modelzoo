# GCRN-mod-g16: speech enhancement

GCRN-mod-g16 removes noise from 16 kHz speech by predicting the clean complex spectrum from the noisy one. On AM62D the whole model runs on the C7x DSP as a single TIDL subgraph; the STFT and iSTFT run on the Arm CPU.

## At a glance

| Item              | Value                                                                                 |
| ----------------- | ------------------------------------------------------------------------------------- |
| Task              | Monaural speech enhancement (complex spectral mapping)                                |
| Artifact          | `ase-0212_tvmrt_speech_enhancement_voicebank_demand_16k_gcrn_mod_g16_fixed_4sec_onnx` |
| Parameters        | 2,781,697 (2.78 M)                                                                    |
| MACs per call     | 5.58 G                                                                                |
| Input             | `stft_input` [1, 2, 401, 161]: real/imag, 401 time frames, 161 frequency bins         |
| Output            | `stft_output` [1, 2, 401, 161]: enhanced real/imag STFT, same layout                  |
| Audio per call    | 4.00 s at 16 kHz (fixed length)                                                       |
| Precision         | INT16 for conv, FC and BatchNorm layers; the 32 LSTM layers run in FP32 (see below)   |
| Runtime on AM62D  | TVM + TIDL: 1 TIDL subgraph on the C7x, no layers left on TVM                         |
| ONNX opset / size | 12 / 11.2 MB                                                                          |

## Origin

- Upstream repository: [JupiterEthan/GCRN-complex](https://github.com/JupiterEthan/GCRN-complex)
- Paper: K. Tan and D. Wang, "Learning complex spectral mapping with gated convolutional recurrent networks for monaural speech enhancement," IEEE/ACM Transactions on Audio, Speech, and Language Processing, 2020.
- Checkpoint: GCRN with a grouped LSTM (G = 16), fine-tuned by TI on VoiceBank-DEMAND at 16 kHz.

## Architecture

- Encoder: 5 gated (GLU) convolution blocks with 16, 32, 64, 128 and 256 channels, 1 × 3 kernels along frequency, each followed by BatchNorm and ELU.
- Bottleneck: grouped LSTM with 16 groups and 2 layers, so 32 LSTM layers, each with input size 64 and hidden size 64. FC layers sit before and after it.
- Decoder: two decoders, one for the real part and one for the imaginary part. Each has 5 gated blocks that mirror the encoder, with skip connections from the encoder.

## Pre-processing

These run on the Arm CPU in the demo, outside the model:

- Sample rate 16 kHz, fixed 4.00 s chunks. The demo splits longer files into 4 s chunks that overlap by 1 s and zero-pads the last one.
- STFT: n_fft 320, hop 160, window length 320, Hamming window, centered. This gives 161 frequency bins and 401 frames.
- The model output goes through the inverse STFT with the same settings.

## TI modifications

The original GCRN-g16 does not offload well to TIDL. Its 10 Conv2d layers with unequal stride and its 20 ConvTranspose2d layers (16-bit) fall back to TVM code on the C7x and take most of the time. GCRN-mod-g16 rewrites those layers with exact transforms that keep the weights, so no retraining is needed:

- Encoder: each stride-(1, 2) GLU conv becomes a stride-1 GLU conv followed by a `Slice` with step 2 along frequency.
- Decoder: each GLU ConvTranspose2d becomes an even-phase 1 × 3 conv and an odd-phase 1 × 1 conv, with GLU applied per phase, then a Concat/Reshape that interleaves the two phases.
- The rewritten PyTorch model matches the original to a maximum absolute difference of 1.4e-5.
- The grouped LSTM is unchanged.

The rewrite adds parameters and MACs. The phase decomposition creates 348,288 conv weights that are exactly zero, and they are still computed. The model is faster because it now runs entirely in TIDL, not because it does less work.

|                             | GCRN-g16 (original, `ase-0202`)      | GCRN-mod-g16 (`ase-0212`, shipped) |
| --------------------------- | ------------------------------------ | ---------------------------------- |
| Parameters                  | 2,433,361                            | 2,781,697                          |
| MACs per 4 s call           | 3.63 G                               | 5.58 G                             |
| TIDL offload                | 14 TIDL subgraphs + 30 layers on TVM | 1 TIDL subgraph, 0 layers on TVM   |
| PESQ / STOI / SI-SDR (FP32) | 2.246 / 0.922 / 17.7 dB              | 2.341 / 0.926 / 17.8 dB            |

The `ase-0202` artifact is not downloaded by `download_models.sh`; it is listed here only for comparison.

### Precision of the LSTM layers

The conv, FC and BatchNorm layers are quantized to 16 bits. TIDL keeps LSTM layers in native FP32 when the hidden size is 64 or less, which applies to all 32 LSTMs here. The LSTMs take about 70 % of the inference time.

## Reference accuracy

| Dataset                 | PESQ  | STOI  | SI-SDR  |
| ----------------------- | ----- | ----- | ------- |
| VoiceBank-DEMAND 16 kHz | 2.341 | 0.926 | 17.8 dB |

These are the reference metrics recorded in the model's compile config (`config.yaml`, `metric_reference`). They were measured with the FP32 ONNX model on ONNX Runtime, not with the quantized TIDL artifacts. The evaluation pipeline and dataset handling live in [edgeai-tidlrunner](https://github.com/TexasInstruments/edgeai-tidlrunner); this repository does not reproduce them.

## Performance and demo

- Latency and RTF on AM62D: see [Performance Benchmarks](../../README.md#performance-benchmarks).
- Notebook: [gcrn_inference.ipynb](gcrn_inference.ipynb). Script: [gcrn_infer_audio.py](gcrn_infer_audio.py).

MACs count Conv, ConvTranspose, Gemm, MatMul and LSTM layers from the ONNX graph; element-wise ops, BatchNorm and activations are not counted.
