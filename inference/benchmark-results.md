# AudioAI ModelZoo Steady-State Benchmark

- machine: `aarch64`
- soc: `am62d`
- sdk: `12.02.00.02.01 (required SDK_VER=12.2.0)`
- tvm: `3.0.0 (required TVM_VER=3.0.0)`
- tidl_ver: `12_00_00_03`
- date: `2026-11-24 18:22`

| Model | Runtime | Audio / call (s) | Cold 1st call (ms) | Mean (ms) | Median (ms) | Min (ms) | P90 (ms) | Std (ms) | RTF | Iters |
|---|---|---|---|---|---|---|---|---|---|---|
| GCRN-mod-g16 (INT16) | TVM + TIDL | 4.00 | 2275.37 | 2237.69 | 2241.58 | 2182.08 | 2271.43 | 27.70 | 0.5594 | 20 (+3 warm-up) |
| GTCRN (FP32) | ONNX Runtime (CPU) | 9.77 | 802.07 | 760.03 | 759.61 | 757.87 | 761.29 | 1.89 | 0.0778 | 20 (+3 warm-up) |
| VGGish11 (INT8) | TVM + TIDL | 4.00 | 10.79 | 9.69 | 9.68 | 9.57 | 9.78 | 0.07 | 0.0024 | 100 (+10 warm-up) |
| YAMNet (INT8) | TVM + TIDL | 0.96 | 5.67 | 4.61 | 4.59 | 4.47 | 4.71 | 0.07 | 0.0048 | 100 (+10 warm-up) |

- Latency covers one model call (set_input + run + get_output); pre/post-processing excluded.
- RTF = mean latency / audio duration covered by one call. RTF < 1.0 is faster than real-time.
- Cold 1st call is the first inference after session load (excluded from the statistics).

## Inputs and artifacts

- **GCRN-mod-g16 (INT16)**: one 4 s STFT chunk of noisy.wav; `/root/tidl/audioai-modelzoo/model_artifacts/12_00_00_03/am62d/ase-0212_tvmrt_speech_enhancement_voicebank_demand_16k_gcrn_mod_g16_fixed_4sec_onnx/artifacts`
- **GTCRN (FP32)**: full mix.wav STFT; `/root/tidl/audioai-modelzoo/model_artifacts/12_00_00_03/am62d/ase-0100_onnxrt_speech_enhancement_voicebank_demand_16k_gtcrn_dns3_onnx/model/gtcrn_dns3.onnx`
- **VGGish11 (INT8)**: 4 s log-mel of 139951-9-0-9.wav; `/root/tidl/audioai-modelzoo/model_artifacts/12_00_00_03/am62d/ac-0101_tvmrt_audio_classification_urbansound8k_vggish11_onnx/artifacts`
- **YAMNet (INT8)**: one 0.96 s patch of miaow_16k.wav; `/root/tidl/audioai-modelzoo/model_artifacts/12_00_00_03/am62d/ac-0201_tvmrt_audio_classification_urbansound8k_yamnet_onnx/artifacts`
