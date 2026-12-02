# AudioAI ModelZoo Steady-State Benchmark

- machine: `aarch64`
- soc: `am62d`
- sdk: `12.02.00.02.01 (required SDK_VER=12.2.0)`
- tvm: `3.0.0 (required TVM_VER=3.0.0)`
- tidl_ver: `12_00_00_03`
- date: `2026-12-02 19:26`

| Model | Runtime | Audio / call (s) | Cold 1st call (ms) | Mean (ms) | Median (ms) | Min (ms) | P90 (ms) | Std (ms) | RTF | Iters |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GCRN-mod-g16 (INT16) | TVM + TIDL | 4.00 | 2298.60 | 2233.81 | 2240.63 | 2145.36 | 2271.75 | 33.98 | 0.5585 | 20 (+3 warm-up) |
| GTCRN (FP32) | ONNX Runtime (CPU) | 9.77 | 787.41 | 760.52 | 760.37 | 758.89 | 761.75 | 1.17 | 0.0779 | 20 (+3 warm-up) |
| VGGish11 (INT8) | TVM + TIDL | 4.00 | 10.78 | 9.68 | 9.67 | 9.55 | 9.76 | 0.06 | 0.0024 | 100 (+10 warm-up) |
| YAMNet (INT8) | TVM + TIDL | 0.96 | 5.68 | 4.63 | 4.60 | 4.47 | 4.74 | 0.10 | 0.0048 | 100 (+10 warm-up) |

- Latency covers one model call (set_input + run + get_output); pre/post-processing excluded.
- RTF = mean latency / audio duration covered by one call. RTF < 1.0 is faster than real-time.
- Cold 1st call is the first inference after session load (excluded from the statistics).

## Inputs and artifacts

- **GCRN-mod-g16 (INT16)**: one 4 s STFT chunk of noisy.wav; `/root/tidl/audioai-modelzoo/model_artifacts/12_00_00_03/am62d/ase-0212_tvmrt_speech_enhancement_voicebank_demand_16k_gcrn_mod_g16_fixed_4sec_onnx/artifacts`
- **GTCRN (FP32)**: full mix.wav STFT; `/root/tidl/audioai-modelzoo/model_artifacts/12_00_00_03/am62d/ase-0100_onnxrt_speech_enhancement_voicebank_demand_16k_gtcrn_dns3_onnx/model/gtcrn_dns3.onnx`
- **VGGish11 (INT8)**: 4 s log-mel of 139951-9-0-9.wav; `/root/tidl/audioai-modelzoo/model_artifacts/12_00_00_03/am62d/ac-0101_tvmrt_audio_classification_urbansound8k_vggish11_onnx/artifacts`
- **YAMNet (INT8)**: one 0.96 s patch of miaow_16k.wav; `/root/tidl/audioai-modelzoo/model_artifacts/12_00_00_03/am62d/ac-0201_tvmrt_audio_classification_urbansound8k_yamnet_onnx/artifacts`

## A53 load and DDR bandwidth

Each model runs back-to-back inferences for a fixed load window after the timed loop above, with a sampler thread reading CPU and DDR counters every 0.1 s. The timed loop runs without the sampler, so its latencies are unaffected. The _idle_ row is a window with no model running.

| Model | Window (s) | Inferences | A53 avg % | A53 peak % | DDR read MB/s | DDR write MB/s | DDR total MB/s | DDR peak MB/s | DDR MB / inference | DDR MB / inference, net of idle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| _idle_ | 3.0 | – | 0.4 | 2.4 | 7 | 1105 | 1112 | 1139 | – | – |
| GCRN-mod-g16 (INT16) | 11.3 | 5 | 0.9 | 4.8 | 1262 | 1414 | 2676 | 3943 | 6051.12 | 3536.58 |
| GTCRN (FP32) | 10.1 | 13 | 100.0 | 100.0 | 704 | 1568 | 2272 | 3100 | 1762.87 | 900.17 |
| VGGish11 (INT8) | 10.0 | 1027 | 5.8 | 12.5 | 1293 | 429 | 1723 | 1790 | 16.79 | 5.95 |
| YAMNet (INT8) | 10.0 | 2164 | 9.1 | 14.0 | 1293 | 910 | 2203 | 2220 | 10.18 | 5.04 |

Column definitions:

- **Window (s)**: wall-clock length of the load window.
- **Inferences**: number of model calls completed in the window. A slow model runs at least 3, so its window can exceed the target length.
- **A53 avg %**: busy time of all A53 cores averaged over the window, as % of total capacity (100 % = every core busy the whole time). Counts all processes, not just the benchmark.
- **A53 peak %**: highest A53 load (same scale) in any single 0.1 s sample.
- **DDR read / write / total MB/s**: average DDR traffic over the window (1 MB = 10^6 bytes).
- **DDR peak MB/s**: highest read + write rate in any single 0.1 s sample. It understates the burst rate of the short models (VGGish11, YAMNet).
- **DDR MB / inference**: all DDR traffic in the window divided by Inferences.
- **DDR MB / inference, net of idle**: the same after subtracting the _idle_ rate × window, which approximates the traffic the model itself causes; n/a without an idle baseline.

Notes:

- DDR counters are SoC-wide: they count traffic from the C7x, A53, DMA, R5F and Linux. The idle board already writes about 1.1 GB/s, likely from remote-core firmware. They are read from the DDRSS perf counters via /dev/mem (counter 0 = write, 1 = read, 64 B per transaction).
- GCRN-mod-g16, VGGish11 and YAMNet run fully on the C7x (one TIDL subgraph each), so their A53 load is mostly runtime dispatch and waiting. GTCRN runs fully on the A53 cores.
- Per-core and per-process CPU figures are kept in the JSON result only.
