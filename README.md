# AudioAI-ModelZoo

A collection of optimized Deep Neural Network (DNN) models for Audio Tasks on TI EdgeAI processors. Models are converted from PyTorch and TensorFlow into embedded-friendly formats optimized for TI SoCs.

**Notice**: The models in this repository are being made available for experimentation and development - they are not meant for deployment in production.

## System Requirements

- **Processor**: AM62D
- **SDK Version**: AM62D 12.2
- **TIDL Version**: 12_00_00_03

The required versions are declared in [VERSION](VERSION) (`SDK_VER`, `TVM_VER`, `TIDL_VER`). `setup_venv.sh`, the inference scripts and `inference/benchmark.py` compare them with the target, using `TISDK_VERSION` from `/etc/os-release` and the installed `ti_tvm_am62x` package. A mismatch prints a `WARNING` but doesn't stop the scripts. Run the check on its own with `python3 inference/sdk_check.py`.

## Quick Start

### Git pull the project

On the Linux command line on the target (AM62D or AM62A)

```bash
mkdir -p ~/tidl && cd ~/tidl
git clone https://github.com/TexasInstruments/audioai-modelzoo.git
cd audioai-modelzoo
```

### Setup (Python venv)

The notebooks run directly on the target rootfs in a Python virtual environment. This reuses the TIDL-enabled TVM runtime already present in the Processor SDK rootfs.

```bash
cd ~/tidl/audioai-modelzoo
./download_models.sh -y
./setup_venv.sh                 # creates ~/venv/modelzoo with --system-site-packages
```

The download script provides an interactive menu (omit `-y`). The setup script checks for the TIDL-enabled `tvm` runtime in the system site-packages, and verifies the venv's pip-installed (upstream) `onnxruntime` shadows the rootfs `onnxruntime-tidl` build before finishing.

Activate the venv in each new shell before running the scripts below:

```bash
source ~/venv/modelzoo/bin/activate
```

### Start Jupyter Lab

```bash
cd ~/tidl/audioai-modelzoo
./jupyter_lab_venv.sh
```

The script displays a highlighted access URL (token: `tidl`) and pre-loads the inference notebooks in tabs.

## Pre-Trained Models

`./download_models.sh` downloads the models and their compiled artifacts to `model_artifacts/<TIDL_VER>/<SOC>/`. Each artifact folder contains the ONNX model (`model/`) and the TIDL artifacts (`artifacts/`).

### Speech Enhancement (Audio-to-Audio)

#### GCRN

Runs on the TVM `graph_executor` runtime with the TIDL-offloaded artifacts (the DSP-accelerated speech-enhancement demo for AM62D). The default model is the low-complexity **GCRN-g16** variant (`ase-0211`, grouped conv/deconv layers). Most layers run on the C7x as TIDL subgraphs; the remaining grouped conv/deconv ops run on the ARM CPU through TVM. The full GCRN (`ase-0201`) is still downloaded and can be selected with `--artifacts`.

_**Inference in Jupyter Notebook**_: [inference/gcrn_se/gcrn_inference.ipynb](inference/gcrn_se/gcrn_inference.ipynb)

Python script version (run in the activated venv):

```bash
cd ~/tidl/audioai-modelzoo/inference/gcrn_se
python3 gcrn_infer_audio.py --input sample_wav/noisy.wav

# Full (non-grouped) GCRN instead of the default GCRN-g16
python3 gcrn_infer_audio.py --input sample_wav/noisy.wav \
    --artifacts ../../model_artifacts/12_00_00_03/am62d/ase-0201_tvmrt_speech_enhancement_voicebank_demand_16k_gcrn_fixed_4sec_onnx/artifacts
```

#### GTCRN

Runs FP32 on the ARM CPU via upstream ONNX Runtime (no TIDL offload) — already faster than real-time.

_**Inference in Jupyter Notebook**_: [inference/gtcrn_se/gtcrn_inference.ipynb](inference/gtcrn_se/gtcrn_inference.ipynb)

Python script version (run in the activated venv):

```bash
cd ~/tidl/audioai-modelzoo/inference/gtcrn_se
python3 gtcrn_infer_audio.py --input sample_wav/mix.wav
```

### Sound Classification (Audio-to-Class)

#### VGGish11

_**Inference in Jupyter Notebook**_: [inference/vggish11_sc/vggish_inference.ipynb](inference/vggish11_sc/vggish_inference.ipynb)

Python script version (run in the activated venv):

```bash
cd ~/tidl/audioai-modelzoo/inference/vggish11_sc
python3 vggish_infer_audio.py --audio-file sample_wav/139951-9-0-9.wav
```

#### YAMNet

_**Inference in Jupyter Notebook**_: [inference/yamnet_sc/yamnet_inference.ipynb](inference/yamnet_sc/yamnet_inference.ipynb)

Python script version (run in the activated venv):

```bash
cd ~/tidl/audioai-modelzoo/inference/yamnet_sc
python3 yamnet_infer_audio.py --audio-file samples/miaow_16k.wav
```

## Performance Benchmarks

Steady-state latency, measured with [inference/benchmark.py](inference/benchmark.py): the session is loaded once, warm-up runs are discarded, and at least 20 inferences (100 for VGGish11/YAMNet) are timed back to back.

|           Model           |      Runtime       | Audio / call (s) | Mean latency (ms) | Real-Time Factor |
| :-----------------------: | :----------------: | :--------------: | :---------------: | :--------------: |
| GCRN-g16 (INT16, default) |     TVM + TIDL     |       4.00       |      5337.53      |      1.334       |
|       GCRN (INT16)        |     TVM + TIDL     |       4.00       |      6327.30      |      1.582       |
|       GTCRN (FP32)        | ONNX Runtime (CPU) |       9.77       |      762.98       |      0.078       |
|      VGGish11 (INT8)      |     TVM + TIDL     |       4.00       |       9.70        |      0.002       |
|       YAMNet (INT8)       |     TVM + TIDL     |       0.96       |       4.60        |      0.005       |

_Measured on AM62D EVM, SDK 12.2, TIDL 12_00_00_03._

_Note: Real-Time Factor (RTF) = mean latency of one model call / audio duration covered by that call. RTF < 1.0 means faster than real-time. Latency covers the model call only (pre/post-processing excluded). Performance metrics may vary depending on system conditions._

To reproduce (in the activated venv on the target):

```bash
cd ~/tidl/audioai-modelzoo
python3 inference/benchmark.py                          # all models
python3 inference/benchmark.py --models gcrn_g16 yamnet --iters 50
```

Each model runs in its own subprocess so the C7x is released between models. The results, including cold first-call latency, min/median/P90 and the exact artifact paths, are written to `inference/benchmark-results.md`.

The per-demo scripts above time one pass in a fresh process, so their numbers include first-call overhead. The GCRN script reports two RTFs. The model RTF divides by the audio actually processed, which is 3 × 4 s = 12 s for the 9.77 s sample: the 4 s chunks overlap by 1 s and the last one is zero-padded. This matches the table above. The file RTF divides by the file duration, so it also counts that overlap and padding.

## Model References

- **GCRN**: https://github.com/JupiterEthan/GCRN-complex
- **GTCRN**: https://github.com/Xiaobin-Rong/gtcrn
- **VGGish**: https://github.com/tensorflow/models/tree/master/research/audioset/vggish
- **YAMNet**: https://github.com/tensorflow/models/tree/master/research/audioset/yamnet, https://github.com/w-hc/torch_audioset

## Questions & Feedback

If you have any questions or feedback, please visit [TI E2E](https://e2e.ti.com/support/processors-group/processors/f/processors-forum).
