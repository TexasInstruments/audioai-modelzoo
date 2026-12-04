# AudioAI-ModelZoo

A collection of optimized Deep Neural Network (DNN) models for Audio Tasks on TI EdgeAI processors. Models are converted from PyTorch and TensorFlow into embedded-friendly formats optimized for TI SoCs.

**Notice**: The models in this repository are being made available for experimentation and development - they are not meant for deployment in production.

## System Requirements

- **Processor**: AM62D
- **SDK Version**: [AM62D Processor SDK Linux](https://software-dl.ti.com/processor-sdk-linux/esd/AM62DX/latest/exports/docs/devices/AM62DX/index.html) 12.2
- **TIDL Version**: 12_00_00_03

The required versions are declared in [VERSION](VERSION) (`SDK_VER`, `TVM_VER`, `TIDL_VER`). `setup_venv.sh`, the inference scripts and `benchmarks/benchmark.py` compare them with the target, using `TISDK_VERSION` from `/etc/os-release` and the installed `ti_tvm_am62x` package. A mismatch prints a `WARNING` but doesn't stop the scripts. Run the check on its own with `python3 inference/sdk_check.py`.

## Documentation & Resources

- [AM62D Processor SDK Linux documentation](https://software-dl.ti.com/processor-sdk-linux/esd/AM62DX/latest/exports/docs/devices/AM62DX/index.html): the SDK the demos run on. The compiled artifacts only run with the SDK version given in [VERSION](VERSION).
- [TVM + TIDL User's Guide](https://software-dl.ti.com/codegen/docs/tvm/tvm_tidl_users_guide/index.html): the deep learning compiler and runtime used to offload the models to the C7x DSP.
- [AM62D EdgeAI documentation](https://software-dl.ti.com/processor-sdk-linux/esd/AM62DX/latest/exports/docs/devices/AM62DX/edgeai/index.html): the Edge AI developer's guide for the AM62D, including a dedicated [EdgeAI Model Zoo](https://software-dl.ti.com/processor-sdk-linux/esd/AM62DX/latest/exports/docs/devices/AM62DX/edgeai/model_zoo.html) section on this audio AI model zoo.
- [AUDIO-AM62D-EVM](https://www.ti.com/tool/AUDIO-AM62D-EVM): the AM62D evaluation module the demos and benchmarks run on.
- [edgeai-tidlrunner](https://github.com/TexasInstruments/edgeai-tidlrunner): compiles the model artifacts and evaluates their accuracy on the reference datasets.

## Quick Start

### Git pull the project

On the Linux command line on the AM62D target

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

The download script provides an interactive menu (omit `-y`). Setup checks for the TIDL-enabled `tvm` runtime in the system site-packages. Post-install import checks are off by default. For internal testing, run `SETUP_VENV_VERIFY=1 ./setup_venv.sh` to enable them, including the check that the upstream `onnxruntime` loads from the venv.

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

### Model Summary

| Model        | Task                               | Architecture                                       | Params |           MACs / call | Input (per call)              | Precision / Runtime           | Details                                       |
| :----------- | :--------------------------------- | :------------------------------------------------- | -----: | --------------------: | :---------------------------- | :---------------------------- | :-------------------------------------------- |
| GCRN-mod-g16 | Speech enhancement                 | Gated conv encoder–decoder + grouped LSTM (G = 16) | 2.78 M |                5.58 G | Complex STFT, 4 s             | INT16 (LSTM FP32), TVM + TIDL | [Model card](inference/gcrn_se/README.md)     |
| GTCRN        | Speech enhancement                 | Grouped temporal conv + dual-path grouped GRU      | 48.8 K | 26.4 M per s of audio | Complex STFT, variable length | FP32, ONNX Runtime (CPU)      | [Model card](inference/gtcrn_se/README.md)    |
| VGGish11     | Sound classification (10 classes)  | VGG-11-style CNN (8 conv + 2 FC)                   | 10.8 M |                1.15 G | Log-mel 64 × 126, 4 s         | INT8, TVM + TIDL              | [Model card](inference/vggish11_sc/README.md) |
| YAMNet       | Sound classification (521 classes) | MobileNetV1 (depthwise-separable)                  | 3.73 M |                69.2 M | Log-mel 96 × 64, 0.96 s       | INT8, TVM + TIDL              | [Model card](inference/yamnet_sc/README.md)   |

_Note: Parameters and MACs are taken from the ONNX models. MACs count convolution, matrix-multiply and recurrent (LSTM/GRU) layers only. Reference accuracy, model origin and architecture details are in each model card._

### Speech Enhancement (Audio-to-Audio)

#### GCRN

Runs on the TVM `graph_executor` runtime with the TIDL-offloaded artifacts (the DSP-accelerated speech-enhancement demo for AM62D). The model is **GCRN-mod-g16** (`ase-0212`): it keeps the grouped LSTM from the original GCRN paper (G = 16: 16 smaller LSTMs instead of one large LSTM); only the encoder and decoder layers are modified, and its convolutions are not grouped. It is fully offloaded to the C7x as a single TIDL subgraph, so no layers fall back to the ARM CPU.

_**Model card**_: [inference/gcrn_se/README.md](inference/gcrn_se/README.md)

_**Inference in Jupyter Notebook**_: [inference/gcrn_se/gcrn_inference.ipynb](inference/gcrn_se/gcrn_inference.ipynb)

Python script version (run in the activated venv):

```bash
cd ~/tidl/audioai-modelzoo/inference/gcrn_se
python3 gcrn_infer_audio.py --input sample_wav/noisy.wav
```

#### GTCRN

Runs FP32 on the ARM CPU via upstream ONNX Runtime (no TIDL offload) — already faster than real-time.

_**Model card**_: [inference/gtcrn_se/README.md](inference/gtcrn_se/README.md)

_**Inference in Jupyter Notebook**_: [inference/gtcrn_se/gtcrn_inference.ipynb](inference/gtcrn_se/gtcrn_inference.ipynb)

Python script version (run in the activated venv):

```bash
cd ~/tidl/audioai-modelzoo/inference/gtcrn_se
python3 gtcrn_infer_audio.py --input sample_wav/mix.wav
```

### Sound Classification (Audio-to-Class)

#### VGGish11

_**Model card**_: [inference/vggish11_sc/README.md](inference/vggish11_sc/README.md)

_**Inference in Jupyter Notebook**_: [inference/vggish11_sc/vggish_inference.ipynb](inference/vggish11_sc/vggish_inference.ipynb)

Python script version (run in the activated venv):

```bash
cd ~/tidl/audioai-modelzoo/inference/vggish11_sc
python3 vggish_infer_audio.py --audio-file sample_wav/139951-9-0-9.wav
```

#### YAMNet

_**Model card**_: [inference/yamnet_sc/README.md](inference/yamnet_sc/README.md)

_**Inference in Jupyter Notebook**_: [inference/yamnet_sc/yamnet_inference.ipynb](inference/yamnet_sc/yamnet_inference.ipynb)

Python script version (run in the activated venv):

```bash
cd ~/tidl/audioai-modelzoo/inference/yamnet_sc
python3 yamnet_infer_audio.py --audio-file samples/miaow_16k.wav
```

## Performance Benchmarks

Steady-state latency, measured with [benchmarks/benchmark.py](benchmarks/benchmark.py): the session is loaded once, warm-up runs are discarded, and at least 20 inferences (100 for VGGish11/YAMNet) are timed back to back.

|        Model         |      Runtime       | Audio / call (s) | Mean latency (ms) | Real-Time Factor |
| :------------------: | :----------------: | :--------------: | :---------------: | :--------------: |
| GCRN-mod-g16 (INT16) |     TVM + TIDL     |       4.00       |      2233.81      |      0.559       |
|     GTCRN (FP32)     | ONNX Runtime (CPU) |       9.77       |      760.52       |      0.078       |
|   VGGish11 (INT8)    |     TVM + TIDL     |       4.00       |       9.68        |      0.002       |
|    YAMNet (INT8)     |     TVM + TIDL     |       0.96       |       4.63        |      0.005       |

_Measured on AM62D EVM, SDK 12.2, TIDL 12_00_00_03._

_Note: Real-Time Factor (RTF) = mean latency of one model call / audio duration covered by that call. RTF < 1.0 means faster than real-time. Latency covers the model call only (pre/post-processing excluded). Performance metrics may vary depending on system conditions._

To reproduce (in the activated venv on the target):

```bash
cd ~/tidl/audioai-modelzoo
python3 benchmarks/benchmark.py                          # all models
python3 benchmarks/benchmark.py --models gcrn yamnet --iters 50
```

Each model runs in its own subprocess so the C7x is released between models. The results, including cold first-call latency, min/median/P90 and the exact artifact paths, are written to `benchmarks/benchmark-results.md` (Git-ignored; use `--report` for another path). The checked-in reference measurements, including A53 load and DDR bandwidth, are in [benchmarks/results/am62d-sdk12.2.md](benchmarks/results/am62d-sdk12.2.md).

The per-demo scripts above time one pass in a fresh process, so their numbers include first-call overhead. The GCRN script reports two RTFs. The model RTF divides by the audio actually processed, which is 3 × 4 s = 12 s for the 9.77 s sample: the 4 s chunks overlap by 1 s and the last one is zero-padded. This is the same definition as the table above, so the values are comparable. The file RTF divides by the file duration, so it also counts that overlap and padding.

## Model References

Full details for each model are in its model card.

- **GCRN**: https://github.com/JupiterEthan/GCRN-complex. K. Tan and D. Wang, "Learning complex spectral mapping with gated convolutional recurrent networks for monaural speech enhancement," IEEE/ACM TASLP, 2020.
- **GTCRN**: https://github.com/Xiaobin-Rong/gtcrn. X. Rong et al., "GTCRN: A Speech Enhancement Model Requiring Ultralow Computational Resources," ICASSP 2024.
- **VGGish**: https://github.com/tensorflow/models/tree/master/research/audioset/vggish. S. Hershey et al., "CNN Architectures for Large-Scale Audio Classification," ICASSP 2017.
- **YAMNet**: https://github.com/tensorflow/models/tree/master/research/audioset/yamnet, https://github.com/w-hc/torch_audioset. Backbone: A. Howard et al., "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications," 2017.

## Questions & Feedback

If you have any questions or feedback, please visit [TI E2E](https://e2e.ti.com/support/processors-group/processors/f/processors-forum).
