# AudioAI-ModelZoo

A collection of optimized Deep Neural Network (DNN) models for Audio Tasks on TI EdgeAI processors. Models are converted from PyTorch and TensorFlow into embedded-friendly formats optimized for TI SoCs.

**Notice**: The models in this repository are being made available for experimentation and development - they are not meant for deployment in production.

## System Requirements

- **Processors**: AM62D, (AM62A - not fully tested)
- **SDK Version**: AM62D 12.1
- **TIDL Version**: 11_02_18_00

## Quick Start

### Git pull the project

On the Linux command line on the target (AM62D or AM62A)

```bash
mkdir -p ~/tidl && cd ~/tidl
git clone https://github.com/TexasInstruments-Sandbox/audioai-modelzoo.git
cd audioai-modelzoo
```

### Setup (Python venv)

The notebooks run directly on the target rootfs in a Python virtual environment. This reuses the TIDL-enabled TVM runtime already present in the Processor SDK rootfs.

```bash
cd ~/tidl/audioai-modelzoo
./download_models.sh -y
./venv/setup_venv.sh            # creates ~/venv/modelzoo with --system-site-packages
```

The download script provides an interactive menu (omit `-y`). The setup script checks for the TIDL-enabled `tvm` runtime in the system site-packages, and verifies the venv's pip-installed (upstream) `onnxruntime` shadows the rootfs `onnxruntime-tidl` build before finishing.

Activate the venv in each new shell before running the scripts below:

```bash
source ~/venv/modelzoo/bin/activate
```

### Start Jupyter Lab

```bash
cd ~/tidl/audioai-modelzoo
./venv/jupyter_lab_venv.sh
```

The script displays a highlighted access URL (token: `tidl`) and pre-loads the inference notebooks in tabs.

> Prefer Docker? See [DOCKER.md](DOCKER.md) for the container-based workflow.

## Pre-Trained Models

Models are located in the **[models](models)** folder.

### Speech Enhancement (Audio-to-Audio)

#### GCRN

Runs on the TVM `graph_executor` runtime with the TIDL-offloaded artifacts (the DSP-accelerated speech-enhancement demo for AM62D).

_**Inference in Jupyter Notebook**_: [inference/gcrn_se/gcrn_inference.ipynb](inference/gcrn_se/gcrn_inference.ipynb)

Python script version (run in the activated venv):

```bash
cd ~/tidl/audioai-modelzoo/inference/gcrn_se
python3 gcrn_infer_audio.py --input sample_wav/noisy.wav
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

Python script version (run in the activated venv, or inside the Docker container):

```bash
cd ~/tidl/audioai-modelzoo/inference/vggish11_sc
python3 vggish_infer_audio.py --audio-file sample_wav/139951-9-0-9.wav
```

#### YAMNet

_**Inference in Jupyter Notebook**_: [inference/yamnet_sc/yamnet_inference.ipynb](inference/yamnet_sc/yamnet_inference.ipynb)

Python script version (run in the activated venv, or inside the Docker container):

```bash
cd ~/tidl/audioai-modelzoo/inference/yamnet_sc
python3 yamnet_infer_audio.py --audio-file samples/miaow_16k.wav
```

## Performance Benchmarks

|      Model      | Input Audio (sec) | Inference Time (ms) | Real-Time Factor |
| :-------------: | :---------------: | :-----------------: | :--------------: |
|  GCRN (INT16)   |  9.77 (3 chunks)  |   38584.84 total    |      3.950       |
|  GTCRN (FP32)   |       9.77        |       679.90        |      0.070       |
| VGGish11 (INT8) |       4.00        |        8.88         |      0.002       |
|  YAMNet (INT8)  | 6.73 (7 patches)  |     17.53 total     |      0.003       |

_Note: Real-Time Factor (RTF) = Processing Time / Audio Duration. RTF < 1.0 means faster than real-time. Performance metrics may vary depending on system conditions._

## Model References

- **GCRN**: https://github.com/JupiterEthan/GCRN-complex
- **GTCRN**: https://github.com/Xiaobin-Rong/gtcrn
- **VGGish**: https://github.com/tensorflow/models/tree/master/research/audioset/vggish
- **YAMNet**: https://github.com/tensorflow/models/tree/master/research/audioset/yamnet, https://github.com/w-hc/torch_audioset
