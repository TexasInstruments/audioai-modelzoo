# YAMNet: sound classification

YAMNet classifies audio into the 521 AudioSet event classes. It processes one 0.96 s patch per call; the demo splits a clip into patches and aggregates the scores. On AM62D the whole model runs in INT8 on the C7x DSP as a single TIDL subgraph; the log-mel feature extraction runs on the Arm CPU.

## At a glance

| Item              | Value                                                           |
| ----------------- | --------------------------------------------------------------- |
| Task              | Sound event classification, 521 AudioSet classes                |
| Artifact          | `ac-0201_tvmrt_audio_classification_urbansound8k_yamnet_onnx`   |
| Parameters        | 3,729,483 (3.73 M)                                              |
| MACs per call     | 69.2 M                                                          |
| Input             | `audio` [1, 1, 96, 64]: log-mel patch, 96 frames × 64 mel bands |
| Output            | `class_scores` [1, 521]: one score per AudioSet class           |
| Audio per call    | 0.96 s at 16 kHz                                                |
| Precision         | INT8                                                            |
| Runtime on AM62D  | TVM + TIDL: 1 TIDL subgraph on the C7x, no layers left on TVM   |
| ONNX opset / size | 18 / 14.9 MB                                                    |

## Origin

- Upstream reference: [YAMNet (tensorflow/models)](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet). The ONNX model is exported from the PyTorch port [w-hc/torch_audioset](https://github.com/w-hc/torch_audioset).
- Backbone paper: A. Howard et al., "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications," 2017.
- Checkpoint: the original YAMNet weights trained on AudioSet (521 classes), not retrained.

## Architecture

- MobileNetV1: a stride-2 3 × 3 convolution, then 13 depthwise-separable blocks (depthwise 3 × 3 followed by pointwise 1 × 1, each with ReLU). Channels grow to 1024. That is 27 convolution layers in total.
- Global average pooling, then FC 1024 → 521.

## Pre-processing

These run on the Arm CPU in the demo, outside the model:

- Sample rate 16 kHz.
- STFT: n_fft 512, hop 160 (10 ms), window length 400 (25 ms), Hann window, centered.
- Mel: 64 bands from 125 to 7500 Hz (HTK scale) on the magnitude spectrum, then log with offset 0.001.
- The log-mel frames are split into 96-frame (0.96 s) patches, one model call per patch.

## Classes

The 521 AudioSet class names are in [yamnet_class_map.yml](yamnet_class_map.yml).

## TI modifications

None. The model is used as exported.

## Reference accuracy

| Dataset               | Top-1 accuracy     |
| --------------------- | ------------------ |
| UrbanSound8K, fold 10 | 54.0 % (zero-shot) |

This is the reference metric recorded in the model's compile config (`config.yaml`, `metric_reference`). The evaluation pipeline and dataset handling live in [edgeai-tidlrunner](https://github.com/TexasInstruments/edgeai-tidlrunner); this repository does not reproduce them.

The model is not trained on UrbanSound8K. edgeai-tidlrunner sums the 521 AudioSet probabilities into the 10 UrbanSound8K classes using a fixed AudioSet-to-UrbanSound8K class mapping, and scores the result. The 54.0 % is therefore not comparable with the 77.0 % of [VGGish11](../vggish11_sc/README.md), which is trained on UrbanSound8K.

## Performance and demo

- Latency and RTF on AM62D: see [Performance Benchmarks](../../README.md#performance-benchmarks).
- Notebook: [yamnet_inference.ipynb](yamnet_inference.ipynb). Script: [yamnet_infer_audio.py](yamnet_infer_audio.py).

MACs count Conv and Gemm layers from the ONNX graph; activations and pooling are not counted.
