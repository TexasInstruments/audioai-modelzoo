# VGGish11: sound classification

VGGish11 classifies a 4 s, 16 kHz audio clip into the 10 UrbanSound8K classes and also returns a 512-dimensional embedding. On AM62D the whole model runs in INT8 on the C7x DSP as a single TIDL subgraph; the log-mel feature extraction runs on the Arm CPU.

## At a glance

| Item              | Value                                                                   |
| ----------------- | ----------------------------------------------------------------------- |
| Task              | Sound classification, 10 UrbanSound8K classes                           |
| Artifact          | `ac-0101_tvmrt_audio_classification_urbansound8k_vggish11_onnx`         |
| Parameters        | 10,797,836 (10.8 M)                                                     |
| MACs per call     | 1.15 G                                                                  |
| Input             | `input` [1, 1, 64, 126]: log-mel spectrogram, 64 mel bands × 126 frames |
| Output            | `output` [1, 10]: class logits; `embeddings` [1, 512]: audio embedding  |
| Audio per call    | 4.00 s at 16 kHz                                                        |
| Precision         | INT8                                                                    |
| Runtime on AM62D  | TVM + TIDL: 1 TIDL subgraph on the C7x, no layers left on TVM           |
| ONNX opset / size | 15 / 43.2 MB                                                            |

## Origin

- Upstream reference: [VGGish (tensorflow/models)](https://github.com/tensorflow/models/tree/master/research/audioset/vggish)
- Paper: S. Hershey et al., "CNN Architectures for Large-Scale Audio Classification," ICASSP 2017.
- Checkpoint: trained by TI on UrbanSound8K (10 classes).

## Architecture

- 8 convolution layers (3 × 3, each followed by ReLU) with 64, 128, 256, 256, 512, 512, 512 and 512 channels, and 5 max-pooling layers.
- FC 3072 → 512, which gives the embedding, then FC 512 → 10 for the class logits.

This model differs from the original VGGish, which takes a 0.96 s, 96 × 64 patch, has 3 FC layers and returns a 128-dimensional embedding.

## Pre-processing

These run on the Arm CPU in the demo, outside the model:

- Sample rate 16 kHz, 4.00 s clip.
- STFT: n_fft 1024, hop 512, window length 1024, Hann window, centered.
- Mel: 64 bands from 0 to 8000 Hz (HTK scale) on the power spectrum, then log with offset 1e-9.

## Classes

air_conditioner, car_horn, children_playing, dog_bark, drilling, engine_idling, gun_shot, jackhammer, siren, street_music.

## TI modifications

TI uses a simplified network based on VGG-11 in place of the original, larger VGGish network (see [Architecture](#architecture)), and trains it on UrbanSound8K with a 10-class head.

## Reference accuracy

| Dataset               | Top-1 accuracy |
| --------------------- | -------------- |
| UrbanSound8K, fold 10 | 77.0 %         |

This is the reference metric recorded in the model's compile config (`config.yaml`, `metric_reference`). The evaluation pipeline and dataset handling live in [edgeai-tidlrunner](https://github.com/TexasInstruments/edgeai-tidlrunner); this repository does not reproduce them.

## Performance and demo

- Latency and RTF on AM62D: see [Performance Benchmarks](../../README.md#performance-benchmarks).
- Notebook: [vggish_inference.ipynb](vggish_inference.ipynb). Script: [vggish_infer_audio.py](vggish_infer_audio.py).

MACs count Conv and Gemm layers from the ONNX graph; activations and pooling are not counted.
