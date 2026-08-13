# GCRN TVM+TIDL Inference Benchmark

- machine: `aarch64`
- artifacts: `/root/tidl/audioai-modelzoo/model_artifacts/11_02_18_00/am62d/ase-0201_tvmrt_speech_enhancement_voicebank_demand_16k_gcrn_fixed_4sec_onnx_cf12_ci2/artifacts`
- input: `sample_wav/noisy.wav`
- output: `sample_wav/enhanced.wav`

## Per-block timing

```
GCRN TVM+TIDL benchmark (3 chunk(s), 9.77s audio)

block                    total (ms)  per-chunk (ms)
-----------------------  ----------  --------------
pre-processing (STFT)    37.92       12.64
model inference          38584.84    12861.61
post-processing (iSTFT)  88.31       29.44
end-to-end               38711.36    -

Real-Time Factor (inference / audio) = 3.9498
```
