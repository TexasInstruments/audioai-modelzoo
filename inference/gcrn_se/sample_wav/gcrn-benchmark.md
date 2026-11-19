# GCRN TVM+TIDL Inference Benchmark

- machine: `aarch64`
- artifacts: `/root/tidl/audioai-modelzoo/model_artifacts/12_00_00_03/am62d/ase-0211_tvmrt_speech_enhancement_voicebank_demand_16k_gcrn_g16_fixed_4sec_onnx/artifacts`
- input: `/root/tidl/audioai-modelzoo/inference/gcrn_se/sample_wav/noisy.wav`
- output: `/root/tidl/audioai-modelzoo/inference/gcrn_se/sample_wav/enhanced.wav`

## Per-block timing

```
GCRN TVM+TIDL benchmark (3 chunk(s) x 4s = 12.00s processed, 9.77s audio file)

block                    total (ms)  per-chunk (ms)
-----------------------  ----------  --------------
pre-processing (STFT)    38.49       12.83         
model inference          16011.24    5337.08       
post-processing (iSTFT)  143.05      47.68         
end-to-end               16193.09    -             

Real-Time Factor (inference / processed audio) = 1.3343
File RTF (inference / 9.77s file, includes chunk overlap + padding) = 1.6390
```
