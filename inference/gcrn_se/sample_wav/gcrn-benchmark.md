# GCRN TVM+TIDL Inference Benchmark

- machine: `aarch64`
- artifacts: `/root/tidl/audioai-modelzoo/model_artifacts/11_02_18_00/am62d/ase-0201_tvmrt_speech_enhancement_voicebank_demand_16k_gcrn_fixed_4sec_onnx/artifacts`
- input: `sample_wav/noisy.wav`
- output: `sample_wav/enhanced.wav`

## Per-block timing

```
GCRN TVM+TIDL benchmark (3 chunk(s), 9.77s audio)

block                    total (ms)  per-chunk (ms)
-----------------------  ----------  --------------
pre-processing (STFT)    36.01       12.00         
model inference          38579.63    12859.88      
post-processing (iSTFT)  84.06       28.02         
end-to-end               38699.97    -             

Real-Time Factor (inference / audio) = 3.9492
```
