# GCRN TVM+TIDL Inference Benchmark

- machine: `aarch64`
- artifacts: `/root/tidl/audioai-modelzoo/model_artifacts/12_00_00_03/am62d/ase-0212_tvmrt_speech_enhancement_voicebank_demand_16k_gcrn_mod_g16_fixed_4sec_onnx/artifacts`
- input: `/root/tidl/audioai-modelzoo/inference/gcrn_se/sample_wav/noisy.wav`
- output: `/root/tidl/audioai-modelzoo/inference/gcrn_se/sample_wav/enhanced.wav`

## Per-block timing

```
GCRN TVM+TIDL benchmark (3 chunk(s) x 4s = 12.00s processed, 9.77s audio file)

block                    total (ms)  per-chunk (ms)
-----------------------  ----------  --------------
pre-processing (STFT)    37.29       12.43         
model inference          6802.66     2267.55       
post-processing (iSTFT)  100.58      33.53         
end-to-end               6940.83     -             

Real-Time Factor (inference / processed audio) = 0.5669
File RTF (inference / 9.77s file, includes chunk overlap + padding) = 0.6964
```
