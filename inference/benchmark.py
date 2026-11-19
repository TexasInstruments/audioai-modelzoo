#!/usr/bin/env python3
"""Steady-state inference benchmark for the AudioAI ModelZoo demos.

The per-demo scripts (``*_infer_audio.py``) time a single pass in a fresh process, so their
numbers include first-call warm-up cost. This script measures representative steady-state
latency instead: for each model it loads the session once, feeds the demo's real sample
input, discards a few warm-up iterations, then times N back-to-back inferences.

Each model is benchmarked in its own subprocess so the C7x (single client at a time on
AM62D) is fully released before the next model loads. It reuses each demo's own
``load_session`` / preprocessing code, so it measures exactly what the demos run.

Timing covers ``set_input + run + get_output`` (TVM) or ``session.run`` (ONNX Runtime),
the same span the demo scripts report as "inference". Pre/post-processing is excluded.

Usage (from the repo root or anywhere, in the activated venv on the target):
    python3 inference/benchmark.py                       # all models
    python3 inference/benchmark.py --models gcrn_g16 yamnet
    python3 inference/benchmark.py --models vggish --warmup 20 --iters 500
"""

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

INFER_DIR = Path(__file__).parent.resolve()
REPO_DIR = INFER_DIR.parent
DEFAULT_REPORT = INFER_DIR / "benchmark-results.md"

# Per-model defaults. `audio_s` is the audio duration covered by ONE inference call
# (used for the per-inference RTF). Every model gets at least 3 warm-up + 20 timed runs;
# the fast models (VGGish11, YAMNet) get more since each call costs only a few ms.
MODELS = {
    "gcrn_g16": dict(label="GCRN-g16 (INT16)", runtime="TVM + TIDL", warmup=3, iters=20,
                     audio_s=4.0, input_desc="one 4 s STFT chunk of noisy.wav"),
    "gcrn":     dict(label="GCRN (INT16)", runtime="TVM + TIDL", warmup=3, iters=20,
                     audio_s=4.0, input_desc="one 4 s STFT chunk of noisy.wav"),
    "gtcrn":    dict(label="GTCRN (FP32)", runtime="ONNX Runtime (CPU)", warmup=3, iters=20,
                     audio_s=None, input_desc="full mix.wav STFT"),
    "vggish":   dict(label="VGGish11 (INT8)", runtime="TVM + TIDL", warmup=10, iters=100,
                     audio_s=4.0, input_desc="4 s log-mel of 139951-9-0-9.wav"),
    "yamnet":   dict(label="YAMNet (INT8)", runtime="TVM + TIDL", warmup=10, iters=100,
                     audio_s=0.96, input_desc="one 0.96 s patch of miaow_16k.wav"),
}


def _tvm_runner(sess, x):
    def run():
        sess.set_input(0, x)
        sess.run()
        return sess.get_output(0).asnumpy()
    return run


def build(model):
    """Return (run_fn, audio_seconds_per_inference, artifacts_path, session) for `model`."""
    if model in ("gcrn_g16", "gcrn"):
        sys.path.insert(0, str(INFER_DIR / "gcrn_se"))
        import audio_utils
        import gcrn_infer_audio as m
        art = m.DEFAULT_ARTIFACTS
        if model == "gcrn":
            art = art.parent.parent / (
                "ase-0201_tvmrt_speech_enhancement_voicebank_demand_16k_gcrn_fixed_4sec_onnx"
            ) / "artifacts"
        y, _ = audio_utils.load_wav(str(INFER_DIR / "gcrn_se" / "sample_wav" / "noisy.wav"))
        x = audio_utils.stft_chunk(audio_utils.frame_signal(y)[0]).astype(np.float32)
        sess = m.load_session(art)
        return _tvm_runner(sess, x), audio_utils.CLIP_SECONDS, art, sess

    if model == "gtcrn":
        sys.path.insert(0, str(INFER_DIR / "gtcrn_se"))
        import gtcrn_infer_audio as m
        y, _ = m.load_wav(INFER_DIR / "gtcrn_se" / "sample_wav" / "mix.wav")
        x = m.stft(y)
        sess = m.load_session(m.DEFAULT_MODEL)
        name = sess.get_inputs()[0].name
        return (lambda: sess.run(None, {name: x})[0]), len(y) / m.SR, m.DEFAULT_MODEL, sess

    if model == "vggish":
        sys.path.insert(0, str(INFER_DIR / "vggish11_sc"))
        import vggish_infer_audio as m
        wav = INFER_DIR / "vggish11_sc" / "sample_wav" / "139951-9-0-9.wav"
        feats, _ = m.preprocess_audio_to_features(str(wav), m.AUDIO_CONFIG_DEFAULT)
        x = (np.expand_dims(feats, 1) if feats.ndim == 3 else feats).astype(np.float32)
        sess = m.load_session(m.DEFAULT_ARTIFACTS)
        return _tvm_runner(sess, x), MODELS[model]["audio_s"], m.DEFAULT_ARTIFACTS, sess

    if model == "yamnet":
        sys.path.insert(0, str(INFER_DIR / "yamnet_sc"))
        import yamnet_infer_audio as m
        from yamnet_audio_processing import preprocess_audio_to_patches
        patches = preprocess_audio_to_patches(str(INFER_DIR / "yamnet_sc" / "samples" / "miaow_16k.wav"))[0]
        x = np.ascontiguousarray(patches[0:1], dtype=np.float32)
        sess = m.load_session(m.DEFAULT_ARTIFACTS)
        return _tvm_runner(sess, x), MODELS[model]["audio_s"], m.DEFAULT_ARTIFACTS, sess

    raise ValueError(f"unknown model {model!r}")


def bench_one(model, warmup, iters):
    """Benchmark a single model in this process; return a result dict."""
    t = time.perf_counter()
    run, audio_s, art, sess = build(model)
    load_ms = (time.perf_counter() - t) * 1e3

    warm = []
    for _ in range(max(warmup, 1)):     # always time the first (cold) call
        t = time.perf_counter()
        run()
        warm.append((time.perf_counter() - t) * 1e3)

    ts = np.empty(iters)
    for i in range(iters):
        t = time.perf_counter()
        run()
        ts[i] = (time.perf_counter() - t) * 1e3

    del run, sess   # release the C7x / DMA session before the process exits
    gc.collect()

    mean = float(ts.mean())
    return dict(
        model=model, artifacts=str(art), load_ms=load_ms, first_ms=warm[0],
        warmup=len(warm), iters=iters, audio_s=audio_s,
        mean_ms=mean, median_ms=float(np.median(ts)), min_ms=float(ts.min()),
        max_ms=float(ts.max()), p90_ms=float(np.percentile(ts, 90)),
        std_ms=float(ts.std()), rtf=(mean / 1e3) / audio_s,
    )


def format_results(results, meta):
    head = ["Model", "Runtime", "Audio / call (s)", "Cold 1st call (ms)", "Mean (ms)",
            "Median (ms)", "Min (ms)", "P90 (ms)", "Std (ms)", "RTF", "Iters"]
    rows = []
    for r in results:
        cfg = MODELS[r["model"]]
        rows.append([cfg["label"], cfg["runtime"], f"{r['audio_s']:.2f}", f"{r['first_ms']:.2f}",
                     f"{r['mean_ms']:.2f}", f"{r['median_ms']:.2f}", f"{r['min_ms']:.2f}",
                     f"{r['p90_ms']:.2f}", f"{r['std_ms']:.2f}", f"{r['rtf']:.4f}",
                     f"{r['iters']} (+{r['warmup']} warm-up)"])
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(r) + " |" for r in rows]

    lines = ["# AudioAI ModelZoo Steady-State Benchmark", ""]
    lines += [f"- {k}: `{v}`" for k, v in meta.items()]
    lines += ["", *md, "",
              "- Latency covers one model call (set_input + run + get_output); pre/post-processing excluded.",
              "- RTF = mean latency / audio duration covered by one call. RTF < 1.0 is faster than real-time.",
              "- Cold 1st call is the first inference after session load (excluded from the statistics).",
              "", "## Inputs and artifacts", ""]
    lines += [f"- **{MODELS[r['model']]['label']}**: {MODELS[r['model']]['input_desc']}; "
              f"`{r['artifacts']}`" for r in results]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description="Steady-state inference benchmark (back-to-back runs)")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS),
                   help="models to benchmark (default: all)")
    p.add_argument("--warmup", type=int, default=None, help="warm-up iterations (default: per model)")
    p.add_argument("--iters", type=int, default=None, help="timed iterations (default: per model)")
    p.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="markdown report path")
    p.add_argument("--child", help=argparse.SUPPRESS)   # internal: run one model, print JSON
    args = p.parse_args()

    if args.child:
        cfg = MODELS[args.child]
        r = bench_one(args.child, args.warmup if args.warmup is not None else cfg["warmup"],
                      args.iters if args.iters is not None else cfg["iters"])
        print("@@RESULT@@" + json.dumps(r), flush=True)
        return

    sys.path.insert(0, str(INFER_DIR))
    import sdk_check
    compat = sdk_check.check()

    results = []
    for model in args.models:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", model]
        if args.warmup is not None:
            cmd += ["--warmup", str(args.warmup)]
        if args.iters is not None:
            cmd += ["--iters", str(args.iters)]
        print(f"=== Benchmarking {MODELS[model]['label']} ...", flush=True)
        # Capture stderr too: the C7x firmware / TVM runtime log chatter is only shown on failure.
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace")
        hits = [l for l in proc.stdout.splitlines() if "@@RESULT@@" in l]
        if proc.returncode != 0 or not hits:
            print(proc.stdout[-3000:])
            print(f"    FAILED (exit {proc.returncode})", flush=True)
            continue
        r = json.loads(hits[-1].split("@@RESULT@@", 1)[1])
        results.append(r)
        print(f"    cold {r['first_ms']:.2f} ms | mean {r['mean_ms']:.2f} ms | "
              f"median {r['median_ms']:.2f} ms | RTF {r['rtf']:.4f}", flush=True)

    if not results:
        sys.exit("No benchmark succeeded.")

    sys.path.insert(0, str(INFER_DIR / "vggish11_sc"))
    from vggish_infer_audio import TIDL_VER, SOC
    meta = dict(machine=platform.machine(), soc=os.environ.get("SOC", SOC),
                sdk=f"{compat['sdk_target']} (required SDK_VER={compat['sdk_required']})",
                tvm=f"{compat['tvm_installed']} (required TVM_VER={compat['tvm_required']})",
                tidl_ver=TIDL_VER, date=time.strftime("%Y-%m-%d %H:%M"))
    if not compat["ok"]:
        meta["compatibility"] = "MISMATCH vs VERSION -- see warnings; results may not be representative"
    report = format_results(results, meta)
    print("\n" + report)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report)
    print(f"Wrote benchmark report to {args.report}")


if __name__ == "__main__":
    main()
