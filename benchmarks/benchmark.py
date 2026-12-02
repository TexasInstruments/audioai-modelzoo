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
    python3 benchmarks/benchmark.py                       # all models
    python3 benchmarks/benchmark.py --models gcrn yamnet
    python3 benchmarks/benchmark.py --models vggish --warmup 20 --iters 500
    python3 benchmarks/benchmark.py --no-perf             # latency only (skip load windows)

After the timed loop, each child also runs a separate fixed-duration *load window*
(``--perf-seconds``, default 10 s) of back-to-back inferences under ``perf_monitor.PerfMonitor``
to report A53 load and DDR bandwidth. The latency loop runs with no sampler thread, so its
numbers are unaffected. DDR counters need root (/dev/mem); without it only A53 is reported.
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

from perf_monitor import positive_float

BENCH_DIR = Path(__file__).parent.resolve()
REPO_DIR = BENCH_DIR.parent
INFER_DIR = REPO_DIR / "inference"
DEFAULT_REPORT = BENCH_DIR / "benchmark-results.md"

# Per-model defaults. `audio_s` is the audio duration covered by ONE inference call
# (used for the per-inference RTF). Every model gets at least 3 warm-up + 20 timed runs;
# the fast models (VGGish11, YAMNet) get more since each call costs only a few ms.
MODELS = {
    "gcrn":     dict(label="GCRN-mod-g16 (INT16)", runtime="TVM + TIDL", warmup=3, iters=20,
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
    if model == "gcrn":
        sys.path.insert(0, str(INFER_DIR / "gcrn_se"))
        import audio_utils
        import gcrn_infer_audio as m
        art = m.DEFAULT_ARTIFACTS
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


def load_window(run, seconds, interval_s, min_iters=3):
    """Run back-to-back inferences under PerfMonitor for >= `seconds` and >= `min_iters`."""
    import perf_monitor
    n = 0
    pm = perf_monitor.PerfMonitor(interval_s)
    with pm:
        t_end = time.perf_counter() + seconds
        while n < min_iters or time.perf_counter() < t_end:
            run()
            n += 1
    s = pm.summary()
    pm.close()
    s["iters"] = n
    return s


def bench_one(model, warmup, iters, perf_seconds=None, perf_interval=0.1):
    """Benchmark a single model in this process; return a result dict.

    If `perf_seconds` is set, a load window follows the (unperturbed) timed loop.
    """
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

    perf = load_window(run, perf_seconds, perf_interval) if perf_seconds else None

    del run, sess   # release the C7x / DMA session before the process exits
    gc.collect()

    mean = float(ts.mean())
    return dict(
        model=model, artifacts=str(art), load_ms=load_ms, first_ms=warm[0],
        warmup=len(warm), iters=iters, audio_s=audio_s,
        mean_ms=mean, median_ms=float(np.median(ts)), min_ms=float(ts.min()),
        max_ms=float(ts.max()), p90_ms=float(np.percentile(ts, 90)),
        std_ms=float(ts.std()), rtf=(mean / 1e3) / audio_s, perf=perf,
    )


def md_table(head, rows, n_text=1):
    """Markdown table; the first `n_text` columns are left-aligned, the numeric rest right-aligned."""
    align = ["---"] * n_text + ["---:"] * (len(head) - n_text)
    return (["| " + " | ".join(head) + " |", "|" + "|".join(align) + "|"]
            + ["| " + " | ".join(r) + " |" for r in rows])


def format_results(results, meta, baseline=None):
    head = ["Model", "Runtime", "Audio / call (s)", "Cold 1st call (ms)", "Mean (ms)",
            "Median (ms)", "Min (ms)", "P90 (ms)", "Std (ms)", "RTF", "Iters"]
    rows = []
    for r in results:
        cfg = MODELS[r["model"]]
        rows.append([cfg["label"], cfg["runtime"], f"{r['audio_s']:.2f}", f"{r['first_ms']:.2f}",
                     f"{r['mean_ms']:.2f}", f"{r['median_ms']:.2f}", f"{r['min_ms']:.2f}",
                     f"{r['p90_ms']:.2f}", f"{r['std_ms']:.2f}", f"{r['rtf']:.4f}",
                     f"{r['iters']} (+{r['warmup']} warm-up)"])
    md = md_table(head, rows, n_text=2)

    lines = ["# AudioAI ModelZoo Steady-State Benchmark", ""]
    lines += [f"- {k}: `{v}`" for k, v in meta.items()]
    lines += ["", *md, "",
              "- Latency covers one model call (set_input + run + get_output); pre/post-processing excluded.",
              "- RTF = mean latency / audio duration covered by one call. RTF < 1.0 is faster than real-time.",
              "- Cold 1st call is the first inference after session load (excluded from the statistics).",
              "", "## Inputs and artifacts", ""]
    lines += [f"- **{MODELS[r['model']]['label']}**: {MODELS[r['model']]['input_desc']}; "
              f"`{r['artifacts']}`" for r in results]
    lines += format_perf(results, baseline)
    return "\n".join(lines) + "\n"


def _perf_row(label, s, iters, base_mbps=None):
    """One table row. `iters` is None for the idle baseline; `base_mbps` None = no baseline."""
    c, d = s["cpu"], s["ddr"]
    na, dash = "n/a", "–"
    row = [label, f"{s['wall_s']:.1f}", dash if iters is None else str(iters),
           f"{c['total_pct']:.1f}", f"{c['peak_total_pct']:.1f}"]
    if d.get("available"):
        row += [f"{d['rd_mbps']:.0f}", f"{d['wr_mbps']:.0f}",
                f"{d['total_mbps']:.0f}", f"{d['peak_total_mbps']:.0f}"]
        if iters:
            row.append(f"{d['total_mb'] / iters:.2f}")
            row.append(f"{(d['total_mb'] - base_mbps * s['wall_s']) / iters:.2f}"
                       if base_mbps is not None else na)
        else:
            row += [dash, dash]
    else:
        row += [na] * (4 if iters is None else 6)
        if iters is None:
            row += [dash, dash]
    return row


def format_perf(results, baseline):
    """Markdown lines for the A53 load / DDR bandwidth section (empty if no load windows ran)."""
    with_perf = [r for r in results if r.get("perf")]
    if not with_perf:
        return []
    head = ["Model", "Window (s)", "Inferences", "A53 avg %", "A53 peak %",
            "DDR read MB/s", "DDR write MB/s", "DDR total MB/s", "DDR peak MB/s",
            "DDR MB / inference", "DDR MB / inference, net of idle"]
    base_ok = bool(baseline and baseline["ddr"].get("available"))
    base_mbps = baseline["ddr"]["total_mbps"] if base_ok else None
    rows = [_perf_row("_idle_", baseline, None)] if baseline else []
    rows += [_perf_row(MODELS[r["model"]]["label"], r["perf"], r["perf"]["iters"], base_mbps)
             for r in with_perf]
    interval = with_perf[0]["perf"]["interval_s"]
    lines = ["", "## A53 load and DDR bandwidth", "",
             "Each model runs back-to-back inferences for a fixed load window after the timed "
             "loop above, with a sampler thread reading CPU and DDR counters every "
             f"{interval} s. The timed loop runs without the sampler, so its latencies are "
             "unaffected. The _idle_ row is a window with no model running.", "",
             *md_table(head, rows)]
    lines += ["",
              "Column definitions:", "",
              "- **Window (s)**: wall-clock length of the load window.",
              "- **Inferences**: number of model calls completed in the window. A slow model "
              "runs at least 3, so its window can exceed the target length.",
              "- **A53 avg %**: busy time of all A53 cores averaged over the window, as % of "
              "total capacity (100 % = every core busy the whole time). Counts all processes, "
              "not just the benchmark.",
              f"- **A53 peak %**: highest A53 load (same scale) in any single {interval} s "
              "sample.",
              "- **DDR read / write / total MB/s**: average DDR traffic over the window "
              "(1 MB = 10^6 bytes).",
              f"- **DDR peak MB/s**: highest read + write rate in any single {interval} s "
              "sample. It understates the burst rate of the short models (VGGish11, YAMNet).",
              "- **DDR MB / inference**: all DDR traffic in the window divided by Inferences.",
              "- **DDR MB / inference, net of idle**: the same after subtracting the _idle_ "
              "rate × window, which approximates the traffic the model itself causes; n/a "
              "without an idle baseline.",
              "",
              "Notes:", "",
              "- DDR counters are SoC-wide: they count traffic from the C7x, A53, DMA, R5F and "
              "Linux. The idle board already writes about 1.1 GB/s, likely from remote-core "
              "firmware. They are read from the DDRSS perf counters via /dev/mem "
              "(counter 0 = write, 1 = read, 64 B per transaction).",
              "- GCRN-mod-g16, VGGish11 and YAMNet run fully on the C7x (one TIDL subgraph "
              "each), so their A53 load is mostly runtime dispatch and waiting. GTCRN runs "
              "fully on the A53 cores.",
              "- Per-core and per-process CPU figures are kept in the JSON result only."]
    if baseline and not base_ok:
        lines.append(f"- Idle DDR baseline unavailable: {baseline['ddr'].get('reason')}")
    elif not baseline:
        lines.append("- Idle DDR baseline not measured.")
    for r in with_perf:
        d = r["perf"]["ddr"]
        if not d.get("available") and d.get("reason") != (baseline or {}).get("ddr", {}).get("reason"):
            lines.append(f"- {MODELS[r['model']]['label']}: DDR unavailable: {d.get('reason')}")
    return lines


def main():
    p = argparse.ArgumentParser(description="Steady-state inference benchmark (back-to-back runs)")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS),
                   help="models to benchmark (default: all)")
    p.add_argument("--warmup", type=int, default=None, help="warm-up iterations (default: per model)")
    p.add_argument("--iters", type=int, default=None, help="timed iterations (default: per model)")
    p.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="markdown report path")
    p.add_argument("--no-perf", action="store_true",
                   help="skip the A53 load / DDR bandwidth windows (latency only)")
    p.add_argument("--perf-seconds", type=positive_float, default=10.0,
                   help="load-window length per model in seconds (default: 10)")
    p.add_argument("--perf-interval", type=positive_float, default=0.1,
                   help="load/bandwidth sampling period in seconds (default: 0.1)")
    p.add_argument("--child", help=argparse.SUPPRESS)   # internal: run one model, print JSON
    args = p.parse_args()

    if args.child:
        cfg = MODELS[args.child]
        r = bench_one(args.child, args.warmup if args.warmup is not None else cfg["warmup"],
                      args.iters if args.iters is not None else cfg["iters"],
                      perf_seconds=None if args.no_perf else args.perf_seconds,
                      perf_interval=args.perf_interval)
        print("@@RESULT@@" + json.dumps(r), flush=True)
        return

    sys.path.insert(0, str(INFER_DIR))
    import sdk_check
    compat = sdk_check.check()

    baseline = None
    if not args.no_perf:
        import perf_monitor
        print("=== Measuring idle baseline (3 s) ...", flush=True)
        baseline = perf_monitor.measure_baseline(3.0, args.perf_interval)
        print("    " + perf_monitor.format_summary(baseline).replace("\n", "\n    "), flush=True)
        if not baseline["ddr"].get("available"):
            print(f"    WARNING: DDR bandwidth unavailable: {baseline['ddr'].get('reason')}",
                  flush=True)

    results = []
    for model in args.models:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", model]
        if args.warmup is not None:
            cmd += ["--warmup", str(args.warmup)]
        if args.iters is not None:
            cmd += ["--iters", str(args.iters)]
        if args.no_perf:
            cmd += ["--no-perf"]
        else:
            cmd += ["--perf-seconds", str(args.perf_seconds),
                    "--perf-interval", str(args.perf_interval)]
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
        if r.get("perf"):
            c, d = r["perf"]["cpu"], r["perf"]["ddr"]
            msg = (f"    load window {r['perf']['wall_s']:.1f} s / {r['perf']['iters']} iters | "
                   f"A53 {c['total_pct']:.1f} % (proc {c['proc_pct_1core']:.1f} % of 1 core)")
            if d.get("available"):
                msg += f" | DDR {d['total_mbps']:.1f} MB/s, {d['total_mb'] / r['perf']['iters']:.2f} MB/inf"
            else:
                msg += f" | DDR unavailable: {d.get('reason')}"
            print(msg, flush=True)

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
    report = format_results(results, meta, baseline)
    print("\n" + report)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report)
    print(f"Wrote benchmark report to {args.report}")


if __name__ == "__main__":
    main()
