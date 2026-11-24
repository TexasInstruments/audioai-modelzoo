#!/usr/bin/env python3
"""GCRN Speech-Enhancement Inference (TVM + TIDL).

End-to-end noisy-wav -> enhanced-wav speech enhancement for GCRN on TI devices, using
the TVM ``graph_executor`` runtime backed by the TIDL-offloaded compiled artifacts. The
default model is GCRN-mod-g16 (ase-0212, INT16). It keeps the grouped LSTM from the
original GCRN paper (G = 16: 16 smaller LSTMs instead of one large LSTM); only the encoder
and decoder layers are modified, and its convolutions are not grouped. The model is fully
offloaded to the C7x as a single TIDL subgraph, transparently inside the loaded shared
object. Pass ``--artifacts`` to run a different GCRN build instead.

Per-block timing (pre-processing STFT, model inference, post-processing iSTFT, end-to-end)
is measured, printed, and written to a markdown report beside the output wav.

Usage:
    python3 gcrn_infer_audio.py --input sample_wav/noisy.wav
    python3 gcrn_infer_audio.py --input sample_wav/noisy.wav --output enhanced.wav

On the AM62D EVM (aarch64) no special environment is needed. For x86 host emulation the
TVM x86 TIDL tools must be on LD_LIBRARY_PATH *before* Python starts (the TVM runtime
dlopen's them at module-load time):

    export LD_LIBRARY_PATH=$(python3 -c 'import os,tvm;print(os.path.dirname(tvm.__file__))')/3rdparty/x86_tidl_tools/AM62D:$LD_LIBRARY_PATH
"""

import argparse
import os
import sys
import time
from pathlib import Path
from platform import machine

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sdk_check  # noqa: E402  (inference/sdk_check.py)

import audio_utils


def load_version_config():
    """Load and parse TIDL_VER from the repo-root VERSION file."""
    version_file = Path(__file__).parent.parent.parent / 'VERSION'
    if not version_file.exists():
        raise FileNotFoundError(f"VERSION file not found at: {version_file}")
    config = dict(
        line.strip().split('=', 1)
        for line in version_file.read_text().splitlines()
        if line.strip() and not line.startswith('#')
    )
    if 'TIDL_VER' not in config:
        raise ValueError("TIDL_VER not found in VERSION file")
    return config['TIDL_VER']


TIDL_VER = os.environ.get("TIDL_VER") or load_version_config()
SOC = os.environ.get("SOC", "am62d")   # GCRN is AM62D-only; default rather than hard-fail

# edgeai-tidlrunner artifact directory name (under model_artifacts/<TIDL_VER>/<SOC>/).
DEFAULT_ARTIFACT_NAME = (
    "ase-0212_tvmrt_speech_enhancement_voicebank_demand_16k_gcrn_mod_g16_fixed_4sec_onnx"
)
REPORT_FILENAME = "gcrn-benchmark.md"

WORK_DIR = Path(__file__).parent.parent.parent.resolve()
DEFAULT_ARTIFACTS = WORK_DIR / 'model_artifacts' / TIDL_VER / SOC / DEFAULT_ARTIFACT_NAME / 'artifacts'
DEFAULT_INPUT = Path(__file__).parent / 'sample_wav' / 'noisy.wav'


def resolve_artifacts(artifacts_dir):
    """Return (graph_path, lib_path, params_path) for the current machine.

    The edgeai-tidlrunner layout ships per-arch ``deploy_lib.so.evm`` (aarch64) /
    ``deploy_lib.so.pc`` (x86) with matching ``deploy_graph.json.{evm,pc}`` and
    ``deploy_param.params.{evm,pc}``. The bare ``deploy_lib.so`` symlink points at the
    ``.pc`` x86 build, so the ``.evm``/``.pc`` suffix is selected *explicitly* — loading
    the default symlink on the EVM would load the wrong architecture.
    """
    w = Path(artifacts_dir)
    if not w.is_dir():
        raise FileNotFoundError(f"artifacts directory not found: {w}")

    suf = ".evm" if machine() == "aarch64" else ".pc"
    graph = w / f"deploy_graph.json{suf}"
    lib = w / f"deploy_lib.so{suf}"
    params = w / f"deploy_param.params{suf}"
    for p in (graph, lib, params):
        if not p.exists():
            raise FileNotFoundError(f"missing artifact {p.name!r} in {w}")
    return graph, lib, params


def check_tidl_env():
    """On x86, verify the TVM x86 TIDL tools are on LD_LIBRARY_PATH; no-op on aarch64.

    TVM's runtime dlopen's ``libvx_tidl_rt.so`` when the compiled module is loaded, and
    the dynamic loader reads LD_LIBRARY_PATH only at process start — so it must be set
    *before* Python launches. On the aarch64 EVM the real C7x is used (no host-emu libs).
    """
    if machine() == "aarch64":
        return
    import tvm  # only needed to locate the bundled x86 tools
    tools_dir = Path(tvm.__file__).parent / "3rdparty" / "x86_tidl_tools" / "AM62D"
    if tools_dir.is_dir() and str(tools_dir) not in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        raise RuntimeError(
            f"x86 TIDL tools not on LD_LIBRARY_PATH ({tools_dir}); TVM cannot dlopen "
            f"libvx_tidl_rt.so. Export it before launching Python:\n"
            f"    export LD_LIBRARY_PATH={tools_dir}:$LD_LIBRARY_PATH"
        )


def load_session(artifacts_dir):
    """Load a TVM graph_executor session from the compiled TIDL artifacts."""
    check_tidl_env()

    import tvm
    from tvm.contrib import graph_executor

    graph_path, lib_path, params_path = resolve_artifacts(artifacts_dir)

    graph = graph_path.read_text()
    # load_module infers the loader from the file extension; the ``.evm``/``.pc`` libs
    # do not end in ``.so``, so pass the shared-object format explicitly.
    lib = tvm.runtime.load_module(str(lib_path), "so")
    params = bytearray(params_path.read_bytes())

    sess = graph_executor.create(graph, lib, tvm.cpu())
    sess.load_params(params)
    return sess


def make_infer_fn(sess):
    """Build an infer_fn(x) -> y closure bound to the given TVM graph_executor session."""
    def infer_fn(x):
        sess.set_input(0, x.astype(np.float32))
        sess.run()
        return sess.get_output(0).asnumpy()
    return infer_fn


def format_table(rows, headers):
    """Format `rows` (list of value lists) with `headers` as a fixed-width text table."""
    widths = [max(len(str(r[i])) for r in ([headers] + rows)) for i in range(len(headers))]

    def fmt_row(r):
        return "  ".join(str(v).ljust(widths[i]) for i, v in enumerate(r))

    sep = "  ".join("-" * w for w in widths)
    return "\n".join([fmt_row(headers), sep] + [fmt_row(r) for r in rows])


def format_benchmark(timings, audio_seconds):
    """Format the per-block timing dict + RTF as a fixed-width text table.

    Returns (text, rtf) where rtf is the model RTF over the processed (chunked) audio.
    """
    n = max(timings["n_chunks"], 1)
    blocks = [
        ("pre-processing (STFT)", timings["pre_ms"], timings["pre_ms"] / n),
        ("model inference", timings["infer_ms"], timings["infer_ms"] / n),
        ("post-processing (iSTFT)", timings["post_ms"], timings["post_ms"] / n),
        ("end-to-end", timings["e2e_ms"], None),
    ]
    rows = [
        [label, f"{total:.2f}", "-" if per is None else f"{per:.2f}"]
        for label, total, per in blocks
    ]
    table = format_table(rows, ["block", "total (ms)", "per-chunk (ms)"])
    # The model consumes fixed CLIP_SECONDS chunks that overlap (and the last is zero-padded),
    # so it processes n_chunks * CLIP_SECONDS of audio, more than the file duration. The model
    # RTF divides by that processed length; the file RTF (cost to enhance this file) is also shown.
    processed_s = n * audio_utils.CLIP_SECONDS
    infer_s = timings["infer_ms"] / 1e3
    rtf = infer_s / processed_s
    file_rtf = infer_s / audio_seconds if audio_seconds > 0 else float("nan")
    header = (f"GCRN TVM+TIDL benchmark ({timings['n_chunks']} chunk(s) x {audio_utils.CLIP_SECONDS}s "
              f"= {processed_s:.2f}s processed, {audio_seconds:.2f}s audio file)")
    footer = (f"Real-Time Factor (inference / processed audio) = {rtf:.4f}\n"
              f"File RTF (inference / {audio_seconds:.2f}s file, includes chunk overlap + padding) "
              f"= {file_rtf:.4f}")
    return f"{header}\n\n{table}\n\n{footer}", rtf


def write_report(report_path, args, table):
    """Write the benchmark table to a markdown report beside the output wav."""
    with open(report_path, "w") as f:
        f.write("# GCRN TVM+TIDL Inference Benchmark\n\n")
        f.write(f"- machine: `{machine()}`\n")
        f.write(f"- artifacts: `{args.artifacts}`\n")
        f.write(f"- input: `{args.input}`\n")
        f.write(f"- output: `{args.output}`\n\n")
        f.write("## Per-block timing\n\n```\n")
        f.write(table)
        f.write("\n```\n")


def main():
    parser = argparse.ArgumentParser(description="GCRN speech-enhancement inference (TVM + TIDL)")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="Path to the input (noisy) wav file")
    parser.add_argument("--output", type=Path, default=None,
                        help="Path to write the enhanced wav (default: enhanced.wav beside input)")
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS,
                        help="Directory of TVM/TIDL deploy_* artifacts")
    parser.add_argument("--report", type=Path, default=None,
                        help=f"Path to the benchmark markdown report (default: {REPORT_FILENAME} beside output)")
    parser.add_argument("--overlap", type=int, default=audio_utils.DEFAULT_OVERLAP,
                        help="overlap-save overlap in samples (0 = non-overlapping concat)")
    args = parser.parse_args()

    if not args.input.exists():
        sys.exit(f"Error: input wav not found: {args.input}")
    if args.output is None:
        args.output = args.input.parent / "enhanced.wav"

    print(f"Machine: {machine()}  SOC: {SOC}  TIDL_VER: {TIDL_VER}")
    sdk_check.check()
    print(f"Artifacts: {args.artifacts}")
    print(f"Loading TVM + TIDL session...")
    try:
        sess = load_session(args.artifacts)
    except Exception as e:
        sys.exit(f"Error loading model: {e}")
    infer_fn = make_infer_fn(sess)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    y, _ = audio_utils.load_wav(str(args.input))
    audio_seconds = len(y) / audio_utils.SR

    print(f"Running inference on {args.input.name} ({audio_seconds:.2f}s)...")
    timings = {}
    try:
        audio_utils.run_pipeline(infer_fn, str(args.input), str(args.output),
                                 overlap=args.overlap, timings=timings)
    except Exception as e:
        sys.exit(f"Error during inference: {e}")
    print(f"Wrote enhanced audio to {args.output}")

    table, _rtf = format_benchmark(timings, audio_seconds)
    print()
    print(table)

    report_path = args.report or (args.output.parent / REPORT_FILENAME)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(report_path, args, table)
    print(f"\nWrote benchmark report to {report_path}")


if __name__ == "__main__":
    main()
