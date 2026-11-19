#!/usr/bin/env python3
"""GTCRN Speech-Enhancement Inference (upstream ONNX Runtime, CPU).

End-to-end noisy-wav -> enhanced-wav speech enhancement for GTCRN, running the ONNX
model on ``CPUExecutionProvider``. The ONNX model is loaded from the versioned
``model_artifacts/<TIDL_VER>/<SOC>/...`` tree (same layout as the sibling demos), but unlike
gcrn_se there is no compiled TIDL delegate — it runs FP32 on the ARM CPU (already faster than
real-time, RTF ~0.08).

Usage:
    python3 gtcrn_infer_audio.py --input sample_wav/mix.wav
    python3 gtcrn_infer_audio.py --self-check
"""

import argparse
import functools
import os
import sys
import time
import warnings
from pathlib import Path
from platform import machine

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sdk_check  # noqa: E402  (inference/sdk_check.py)
import onnxruntime as ort
import soundfile as sf
import torch

# --- GTCRN model / STFT constants -------------------------------------------------
SR = 16000          # sample rate (Hz)
N_FFT = 512         # STFT FFT size
HOP_LENGTH = 256    # STFT hop size
WIN_LENGTH = 512    # STFT window length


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
SOC = os.environ.get("SOC", "am62d")   # GTCRN is AM62D-oriented; default rather than hard-fail

# onnxrt artifact dir under model_artifacts/<TIDL_VER>/<SOC>/; ONNX file lives in its model/ subdir
DEFAULT_ARTIFACT_NAME = (
    "ase-0100_onnxrt_speech_enhancement_voicebank_demand_16k_gtcrn_dns3_onnx"
)
WORK_DIR = Path(__file__).parent.parent.parent.resolve()
DEFAULT_MODEL = WORK_DIR / 'model_artifacts' / TIDL_VER / SOC / DEFAULT_ARTIFACT_NAME / 'model' / 'gtcrn_dns3.onnx'
DEFAULT_INPUT = Path(__file__).parent / 'sample_wav' / 'mix.wav'


@functools.lru_cache(maxsize=1)
def gtcrn_window():
    """sqrt-Hann window used for both the forward and inverse STFT (GTCRN reference)."""
    return torch.hann_window(WIN_LENGTH).pow(0.5)


def stft(y):
    """Forward STFT of a 1-D waveform into the model's input tensor.

    Args:
        y: 1-D float32 array of samples.

    Returns:
        float32 array of shape (1, FREQ_BINS, TIME_FRAMES, 2) — real/imag last.
    """
    yt = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    spec = torch.stft(yt, N_FFT, HOP_LENGTH, WIN_LENGTH, gtcrn_window(), return_complex=True)
    x = torch.stack([spec.real, spec.imag], dim=-1)   # (FREQ_BINS, TIME_FRAMES, 2)
    return x.unsqueeze(0).numpy().astype(np.float32)   # (1, FREQ_BINS, TIME_FRAMES, 2)


def istft(x, length):
    """Inverse STFT of a model output tensor back into a waveform.

    Args:
        x: float32 array of shape (1, FREQ_BINS, TIME_FRAMES, 2) — model output.
        length: number of samples to trim/pad the reconstruction to.

    Returns:
        1-D float32 array of `length` samples.
    """
    real_imag = torch.from_numpy(np.ascontiguousarray(x[0], dtype=np.float32))  # (F, T, 2)
    spec = torch.complex(real_imag[..., 0], real_imag[..., 1])
    y = torch.istft(spec, N_FFT, HOP_LENGTH, WIN_LENGTH, gtcrn_window(), length=length)
    return y.numpy().astype(np.float32)


def load_wav(path):
    """Load a wav file as float32 mono audio; must already be at SR.

    Returns:
        y: 1-D float32 numpy array of samples.
        fs: the file's sample rate.

    Raises:
        FileNotFoundError: if `path` does not exist.
        ValueError: if the file's sample rate isn't SR or it has no samples.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"input wav not found: {path}")
    y, fs = sf.read(path, dtype='float32', always_2d=True)
    y = y.mean(axis=1).astype(np.float32)   # downmix to mono
    if fs != SR:
        raise ValueError(f"expected sample rate {SR}, got {fs}: {path}")
    if y.size == 0:
        raise ValueError(f"input wav has no samples: {path}")
    return y, fs


def save_wav(path, y, fs):
    """Write float32 mono audio to a 16-bit PCM wav file, clipping to [-1, 1]."""
    y = np.asarray(y, dtype=np.float32)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1.0:
        warnings.warn(f"enhanced audio peak {peak:.3f} exceeds 1.0; clipping to [-1, 1] "
                      f"before 16-bit PCM write ({path})", stacklevel=2)
    sf.write(path, np.clip(y, -1.0, 1.0), fs)


def load_session(model_path):
    """Load an ONNX Runtime CPU session for the given model."""
    session_options = ort.SessionOptions()
    session_options.log_severity_level = 3   # error level only
    return ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'],
                                 sess_options=session_options)


def run_pipeline(sess, in_wav_path, out_wav_path, timings=None):
    """Run the full wav-to-wav GTCRN enhancement pipeline.

    Args:
        sess: an onnxruntime InferenceSession (see load_session).
        in_wav_path: path to the input (noisy) wav file.
        out_wav_path: path to write the enhanced wav file to.
        timings: optional dict; if provided it is populated with wall-clock timing in
            milliseconds under keys pre_ms (load+STFT), infer_ms, post_ms (iSTFT+write), e2e_ms.

    Returns:
        The enhanced waveform as a 1-D float32 numpy array.
    """
    t_start = time.perf_counter()

    y, fs = load_wav(in_wav_path)
    x = stft(y)
    pre_ms = (time.perf_counter() - t_start) * 1e3

    input_name = sess.get_inputs()[0].name
    t = time.perf_counter()
    out = sess.run(None, {input_name: x})[0]
    infer_ms = (time.perf_counter() - t) * 1e3

    t = time.perf_counter()
    enhanced = istft(out, length=len(y))
    save_wav(out_wav_path, enhanced, fs)
    post_ms = (time.perf_counter() - t) * 1e3

    if timings is not None:
        timings.update(pre_ms=pre_ms, infer_ms=infer_ms, post_ms=post_ms,
                       e2e_ms=(time.perf_counter() - t_start) * 1e3)
    return enhanced


def format_table(rows, headers):
    """Format `rows` (list of value lists) with `headers` as a fixed-width text table."""
    widths = [max(len(str(r[i])) for r in ([headers] + rows)) for i in range(len(headers))]

    def fmt_row(r):
        return "  ".join(str(v).ljust(widths[i]) for i, v in enumerate(r))

    sep = "  ".join("-" * w for w in widths)
    return "\n".join([fmt_row(headers), sep] + [fmt_row(r) for r in rows])


def format_benchmark(timings, audio_seconds):
    """Format the per-block timing dict + RTF as a fixed-width text table."""
    rows = [
        ["pre-processing (STFT)", f"{timings['pre_ms']:.2f}"],
        ["model inference", f"{timings['infer_ms']:.2f}"],
        ["post-processing (iSTFT)", f"{timings['post_ms']:.2f}"],
        ["end-to-end", f"{timings['e2e_ms']:.2f}"],
    ]
    table = format_table(rows, ["block", "total (ms)"])
    rtf = (timings["infer_ms"] / 1e3) / audio_seconds if audio_seconds > 0 else float("nan")
    header = f"GTCRN ONNX Runtime (CPU) benchmark ({audio_seconds:.2f}s audio)"
    return f"{header}\n\n{table}\n\nReal-Time Factor (inference / audio) = {rtf:.4f}", rtf


def _self_check():
    """Assert STFT shape, STFT->iSTFT round-trip, and sqrt-Hann COLA self-consistency."""
    n = SR * 2   # 2 s tone
    tone = (0.1 * np.sin(2 * np.pi * 440 * np.arange(n) / SR)).astype(np.float32)

    x = stft(tone)
    n_frames = n // HOP_LENGTH + 1
    assert x.shape == (1, N_FFT // 2 + 1, n_frames, 2), x.shape

    rt = istft(x, length=n)
    assert rt.shape == (n,), rt.shape
    interior = slice(WIN_LENGTH, n - WIN_LENGTH)   # ignore edge frames
    err = np.max(np.abs(rt[interior] - tone[interior]))
    assert err < 1e-4, f"round-trip max err {err}"

    print("gtcrn_infer_audio self-check OK")


def main():
    parser = argparse.ArgumentParser(description="GTCRN speech-enhancement inference (ONNX Runtime, CPU)")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="Path to the input (noisy) wav file")
    parser.add_argument("--output", type=Path, default=None,
                        help="Path to write the enhanced wav (default: enh_onnx.wav beside input)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="Path to the GTCRN ONNX model")
    parser.add_argument("--self-check", action="store_true",
                        help="Run internal self-checks and exit")
    args = parser.parse_args()

    if args.self_check:
        _self_check()
        return

    if not args.input.exists():
        sys.exit(f"Error: input wav not found: {args.input}")
    if not args.model.exists():
        sys.exit(f"Error: model not found: {args.model}")
    if args.output is None:
        args.output = args.input.parent / "enh_onnx.wav"

    print(f"Machine: {machine()}")
    sdk_check.check()
    print(f"Model: {args.model}")
    print("Loading ONNX Runtime session...")
    try:
        sess = load_session(args.model)
    except Exception as e:
        sys.exit(f"Error loading model: {e}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    y, _ = load_wav(args.input)
    audio_seconds = len(y) / SR

    print(f"Running inference on {args.input.name} ({audio_seconds:.2f}s)...")
    timings = {}
    try:
        run_pipeline(sess, str(args.input), str(args.output), timings=timings)
    except Exception as e:
        sys.exit(f"Error during inference: {e}")
    print(f"Wrote enhanced audio to {args.output}")

    table, _rtf = format_benchmark(timings, audio_seconds)
    print()
    print(table)


if __name__ == "__main__":
    main()
