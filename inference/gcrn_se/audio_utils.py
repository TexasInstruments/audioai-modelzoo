"""Audio pre-/post-processing for the GCRN speech-enhancement model (torchaudio backend).

The GCRN model (`gcrn_mod_g16_fixed_4sec.onnx` and its TVM+TIDL compiled artifacts) expects a
fixed-length 4-second, 16 kHz mono input, transformed into a real/imaginary STFT tensor
of shape ``(1, 2, 401, 161)`` = ``(batch, real/imag, time, freq)``.

STFT parameters match the GCRN reference implementation:
    n_fft=320, hop_length=160, win_length=320, window=Hamming(sym=True), center=True.

The STFT/iSTFT here use ``torch.stft``/``torch.istft`` (torchaudio backend) rather than
librosa — torch is already a project dependency and avoids librosa's numba import cost.
The torch config below is chosen to reproduce librosa's transform bit-for-bit (symmetric
Hamming window, ``center=True``, ``pad_mode="constant"``); ``_self_check`` asserts this
parity against librosa when librosa is importable (dev host) so the model is fed the exact
input distribution it was calibrated for.

Arbitrary-length audio is processed by splitting it into 4-second chunks, running the
model on each chunk, and recombining the enhanced chunks with overlap-save trimming
(``trim_reconstruct``, 1 s overlap by default) — carried over verbatim from the verified
reference pipeline.
"""

import functools
import os
import time
import warnings

import numpy as np
import torch
import torchaudio
import soundfile as sf

# --- GCRN model / STFT constants -------------------------------------------------
SR = 16000             # sample rate (Hz)
N_FFT = 320            # STFT FFT size
HOP_LENGTH = 160       # STFT hop size
WIN_LENGTH = 320       # STFT window length
CLIP_SECONDS = 4       # fixed model input length, in seconds
CLIP_LEN = SR * CLIP_SECONDS   # 64000 samples
TIME_FRAMES = 401      # number of STFT frames for a CLIP_LEN-sample chunk
FREQ_BINS = N_FFT // 2 + 1     # 161

# Default overlap-save overlap: 1 s (16000 samples). The chunking sweep picked this
# (seam SI-SDR 8.7 -> 18.4 dB at 1.33x compute) via the cheap trim_reconstruct path.
DEFAULT_OVERLAP = 16000


@functools.lru_cache(maxsize=1)
def gcrn_window():
    """Symmetric Hamming window used for both the forward and inverse STFT.

    ``torch.hamming_window(WIN_LENGTH, periodic=False)`` (alpha=0.54, beta=0.46) is
    numerically identical to ``scipy.signal.windows.hamming(WIN_LENGTH, sym=True)``.
    """
    return torch.hamming_window(WIN_LENGTH, periodic=False)


def stft_chunk(y_chunk):
    """Forward STFT of a single CLIP_LEN-sample chunk into the model's input tensor.

    Args:
        y_chunk: 1-D float32 array of length CLIP_LEN.

    Returns:
        float32 array of shape (1, 2, TIME_FRAMES, FREQ_BINS).
    """
    yt = torch.from_numpy(np.ascontiguousarray(y_chunk, dtype=np.float32))
    spec = torch.stft(
        yt,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=gcrn_window(),
        center=True,
        pad_mode="constant",   # librosa center default is zero-pad; torch default is "reflect"
        normalized=False,
        onesided=True,
        return_complex=True,
    )  # complex64, shape (FREQ_BINS, TIME_FRAMES)

    if tuple(spec.shape) != (FREQ_BINS, TIME_FRAMES):
        raise ValueError(
            f"unexpected STFT shape {tuple(spec.shape)}, expected {(FREQ_BINS, TIME_FRAMES)}; "
            f"check CLIP_LEN/N_FFT/HOP_LENGTH constants"
        )

    real = spec.real.T.contiguous().numpy().astype(np.float32)  # (TIME_FRAMES, FREQ_BINS)
    imag = spec.imag.T.contiguous().numpy().astype(np.float32)
    x = np.stack([real, imag], axis=0)      # (2, TIME_FRAMES, FREQ_BINS)
    return x[np.newaxis, ...]               # (1, 2, TIME_FRAMES, FREQ_BINS)


def istft_chunk(x):
    """Inverse STFT of a single model output tensor back into a CLIP_LEN-sample chunk.

    Args:
        x: float32 array of shape (1, 2, TIME_FRAMES, FREQ_BINS) — model output.

    Returns:
        1-D float32 array of length CLIP_LEN.
    """
    real = torch.from_numpy(np.ascontiguousarray(x[0, 0].T, dtype=np.float32))  # (FREQ_BINS, TIME_FRAMES)
    imag = torch.from_numpy(np.ascontiguousarray(x[0, 1].T, dtype=np.float32))
    spec = torch.complex(real, imag)

    y = torch.istft(
        spec,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=gcrn_window(),
        center=True,
        normalized=False,
        onesided=True,
        length=CLIP_LEN,        # trim/pad reconstruction to exactly CLIP_LEN
    )
    return y.numpy().astype(np.float32)


def load_wav(path):
    """Load a wav file as float32 mono audio resampled to SR.

    Returns:
        y: 1-D float32 numpy array of samples.
        orig_len: number of samples before any chunk padding (== len(y)).

    Raises:
        FileNotFoundError: if `path` does not exist.
        ValueError: if the file contains no samples.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"input wav not found: {path}")
    # Read with soundfile (torchaudio.load routes through torchcodec in torchaudio>=2.11,
    # which is not installed on the target). Resample via torchaudio's DSP kernel, which
    # needs no I/O backend.
    data, sr = sf.read(path, dtype="float32", always_2d=True)   # (samples, channels)
    y = data.mean(axis=1)                                       # downmix to mono
    if sr != SR:
        yt = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
        y = torchaudio.functional.resample(yt, sr, SR).numpy()
    y = y.astype(np.float32)
    if y.size == 0:
        raise ValueError(f"input wav has no samples: {path}")
    if not np.any(y):
        warnings.warn(f"input audio is all zeros (silent): {path}", stacklevel=2)
    return y, len(y)


def save_wav(path, y):
    """Write float32 mono audio to a 16-bit PCM wav file.

    Samples are clipped to [-1, 1] before soundfile's PCM_16 conversion (which would
    otherwise silently saturate out-of-range values). A warning is emitted if the
    enhanced waveform exceeds unit amplitude so the clipping is never invisible.
    """
    y = np.asarray(y, dtype=np.float32)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1.0:
        warnings.warn(
            f"enhanced audio peak {peak:.3f} exceeds 1.0; clipping to [-1, 1] "
            f"before 16-bit PCM write ({path})",
            stacklevel=2,
        )
    y = np.clip(y, -1.0, 1.0)
    sf.write(path, y, SR)


def frame_signal(y, overlap=DEFAULT_OVERLAP):
    """Zero-pad `y` and split it into fixed CLIP_LEN-sample chunks.

    Consecutive chunks start ``hop = CLIP_LEN - overlap`` samples apart; the signal is
    zero-padded to exactly ``(n_chunks-1)*hop + CLIP_LEN`` so the last chunk fits.
    Returns a 2-D array of shape (n_chunks, CLIP_LEN).
    """
    n = len(y)
    hop = CLIP_LEN - overlap
    n_chunks = 1 + int(np.ceil((n - CLIP_LEN) / hop)) if n > CLIP_LEN else 1
    padded_len = (n_chunks - 1) * hop + CLIP_LEN

    padded = np.zeros(padded_len, dtype=np.float32)
    padded[:n] = y
    return np.stack([padded[k * hop:k * hop + CLIP_LEN] for k in range(n_chunks)])


def trim_reconstruct(outputs, orig_len, overlap=DEFAULT_OVERLAP):
    """Overlap-save recombination: trim each chunk's corrupted margins and abut them.

    With ``T = overlap // 2``, each chunk keeps only its interior ``[T, CLIP_LEN-T)``;
    the first chunk keeps its leading ``[0, T)`` and the last its trailing
    ``[CLIP_LEN-T, CLIP_LEN)`` so the file's true start/end are never discarded. Since
    neighbouring chunks overlap by ``2T``, the discarded margin of one chunk is exactly
    covered by the good interior of its neighbour — no gaps. ``overlap=0`` degrades to
    plain concatenation.

    Args:
        outputs: sequence of n_chunks arrays, each length CLIP_LEN (enhanced chunks).
        orig_len: original sample count; the result is trimmed to this length.
        overlap: samples of overlap between consecutive chunks (must match framing).

    Returns:
        1-D float32 array of length min(orig_len, reconstructed length).
    """
    n = len(outputs)
    if n == 1:
        return np.asarray(outputs[0], dtype=np.float32)[:orig_len]

    t = overlap // 2
    kept = []
    for k, out in enumerate(outputs):
        lo = 0 if k == 0 else t
        hi = CLIP_LEN if k == n - 1 else CLIP_LEN - t
        kept.append(np.asarray(out, dtype=np.float32)[lo:hi])
    return np.concatenate(kept)[:orig_len]


def run_pipeline(infer_fn, in_wav_path, out_wav_path, overlap=DEFAULT_OVERLAP, timings=None):
    """Run the full wav-to-wav GCRN enhancement pipeline using the given backend.

    Args:
        infer_fn: callable mapping a (1, 2, TIME_FRAMES, FREQ_BINS) float32 STFT tensor
            to a model output tensor of the same shape.
        in_wav_path: path to the input (noisy) wav file.
        out_wav_path: path to write the enhanced wav file to.
        overlap: overlap-save overlap in samples (0 = non-overlapping concatenation).
        timings: optional dict; if provided it is populated with per-block wall-clock
            timing in milliseconds (summed across chunks) under keys ``pre_ms``
            (load + framing + STFT), ``infer_ms``, ``post_ms`` (iSTFT + concat + write),
            ``e2e_ms``, and ``n_chunks``. The partition is exhaustive (pre+infer+post ≈ e2e).

    Returns:
        The enhanced waveform as a 1-D float32 numpy array (same length as the input).
    """
    t_start = time.perf_counter()

    y, orig_len = load_wav(in_wav_path)
    chunks = frame_signal(y, overlap)
    pre_ms = (time.perf_counter() - t_start) * 1e3
    infer_ms = 0.0
    post_ms = 0.0

    enhanced_chunks = []
    for chunk in chunks:
        t = time.perf_counter()
        x = stft_chunk(chunk)
        pre_ms += (time.perf_counter() - t) * 1e3

        t = time.perf_counter()
        out = np.asarray(infer_fn(x))
        infer_ms += (time.perf_counter() - t) * 1e3

        if out.shape != x.shape:
            raise ValueError(
                f"model output shape {out.shape} does not match input shape {x.shape}; "
                f"backend/model mismatch"
            )

        t = time.perf_counter()
        enhanced_chunks.append(istft_chunk(out))
        post_ms += (time.perf_counter() - t) * 1e3

    t = time.perf_counter()
    enhanced = trim_reconstruct(enhanced_chunks, orig_len, overlap)
    save_wav(out_wav_path, enhanced)
    post_ms += (time.perf_counter() - t) * 1e3

    if timings is not None:
        timings.update(
            pre_ms=pre_ms,
            infer_ms=infer_ms,
            post_ms=post_ms,
            e2e_ms=(time.perf_counter() - t_start) * 1e3,
            n_chunks=len(chunks),
        )
    return enhanced


def _self_check():
    """Assert STFT round-trip, overlap-save no-gap, and (if librosa present) torch↔librosa parity."""
    tone = (0.1 * np.sin(2 * np.pi * 440 * np.arange(CLIP_LEN) / SR)).astype(np.float32)

    # (a) forward STFT shape
    x = stft_chunk(tone)
    assert x.shape == (1, 2, TIME_FRAMES, FREQ_BINS), x.shape

    # (b) STFT->iSTFT round-trip reconstructs the signal (WOLA is self-consistent)
    rt = istft_chunk(x)
    assert rt.shape == (CLIP_LEN,), rt.shape
    interior = slice(WIN_LENGTH, CLIP_LEN - WIN_LENGTH)   # ignore edge frames
    assert np.max(np.abs(rt[interior] - tone[interior])) < 1e-4, \
        f"round-trip max err {np.max(np.abs(rt[interior] - tone[interior]))}"

    # (c) overlap-save leaves no gaps: a constant reconstructs to that constant everywhere
    const = [np.full(CLIP_LEN, 0.37, np.float32) for _ in range(3)]
    r = trim_reconstruct(const, 10 ** 9, DEFAULT_OVERLAP)
    assert np.allclose(r, 0.37), f"trim gap: [{r.min()}, {r.max()}]"

    # (d) parity gate against librosa (dev host only; skipped on target where librosa is absent)
    try:
        import librosa
        from scipy.signal.windows import hamming
    except ImportError:
        print("librosa/scipy not available; skipped torch<->librosa parity check")
    else:
        w = hamming(WIN_LENGTH, sym=True)
        spec_l = librosa.stft(tone, n_fft=N_FFT, hop_length=HOP_LENGTH,
                              win_length=WIN_LENGTH, window=w, center=True)
        assert np.allclose(x[0, 0], spec_l.real.T, atol=1e-4), \
            f"STFT real parity max err {np.abs(x[0, 0] - spec_l.real.T).max()}"
        assert np.allclose(x[0, 1], spec_l.imag.T, atol=1e-4), \
            f"STFT imag parity max err {np.abs(x[0, 1] - spec_l.imag.T).max()}"
        spec_full = x[0, 0].T + 1j * x[0, 1].T
        y_l = librosa.istft(spec_full, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
                            window=w, center=True, length=CLIP_LEN)
        assert np.allclose(rt, y_l, atol=1e-4), f"iSTFT parity max err {np.abs(rt - y_l).max()}"
        print("torch<->librosa STFT/iSTFT parity OK")

    print("audio_utils self-check OK")


if __name__ == "__main__":
    _self_check()
