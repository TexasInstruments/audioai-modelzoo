#!/usr/bin/env python3
"""
VGGish11 Audio Classification Inference Script (TVM + TIDL)

End-to-end audio classification pipeline for VGGish11 (UrbanSound8K) on TI devices,
using the TVM ``graph_executor`` runtime backed by the TIDL-offloaded compiled
artifacts. The whole model is a single TIDL subgraph, so TVM drives it on the ARM CPU
while the C7x offload happens transparently inside the loaded shared object.

Usage:
    python3 vggish_infer_audio.py --audio-file sample_wav/139951-9-0-9.wav

On the AM62D EVM (aarch64) no special environment is needed. For x86 host emulation the
TVM x86 TIDL tools must be on LD_LIBRARY_PATH *before* Python starts (the TVM runtime
dlopen's them at module-load time):

    export LD_LIBRARY_PATH=$(python3 -c 'import os,tvm;print(os.path.dirname(tvm.__file__))')/3rdparty/x86_tidl_tools/AM62D:$LD_LIBRARY_PATH
"""

import argparse
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import sdk_check  # noqa: E402  (inference/sdk_check.py)

from audio_processing import preprocess_audio_waveform, log_mel_spectrogram


def load_version_config():
    """Load and parse TIDL_VER from VERSION file."""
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
SOC = os.environ.get("SOC", "am62d")   # VGGish11 on TVM is AM62D-only; default rather than hard-fail

# edgeai-tidlrunner artifact directory name (under model_artifacts/<TIDL_VER>/<SOC>/).
DEFAULT_ARTIFACT_NAME = "ac-0101_tvmrt_audio_classification_urbansound8k_vggish11_onnx"

WORK_DIR = Path(__file__).parent.parent.parent.resolve()
DEFAULT_ARTIFACTS = WORK_DIR / 'model_artifacts' / TIDL_VER / SOC / DEFAULT_ARTIFACT_NAME / 'artifacts'

# Audio processing configuration for VGGish
AUDIO_CONFIG_DEFAULT = {
    'dataset': {
        'sample_rate': 16000,
        'duration': 4.0,
        'n_fft': 1024,
        'hop_length': 512,
        'n_mels': 64
    }
}

# UrbanSound8K class label mapping (10 classes)
CLASS_LABELS = {
    "0": "Air conditioner",
    "1": "Car horn",
    "2": "Children playing",
    "3": "Dog bark",
    "4": "Drilling",
    "5": "Engine idling",
    "6": "Gun shot",
    "7": "Jackhammer",
    "8": "Siren",
    "9": "Street music"
}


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

    suf = ".evm" if platform.machine() == "aarch64" else ".pc"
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
    if platform.machine() == "aarch64":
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
    """Build an infer_fn(x) -> logits closure bound to the given TVM graph_executor session.

    The graph has two outputs (logits [1,10] and a 512-d embedding); only the logits
    (output 0) are used for classification.
    """
    def infer_fn(x):
        sess.set_input(0, x.astype(np.float32))
        sess.run()
        return sess.get_output(0).asnumpy()
    return infer_fn


def preprocess_audio_to_features(audio_path, config):
    """Process audio file to extract features suitable for model input.

    Returns:
        tuple: (mel_spectrogram_features, audio_duration)
    """
    import soundfile as sf

    print(f"\nProcessing audio file: {audio_path}")

    # Get original audio duration before preprocessing
    audio_info = sf.info(audio_path)
    original_duration = audio_info.duration

    # Preprocess audio waveform and extract log mel spectrogram features
    start_time = time.time()
    waveform = preprocess_audio_waveform(
        audio_path,
        sample_rate=config['dataset']['sample_rate'],
        duration=config['dataset']['duration']
    )
    mel_spec = log_mel_spectrogram(waveform, config)
    preprocessing_time_ms = (time.time() - start_time) * 1000

    print(f"  Waveform shape: {waveform.shape}")
    print(f"  Log mel spectrogram shape: {mel_spec.shape}")
    print(f"  Total preprocessing time: {preprocessing_time_ms:.2f} ms")

    return mel_spec.cpu().numpy(), original_duration


def format_class_name(idx):
    """Format class index with name from built-in class labels."""
    str_idx = str(idx)
    class_name = CLASS_LABELS.get(str_idx)
    return f"Class {idx} ({class_name})" if class_name else f"Class {idx}"


def generate_prediction_report(logits, sorted_indices):
    """Generate and display prediction report.

    Scores are the raw model logits. softmax is monotonic (same denominator for every
    class, exp() increasing), so it cannot reorder classes — rank on the logits directly.
    """
    top_indices = sorted_indices[:5]
    prediction_results = {"top_predictions": [], "all_predictions": []}

    print("\nTop predictions (raw logits):")
    for i, idx in enumerate(top_indices):
        score = logits[idx]
        class_info = format_class_name(idx)

        print(f"  {i+1}. {class_info}: {score:.6f}")
        prediction_results["top_predictions"].append({
            "rank": i+1, "class_index": int(idx),
            "class_name": CLASS_LABELS.get(str(idx), "Unknown"),
            "score": float(score)
        })

    # Store all predictions in the dictionary
    for i, idx in enumerate(sorted_indices):
        prediction_results["all_predictions"].append({
            "rank": i+1, "class_index": int(idx),
            "class_name": CLASS_LABELS.get(str(idx), "Unknown"),
            "score": float(logits[idx])
        })

    return prediction_results


def generate_summary_report(prediction_results, benchmark_results, audio_duration,
                           artifact_name=None, audio_filename=None):
    """Generate standardized summary report for both CLI and notebook."""
    separator = "=" * 70
    print(f"\n{separator}")
    print("VGGISH11 INFERENCE SUMMARY")
    print(separator)

    if audio_filename:
        print(f"\nAudio File: {audio_filename}")
    if artifact_name:
        print(f"Artifacts: {artifact_name}")
    print(f"Audio Duration: {audio_duration:.2f} seconds")

    # Top prediction
    if prediction_results and len(prediction_results['top_predictions']) > 0:
        top_pred = prediction_results['top_predictions'][0]
        print(f"Top Class: {top_pred['class_name']} (Class {top_pred['class_index']}) - Score: {top_pred['score']:.6f}")

    # Performance metrics
    inference_time_ms = benchmark_results['inference_time_ms']
    rtf = inference_time_ms / 1000 / audio_duration

    print("\nPerformance:")
    print(f"  Inference: {inference_time_ms:.2f} ms")
    print(f"  Throughput: RTF = {rtf:.4f} ({inference_time_ms/1000:.3f}s / {audio_duration:.2f}s)")
    print(f"{separator}")


def run_inference(infer_fn, features):
    """Run VGGish11 inference on the extracted log-mel features.

    Args:
        infer_fn: callable(x[1,1,64,126] float32) -> logits[1,10], from make_infer_fn.
        features: log-mel spectrogram of shape [1, 64, 126].

    Returns:
        tuple: (logits, prediction_results, benchmark_results)
    """
    # Model input is NCHW [1, 1, 64, 126]; preprocessing yields [1, 64, 126] -> add channel dim.
    x = np.expand_dims(features, axis=1) if features.ndim == 3 else features

    start_time = time.time()
    out = infer_fn(x)
    inference_time_ms = (time.time() - start_time) * 1000
    print(f"Inference time: {inference_time_ms:.2f} ms, Output shape: {out.shape}")

    logits = out[0] if out.ndim == 2 else out
    sorted_indices = np.argsort(logits)[::-1]

    prediction_results = generate_prediction_report(logits, sorted_indices)
    benchmark_results = {"inference_time_ms": float(inference_time_ms)}

    return logits, prediction_results, benchmark_results


def main():
    """Main entry point for VGGish11 audio inference pipeline."""
    parser = argparse.ArgumentParser(description='VGGish11 Inference Pipeline (TVM + TIDL)')
    parser.add_argument('--audio-file', type=str, default='sample_wav/139951-9-0-9.wav', help='Path to input WAV audio file')
    parser.add_argument('--artifacts', type=Path, default=DEFAULT_ARTIFACTS, help='Directory of TVM/TIDL deploy_* artifacts')
    args = parser.parse_args()

    # Validate audio file exists
    audio_path = Path(args.audio_file)
    if not audio_path.exists():
        sys.exit(f"Error: Audio file '{args.audio_file}' not found")

    config = AUDIO_CONFIG_DEFAULT

    # Process audio to extract features
    features, audio_duration = preprocess_audio_to_features(args.audio_file, config)

    separator = "=" * 70
    print(f"\n{separator}")
    print(f"Machine: {platform.machine()}  SOC: {SOC}  TIDL_VER: {TIDL_VER}")
    sdk_check.check()
    print(f"Artifacts folder: {args.artifacts}")
    print("Loading TVM + TIDL session...")
    print(separator)

    try:
        sess = load_session(args.artifacts)
        infer_fn = make_infer_fn(sess)

        logits, prediction_results, benchmark_results = run_inference(infer_fn, features)

        generate_summary_report(
            prediction_results,
            benchmark_results,
            audio_duration,
            artifact_name=Path(args.artifacts).parent.name,
            audio_filename=os.path.basename(args.audio_file)
        )
    except Exception as e:
        sys.exit(f"Error during inference: {e}")

    print("\nVGGish audio inference completed successfully")


if __name__ == "__main__":
    main()
