#!/usr/bin/env python3
"""
YAMNet Audio Classification Inference Script (TVM + TIDL)

End-to-end audio classification pipeline for YAMNet on TI devices, using the TVM
``graph_executor`` runtime backed by the TIDL-offloaded compiled artifacts. The whole
model is a single TIDL subgraph, so TVM drives it on the ARM CPU while the C7x offload
happens transparently inside the loaded shared object.

Usage:
    python3 yamnet_infer_audio.py --audio-file samples/miaow_16k.wav
    python3 yamnet_infer_audio.py --audio-file samples/speech_whistling2.wav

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
import yaml

from yamnet_audio_processing import preprocess_audio_to_patches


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
SOC = os.environ.get("SOC", "am62d")   # YAMNet on TVM is AM62D-only; default rather than hard-fail

# edgeai-tidlrunner artifact directory name (under model_artifacts/<TIDL_VER>/<SOC>/).
DEFAULT_ARTIFACT_NAME = "ac-0201_tvmrt_audio_classification_urbansound8k_yamnet_onnx"

WORK_DIR = Path(__file__).parent.parent.parent.resolve()
DEFAULT_ARTIFACTS = WORK_DIR / 'model_artifacts' / TIDL_VER / SOC / DEFAULT_ARTIFACT_NAME / 'artifacts'


def load_class_labels(yaml_path):
    """
    Load YAMNet class labels from YAML file.

    Returns:
        List of class names (521 AudioSet classes)
    """
    if not os.path.exists(yaml_path):
        print(f"Warning: Class labels file not found: {yaml_path}")
        return [f"Class_{i}" for i in range(521)]

    with open(yaml_path, 'r') as f:
        class_metadata = yaml.safe_load(f)

    class_names = [entry['name'] for entry in class_metadata]
    return class_names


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
    """Build an infer_fn(x) -> y closure bound to the given TVM graph_executor session."""
    def infer_fn(x):
        sess.set_input(0, x.astype(np.float32))
        sess.run()
        return sess.get_output(0).asnumpy()
    return infer_fn


def aggregate_predictions(predictions, class_names, top_k=10):
    """Aggregate predictions across all patches (time frames).

    Args:
        predictions: numpy array of shape [num_patches, num_classes]
        class_names: List of class names
        top_k: Number of top predictions to return

    Returns:
        dict: Dictionary with top predictions and statistics
    """
    # Average raw logits across all patches. softmax is monotonic (same denominator
    # for every class, exp() increasing), so it cannot reorder classes — rank on the
    # logits directly. Reported 'score' is therefore the mean logit, not a probability.
    mean_scores = np.mean(predictions, axis=0)

    # Get top-k predictions
    top_indices = np.argsort(mean_scores)[::-1][:top_k]

    results = {
        'top_predictions': [],
        'num_patches': predictions.shape[0],
        'num_classes': predictions.shape[1]
    }

    for rank, idx in enumerate(top_indices, 1):
        results['top_predictions'].append({
            'rank': rank,
            'class_index': int(idx),
            'class_name': class_names[idx] if idx < len(class_names) else f"Class_{idx}",
            'score': float(mean_scores[idx])
        })

    return results


def generate_prediction_report(predictions, class_names):
    """Generate and display prediction report."""
    results = aggregate_predictions(predictions, class_names)

    print(f"\nAggregated predictions across {results['num_patches']} patches:")
    print(f"{'Rank':<6} {'Score':<10} {'Class'}")
    print("-" * 70)

    for pred in results['top_predictions']:
        print(f"{pred['rank']:<6} {pred['score']:<10.6f} {pred['class_name']}")

    return results


def run_inference(infer_fn, patches, class_names):
    """Run YAMNet inference on preprocessed patches.

    Args:
        infer_fn: callable(x[1,1,96,64] float32) -> logits[1,521], from make_infer_fn.

    Returns:
        tuple: (predictions, inference_time_ms) where predictions is numpy array
               of shape [num_patches, 521] and inference_time_ms is total time in ms
    """
    print("\nModel input shape: [1, 1, 96, 64]  output shape: [1, 521]")
    print(f"Number of patches to process: {patches.shape[0]}")

    # Run inference on all patches
    all_predictions = []
    total_inference_time_ms = 0

    for i in range(patches.shape[0]):
        single_patch = patches[i:i+1]  # Keep batch dimension of 1

        # Run inference
        start_time = time.time()
        out = infer_fn(single_patch.astype(np.float32))
        inference_time_ms = (time.time() - start_time) * 1000
        total_inference_time_ms += inference_time_ms

        all_predictions.append(out)

        print(f"  Processed patch {i+1}/{patches.shape[0]} ({inference_time_ms:.2f} ms)")

        # Print top 3 predictions for this patch
        patch_scores = out[0]  # Shape: (521,)
        top_indices = np.argsort(patch_scores)[::-1][:10]
        print(f"    Top predictions for patch {i+1}:")
        for rank, idx in enumerate(top_indices[:3], 1):
            class_name = class_names[idx] if idx < len(class_names) else f"Class_{idx}"
            print(f"      {rank}. {class_name}: {patch_scores[idx]:.6f}")

    # Concatenate all predictions
    predictions = np.concatenate(all_predictions, axis=0)

    print(f"\nTotal inference time: {total_inference_time_ms:.2f} ms")
    print(f"Average time per patch: {total_inference_time_ms/patches.shape[0]:.2f} ms")
    print(f"Predictions shape: {predictions.shape}")

    return predictions, total_inference_time_ms


def generate_summary_report(prediction_results, benchmark_results, duration,
                           preprocessing_time_ms, artifact_name=None,
                           audio_filename=None, top_k=10):
    """Generate standardized summary report for both CLI and notebook."""
    separator = "=" * 70
    print(separator)
    print("YAMNET INFERENCE SUMMARY")
    print(separator)

    if audio_filename:
        print(f"\nAudio File: {audio_filename}")
    if artifact_name:
        print(f"Artifacts: {artifact_name}")
    print(f"Audio Duration: {duration:.2f} seconds")
    print(f"Number of Patches: {prediction_results['num_patches']}")

    print(f"\n{separator}")
    print(f"TOP {top_k} PREDICTIONS (averaged across all patches):")
    print(f"{separator}")
    print(f"{'Rank':<6} {'Score':<10} {'Class'}")
    print("-" * 70)

    for pred in prediction_results['top_predictions'][:top_k]:
        print(f"{pred['rank']:<6} {pred['score']:<10.6f} {pred['class_name']}")

    inference_time_ms = benchmark_results['inference_time_ms']

    print(f"\n{separator}")
    print("PERFORMANCE METRICS:")
    print(f"{separator}")
    print(f"Preprocessing: {preprocessing_time_ms:.2f} ms")
    print(f"Inference Time (all patches): {inference_time_ms:.2f} ms total | {prediction_results['num_patches']} patches")
    print(f"Inference Time (per patch): {benchmark_results['avg_inference_time_ms']:.2f} ms avg")
    print(f"RTF = {inference_time_ms/1000/duration:.4f} ({inference_time_ms/1000:.3f}s / {duration:.2f}s)")
    print(f"{separator}")


def generate_detailed_report(args, patches, predictions, prediction_results,
                            benchmark_results, total_start_time, duration):
    """Generate detailed performance report."""
    total_pipeline_time = time.time() - total_start_time
    inference_time_ms = benchmark_results['inference_time_ms']

    if total_pipeline_time > 0:
        inference_ratio = (inference_time_ms / 1000) / total_pipeline_time * 100
    else:
        inference_ratio = 0

    preprocessing_ratio = 100 - inference_ratio
    rtf = inference_time_ms / 1000 / duration

    separator = "=" * 70
    print(f"\n{separator}")
    print("DETAILED PERFORMANCE REPORT")
    print(separator)
    print(f"Artifacts: {Path(args.artifacts).parent.name}")
    print(f"Audio file: {os.path.basename(args.audio_file)}")
    print(f"Patches shape: {patches.shape}")
    print(f"Predictions shape: {predictions.shape}")

    total_pipeline_time_ms = total_pipeline_time * 1000
    preprocessing_time_ms = total_pipeline_time_ms - inference_time_ms

    print("\nPipeline Time Breakdown:")
    print(f"  Audio duration: {duration:.2f} seconds")
    print(f"  Total pipeline time: {total_pipeline_time_ms:.2f} ms (100%)")
    print(f"  Preprocessing time: {preprocessing_time_ms:.2f} ms ({preprocessing_ratio:.1f}%)")
    print(f"  Inference time: {inference_time_ms:.2f} ms ({inference_ratio:.1f}%)")
    print(f"  Average inference per patch: {inference_time_ms/patches.shape[0]:.2f} ms")
    print(f"  Real-time factor (RTF): {rtf:.4f}")

    print("\nTop Recognized Classes:")
    for i, pred in enumerate(prediction_results['top_predictions'][:5]):
        print(f"  {i+1}. {pred['class_name']} (Class {pred['class_index']}): {pred['score']:.6f}")

    print(separator)


def main():
    """Main entry point for YAMNet audio inference pipeline."""
    parser = argparse.ArgumentParser(description='YAMNet Inference Pipeline (TVM + TIDL)')
    parser.add_argument('--audio-file', type=str, default='samples/miaow_16k.wav', help='Path to input WAV audio file (default: samples/miaow_16k.wav)')
    parser.add_argument('--artifacts', type=Path, default=DEFAULT_ARTIFACTS, help='Directory of TVM/TIDL deploy_* artifacts')
    args = parser.parse_args()

    class_labels_path = Path(__file__).parent / 'yamnet_class_map.yml'

    # Validate audio file exists
    audio_path = Path(args.audio_file)
    if not audio_path.exists():
        sys.exit(f"Error: Audio file '{args.audio_file}' not found")

    # Load class labels
    print(f"Loading YAMNet class labels from: {class_labels_path}")
    class_names = load_class_labels(str(class_labels_path))
    print(f"Loaded {len(class_names)} class labels")

    # Process audio to extract patches
    separator = "=" * 70
    print(f"\n{separator}")
    print(f"Processing audio file: {args.audio_file}")
    print(separator)

    total_start_time = time.time()
    preprocess_start_time = time.time()
    patches, spectrogram, sr, duration = preprocess_audio_to_patches(args.audio_file)
    preprocessing_time_ms = (time.time() - preprocess_start_time) * 1000

    print("\nAudio preprocessing completed:")
    print(f"  Duration: {duration:.2f}s")
    print(f"  Sample rate: {sr} Hz")
    print(f"  Patches shape: {patches.shape}")
    print(f"  Spectrogram shape: {spectrogram.shape}")
    print(f"  Preprocessing time: {preprocessing_time_ms:.2f} ms")

    print(f"\n{separator}")
    print(f"Machine: {platform.machine()}  SOC: {SOC}  TIDL_VER: {TIDL_VER}")
    sdk_check.check()
    print(f"Artifacts folder: {args.artifacts}")
    print("Loading TVM + TIDL session...")
    print(separator)

    try:
        sess = load_session(args.artifacts)
        infer_fn = make_infer_fn(sess)

        # Run inference
        predictions, inference_time_ms = run_inference(infer_fn, patches, class_names)

        # Generate reports
        prediction_results = generate_prediction_report(predictions, class_names)
        benchmark_results = {
            "inference_time_ms": float(inference_time_ms),
            "avg_inference_time_ms": float(inference_time_ms / patches.shape[0]),
        }

        # Generate standard summary report
        generate_summary_report(
            prediction_results,
            benchmark_results,
            duration,
            preprocessing_time_ms,
            artifact_name=Path(args.artifacts).parent.name,
            audio_filename=os.path.basename(args.audio_file)
        )

    except Exception as e:
        sys.exit(f"Error during inference: {e}")

    print("\nYAMNet audio inference completed successfully")


if __name__ == "__main__":
    main()
