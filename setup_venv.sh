#!/bin/bash
#
# One-time native (no-Docker) venv setup for AudioAI ModelZoo on AM62D EVM.
#
# Creates ~/venv/modelzoo (override with VENV_DIR) with --system-site-packages so the TIDL-enabled
# tvm runtime from the Yocto rootfs (/usr/lib/python3.14/site-packages) is accessible,
# while standard deps (torch, torchaudio, onnxruntime, etc.) are pip-installed directly
# into the venv. The pip-installed (upstream) onnxruntime shadows the rootfs
# onnxruntime-tidl (see requirements.txt).
#
# Usage (on the EVM, from the repo root):
#   ./setup_venv.sh
#
# Run via evm-run.sh so the EVM proxy is sourced (needed for PyPI / PyTorch index):
#   evm-run.sh "cd ~/tidl/audioai-modelzoo && ./setup_venv.sh"
#
set -e

SCRIPT_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
REPO_DIR="$SCRIPT_DIR"
source "${REPO_DIR}/VERSION"

VENV_DIR="${VENV_DIR:-${HOME}/venv/modelzoo}"
SYS_PY=/usr/bin/python3

echo "=== AudioAI ModelZoo: native venv setup ==="
echo "Repo:  $REPO_DIR"
echo "Venv:  $VENV_DIR"
echo ""

# --------------------------------------------------------------------------
# 1. Sanity: the TIDL-enabled tvm runtime must already exist in the system site-packages.
#    This script is intended to run on the AM62D EVM with the Processor SDK rootfs.
# --------------------------------------------------------------------------
SYS_SP="$(${SYS_PY} -c "
import site, os
matches = [p for p in site.getsitepackages() if os.path.isdir(os.path.join(p, 'tvm'))]
if matches:
    print(matches[0])
" 2>/dev/null)"

if [ -z "$SYS_SP" ]; then
    echo "ERROR: system tvm not found in any site-packages directory." >&2
    echo "       This script must run on the AM62D EVM with the Processor SDK rootfs." >&2
    echo "       (Expected: /usr/lib/python3.14/site-packages/tvm)" >&2
    exit 1
fi
echo "System site-packages with TIDL tvm runtime: $SYS_SP"

# --------------------------------------------------------------------------
# 1b. Compatibility: target Processor SDK / TVM runtime vs SDK_VER / TVM_VER in VERSION.
#     Mismatches are reported as WARNINGs only (setup continues).
# --------------------------------------------------------------------------
echo ""
echo "--- Checking target compatibility (VERSION: SDK_VER=${SDK_VER:-unset} TVM_VER=${TVM_VER:-unset}) ---"
SDK_CHECK_OUT="$(${SYS_PY} "${REPO_DIR}/inference/sdk_check.py")"
echo "$SDK_CHECK_OUT"
if grep -q '^WARNING' <<< "$SDK_CHECK_OUT"; then
    SDK_CHECK_WARN=1
fi

# --------------------------------------------------------------------------
# 2. Create venv with --system-site-packages so the rootfs tvm runtime is visible.
# --------------------------------------------------------------------------
echo ""
echo "--- Creating venv ---"
${SYS_PY} -m venv --system-site-packages "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip --quiet

# --------------------------------------------------------------------------
# 3. Install standard deps from requirements.txt (torch, torchaudio,
#    soundfile, matplotlib, notebook, jupyterlab, numpy, onnxruntime).
#    tvm is intentionally absent — it comes from the system rootfs.
# --------------------------------------------------------------------------
echo ""
echo "--- Installing dependencies (this may take several minutes) ---"
pip install -r "${SCRIPT_DIR}/requirements.txt"

# --------------------------------------------------------------------------
# 4. Verify installation
# --------------------------------------------------------------------------
echo ""
echo "--- Verifying installation ---"

python -c "
import numpy, torch, torchaudio, soundfile, matplotlib, jupyterlab
print('  numpy          ', numpy.__version__)
print('  torch          ', torch.__version__)
print('  torchaudio     ', torchaudio.__version__)
print('  soundfile      ', soundfile.__version__)
print('  jupyterlab     OK')
"

python -c "
import tvm
print('  tvm            ', tvm.__version__)
"

python -c "
import onnxruntime as ort
print('  onnxruntime    ', ort.__version__, ort.__file__)
assert '${VENV_DIR}' in ort.__file__, \
    'onnxruntime is not the venv-installed (upstream) build! Check that it shadows the rootfs onnxruntime-tidl.'
assert 'CPUExecutionProvider' in ort.get_available_providers()
print('  onnxruntime is the venv (upstream) build: OK')
"

python -c "import tflite_runtime; print('  tflite_runtime OK')" 2>/dev/null \
    || echo "  tflite_runtime not found (not required for current demos)"

# --------------------------------------------------------------------------
# 5. Hint about model artifacts if not yet downloaded.
#    All demos load from model_artifacts/: gcrn/vggish/yamnet the compiled TIDL artifacts,
#    gtcrn (CPU-only) the ONNX model in its artifact model/ dir. Path: model_artifacts/${TIDL_VER}/${SOC} (TIDL_VER comes from VERSION,
#    sourced above; SOC defaults to DEFAULT_SOC from VERSION, same default the launcher uses).
# --------------------------------------------------------------------------
SOC_CHK="${SOC:-$DEFAULT_SOC}"
ARTIFACTS_DIR="${REPO_DIR}/model_artifacts/${TIDL_VER}/${SOC_CHK}"

if [ ! -d "$ARTIFACTS_DIR" ] || [ -z "$(ls -A "$ARTIFACTS_DIR" 2>/dev/null)" ]; then
    echo ""
    echo "NOTE: $ARTIFACTS_DIR is empty. The gcrn/gtcrn/vggish/yamnet demos need the"
    echo "      downloaded model artifacts. Download them with:"
    echo "  cd ${REPO_DIR} && ./download_models.sh -y"
fi

if [ -n "${SDK_CHECK_WARN}" ]; then
    echo ""
    echo "WARNING: target does not match VERSION (SDK_VER=${SDK_VER} TVM_VER=${TVM_VER});"
    echo "         see the compatibility check above. Demos may fail or give different results."
fi

echo ""
echo "=== Setup complete ==="
echo "Activate the venv with:"
echo "  source ${VENV_DIR}/bin/activate"
echo ""
echo "Start Jupyter Lab with:"
echo "  ./jupyter_lab_venv.sh"
