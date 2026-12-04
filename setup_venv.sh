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
# Set UPGRADE_PIP=1 to upgrade pip before installing dependencies.
# Set SETUP_VENV_NO_COMPILE=0 to compile Python bytecode during installation.
# Set SETUP_VENV_VERIFY=1 to run post-install import checks.
# If your network requires a proxy, configure it in the shell that runs setup.
#
set -e

SCRIPT_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
REPO_DIR="$SCRIPT_DIR"
source "${REPO_DIR}/VERSION"

VENV_DIR="${VENV_DIR:-${HOME}/venv/modelzoo}"
SYS_PY=/usr/bin/python3

start_stage() {
    stage="$1"
    stage_start=$SECONDS
    printf '\n--- %s ---\n' "$stage"
}

finish_stage() {
    printf '%s finished in %ds\n' "$stage" "$((SECONDS - stage_start))"
}

check_package_indexes() {
    case "${PIP_NO_INDEX,,}" in
        1|y|yes|t|true|on)
            echo "Skipping public index checks because PIP_NO_INDEX is set."
            return
            ;;
    esac

    local index unreachable=0 ca_bundle="${PIP_CERT:-${REQUESTS_CA_BUNDLE:-}}"
    local curl_args=(--disable --fail --silent --location --connect-timeout 3 --max-time 6 --output /dev/null)
    if [[ -n "${https_proxy:-${HTTPS_PROXY:-${all_proxy:-${ALL_PROXY:-}}}}" ]]; then
        echo "HTTPS proxy environment is set."
    else
        echo "No HTTPS proxy environment is set."
    fi

    if ! command -v curl >/dev/null; then
        echo "Index check skipped because curl is unavailable. pip will check access during installation."
        return
    fi
    if [[ -n "$ca_bundle" ]]; then
        curl_args+=(--cacert "$ca_bundle")
    fi

    for index in https://pypi.org/simple/pip/ https://download.pytorch.org/whl/cpu/torch/; do
        if curl "${curl_args[@]}" "$index"; then
            printf '  Reachable  %s\n' "$index"
        else
            printf '  Unreachable  %s\n' "$index"
            unreachable=1
        fi
    done

    if (( unreachable )); then
        cat >&2 <<'EOF'
WARNING: One or more public package indexes are unreachable from this shell.
Setup will continue so pip can use any installed packages, caches, or configured sources.
If your network requires a corporate proxy, check the device's DNS and connectivity,
then configure HTTPS_PROXY and HTTP_PROXY in the shell running setup using your
organization's proxy settings. If the proxy inspects HTTPS, configure pip to trust
your organization's CA certificate using PIP_CERT or the system trust store.
EOF
    fi
}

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
start_stage "Checking target compatibility (VERSION: SDK_VER=${SDK_VER:-unset} TVM_VER=${TVM_VER:-unset})"
SDK_CHECK_OUT="$(${SYS_PY} "${REPO_DIR}/inference/sdk_check.py")"
echo "$SDK_CHECK_OUT"
if grep -q '^WARNING' <<< "$SDK_CHECK_OUT"; then
    SDK_CHECK_WARN=1
fi
finish_stage

start_stage "Checking package index access"
check_package_indexes
finish_stage

# --------------------------------------------------------------------------
# 2. Create venv with --system-site-packages so the rootfs tvm runtime is visible.
# --------------------------------------------------------------------------
VENV_PY="${VENV_DIR}/bin/python"
if [[ "$VENV_PY" -ef "$SYS_PY" && -x "${VENV_DIR}/bin/pip" ]] &&
    grep -qx 'include-system-site-packages = true' "${VENV_DIR}/pyvenv.cfg" 2>/dev/null &&
    "$VENV_PY" -c '
from importlib.util import find_spec
from pathlib import Path
import sys

pip = find_spec("pip")
if pip is None or not pip.origin:
    sys.exit(1)
sys.exit(not Path(pip.origin).resolve().is_relative_to(Path(sys.prefix).resolve()))
'; then
    echo "Reusing the existing venv at $VENV_DIR."
else
    start_stage "Creating venv and bootstrapping pip (this may take a minute)"
    "$SYS_PY" -m venv --system-site-packages "$VENV_DIR"
    finish_stage
fi

if [[ "${UPGRADE_PIP:-0}" == 1 ]]; then
    start_stage "Upgrading pip"
    "$VENV_PY" -m pip install --upgrade pip
    finish_stage
else
    echo "Using the venv's pip. Set UPGRADE_PIP=1 to request an upgrade."
fi

# --------------------------------------------------------------------------
# 3. Install standard deps from requirements.txt (torch, torchaudio,
#    soundfile, matplotlib, notebook, jupyterlab, numpy, onnxruntime).
#    tvm is intentionally absent — it comes from the system rootfs.
# --------------------------------------------------------------------------
start_stage "Resolving, downloading, and installing dependencies (this may take several minutes)"
if [[ "${SETUP_VENV_NO_COMPILE:-1}" == 1 ]]; then
    echo "Skipping install-time Python bytecode compilation."
    pip_compile_flag=--no-compile
else
    pip_compile_flag=--compile
fi
"$VENV_PY" -m pip install "$pip_compile_flag" -r "${SCRIPT_DIR}/requirements.txt"
finish_stage

# --------------------------------------------------------------------------
# 4. Verify installation
# --------------------------------------------------------------------------
if [[ "${SETUP_VENV_VERIFY:-0}" == 1 ]]; then
    start_stage "Verifying installation (first imports may take a minute)"

    "$VENV_PY" -u -c "
import numpy
print('  numpy          ', numpy.__version__)
import torch
print('  torch          ', torch.__version__)
import torchaudio
print('  torchaudio     ', torchaudio.__version__)
import soundfile
print('  soundfile      ', soundfile.__version__)
import matplotlib, jupyterlab
print('  jupyterlab     OK')
"

    "$VENV_PY" -c "
import tvm
print('  tvm            ', tvm.__version__)
"

    "$VENV_PY" -c "
from pathlib import Path
import sys
import onnxruntime as ort
print('  onnxruntime    ', ort.__version__, ort.__file__)
assert Path(ort.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), \
    'onnxruntime is not the venv-installed (upstream) build! Check that it shadows the rootfs onnxruntime-tidl.'
assert 'CPUExecutionProvider' in ort.get_available_providers()
print('  onnxruntime is the venv (upstream) build: OK')
"

    "$VENV_PY" -c "import tflite_runtime; print('  tflite_runtime OK')" 2>/dev/null \
        || echo "  tflite_runtime not found (not required for current demos)"
    finish_stage
fi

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
