#!/usr/bin/env python3
"""Target compatibility check: Processor SDK and TVM runtime vs. the repo VERSION file.

The model artifacts under ``model_artifacts/<TIDL_VER>/`` are compiled for a specific
Processor SDK release and its TIDL-enabled TVM runtime (``ti_tvm_am62x``). This module
compares the target against ``SDK_VER`` / ``TVM_VER`` from the repo-root VERSION file and
prints a WARNING on mismatch. It never fails: the demos still run, but results on a
mismatched target are not guaranteed.

- SDK:  ``TISDK_VERSION`` from ``/etc/os-release`` (e.g. ``12.02.00.02.01``), compared on
  major.minor only (``SDK_VER=12.2.0`` matches any ``12.02.xx``).
- TVM:  the installed ``ti_tvm_am62x`` package version, compared on the components given
  in ``TVM_VER`` (``TVM_VER=3.0.0`` matches ``3.0.0`` and ``3.0.0.x``).

Standard library only, so ``setup_venv.sh`` can run it with the system python before
the venv exists:
    python3 inference/sdk_check.py
"""

import importlib.metadata
import re
from pathlib import Path

VERSION_FILE = Path(__file__).resolve().parent.parent / "VERSION"
OS_RELEASE = Path("/etc/os-release")
TVM_DIST = "ti_tvm_am62x"


def read_version_file(path=VERSION_FILE):
    """Parse KEY=VALUE lines of the VERSION file (comments and blanks ignored)."""
    cfg = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip().strip('"')
    return cfg


def _nums(ver):
    """'12.02.00.02.01' -> (12, 2, 0, 2, 1); non-numeric parts are dropped."""
    return tuple(int(x) for x in re.findall(r"\d+", ver or ""))


def target_sdk_version():
    """TISDK_VERSION from /etc/os-release, or None if not a TI Processor SDK rootfs."""
    if not OS_RELEASE.exists():
        return None
    m = re.search(r'^TISDK_VERSION="?([^"\n]+)"?', OS_RELEASE.read_text(), re.M)
    return m.group(1) if m else None


def installed_tvm_version():
    """Installed ti_tvm_am62x version, or None (read from metadata; tvm is not imported)."""
    try:
        return importlib.metadata.version(TVM_DIST)
    except importlib.metadata.PackageNotFoundError:
        return None


def check(verbose=True):
    """Compare the target against VERSION; print a summary and warnings.

    Returns:
        dict with keys sdk_required, sdk_target, tvm_required, tvm_installed, ok
        (ok is False if any comparable check mismatched).
    """
    cfg = read_version_file()
    sdk_req, tvm_req = cfg.get("SDK_VER"), cfg.get("TVM_VER")
    sdk_tgt, tvm_inst = target_sdk_version(), installed_tvm_version()
    warnings = []

    if sdk_req and sdk_tgt and _nums(sdk_tgt)[:2] != _nums(sdk_req)[:2]:
        warnings.append(f"target Processor SDK {sdk_tgt} does not match required SDK_VER={sdk_req} "
                        f"(major.minor). Model artifacts may fail to load or behave differently.")
    if tvm_req and tvm_inst and _nums(tvm_inst)[:len(_nums(tvm_req))] != _nums(tvm_req):
        warnings.append(f"installed {TVM_DIST} {tvm_inst} does not match required TVM_VER={tvm_req}. "
                        f"TVM + TIDL artifacts may fail to load or behave differently.")
    if tvm_req and sdk_tgt and tvm_inst is None:
        warnings.append(f"{TVM_DIST} is not installed (required TVM_VER={tvm_req}); "
                        f"the TVM + TIDL demos will not run.")

    if verbose:
        print(f"Processor SDK: target {sdk_tgt or 'n/a (not a TI SDK rootfs)'}  "
              f"(required SDK_VER={sdk_req or 'unset'})")
        print(f"TVM runtime:   {TVM_DIST} {tvm_inst or 'not installed'}  "
              f"(required TVM_VER={tvm_req or 'unset'})")
        for w in warnings:
            print(f"WARNING: {w}")

    return dict(sdk_required=sdk_req, sdk_target=sdk_tgt, tvm_required=tvm_req,
                tvm_installed=tvm_inst, ok=not warnings)


if __name__ == "__main__":
    check()
