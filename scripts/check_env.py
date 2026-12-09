#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
import importlib
import importlib.metadata
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


PASS = "\033[32m[PASS]\033[0m"
FAIL = "\033[31m[FAIL]\033[0m"
WARN = "\033[33m[WARN]\033[0m"
INFO = "\033[36m[INFO]\033[0m"


class _ColorFormatter(logging.Formatter):
    def format(self, record):
        if record.msg == "SEP":
            return "=" * 60
        return super().format(record)


_logger = logging.getLogger("check_env")
_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(_ColorFormatter("%(message)s"))
_logger.addHandler(_handler)
_logger.setLevel(logging.INFO)
_logger.propagate = False


def _try_find_command(name):
    return shutil.which(name)


def _parse_version(text, *, cmake=False):
    pattern = r"\d+(?:\.\d+)+"
    if cmake:
        pattern += r"(?:-rc\d+)?"
    match = re.search(pattern, text or "")
    return match.group() if match else None


def _older_than(version, min_version):
    release, _, rc = version.partition("-rc")
    min_release, _, min_rc = min_version.partition("-rc")
    parts = tuple(int(p) for p in release.split("."))
    min_parts = tuple(int(p) for p in min_release.split("."))
    n = max(len(parts), len(min_parts))
    parts += (0,) * (n - len(parts))
    min_parts += (0,) * (n - len(min_parts))
    if parts != min_parts:
        return parts < min_parts
    return bool(rc) and (not min_rc or int(rc) < int(min_rc))


def check_command(cmd_name, min_version=None, version_args=None):
    cmd_path = _try_find_command(cmd_name)
    if cmd_path is None:
        _logger.info(f"  {FAIL} `{cmd_name}` not found in PATH")
        return False
    if min_version is None:
        _logger.info(f"  {PASS} `{cmd_name}` found at {cmd_path}")
        return True
    args = version_args or ["--version"]
    try:
        result = subprocess.run(
            [cmd_path] + args, capture_output=True, text=True, timeout=5
        )
        version_text = result.stdout + result.stderr
        if result.returncode != 0:
            _logger.warning(
                f"  {WARN} `{cmd_name}` version query exited with status "
                f"{result.returncode}; skipping version comparison"
            )
            return True
    except subprocess.TimeoutExpired:
        _logger.warning(
            f"  {WARN} `{cmd_name}` found at {cmd_path} but version query timed out"
        )
        return True
    except Exception:
        _logger.warning(
            f"  {WARN} `{cmd_name}` found at {cmd_path} but failed to query version"
        )
        return True
    return _check_command_version(cmd_name, cmd_path, min_version, version_text)


def _check_command_version(cmd_name, cmd_path, min_version, version_text):
    is_cmake = Path(cmd_name).name == "cmake"
    version = _parse_version(version_text, cmake=is_cmake)
    min_ver = _parse_version(min_version, cmake=is_cmake)
    if version is None:
        _logger.warning(
            f"  {WARN} `{cmd_name}` version could not be parsed from: "
            f"{version_text.strip()!r}; skipping version comparison"
        )
        return True
    if min_ver is None:
        _logger.warning(
            f"  {WARN} `{cmd_name}` min_version {min_version!r} could not be parsed; "
            "skipping version comparison"
        )
        return True
    if _older_than(version, min_ver):
        _logger.info(
            f"  {FAIL} `{cmd_name}` found at {cmd_path}  "
            f"(version: {version}, required >= {min_version})"
        )
        return False
    _logger.info(f"  {PASS} `{cmd_name}` found at {cmd_path}  (version: {version})")
    return True


def check_cann_env():
    _logger.info(f"\n{INFO} Checking CANN environment ...")
    ascend_home = os.environ.get("ASCEND_HOME_PATH", "")
    if not ascend_home:
        _logger.info(f"  {FAIL} ASCEND_HOME_PATH is not set")
        _logger.info(
            "     -> Please run: source <install_path>/ascend-toolkit/set_env.sh"
        )
        return False
    if not os.path.isdir(ascend_home):
        _logger.info(f"  {FAIL} ASCEND_HOME_PATH is not a directory: {ascend_home}")
        return False
    _logger.info(f"  {PASS} ASCEND_HOME_PATH = {ascend_home}")
    set_env_sh = os.path.join(ascend_home, "set_env.sh")
    if not os.path.isfile(set_env_sh):
        set_env_sh = os.path.join(
            os.path.dirname(ascend_home), "ascend-toolkit", "set_env.sh"
        )
    if os.path.isfile(set_env_sh):
        _logger.info(f"  {PASS} set_env.sh found at {set_env_sh}")
    else:
        _logger.warning(
            f"  {WARN} ASCEND_HOME_PATH is set but set_env.sh not found at expected location"
        )
    ld_library = os.environ.get("LD_LIBRARY_PATH", "")
    if "ascend" in ld_library.lower():
        _logger.info(f"  {PASS} LD_LIBRARY_PATH includes Ascend paths")
    else:
        _logger.warning(
            f"  {WARN} LD_LIBRARY_PATH may not include Ascend libraries. "
            "Ensure set_env.sh has been sourced"
        )
    return True


def _pip_available():
    try:
        pip_check = subprocess.run(
            [sys.executable, "-m", "pip", "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return pip_check.returncode == 0
    except Exception:
        return False


def _install_hint(req_file, pip_available):
    if pip_available:
        return f"     -> Please run: {sys.executable} -m pip install -r {req_file}"
    return (
        f"     -> Current interpreter {sys.executable} has no pip. Install pip for it first "
        f"(e.g. python3 -m ensurepip or apt install python3-pip), then run: "
        f"{sys.executable} -m pip install -r {req_file}"
    )


def _unmet_requirements(req_file):
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.version import InvalidVersion

    unmet = []
    for line in req_file.read_text(encoding="utf-8").splitlines():
        line = line.partition(" #")[0].strip()
        if not line or line.startswith("#"):
            continue
        try:
            requirement = Requirement(line)
            if requirement.marker and not requirement.marker.evaluate():
                continue
            try:
                importlib.import_module(requirement.name.replace("-", "_"))
            except (ImportError, OSError) as error:
                unmet.append(f"{line} (import failed: {error})")
                continue
            installed = importlib.metadata.version(requirement.name)
            if requirement.specifier and installed not in requirement.specifier:
                unmet.append(f"{line} (installed {installed})")
        except (InvalidRequirement, ImportError, InvalidVersion):
            unmet.append(line)
    return unmet


def check_python_deps():
    _logger.info(f"\n{INFO} Checking Python dependencies ...")
    repo_root = Path(__file__).resolve().parent.parent
    req_file = repo_root / "requirements.txt"
    if not req_file.is_file():
        _logger.warning(f"  {WARN} requirements.txt not found at {req_file}")
        return False
    install_hint = _install_hint(req_file, _pip_available())
    try:
        # A missing `packaging` raises ImportError here; per-requirement
        # ImportErrors are already handled inside the helper.
        unmet = _unmet_requirements(req_file)
    except ImportError:
        _logger.info(f"  {FAIL} `packaging` is required to check dependency versions")
        _logger.info(install_hint)
        return False
    if unmet:
        _logger.info(
            f"  {FAIL} {len(unmet)} package requirement(s) unmet: {', '.join(unmet)}"
        )
        _logger.info(install_hint)
        return False
    _logger.info(
        f"  {PASS} All packages in requirements.txt are importable and satisfy version requirements"
    )
    return True


def check_repo_deps():
    _logger.info(f"\n{INFO} Checking repository dependencies ...")
    repo_root = Path(__file__).resolve().parent.parent
    modules_file = repo_root / ".gitmodules"
    git_path = _try_find_command("git")
    if git_path is None:
        _logger.info(f"  {FAIL} `git` not found in PATH")
        return False
    try:
        result = subprocess.run(
            [
                str(Path(git_path).resolve()),
                "config",
                "--file",
                str(modules_file),
                "--get-regexp",
                r"^submodule\..*\.path$",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=5,
        )
    except (OSError, UnicodeError, subprocess.TimeoutExpired) as error:
        _logger.info(f"  {FAIL} Cannot read submodule paths: {error}")
        return False
    if result.returncode != 0:
        _logger.info(f"  {FAIL} Cannot read submodule paths from {modules_file}")
        return False

    has_missing = False
    for line in result.stdout.splitlines():
        fields = line.split(None, 1)
        if len(fields) != 2 or not fields[1].strip():
            has_missing = True
            _logger.info(f"  {FAIL} Malformed submodule path entry: {line!r}")
            continue
        relative_path = fields[1]
        entry = repo_root / relative_path
        if entry.is_dir() and any(child.name != ".git" for child in entry.iterdir()):
            _logger.info(f"  {PASS} {relative_path}/ is populated")
        else:
            has_missing = True
            _logger.info(f"  {FAIL} {relative_path}/ is missing or empty")
    if has_missing:
        _logger.info("     -> Please run: git submodule update --init --recursive")
        return False
    return True


def check_npu_runtime():
    _logger.info(f"\n{INFO} Checking NPU runtime environment ...")
    npu_smi = _try_find_command("npu-smi")
    if npu_smi is None:
        _logger.warning(f"  {WARN} npu-smi not found. Cannot verify NPU devices.")
        _logger.warning(
            "     -> A runnable NPU is required to execute compiled samples, "
            "but not required for compilation"
        )
        return True
    _logger.info(f"  {PASS} npu-smi found at {npu_smi}")
    _logger.info("     -> Run `npu-smi info` to check NPU device status")
    return True


def main():
    _logger.log(logging.INFO, "SEP")
    _logger.info("  CANN Samples - Pre-build Environment Check")
    _logger.log(logging.INFO, "SEP")
    _logger.info(f"\n{INFO} Checking basic commands ...")
    ok = True
    ok &= check_command("cmake", min_version="3.16.0", version_args=["--version"])
    ok &= check_command("python3", min_version="3.10.0", version_args=["--version"])
    ok &= check_command("pip3")
    ok &= check_command("zip")
    ok &= check_command("git", version_args=["--version"])
    ok &= check_cann_env()
    ok &= check_python_deps()
    ok &= check_repo_deps()
    ok &= check_npu_runtime()
    _logger.info("\n")
    _logger.log(logging.INFO, "SEP")
    if ok:
        _logger.info(f"  {PASS} All checks passed. You are ready to build samples!")
    else:
        _logger.info(
            f"  {FAIL} Some checks failed. Please fix the issues above before building."
        )
    _logger.log(logging.INFO, "SEP")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
