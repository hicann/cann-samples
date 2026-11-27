# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify the real shell script's file selection without modifying sources."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("target", [None, ".", "src/.."])
def test_relative_and_default_roots_exclude_generated_and_vendor_files(
    tmp_path, target
):
    root = tmp_path / "fixture with spaces"
    (root / "scripts").mkdir(parents=True)
    source = Path(__file__).resolve().parents[2] / "scripts" / "format_cpp.sh"
    shutil.copyfile(source, root / "scripts" / "format_cpp.sh")
    (root / ".clang-format").write_text("BasedOnStyle: LLVM\n", encoding="utf-8")
    for filename in (
        "src/keep.cpp",
        "build/generated.cpp",
        "build_out/output.cpp",
        "third_party/library.cpp",
        ".git/hidden.cpp",
    ):
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("// fixture\n", encoding="utf-8")
    formatter = root / "fake-clang"
    formatter.write_text(
        '#!/bin/bash\nif [ "$1" = "--version" ]; then exit 0; fi\nprintf "ARG=%s\\n" "$@"\n',
        encoding="utf-8",
    )
    formatter.chmod(0o755)
    env = os.environ.copy()
    env["CLANG_FORMAT"] = "./fake-clang"
    command = [shutil.which("bash") or "bash", "scripts/format_cpp.sh"]
    if target is not None:
        command.append(target)
    result = subprocess.run(
        command,
        cwd=root,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert "keep.cpp" in result.stdout
    for excluded in ("generated.cpp", "output.cpp", "library.cpp", "hidden.cpp"):
        assert excluded not in result.stdout
