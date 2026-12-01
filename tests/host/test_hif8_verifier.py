# Copyright (c) 2026 Qianqiuer
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the HIF8 sample verifier through its documented Host command."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

en_dtypes = pytest.importorskip("en_dtypes")

VERIFIER = (
    Path(__file__).resolve().parents[2]
    / "Samples/1_Features/hardware_features/hif8/scripts/verify_result.py"
)


def run_verifier(*args):
    return subprocess.run(
        [sys.executable, str(VERIFIER), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "actual, reference, status, message",
    [
        ([1.0], [1.0], 0, "test pass"),
        ([-1.0], [-1.0], 0, "test pass"),
        ([1.125], [1.0], 0, "test pass"),
        ([-1.0], [1.0], 1, "code difference: 128"),
        ([1.0], [0.0], 1, "code difference: 8"),
        ([1.0, 1.0], [1.0], 1, "size mismatch"),
        ([], [], 1, "at least one value"),
    ],
)
def test_hif8_comparison(tmp_path, actual, reference, status, message):
    output = tmp_path / "output.bin"
    golden = tmp_path / "golden.bin"
    np.array(actual, dtype=en_dtypes.hifloat8).tofile(output)
    np.array(reference, dtype=en_dtypes.hifloat8).tofile(golden)

    result = run_verifier(output, golden)
    assert result.returncode == status
    assert message in result.stdout + result.stderr
    assert "RuntimeWarning" not in result.stderr


def test_missing_path_argument_explains_usage(tmp_path):
    result = run_verifier(tmp_path / "output.bin")
    assert result.returncode == 2
    assert "usage:" in result.stderr
    assert "golden" in result.stderr


def test_unreadable_input_identifies_the_file(tmp_path):
    result = run_verifier(tmp_path / "missing.bin", tmp_path / "golden.bin")
    assert result.returncode == 1
    assert "Could not read HIF8 input" in result.stdout
    assert "missing.bin" in result.stdout
