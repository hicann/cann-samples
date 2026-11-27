# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Test the sample's real generated data and verifier on a CPU host."""

import importlib.util
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


SCRIPTS = (
    Path(__file__).resolve().parents[2]
    / "Samples/0_Introduction/01_simd_cpp_api/03_fusion_operation/matmul_leakyrelu_advanced_api/scripts"
)


@pytest.fixture(autouse=True)
def preserve_numpy_random_state():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_generated_data_detects_missing_activation(tmp_path, monkeypatch, seed):
    monkeypatch.chdir(tmp_path)
    spec = importlib.util.spec_from_file_location(
        "sample_generator", SCRIPTS / "gen_data.py"
    )
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    np.random.seed(seed)
    generator.gen_golden_data()

    a = (
        np.fromfile("input/x1_gm.bin", dtype=np.float16)
        .reshape(512, 128)
        .astype(np.float32)
    )
    b = (
        np.fromfile("input/x2_gm.bin", dtype=np.float16)
        .reshape(128, 128)
        .astype(np.float32)
    )
    bias = np.fromfile("input/bias.bin", dtype=np.float32)
    golden = np.fromfile("output/golden.bin", dtype=np.float32).reshape(512, 128)
    pre_activation = a @ b + bias
    assert np.any(pre_activation < 0)
    assert np.any(pre_activation > 0)
    np.testing.assert_array_equal(
        golden, np.where(pre_activation >= 0, pre_activation, pre_activation * 0.001)
    )

    pre_activation.tofile("output/no_activation.bin")
    result = run_verifier("output/no_activation.bin")
    assert result.returncode != 0, result.stdout
    assert "[ERROR] result error" in result.stdout
    correct = run_verifier("output/golden.bin")
    assert correct.returncode == 0, correct.stdout
    assert "test pass!" in correct.stdout


def run_verifier(result_path):
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "verify_result.py"),
            result_path,
            "output/golden.bin",
        ],
        text=True,
        capture_output=True,
        encoding="utf-8",
    )
