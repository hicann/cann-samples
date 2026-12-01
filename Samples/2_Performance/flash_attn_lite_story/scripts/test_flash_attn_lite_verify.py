#!/usr/bin/env python3
# coding=utf-8

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Host regressions for flash_attn_lite_verify.py."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def verifier_module(monkeypatch):
    scripts_dir = Path(__file__).parent
    monkeypatch.syspath_prepend(str(scripts_dir))
    spec = importlib.util.spec_from_file_location(
        "flash_attn_lite_verify_host", scripts_dir / "flash_attn_lite_verify.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("npu_vals", "golden_vals"),
    [
        ([0.0, 1.0], [np.inf, 1.0]),
        ([0.0, 1.0], [-np.inf, 1.0]),
        ([np.inf, 1.0], [np.inf, 1.0]),
        ([np.nan, 1.0], [1.0, 1.0]),
        ([1.0, 1.0], [np.nan, 1.0]),
    ],
)
def test_compare_mixed_precision_rejects_non_finite(
    verifier_module, npu_vals, golden_vals
):
    npu_arr = np.array([[npu_vals]], dtype=np.float32)
    golden_arr = np.array([[golden_vals]], dtype=np.float32)
    passed, lines = verifier_module.compare_mixed_precision(
        npu_arr, golden_arr, head_num=1
    )
    assert passed is False
    assert any("NaN/Inf" in line for line in lines)


def test_compare_mixed_precision_rejects_shape_mismatch_and_empty(verifier_module):
    passed, lines = verifier_module.compare_mixed_precision(
        np.zeros((1, 2, 2), dtype=np.float32),
        np.zeros((1, 2, 4), dtype=np.float32),
        head_num=1,
    )
    assert passed is False
    assert any("shape 不一致" in line for line in lines)

    passed_empty, empty_lines = verifier_module.compare_mixed_precision(
        np.zeros((1, 0, 2), dtype=np.float32),
        np.zeros((1, 0, 2), dtype=np.float32),
        head_num=1,
    )
    assert passed_empty is False
    assert any("为空" in line for line in empty_lines)


def test_compare_mixed_precision_accepts_within_tolerance(verifier_module):
    golden = np.array([[[1.0, -2.0, 0.25, 0.0]]], dtype=np.float32)
    npu = np.array([[[1.001, -2.002, 0.251, 0.001]]], dtype=np.float32)
    passed, _ = verifier_module.compare_mixed_precision(npu, golden, head_num=1)
    assert passed is True


def test_compare_mixed_precision_rejects_invalid_head_num(verifier_module):
    arr = np.ones((1, 2, 2), dtype=np.float32)
    passed, lines = verifier_module.compare_mixed_precision(arr, arr, head_num=0)
    assert passed is False
    assert any("head_num" in line for line in lines)


@pytest.mark.parametrize("raw_val", ["TRUE", "True", "YES", "On", "1"])
def test_resolve_backend_force_numpy_case_insensitive(
    verifier_module, monkeypatch, raw_val
):
    monkeypatch.setenv("FA_VERIFY_FORCE_NUMPY", raw_val)
    monkeypatch.setenv("FA_VERIFY_BACKEND", "auto")
    assert verifier_module.resolve_backend() == "numpy"


def test_main_rejects_non_integer_shape_args(verifier_module, monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["flash_attn_lite_verify.py", ".", "1", "2", "bad", "128"]
    )
    rc = verifier_module.main()
    assert rc == 1
    assert "必须是整数" in capsys.readouterr().err


def test_main_end_to_end_pass_and_non_finite_fail(
    verifier_module, tmp_path, monkeypatch
):
    b, n, s, d = 1, 1, 4, 8
    rng = np.random.default_rng(42)
    q = rng.standard_normal((b * n, s, d)).astype(np.float32)
    k = rng.standard_normal((b * n, s, d)).astype(np.float32)
    v = rng.standard_normal((b * n, s, d)).astype(np.float32)

    def to_bf16_file(arr, path):
        u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
        bf16_u16 = (u32 >> np.uint32(16)).astype(np.uint16)
        bf16_u16.tofile(path)

    to_bf16_file(q, tmp_path / "q.bin")
    to_bf16_file(k, tmp_path / "k.bin")
    to_bf16_file(v, tmp_path / "v.bin")

    qf = verifier_module.read_bf16(str(tmp_path / "q.bin"), (b * n, s, d))
    kf = verifier_module.read_bf16(str(tmp_path / "k.bin"), (b * n, s, d))
    vf = verifier_module.read_bf16(str(tmp_path / "v.bin"), (b * n, s, d))
    golden = verifier_module.compute_golden_numpy(qf, kf, vf, 1.0 / (d**0.5))

    # Valid output -> exit 0
    to_bf16_file(golden, tmp_path / "npuout_o.bin")
    monkeypatch.setattr(
        sys,
        "argv",
        ["flash_attn_lite_verify.py", str(tmp_path), str(b), str(n), str(s), str(d)],
    )
    assert verifier_module.main() == 0

    # Output with single +Inf -> exit 1
    bad_o = golden.copy()
    bad_o[0, 0, 0] = np.inf
    to_bf16_file(bad_o, tmp_path / "npuout_o.bin")
    assert verifier_module.main() == 1
