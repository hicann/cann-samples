#!/usr/bin/python3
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

"""Host regressions for the FIA sample's BF16 binary contract."""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def sample_modules(monkeypatch):
    # NPU generation is not exercised; these are unused import-time dependencies.
    monkeypatch.setitem(sys.modules, "en_dtypes", types.ModuleType("en_dtypes"))
    monkeypatch.setitem(sys.modules, "torch_npu", types.ModuleType("torch_npu"))
    modules = []
    for name in ("gen_data", "verify_result"):
        path = Path(__file__).parent / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"fia_host_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules


def test_reader_decodes_bf16_bits_instead_of_integer_values(tmp_path, sample_modules):
    _, verifier = sample_modules
    bits = np.array([0x3F80, 0xC000, 0x8000, 0x7F80, 0x7FC0], dtype=np.uint16)
    path = tmp_path / "values.bin"
    bits.tofile(path)
    actual = verifier.load_bf16_bin(path).float()
    expected = torch.tensor([1.0, -2.0, -0.0, float("inf"), float("nan")])
    torch.testing.assert_close(actual, expected, equal_nan=True, rtol=0, atol=0)
    assert torch.signbit(actual[2])


def test_writer_uses_bf16_storage_for_float16_golden(tmp_path, sample_modules):
    generator, verifier = sample_modules
    values = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float16)
    path = tmp_path / "golden.bin"
    generator.save_bf16_bin(values, path)
    assert (
        path.read_bytes()
        == np.array([0x3F80, 0xC000, 0x3F00], dtype=np.uint16).tobytes()
    )
    torch.testing.assert_close(
        verifier.load_bf16_bin(path).float(), values.float(), rtol=0, atol=0
    )


def test_verifier_rejects_large_numeric_error_with_adjacent_bf16_bits(
    tmp_path, sample_modules, monkeypatch
):
    _, verifier = sample_modules
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    np.array([0x4480], dtype=np.uint16).tofile(output / "golden_out.bin")
    np.array([0x4481], dtype=np.uint16).tofile(output / "npu_out.bin")
    assert verifier.verify_result() is False


def test_verifier_accepts_equal_signed_zeros(tmp_path, sample_modules, monkeypatch):
    _, verifier = sample_modules
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    np.array([0], dtype=np.uint16).tofile(output / "golden_out.bin")
    np.array([0x8000], dtype=np.uint16).tofile(output / "npu_out.bin")
    assert verifier.verify_result() is True


def test_reader_rejects_odd_byte_length_bf16_file(tmp_path, sample_modules):
    _, verifier = sample_modules
    path = tmp_path / "truncated.bin"
    path.write_bytes(b"\x80\x3f\x00")
    with pytest.raises(ValueError, match="multiple of 2 bytes"):
        verifier.load_bf16_bin(path)


def test_verifier_rejects_empty_binary_files(tmp_path, sample_modules, monkeypatch):
    _, verifier = sample_modules
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    (output / "golden_out.bin").write_bytes(b"")
    (output / "npu_out.bin").write_bytes(b"")
    assert verifier.verify_result() is False


def test_verifier_rejects_broadcastable_length_mismatch(
    tmp_path, sample_modules, monkeypatch
):
    _, verifier = sample_modules
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    np.array([0x3F80] * 8, dtype=np.uint16).tofile(output / "golden_out.bin")
    np.array([0x3F80], dtype=np.uint16).tofile(output / "npu_out.bin")
    assert verifier.verify_result() is False


@pytest.mark.parametrize(
    ("golden_bits", "npu_bits"),
    [
        ([0x7FC0] * 4, [0x7FC0] * 4),  # both NaN
        ([0x7F80] * 4, [0x7F80] * 4),  # both +Inf
        ([0xFF80] * 4, [0xFF80] * 4),  # both -Inf
        ([0x3F80] * 256, [0x7FC0] + [0x3F80] * 255),  # single NaN below ERROR_TOL ratio
        (
            [0x3F80] * 256,
            [0x7F80] + [0x3F80] * 255,
        ),  # single +Inf below ERROR_TOL ratio
    ],
)
def test_verifier_rejects_non_finite_values(
    tmp_path, sample_modules, monkeypatch, golden_bits, npu_bits
):
    _, verifier = sample_modules
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    np.array(golden_bits, dtype=np.uint16).tofile(output / "golden_out.bin")
    np.array(npu_bits, dtype=np.uint16).tofile(output / "npu_out.bin")
    assert verifier.verify_result() is False


def test_verifier_prints_mismatch_details(
    tmp_path, sample_modules, monkeypatch, capsys
):
    _, verifier = sample_modules
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "output"
    output.mkdir()
    np.array([0x3F80, 0x4480], dtype=np.uint16).tofile(output / "golden_out.bin")
    np.array([0x3F80, 0x4481], dtype=np.uint16).tofile(output / "npu_out.bin")
    assert verifier.verify_result() is False
    captured = capsys.readouterr().out
    assert "data index: 000001" in captured
    assert "abs: 8.000000" in captured
