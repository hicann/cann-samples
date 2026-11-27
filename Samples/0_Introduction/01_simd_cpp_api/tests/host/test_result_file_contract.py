# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Run the actual SIMD sample verifiers against binary file contract regressions."""

import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np

SAMPLE_ROOT = Path(os.environ.get("SIMD_SAMPLE_ROOT", Path(__file__).resolve().parents[2]))
VERIFIERS = (
    ("02_matrix/matmul_advanced_api", np.float32),
    ("02_matrix/matmul_basic_api", np.float16),
    ("02_matrix/matmul_tensor_api", np.float16),
    ("03_fusion_operation/matmul_leakyrelu_advanced_api", np.float32),
    ("03_fusion_operation/matmul_leakyrelu_basic_api", np.float16),
    ("04_reg_compute/add", np.float32),
    ("04_reg_compute/gelu", np.float32),
)


def load_verifier(sample):
    source = SAMPLE_ROOT / sample / "scripts/verify_result.py"
    spec = importlib.util.spec_from_file_location("sample_verifier", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_pair(directory, output, golden):
    output_path = directory / "output.bin"
    golden_path = directory / "golden.bin"
    output_path.write_bytes(output)
    golden_path.write_bytes(golden)
    return output_path, golden_path


def invalid_pairs(dtype):
    full = np.ones(8, dtype=dtype).tobytes()
    single = np.ones(1, dtype=dtype).tobytes()
    return [
        ("broadcast_output", single, full),
        ("broadcast_golden", full, single),
        ("partial_output", full + b"x", full),
        ("partial_golden", full, full + b"x"),
        ("partial_both", full + b"x", full + b"x"),
        ("partial_only", b"x", b"x"),
        ("empty_both", b"", b""),
        ("empty_output", b"", full),
        ("empty_golden", full, b""),
        ("unequal_nonbroadcast", single * 2, full),
    ]


class ResultFileContractTests(unittest.TestCase):
    def test_invalid_file_pairs(self):
        for (sample, dtype), case in product(VERIFIERS, range(10)):
            verifier = load_verifier(sample)
            label, output, golden = invalid_pairs(dtype)[case]
            with self.subTest(sample=sample, case=label), tempfile.TemporaryDirectory() as temp:
                paths = write_pair(Path(temp), output, golden)
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                    verifier.verify_result(*paths)

    def test_valid_comparisons_keep_existing_rules(self):
        cases = (
            ("ones", [1] * 8, [1] * 8, True),
            ("zeros", [0] * 8, [0] * 8, True),
            ("signed_values", [-4, -1, 0, 1, 4], [-4, -1, 0, 1, 4], True),
            ("mismatch", [2] * 8, [1] * 8, False),
            ("matching_nan", [np.nan, 1], [np.nan, 1], True),
            ("matching_infinity", [np.inf, -np.inf], [np.inf, -np.inf], True),
        )
        for (sample, dtype), (label, output, golden, expected) in product(VERIFIERS, cases):
            verifier = load_verifier(sample)
            with self.subTest(sample=sample, case=label), tempfile.TemporaryDirectory() as temp:
                paths = write_pair(Path(temp), np.array(output, dtype).tobytes(), np.array(golden, dtype).tobytes())
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(bool(verifier.verify_result(*paths)), expected)

    def test_missing_files_still_fail(self):
        for (sample, dtype), missing in product(VERIFIERS, ("output.bin", "golden.bin")):
            verifier = load_verifier(sample)
            with self.subTest(sample=sample, missing=missing), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                data = np.ones(8, dtype=dtype).tobytes()
                paths = write_pair(directory, data, data)
                (directory / missing).unlink()
                with self.assertRaises(FileNotFoundError):
                    verifier.verify_result(*paths)

    def test_actual_cli_accepts_matches_and_rejects_bad_files(self):
        for (sample, dtype), case in product(VERIFIERS, range(3)):
            data = np.ones(8, dtype=dtype).tobytes()
            single = np.ones(1, dtype=dtype).tobytes()
            cases = (
                ("matching", data, data, True),
                ("broadcast", single, data, False),
                ("trailing_byte", data + b"x", data + b"x", False),
            )
            label, output, golden, expected = cases[case]
            with self.subTest(sample=sample, case=label), tempfile.TemporaryDirectory() as temp:
                paths = write_pair(Path(temp), output, golden)
                source = SAMPLE_ROOT / sample / "scripts/verify_result.py"
                result = subprocess.run(
                    [sys.executable, str(source), *map(str, paths)], capture_output=True, text=True, check=False
                )
                self.assertEqual(result.returncode == 0, expected, result.stdout + result.stderr)
                self.assertEqual("test pass!" in result.stdout, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
