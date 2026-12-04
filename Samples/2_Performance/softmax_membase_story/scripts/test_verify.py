# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Host CLI regression tests for softmax_membase_story gen.py and verify.py."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
GEN_SCRIPT = SCRIPT_DIR / "gen.py"
VERIFY_SCRIPT = SCRIPT_DIR / "verify.py"


def _run_script(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _write_valid_pair(data_dir: Path, rows: int, cols: int) -> None:
    x = np.random.default_rng(20261008).uniform(-4, 4, (rows, cols)).astype(np.float32)
    x.tofile(data_dir / "input.bin")
    x64 = x.astype(np.float64)
    shifted = np.exp(x64 - x64.max(axis=-1, keepdims=True))
    y = (shifted / shifted.sum(axis=-1, keepdims=True)).astype(np.float32)
    y.tofile(data_dir / "output.bin")


class SoftmaxScriptsContractTest(unittest.TestCase):
    def test_gen_and_verify_valid_pair_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            gen_res = _run_script(GEN_SCRIPT, str(data_dir), "4", "8")
            self.assertEqual(gen_res.returncode, 0, gen_res.stderr)
            x = (
                np.fromfile(data_dir / "input.bin", dtype=np.float32)
                .reshape(4, 8)
                .astype(np.float64)
            )
            shifted = np.exp(x - x.max(axis=-1, keepdims=True))
            (shifted / shifted.sum(axis=-1, keepdims=True)).astype(np.float32).tofile(
                data_dir / "output.bin"
            )

            ver_res = _run_script(VERIFY_SCRIPT, str(data_dir), "4", "8")
            self.assertEqual(ver_res.returncode, 0, ver_res.stdout + ver_res.stderr)
            self.assertIn("[Result]     PASS", ver_res.stdout)

    def test_verify_rejects_negative_and_zero_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            _write_valid_pair(data_dir, 2, 4)
            for rows_arg, cols_arg in (("-1", "4"), ("2", "-1"), ("0", "4")):
                res = _run_script(VERIFY_SCRIPT, str(data_dir), rows_arg, cols_arg)
                self.assertEqual(
                    res.returncode, 1, f"expected fail for ({rows_arg}, {cols_arg})"
                )
                self.assertIn("[Result]     FAIL", res.stdout)
                self.assertEqual(res.stderr, "")

    def test_verify_rejects_unaligned_trailing_and_truncated_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            _write_valid_pair(data_dir, 2, 4)
            output_path = data_dir / "output.bin"
            valid_bytes = output_path.read_bytes()
            for payload in (
                valid_bytes + b"\x01\x02\x03",
                valid_bytes + b"\x01",
                valid_bytes[:-4],
            ):
                output_path.write_bytes(payload)
                res = _run_script(VERIFY_SCRIPT, str(data_dir), "2", "4")
                self.assertEqual(res.returncode, 1)
                self.assertIn("byte size mismatch", res.stdout)
                self.assertIn("[Result]     FAIL", res.stdout)

    def test_verify_rejects_missing_file_bad_argc_and_nan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            _write_valid_pair(data_dir, 2, 4)
            res_argc = _run_script(VERIFY_SCRIPT, str(data_dir), "2")
            self.assertEqual(res_argc.returncode, 1)
            self.assertIn("[Result]     FAIL", res_argc.stdout)

            np.full((2, 4), np.nan, dtype=np.float32).tofile(data_dir / "output.bin")
            res_nan = _run_script(VERIFY_SCRIPT, str(data_dir), "2", "4")
            self.assertEqual(res_nan.returncode, 1)
            self.assertIn("non-finite input/output", res_nan.stdout)

            (data_dir / "output.bin").unlink()
            res_miss = _run_script(VERIFY_SCRIPT, str(data_dir), "2", "4")
            self.assertEqual(res_miss.returncode, 1)
            self.assertIn("missing file: output.bin", res_miss.stdout)

    def test_gen_rejects_non_positive_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            for args in ((str(data_dir), "0", "4"), (str(data_dir), "-2", "4")):
                res = _run_script(GEN_SCRIPT, *args)
                self.assertEqual(res.returncode, 1)
                self.assertFalse((data_dir / "input.bin").exists())


if __name__ == "__main__":
    unittest.main()
