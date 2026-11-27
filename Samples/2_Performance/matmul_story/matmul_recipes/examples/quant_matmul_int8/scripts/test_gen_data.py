#!/usr/bin/env python3
# Copyright (c) 2026 balckwell
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU regression tests for the installed generator's transpose CLI contract."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).with_name("gen_data.py")
M, K, N = 32, 64, 48


class Int8GeneratorTransposeTest(unittest.TestCase):
    def run_generator(self, flags):
        with tempfile.TemporaryDirectory(prefix="int8-generator-") as directory:
            root = Path(directory)
            script = root / "gen_data.py"
            shutil.copyfile(SCRIPT, script)
            command = (
                "import runpy,sys,numpy as np; np.random.seed(1234); "
                "sys.argv=sys.argv[1:]; "
                "runpy.run_path(sys.argv[0],run_name='__main__')"
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    command,
                    str(script),
                    str(M),
                    str(K),
                    str(N),
                    *flags,
                ],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            artifacts = {
                path.relative_to(root).as_posix(): path.read_bytes()
                for path in root.rglob("*.bin")
            }
            return result, artifacts

    def assert_golden(self, artifacts, trans_a, trans_b):
        self.assertEqual(
            set(artifacts),
            {"input/input_a.bin", "input/input_b.bin", "output/cpu_output.bin"},
        )
        a = np.frombuffer(artifacts["input/input_a.bin"], dtype=np.int8)
        b = np.frombuffer(artifacts["input/input_b.bin"], dtype=np.int8)
        a = a.reshape((K, M) if trans_a else (M, K))
        b = b.reshape((N, K) if trans_b else (K, N))
        expected = (a.T if trans_a else a).astype(np.int32) @ (
            b.T if trans_b else b
        ).astype(np.int32)
        golden = np.frombuffer(
            artifacts["output/cpu_output.bin"], dtype=np.int32
        ).reshape(M, N)
        np.testing.assert_array_equal(golden, expected)

    def test_documented_aliases_use_the_requested_layout(self):
        for flag_a in ("1", "true", "t", "TRUE", "T", "0", "false", "f", "FALSE", "F"):
            with self.subTest(trans_a=flag_a):
                result, artifacts = self.run_generator((flag_a, "true"))
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assert_golden(
                    artifacts, flag_a.lower() in ("1", "true", "t"), True
                )
        for flag_b in ("1", "true", "t", "TRUE", "T", "0", "false", "f", "FALSE", "F"):
            with self.subTest(trans_b=flag_b):
                result, artifacts = self.run_generator(("false", flag_b))
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assert_golden(
                    artifacts, False, flag_b.lower() in ("1", "true", "t")
                )

    def test_default_layout_matches_false_true(self):
        result, artifacts = self.run_generator(())
        explicit_result, explicit_artifacts = self.run_generator(("false", "true"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            explicit_result.returncode,
            0,
            explicit_result.stdout + explicit_result.stderr,
        )
        self.assertEqual(artifacts, explicit_artifacts)
        self.assert_golden(artifacts, False, True)

    def test_invalid_flags_fail_before_writing_artifacts(self):
        for invalid in ("yes", "no", "2", "tru", "", " true "):
            for position in (0, 1):
                with self.subTest(flag=invalid, position=position):
                    flags = ["false", "true"]
                    flags[position] = invalid
                    result, artifacts = self.run_generator(flags)
                    self.assertNotEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )
                    self.assertIn(
                        "transA" if position == 0 else "transB", result.stdout
                    )
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertEqual(artifacts, {})


if __name__ == "__main__":
    unittest.main()
