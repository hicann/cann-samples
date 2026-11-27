# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU/Gloo regressions for the generator's padded MXFP8 scale rows."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from ml_dtypes import float8_e5m2


class MxScaleGenerationTest(unittest.TestCase):
    def run_generator(self, hidden_size):
        with tempfile.TemporaryDirectory(prefix="moe_mx_scale_test_") as temp:
            root = Path(temp)
            self.generate_cli(root, hidden_size)
            source = np.fromfile(
                root / "input/chip_0/x_0.bin", dtype=np.float16
            ).reshape(2, hidden_size)
            expected_exponents = self.check_scale_rows(root, source, hidden_size)
            self.check_fp8_tokens(root, source, hidden_size, expected_exponents)

    def generate_cli(self, root, hidden_size):
        script = root / "gen_data.py"
        shutil.copyfile(Path(__file__).with_name("gen_data.py"), script)
        env = os.environ.copy()
        env.update(
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        )
        command = [
            sys.executable,
            str(script),
            "--chip-num-per-server",
            "1",
            "--moe-expert-num",
            "1",
            "--bs",
            "2",
            "--h",
            str(hidden_size),
            "--k",
            "1",
            "--quant-mode",
            "4",
        ]
        process = subprocess.run(
            command, cwd=root, env=env, capture_output=True, text=True, timeout=120
        )
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)

    def check_scale_rows(self, root, source, hidden_size):
        scale_columns = (hidden_size + 31) // 32
        padded_columns = (scale_columns + 1) // 2 * 2
        scales = np.fromfile(
            root / "golden/chip_0/dynamic_scales_0.bin", dtype=np.uint8
        )
        self.assertEqual(scales.size, 2 * padded_columns)
        scales = scales.reshape(2, padded_columns)
        maxima = np.max(
            np.abs(source.reshape(2, scale_columns, 32)).astype(np.float32), axis=-1
        )
        expected_exponents = np.floor(np.log2(maxima)).astype(np.int32) - 15
        np.testing.assert_array_equal(
            scales[:, :scale_columns], expected_exponents + 127
        )
        if padded_columns > scale_columns:
            np.testing.assert_array_equal(scales[:, scale_columns:], 0)
        return expected_exponents

    def check_fp8_tokens(self, root, source, hidden_size, expected_exponents):
        expanded_scales = np.repeat(
            np.exp2(expected_exponents.astype(np.float32)), 32, axis=-1
        )
        expected_tokens = (
            (source.astype(np.float32) / expanded_scales)
            .astype(float8_e5m2)
            .view(np.uint8)
        )
        actual_tokens = np.fromfile(
            root / "golden/chip_0/expand_x_0.bin", dtype=np.uint8
        )
        np.testing.assert_array_equal(
            actual_tokens.reshape(2, hidden_size), expected_tokens
        )

    def test_one_scale_is_padded_to_two(self):
        self.run_generator(32)

    def test_three_scales_are_padded_to_four(self):
        self.run_generator(96)

    def test_even_scale_count(self):
        self.run_generator(64)


if __name__ == "__main__":
    unittest.main()
