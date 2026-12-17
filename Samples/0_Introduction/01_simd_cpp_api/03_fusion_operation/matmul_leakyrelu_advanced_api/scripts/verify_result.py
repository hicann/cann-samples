# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import os
import sys

import numpy as np

RELATIVE_TOL = 1e-6
ABSOLUTE_TOL = 1e-9
ERROR_TOL = 1e-4
MAX_MISMATCH_LOG = 100


def _load_float32_pair(output_path, golden_path):
    elem_bytes = np.dtype(np.float32).itemsize
    out_bytes = os.path.getsize(output_path)
    ref_bytes = os.path.getsize(golden_path)
    if out_bytes == 0 or out_bytes != ref_bytes or out_bytes % elem_bytes != 0:
        raise ValueError("result files must be nonempty, equal-sized and dtype-aligned")
    actual = np.fromfile(output_path, dtype=np.float32).ravel()
    expected = np.fromfile(golden_path, dtype=np.float32).ravel()
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        raise ValueError("Output and golden results must contain only finite values")
    return actual, expected


def verify_result(output_path, golden_path):
    actual, expected = _load_float32_pair(output_path, golden_path)
    close_mask = np.isclose(actual, expected, rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL)
    bad_positions = np.flatnonzero(~close_mask)

    for pos in bad_positions[:MAX_MISMATCH_LOG]:
        ref_val = float(expected[pos])
        act_val = float(actual[pos])
        rel_err = abs(act_val - ref_val) / abs(ref_val) if ref_val != 0.0 else float("inf")
        print(f"mismatch at {pos:06d}: expected={ref_val:.9f}, actual={act_val:.9f}, rel_err={rel_err:.6f}")

    mismatch_ratio = float(bad_positions.size) / float(expected.size)
    print(f"checked {expected.size} elements, mismatch ratio={mismatch_ratio:.4f}, limit={ERROR_TOL:.4f}")
    return mismatch_ratio <= ERROR_TOL


def main(argv):
    if len(argv) < 3:
        print("Usage: verify_result.py <output_bin> <golden_bin>")
        return 1
    try:
        passed = verify_result(argv[1], argv[2])
    except Exception as exc:
        print(exc)
        return 1
    if not passed:
        print("[ERROR] result error")
        return 1
    print("test pass!")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
