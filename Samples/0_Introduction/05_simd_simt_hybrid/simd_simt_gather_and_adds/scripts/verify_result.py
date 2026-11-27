# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import os
import sys

import numpy as np


RELATIVE_TOL = 1e-5
ABSOLUTE_TOL = 1e-5
ERROR_TOL = 1e-5


def verify_result(output, golden):
    # 校验文件存在性、非空与 float32 (4字节) 对齐，阻断截断/广播假通过
    for path, name in ((output, "output"), (golden, "golden")):
        if not os.path.isfile(path):
            print(f"[ERROR] {name} file not found: {path}")
            return False
        file_size = os.path.getsize(path)
        if file_size == 0 or file_size % np.dtype(np.float32).itemsize != 0:
            print(f"[ERROR] {name} file size ({file_size} bytes) must be a positive multiple of 4.")
            return False

    output = np.fromfile(output, dtype=np.float32).reshape(-1)
    golden = np.fromfile(golden, dtype=np.float32).reshape(-1)
    if output.size != golden.size:
        print(f"[ERROR] Element count mismatch: output={output.size}, golden={golden.size}")
        return False
    if not np.all(np.isfinite(output)) or not np.all(np.isfinite(golden)):
        print("[ERROR] Non-finite (NaN/Inf) value found in data.")
        return False
    print("output:", output[0:10], output[-10:])
    print("golden:", golden[0:10], golden[-10:])
    different_element_results = np.isclose(
        output, golden, rtol=RELATIVE_TOL, atol=ABSOLUTE_TOL, equal_nan=False
    )
    different_element_indexes = np.where(~different_element_results)[0]
    for index, real_index in enumerate(different_element_indexes):
        golden_data = golden[real_index]
        output_data = output[real_index]
        # 避免 golden_data 为 0 时产生除零告警
        rdiff = abs(output_data - golden_data) / abs(golden_data) if golden_data != 0 else float("inf")
        print(
            "data index: %06d, expected: %-.9f, actual: %-.9f, rdiff: %-.6f"
            % (real_index, golden_data, output_data, rdiff)
        )
        if index == 100:
            break
    error_ratio = float(different_element_indexes.size) / golden.size
    print("error ratio: %.4f, tolerance: %.4f" % (error_ratio, ERROR_TOL))
    return error_ratio <= ERROR_TOL


if __name__ == "__main__":
    try:
        res = verify_result(sys.argv[1], sys.argv[2])
        if not res:
            raise ValueError("[ERROR] result error")
        else:
            print("test pass!")
    except Exception as e:
        print(e)
        sys.exit(1)
