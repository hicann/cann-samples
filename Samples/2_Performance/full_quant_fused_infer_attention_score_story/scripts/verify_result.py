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

import sys
import numpy as np
import torch

ERROR_TOL = 5e-3
DATA_TYPE = np.float32


def load_bf16_bin(file_path):
    # 读取原始字节
    with open(file_path, "rb") as f:
        data_bytes = f.read()

    if len(data_bytes) % 2 != 0:
        raise ValueError(
            f"BF16 binary file size must be a multiple of 2 bytes, got {len(data_bytes)}: {file_path}"
        )

    # 转为 uint16 数组（每个 bf16 占 2 字节）
    uint16_array = np.frombuffer(data_bytes, dtype=np.uint16).copy()

    # 转换为 torch.bfloat16
    # 按原始位模式重解释，不能把 uint16 的整数值转换为浮点数。
    bf16_tensor = torch.from_numpy(uint16_array).view(torch.bfloat16)

    return bf16_tensor


def verify_result():
    output = load_bf16_bin("./output/npu_out.bin")
    golden = load_bf16_bin("./output/golden_out.bin")

    print("output:")
    print(output)
    print("golden:")
    print(golden)

    if output.numel() == 0 or golden.numel() == 0:
        print(
            f"[ERROR] empty binary file: output={output.numel()}, golden={golden.numel()}"
        )
        return False

    if output.numel() != golden.numel():
        print(
            f"[ERROR] element count mismatch: output={output.numel()}, golden={golden.numel()}"
        )
        return False

    output = output.float()
    golden = golden.float()

    # ------------------------------
    # 非有限值（NaN / Inf）检查
    # ------------------------------
    output_non_finite = ~torch.isfinite(output)
    golden_non_finite = ~torch.isfinite(golden)
    non_finite_mask = output_non_finite | golden_non_finite
    non_finite_count = int(non_finite_mask.sum().item())
    if non_finite_count > 0:
        print(
            f"[ERROR] non-finite values detected: count={non_finite_count}, "
            f"output_non_finite={int(output_non_finite.sum().item())}, "
            f"golden_non_finite={int(golden_non_finite.sum().item())}"
        )
        return False

    # ------------------------------
    # 数值误差
    # ------------------------------
    diff = torch.abs(output - golden)
    error_mask = diff > 1
    diff_indices = torch.nonzero(error_mask, as_tuple=False).flatten()

    # ------------------------------
    # 打印前100个错误
    # ------------------------------
    error_count = int(diff_indices.numel())
    max_print = min(100, error_count)
    for i in range(max_print):
        idx = int(diff_indices[i].item())
        golden_val = float(golden[idx].item())
        output_val = float(output[idx].item())
        abs_err = abs(output_val - golden_val)
        denom = max(abs(golden_val), 1e-12)
        rdiff = abs_err / denom
        print(
            f"data index: {idx:06d}, expected: {golden_val:.9f}, "
            f"actual: {output_val:.9f}, abs: {abs_err:.6f}, rel: {rdiff:.6f}"
        )

    # ------------------------------
    # error ratio
    # ------------------------------
    total_count = int(golden.numel())
    error_ratio = error_count / total_count

    print("error count:", error_count)
    print("total count:", total_count)

    return error_ratio <= ERROR_TOL


if __name__ == "__main__":
    try:
        res = verify_result()
        if not res:
            raise ValueError("[ERROR] result error")
        print("test pass")

    except Exception as e:
        print(e)
        sys.exit(1)
