# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import importlib
import os
import sys

import numpy as np

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
torch = importlib.import_module("torch")

# BF16 output tolerance: NPU and CPU both compute fp32(acc) * scaleB * scaleA and cast to BF16,
# so results are expected to match bit-exactly; the tolerance only absorbs 1-ulp BF16 rounding.
ATOL = 1e-3
RTOL = 1e-2

FULL_TENSOR_PRINT_MAX_ELEMENTS = 128
CORNER_ROWS = 4
CORNER_COLS = 4
POINT_ERROR_PRINT_LIMIT = 20


def load_bf16_tensor(path, m, n):
    raw = np.fromfile(path, dtype=np.uint16)
    if raw.size != m * n:
        raise ValueError(f"{path}: expected {m * n} elements, got {raw.size}")
    return torch.from_numpy(raw).view(torch.bfloat16).reshape(m, n)


def verify_result(m, n):
    if m <= 0 or n <= 0:
        raise ValueError(f"matrix dimensions must be positive, got m={m}, n={n}")

    npu_tensor = load_bf16_tensor("./output/npu_out.bin", m, n)
    golden_tensor = load_bf16_tensor("./output/cpu_output.bin", m, n)

    numel = m * n
    npu_f = npu_tensor.to(torch.float32)
    golden_f = golden_tensor.to(torch.float32)
    abs_err = (npu_f - golden_f).abs()
    rel_err = abs_err / golden_f.abs().clamp_min(1e-8)
    non_finite_mask = ~(torch.isfinite(golden_f) & torch.isfinite(npu_f))
    point_error_mask = (abs_err > (ATOL + RTOL * golden_f.abs())) | non_finite_mask
    point_error_count = int(point_error_mask.sum().item())

    print(f"\n[verify] shape=({m}, {n}), elements={numel}")
    print(
        f"  abs_err: max={abs_err.max().item():.6e}, mean={abs_err.mean().item():.6e}"
    )
    print(f"  rel_err: max={rel_err.max().item():.6e}")

    cr = min(CORNER_ROWS, m)
    cc = min(CORNER_COLS, n)
    if cr > 0 and cc > 0:
        print(f"  cpu golden (top-left {cr}x{cc}):\n{golden_f[:cr, :cc]}")
        print(f"  npu output (top-left {cr}x{cc}):\n{npu_f[:cr, :cc]}")

    if numel <= FULL_TENSOR_PRINT_MAX_ELEMENTS:
        print("\ncpu golden:\n", golden_f)
        print("npu output:\n", npu_f)

    print(
        f"point error count(abs_err > {ATOL:g} + {RTOL:g}*|golden| or non-finite): {point_error_count}/{numel}"
    )
    if point_error_count > 0:
        indices = torch.nonzero(point_error_mask, as_tuple=False)
        print("point error details:")
        print_count = min(point_error_count, POINT_ERROR_PRINT_LIMIT)
        for idx in indices[:print_count]:
            row = int(idx[0].item())
            col = int(idx[1].item())
            print(
                f"  (row={row}, col={col}) golden={golden_f[row, col].item():.6e}, "
                f"npu={npu_f[row, col].item():.6e}, abs_diff={abs_err[row, col].item():.6e}"
            )
        if point_error_count > print_count:
            print(
                f"  ... ({point_error_count - print_count} more error points omitted)"
            )

    return point_error_count == 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 verify_result.py m n")
        sys.exit(1)

    m = int(sys.argv[1])
    n = int(sys.argv[2])
    try:
        res = verify_result(m, n)
        if not res:
            raise ValueError(
                f"[ERROR] NPU results differ from CPU. "
                f"Single-point abs error must be <= {ATOL:g} + {RTOL:g}*|golden|.\n"
            )
        print("[PASS] NPU results are consistent with CPU.\n")

    except Exception as e:
        print(e)
        sys.exit(1)
