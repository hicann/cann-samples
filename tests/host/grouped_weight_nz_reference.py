# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Scalar byte-layout oracles for host packing tests and benchmarks."""

import importlib.util
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = (
    ROOT / "Samples/2_Performance/grouped_matmul_story/grouped_matmul_recipes/examples"
)


def load_generator(bits):
    path = EXAMPLES / f"quant_grouped_matmul_mxfp{bits}/scripts/gen_data_weight_nz.py"
    spec = importlib.util.spec_from_file_location(f"grouped_weight_fp{bits}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scalar_pack(raw, bits, trans_b):
    """Original element-wise address mapping, including the FP4 nibble loop.

    FP8 input is logical (N, K) for either layout. FP4 input is already
    packed along the last axis: (N, K/2) for ZN, (K, N/2) for NZ.
    """
    return _scalar_fp8(raw, trans_b) if bits == 8 else _scalar_fp4(raw, trans_b)


def _scalar_fp8(raw, trans_b):
    n, k = raw.shape
    n0, k0 = (16, 32) if trans_b else (32, 16)
    n1, k1 = (n + n0 - 1) // n0, (k + k0 - 1) // k0
    shape = (k1, n1, n0, k0) if trans_b else (n1, k1, k0, n0)
    out = np.zeros(shape, dtype=np.uint8)
    for ni in range(n):
        for ki in range(k):
            if trans_b:
                out[ki // k0, ni // n0, ni % n0, ki % k0] = raw[ni, ki]
            else:
                out[ni // n0, ki // k0, ki % k0, ni % n0] = raw[ni, ki]
    return out.reshape(-1)


def _scalar_fp4(raw, trans_b):
    rows, cols = raw.shape
    n, k = (rows, cols * 2) if trans_b else (cols * 2, rows)
    n0, k0 = (16, 64) if trans_b else (64, 16)
    n1, k1 = (n + n0 - 1) // n0, (k + k0 - 1) // k0
    if trans_b:
        out = np.zeros((k1, n1, n0, k0 // 2), dtype=np.uint8)
    else:
        out = np.zeros((n1, k1, k0, n0 // 2), dtype=np.uint8)
    for ni in range(n):
        for ki in range(k):
            value = raw[ni, ki // 2] if trans_b else raw[ki, ni // 2]
            if trans_b:
                out[ki // k0, ni // n0, ni % n0, (ki % k0) // 2] = value
            else:
                out[ni // n0, ki // k0, ki % k0, (ni % n0) // 2] = value
    return out.reshape(-1)


def packer(module, bits, trans_b):
    layout = "zn" if trans_b else "nz"
    suffix = "_fp4" if bits == 4 else ""
    return getattr(module, f"pack_weight_to_{layout}{suffix}")
