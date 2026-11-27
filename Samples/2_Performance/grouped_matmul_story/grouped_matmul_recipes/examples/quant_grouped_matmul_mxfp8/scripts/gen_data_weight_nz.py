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

import math
import os
import sys
from typing import List, Tuple

import numpy as np


GROUP_LIST_MODE = "group_list"
EXPECT_M_PER_GROUP_MODE = "expect_m_per_group"
DEFAULT_TRANS_A = False
DEFAULT_TRANS_B = True
# NZLayout (transB=false): (n1, k1, 16, 32) where n1=ceil(n/32), k1=ceil(k/16)
# ZNLayout (transB=true):  (k1, n1, 16, 32) where k1=ceil(k/32), n1=ceil(n/16)
NZ_N0 = 32  # N0 for NZLayout
NZ_K0 = 16  # K0 for NZLayout
ZN_N0 = 16  # N0 for ZNLayout
ZN_K0 = 32  # K0 for ZNLayout


def _recipe_example_root() -> str:
    """Directory that holds input/ and output/ for this example (parent of scripts/ when applicable)."""
    here = os.path.dirname(os.path.abspath(__file__))
    if os.path.basename(here) == "scripts":
        return os.path.dirname(here)
    return here


def parse_group_m_list(arg: str) -> List[int]:
    values = []
    for item in arg.split(","):
        item = item.strip()
        if not item:
            raise ValueError("group_m_list contains an empty item")
        value = int(item)
        if value < 0:
            raise ValueError("Each group M value must be greater than or equal to 0")
        values.append(value)
    if not values:
        raise ValueError("group_m_list must not be empty")
    return values


def build_random_group_m_list(
    group_num: int, expect_m_per_group: int, m: int
) -> List[int]:
    if group_num <= 0:
        raise ValueError("group_num must be greater than 0")
    if expect_m_per_group < 0:
        raise ValueError("expect_m_per_group must be greater than or equal to 0")
    if m < 0:
        raise ValueError("m must be greater than or equal to 0")

    low = int(math.floor(expect_m_per_group * 0.7))
    high = int(math.ceil(expect_m_per_group * 1.3))
    low = max(0, low)
    high = max(low, high)

    min_total_m = group_num * low
    if m < min_total_m:
        raise ValueError(
            f"m must be greater than or equal to group_num * floor(0.7 * expect_m_per_group)={min_total_m}"
        )

    if high == 0:
        return [0] * group_num

    for _ in range(200):
        group_m_list = (
            np.random.randint(low, high + 1, size=group_num).astype(int).tolist()
        )
        if sum(group_m_list) <= m:
            return group_m_list

    group_m_list = [low] * group_num
    remaining = m - sum(group_m_list)
    if remaining <= 0:
        return group_m_list

    capacities = [high - low for _ in range(group_num)]
    order = np.random.permutation(group_num).tolist()
    while remaining > 0:
        progressed = False
        for idx in order:
            if capacities[idx] <= 0:
                continue
            group_m_list[idx] += 1
            capacities[idx] -= 1
            remaining -= 1
            progressed = True
            if remaining == 0:
                break
        if not progressed:
            break
    return group_m_list


def parse_bool_arg(arg: str, name: str) -> bool:
    value = arg.strip().lower()
    if value in {"1", "true", "t", "yes", "y"}:
        return True
    if value in {"0", "false", "f", "no", "n"}:
        return False
    raise ValueError(f"{name} must be 0/1/true/false")


def parse_cli_args(argv: List[str]) -> Tuple[List[int], int, int, int, bool, bool]:
    if len(argv) in {6, 8} and argv[1] == GROUP_LIST_MODE:
        group_m_list = parse_group_m_list(argv[2])
        m = int(argv[3])
        k = int(argv[4])
        n = int(argv[5])
        if m < sum(group_m_list):
            raise ValueError(
                f"m must be greater than or equal to sum(group_m_list)={sum(group_m_list)}"
            )
        trans_a = DEFAULT_TRANS_A
        trans_b = DEFAULT_TRANS_B
        if len(argv) == 8:
            trans_a = parse_bool_arg(argv[6], "transA")
            trans_b = parse_bool_arg(argv[7], "transB")
        return group_m_list, m, k, n, trans_a, trans_b

    if len(argv) in {7, 9} and argv[1] == EXPECT_M_PER_GROUP_MODE:
        group_num = int(argv[2])
        expect_m_per_group = int(argv[3])
        m = int(argv[4])
        k = int(argv[5])
        n = int(argv[6])
        group_m_list = build_random_group_m_list(group_num, expect_m_per_group, m)
        trans_a = DEFAULT_TRANS_A
        trans_b = DEFAULT_TRANS_B
        if len(argv) == 9:
            trans_a = parse_bool_arg(argv[7], "transA")
            trans_b = parse_bool_arg(argv[8], "transB")
        return group_m_list, m, k, n, trans_a, trans_b

    raise ValueError(
        "Usage:\n"
        "  python3 gen_data_weight_nz.py group_list group_m_list m k n [transA transB]\n"
        "  python3 gen_data_weight_nz.py expect_m_per_group group_num expect_m_per_group m k n [transA transB]"
    )


def build_group_list(group_m_list: List[int]) -> np.ndarray:
    return np.array(group_m_list, dtype=np.int64)


def pack_weight_to_zn(weight_nk: np.ndarray) -> np.ndarray:
    """Pack one (N, K) fp8 tensor to ZN bytes as (K1, N1, N0=16, K0=32).

    ZNLayout (transB=true): (k1, n1, 16, 32) where k1=ceil(k/32), n1=ceil(n/16).
    """
    if weight_nk.ndim != 2:
        raise ValueError("weight_nk must be 2D (N, K)")
    n, k = weight_nk.shape
    n1 = math.ceil(n / ZN_N0)
    k1 = math.ceil(k / ZN_K0)
    # Pad in logical (N, K) order, split into tiles, then reorder the
    # tile axes. Operate on bytes: FP8 values must never be cast numerically.
    padded = np.zeros((n1 * ZN_N0, k1 * ZN_K0), dtype=np.uint8)
    padded[:n, :k] = weight_nk.view(np.uint8)
    tiles = padded.reshape(n1, ZN_N0, k1, ZN_K0)
    return np.ascontiguousarray(tiles.transpose(2, 0, 1, 3)).reshape(-1)


def pack_weight_to_nz(weight_nk: np.ndarray) -> np.ndarray:
    """Pack one (N, K) fp8 tensor to NZ bytes as (N1, K1, K0=16, N0=32).

    NZLayout (transB=false): (n1, k1, 16, 32) where n1=ceil(n/32), k1=ceil(k/16).
    """
    if weight_nk.ndim != 2:
        raise ValueError("weight_nk must be 2D (N, K)")
    n, k = weight_nk.shape
    n1 = math.ceil(n / NZ_N0)
    k1 = math.ceil(k / NZ_K0)
    padded = np.zeros((n1 * NZ_N0, k1 * NZ_K0), dtype=np.uint8)
    padded[:n, :k] = weight_nk.view(np.uint8)
    tiles = padded.reshape(n1, NZ_N0, k1, NZ_K0)
    return np.ascontiguousarray(tiles.transpose(0, 2, 3, 1)).reshape(-1)


def pack_group_weight_to_nz(weight_gnk: np.ndarray, trans_b: bool) -> np.ndarray:
    if weight_gnk.ndim != 3:
        raise ValueError("weight_gnk must be 3D (G, N, K) or (G, K, N)")
    group_num = weight_gnk.shape[0]
    if trans_b:
        # weight_gnk shape is (g, n, k), use ZN layout
        packed_groups = [pack_weight_to_zn(weight_gnk[g]) for g in range(group_num)]
    else:
        # weight_gnk shape is (g, k, n), need to transpose to (n, k) for NZ layout
        packed_groups = [
            pack_weight_to_nz(np.swapaxes(weight_gnk[g], 0, 1))
            for g in range(group_num)
        ]
    return (
        np.concatenate(packed_groups, axis=0)
        if packed_groups
        else np.empty((0,), dtype=np.uint8)
    )


def write_artifacts(base_dir, a_fp8, b_fp8_nz, a_scale, b_scale, group_list, out):
    import torch

    input_dir = os.path.join(base_dir, "input")
    output_dir = os.path.join(base_dir, "output")
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    a_fp8.view(np.uint8).tofile(os.path.join(input_dir, "input_a.bin"))
    b_fp8_nz.tofile(os.path.join(input_dir, "input_b.bin"))
    a_scale.tofile(os.path.join(input_dir, "input_scaleA.bin"))
    b_scale.tofile(os.path.join(input_dir, "input_scaleB.bin"))
    group_list.tofile(os.path.join(input_dir, "input_groupList.bin"))
    out.view(torch.uint16).numpy().tofile(os.path.join(output_dir, "cpu_output.bin"))


def compute_grouped_golden(a_inputs, b_inputs, groups, shape, trans_b):
    import torch

    a_ori, a_scale_broadcast = a_inputs
    b_ori, b_scale = b_inputs
    m, k, n = shape
    if sum(groups) > m:
        raise ValueError("internal error: computed rows exceed m")
    out = torch.zeros((m, n), dtype=torch.bfloat16)
    m_offset = 0
    for group_idx, group_m in enumerate(groups):
        if group_m == 0:
            continue
        a_group = a_ori[m_offset : m_offset + group_m]
        a_group_scale = a_scale_broadcast[m_offset : m_offset + group_m]
        b_group = b_ori[group_idx]
        if trans_b:
            b_dequant_base = np.swapaxes(b_group, -1, -2)
            b_group_scale = b_scale[group_idx].reshape(n, -1)
            b_group_scale_broadcast = np.repeat(b_group_scale, 32, axis=-1)[..., :k]
            b_scale_dequant = np.swapaxes(b_group_scale_broadcast, -1, -2)
        else:
            b_dequant_base = b_group
            b_group_scale = np.swapaxes(b_scale[group_idx], 0, 1).reshape(n, -1)
            b_group_scale_broadcast = np.repeat(b_group_scale, 32, axis=-1)[..., :k]
            b_scale_dequant = np.swapaxes(b_group_scale_broadcast, -1, -2)

        a_dequant = a_group.astype(np.float32) * a_group_scale.astype(np.float32)
        b_dequant = b_dequant_base.astype(np.float32) * b_scale_dequant.astype(
            np.float32
        )
        group_rows = slice(m_offset, m_offset + group_m)
        out[group_rows] = torch.matmul(
            torch.from_numpy(a_dequant), torch.from_numpy(b_dequant)
        ).to(torch.bfloat16)
        m_offset += group_m

    return out


def gen_golden_data_simple(
    group_m_list: List[int], m: int, k: int, n: int, trans_a: bool, trans_b: bool
):
    from en_dtypes import float8_e8m0
    from ml_dtypes import float8_e4m3fn

    group_num = len(group_m_list)
    if trans_a:
        raise ValueError("transA=true is not supported in grouped quant matmul samples")

    a_ori = np.random.uniform(1, 8, (m, k)).astype(float8_e4m3fn)
    # Logical weight shape depends on trans_b; only input_b.bin storage is NZ.
    b_shape = (group_num, n, k) if trans_b else (group_num, k, n)
    b_ori = np.random.uniform(1, 8, b_shape).astype(float8_e4m3fn)
    b_ori_nz = pack_group_weight_to_nz(b_ori, trans_b)

    scale_k = math.ceil(k / 64)
    a_scale = np.random.uniform(1, 8, size=(m, scale_k, 2)).astype(float8_e8m0)
    b_scale_shape = (
        (group_num, n, scale_k, 2) if trans_b else (group_num, scale_k, n, 2)
    )
    b_scale = np.random.uniform(1, 8, size=b_scale_shape).astype(float8_e8m0)
    group_list = build_group_list(group_m_list)

    a_scale_reshape = a_scale.reshape(m, scale_k * 2)
    a_scale_broadcast = np.repeat(a_scale_reshape, 32, axis=-1)[..., :k]

    out = compute_grouped_golden(
        (a_ori, a_scale_broadcast),
        (b_ori, b_scale),
        group_m_list,
        (m, k, n),
        trans_b,
    )

    base = _recipe_example_root()
    write_artifacts(base, a_ori, b_ori_nz, a_scale, b_scale, group_list, out)


if __name__ == "__main__":
    try:
        group_m_list, m, k, n, trans_a, trans_b = parse_cli_args(sys.argv)
    except ValueError as error:
        print(error)
        sys.exit(1)

    if m < 0:
        print("m must be greater than or equal to 0")
        sys.exit(1)
    if k <= 0 or n <= 0:
        print("k and n must be greater than 0")
        sys.exit(1)

    sum_group_m = sum(group_m_list)
    if m < sum_group_m:
        print(f"m must be greater than or equal to sum(group_m_list)={sum_group_m}")
        sys.exit(1)
    if trans_a:
        print("transA=true is not supported")
        sys.exit(1)

    print(f"group_m_list={','.join(str(value) for value in group_m_list)}")
    print(
        f"m={m}, sum(group_m_list)={sum_group_m}, k={k}, n={n}, transA={trans_a}, transB={trans_b}"
    )
    gen_golden_data_simple(group_m_list, m, k, n, trans_a, trans_b)
