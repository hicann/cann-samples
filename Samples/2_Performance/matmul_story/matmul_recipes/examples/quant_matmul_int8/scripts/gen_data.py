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

import os
import sys

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import numpy as np
import torch

IN_DATA_TYPE = torch.int8
OUT_DATA_TYPE = torch.int32


def parse_bool_arg(value, name):
    value = value.lower()
    if value in ("1", "true", "t"):
        return True
    if value in ("0", "false", "f"):
        return False
    raise ValueError(f"{name} must be 0/1/true/false/t/f")


def write_artifacts(base_dir, a_data, b_data, out):
    input_dir = os.path.join(base_dir, "input")
    output_dir = os.path.join(base_dir, "output")
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    a_data.view(torch.int8).numpy().tofile(os.path.join(input_dir, "input_a.bin"))
    b_data.view(torch.int8).numpy().tofile(os.path.join(input_dir, "input_b.bin"))
    out.view(torch.int32).numpy().tofile(os.path.join(output_dir, "cpu_output.bin"))


def gen_golden_data_simple(m, k, n, transpose_a, transpose_b):
    M = m
    K = k
    N = n

    a_ori = (
        np.random.randint(-5, 6, (K, M)).astype(np.int8)
        if transpose_a
        else np.random.randint(-5, 6, (M, K)).astype(np.int8)
    )
    b_ori = (
        np.random.randint(-5, 6, (N, K)).astype(np.int8)
        if transpose_b
        else np.random.randint(-5, 6, (K, N)).astype(np.int8)
    )

    a_cpu = torch.from_numpy(a_ori).to(IN_DATA_TYPE)
    b_cpu = torch.from_numpy(b_ori).to(IN_DATA_TYPE)

    a_cpu_t = a_cpu.t() if transpose_a else a_cpu
    b_cpu_t = b_cpu.t() if transpose_b else b_cpu

    out = torch.matmul(a_cpu_t.to(torch.int32), b_cpu_t.to(torch.int32)).to(
        OUT_DATA_TYPE
    )

    current_dir = os.getcwd()
    write_artifacts(current_dir, a_cpu, b_cpu, out)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.normcase(os.path.abspath(script_dir)) != os.path.normcase(
        os.path.abspath(current_dir)
    ):
        write_artifacts(script_dir, a_cpu, b_cpu, out)

    print("Data generated successfully!")


if __name__ == "__main__":
    if len(sys.argv) != 4 and len(sys.argv) != 6:
        print("Usage: python3 gen_data.py m k n")
        print("Or")
        print("Usage: python3 gen_data.py m k n transA transB")
        print("Example1: python3 gen_data.py 100 50 200")
        print("Example2: python3 gen_data.py 100 50 200 false true")
        sys.exit(1)

    m = int(sys.argv[1])
    k = int(sys.argv[2])
    n = int(sys.argv[3])
    if len(sys.argv) == 6:
        try:
            transpose_a = parse_bool_arg(sys.argv[4], "transA")
            transpose_b = parse_bool_arg(sys.argv[5], "transB")
        except ValueError as error:
            print(error)
            sys.exit(1)
    else:
        transpose_a = False
        transpose_b = True

    gen_golden_data_simple(m, k, n, transpose_a, transpose_b)
