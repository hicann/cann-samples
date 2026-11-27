#!/usr/bin/env python3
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

import argparse
import sys
from pathlib import Path
from pprint import pprint

parser = argparse.ArgumentParser()
parser.add_argument("--golden-dir", default='./golden', type=str, help="golden bin directory")
parser.add_argument("--op-out-dir", default='./output', type=str, help="op output directory")
args = parser.parse_args()

golden_dir, op_out_dir = Path(args.golden_dir).resolve(), Path(args.op_out_dir).resolve()

if not golden_dir.is_dir():
    sys.exit(f"golden directory does not exist: {golden_dir}")
if not op_out_dir.is_dir():
    raise FileNotFoundError(f"op output directory does not exist: {op_out_dir}")

accuracy_result = {}
for golden_bin in golden_dir.rglob("*.bin"):
    bin_rel_path = golden_bin.relative_to(golden_dir)
    op_out_bin = op_out_dir / bin_rel_path

    golden_data = golden_bin.read_bytes()
    # 拦截空金标与缺失输出文件，防止 read(0) 触发假通过或裸抛 FileNotFoundError
    if len(golden_data) == 0:
        print(f"[ERROR] golden file is empty: {golden_bin}")
        accuracy_result[str(bin_rel_path)] = False
        continue
    if not op_out_bin.is_file():
        print(f"[ERROR] missing output file: {op_out_bin}")
        accuracy_result[str(bin_rel_path)] = False
        continue
    # 保留按 golden 长度定长前缀读取以兼容预分配 buffer 样例，使用 with 显式释放文件句柄
    with op_out_bin.open("rb") as f:
        op_out_valid_data = f.read(len(golden_data))
    accuracy_result[str(bin_rel_path)] = (
        len(op_out_valid_data) == len(golden_data) and golden_data == op_out_valid_data
    )

print('accuracy result:')
pprint(accuracy_result)
print()
if accuracy_result and all(accuracy_result.values()):
    print("accuracy test success.")
else:
    print("accuracy test fail: mismatched output or no golden files.")
    sys.exit(1)