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

import argparse
import logging
import sys
import numpy as np
import en_dtypes

ERROR_TOL = 1e-3
data_type = en_dtypes.hifloat8
LOGGER = logging.getLogger(__name__)

def verify_result(output, golden):
    # 1ulp对比方式
    output = np.fromfile(output, dtype=data_type).view(np.int8)
    golden = np.fromfile(golden, dtype=data_type).view(np.int8)
    if output.size != golden.size:
        LOGGER.error("size mismatch: output=%d, golden=%d", output.size, golden.size)
        return False
    if golden.size == 0:
        LOGGER.error("HIF8 comparison requires at least one value.")
        return False
    # HIF8 encodings are bytes, but the signed difference can exceed int8.
    diff_results = np.abs(np.subtract(output, golden, dtype=np.int16))
    diff_indices = np.where(diff_results > 1)[0]

    npu_nan, golden_nan = np.isnan(output), np.isnan(golden)
    diff_nan = np.logical_and(npu_nan, golden_nan)
    both_nan_idx = np.where(diff_nan)
    diff_indices = np.setdiff1d(diff_indices, both_nan_idx)

    for index in range(len(diff_indices)):
        real_index = diff_indices[index]
        golden_data = golden[real_index]
        output_data = output[real_index]
        LOGGER.info(
            "data index: %06d, expected code: %d, actual code: %d, code difference: %d",
            real_index,
            golden_data,
            output_data,
            diff_results[real_index],
        )
        if index == 100:
            break
    LOGGER.info("golden_data :  %s", golden)
    LOGGER.info("output :  %s", output)
    error_ratio = float(diff_indices.size) / golden.size
    LOGGER.info("error ratio: %.4f, tolerance: %.4f", error_ratio, ERROR_TOL)
    return error_ratio <= ERROR_TOL


def main():
    logging.basicConfig(format="%(message)s", level=logging.INFO, stream=sys.stdout)
    parser = argparse.ArgumentParser(description="Compare the HIF8 sample output and reference.")
    parser.add_argument("output", help="path to the HIF8 sample output file")
    parser.add_argument("golden", help="path to the reference HIF8 file")
    args = parser.parse_args()

    try:
        passed = verify_result(args.output, args.golden)
    except OSError as error:
        LOGGER.error("Could not read HIF8 input: %s", error)
        return 1
    if not passed:
        LOGGER.error("[ERROR] result error")
        return 1
    LOGGER.info("test pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
