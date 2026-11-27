# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Optional CPU packing microbenchmark, with byte equality as a hard gate.

Run from the repository root: python3 tests/host/benchmark_grouped_weight_nz.py
Timing is intentionally not a pytest assertion: shared-host noise must not fail CI.
"""

import argparse
import json
import logging
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from grouped_weight_nz_reference import load_generator, packer, scalar_pack

LOGGER = logging.getLogger(__name__)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows", type=int, default=1025, help="Input byte matrix rows."
    )
    parser.add_argument(
        "--cols", type=int, default=2049, help="Input byte matrix columns."
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--json", type=Path, help="Optional machine-readable result path."
    )
    args = parser.parse_args()
    if min(args.rows, args.cols, args.repeats) <= 0:
        parser.error("rows, cols and repeats must be positive")
    return args


def time_pair(calls, expected, repeats):
    timings = [[], []]
    for repeat in range(repeats):
        # Alternate order to reduce systematic warm-cache/order bias.
        order = (0, 1) if repeat % 2 == 0 else (1, 0)
        for index in order:
            start = time.perf_counter()
            result = calls[index]()
            timings[index].append(time.perf_counter() - start)
            np.testing.assert_array_equal(result, expected)
    return timings


def benchmark_case(raw, bits, trans_b, repeats):
    optimized = packer(load_generator(bits), bits, trans_b)
    expected = scalar_pack(raw, bits, trans_b)
    np.testing.assert_array_equal(optimized(raw), expected)
    scalar_times, vector_times = time_pair(
        [lambda: scalar_pack(raw, bits, trans_b), lambda: optimized(raw)],
        expected,
        repeats,
    )
    scalar_median = statistics.median(scalar_times)
    vector_median = statistics.median(vector_times)
    speedup = scalar_median / vector_median
    LOGGER.info(
        "FP%s %s: scalar=%.6fs vector=%.6fs speedup=%.1fx; byte_equal=True",
        bits,
        "ZN" if trans_b else "NZ",
        scalar_median,
        vector_median,
        speedup,
    )
    return {
        "bits": bits,
        "trans_b": trans_b,
        "input_byte_shape": list(raw.shape),
        "scalar_seconds": scalar_times,
        "vector_seconds": vector_times,
        "speedup": speedup,
        "byte_equal": True,
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    args = parse_arguments()
    raw = np.random.default_rng(42).integers(
        0, 256, (args.rows, args.cols), dtype=np.uint8
    )
    results = []
    for bits in (8, 4):
        for trans_b in (True, False):
            results.append(benchmark_case(raw, bits, trans_b, args.repeats))
    if args.json:
        report = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "scope": "CPU byte-layout packing only; excludes RNG, imports, matmul, IO and NPU.",
            "results": results,
        }
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
