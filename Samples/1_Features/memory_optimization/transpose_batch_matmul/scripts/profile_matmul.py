# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import csv as csv
import shutil
import subprocess as subprocess
import sys
import tempfile as tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


def _load_profile_runtime():
    helper_dir = Path(__file__).resolve().parent
    if not (helper_dir / "matmul_profiling.py").is_file():
        helper_dir = Path(__file__).resolve().parents[5] / "scripts"
    sys.path.insert(0, str(helper_dir))
    import matmul_profiling

    return matmul_profiling


_PROFILE_CSV = _load_profile_runtime()
_PROFILE_CONTEXT = sys.modules[__name__]


MSPROF_OUTPUT_DIR_NAME = "msprof_recommend"
MSPROF_PROF_DIR_PREFIX = "PROF_"
MSPROF_OP_SUMMARY_GLOB = "op_summary_*.csv"
EXECUTABLE_NAME = "transpose_batch_matmul"
# Keep the display order aligned with the recommendation table. The displayed
# MTE labels follow the sample's mte1/mte2 naming convention.
PROFILE_METRIC_SPECS = _PROFILE_CSV.PROFILE_METRIC_SPECS


@dataclass(frozen=True)
class MatmulShape:
    """Encapsulates the correlated matmul shape and transpose/split parameters."""

    m: int
    k: int
    n: int
    batch: int
    perm_x1: int
    perm_x2: int
    batch_split_factor: int


ProfileMetrics = _PROFILE_CSV.profile_metrics_type(__name__)


@dataclass
class ProfileResult:
    """Execution record for the single transpose_batch_matmul kernel."""

    label: str
    kernel_time_us: Optional[float]
    profile_metrics: Optional[ProfileMetrics]
    return_code: int
    output: str

    @property
    def succeeded(self) -> bool:
        return (
            self.return_code == 0
            and self.kernel_time_us is not None
            and self.profile_metrics is not None
        )


def print_usage(program_name: str) -> None:
    print(f"Usage: {program_name} m k n batch [perm_x1] [perm_x2] [batch_split_factor]")
    print("Args:")
    print("  m: row of matrix A (M dimension)")
    print("  k: shared dimension of A and B")
    print("  n: col of matrix B (N dimension)")
    print("  batch: batch dimension")
    print(
        "  perm_x1: 0=[0, 1, 2] (no transpose), 1=[1, 0, 2] (batch-M swap), default=1"
    )
    print("  perm_x2: 0=[0, 1, 2] (no transpose), 1=[0, 2, 1] (B K-N swap), default=0")
    print("  batch_split_factor: 1=no split, >1=split batch, default=1")
    print(f"Example: {program_name} 32 512 128 16 1 0 1")
    print(f"Example: {program_name} 32 512 128 16 1 0 4")


def parse_positive_int(arg: str, name: str) -> int:
    if not arg.lstrip("-").isdigit():
        raise ValueError(f"{name} must be an integer")
    value = int(arg)
    if value <= 0:
        raise ValueError(f"{name} must be greater than 0")
    return value


def parse_arguments(argv: List[str]) -> Optional[MatmulShape]:
    if len(argv) >= 2 and argv[1] in ("-h", "--help"):
        print_usage(Path(argv[0]).name)
        return None
    if len(argv) < 5:
        raise ValueError("Expected at least 4 arguments: m k n batch")

    m = parse_positive_int(argv[1], "m")
    k = parse_positive_int(argv[2], "k")
    n = parse_positive_int(argv[3], "n")
    batch = parse_positive_int(argv[4], "batch")
    perm_x1 = int(argv[5]) if len(argv) > 5 else 1
    perm_x2 = int(argv[6]) if len(argv) > 6 else 0
    batch_split_factor = int(argv[7]) if len(argv) > 7 else 1

    if perm_x1 not in (0, 1):
        raise ValueError("perm_x1 must be 0 or 1")
    if perm_x2 not in (0, 1):
        raise ValueError("perm_x2 must be 0 or 1")
    if batch_split_factor < 1 or batch % batch_split_factor != 0:
        raise ValueError("batch_split_factor must be >= 1 and divide batch")

    return MatmulShape(m, k, n, batch, perm_x1, perm_x2, batch_split_factor)


read_command_log = _PROFILE_CSV.read_command_log


format_command_output = _PROFILE_CSV.format_command_output


def cleanup_msprof_output_dir(msprof_output_dir: Path) -> None:
    # Recommendation only needs profiling artifacts transiently, so always
    # clean the output directory before returning control to the user.
    if msprof_output_dir.exists():
        shutil.rmtree(msprof_output_dir, ignore_errors=True)


def list_prof_directories(msprof_output_dir: Path) -> set[Path]:
    return _PROFILE_CSV.list_prof_directories(msprof_output_dir, MSPROF_PROF_DIR_PREFIX)


def resolve_latest_prof_directory(msprof_output_dir: Path) -> Path:
    return _PROFILE_CSV.select_latest_prof_directory(
        msprof_output_dir,
        list_prof_directories(msprof_output_dir),
        MSPROF_PROF_DIR_PREFIX,
    )


def resolve_op_summary_csv(prof_dir: Path) -> Path:
    return _PROFILE_CSV.resolve_op_summary_csv(prof_dir, MSPROF_OP_SUMMARY_GLOB)


def parse_metric_value(
    raw_value: Optional[str], column_name: str, csv_path: Path
) -> float:
    return _PROFILE_CSV.parse_metric_value(raw_value, column_name, csv_path)


def parse_profile_metrics_from_csv(csv_path: Path) -> ProfileMetrics:
    return ProfileMetrics(
        **_PROFILE_CSV.profile_metric_values(_PROFILE_CONTEXT, csv_path)
    )


def run_with_msprof(
    script_dir: Path, executable_path: Path, shape: MatmulShape
) -> ProfileMetrics:
    return _PROFILE_CSV.profile_with_msprof(
        _PROFILE_CONTEXT,
        script_dir,
        executable_path,
        (
            shape.m,
            shape.k,
            shape.n,
            shape.batch,
            shape.perm_x1,
            shape.perm_x2,
            shape.batch_split_factor,
        ),
        output_dir=script_dir / MSPROF_OUTPUT_DIR_NAME / executable_path.stem,
    )


def run_profile(script_dir: Path, shape: MatmulShape) -> ProfileResult:
    # Each candidate executable is profiled against the same generated input so
    # the ranking compares kernel time under identical data and shape conditions.
    executable_path = script_dir / EXECUTABLE_NAME
    if not executable_path.exists():
        raise FileNotFoundError(f"Executable not found in {executable_path}")
    return _PROFILE_CSV.result_from_profile(
        ProfileResult,
        run_with_msprof,
        (script_dir, executable_path, shape),
        label=EXECUTABLE_NAME,
    )


format_metric_cell = _PROFILE_CSV.format_metric_cell


build_ascii_table = _PROFILE_CSV.build_ascii_table


def print_profile_table(result: ProfileResult, shape: MatmulShape) -> None:
    headers = ["shape"] + [
        display_name for _field_name, display_name, _column_name in PROFILE_METRIC_SPECS
    ]
    shape_label = (
        f"m={shape.m},k={shape.k},n={shape.n},b={shape.batch},"
        f"px1={shape.perm_x1},px2={shape.perm_x2},bsf={shape.batch_split_factor}"
    )
    if result.profile_metrics is None:
        raise ValueError(f"Profile metrics are missing for {result.label}")
    metric_row = [shape_label]
    for field_name, _display_name, _column_name in PROFILE_METRIC_SPECS:
        metric_row.append(
            format_metric_cell(getattr(result.profile_metrics, field_name))
        )

    print("\n[Profile Breakdown]")
    for line in build_ascii_table(
        headers, [metric_row], right_aligned_columns=set(range(1, len(headers)))
    ):
        print(line)


def main(argv: List[str]) -> int:
    try:
        shape = parse_arguments(argv)
    except ValueError as error:
        print(f"ERROR: {error}")
        print_usage(Path(argv[0]).name)
        return 1

    if shape is None:
        return 0

    script_dir = Path(__file__).resolve().parent
    msprof_output_dir = script_dir / MSPROF_OUTPUT_DIR_NAME

    try:
        result = run_profile(script_dir, shape)
        if not result.succeeded:
            print(f"ERROR: Profiling failed for {result.label}")
            print(result.output)
            return 1
        print_profile_table(result, shape)
        print(f"\nKernel time: {result.kernel_time_us:.3f} us")
        return 0
    finally:
        cleanup_msprof_output_dir(msprof_output_dir)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
