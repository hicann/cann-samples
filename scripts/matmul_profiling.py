# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Shared profiling infrastructure for independently installed matmul samples."""

import csv
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, make_dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, List, NamedTuple, Optional, Sequence, TextIO, Tuple


def write_cli_line(message: object = "", *, stream: Optional[TextIO] = None) -> None:
    """Emit the command-line protocol without routing it through diagnostic logs."""
    output = sys.stdout if stream is None else stream
    output.write(str(message))
    output.write("\n")


class MatmulArguments(NamedTuple):
    m: int
    k: int
    n: int
    trans_a: int | bool
    trans_b: int | bool
    print_target_only: bool


PROFILE_METRIC_SPECS = (
    ("kernel_time_us", "kernel(us)", "Task Duration(us)"),
    ("mac_time_us", "mac(us)", "aic_mac_time(us)"),
    ("scalar_time_us", "scalar(us)", "aic_scalar_time(us)"),
    ("mte1_time_us", "mte1(us)", "aic_mte1_time(us)"),
    ("mte2_time_us", "mte2(us)", "aic_mte2_time(us)"),
    ("fixpipe_time_us", "fixpipe(us)", "aic_fixpipe_time(us)"),
    ("icache_miss_rate", "icache_miss(%)", "aic_icache_miss_rate"),
)


def profile_metrics_type(module_name: str) -> type:
    """Create each recommender's public frozen type from the shared field schema."""
    return make_dataclass(
        "ProfileMetrics",
        [
            (field_name, float)
            for field_name, _display_name, _column_name in PROFILE_METRIC_SPECS
        ],
        namespace={
            "__module__": module_name,
            "__doc__": "Performance fields extracted from one op_summary row.",
        },
        frozen=True,
    )


def list_prof_directories(msprof_output_dir: Path, prefix: str) -> set[Path]:
    """Enumerate profiling directories without sharing artifacts across variants."""
    if not msprof_output_dir.exists():
        return set()

    return {
        entry.resolve()
        for entry in msprof_output_dir.iterdir()
        if entry.is_dir() and entry.name.startswith(prefix)
    }


def select_latest_prof_directory(
    msprof_output_dir: Path, prof_dirs: set[Path], prefix: str
) -> Path:
    """Select the newest run from the caller's profiling-directory enumeration."""
    if not prof_dirs:
        raise FileNotFoundError(
            f"No {prefix}* directory was generated under {msprof_output_dir}"
        )

    return max(prof_dirs, key=lambda entry: entry.stat().st_mtime_ns)


def resolve_op_summary_csv(prof_dir: Path, csv_glob: str) -> Path:
    """Locate the latest op_summary CSV within a recipe profiling directory."""
    profiler_output_dir = prof_dir / "mindstudio_profiler_output"
    if not profiler_output_dir.is_dir():
        raise FileNotFoundError(
            f"mindstudio_profiler_output was not found in {prof_dir}"
        )

    csv_files = sorted(
        profiler_output_dir.glob(csv_glob),
        key=lambda entry: entry.stat().st_mtime_ns,
        reverse=True,
    )
    if not csv_files:
        raise FileNotFoundError(
            f"No {csv_glob} file was found in {profiler_output_dir}"
        )
    return csv_files[0]


def parse_metric_value(
    raw_value: Optional[str],
    column_name: str,
    csv_path: Path,
    *,
    require_non_negative: bool = False,
) -> float:
    if raw_value is None:
        raise ValueError(f"{column_name} column was not found in {csv_path}")
    normalized_value = raw_value.strip().replace(",", "")
    is_percentage = column_name == "aic_icache_miss_rate" and normalized_value.endswith(
        "%"
    )
    if column_name == "aic_icache_miss_rate":
        normalized_value = normalized_value.rstrip("%")
    if not normalized_value:
        raise ValueError(f"{column_name} is empty in {csv_path}")
    try:
        value = float(normalized_value)
    except ValueError as error:
        raise ValueError(
            f"Failed to parse {column_name} value '{raw_value}' from {csv_path}"
        ) from error
    if require_non_negative and (not math.isfinite(value) or value < 0):
        raise ValueError(
            f"Invalid {column_name} in {csv_path}: expected a finite, non-negative value"
        )
    return value / 100.0 if is_percentage else value


def read_profile_rows(
    csv_path: Path, *, first_only: bool = False, skip_warmup: bool = False
) -> list[dict]:
    """Read records without changing the profiler CSV or its error context."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        header = reader.fieldnames
        rows = [next(reader, None)] if first_only else list(reader)

    if not header:
        raise ValueError(f"CSV header is missing in {csv_path}")
    if skip_warmup:
        measured_rows = [row for row in rows if row and row.get("Task Duration(us)")]
        if len(measured_rows) < 2:
            raise ValueError(
                f"CSV requires warmup and measured kernel rows in {csv_path}"
            )
        return [measured_rows[1]]
    if not rows or not rows[0]:
        raise ValueError(f"CSV data row is missing in {csv_path}")
    return rows


def metric_values_from_row(
    profile_row: dict,
    csv_path: Path,
    metric_specs: Sequence[Tuple[str, str, str]],
    parse_value: Callable[[Optional[str], str, Path], float],
) -> dict[str, float]:
    """Map each recommender's schema to its displayed units."""
    metric_values = {
        field_name: parse_value(profile_row.get(column_name), column_name, csv_path)
        for field_name, _display_name, column_name in metric_specs
    }
    metric_values["icache_miss_rate"] *= 100.0
    return metric_values


def format_metric_cell(value: float) -> str:
    return f"{value:.3f}"


def build_ascii_table(
    headers: List[str], rows: List[List[str]], right_aligned_columns: set[int]
) -> List[str]:
    widths = []
    for column_index, header in enumerate(headers):
        column_values = [row[column_index] for row in rows]
        widths.append(max(len(header), *(len(value) for value in column_values)))

    def format_row(row: List[str]) -> str:
        cells = []
        for column_index, value in enumerate(row):
            width = widths[column_index]
            if column_index in right_aligned_columns:
                cells.append(f" {value.rjust(width)} ")
            else:
                cells.append(f" {value.ljust(width)} ")
        return "|" + "|".join(cells) + "|"

    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    header_separator = "+" + "+".join("=" * (width + 2) for width in widths) + "+"
    lines = [border, format_row(headers), header_separator]
    for row in rows:
        lines.append(format_row(row))
    lines.append(border)
    return lines


def parse_positive_uint64(arg: str, name: str) -> int:
    if not arg.isdigit():
        raise ValueError(f"{name} must be a positive integer")
    value = int(arg)
    if value <= 0:
        raise ValueError(f"{name} must be greater than 0")
    return value


def parse_binary_flag(arg: str, name: str) -> int:
    normalized_arg = arg.lower()
    if normalized_arg in ("0", "false", "f"):
        return 0
    if normalized_arg in ("1", "true", "t"):
        return 1
    raise ValueError(f"{name} must be one of: 0/1/true/false/t/f")


def print_quant_usage(program_name: str) -> None:
    write_cli_line(f"Usage: {program_name} m k n [transA transB] [--print-target]")
    write_cli_line("Args:")
    write_cli_line("  m: row of matrix A")
    write_cli_line("  k: shared dimension of A and B")
    write_cli_line("  n: col of matrix B")
    write_cli_line(
        "  transA: whether matrix A is transposed (0/1/true/false/t/f), default false"
    )
    write_cli_line(
        "  transB: whether matrix B is transposed (0/1/true/false/t/f), default true"
    )
    write_cli_line("Options:")
    write_cli_line("  --print-target: print only the recommended executable name")
    write_cli_line(f"Example: {program_name} 16 2048 16384 0 1")


DEFAULT_RANKING_NOTE = (
    "Note: Only algorithms that support the current shape are listed."
)
_COLLECTION_FAILED = object()
_PREPARATION_FAILED = object()
_HELP_REQUESTED = object()


def profile_metric_values(
    caller: ModuleType,
    csv_path: Path,
    *,
    skip_warmup: bool = False,
    row_selector: Optional[Callable] = None,
    finite_icache: bool = False,
) -> dict[str, float]:
    """Read metrics using the entry point's schema and overridable parser."""
    rows = read_profile_rows(
        csv_path,
        first_only=not skip_warmup and row_selector is None,
        skip_warmup=skip_warmup,
    )
    profile_row = row_selector(rows, csv_path) if row_selector else rows[0]
    values = metric_values_from_row(
        profile_row, csv_path, caller.PROFILE_METRIC_SPECS, caller.parse_metric_value
    )
    icache_rate = values.get("icache_miss_rate")
    if finite_icache and (icache_rate is None or not math.isfinite(icache_rate)):
        raise ValueError(
            f"Invalid aic_icache_miss_rate in {csv_path}: expected a finite, non-negative percentage"
        )
    return values


def select_profile_row(
    rows: List[dict], csv_path: Path, column_name: str, run_index: int
) -> dict:
    """Select a measured kernel row without hiding empty or absent durations."""
    kernel_rows = []
    for row in rows:
        duration = row.get(column_name)
        if duration is not None and str(duration).strip():
            kernel_rows.append(row)
    required_rows = run_index + 1
    if len(kernel_rows) < required_rows:
        raise ValueError(
            f"Expected at least {required_rows} rows with {column_name} in {csv_path}, "
            f"but found {len(kernel_rows)}."
        )
    return kernel_rows[run_index]


def profile_with_msprof(
    caller: ModuleType,
    script_dir: Path,
    executable_path: Path,
    arguments: Sequence[object],
    *,
    output_dir: Optional[Path] = None,
) -> Any:
    """Execute and parse one run while retaining the sample's live callbacks."""
    if output_dir is None:
        output_dir = caller.resolve_candidate_msprof_output_dir(
            script_dir, executable_path
        )
    caller.cleanup_msprof_output_dir(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    command = ["msprof", f"--output={output_dir}", f"./{executable_path.name}"]
    command.extend(str(argument) for argument in arguments)
    with caller.tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as log_file:
        result = caller.subprocess.run(
            command,
            cwd=script_dir,
            text=True,
            stdout=log_file,
            stderr=caller.subprocess.STDOUT,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                caller.format_command_output(
                    "[msprof]", caller.read_command_log(log_file)
                )
            )
        try:
            prof_dir = caller.resolve_latest_prof_directory(output_dir)
            csv_path = caller.resolve_op_summary_csv(prof_dir)
            return caller.parse_profile_metrics_from_csv(csv_path)
        except Exception as error:
            output = caller.format_command_output(
                "[msprof]", caller.read_command_log(log_file)
            )
            raise RuntimeError(f"{output}\n[msprof parse error]\n{error}") from error


def result_from_profile(
    result_type: Callable, profile_callback: Callable, arguments: tuple, **fields
) -> Any:
    """Capture a profiling failure in the caller's existing result record."""
    try:
        profile_metrics = profile_callback(*arguments)
        kernel_time_us = profile_metrics.kernel_time_us
        output = ""
        return_code = 0
    except Exception as error:
        kernel_time_us = None
        profile_metrics = None
        if isinstance(error, FileNotFoundError) and error.filename == "msprof":
            output = (
                "msprof startup: msprof was not found; check that the CANN Toolkit "
                "environment is initialized and msprof is on PATH."
            )
        else:
            output = str(error)
        return_code = 1
    return result_type(
        **fields,
        kernel_time_us=kernel_time_us,
        profile_metrics=profile_metrics,
        return_code=return_code,
        output=output,
    )


def run_candidate(
    caller: ModuleType,
    script_dir: Path,
    candidate: Any,
    arguments: Sequence[object],
) -> Any:
    """Keep executable lookup outside the original profiling error boundary."""
    executable_path = caller.resolve_executable(script_dir, candidate.executable_name)
    return result_from_profile(
        caller.CandidateResult,
        caller.run_candidate_with_msprof,
        (script_dir, executable_path, *arguments),
        label=candidate.label,
        executable_path=executable_path,
    )


def get_ranked_results(results: List[Any]) -> List[Any]:
    compatible = []
    for result in results:
        if result.succeeded:
            compatible.append(result)
    return sorted(
        compatible,
        key=lambda item: item.kernel_time_us
        if item.kernel_time_us is not None
        else float("inf"),
    )


def print_profile_table(
    caller: ModuleType, results: List[Any], label: str = "candidate"
) -> None:
    headers = [label] + [display for _, display, _ in caller.PROFILE_METRIC_SPECS]
    rows = []
    for result in results:
        if result.profile_metrics is None:
            raise ValueError(f"Profile metrics are missing for {label} {result.label}")
        row = [result.label]
        for field, _, _ in caller.PROFILE_METRIC_SPECS:
            row.append(
                caller.format_metric_cell(getattr(result.profile_metrics, field))
            )
        rows.append(row)
    write_cli_line("\n[Profile Breakdown]")
    for line in caller.build_ascii_table(
        headers, rows, right_aligned_columns=set(range(1, len(headers)))
    ):
        write_cli_line(line)


def format_candidate_failure(result: Any) -> str:
    output = result.output.strip()
    if output.startswith("msprof startup:"):
        return output
    if not output:
        return f"candidate execution: no diagnostic output (exit code {result.return_code})"

    if "[msprof parse error]" in output:
        stage = "profile output parsing"
    elif output.startswith("[msprof]"):
        stage = "msprof execution"
    else:
        stage = "candidate execution"

    details = [line.strip() for line in output.splitlines() if line.strip()]
    reason = details[-1]
    if len(reason) > 240:
        reason = f"{reason[:237]}..."
    return f"{stage}: {reason}"


def print_ranking(
    caller: ModuleType,
    results: List[Any],
    *,
    note: str = DEFAULT_RANKING_NOTE,
    rank_results: Optional[Callable] = None,
) -> None:
    ranked = rank_results(results) if rank_results else get_ranked_results(results)
    write_cli_line("\n[Recommended Algorithm Ranking]")
    if not ranked:
        write_cli_line("  No candidate completed profiling for the current shape.")
        if results:
            write_cli_line("  Candidate failures:")
            for result in results:
                write_cli_line(
                    f"  - {result.label}: {format_candidate_failure(result)}"
                )
        return
    for index, result in enumerate(ranked, start=1):
        write_cli_line(f"  {index}. {result.label}")
    caller.print_profile_table(ranked)
    write_cli_line(note)


def collect_input_candidates(
    caller: ModuleType, script_dir: Path, arguments: tuple, candidates: List[Any]
) -> Any:
    try:
        caller.generate_input(script_dir, *arguments)
    except Exception as error:
        write_cli_line(f"ERROR: {error}")
        return _COLLECTION_FAILED
    return [
        caller.run_candidate(script_dir, candidate, *arguments)
        for candidate in candidates
    ]


def prepare_weight_candidates(
    caller: ModuleType, script_dir: Path, candidates: List[Any]
) -> Any:
    groups = caller.partition_candidates(candidates)
    if groups[1] and not (script_dir / "gen_data_weight_nz.py").exists():
        write_cli_line(
            f"ERROR: gen_data_weight_nz.py is required for *_weight_nz executables (missing in {script_dir})."
        )
        return _PREPARATION_FAILED
    return groups


def collect_grouped_candidates(
    caller: ModuleType, script_dir: Path, arguments: tuple, groups: tuple
) -> Any:
    try:
        return caller.collect_benchmark_results(script_dir, *arguments, *groups)
    except Exception as error:
        write_cli_line(f"ERROR: {error}")
        return _COLLECTION_FAILED


def _prepare_recommendation(
    caller: ModuleType,
    argv: List[str],
    target_flag: bool,
    prepare_candidates: Optional[Callable],
) -> Any:
    try:
        parsed = caller.parse_arguments(argv)
    except ValueError as error:
        write_cli_line(f"ERROR: {error}")
        caller.print_usage(Path(argv[0]).name)
        return _PREPARATION_FAILED
    if parsed is None:
        return _HELP_REQUESTED
    arguments = parsed[:-1] if target_flag else parsed
    print_target_only = parsed[-1] if target_flag else False
    script_dir = Path(caller.__file__).resolve().parent
    output_dir = script_dir / caller.MSPROF_OUTPUT_DIR_NAME
    candidates = caller.discover_candidates(script_dir)
    if not candidates:
        write_cli_line(f"ERROR: No executable files were found in {script_dir}")
        return _PREPARATION_FAILED
    prepared = (
        prepare_candidates(caller, script_dir, candidates)
        if prepare_candidates
        else candidates
    )
    if prepared is _PREPARATION_FAILED:
        return _PREPARATION_FAILED
    return script_dir, output_dir, arguments, prepared, print_target_only


def _finish_recommendation(
    caller: ModuleType,
    results: List[Any],
    print_target_only: bool,
    target_flag: bool,
    announce_target: bool,
) -> int:
    if not target_flag:
        caller.print_ranking(results)
        return 0 if any(result.succeeded for result in results) else 1
    ranked = caller.get_ranked_results(results)
    if print_target_only:
        if not ranked:
            write_cli_line(
                "ERROR: No compatible algorithm found for the current shape.",
                stream=caller.sys.stderr if announce_target else None,
            )
            return 1
        best = ranked[0]
        if announce_target:
            write_cli_line(
                f"[recommend] Best algorithm for this shape (shortest msprof kernel time): {best.label}",
                stream=caller.sys.stderr,
            )
        write_cli_line(best.label)
        return 0
    caller.print_ranking(results)
    return 0 if ranked else 1


def recommendation_main(
    caller: ModuleType,
    argv: List[str],
    *,
    target_flag: bool = False,
    prepare_candidates: Optional[Callable] = None,
    collect_results: Optional[Callable] = None,
    announce_target: bool = False,
) -> int:
    """Coordinate profiling through the entry point's live, local callbacks."""
    run = _prepare_recommendation(caller, argv, target_flag, prepare_candidates)
    if run is _HELP_REQUESTED:
        return 0
    if run is _PREPARATION_FAILED:
        return 1
    script_dir, output_dir, arguments, prepared, print_target_only = run
    try:
        if collect_results:
            results = collect_results(caller, script_dir, arguments, prepared)
        else:
            results = [
                caller.run_candidate(script_dir, candidate, *arguments)
                for candidate in prepared
            ]
        if results is _COLLECTION_FAILED:
            return 1
        return _finish_recommendation(
            caller, results, print_target_only, target_flag, announce_target
        )
    finally:
        caller.cleanup_msprof_output_dir(output_dir)


def parse_quant_arguments(
    caller: ModuleType, argv: List[str], *, validate_shape=None
) -> Optional[MatmulArguments]:
    if len(argv) >= 2 and argv[1] in ("-h", "--help"):
        return None
    print_target_only = False
    positional = []
    for argument in argv[1:]:
        if argument == "--print-target":
            print_target_only = True
            continue
        if argument.startswith("-"):
            raise ValueError(f"Unknown option: {argument}")
        positional.append(argument)
    if len(positional) not in (3, 5):
        raise ValueError("Expected arguments: m k n [transA transB]")
    m = caller.parse_positive_uint64(positional[0], "m")
    k = caller.parse_positive_uint64(positional[1], "k")
    n = caller.parse_positive_uint64(positional[2], "n")
    trans_a, trans_b = 0, 1
    if len(positional) == 5:
        trans_a = caller.parse_binary_flag(positional[3], "transA")
        trans_b = caller.parse_binary_flag(positional[4], "transB")
    if validate_shape:
        validate_shape(m, k, n, trans_a, trans_b)
    return MatmulArguments(m, k, n, trans_a, trans_b, print_target_only)


def resolve_executable(script_dir: Path, executable_name: str) -> Path:
    # Support both Windows (`.exe`) and POSIX executable layouts so the same
    # recommendation script works in different sample environments.
    direct_path = script_dir / executable_name
    if direct_path.exists():
        return direct_path

    windows_path = script_dir / f"{executable_name}.exe"
    if windows_path.exists():
        return windows_path

    raise FileNotFoundError(f"Executable not found: {executable_name}")


def read_command_log(log_file) -> str:
    log_file.seek(0)
    return log_file.read().strip()


def format_command_output(prefix: str, raw_output: str) -> str:
    if not raw_output:
        return prefix
    return f"{prefix}\n{raw_output}"


def resolve_gen_data_script(script_dir: Path) -> Path:
    # The installed recommendation helper expects `gen_data.py` to be colocated
    # with the candidate executables so every tool sees the same input/output layout.
    script_path = script_dir / "gen_data.py"
    if script_path.exists():
        return script_path

    raise FileNotFoundError(f"gen_data.py was not found in {script_dir}")


def print_basic_usage(program_name: str) -> None:
    write_cli_line(f"Usage: {program_name} m k n")
    write_cli_line("Args:")
    write_cli_line("  m: row of matrix A")
    write_cli_line("  k: shared dimension of A and B")
    write_cli_line("  n: col of matrix B")
    write_cli_line(f"Example: {program_name} 1024 4096 2048")


def parse_basic_arguments(
    caller: ModuleType, argv: List[str]
) -> Optional[tuple[int, int, int]]:
    if len(argv) >= 2 and argv[1] in ("-h", "--help"):
        return None
    if len(argv) != 4:
        raise ValueError("Expected exactly 3 arguments: m k n")

    m = caller.parse_positive_uint64(argv[1], "m")
    k = caller.parse_positive_uint64(argv[2], "k")
    n = caller.parse_positive_uint64(argv[3], "n")
    return m, k, n


def discover_candidates(caller: ModuleType, script_dir: Path) -> List[Any]:
    candidates: List[Any] = []
    seen_names = set()
    script_stem = Path(caller.__file__).stem

    # Treat every executable in the install directory as a candidate so newly
    # added algorithms are picked up without editing this helper again.
    for entry in sorted(script_dir.iterdir(), key=lambda item: item.name):
        if not entry.is_file():
            continue

        is_windows_executable = entry.suffix.lower() == ".exe"
        is_posix_executable = entry.suffix == "" and caller.os.access(
            entry, caller.os.X_OK
        )
        if not (is_windows_executable or is_posix_executable):
            continue

        executable_name = entry.stem if is_windows_executable else entry.name
        if executable_name == script_stem:
            continue
        if executable_name in seen_names:
            continue

        label = executable_name
        candidates.append(
            caller.Candidate(label=label, executable_name=executable_name)
        )
        seen_names.add(executable_name)

    return candidates


def print_float_usage(program_name: str) -> None:
    write_cli_line(f"Usage: {program_name} m k n [transA transB] [--print-target]")
    write_cli_line("Args:")
    write_cli_line("  m: row of matrix A")
    write_cli_line("  k: col of matrix A")
    write_cli_line("  n: col of matrix B")
    write_cli_line("  transA: transdata of matrix A (optional, default: false)")
    write_cli_line("  transB: transdata of matrix B (optional, default: true)")
    write_cli_line("Options:")
    write_cli_line("  --print-target: print only the recommended executable name")
    write_cli_line(f"Example: {program_name} 100 50 200")
    write_cli_line(f"Example: {program_name} 100 50 200 false true")


def parse_positive_uint32(arg: str, name: str) -> int:
    if not arg.isdigit():
        raise ValueError(f"{name} must be a positive integer")
    value = int(arg)
    if value <= 0:
        raise ValueError(f"{name} must be greater than 0")
    if value > 4294967295:
        raise ValueError(f"{name} must not exceed UINT32_MAX")
    return value


def parse_transpose_flag(value: str, name: str) -> bool:
    normalized = value.lower()
    if normalized in ("1", "true", "t"):
        return True
    if normalized in ("0", "false", "f"):
        return False
    raise ValueError(f"{name} must be one of: 0/1/true/false/t/f")


def parse_float_arguments(
    caller: ModuleType, argv: List[str]
) -> Optional[MatmulArguments]:
    if len(argv) >= 2 and argv[1] in ("-h", "--help"):
        return None

    print_target_only = False
    positional: List[str] = []
    for arg in argv[1:]:
        if arg == "--print-target":
            print_target_only = True
            continue
        if arg.startswith("-"):
            raise ValueError(f"Unknown option: {arg}")
        positional.append(arg)

    if len(positional) != 3 and len(positional) != 5:
        raise ValueError(
            "Expected exactly 3 arguments: m k n, or 5 arguments: m k n transA transB"
        )

    m = caller.parse_positive_uint64(positional[0], "m")
    k = caller.parse_positive_uint64(positional[1], "k")
    n = caller.parse_positive_uint64(positional[2], "n")

    if len(positional) == 5:
        trans_a = caller.parse_transpose_flag(positional[3], "transA")
        trans_b = caller.parse_transpose_flag(positional[4], "transB")
    else:
        trans_a = False
        trans_b = True

    return MatmulArguments(m, k, n, trans_a, trans_b, print_target_only)


@dataclass(frozen=True)
class ProfileOptions:
    kind: str
    strict_metrics: bool = False
    measured_row: bool = False
    first_row_callback: bool = False


def _candidate_succeeded(result) -> bool:
    return (
        result.return_code == 0
        and result.kernel_time_us is not None
        and result.profile_metrics is not None
    )


def _candidate_types(module_name: str, metrics: type) -> tuple[type, type]:
    candidate = make_dataclass(
        "Candidate",
        [("label", str), ("executable_name", str)],
        namespace={"__module__": module_name},
        frozen=True,
    )
    result = make_dataclass(
        "CandidateResult",
        [
            ("label", str),
            ("executable_path", Path),
            ("kernel_time_us", Optional[float]),
            ("profile_metrics", Optional[metrics]),
            ("return_code", int),
            ("output", str),
        ],
        namespace={
            "__module__": module_name,
            "succeeded": property(_candidate_succeeded),
        },
    )
    return candidate, result


class ProfileRuntime:
    """Bind one entrypoint to shared mechanics while resolving callbacks live."""

    def __init__(self, caller: ModuleType, options: ProfileOptions):
        self.caller = caller
        self.options = options

    @staticmethod
    def resolve_gen_data_weight_nz_script(script_dir):
        script_path = script_dir / "gen_data_weight_nz.py"
        if script_path.exists():
            return script_path
        raise FileNotFoundError(f"gen_data_weight_nz.py was not found in {script_dir}")

    def parse_arguments(self, argv):
        if self.options.kind == "float":
            parsed = parse_float_arguments(self.caller, argv)
        elif self.options.kind == "quant":
            parsed = parse_quant_arguments(
                self.caller,
                argv,
                validate_shape=getattr(self.caller, "validate_fp4_pack_shapes", None),
            )
        else:
            parsed = parse_basic_arguments(self.caller, argv)
        if parsed is None:
            self.caller.print_usage(Path(argv[0]).name)
        return parsed

    def discover_candidates(self, script_dir):
        return discover_candidates(self.caller, script_dir)

    def cleanup_msprof_output_dir(self, output_dir):
        if output_dir.exists():
            if self.options.kind == "basic":
                self.caller.shutil.rmtree(output_dir, ignore_errors=True)
            else:
                self.caller.shutil.rmtree(output_dir)

    def list_prof_directories(self, output_dir):
        return list_prof_directories(output_dir, self.caller.MSPROF_PROF_DIR_PREFIX)

    def resolve_latest_prof_directory(self, output_dir):
        return select_latest_prof_directory(
            output_dir,
            self.caller.list_prof_directories(output_dir),
            self.caller.MSPROF_PROF_DIR_PREFIX,
        )

    def resolve_op_summary_csv(self, prof_dir):
        return resolve_op_summary_csv(prof_dir, self.caller.MSPROF_OP_SUMMARY_GLOB)

    def parse_metric_value(self, raw_value, column_name, csv_path):
        return parse_metric_value(
            raw_value,
            column_name,
            csv_path,
            require_non_negative=self.options.strict_metrics,
        )

    def select_profile_row(self, rows, csv_path):
        return select_profile_row(
            rows,
            csv_path,
            self.caller.KERNEL_TIME_COLUMN,
            self.caller.PROFILING_KERNEL_RUN_INDEX,
        )

    def parse_profile_metrics_from_csv(self, csv_path):
        if self.options.first_row_callback:
            row = self.caller.read_first_profile_row(csv_path)
            values = metric_values_from_row(
                row,
                csv_path,
                self.caller.PROFILE_METRIC_SPECS,
                self.caller.parse_metric_value,
            )
        else:
            selector = (
                self.caller.select_profile_row if self.options.measured_row else None
            )
            values = profile_metric_values(
                self.caller,
                csv_path,
                skip_warmup=self.options.kind == "float",
                row_selector=selector,
                finite_icache=self.options.strict_metrics,
            )
        return self.caller.ProfileMetrics(**values)

    def resolve_candidate_msprof_output_dir(self, script_dir, executable_path):
        return script_dir / self.caller.MSPROF_OUTPUT_DIR_NAME / executable_path.stem

    def run_candidate_with_msprof(self, script_dir, executable_path, *arguments):
        return profile_with_msprof(
            self.caller, script_dir, executable_path, self._arguments(arguments)
        )

    def run_candidate(self, script_dir, candidate, *arguments):
        return run_candidate(self.caller, script_dir, candidate, arguments)

    def print_profile_table(self, results):
        label = "candidate" if self.options.kind == "basic" else "algorithm"
        return print_profile_table(self.caller, results, label)

    def print_ranking(self, results):
        note = DEFAULT_RANKING_NOTE
        rank = None
        if self.options.kind == "float":
            note += "\n"
        elif self.options.kind == "quant":
            note = (
                "Note: Only algorithms that support the current shape are listed. "
                "ND-weight and NZ-weight (*_weight_nz) rows each used golden inputs from "
                "gen_data.py / gen_data_weight_nz.py respectively; kernel times are merged for comparison.\n"
            )
            rank = self.caller.get_ranked_results
        return print_ranking(self.caller, results, note=note, rank_results=rank)

    def main(self, argv):
        if self.options.kind == "quant":
            return recommendation_main(
                self.caller,
                argv,
                target_flag=True,
                prepare_candidates=prepare_weight_candidates,
                collect_results=collect_grouped_candidates,
                announce_target=True,
            )
        if self.options.kind == "float":
            return recommendation_main(
                self.caller,
                argv,
                target_flag=True,
                collect_results=collect_input_candidates,
            )
        return recommendation_main(self.caller, argv)

    def partition_candidates(self, candidates):
        nd_weight, nz_weight = [], []
        for candidate in candidates:
            destination = (
                nz_weight
                if self.caller.candidate_uses_weight_nz_layout(
                    candidate.executable_name
                )
                else nd_weight
            )
            destination.append(candidate)
        return nd_weight, nz_weight

    def generate_input(self, script_dir, *arguments):
        return self._generate_input(
            self.caller.resolve_gen_data_script(script_dir),
            self._arguments(arguments),
            "input",
        )

    def generate_input_weight_nz(self, script_dir, *arguments):
        return self._generate_input(
            self.caller.resolve_gen_data_weight_nz_script(script_dir),
            arguments,
            "NZ-weight input",
        )

    def collect_benchmark_results(self, script_dir, *arguments):
        dimensions, nd_candidates, nz_candidates = (
            arguments[:-2],
            arguments[-2],
            arguments[-1],
        )
        results = []
        if nd_candidates:
            self.caller.generate_input(script_dir, *dimensions)
            results.extend(
                self.caller.run_candidate(script_dir, candidate, *dimensions)
                for candidate in nd_candidates
            )
        if nz_candidates:
            self.caller.generate_input_weight_nz(script_dir, *dimensions)
            results.extend(
                self.caller.run_candidate(script_dir, candidate, *dimensions)
                for candidate in nz_candidates
            )
        return results

    def profile_basic(self, script_dir, executable_path, m, k, n):
        return self.run_candidate_with_msprof(script_dir, executable_path, m, k, n)

    def profile_recipe(self, script_dir, executable_path, m, k, n, trans_a, trans_b):
        return self.run_candidate_with_msprof(
            script_dir, executable_path, m, k, n, trans_a, trans_b
        )

    def candidate_basic(self, script_dir, candidate, m, k, n):
        return self.run_candidate(script_dir, candidate, m, k, n)

    def candidate_recipe(self, script_dir, candidate, m, k, n, trans_a, trans_b):
        return self.run_candidate(script_dir, candidate, m, k, n, trans_a, trans_b)

    def input_recipe(self, script_dir, m, k, n, trans_a, trans_b):
        return self.generate_input(script_dir, m, k, n, trans_a, trans_b)

    def input_weight_recipe(self, script_dir, m, k, n, trans_a, trans_b):
        return self.generate_input_weight_nz(script_dir, m, k, n, trans_a, trans_b)

    def collect_recipe(
        self, script_dir, m, k, n, trans_a, trans_b, nd_candidates, nz_candidates
    ):
        return self.collect_benchmark_results(
            script_dir, m, k, n, trans_a, trans_b, nd_candidates, nz_candidates
        )

    def _arguments(self, arguments):
        if self.options.kind == "float":
            return (*arguments[:3], *(str(value).lower() for value in arguments[3:]))
        return arguments

    def _generate_input(self, script_path, arguments, description):
        with self.caller.tempfile.TemporaryFile(
            mode="w+t", encoding="utf-8"
        ) as log_file:
            result = self.caller.subprocess.run(
                [
                    self.caller.sys.executable,
                    str(script_path),
                    *(str(v) for v in arguments),
                ],
                cwd=script_path.parent,
                text=True,
                stdout=log_file,
                stderr=self.caller.subprocess.STDOUT,
                check=False,
            )
            if result.returncode != 0:
                output = self.caller.read_command_log(log_file)
                raise RuntimeError(f"Failed to generate {description} data.\n{output}")


def candidate_uses_weight_nz_layout(executable_name: str) -> bool:
    return executable_name.endswith("_weight_nz")


def _bind_environment(caller: ModuleType) -> None:
    for name, module in {
        "csv": csv,
        "os": os,
        "shutil": shutil,
        "subprocess": subprocess,
        "sys": sys,
        "tempfile": tempfile,
        "math": math,
    }.items():
        setattr(caller, name, module)
    caller.MSPROF_OUTPUT_DIR_NAME = "msprof_recommend"
    caller.MSPROF_PROF_DIR_PREFIX = "PROF_"
    caller.MSPROF_OP_SUMMARY_GLOB = "op_summary_*.csv"
    caller.KERNEL_TIME_COLUMN = "Task Duration(us)"
    caller.PROFILING_KERNEL_RUN_INDEX = 1
    caller.PROFILE_METRIC_SPECS = PROFILE_METRIC_SPECS
    caller.ProfileMetrics = profile_metrics_type(caller.__name__)
    caller.Candidate, caller.CandidateResult = _candidate_types(
        caller.__name__, caller.ProfileMetrics
    )


def _bind_runtime_methods(caller: ModuleType, runtime: ProfileRuntime) -> None:
    for name in (
        "parse_arguments",
        "discover_candidates",
        "cleanup_msprof_output_dir",
        "list_prof_directories",
        "resolve_latest_prof_directory",
        "resolve_op_summary_csv",
        "parse_metric_value",
        "select_profile_row",
        "parse_profile_metrics_from_csv",
        "resolve_candidate_msprof_output_dir",
        "run_candidate_with_msprof",
        "run_candidate",
        "print_profile_table",
        "print_ranking",
        "main",
        "resolve_gen_data_weight_nz_script",
        "partition_candidates",
        "generate_input",
        "generate_input_weight_nz",
        "collect_benchmark_results",
    ):
        setattr(caller, name, getattr(runtime, name))


def _bind_variant_helpers(caller: ModuleType, kind: str) -> None:
    for name in (
        "resolve_executable",
        "read_command_log",
        "format_command_output",
        "resolve_gen_data_script",
        "format_metric_cell",
        "build_ascii_table",
        "get_ranked_results",
        "candidate_uses_weight_nz_layout",
        "parse_binary_flag",
    ):
        setattr(caller, name, globals()[name])
    caller.parse_positive_uint64 = (
        parse_positive_uint32 if kind == "float" else parse_positive_uint64
    )
    caller.parse_transpose_flag = parse_transpose_flag
    caller.print_usage = {
        "basic": print_basic_usage,
        "float": print_float_usage,
        "quant": print_quant_usage,
    }[kind]


def _bind_callback_signatures(
    caller: ModuleType, runtime: ProfileRuntime, kind: str
) -> None:
    if kind == "basic":
        caller.run_candidate_with_msprof = runtime.profile_basic
        caller.run_candidate = runtime.candidate_basic
    else:
        caller.run_candidate_with_msprof = runtime.profile_recipe
        caller.run_candidate = runtime.candidate_recipe
        caller.generate_input = runtime.input_recipe
        caller.generate_input_weight_nz = runtime.input_weight_recipe
        caller.collect_benchmark_results = runtime.collect_recipe


def bind_entrypoint(
    caller: ModuleType,
    kind: str,
    *,
    strict_metrics: bool = False,
    measured_row: bool = False,
    first_row_callback: bool = False,
) -> None:
    """Bind reusable mechanics while the entrypoint owns exit policy."""
    _bind_environment(caller)
    runtime = ProfileRuntime(
        caller, ProfileOptions(kind, strict_metrics, measured_row, first_row_callback)
    )
    _bind_runtime_methods(caller, runtime)
    _bind_variant_helpers(caller, kind)
    _bind_callback_signatures(caller, runtime, kind)
