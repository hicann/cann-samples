# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Compatibility exports for recipe source checkouts.

Installed recipe directories receive the standalone shared runtime under this
module's established filename, so they do not depend on another sample.
"""

__all__ = [
    "DEFAULT_RANKING_NOTE",
    "MatmulArguments",
    "PROFILE_METRIC_SPECS",
    "bind_entrypoint",
    "build_ascii_table",
    "collect_grouped_candidates",
    "collect_input_candidates",
    "discover_candidates",
    "format_command_output",
    "format_metric_cell",
    "get_ranked_results",
    "list_prof_directories",
    "metric_values_from_row",
    "parse_basic_arguments",
    "parse_binary_flag",
    "parse_metric_value",
    "parse_positive_uint64",
    "parse_quant_arguments",
    "prepare_weight_candidates",
    "print_basic_usage",
    "print_profile_table",
    "print_quant_usage",
    "print_ranking",
    "profile_metric_values",
    "profile_metrics_type",
    "profile_with_msprof",
    "read_command_log",
    "read_profile_rows",
    "recommendation_main",
    "resolve_executable",
    "resolve_gen_data_script",
    "resolve_op_summary_csv",
    "result_from_profile",
    "run_candidate",
    "select_latest_prof_directory",
    "select_profile_row",
]


import csv as csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "scripts"))
from matmul_profiling import (
    DEFAULT_RANKING_NOTE,
    PROFILE_METRIC_SPECS,
    MatmulArguments,
    bind_entrypoint,
    build_ascii_table,
    collect_grouped_candidates,
    collect_input_candidates,
    discover_candidates,
    format_command_output,
    format_metric_cell,
    get_ranked_results,
    list_prof_directories,
    metric_values_from_row,
    parse_basic_arguments,
    parse_binary_flag,
    parse_metric_value,
    parse_positive_uint64,
    parse_quant_arguments,
    prepare_weight_candidates,
    print_basic_usage,
    print_profile_table,
    print_quant_usage,
    print_ranking,
    profile_metric_values,
    profile_metrics_type,
    profile_with_msprof,
    read_command_log,
    read_profile_rows,
    recommendation_main,
    resolve_executable,
    resolve_gen_data_script,
    resolve_op_summary_csv,
    result_from_profile,
    run_candidate,
    select_latest_prof_directory,
    select_profile_row,
)
