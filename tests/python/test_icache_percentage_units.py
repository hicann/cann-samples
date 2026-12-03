# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Use complete real recommenders, actual CSV files and their displayed metric values."""

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = [
    Path("Samples/0_Introduction/matmul") / "scripts/profile_matmul.py",
    Path("Samples/1_Features/instruction_optimization")
    / "mte2_preload/scripts/profile_matmul.py",
    Path("Samples/1_Features/instruction_optimization")
    / "n_buffer/scripts/profile_matmul.py",
    Path("Samples/1_Features/instruction_optimization")
    / "unit_flag/scripts/profile_matmul.py",
    Path("Samples/1_Features/instruction_optimization")
    / "weightnz/scripts/profile_matmul.py",
    Path("Samples/1_Features/memory_optimization")
    / "full_load/scripts/profile_matmul.py",
    Path("Samples/1_Features/memory_optimization")
    / "l1_bank_conflict/scripts/profile_matmul.py",
    Path("Samples/1_Features/memory_optimization")
    / "scale_cache/scripts/profile_matmul.py",
    Path("Samples/1_Features/memory_optimization")
    / "slide_window_adaptive_template/scripts/profile_matmul.py",
    Path("Samples/1_Features/memory_optimization")
    / "transpose_batch_matmul/scripts/profile_matmul.py",
    Path("Samples/1_Features/system_optimization")
    / "streamk/scripts/profile_matmul.py",
    Path("Samples/1_Features/system_optimization")
    / "tail_rebalance/scripts/profile_matmul.py",
    Path("Samples/2_Performance/matmul_story/matmul_recipes/examples")
    / "matmul_a16w16/scripts/matmul_a16w16_algorithm_recommend.py",
    Path("Samples/2_Performance/matmul_story/matmul_recipes/examples")
    / "matmul_a32w32/scripts/matmul_a32w32_algorithm_recommend.py",
    Path("Samples/2_Performance/matmul_story/matmul_recipes/examples")
    / "quant_matmul_mxfp4/scripts/quant_matmul_mxfp4_algorithm_recommend.py",
    Path("Samples/2_Performance/matmul_story/matmul_recipes/examples")
    / "quant_matmul_mxfp8/scripts/quant_matmul_mxfp8_algorithm_recommend.py",
]


def load_recommender(script, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "profile_recommender_under_test", ROOT / script
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def read_actual_csv(tmp_path, module, raw_rate):
    path = tmp_path / "op_summary_host_fixture.csv"
    headers = [column for _, _, column in module.PROFILE_METRIC_SPECS]
    row = {column: "10" for column in headers}
    row["aic_icache_miss_rate"] = raw_rate
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerow(row)
        writer.writerow(row)
    before = path.read_bytes()
    metrics = module.parse_profile_metrics_from_csv(path)
    assert path.read_bytes() == before
    assert metrics.kernel_time_us == 10 and metrics.mac_time_us == 10
    return metrics


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize(
    "raw_rate,expected", [("5%", 5.0), ("50%", 50.0), ("1e1%", 10.0), (" 12.5% ", 12.5)]
)
def test_percentages_are_not_multiplied_by_one_hundred_twice(
    tmp_path, monkeypatch, script, raw_rate, expected
):
    module = load_recommender(script, monkeypatch)
    metrics = read_actual_csv(tmp_path, module, raw_rate)
    assert metrics.icache_miss_rate == pytest.approx(expected)
    assert module.format_metric_cell(metrics.icache_miss_rate) == f"{expected:.3f}"


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize(
    "raw_rate,expected", [("0.05", 5.0), ("5e-2", 5.0), ("0", 0.0), ("0%", 0.0)]
)
def test_existing_ratio_and_zero_controls_keep_scaling(
    tmp_path, monkeypatch, script, raw_rate, expected
):
    module = load_recommender(script, monkeypatch)
    metrics = read_actual_csv(tmp_path, module, raw_rate)
    assert metrics.icache_miss_rate == pytest.approx(expected)


@pytest.mark.parametrize("script", SCRIPTS)
def test_percent_suffix_does_not_change_duration_parsing_or_missing_columns(
    tmp_path, monkeypatch, script
):
    module = load_recommender(script, monkeypatch)
    path = tmp_path / "op_summary.csv"
    assert module.parse_metric_value("1,234", "Task Duration(us)", path) == 1234
    with pytest.raises(ValueError, match="Task Duration"):
        module.parse_metric_value("5%", "Task Duration(us)", path)
    with pytest.raises(ValueError, match="column was not found"):
        module.parse_metric_value(None, "Task Duration(us)", path)
