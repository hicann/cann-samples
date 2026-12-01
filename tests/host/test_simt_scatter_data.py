# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "Samples/2_Performance/simt_scatter_story/scripts/gen_data.py"
DST_ROWS = 4096
INNER_DIM = 8
UNIQUE_UPDATES = 4096
CONFLICT_UPDATES = 8192
SEEDS = (42, 2026)
FILES = {
    "base.bin": ("input", (DST_ROWS, INNER_DIM)),
    "unique_indices.bin": ("input", (UNIQUE_UPDATES,)),
    "unique_updates.bin": ("input", (UNIQUE_UPDATES, INNER_DIM)),
    "unique_golden.bin": ("output", (DST_ROWS, INNER_DIM)),
    "conflict_indices.bin": ("input", (CONFLICT_UPDATES,)),
    "conflict_updates.bin": ("input", (CONFLICT_UPDATES, INNER_DIM)),
    "conflict_golden.bin": ("output", (DST_ROWS, INNER_DIM)),
}


def generate_case(root, seed):
    subprocess.run(
        [
            sys.executable,
            str(GENERATOR),
            "--output",
            str(root),
            "--seed",
            str(seed),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def generated_cases(tmp_path_factory):
    cases = {}
    for seed in SEEDS:
        root = tmp_path_factory.mktemp(f"simt-scatter-{seed}")
        generate_case(root, seed)
        cases[seed] = root
    return cases


def load_int32(root, name):
    directory, shape = FILES[name]
    path = root / directory / name
    expected_bytes = np.prod(shape, dtype=np.int64) * np.dtype(np.int32).itemsize
    assert path.stat().st_size == expected_bytes
    values = np.fromfile(path, dtype=np.int32)
    assert values.size == np.prod(shape, dtype=np.int64)
    return values.reshape(shape)


def update_values(positions, start):
    columns = np.arange(INNER_DIM, dtype=np.int32)
    return start + positions[:, np.newaxis] * 13 + columns


def test_generated_files_have_declared_int32_shapes(generated_cases):
    for root in generated_cases.values():
        for name in FILES:
            values = load_int32(root, name)
            assert values.dtype == np.int32


def test_unique_indices_cover_all_rows_and_match_golden(generated_cases):
    positions = np.arange(UNIQUE_UPDATES, dtype=np.int32)
    for root in generated_cases.values():
        base = load_int32(root, "base.bin")
        indices = load_int32(root, "unique_indices.bin")
        updates = load_int32(root, "unique_updates.bin")
        golden = load_int32(root, "unique_golden.bin")

        np.testing.assert_array_equal(
            np.sort(indices), np.arange(DST_ROWS, dtype=np.int32)
        )
        np.testing.assert_array_equal(updates, update_values(positions, 100000))
        expected = base.copy()
        expected[indices] = updates
        np.testing.assert_array_equal(golden, expected)


def test_conflict_indices_are_grouped_and_preserve_update_order(generated_cases):
    columns = np.arange(INNER_DIM, dtype=np.int32)
    for root in generated_cases.values():
        indices = load_int32(root, "conflict_indices.bin")
        updates = load_int32(root, "conflict_updates.bin")
        positions = (updates[:, 0] - 200000) // 13

        assert np.all(np.diff(indices) >= 0)
        assert np.unique(indices).size < CONFLICT_UPDATES
        np.testing.assert_array_equal(
            updates, 200000 + positions[:, np.newaxis] * 13 + columns
        )
        same_group = indices[1:] == indices[:-1]
        assert np.all(np.diff(positions)[same_group] > 0)


def test_conflict_golden_uses_last_original_update(generated_cases):
    for root in generated_cases.values():
        base = load_int32(root, "base.bin")
        indices = load_int32(root, "conflict_indices.bin")
        updates = load_int32(root, "conflict_updates.bin")
        golden = load_int32(root, "conflict_golden.bin")
        original_positions = (updates[:, 0] - 200000) // 13

        last_position = np.full(DST_ROWS, -1, dtype=np.int32)
        np.maximum.at(last_position, indices, original_positions)
        expected = base.copy()
        touched = np.flatnonzero(last_position >= 0)
        expected[touched] = update_values(last_position[touched], 200000)
        np.testing.assert_array_equal(golden, expected)


def test_same_seed_reproduces_all_files(tmp_path):
    for seed in SEEDS:
        outputs = []
        for run in range(2):
            root = tmp_path / str(seed) / str(run)
            generate_case(root, seed)
            outputs.append(root)
        for name, (directory, _) in FILES.items():
            assert (outputs[0] / directory / name).read_bytes() == (
                outputs[1] / directory / name
            ).read_bytes()


def test_different_seeds_change_randomized_indices(generated_cases):
    first, second = (generated_cases[seed] for seed in SEEDS)
    for name in ("unique_indices.bin", "conflict_indices.bin"):
        assert not np.array_equal(load_int32(first, name), load_int32(second, name))
