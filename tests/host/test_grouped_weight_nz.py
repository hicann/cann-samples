# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Byte-exact packing tests and optional torch CPU golden regression tests."""

import numpy as np
import pytest

from grouped_weight_nz_reference import load_generator, packer, scalar_pack


@pytest.fixture(params=[4, 8], scope="module")
def generator(request):
    return request.param, load_generator(request.param)


@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1),
        (15, 31),
        (16, 32),
        (17, 33),
        (31, 15),
        (32, 16),
        (33, 17),
        (65, 67),
        (0, 0),
        (0, 7),
        (7, 0),
    ],
)
@pytest.mark.parametrize("storage", ["contiguous", "strided", "transposed", "reversed"])
def test_matches_scalar_layout_and_padding(generator, trans_b, shape, storage):
    bits, module = generator
    rng = np.random.default_rng(2026)
    if storage == "strided":
        raw = rng.integers(0, 256, (shape[0] * 2, shape[1] * 2), dtype=np.uint8)[
            ::2, ::2
        ]
    elif storage == "transposed":
        raw = rng.integers(0, 256, shape[::-1], dtype=np.uint8).T
    else:
        raw = rng.integers(0, 256, shape, dtype=np.uint8)
        if storage == "reversed":
            raw = raw[::-1, ::-1]
    before = raw.copy()
    actual = packer(module, bits, trans_b)(raw)
    np.testing.assert_array_equal(actual, scalar_pack(raw, bits, trans_b))
    np.testing.assert_array_equal(raw, before)
    assert actual.dtype == np.uint8
    assert actual.ndim == 1
    assert actual.flags.c_contiguous
    assert not np.shares_memory(actual, raw)


@pytest.mark.parametrize("trans_b", [False, True])
def test_all_byte_patterns_are_preserved(generator, trans_b):
    bits, module = generator
    raw = np.arange(256, dtype=np.uint8).reshape(16, 16)
    if bits == 8:
        # Exercise actual FP8 storage, including NaN/sign encodings. A numeric
        # astype(uint8) would destroy these payloads.
        ml_dtypes = pytest.importorskip("ml_dtypes")
        source = raw.view(ml_dtypes.float8_e4m3fn)
    else:
        # Both nibbles, including their sign bits, must survive signed storage.
        source = raw.view(np.int8)
    actual = packer(module, bits, trans_b)(source)
    np.testing.assert_array_equal(actual, scalar_pack(raw, bits, trans_b))


@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("groups", [0, 1, 3])
def test_group_order_and_transpose(generator, trans_b, groups):
    bits, module = generator
    weights = np.random.default_rng(42).integers(
        0, 256, (groups, 17, 35), dtype=np.uint8
    )
    weights = weights[:, ::-1, ::-1]
    suffix = "_fp4" if bits == 4 else ""
    actual = getattr(module, f"pack_group_weight_to_nz{suffix}")(weights, trans_b)
    expected_groups = []
    for group in weights:
        logical = group.T if bits == 8 and not trans_b else group
        expected_groups.append(scalar_pack(logical, bits, trans_b))
    expected = (
        np.concatenate(expected_groups) if groups else np.empty(0, dtype=np.uint8)
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("shape", [(3,), (2, 3, 4)])
def test_invalid_rank_keeps_clear_error(generator, trans_b, shape):
    bits, module = generator
    with pytest.raises(ValueError, match="2D"):
        packer(module, bits, trans_b)(np.zeros(shape, dtype=np.uint8))


@pytest.mark.parametrize("trans_b", [False, True])
def test_random_partial_tiles(generator, trans_b):
    bits, module = generator
    rng = np.random.default_rng(7919)
    for _ in range(40):
        shape = tuple(rng.integers(1, 100, size=2))
        raw = rng.integers(0, 256, shape, dtype=np.uint8)
        np.testing.assert_array_equal(
            packer(module, bits, trans_b)(raw), scalar_pack(raw, bits, trans_b)
        )


@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("groups,m", [([2, 0, 3], 7), ([0, 0], 4), ([0, 0], 0)])
def test_extracted_golden_keeps_grouping_and_zero_padding(
    generator, trans_b, groups, m
):
    torch = pytest.importorskip("torch")
    _, module = generator
    rng = np.random.default_rng(2026)
    k, n = 64, 16
    a = rng.integers(-3, 4, (m, k)).astype(np.float32)
    a_scale = np.repeat(rng.integers(1, 4, (m, 2)), 32, axis=-1).astype(np.float32)
    logical_b = rng.integers(-3, 4, (len(groups), n, k)).astype(np.float32)
    scales = rng.integers(1, 4, (len(groups), n, 2)).astype(np.float32)
    b = logical_b if trans_b else logical_b.swapaxes(1, 2)
    b_scale = scales[:, :, None, :] if trans_b else scales[:, None, :, :]
    expected = np.zeros((m, n), dtype=np.float32)
    offset = 0
    for group, rows in enumerate(groups):
        group_rows = slice(offset, offset + rows)
        left = a[group_rows] * a_scale[group_rows]
        right = logical_b[group] * np.repeat(scales[group], 32, axis=-1)
        expected[group_rows] = left @ right.T
        offset += rows
    actual = module.compute_grouped_golden(
        (a, a_scale), (b, b_scale), groups, (m, k, n), trans_b
    )
    assert actual.shape == (m, n)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, torch.from_numpy(expected).to(torch.bfloat16))
