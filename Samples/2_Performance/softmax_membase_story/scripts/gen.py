# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""仅生成有限FP32输入：固定种子、uniform[-4,4]，不注入Inf/NaN且计算不溢出。"""

from pathlib import Path
import logging
import sys
import numpy as np


def _positive_dim(raw_val: str, field_name: str) -> int:
    dim = int(raw_val)
    if dim <= 0:
        raise ValueError(f"{field_name} must be > 0, got {dim}")
    return dim


def main(argv: list[str] | None = None) -> int:
    cli_args = sys.argv[1:] if argv is None else argv[1:]
    if len(cli_args) != 3:
        logging.error("expected 3 arguments: <directory> <rows> <cols>")
        return 1
    try:
        out_dir = Path(cli_args[0])
        num_rows = _positive_dim(cli_args[1], "rows")
        num_cols = _positive_dim(cli_args[2], "cols")
    except ValueError as err:
        logging.error("invalid matrix shape: %s", err)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261008)
    samples = rng.uniform(-4, 4, (num_rows, num_cols)).astype(np.float32)
    samples.tofile(out_dir / "input.bin")
    return 0


if __name__ == "__main__":
    sys.exit(main())
