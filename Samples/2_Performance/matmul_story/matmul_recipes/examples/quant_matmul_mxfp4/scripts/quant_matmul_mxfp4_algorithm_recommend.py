# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import sys
from pathlib import Path
from typing import Optional

helper_dir = Path(__file__).resolve().parent
if not (helper_dir / "matmul_profile_csv.py").is_file():
    helper_dir = Path(__file__).resolve().parents[3] / "common"
sys.path.insert(0, str(helper_dir))
import matmul_profile_csv as _PROFILE_CSV


def validate_fp4_pack_shapes(
    m: int, k: int, n: int, trans_a: int, trans_b: int
) -> None:
    # FP4 packs two values per byte along each tensor's inner axis.
    # A inner axis: K when transA=0, M when transA=1.
    # B inner axis: K when transB=1, N when transB=0.
    if trans_a == 0:
        if k % 2 != 0:
            raise ValueError("transA=0 requires k even (A inner axis is K).")
    else:
        if m % 2 != 0:
            raise ValueError("transA=1 requires m even (A inner axis is M).")

    if trans_b == 1:
        if k % 2 != 0:
            raise ValueError("transB=1 requires k even (B inner axis is K).")
    else:
        if n % 2 != 0:
            raise ValueError("transB=0 requires n even (B inner axis is N).")


def read_first_profile_row(csv_path: Path) -> dict[str, Optional[str]]:
    """Read the first profiling record, retaining CSV/header error context."""
    return _PROFILE_CSV.read_profile_rows(csv_path, first_only=True)[0]


_PROFILE_CSV.bind_entrypoint(sys.modules[__name__], "quant", first_row_callback=True)


if __name__ == "__main__":
    sys.exit(sys.modules[__name__].main(sys.argv))
