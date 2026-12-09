# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Host regression tests for simd_vf_constraints/src/common_utils.h CeilDiv and CeilAlign."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"

TEST_CPP = """#include <cstdint>
#include <cstdio>
#include <limits>
#define __host_aicore__
#define __inline__ inline
#include "common_utils.h"

#define EXPECT_EQ(actual, expected)                                                               \\
    do {                                                                                          \\
        auto _a = (actual);                                                                       \\
        auto _e = (expected);                                                                     \\
        if (_a != _e) {                                                                           \\
            std::fprintf(stderr, "FAIL line %d: actual=%lld expected=%lld\\n", __LINE__,          \\
                         static_cast<long long>(_a), static_cast<long long>(_e));                 \\
            return 1;                                                                             \\
        }                                                                                         \\
    } while (0)

int TestUnsigned() {
    EXPECT_EQ(CeilDiv<uint32_t>(0u, 32u), 0u);
    EXPECT_EQ(CeilDiv<uint32_t>(1u, 32u), 1u);
    EXPECT_EQ(CeilDiv<uint32_t>(32u, 32u), 1u);
    EXPECT_EQ(CeilDiv<uint32_t>(33u, 32u), 2u);
    EXPECT_EQ(CeilDiv<uint32_t>(0xFFFFFFF0u, 32u), 0x08000000u);
    EXPECT_EQ(CeilDiv<uint32_t>(std::numeric_limits<uint32_t>::max(), 1u),
              std::numeric_limits<uint32_t>::max());
    EXPECT_EQ(CeilDiv<uint32_t>(std::numeric_limits<uint32_t>::max(), 64u), 0x04000000u);
    EXPECT_EQ(CeilDiv<uint32_t>(10u, 0u), std::numeric_limits<uint32_t>::max());
    EXPECT_EQ(CeilDiv<uint16_t>(uint32_t{65535u}, uint32_t{64u}), uint16_t{1024u});
    EXPECT_EQ(CeilDiv<uint64_t>(std::numeric_limits<uint64_t>::max() - 15ull, 32ull),
              576460752303423488ull);
    EXPECT_EQ(CeilAlign<uint32_t>(0u, 32u), 0u);
    EXPECT_EQ(CeilAlign<uint32_t>(33u, 32u), 64u);
    EXPECT_EQ(CeilAlign<uint32_t>(0xFFFFFFE0u, 32u), 0xFFFFFFE0u);
    EXPECT_EQ(CeilAlign<uint32_t>(0xFFFFFFE1u, 32u), std::numeric_limits<uint32_t>::max());
    EXPECT_EQ(CeilAlign<uint32_t>(0xFFFFFFF0u, 32u), std::numeric_limits<uint32_t>::max());
    EXPECT_EQ(CeilAlign<uint32_t>(12u, 0u), 0u);
    return 0;
}

int TestSigned() {
    volatile int32_t nearMax = std::numeric_limits<int32_t>::max() - 1;
    volatile int32_t div4 = 4;
    EXPECT_EQ(CeilDiv<int32_t>(static_cast<int32_t>(nearMax), static_cast<int32_t>(div4)),
              536870912);
    EXPECT_EQ(CeilDiv<int32_t>(std::numeric_limits<int32_t>::max(), 1),
              std::numeric_limits<int32_t>::max());
    EXPECT_EQ(CeilDiv<int32_t>(0, 4), 0);
    EXPECT_EQ(CeilDiv<int32_t>(-7, 4), -1);
    EXPECT_EQ(CeilDiv<int32_t>(-8, 4), -2);
    EXPECT_EQ(CeilDiv<int32_t>(10, -2), std::numeric_limits<int32_t>::max());
    EXPECT_EQ(CeilAlign<int32_t>(static_cast<int32_t>(nearMax), 4),
              std::numeric_limits<int32_t>::max());
    EXPECT_EQ(CeilAlign<int32_t>(-7, 4), -4);
    EXPECT_EQ(CeilAlign<int32_t>(10, -4), 0);
    return 0;
}

int main() {
    int unsignedResult = TestUnsigned();
    int signedResult = TestSigned();
    return unsignedResult == 0 && signedResult == 0 ? 0 : 1;
}
"""


class CommonUtilsCeilDivTest(unittest.TestCase):
    def test_ceildiv_and_ceilalign_under_o0_and_o3(self) -> None:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if compiler is None:
            self.skipTest("No C++ compiler (g++/clang++) found on PATH")
        for opt_flag in ("-O0", "-O3"):
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                src = tmp_path / "test_common_utils.cpp"
                exe = tmp_path / "test_common_utils"
                src.write_text(TEST_CPP, encoding="utf-8")
                compile_cmd = [
                    compiler,
                    "-std=c++17",
                    opt_flag,
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    str(SRC_DIR),
                    str(src),
                    "-o",
                    str(exe),
                ]
                comp = subprocess.run(
                    compile_cmd, capture_output=True, text=True, check=False
                )
                self.assertEqual(
                    comp.returncode, 0, f"compile ({opt_flag}) failed:\n{comp.stderr}"
                )
                run = subprocess.run(
                    [str(exe)], capture_output=True, text=True, check=False
                )
                self.assertEqual(
                    run.returncode, 0, f"run ({opt_flag}) failed:\n{run.stderr}"
                )


if __name__ == "__main__":
    unittest.main()
