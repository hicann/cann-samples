# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Host regression tests for simd_vf_story broadcast exit codes under Release (-DNDEBUG)."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

BROADCAST_SRC = Path(__file__).resolve().parent.parent / "src"

ACL_STUB_HEADER = """#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
using aclError = int;
using aclrtStream = void*;
constexpr aclError ACL_SUCCESS = 0;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 1;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 2;
struct AclCounters {
    int mallocs = 0;
    int frees = 0;
    int streamsDestroyed = 0;
    int finalized = 0;
    aclError syncResult = ACL_SUCCESS;
};
inline AclCounters& Counters() { static AclCounters c; return c; }
inline aclError aclInit(const char*) { return ACL_SUCCESS; }
inline aclError aclFinalize() { Counters().finalized++; return ACL_SUCCESS; }
inline aclError aclrtSetDevice(int32_t) { return ACL_SUCCESS; }
inline aclError aclrtResetDevice(int32_t) { return ACL_SUCCESS; }
inline aclError aclrtCreateStream(aclrtStream* s) { *s = reinterpret_cast<void*>(0x1); return ACL_SUCCESS; }
inline aclError aclrtDestroyStream(aclrtStream) { Counters().streamsDestroyed++; return ACL_SUCCESS; }
inline aclError aclrtSynchronizeStream(aclrtStream) { return Counters().syncResult; }
inline aclError aclrtMalloc(void** p, size_t n, int) {
    *p = std::malloc(n);
    if (*p) { Counters().mallocs++; return ACL_SUCCESS; }
    return 1;
}
inline aclError aclrtFree(void* p) { Counters().frees++; std::free(p); return ACL_SUCCESS; }
inline aclError aclrtMemcpy(void* d, size_t, const void* s, size_t n, int) {
    std::memcpy(d, s, n);
    return ACL_SUCCESS;
}
"""

KERNEL_STUB_HEADER = """#pragma once
#define __host_aicore__
#define __aicore__
#define __inline__ inline
namespace AscendC {
enum class QuePosition { VECIN, VECOUT };
template <typename T> struct GlobalTensor { GlobalTensor operator[](uint32_t) const { return {}; } };
template <typename T> struct LocalTensor { LocalTensor operator[](uint32_t) const { return {}; } };
template <QuePosition P, int D> struct TQue {};
struct DataCopyExtParams { uint16_t blockCount; uint32_t blockLen; uint32_t srcStride; uint32_t dstStride; };
template <typename T> struct DataCopyPadExtParams { bool isPad; uint8_t leftPadding; uint8_t rightPadding; T paddingValue; };
template <typename T> inline void DataCopyPad(const LocalTensor<T>&, const GlobalTensor<T>&, DataCopyExtParams, DataCopyPadExtParams<T>) {}
template <typename T> inline void DataCopyPad(const GlobalTensor<T>&, const LocalTensor<T>&, DataCopyExtParams) {}
}
"""

DRIVER_CPP = """#include <cstdio>
#include <cstring>
#include "head_axis_common.h"
#include "mid_axis_common.h"
#include "tail_axis_common.h"

void GoodHead(aclrtStream, float* x, float* a, float* y, BroadcastHeadAxisTilingData t) {
    for (uint32_t m = 0; m < t.m; ++m)
        for (uint32_t n = 0; n < t.n; ++n) y[m * t.n + n] = x[m * t.n + n] + a[n];
}
void BadHead(aclrtStream, float*, float*, float* y, BroadcastHeadAxisTilingData t) {
    for (uint32_t i = 0; i < t.m * t.n; ++i) y[i] = -1.0f;
}
void GoodMid(aclrtStream, float* x, float* a, float* y, BroadcastMidAxisTilingData t) {
    for (uint32_t m = 0; m < t.m; ++m)
        for (uint32_t b = 0; b < t.b; ++b)
            for (uint32_t n = 0; n < t.n; ++n)
                y[(m * t.b + b) * t.n + n] = x[(m * t.b + b) * t.n + n] + a[m * t.n + n];
}
void BadMid(aclrtStream, float*, float*, float* y, BroadcastMidAxisTilingData t) {
    for (uint32_t i = 0; i < t.m * t.b * t.n; ++i) y[i] = -1.0f;
}
void GoodTail(aclrtStream, float* x, float* a, float* y, BroadcastTailAxisTilingData t) {
    for (uint32_t m = 0; m < t.m; ++m)
        for (uint32_t n = 0; n < t.n; ++n) y[m * t.n + n] = x[m * t.n + n] + a[m];
}
void BadTail(aclrtStream, float*, float*, float* y, BroadcastTailAxisTilingData t) {
    for (uint32_t i = 0; i < t.m * t.n; ++i) y[i] = -1.0f;
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "bad";
    if (std::strcmp(mode, "sync_fail") == 0) {
        Counters().syncResult = 507001;
        return RunHeadAxisBroadcastCase("SYNC_FAIL", GoodHead);
    }
    int r1 = std::strcmp(mode, "good") == 0 ? RunHeadAxisBroadcastCase("H", GoodHead)
                                            : RunHeadAxisBroadcastCase("H", BadHead);
    int r2 = std::strcmp(mode, "good") == 0 ? RunMidAxisBroadcastCase("M", GoodMid)
                                            : RunMidAxisBroadcastCase("M", BadMid);
    int r3 = std::strcmp(mode, "good") == 0 ? RunTailAxisBroadcastCase("T", GoodTail)
                                            : RunTailAxisBroadcastCase("T", BadTail);
    const auto& c = Counters();
    std::printf("SUMMARY r=%d,%d,%d alloc=%d free=%d stream=%d fin=%d\\n",
                r1, r2, r3, c.mallocs, c.frees, c.streamsDestroyed, c.finalized);
    return 0;
}
"""


def _compile_driver(work_dir: Path, extra_flags: list[str]) -> Path:
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise unittest.SkipTest("No C++ compiler (g++/clang++) found on PATH")
    (work_dir / "acl").mkdir(exist_ok=True)
    (work_dir / "acl" / "acl.h").write_text(ACL_STUB_HEADER, encoding="utf-8")
    (work_dir / "kernel_operator.h").write_text(KERNEL_STUB_HEADER, encoding="utf-8")
    src = work_dir / "driver.cpp"
    src.write_text(DRIVER_CPP, encoding="utf-8")
    exe = work_dir / "driver"
    cmd = [
        compiler,
        "-std=c++17",
        *extra_flags,
        "-I",
        str(work_dir),
        "-I",
        str(BROADCAST_SRC),
        str(src),
        "-o",
        str(exe),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise AssertionError(f"compile failed:\n{res.stderr}")
    return exe


class BroadcastReleaseExitCodeTest(unittest.TestCase):
    def test_release_and_debug_propagate_mismatch_and_clean_up(self) -> None:
        for flags in (["-O2", "-DNDEBUG"], ["-O0"]):
            with tempfile.TemporaryDirectory() as tmp:
                exe = _compile_driver(Path(tmp), flags)
                good = subprocess.run(
                    [str(exe), "good"], capture_output=True, text=True, check=True
                )
                self.assertIn(
                    "SUMMARY r=0,0,0 alloc=9 free=9 stream=3 fin=3", good.stdout
                )

                bad = subprocess.run(
                    [str(exe), "bad"], capture_output=True, text=True, check=True
                )
                self.assertIn(
                    "SUMMARY r=1,1,1 alloc=9 free=9 stream=3 fin=3", bad.stdout
                )

    def test_synchronize_stream_failure_is_not_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exe = _compile_driver(Path(tmp), ["-O2", "-DNDEBUG"])
            res = subprocess.run(
                [str(exe), "sync_fail"], capture_output=True, text=True, check=False
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn(
                "aclrtSynchronizeStream failed with ACL error 507001", res.stderr
            )


if __name__ == "__main__":
    unittest.main()
