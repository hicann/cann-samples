#!/usr/bin/python3
# coding=utf-8

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Exercise the sample's real host main functions with a CPU ACL test double."""

import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


STUBS = r"""
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <libgen.h>
#include <limits.h>
#include <unistd.h>

using aclError = int;
using aclrtStream = void *;
constexpr int ACL_SUCCESS = 0;
constexpr int ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int ACL_MEMCPY_HOST_TO_DEVICE = 0;
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 1;
constexpr int SORT_BUFFER_FACTOR = 6;
constexpr int64_t SIMT_DCACHE_SIZE = 64 * 1024;

int Record(const char *name) {
    std::cout << name << '\n';
    const char *failure = std::getenv("ACL_FAIL");
    return failure != nullptr && std::strcmp(failure, name) == 0;
}
int aclInit(void *) { return Record("init"); }
int aclrtSetDevice(int) { return Record("set-device"); }
int aclrtCreateStream(void **stream) {
    *stream = reinterpret_cast<void *>(1);
    return Record("create-stream");
}
int aclrtMalloc(void **ptr, size_t size, int) {
    *ptr = std::calloc(1, size);
    return *ptr == nullptr;
}
int aclrtMallocHost(void **ptr, size_t size) { return aclrtMalloc(ptr, size, 0); }
int aclrtFree(void *ptr) { std::free(ptr); return Record("free-device"); }
int aclrtFreeHost(void *ptr) { std::free(ptr); return Record("free-host"); }
int aclrtDestroyStream(void *) { return Record("destroy-stream"); }
int aclrtResetDevice(int) { return Record("reset-device"); }
int aclFinalize() { return Record("finalize"); }
int aclrtSynchronizeStream(void *) { return Record("synchronize"); }
int aclrtMemcpy(void *dst, size_t capacity, const void *src, size_t count, int) {
    if (count > capacity) { std::abort(); }
    std::memcpy(dst, src, count);
    return Record("memcpy");
}

#include "moe_util.h"

struct MoeInitRoutingTilingData {
    int64_t n, cols, k, expertStart, expertEnd, ubSize, coreNum;
};
void CalSortTiling(MoeInitRoutingTilingData *) {}
void CalCountTiling(MoeInitRoutingTilingData *) {}
void CalGatherTiling(MoeInitRoutingTilingData *) {}
namespace platform_ascendc {
enum class CoreMemType { UB };
struct PlatformAscendCManager {
    static PlatformAscendCManager *GetInstance() {
        static PlatformAscendCManager instance;
        return &instance;
    }
    void GetCoreMemSize(CoreMemType, uint64_t &size) { size = 192 * 1024; }
    int64_t GetCoreNumAiv() { return 8; }
};
}
template<typename... Args> void MoeInitRouting(Args...) { Record("kernel"); }
"""


def prepare_case(folder, scenario):
    for path in folder.glob("*.bin"):
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink()
    (folder / "x.bin").write_bytes(bytes(4 * 3 * 4))
    (folder / "expert_idx.bin").write_bytes(bytes(4 * 2 * 4))
    expected = 0
    input_error = False
    env = os.environ.copy()
    env.pop("ACL_FAIL", None)
    if scenario.startswith("missing-"):
        (folder / scenario.removeprefix("missing-")).unlink()
        expected, input_error = 1, True
    elif scenario.startswith("short-"):
        path = folder / scenario.removeprefix("short-")
        path.write_bytes(path.read_bytes()[:-4])
        expected, input_error = 1, True
    elif scenario.startswith("empty-"):
        (folder / scenario.removeprefix("empty-")).write_bytes(b"")
        expected, input_error = 1, True
    elif scenario.startswith("write-"):
        (folder / scenario.removeprefix("write-")).mkdir()
        expected = 1
    elif scenario.startswith("fail-"):
        env["ACL_FAIL"] = scenario.removeprefix("fail-")
        expected = 1
    elif scenario == "extra-input":
        for name in ("x.bin", "expert_idx.bin"):
            path = folder / name
            path.write_bytes(path.read_bytes() + bytes(4))
    return env, expected, input_error


def run_case(executable, scenario):
    folder = executable.parent
    env, expected, input_error = prepare_case(folder, scenario)
    result = subprocess.run(
        [str(executable), "4", "2", "3"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    detail = f"{executable.parent.name}/{scenario}\n{result.stdout}\n{result.stderr}"
    assert result.returncode == expected, detail
    calls = result.stdout.splitlines()
    assert calls.count("free-device") == 9, detail
    assert calls.count("free-host") == 3, detail
    assert calls[-3:] == ["destroy-stream", "reset-device", "finalize"], detail
    if input_error:
        assert "memcpy" not in calls and "kernel" not in calls, detail
    else:
        assert calls.count("memcpy") == 5 and calls.count("kernel") == 1, detail
    if expected == 0:
        expected_sizes = {
            "result_expanded_x.bin": 4 * 2 * 3 * 4,
            "result_expanded_row_idx.bin": 4 * 2 * 4,
            "result_expert_token_count.bin": 8 * 8,
        }
        for name, size in expected_sizes.items():
            assert (folder / name).stat().st_size == size, detail


def build_host(source, root, directory, compiler):
    host = source.read_text().split("int main(", maxsplit=1)[1]
    host = "int main(" + host
    host, replacements = re.subn(r"MoeInitRouting<<<.*?>>>", "MoeInitRouting", host)
    assert replacements == 1, source
    folder = directory / source.stem
    folder.mkdir()
    program = folder / "host.cpp"
    program.write_text(STUBS + host)
    executable = folder / "host"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(root / "include"),
            str(program),
            "-o",
            str(executable),
        ],
        check=True,
    )
    return executable


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("g++ is required for the host regression tests")
    compiler = str(Path(compiler).resolve())
    root = (
        Path(sys.argv[1]).resolve()
        if len(sys.argv) > 1
        else Path(__file__).resolve().parents[1]
    )
    scenarios = [
        "valid",
        "extra-input",
        "missing-x.bin",
        "missing-expert_idx.bin",
        "empty-x.bin",
        "empty-expert_idx.bin",
        "short-x.bin",
        "short-expert_idx.bin",
        "write-result_expanded_x.bin",
        "write-result_expanded_row_idx.bin",
        "write-result_expert_token_count.bin",
        "fail-free-device",
        "fail-free-host",
        "fail-destroy-stream",
        "fail-reset-device",
        "fail-finalize",
    ]
    with tempfile.TemporaryDirectory(prefix="cann-moe-host-") as directory:
        for source in sorted((root / "src").glob("*.asc")):
            executable = build_host(source, root, Path(directory), compiler)
            for scenario in scenarios:
                run_case(executable, scenario)
            logging.info(
                "%s: %s host I/O and cleanup cases passed", source.name, len(scenarios)
            )


if __name__ == "__main__":
    main()
