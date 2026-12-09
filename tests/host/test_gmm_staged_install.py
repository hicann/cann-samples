#!/usr/bin/env python3
# Copyright (c) 2026 balckwell.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise the actual GMM install rules with host payloads, without ASC/NPU.

Run directly with Python or unittest. Requires Linux, CMake >= 3.16 and g++.
The recipe CMakeLists.txt is included unchanged. Its ten ASC targets are only
configured; a compiled host executable supplies their install payloads. No ASC
source, CANN library or device operation is compiled or executed.
"""

import hashlib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
STORY = ROOT / "Samples/2_Performance/grouped_matmul_story"
RECIPES = Path("2_Performance/grouped_matmul_story/grouped_matmul_recipes")
CMAKE_PROJECT = """cmake_minimum_required(VERSION 3.16)
project(GmmInstallHostTest LANGUAGES CXX)
set(GROUPED_MATMUL_STORY_DIR "@STORY@")
set(GROUPED_MATMUL_INSTALL_PREFIX "2_Performance/grouped_matmul_story")
add_library(tensor_api INTERFACE)
add_library(cann_samples::tensor_api ALIAS tensor_api)
add_subdirectory("@STORY@/grouped_matmul_recipes" recipes)
get_property(targets DIRECTORY "@STORY@/grouped_matmul_recipes" PROPERTY BUILDSYSTEM_TARGETS)
foreach(target IN LISTS targets)
  set_target_properties(${target} PROPERTIES LINKER_LANGUAGE CXX)
  file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/${target}.path" CONTENT "$<TARGET_FILE:${target}>")
endforeach()
"""


@dataclass
class InstallPaths:
    prefix: Path
    destination: Path
    live_old: Path
    staged_old: Path
    configured_old: Path
    unrelated: Path


def run(argv, env=None):
    result = subprocess.run(
        list(map(str, argv)), capture_output=True, text=True, env=env, check=False
    )
    if result.returncode:
        raise AssertionError(
            f"Command {argv!r} exited {result.returncode}\n"
            f"{result.stdout}\n{result.stderr}"
        )
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure_fixture(root):
    source, build = root / "source", root / "build"
    source.mkdir()
    (source / "CMakeLists.txt").write_text(
        CMAKE_PROJECT.replace("@STORY@", STORY.as_posix()), encoding="utf-8"
    )
    run(
        [
            "cmake",
            "-S",
            source,
            "-B",
            build,
            f"-DCMAKE_INSTALL_PREFIX={root / 'configured prefix'}",
        ]
    )
    return build, [Path(path.read_text()) for path in build.glob("*.path")]


def compile_payload(root, targets):
    host_source = root / "source/payload.cpp"
    host_source.write_text(
        '#include <cstdio>\nint main() { std::puts("HOST_INSTALL_PAYLOAD"); }\n'
    )
    payload = root / "host_payload"
    run(["g++", host_source, "-o", payload])
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(payload, target)
    return payload


def prepare_install(root, staged, spaces):
    # Both prefix and staging root stay beneath this test's own temp dir.
    prefix = root / ("live prefix with spaces" if spaces else "live-prefix")
    stage = root / ("stage with spaces" if spaces else "stage")
    destination = stage / prefix.relative_to("/") if staged else prefix
    paths = InstallPaths(
        prefix=prefix,
        destination=destination,
        live_old=prefix / RECIPES / "examples/old.txt",
        staged_old=destination / RECIPES / "examples/old.txt",
        configured_old=root / "configured prefix" / RECIPES / "examples/old.txt",
        unrelated=destination / RECIPES / "keep.txt",
    )
    paths.live_old.parent.mkdir(parents=True)
    paths.live_old.write_text("live installation must survive staging\n")
    if staged:
        paths.staged_old.parent.mkdir(parents=True)
        paths.staged_old.write_text("stale staged layout\n")
    paths.configured_old.parent.mkdir(parents=True)
    paths.configured_old.write_text("configure prefix is not the install prefix\n")
    paths.unrelated.parent.mkdir(parents=True, exist_ok=True)
    paths.unrelated.write_text("keep unrelated files\n")
    env = os.environ.copy()
    env.pop("DESTDIR", None)
    if staged:
        env["DESTDIR"] = str(stage)
    return paths, env


class GmmStagedInstallTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not sys.platform.startswith("linux"):
            raise unittest.SkipTest("DESTDIR integration requires Linux")
        if not shutil.which("cmake") or not shutil.which("g++"):
            raise unittest.SkipTest("CMake and g++ are required")

    def check_install(self, staged, spaces):
        with tempfile.TemporaryDirectory(prefix="cann-gmm-install-") as temporary:
            root = Path(temporary)
            build, targets = configure_fixture(root)
            self.assertEqual(len(targets), 10)
            payload = compile_payload(root, targets)
            paths, env = prepare_install(root, staged, spaces)
            result = run(
                ["cmake", "--install", build, "--prefix", paths.prefix], env=env
            )
            counts = self.check_payloads(paths.destination / RECIPES, payload, targets)
            observed = (
                f"staged={staged} spaces={spaces} exit={result.returncode} "
                f"binaries={counts[0]} helpers={counts[1]} "
                f"live_old_exists={paths.live_old.exists()} "
                f"staged_old_exists={paths.staged_old.exists()}"
            )
            logging.info(observed)
            self.check_paths(paths, staged, observed)

    def check_payloads(self, installed, payload, targets):
        # Inspect all copied artifacts, not just CMake's exit code or text.
        binaries = [
            path
            for path in installed.rglob("*")
            if path.is_file() and path.name in {target.name for target in targets}
        ]
        self.assertEqual(len(binaries), 10)
        for binary in binaries:
            self.assertEqual(digest(binary), digest(payload))
            self.assertEqual(run([binary]).stdout, "HOST_INSTALL_PAYLOAD\n")
        helpers = list(
            (STORY / "grouped_matmul_recipes/examples").glob("*/scripts/*.py")
        )
        self.assertGreater(len(helpers), 0)
        for helper in helpers:
            deployed = installed / helper.parents[1].name / helper.name
            self.assertEqual(digest(deployed), digest(helper))
        return len(binaries), len(helpers)

    def check_paths(self, paths, staged, observed):
        self.assertEqual(paths.unrelated.read_text(), "keep unrelated files\n")
        self.assertEqual(
            paths.configured_old.read_text(),
            "configure prefix is not the install prefix\n",
        )
        if staged:
            self.assertTrue(paths.live_old.exists(), observed)
            self.assertEqual(
                paths.live_old.read_text(), "live installation must survive staging\n"
            )
            self.assertFalse(any((paths.prefix / RECIPES).glob("*/gen_data.py")))
        self.assertFalse(paths.staged_old.parent.exists(), observed)

    def test_staged_install_preserves_live_prefix(self):
        self.check_install(staged=True, spaces=False)

    def test_staged_install_with_spaces(self):
        self.check_install(staged=True, spaces=True)

    def test_normal_install_still_removes_legacy_layout(self):
        self.check_install(staged=False, spaces=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    unittest.main(verbosity=2)
