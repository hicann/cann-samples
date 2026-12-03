# ------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ------------------------------------------------------------------------------

import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / ".ci/run_ci_functional.py"


def _sample(sample_id, marker):
    return {
        "id": sample_id,
        "steps": [
            {
                "name": "emit",
                "cwd": str(ROOT),
                "cmd": [
                    sys.executable,
                    "-c",
                    "from pathlib import Path; import sys; Path(sys.argv[1]).touch()",
                    str(marker),
                ],
            }
        ],
        "pass_criteria": {"exit_code": 0},
    }


def _run_runner(manifest, artifacts_dir, sample_id=None):
    command = [
        sys.executable,
        str(RUNNER),
        "--manifest",
        str(manifest),
        "--artifacts-dir",
        str(artifacts_dir),
    ]
    if sample_id is not None:
        command.extend(["--sample", sample_id])
    return subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        encoding="utf-8",
        capture_output=True,
    )


def test_duplicate_sample_ids_fail_before_running_commands(tmp_path):
    first_marker = tmp_path / "first_ran"
    second_marker = tmp_path / "second_ran"
    manifest = tmp_path / "duplicate_ids.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "samples": [
                    _sample("duplicate_case", first_marker),
                    _sample("duplicate_case", second_marker),
                ],
            }
        ),
        encoding="utf-8",
    )
    artifacts_dir = tmp_path / "artifacts"

    result = _run_runner(manifest, artifacts_dir, "duplicate_case")

    assert result.returncode == 2
    assert "duplicate sample id(s): duplicate_case" in result.stderr
    assert not first_marker.exists()
    assert not second_marker.exists()
    assert not (artifacts_dir / "duplicate_case").exists()


def test_unique_sample_ids_keep_filtering_behavior(tmp_path):
    first_marker = tmp_path / "first_ran"
    second_marker = tmp_path / "second_ran"
    manifest = tmp_path / "unique_ids.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "samples": [
                    _sample("first_case", first_marker),
                    _sample("second_case", second_marker),
                ],
            }
        ),
        encoding="utf-8",
    )
    artifacts_dir = tmp_path / "artifacts"

    result = _run_runner(manifest, artifacts_dir, "second_case")

    assert result.returncode == 0, result.stderr
    assert not first_marker.exists()
    assert second_marker.exists()
    summary = json.loads((artifacts_dir / "summary.json").read_text(encoding="utf-8"))
    assert [item["id"] for item in summary["results"]] == ["second_case"]
