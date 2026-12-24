# Copyright 2026 TOYOTA MOTOR CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

import privjail as pj

from test.runtime_support import (
    PROJECT_ROOT,
    _privjail_server_command,
    _unused_localhost_port,
    _write_dataset_registry,
)


def _write_basic_query_adult_fixture(tmp_path: Path) -> tuple[Path, Path]:
    csv_path = tmp_path / "adult_train.csv"
    schema_path = tmp_path / "adult.json"
    pd.DataFrame(
        {
            "age": [25, 38, 45, 52, 33, 61],
            "income": ["<=50K", ">50K", "<=50K", ">50K", "<=50K", ">50K"],
            "hours-per-week": [40, 55, 35, 60, 30, 45],
            "gender": ["Female", "Male", "Female", "Male", "Female", "Male"],
            "education": [
                "Doctorate",
                "Bachelors",
                "Doctorate",
                "Masters",
                "HS-grad",
                "Doctorate",
            ],
            "capital-gain": [0, 1000, 200, 0, 50, 300],
            "capital-loss": [0, 0, 100, 200, 0, 0],
        }
    ).to_csv(csv_path, index=False)
    schema_path.write_text(
        json.dumps(
            {
                "maxRecords": 6,
                "bound": 1,
                "age": {"type": "Int64", "na_value": "?", "range": [17, 91]},
                "income": {
                    "type": "category",
                    "na_value": "?",
                    "categories": ["<=50K", ">50K"],
                },
                "hours-per-week": {"type": "Int64", "na_value": "?", "range": [1, 100]},
                "gender": {
                    "type": "category",
                    "na_value": "?",
                    "categories": ["Female", "Male"],
                },
                "education": {
                    "type": "category",
                    "na_value": "?",
                    "categories": ["Bachelors", "Doctorate", "HS-grad", "Masters"],
                },
                "capital-gain": {
                    "type": "Int64",
                    "na_value": "?",
                    "range": [0, 100000],
                },
                "capital-loss": {"type": "Int64", "na_value": "?", "range": [0, 4357]},
            }
        )
    )
    return csv_path, schema_path


def _basic_query_privjail_cmd(csv_path: Path, schema_path: Path) -> list[str]:
    return [
        sys.executable,
        "examples/basic_query.py",
        "--eps",
        "100",
        "--data-path",
        str(csv_path),
        "--schema-path",
        str(schema_path),
    ]


def test_privjail_basic_query_example_tiny_fixture(tmp_path: Path) -> None:
    csv_path, schema_path = _write_basic_query_adult_fixture(tmp_path)

    proc = subprocess.run(
        _basic_query_privjail_cmd(csv_path, schema_path),
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Income stats of younger age groups" in proc.stdout
    assert "Average age by income" in proc.stdout
    assert "Crosstab between gender and income" in proc.stdout
    assert "Consumed Privacy Budget" in proc.stdout


def test_privjail_basic_query_example_tiny_fixture_over_egrpc(tmp_path: Path) -> None:
    csv_path, schema_path = _write_basic_query_adult_fixture(tmp_path)
    datasets = _write_dataset_registry(
        tmp_path,
        {
            str(csv_path): {
                "kind": "dataframe",
                "path": str(csv_path),
                "schema": str(schema_path),
            }
        },
    )
    port = _unused_localhost_port()
    server = subprocess.Popen(
        _privjail_server_command(port, datasets=datasets),
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    connected = False
    failed: BaseException | None = None
    try:
        deadline = time.monotonic() + 10.0
        while True:
            if server.poll() is not None:
                stdout, stderr = server.communicate(timeout=5)
                raise AssertionError(
                    f"privjail egrpc server exited early:\n{stdout}\n{stderr}"
                )
            try:
                pj.connect("127.0.0.1", port)
                connected = True
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        pj.disconnect()
        connected = False

        proc = subprocess.run(
            [
                *_basic_query_privjail_cmd(csv_path, schema_path),
                "--remote",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )

        assert "Income stats of older age groups" in proc.stdout
        assert "Average age and hours-per-week by income" in proc.stdout
        assert "Sum of capital-gain and capital-loss" in proc.stdout
        assert "Consumed Privacy Budget" in proc.stdout
    except BaseException as exc:
        failed = exc
        raise
    finally:
        if connected:
            pj.disconnect()
        server.terminate()
        try:
            stdout, stderr = server.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            stdout, stderr = server.communicate(timeout=5)
        if failed is not None and (stdout or stderr):
            print(stdout)
            print(stderr)
