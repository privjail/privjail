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

import gc
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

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


def _write_decision_tree_adult_fixture(tmp_path: Path) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    bench_dir = tmp_path / "decision_tree"
    schema_dir = bench_dir / "schema"
    data_dir.mkdir()
    schema_dir.mkdir(parents=True)
    train_path = data_dir / "adult_train.csv"
    test_path = data_dir / "adult_test.csv"
    schema_path = schema_dir / "adult.json"
    frame = pd.DataFrame(
        {
            "age": [22, 24, 45, 48, 25, 50],
            "hours": [30, 35, 40, 45, 38, 49],
            "income": ["<=50K", ">50K", "<=50K", ">50K", "<=50K", ">50K"],
        }
    )
    frame.to_csv(train_path, index=False)
    frame.to_csv(test_path, index=False)
    schema_path.write_text(
        json.dumps(
            {
                "maxRecords": 6,
                "bound": 1,
                "age": {"type": "Int64", "na_value": "?", "range": [20, 59]},
                "hours": {"type": "Int64", "na_value": "?", "range": [30, 50]},
                "income": {
                    "type": "category",
                    "na_value": "?",
                    "categories": ["<=50K", ">50K"],
                },
            }
        )
    )
    datasets = _write_dataset_registry(
        tmp_path,
        {
            "../data/adult_train.csv": {
                "kind": "dataframe",
                "path": str(train_path),
                "schema": str(schema_path),
            }
        },
    )
    return bench_dir, datasets


def _decision_tree_privjail_cmd() -> list[str]:
    return [
        sys.executable,
        str(PROJECT_ROOT / "pjbench/decision_tree/main_privjail.py"),
        "--eps",
        "100",
    ]


def test_privjail_decision_tree_benchmark_tiny_fixture(tmp_path: Path) -> None:
    bench_dir, _ = _write_decision_tree_adult_fixture(tmp_path)

    proc = subprocess.run(
        _decision_tree_privjail_cmd(),
        cwd=bench_dir,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Decision tree constructed (" in proc.stdout
    assert "node count:" in proc.stdout
    assert "Accuracy:" in proc.stdout


def test_privjail_decision_tree_benchmark_tiny_fixture_over_egrpc(
    tmp_path: Path,
) -> None:
    bench_dir, datasets = _write_decision_tree_adult_fixture(tmp_path)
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
                *_decision_tree_privjail_cmd(),
                "--remote",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=bench_dir,
            check=True,
            capture_output=True,
            text=True,
        )

        assert "Decision tree constructed (" in proc.stdout
        assert "Accuracy:" in proc.stdout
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


def _write_drive_heatmap_tdrive_fixture(tmp_path: Path) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    bench_dir = tmp_path / "drive_heatmap"
    schema_dir = bench_dir / "schema"
    data_dir.mkdir()
    schema_dir.mkdir(parents=True)
    csv_path = data_dir / "tdrive.csv"
    schema_path = schema_dir / "tdrive.json"
    pd.DataFrame(
        {
            "taxi_id": [1, 1, 1, 2, 2, 3],
            "timestamp": ["a", "b", "c", "d", "e", "f"],
            "longitude": [116.21, 116.22, 116.23, 116.61, 116.62, 116.9],
            "latitude": [39.71, 39.72, 39.73, 40.11, 40.12, 40.4],
        }
    ).to_csv(csv_path, index=False)
    schema_path.write_text(
        json.dumps(
            {
                "maxRecords": 6,
                "bound": 2,
                "taxi_id": {
                    "type": "int64",
                    "range": [1, 3],
                    "user_key": True,
                    "maxFreq": 3,
                },
                "timestamp": {"type": "string"},
                "longitude": {"type": "float64", "range": [116.0, 117.0]},
                "latitude": {"type": "float64", "range": [39.5, 40.5]},
            }
        )
    )
    datasets = _write_dataset_registry(
        tmp_path,
        {
            "../data/tdrive.csv": {
                "kind": "dataframe",
                "path": str(csv_path),
                "schema": str(schema_path),
                "options": {"shuffle": True},
            }
        },
    )
    return bench_dir, datasets


def _drive_heatmap_privjail_cmd() -> list[str]:
    return [
        sys.executable,
        str(PROJECT_ROOT / "pjbench/drive_heatmap/main_privjail.py"),
        "--eps",
        "100",
        "--max-freq",
        "2",
        "--grid-size",
        "0.1",
    ]


def test_privjail_drive_heatmap_benchmark_tiny_fixture(tmp_path: Path) -> None:
    bench_dir, _ = _write_drive_heatmap_tdrive_fixture(tmp_path)

    proc = subprocess.run(
        _drive_heatmap_privjail_cmd(),
        cwd=bench_dir,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Dataset loaded." in proc.stdout
    assert "User contribution bounded." in proc.stdout
    assert "Counts revealed." in proc.stdout
    assert "Consumed privacy budget" in proc.stdout


def test_privjail_drive_heatmap_benchmark_tiny_fixture_over_egrpc(
    tmp_path: Path,
) -> None:
    bench_dir, datasets = _write_drive_heatmap_tdrive_fixture(tmp_path)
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
                *_drive_heatmap_privjail_cmd(),
                "--remote",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=bench_dir,
            check=True,
            capture_output=True,
            text=True,
        )

        assert "Counts calculated." in proc.stdout
        assert "Counts revealed." in proc.stdout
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


def _load_benchmark_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_dpsgd_fixture(tmp_path: Path) -> tuple[Path, Path]:
    data_dir = tmp_path / "data" / "mnist"
    bench_dir = tmp_path / "dpsgd"
    schema_dir = bench_dir / "schema"
    data_dir.mkdir(parents=True)
    schema_dir.mkdir(parents=True)
    train_path = data_dir / "train.npz"
    test_path = data_dir / "test.npz"
    schema_path = schema_dir / "mnist.json"
    np.savez(
        train_path,
        x=np.array([[0, 64, 128], [255, 32, 16], [16, 48, 96]], dtype=np.int64),
        y=np.array([0, 1, 0], dtype=np.int64),
        n=np.array(3, dtype=np.int64),
    )
    np.savez(
        test_path,
        x=np.array([[0, 64, 128], [255, 32, 16]], dtype=np.float64),
        y=np.array([0, 1], dtype=np.int64),
    )
    schema_path.write_text(
        json.dumps(
            {
                "x": {
                    "dtype": "int64",
                    "shape": [None, 3],
                    "value_range": [0, 255],
                    "alignment_signature": "tiny",
                    "maxRecords": 3,
                    "bound": 1,
                },
                "y": {
                    "dtype": "int64",
                    "shape": [None],
                    "value_range": [0, 1],
                    "alignment_signature": "tiny",
                    "maxRecords": 3,
                    "bound": 1,
                },
                "n": {"dtype": "int64", "public": True},
            }
        )
    )
    datasets = _write_dataset_registry(
        tmp_path,
        {
            "../data/mnist/train.npz": {
                "kind": "ndarray",
                "path": str(train_path),
                "schema": str(schema_path),
                "budget_limit": [200.0, 1e-3],
            }
        },
    )
    return bench_dir, datasets


def _dpsgd_argv() -> list[str]:
    return [
        "main_privjail.py",
        "--num-steps",
        "1",
        "--lot-size",
        "3",
        "--hidden-dim",
        "4",
        "--pca-dim",
        "2",
        "--pca-sigma",
        "10",
        "--sgd-sigma",
        "10",
        "--eps",
        "100",
    ]


def test_privjail_dpsgd_benchmark_tiny_step(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    bench_dir, _ = _write_dpsgd_fixture(tmp_path)
    dpsgd = _load_benchmark_module(
        PROJECT_ROOT / "pjbench/dpsgd/main_privjail.py", "pjbench_dpsgd_local"
    )
    monkeypatch.chdir(bench_dir)
    monkeypatch.setattr(sys, "argv", _dpsgd_argv())
    dpsgd.main()


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
def test_privjail_dpsgd_benchmark_tiny_step_over_egrpc(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Collect local accountant cycles before egrpc changes remoteclass teardown.
    gc.collect()

    bench_dir, datasets = _write_dpsgd_fixture(tmp_path)
    dpsgd = _load_benchmark_module(
        PROJECT_ROOT / "pjbench/dpsgd/main_privjail.py", "pjbench_dpsgd_remote"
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
        while True:
            if server.poll() is not None:
                stdout, stderr = server.communicate(timeout=5)
                raise AssertionError(
                    f"privjail egrpc server exited early:\n{stdout}\n{stderr}"
                )
            try:
                pj.budgets_spent()
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)

        monkeypatch.chdir(bench_dir)
        monkeypatch.setattr(sys, "argv", _dpsgd_argv())

        dpsgd.main()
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
