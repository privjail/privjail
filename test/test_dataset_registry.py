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

from contextlib import contextmanager
import json
import math
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Iterator

import numpy as np
import pandas as pd
import pytest
from egrpc.grpc_interface import remote_connected

import privjail as pj
import privjail.numpy as pnp
import privjail.pandas as ppd
from privjail.dataset_registry import (
    DatasetPolicyError,
    DatasetRegistry,
    configure_dataset_registry,
    directory_roots,
    registered_dataset,
    registered_root,
)
from privjail.runtime import none, some


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _reset_dataset_registry() -> Iterator[None]:
    configure_dataset_registry(None)
    yield
    if remote_connected():
        pj.disconnect()
    configure_dataset_registry(None)


def _write_json(path: Path, value: object) -> Path:
    path.write_text(json.dumps(value))
    return path


def _write_registry(
    tmp_path: Path, datasets: dict[str, dict[str, object]], name: str = "registry"
) -> Path:
    """Expose each dataset as <root>/<id> with its schema next to it (both
    symlinks), list them in <root>/privjail.json, and return <root>."""
    root = tmp_path / name
    root.mkdir(exist_ok=True)
    entries: dict[str, dict[str, object]] = {}
    for dataset_id, raw in datasets.items():
        entry = dict(raw)
        links = {dataset_id: entry.pop("path")}
        if isinstance(entry["schema"], str) and Path(entry["schema"]).is_absolute():
            links[f"{dataset_id}.schema.json"] = entry["schema"]
            entry["schema"] = f"{dataset_id}.schema.json"
        for link_name, target in links.items():
            link = root / link_name
            if link.is_symlink():
                link.unlink()
            link.symlink_to(Path(str(target)).resolve())
        entries[dataset_id] = entry
    _write_json(root / "privjail.json", {"datasets": entries})
    return root


def _dataframe_fixture(tmp_path: Path) -> tuple[Path, Path]:
    data_path = tmp_path / "records.csv"
    schema_path = tmp_path / "records.json"
    pd.DataFrame({"user_id": [1, 1, 2], "value": [1, 2, 3]}).to_csv(
        data_path, index=False
    )
    _write_json(
        schema_path,
        {
            "maxRecords": 3,
            "bound": 2,
            "columns": {
                "user_id": {"type": "int64", "range": [1, 2]},
                "value": {"type": "int64", "range": [0, 3]},
            },
        },
    )
    return data_path, schema_path


def _unused_localhost_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def _connected_server(
    *, datasets: Path | None = None, ledger: Path | None = None
) -> Iterator[None]:
    port = _unused_localhost_port()
    command = [sys.executable, "-m", "privjail", "serve", "127.0.0.1", str(port)]
    if datasets is not None:
        command.extend(["--root", str(datasets)])
    if ledger is not None:
        command.extend(["--ledger", str(ledger)])
    server = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    connected = False
    try:
        deadline = time.monotonic() + 15.0
        while True:
            if server.poll() is not None:
                stdout, stderr = server.communicate(timeout=5)
                raise AssertionError(
                    f"privjail egrpc server exited early:\n{stdout}\n{stderr}"
                )
            try:
                pj.connect("127.0.0.1", port)
                connected = True
                pj.budgets_spent()
                break
            except Exception:
                if connected:
                    pj.disconnect()
                    connected = False
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        yield
    finally:
        if connected:
            pj.disconnect()
        server.terminate()
        try:
            server.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.communicate(timeout=5)


def test_dataframe_ingress_defaults_cap_and_domain_validation(tmp_path: Path) -> None:
    data_path = tmp_path / "frame.csv"
    schema_path = tmp_path / "frame.json"
    pd.DataFrame({"x": [1, 2]}).to_csv(data_path, index=False)

    _write_json(
        schema_path,
        {"bound": 1, "columns": {"x": {"type": "int64", "range": [0, 2]}}},
    )
    loaded = ppd.read_csv(data_path, schema_path)
    assert loaded.maxRecords == none()

    _write_json(
        schema_path,
        {
            "maxRecords": 1,
            "bound": 1,
            "columns": {"x": {"type": "int64", "range": [0, 2]}},
        },
    )
    with pytest.raises(
        ValueError, match=r"^loaded DataFrame exceeds maxRecords limit$"
    ):
        ppd.read_csv(data_path, schema_path)

    _write_json(
        schema_path,
        {
            "maxRecords": 2,
            "bound": 1,
            "columns": {"x": {"type": "int64", "range": [0, 1]}},
        },
    )
    with pytest.raises(pj.DomainError, match="do not satisfy domain"):
        ppd.read_csv(data_path, schema_path)

    for bad_cap in (True, "2", math.nan, math.inf):
        _write_json(
            schema_path,
            {
                "maxRecords": bad_cap,
                "bound": 1,
                "columns": {"x": {"type": "int64", "range": [0, 2]}},
            },
        )
        with pytest.raises(ValueError, match="maxRecords"):
            ppd.read_csv(data_path, schema_path)

    for bad_bound in (True, "1", math.nan, math.inf):
        _write_json(
            schema_path,
            {
                "maxRecords": 2,
                "bound": bad_bound,
                "columns": {"x": {"type": "int64", "range": [0, 2]}},
            },
        )
        with pytest.raises(ValueError, match="bound"):
            ppd.read_csv(data_path, schema_path)


def test_dataframe_ingress_validates_user_max_frequency(tmp_path: Path) -> None:
    data_path, schema_path = _dataframe_fixture(tmp_path)
    schema = json.loads(schema_path.read_text())
    schema["columns"]["user_id"].update({"user_key": True, "maxFreq": 1})
    _write_json(schema_path, schema)

    registry_path = _write_registry(
        tmp_path,
        {
            "users": {
                "kind": "dataframe",
                "path": str(data_path),
                "schema": str(schema_path),
                "source_id": f"max-freq-{tmp_path.name}",
                "accountant": "approx",
                "budget_limit": [2.0, 1e-5],
            }
        },
    )
    with pytest.raises(
        ValueError, match=r"^loaded DataFrame violates user-key maxFreq limit$"
    ):
        configure_dataset_registry(registry_path)


def test_dataframe_ingress_rejects_duplicate_column_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_path, schema_path = _dataframe_fixture(tmp_path)
    duplicate_columns = pd.DataFrame([[1, 2]], columns=["x", "x"])
    monkeypatch.setattr(ppd.io.pd, "read_csv", lambda _: duplicate_columns)

    with pytest.raises(ValueError, match=r"^DataFrame columns must be unique$"):
        ppd.read_csv(data_path, schema_path)


def test_dataframe_unit_schema_rejects_contradictions(tmp_path: Path) -> None:
    data_path, schema_path = _dataframe_fixture(tmp_path)
    schema = json.loads(schema_path.read_text())
    schema["unit"] = "row"
    schema["columns"]["user_id"]["user_key"] = True
    _write_json(schema_path, schema)
    with pytest.raises(ValueError, match="cannot combine unit: row"):
        ppd.read_csv(data_path, schema_path)

    schema.pop("unit")
    schema["columns"]["value"]["user_key"] = True
    _write_json(schema_path, schema)
    with pytest.raises(ValueError, match="at most one user_key"):
        ppd.read_csv(data_path, schema_path)

    schema["columns"]["user_id"].pop("user_key")
    schema["columns"]["value"].pop("user_key")
    schema["columns"]["value"]["maxFreq"] = 3
    _write_json(schema_path, schema)
    with pytest.raises(ValueError, match="maxFreq requires user_key"):
        ppd.read_csv(data_path, schema_path)


def test_ndarray_ingress_unknown_facts_and_exact_norm_checks(tmp_path: Path) -> None:
    data_path = tmp_path / "arrays.npz"
    schema_path = tmp_path / "arrays.json"
    np.savez(
        data_path,
        x=np.array([[3, 4], [0, 0]], dtype=np.int64),
        f=np.array([[0.25, 0.5]], dtype=np.float64),
    )

    _write_json(
        schema_path,
        {
            "x": {"dtype": "int64", "shape": [None, 2]},
            "f": {"dtype": "float64", "shape": [None, 2]},
        },
    )
    loaded = pnp.load(data_path, schema_path)
    x = loaded["x"]
    f = loaded["f"]
    assert isinstance(x, pj.PrivNDArray)
    assert isinstance(f, pj.PrivNDArray)
    assert x.maxRecords == none()
    assert x.domain == pj.ndDomainInt64()
    assert f.domain == pj.ndDomainFloat64(False)

    schema = {
        "x": {
            "dtype": "int64",
            "shape": [None, 2],
            "linf": 4,
            "l1": 7,
            "l2": 5,
        },
        "f": {"dtype": "float64", "shape": [None, 2]},
    }
    _write_json(schema_path, schema)
    checked = pnp.load(data_path, schema_path)["x"]
    assert isinstance(checked, pj.PrivNDArray)
    assert checked.domain == pj.ndDomainInt64(linf=4, l1=7, l2=5)

    schema["x"]["l1"] = 6
    _write_json(schema_path, schema)
    with pytest.raises(pj.DomainError, match="per-record l1"):
        pnp.load(data_path, schema_path)

    schema["x"]["l1"] = 7
    schema["x"]["l2"] = 4
    _write_json(schema_path, schema)
    with pytest.raises(pj.DomainError, match="per-record l2"):
        pnp.load(data_path, schema_path)

    for field, bad_value in (("linf", True), ("bound", "1"), ("maxRecords", 1.5)):
        invalid_schema = {
            "x": {"dtype": "int64", "shape": [None, 2], field: bad_value},
            "f": {"dtype": "float64", "shape": [None, 2]},
        }
        _write_json(schema_path, invalid_schema)
        with pytest.raises(ValueError, match=field):
            pnp.load(data_path, schema_path)


def test_ndarray_int64_min_linf_validation_is_exact(tmp_path: Path) -> None:
    data_path = tmp_path / "int64_min.npz"
    schema_path = tmp_path / "int64_min.json"
    np.savez(data_path, x=np.array([[np.iinfo(np.int64).min]], dtype=np.int64))

    schema = {"x": {"dtype": "int64", "shape": [None, 1], "linf": 2**63}}
    _write_json(schema_path, schema)
    loaded = pnp.load(data_path, schema_path)["x"]
    assert isinstance(loaded, pj.PrivNDArray)

    schema["x"]["linf"] = 2**63 - 1
    _write_json(schema_path, schema)
    with pytest.raises(pj.DomainError, match="linf"):
        pnp.load(data_path, schema_path)


def test_ndarray_ingress_rejects_false_finite_and_alignment(tmp_path: Path) -> None:
    data_path = tmp_path / "bad_arrays.npz"
    schema_path = tmp_path / "bad_arrays.json"
    np.savez(
        data_path,
        f=np.array([[math.nan]], dtype=np.float64),
        a=np.zeros((2, 1), dtype=np.int64),
        b=np.zeros((3, 1), dtype=np.int64),
    )

    _write_json(
        schema_path,
        {
            "f": {"dtype": "float64", "shape": [None, 1], "finite": True},
            "a": {"dtype": "int64", "shape": [None, 1]},
            "b": {"dtype": "int64", "shape": [None, 1]},
        },
    )
    with pytest.raises(pj.DomainError, match="NaN or infinite"):
        pnp.load(data_path, schema_path)

    _write_json(
        schema_path,
        {
            "f": {"dtype": "float64", "shape": [None, 1]},
            "a": {
                "dtype": "int64",
                "shape": [None, 1],
                "alignment_signature": "same",
            },
            "b": {
                "dtype": "int64",
                "shape": [None, 1],
                "alignment_signature": "same",
            },
        },
    )
    with pytest.raises(ValueError, match="equal record-axis lengths"):
        pnp.load(data_path, schema_path)


def test_registered_startup_rejects_lying_domain_facts(tmp_path: Path) -> None:
    frame_path, frame_schema = _dataframe_fixture(tmp_path)
    frame_payload = json.loads(frame_schema.read_text())
    frame_payload["columns"]["value"]["range"] = [0, 2]
    _write_json(frame_schema, frame_payload)
    frame_registry = _write_registry(
        tmp_path,
        {
            "frame": {
                "kind": "dataframe",
                "path": str(frame_path),
                "schema": str(frame_schema),
                "source_id": f"lying-frame-{tmp_path.name}",
                "accountant": "approx",
                "budget_limit": [2.0, 1e-5],
            }
        },
    )
    with pytest.raises(pj.DomainError, match="do not satisfy domain"):
        configure_dataset_registry(frame_registry)

    array_path = tmp_path / "lying.npz"
    array_schema = tmp_path / "lying.json"
    np.savez(
        array_path,
        x=np.array([[3, 4]], dtype=np.int64),
        f=np.array([[math.nan]], dtype=np.float64),
    )

    def reject_array_schema(
        x_facts: dict[str, object],
        f_facts: dict[str, object],
        match: str,
    ) -> None:
        _write_json(
            array_schema,
            {
                "x": {
                    "dtype": "int64",
                    "shape": [None, 2],
                    "bound": 1,
                    **x_facts,
                },
                "f": {
                    "dtype": "float64",
                    "shape": [None, 1],
                    "bound": 1,
                    **f_facts,
                },
            },
        )
        registry_path = _write_registry(
            tmp_path,
            {
                "array": {
                    "kind": "ndarray",
                    "path": str(array_path),
                    "schema": str(array_schema),
                    "source_id": f"lying-array-{tmp_path.name}",
                    "accountant": "pure",
                    "budget_limit": 2.0,
                }
            },
        )
        with pytest.raises(pj.DomainError, match=match):
            configure_dataset_registry(registry_path)

    reject_array_schema({"linf": 3}, {}, "linf")
    reject_array_schema({"linf": 4, "l1": 6}, {}, "per-record l1")
    reject_array_schema({"linf": 4, "l2": 4}, {}, "per-record l2")
    reject_array_schema({"linf": 4}, {"finite": True}, "NaN or infinite")


def test_registry_policy_types_are_strict(tmp_path: Path) -> None:
    data_path, schema_path = _dataframe_fixture(tmp_path)
    base = {
        "kind": "dataframe",
        "path": str(data_path),
        "schema": str(schema_path),
        "source_id": f"strict-policy-{tmp_path.name}",
        "accountant": "approx",
        "budget_limit": [2.0, 1e-5],
    }

    for bad_budget in ([2.0, True], [2.0, "0.001"], [math.inf, 1e-5]):
        registry_path = _write_registry(
            tmp_path, {"data": {**base, "budget_limit": bad_budget}}
        )
        with pytest.raises(DatasetPolicyError, match="budget_limit"):
            DatasetRegistry.load(directory_roots(registry_path), None)

    for bad_schema in (1, "../records.json", "./records.json"):
        registry_path = _write_registry(
            tmp_path, {"data": {**base, "schema": bad_schema}}
        )
        with pytest.raises(DatasetPolicyError, match="dataset schema"):
            DatasetRegistry.load(directory_roots(registry_path), None)


def test_registry_reconfiguration_and_aliases_reuse_one_root(tmp_path: Path) -> None:
    data_path, schema_path = _dataframe_fixture(tmp_path)
    source_id = f"alias-source-{tmp_path.name}"
    policy = {
        "kind": "dataframe",
        "path": str(data_path),
        "schema": str(schema_path),
        "source_id": source_id,
        "accountant": "pure",
        "budget_limit": 1.0,
    }
    registry_path = _write_registry(tmp_path, {"first": policy, "second": policy})

    with pytest.warns(RuntimeWarning, match="restart persistence is disabled"):
        configure_dataset_registry(registry_path)
    first_root = registered_root(registered_dataset(str(registry_path / "first"), "dataframe"))
    second_root = registered_root(registered_dataset(str(registry_path / "second"), "dataframe"))
    assert first_root is second_root
    assert first_root.accounting_group is second_root.accounting_group
    first_root.spend(0.2)

    with pytest.warns(RuntimeWarning, match="restart persistence is disabled"):
        configure_dataset_registry(registry_path)
    reconfigured = registered_root(registered_dataset(str(registry_path / "first"), "dataframe"))
    assert reconfigured is first_root
    assert reconfigured.budget_spent == pytest.approx(0.2)

    configure_dataset_registry(None)
    assert source_id not in pj.budgets_spent()

    other_source = f"other-source-{tmp_path.name}"
    other_registry = _write_registry(
        tmp_path, {"other": {**policy, "source_id": other_source}}, name="other"
    )
    with pytest.warns(RuntimeWarning):
        configure_dataset_registry(other_registry)
    state = pj.budgets_spent()
    assert source_id not in state
    assert other_source in state

    with pytest.warns(RuntimeWarning):
        configure_dataset_registry(registry_path)
    assert pj.budgets_spent()[source_id][1] == pytest.approx(0.2)


def test_registry_without_ledger_warns_and_creates_no_database(tmp_path: Path) -> None:
    data_path, schema_path = _dataframe_fixture(tmp_path)
    registry_path = _write_registry(
        tmp_path,
        {
            "frame": {
                "kind": "dataframe",
                "path": str(data_path),
                "schema": str(schema_path),
                "source_id": f"no-ledger-{tmp_path.name}",
                "accountant": "pure",
                "budget_limit": 1.0,
            }
        },
    )
    before = {path.name for path in tmp_path.iterdir()}
    with pytest.warns(RuntimeWarning, match="restart persistence is disabled"):
        configure_dataset_registry(registry_path, ledger_path=None)
    after = {path.name for path in tmp_path.iterdir()}
    assert after == before
    assert not any(
        path.suffix in {".db", ".sqlite", ".sqlite3"} for path in tmp_path.iterdir()
    )


def test_proto_exposes_only_registered_dataset_loaders() -> None:
    proto = pj.proto_file_content()
    # egrpc prefixes each service with its (hex-encoded) module name.
    services = [
        line.split()[1] for line in proto.splitlines() if line.startswith("service ")
    ]
    assert any(s.endswith("__read_registered_csvFunctionService") for s in services)
    assert any(s.endswith("__load_registered_ndarrayFunctionService") for s in services)
    assert "_read_csv_impl" not in proto
    assert not any(s.endswith("__read_csvFunctionService") for s in services)
    assert not any(s.endswith("__loadFunctionService") for s in services)


def test_no_ledger_root_spends_are_thread_safe(tmp_path: Path) -> None:
    data_path, schema_path = _dataframe_fixture(tmp_path)
    source_id = f"thread-memory-{tmp_path.name}"
    registry_path = _write_registry(
        tmp_path,
        {
            "frame": {
                "kind": "dataframe",
                "path": str(data_path),
                "schema": str(schema_path),
                "source_id": source_id,
                "accountant": "pure",
                "budget_limit": 1.0,
            }
        },
    )
    with pytest.warns(RuntimeWarning):
        configure_dataset_registry(registry_path)
    root = registered_root(registered_dataset(str(registry_path / "frame"), "dataframe"))
    barrier = threading.Barrier(20)

    def spend() -> None:
        barrier.wait()
        root.spend(0.025)

    threads = [threading.Thread(target=spend) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    root.refresh_root_budget_spent()
    assert root.budget_spent == pytest.approx(0.5)


def test_remote_loads_use_only_registered_owner_policy(tmp_path: Path) -> None:
    frame_path, frame_schema = _dataframe_fixture(tmp_path)
    array_path = tmp_path / "remote.npz"
    array_schema = tmp_path / "remote.json"
    np.savez(array_path, x=np.array([[3, 4]], dtype=np.int64))
    _write_json(
        array_schema,
        {
            "x": {
                "dtype": "int64",
                "shape": [None, 2],
                "linf": 4,
                "maxRecords": 1,
                "bound": 2,
            }
        },
    )
    frame_policy = {
        "kind": "dataframe",
        "path": str(frame_path),
        "schema": str(frame_schema),
        "source_id": f"remote-frame-{tmp_path.name}",
        "accountant": "approx",
        "budget_limit": [2.0, 1e-4],
    }
    registry_path = _write_registry(
        tmp_path,
        {
            "frame": frame_policy,
            "frame_alias": frame_policy,
            "array": {
                "kind": "ndarray",
                "path": str(array_path),
                "schema": str(array_schema),
                "source_id": f"remote-array-{tmp_path.name}",
                "accountant": "pure",
                "budget_limit": 1.0,
            },
        },
    )

    with _connected_server(datasets=registry_path):
        # These client arguments are deliberately invalid; remote mode sends
        # only the logical lookup key and uses owner policy on the server.
        frame = ppd.read_csv(
            str(registry_path / "frame"),
            tmp_path / "missing-client-schema.json",
            accountant="pure",
            budget_limit=0.0,
            shuffle=True,
        )
        alias = ppd.read_csv(str(registry_path / "frame_alias"))
        arrays = pnp.load(
            str(registry_path / "array"),
            tmp_path / "missing-client-array-schema.json",
            accountant="approx",
            budget_limit=(0.0, 0.0),
        )
        assert frame.bound == 2
        assert frame.maxRecords == some(3)
        assert alias.bound == frame.bound
        assert isinstance(arrays["x"], pj.PrivNDArray)
        assert arrays["x"].domain == pj.ndDomainInt64(linf=4)
        assert pj.budgets_spent() == {
            f"remote-frame-{tmp_path.name}": ("approx", (0.0, 0.0)),
            f"remote-array-{tmp_path.name}": ("pure", 0.0),
        }
        state = pj.accountant_state()
        assert state[f"remote-frame-{tmp_path.name}"].budget_limit == pytest.approx(
            (2.0, 1e-4)
        )
        assert state[f"remote-array-{tmp_path.name}"].budget_limit == pytest.approx(1.0)
        with pytest.raises(Exception):
            ppd.read_csv(str(frame_path))


def test_remote_loads_are_denied_without_registry(tmp_path: Path) -> None:
    frame_path, frame_schema = _dataframe_fixture(tmp_path)
    with _connected_server():
        with pytest.raises(Exception):
            ppd.read_csv(str(frame_path), frame_schema)


def test_ledger_rehydrates_authoritative_spend_across_restart(tmp_path: Path) -> None:
    frame_path, frame_schema = _dataframe_fixture(tmp_path)
    source_id = f"persistent-{tmp_path.name}"
    registry_path = _write_registry(
        tmp_path,
        {
            "frame": {
                "kind": "dataframe",
                "path": str(frame_path),
                "schema": str(frame_schema),
                "source_id": source_id,
                "accountant": "pure",
                "budget_limit": 1.0,
            }
        },
    )
    ledger_path = tmp_path / "budgets.sqlite3"

    with _connected_server(datasets=registry_path, ledger=ledger_path):
        rows, _cols = ppd.read_csv(str(registry_path / "frame")).shape
        rows.reveal(eps=0.25)
        assert pj.budgets_spent()[source_id][1] == pytest.approx(0.25)

    with _connected_server(datasets=registry_path, ledger=ledger_path):
        assert pj.budgets_spent()[source_id][1] == pytest.approx(0.25)
        rows, _cols = ppd.read_csv(str(registry_path / "frame")).shape
        rows.reveal(eps=0.25)
        assert pj.budgets_spent()[source_id][1] == pytest.approx(0.5)


def test_ledger_policy_fingerprint_requires_explicit_migration(tmp_path: Path) -> None:
    frame_path, frame_schema = _dataframe_fixture(tmp_path)
    source_id = f"fingerprint-{tmp_path.name}"

    def registry(limit: float, name: str) -> Path:
        return _write_registry(
            tmp_path,
            {
                "frame": {
                    "kind": "dataframe",
                    "path": str(frame_path),
                    "schema": str(frame_schema),
                    "source_id": source_id,
                    "accountant": "pure",
                    "budget_limit": limit,
                }
            },
            name=name,
        )

    original = registry(1.0, "original")
    changed = registry(2.0, "changed")
    ledger_path = tmp_path / "fingerprint.sqlite3"
    with _connected_server(datasets=original, ledger=ledger_path):
        pass

    command = [
        sys.executable,
        "-m",
        "privjail",
        "serve",
        "127.0.0.1",
        str(_unused_localhost_port()),
        "--root",
        str(changed),
        "--ledger",
        str(ledger_path),
    ]
    failed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert failed.returncode != 0
    assert "explicit ledger migration is required" in failed.stderr


@pytest.mark.parametrize(
    ("encoded_spend", "error_type", "error_match"),
    [
        ("[NaN, 0.0]", RuntimeError, "invalid approximate-DP budget"),
        ("[1.1, 0.0]", DatasetPolicyError, "ledger spend exceeds configured limit"),
    ],
)
def test_corrupted_ledger_spend_fails_closed_on_refresh(
    tmp_path: Path,
    encoded_spend: str,
    error_type: type[Exception],
    error_match: str,
) -> None:
    frame_path, frame_schema = _dataframe_fixture(tmp_path)
    registry_path = _write_registry(
        tmp_path,
        {
            "frame": {
                "kind": "dataframe",
                "path": str(frame_path),
                "schema": str(frame_schema),
                "source_id": f"corrupt-{tmp_path.name}",
                "accountant": "approx",
                "budget_limit": [1.0, 1e-4],
            }
        },
    )
    ledger_path = tmp_path / "corrupt.sqlite3"
    configure_dataset_registry(registry_path, ledger_path)
    configure_dataset_registry(None)
    with sqlite3.connect(ledger_path) as conn:
        conn.execute(
            "UPDATE source_budgets SET budget_spent = ?",
            (encoded_spend,),
        )
        conn.commit()

    with pytest.raises(error_type, match=error_match):
        configure_dataset_registry(registry_path, ledger_path)


def test_ledger_serializes_concurrent_root_spends(tmp_path: Path) -> None:
    frame_path, frame_schema = _dataframe_fixture(tmp_path)
    source_id = f"concurrent-{tmp_path.name}"
    registry_path = _write_registry(
        tmp_path,
        {
            "frame": {
                "kind": "dataframe",
                "path": str(frame_path),
                "schema": str(frame_schema),
                "source_id": source_id,
                "accountant": "pure",
                "budget_limit": 1.0,
            }
        },
    )
    ledger_path = tmp_path / "concurrent.sqlite3"
    configure_dataset_registry(registry_path, ledger_path)
    configure_dataset_registry(None)

    # One process-local root may receive concurrent callers.  SQLite remains
    # the authority for this case too.
    configure_dataset_registry(registry_path, ledger_path)
    threaded_root = registered_root(registered_dataset(str(registry_path / "frame"), "dataframe"))
    barrier = threading.Barrier(10)

    def spend_thread() -> None:
        barrier.wait()
        threaded_root.spend(0.02)

    threads = [threading.Thread(target=spend_thread) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    threaded_root.refresh_root_budget_spent()
    assert threaded_root.budget_spent == pytest.approx(0.2)
    configure_dataset_registry(None)

    script = (
        "from privjail.dataset_registry import configure_dataset_registry, "
        "registered_dataset, registered_root; "
        f"configure_dataset_registry({str(registry_path)!r}, {str(ledger_path)!r}); "
        f"registered_root(registered_dataset({str(registry_path / 'frame')!r}, "
        "'dataframe')).spend(0.5)"
    )
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", script],
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    results = [process.communicate(timeout=30) for process in processes]
    return_codes = [process.returncode for process in processes]
    assert sorted(return_codes) == [0, 1]
    assert any("BudgetExceededError" in stderr for _stdout, stderr in results)

    configure_dataset_registry(registry_path, ledger_path)
    root = registered_root(registered_dataset(str(registry_path / "frame"), "dataframe"))
    root.refresh_root_budget_spent()
    assert root.budget_spent == pytest.approx(0.7)


def test_dataset_manifests_use_nonvacuous_approximate_limits() -> None:
    manifests = [
        PROJECT_ROOT / "examples/privjail.json",
    ]
    for manifest in manifests:
        payload = json.loads(manifest.read_text())
        for policy in payload["datasets"].values():
            if policy["accountant"] != "approx":
                continue
            eps, delta = policy["budget_limit"]
            assert math.isfinite(eps) and 0.0 <= eps <= 1_000.0
            assert math.isfinite(delta) and 0.0 <= delta < 1.0


def test_repository_dataframe_schemas_separate_metadata_from_columns() -> None:
    schemas = [
        PROJECT_ROOT / "examples/schema/adult.json",
    ]

    for schema_path in schemas:
        payload = json.loads(schema_path.read_text())
        assert isinstance(payload["maxRecords"], int)
        assert isinstance(payload["bound"], int)
        columns = payload["columns"]
        assert isinstance(columns, dict) and columns
        assert "maxRecords" not in columns
        assert "bound" not in columns
        assert all(
            isinstance(spec, dict) and "type" in spec for spec in columns.values()
        )
