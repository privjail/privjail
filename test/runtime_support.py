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

import importlib
import json
import math
import os
import socket
import sys
from pathlib import Path

import numpy as np
import pytest

import privjail as pj

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _patch_inherit_accountant_hook(
    monkeypatch: pytest.MonkeyPatch, hook: object
) -> None:
    for module_name in (
        "privjail.scalar",
        "privjail.numpy.array",
        "privjail.numpy.aggregate",
        "privjail.pandas.aggregate",
        "privjail.pandas.series",
        "privjail.pandas.dataframe",
        "privjail.pandas.functions",
        "privjail.extra",
    ):
        module = importlib.import_module(module_name)
        if hasattr(module, "post_rule_inherit_accountant"):
            monkeypatch.setattr(module, "post_rule_inherit_accountant", hook)


def _unused_localhost_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_dataset_registry(
    tmp_path: Path,
    datasets: dict[str, dict[str, object]],
) -> Path:
    """Write tmp_path/privjail.json for files under tmp_path and return
    tmp_path as the root to serve."""
    entries: dict[str, dict[str, object]] = {}
    for dataset_id, entry in datasets.items():
        normalized = dict(entry)
        data_path = os.path.relpath(str(normalized.pop("path")), tmp_path)
        normalized["schema"] = os.path.relpath(str(normalized["schema"]), tmp_path)
        normalized.setdefault("source_id", dataset_id)
        normalized.setdefault("accountant", "approx")
        normalized.setdefault("budget_limit", [1_000.0, 1e-3])
        entries[data_path] = normalized
    (tmp_path / "privjail.json").write_text(json.dumps({"datasets": entries}))
    return tmp_path


def _privjail_server_command(
    port: int,
    *,
    root: Path | None = None,
    ledger: Path | None = None,
) -> list[str]:
    command = [sys.executable, "-m", "privjail", "serve", "127.0.0.1", str(port)]
    if root is not None:
        command.extend(["--root", str(root)])
    if ledger is not None:
        command.extend(["--ledger", str(ledger)])
    return command


def _lattice_witness_payload(arr: pj.PrivNDArray) -> np.ndarray:
    assert hasattr(arr.storage, "raw")
    witness = arr.storage.raw
    assert isinstance(witness, np.ndarray)
    return witness


def _lattice_provenance(arr: pj.PrivNDArray) -> object:
    assert hasattr(arr.storage, "provenance")
    return arr.storage.provenance


def _expected_l2_clip_int64_rows(value: np.ndarray, C: int) -> np.ndarray:
    rows = value.reshape((value.shape[0], -1))
    out = []
    for i, row in enumerate(rows):
        sq_sum = int(np.square(row).sum())
        if sq_sum <= C * C:
            out.append(value[i])
            continue
        denom = math.isqrt(sq_sum)
        if denom * denom < sq_sum:
            denom += 1
        row_width_root = math.isqrt(row.size)
        row_width_slack = (
            row_width_root
            if row_width_root * row_width_root == row.size
            else row_width_root + 1
        )
        internal_c = max(C - row_width_slack, 0)
        out.append(np.floor_divide(internal_c * value[i], denom))
    return np.array(out, dtype=value.dtype)
