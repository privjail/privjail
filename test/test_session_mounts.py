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
from pathlib import Path

import pandas as pd
import pytest

import privjail as pj
import privjail.pandas as ppd
from privjail.dataset_registry import configure_dataset_registry


@pytest.fixture(autouse=True)
def _reset_dataset_registry() -> object:
    configure_dataset_registry(None)
    yield
    configure_dataset_registry(None)


def _data_root(tmp_path: Path, policy: dict[str, object] | None) -> Path:
    """A data directory with train.csv, other.csv and, if given, privjail.json."""
    root = tmp_path / "data"
    root.mkdir()
    frame = pd.DataFrame({"value": [1, 2, 3]})
    frame.to_csv(root / "train.csv", index=False)
    frame.to_csv(root / "other.csv", index=False)
    (root / "schema.json").write_text(
        json.dumps(
            {"maxRecords": 3, "bound": 1, "columns": {"value": {"type": "int64", "range": [0, 3]}}}
        )
    )
    if policy is not None:
        (root / "privjail.json").write_text(json.dumps({"datasets": policy}))
    return root


def _train_policy(**overrides: object) -> dict[str, object]:
    return {
        "train.csv": {
            "kind": "dataframe",
            "schema": "schema.json",
            "accountant": "pure",
            "budget_limit": 1.0,
            **overrides,
        }
    }


def _mount_point(tmp_path: Path) -> Path:
    mnt = tmp_path / "mnt"
    mnt.mkdir()
    return mnt


def test_local_session_mounts_apply_owner_policy(tmp_path: Path) -> None:
    root = _data_root(tmp_path, _train_policy())
    mnt = _mount_point(tmp_path)
    with pytest.warns(RuntimeWarning, match="ledger is disabled"):
        session = pj.local_session(mounts={str(root): str(mnt)})
    with session:
        # Client-side schema and budget arguments do not override the owner.
        df = ppd.read_csv(str(mnt / "train.csv"), "missing.json", budget_limit=100.0)
        assert df.bound == 1
        # Budgets are named by the canonical path of the file on the server.
        assert pj.budgets_spent()[str(root / "train.csv")] == ("pure", 0.0)
        assert pj.accountant_state()[str(root / "train.csv")].budget_limit == pytest.approx(1.0)

        with pytest.raises(PermissionError, match="not listed in privjail.json"):
            ppd.read_csv(str(mnt / "other.csv"))
        with pytest.raises(PermissionError, match="not under a mounted directory"):
            ppd.read_csv(str(root / "train.csv"))


def test_owner_source_id_names_the_budget(tmp_path: Path) -> None:
    root = _data_root(tmp_path, _train_policy(source_id="adult"))
    mnt = _mount_point(tmp_path)
    with pytest.warns(RuntimeWarning):
        session = pj.local_session(mounts={str(root): str(mnt)})
    with session:
        ppd.read_csv(str(mnt / "train.csv"))
        spent = pj.budgets_spent()
        assert "adult" in spent and str(root / "train.csv") not in spent


def test_root_without_policy_file_denies_loads(tmp_path: Path) -> None:
    root = _data_root(tmp_path, None)
    mnt = _mount_point(tmp_path)
    with pytest.warns(RuntimeWarning, match="has no privjail.json"):
        session = pj.local_session(mounts={str(root): str(mnt)})
    with session:
        with pytest.raises(PermissionError, match="not listed in privjail.json"):
            ppd.read_csv(str(mnt / "train.csv"))


def test_spawn_session_mounts_keep_budgets_in_ledger(tmp_path: Path) -> None:
    root = _data_root(tmp_path, _train_policy())
    mnt = _mount_point(tmp_path)
    ledger = tmp_path / "ledger.sqlite3"
    name = str(root / "train.csv")

    with pj.spawn_session(mounts={str(root): str(mnt)}, ledger=str(ledger)):
        rows, _cols = ppd.read_csv(str(mnt / "train.csv")).shape
        rows.reveal(eps=0.25)
        assert pj.budgets_spent()[name][1] == pytest.approx(0.25)

    with pj.spawn_session(mounts={str(root): str(mnt)}, ledger=str(ledger)):
        assert pj.budgets_spent()[name][1] == pytest.approx(0.25)
        rows, _cols = ppd.read_csv(str(mnt / "train.csv")).shape
        rows.reveal(eps=0.25)
        assert pj.budgets_spent()[name][1] == pytest.approx(0.5)


def test_listed_but_missing_files_are_skipped(tmp_path: Path) -> None:
    root = _data_root(tmp_path, {**_train_policy(), "missing.csv": _train_policy()["train.csv"]})
    mnt = _mount_point(tmp_path)
    with pytest.warns(RuntimeWarning, match="does not exist"):
        session = pj.local_session(mounts={str(root): str(mnt)})
    with session:
        ppd.read_csv(str(mnt / "train.csv"))
        with pytest.raises(PermissionError, match="not listed in privjail.json"):
            ppd.read_csv(str(mnt / "missing.csv"))
