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

import math
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import privjail as pj
import privjail.pandas as ppd
import privjail.runtime as runtime
from privjail.accountants import (
    ApproxDPAccountant,
    PureDPAccountant,
)
from privjail.util import DPError

from test.runtime_support import (
    PROJECT_ROOT,
    _patch_inherit_accountant_hook,
    _privjail_server_command,
    _unused_localhost_port,
    _write_dataset_registry,
)


def test_pandas_crosstab_uses_verified_rule_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import privjail.mechanism as mechanism

    monkeypatch.setattr(
        mechanism._np.random,
        "laplace",
        lambda *, loc, scale, size=None: np.asarray(loc, dtype=np.float64),
    )

    accountant = ApproxDPAccountant()
    index = pj.PrivSeries(
        value=pd.Series(["F", "M", "F", "F"], dtype="string"),
        domain=pj.string(pj.stringCategorical(["F", "M"])),
        align=17,
        bound=5,
        maxRecords=4,
        accountant=accountant,
    )
    columns = pj.PrivSeries(
        value=pd.Series(["<=50K", ">50K", "<=50K", ">50K"], dtype="string"),
        domain=pj.string(pj.stringCategorical(["<=50K", ">50K"])),
        align=17,
        bound=5,
        maxRecords=4,
        accountant=accountant,
    )
    calls: list[tuple[object, tuple[object, ...], str, str]] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        calls.append((result, inputs, rule, kind))
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    out = ppd.crosstab(index, columns)

    expected = (
        pd.crosstab(np.asarray(index._value), np.asarray(columns._value))
        .reindex(["F", "M"], axis="index")
        .reindex(["<=50K", ">50K"], axis="columns")
        .fillna(0)
        .astype("int64")
    )
    pd.testing.assert_frame_equal(out._value, expected)
    assert isinstance(out, pj.PrivAggDataFrame)
    assert out.layout == pj.flat()
    assert out.domain == [pj.int64(pj.any())]
    assert len(out.bound) == 1
    assert out.bound[0].l0 == runtime.none()
    assert out.bound[0].linf == runtime.none()
    assert out.bound[0].l2 == runtime.none()
    assert out.bound[0].l1 == runtime.some(pj.aggScalarNat(5))
    assert out.accountant is accountant
    assert len(calls) == 1
    assert calls[0][0] is out
    assert calls[0][1] == (index, columns)
    assert calls[0][2:] == ("PrivJail.crosstabSeriesRule", "function")

    released = out.reveal(mech="laplace", scale=8.0)
    pd.testing.assert_frame_equal(released, expected.astype("float64"))


def test_extra_gini_score_uses_verified_rule_and_accountant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accountant = ApproxDPAccountant()
    split = pj.PrivSeries(
        value=pd.Series(["A", "A", "B", "A"], dtype="string"),
        domain=pj.string(pj.stringCategorical(["A", "B"])),
        align=23,
        bound=1,
        maxRecords=4,
        accountant=accountant,
    )
    target = pj.PrivSeries(
        value=pd.Series(["yes", "no", "yes", "yes"], dtype="string"),
        domain=pj.string(pj.stringCategorical(["yes", "no"])),
        align=23,
        bound=1,
        maxRecords=4,
        accountant=accountant,
    )
    calls: list[tuple[object, tuple[object, ...], str, str]] = []

    def spy_hook(
        result: object,
        *,
        inputs: tuple[object, ...],
        rule: str,
        kind: str,
    ) -> object:
        calls.append((result, inputs, rule, kind))
        return pj.post_rule_inherit_accountant(
            result, inputs=inputs, rule=rule, kind=kind
        )

    _patch_inherit_accountant_hook(monkeypatch, spy_hook)

    assert not hasattr(split, "gini_score")

    out = pj.extra.gini_score(split, target, k=4)

    assert isinstance(out, pj.PrivFloat)
    assert out._valueInt == -22
    assert out._k == 4
    assert out._boundInt == 32
    assert out._valueInt / (2**out._k) == pytest.approx(-22 / 16)
    assert out._boundInt / (2**out._k) == pytest.approx(2.0)
    assert out.accountant is accountant
    assert len(calls) == 1
    assert calls[0][0] is out
    assert calls[0][1] == (split, target, 4)
    assert calls[0][2:] == ("PrivJail.Extra.giniScoreSeriesRule", "function")


def test_extra_gini_score_supports_general_finite_distance() -> None:
    split_values = ["A", "A", "B", "A"]
    target_values = ["yes", "no", "yes", "yes"]
    split_b1 = pj.PrivSeries(
        value=pd.Series(split_values, dtype="string"),
        domain=pj.string(pj.stringCategorical(["A", "B"])),
        align=31,
        bound=1,
        maxRecords=4,
    )
    target_b1 = pj.PrivSeries(
        value=pd.Series(target_values, dtype="string"),
        domain=pj.string(pj.stringCategorical(["yes", "no"])),
        align=31,
        bound=1,
        maxRecords=4,
    )
    split_b3 = pj.PrivSeries(
        value=pd.Series(split_values, dtype="string"),
        domain=pj.string(pj.stringCategorical(["A", "B"])),
        align=32,
        bound=3,
        maxRecords=4,
    )
    target_b3 = pj.PrivSeries(
        value=pd.Series(target_values, dtype="string"),
        domain=pj.string(pj.stringCategorical(["yes", "no"])),
        align=32,
        bound=3,
        maxRecords=4,
    )

    out_b1 = pj.extra.gini_score(split_b1, target_b1, k=4)
    out_b3 = pj.extra.gini_score(split_b3, target_b3, k=4)

    assert out_b3._valueInt == out_b1._valueInt == -22
    assert out_b1._boundInt / (2**out_b1._k) == pytest.approx(2.0)
    assert out_b3._boundInt == 2 * 3 * (2**out_b3._k)
    assert out_b3._boundInt / (2**out_b3._k) == pytest.approx(6.0)


def test_extra_gini_score_auto_scale_k() -> None:
    split = pj.PrivSeries(
        value=pd.Series(["A", "A", "B", "A"], dtype="string"),
        domain=pj.string(pj.stringCategorical(["A", "B"])),
        align=23,
        bound=1,
        maxRecords=4,
    )
    target = pj.PrivSeries(
        value=pd.Series(["yes", "no", "yes", "yes"], dtype="string"),
        domain=pj.string(pj.stringCategorical(["yes", "no"])),
        align=23,
        bound=1,
        maxRecords=4,
    )

    out = pj.extra.gini_score(split, target)

    assert isinstance(out, pj.PrivFloat)
    assert out._k == 51
    assert out._boundInt / (2**out._k) == pytest.approx(2.0)
    assert out._valueInt / (2**out._k) == pytest.approx(-4 / 3)

    # Here the exact-float output envelope is tighter than the int64
    # contingency-table envelope.
    with pytest.raises(ValueError, match="fixed-point execution envelope"):
        pj.extra.gini_score(split, target, k=52)


def test_extra_gini_score_int64_execution_boundary() -> None:
    split = pj.PrivSeries(
        value=pd.Series(["A", "A", "B", "A"], dtype="string"),
        domain=pj.string(pj.stringCategorical(["A", "B"])),
        align=23,
        bound=1,
        maxRecords=50_000,
    )
    target = pj.PrivSeries(
        value=pd.Series(["yes", "no", "yes", "yes"], dtype="string"),
        domain=pj.string(pj.stringCategorical(["yes", "no"])),
        align=23,
        bound=1,
        maxRecords=50_000,
    )

    # floor(log2((2^63 - 1) / 50_000^2)) = 31.  The exact-float
    # envelope would allow k=37, so this specifically exercises the new
    # int64 intermediate guard.
    automatic = pj.extra.gini_score(split, target)
    explicit = pj.extra.gini_score(split, target, k=31)
    assert automatic._k == 31
    assert explicit._valueInt == automatic._valueInt

    with pytest.raises(ValueError, match="fixed-point execution envelope"):
        pj.extra.gini_score(split, target, k=32)
    with pytest.raises(ValueError, match="fixed-point execution envelope"):
        pj.extra.gini_score(split, target, k=1_000_000)


def test_extra_gini_score_auto_scale_rejects_impossible_record_cap() -> None:
    impossible_cap = 3_037_000_500
    split = pj.PrivSeries(
        value=pd.Series(["A"], dtype="string"),
        domain=pj.string(pj.stringCategorical(["A"])),
        align=23,
        bound=1,
        maxRecords=impossible_cap,
    )
    target = pj.PrivSeries(
        value=pd.Series(["yes"], dtype="string"),
        domain=pj.string(pj.stringCategorical(["yes"])),
        align=23,
        bound=1,
        maxRecords=impossible_cap,
    )

    with pytest.raises(ValueError, match="cannot choose a safe fixed-point scale"):
        pj.extra.gini_score(split, target)


def test_extra_gini_score_matches_manual_adult_columns() -> None:
    data_path = PROJECT_ROOT / "examples/data/adult_train.csv"
    if not data_path.exists():
        pytest.skip(f"{data_path} not found; run examples/download_dataset_adult.bash")
    schema_path = PROJECT_ROOT / "examples/schema/adult.json"
    schema = json.loads(schema_path.read_text())
    df = ppd.read_csv(str(data_path), str(schema_path)).dropna()
    target = df["income"]

    split_series: dict[str, pj.PrivSeries] = {"workclass": df["workclass"]}
    for name in ("educational-num", "age"):
        lo, hi = schema["columns"][name]["range"]
        delta = (hi - lo) / 20
        bins = [lo + i * delta for i in range(21)]
        labels = [lo + i * delta / 2 for i in range(20)]
        split_series[name] = ppd.cut(
            df[name], bins=bins, labels=labels, right=False, include_lowest=True
        )

    for name, split in split_series.items():
        result = pj.extra.gini_score(split, target)
        row_targets = list(split._value.cat.categories)
        col_targets = list(target._value.cat.categories)
        contingency = (
            pd.crosstab(np.asarray(split._value), np.asarray(target._value))
            .reindex(index=row_targets, columns=col_targets, fill_value=0)
            .astype("int64")
        )
        row_counts = contingency.sum(axis=1)
        nonempty = row_counts != 0
        manual = float(
            (
                contingency.mul(contingency).sum(axis=1)[nonempty]
                / row_counts[nonempty]
                - row_counts[nonempty]
            ).sum()
        )
        fixed = result._valueInt / (2**result._k)
        rounding_bound = int(nonempty.sum()) / (2**result._k)

        assert result._k == 31
        assert fixed <= manual + 1e-10, name
        assert manual - fixed <= rounding_bound + 1e-10, name


def test_pandas_crosstab_guards() -> None:
    index = pj.PrivSeries(
        value=pd.Series(["F", "M"], dtype="string"),
        domain=pj.string(pj.stringCategorical(["F", "M"])),
        align=17,
        bound=1,
        maxRecords=2,
    )
    columns = pj.PrivSeries(
        value=pd.Series(["A", "B"], dtype="string"),
        domain=pj.string(pj.stringCategorical(["A", "B"])),
        align=17,
        bound=1,
        maxRecords=2,
    )
    int_columns = pj.PrivSeries(
        value=pd.Series([1, 2], dtype="int64"),
        domain=pj.int64(pj.intCategorical([1, 2])),
        align=17,
        bound=1,
        maxRecords=2,
    )

    with pytest.raises(NotImplementedError):
        ppd.crosstab(index, columns, dropna=False)
    with pytest.raises(DPError, match="string categorical columns"):
        ppd.crosstab(index, int_columns)


def test_pandas_crosstab_uses_zip_semantics_for_uneven_series() -> None:
    index = pj.PrivSeries(
        value=pd.Series(["F", "M", "F"], dtype="string"),
        domain=pj.string(pj.stringCategorical(["F", "M"])),
        align=17,
        bound=5,
        maxRecords=3,
    )
    columns = pj.PrivSeries(
        value=pd.Series(["<=50K", ">50K"], dtype="string"),
        domain=pj.string(pj.stringCategorical(["<=50K", ">50K"])),
        align=17,
        bound=5,
        maxRecords=3,
    )

    out = ppd.crosstab(index, columns)
    expected = (
        pd.crosstab(np.asarray(index._value)[:2], np.asarray(columns._value)[:2])
        .reindex(["F", "M"], axis="index")
        .reindex(["<=50K", ">50K"], axis="columns")
        .fillna(0)
        .astype("int64")
    )
    pd.testing.assert_frame_equal(out._value, expected)


def test_pandas_read_csv_string_categorical_equality_counts_and_groupby(
    tmp_path: Path,
) -> None:
    csv_path, schema_path = _write_string_categorical_groupby_fixture(tmp_path)

    df = ppd.read_csv(str(csv_path), str(schema_path))
    assert df.columns == ["education", "hours"]
    assert df.domains["education"].categories == ["Doctorate", "Bachelors", "HS-grad"]
    assert df.domains["hours"].dtype == "int64"
    assert df.domains["hours"].range == (0, 4)

    education = df["education"]
    assert education.domain == pj.string(
        pj.stringCategorical(["Doctorate", "Bachelors", "HS-grad"])
    )
    assert list(df._value["education"].dtype.categories) == [
        "Doctorate",
        "Bachelors",
        "HS-grad",
    ]

    mask = education == "Doctorate"
    pd.testing.assert_series_equal(
        mask._value,
        pd.Series([True, False, True], name="education"),
    )

    counts = education.value_counts()
    expected_counts = (
        df._value["education"]
        .value_counts(sort=False)
        .reindex(["Doctorate", "Bachelors", "HS-grad"], fill_value=0)
        .astype("int64")
    )
    pd.testing.assert_series_equal(counts._value, expected_counts)
    assert list(counts._value.index) == ["Doctorate", "Bachelors", "HS-grad"]

    grouped = df.groupby("education").sum()
    expected_grouped = (
        df._value.drop("education", axis=1)
        .groupby(df._value["education"], observed=False, sort=False)
        .sum()
        .reindex(["Doctorate", "Bachelors", "HS-grad"], fill_value=0)
        .astype("int64")
    )
    pd.testing.assert_frame_equal(grouped._value, expected_grouped)
    assert list(grouped._value.index) == ["Doctorate", "Bachelors", "HS-grad"]


def _write_string_categorical_groupby_fixture(tmp_path: Path) -> tuple[Path, Path]:
    csv_path = tmp_path / "adult_like.csv"
    schema_path = tmp_path / "adult_like_schema.json"
    pd.DataFrame(
        {
            "education": ["Doctorate", "Bachelors", "Doctorate"],
            "hours": [1, 2, 3],
        }
    ).to_csv(csv_path, index=False)
    schema_path.write_text(
        json.dumps(
            {
                "unit": "row",
                "maxRecords": 3,
                "bound": 1,
                "columns": {
                    "education": {
                        "type": "category",
                        "categories": ["Doctorate", "Bachelors", "HS-grad"],
                    },
                    "hours": {"type": "int64", "range": [0, 4]},
                },
            }
        )
    )
    return csv_path, schema_path


def test_groupby_groups_materializes_empty_string_category(tmp_path: Path) -> None:
    csv_path, schema_path = _write_string_categorical_groupby_fixture(tmp_path)
    df = ppd.read_csv(str(csv_path), str(schema_path))

    groups = df.groupby("education").groups()

    assert [key for key, _group in groups] == ["Doctorate", "Bachelors", "HS-grad"]
    assert [group._value.shape[0] for _key, group in groups] == [2, 1, 0]
    expected_empty = df._value[df._value["education"] == "HS-grad"].reset_index(
        drop=True
    )
    pd.testing.assert_frame_equal(groups[2][1]._value, expected_empty)

    empty_max = groups[2][1]["education"].value_counts(sort=False).max()
    assert isinstance(empty_max, pj.PrivInt)
    assert empty_max._value == 0


def test_groupby_groups_assigns_parallel_child_accountants() -> None:
    accountant = PureDPAccountant()
    df = pj.PrivDataFrame(
        value=pd.DataFrame({"kind": ["A", "B", "A"], "count": [1, 2, 3]}),
        domain=[
            pj.string(pj.stringCategorical(["A", "B"])),
            pj.int64(pj.interval(0, 3)),
        ],
        align=17,
        bound=1,
        unit=pj.row(),
        maxRecords=3,
        accountant=accountant,
    )

    groups = df.groupby("kind").groups()

    assert [key for key, _group in groups] == ["A", "B"]
    child_accountants = [group.accountant for _key, group in groups]
    assert child_accountants[0] is not accountant
    assert child_accountants[1] is not accountant
    assert child_accountants[0] is not child_accountants[1]
    assert child_accountants[0].get_parent() is child_accountants[1].get_parent()
    assert child_accountants[0].get_parent().get_parent() is accountant


def test_accountant_setter_preserves_accounting_group_constraint() -> None:
    accountant = PureDPAccountant()
    df = pj.PrivDataFrame(
        value=pd.DataFrame({"kind": ["A", "B", "A"], "count": [1, 2, 3]}),
        domain=[
            pj.string(pj.stringCategorical(["A", "B"])),
            pj.int64(pj.interval(0, 3)),
        ],
        align=17,
        bound=1,
        unit=pj.row(),
        maxRecords=3,
        accountant=accountant,
    )

    groups = df.groupby("kind").groups()
    first_group = groups[0][1]
    second_group = groups[1][1]

    with pytest.raises(DPError, match="accounting_group"):
        first_group.accountant = PureDPAccountant()

    assert pj.inherited_accountant([first_group, second_group]) is accountant
    first_group.accountant = accountant
    assert first_group.accountant is accountant


def test_groupby_groups_parallel_accountant_rejects_non_adjacent_bound() -> None:
    df = pj.PrivDataFrame(
        value=pd.DataFrame({"kind": ["A"], "count": [1]}),
        domain=[
            pj.string(pj.stringCategorical(["A"])),
            pj.int64(pj.interval(0, 1)),
        ],
        align=18,
        bound=2,
        unit=pj.row(),
        maxRecords=1,
    )

    with pytest.raises(
        DPError, match="Parallel composition requires adjacent databases"
    ):
        df.groupby("kind").groups()


def test_groupby_groups_materializes_empty_string_category_over_egrpc(
    tmp_path: Path,
) -> None:
    csv_path, schema_path = _write_string_categorical_groupby_fixture(tmp_path)
    datasets_path = _write_dataset_registry(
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
        _privjail_server_command(port, datasets=datasets_path),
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

        df = ppd.read_csv(str(csv_path), str(schema_path))
        groups = df.groupby("education").groups()

        assert [key for key, _group in groups] == ["Doctorate", "Bachelors", "HS-grad"]
        empty_max = groups[2][1]["education"].value_counts(sort=False).max()
        released = empty_max.reveal(eps=0.5)
        assert isinstance(released, float)
        assert math.isfinite(released)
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


def test_privjail_pandas_crosstab_over_egrpc(tmp_path: Path) -> None:
    csv_path = tmp_path / "pandas_crosstab.csv"
    schema_path = tmp_path / "pandas_crosstab.json"
    pd.DataFrame(
        {
            "gender": ["F", "M", "F", "F"],
            "income": ["<=50K", ">50K", "<=50K", ">50K"],
        }
    ).to_csv(csv_path, index=False)
    schema_path.write_text(
        json.dumps(
            {
                "unit": "row",
                "maxRecords": 4,
                "bound": 5,
                "columns": {
                    "gender": {
                        "type": "category",
                        "categories": ["F", "M"],
                    },
                    "income": {
                        "type": "category",
                        "categories": ["<=50K", ">50K"],
                    },
                },
            }
        )
    )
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

        df = ppd.read_csv(str(csv_path), str(schema_path))
        table = ppd.crosstab(df["gender"], df["income"])
        expected = pd.DataFrame(
            [[2, 1], [0, 1]],
            index=pd.Index(["F", "M"], name="row_0"),
            columns=pd.Index(["<=50K", ">50K"], name="col_0"),
            dtype="int64",
        )

        released = table.reveal(mech="laplace", scale=8.0)
        assert isinstance(released, pd.DataFrame)
        assert list(released.index) == list(expected.index)
        assert list(released.columns) == list(expected.columns)
        assert np.isfinite(released.to_numpy(dtype=np.float64)).all()

        counts = df.groupby(["gender", "income"]).size()
        released_counts = counts.reveal(mech="laplace", scale=8.0)
        assert isinstance(released_counts, pd.Series)
        assert isinstance(released_counts.index, pd.MultiIndex)
        assert list(released_counts.index) == [
            ("F", "<=50K"),
            ("F", ">50K"),
            ("M", "<=50K"),
            ("M", ">50K"),
        ]
        assert np.isfinite(released_counts.to_numpy(dtype=np.float64)).all()

        spent = pj.budgets_spent()[str(csv_path)][1]
        assert spent[0] > 0.0
        assert spent[1] == pytest.approx(0.0)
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
