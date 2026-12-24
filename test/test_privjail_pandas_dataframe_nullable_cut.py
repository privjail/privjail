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
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import privjail as pj
import privjail.pandas as ppd
import privjail.runtime as runtime
from privjail.util import DPError

from test.runtime_support import (
    PROJECT_ROOT,
    _privjail_server_command,
    _unused_localhost_port,
    _write_dataset_registry,
)


def test_pandas_cut_public_wrapper_guards() -> None:
    int_series = pj.PrivSeries(
        value=pd.Series([1, 2], dtype="int64"),
        domain=pj.int64(pj.any()),
        align=0,
        bound=1,
        maxRecords=2,
    )
    float_series = pj.PrivSeries(
        value=pd.Series([1.0, 2.0], dtype="float64"),
        domain=pj.float64(pj.floatRange(pj.floatInterval(0.0, 3.0))),
        align=0,
        bound=1,
        maxRecords=2,
    )
    bool_series = pj.PrivSeries(
        value=pd.Series([True, False], dtype="bool"),
        domain=pj.bool(pj.boolCategorical([False, True])),
        align=0,
        bound=1,
        maxRecords=2,
    )

    float_out = ppd.cut(
        float_series,
        bins=[0.0, 1.0, 2.0, 3.0],
        labels=[0, 1, 2],
        right=False,
    )
    expected_float = pd.Series([1, 2], dtype="UInt64")
    pd.testing.assert_series_equal(float_out._value, expected_float)
    assert float_out.domain == pj.nullableUInt64(pj.uintCategorical([0, 1, 2]))

    float_label_out = ppd.cut(
        float_series,
        bins=[0.0, 1.0, 2.0, 3.0],
        labels=[0.5, 1.5, 2.5],
        right=False,
    )
    expected_float_labels = pd.Series(
        pd.Categorical([1.5, 2.5], categories=[0.5, 1.5, 2.5], ordered=True)
    )
    pd.testing.assert_series_equal(float_label_out._value, expected_float_labels)
    assert float_label_out.domain == pj.nullableFloat64(
        pj.floatCategorical([0.5, 1.5, 2.5])
    )

    with pytest.raises(DPError, match="int64 or float64"):
        ppd.cut(bool_series, bins=[0, 1, 2], right=False)
    with pytest.raises(NotImplementedError, match="right=False"):
        ppd.cut(int_series, bins=[0, 1, 2])
    with pytest.raises(NotImplementedError, match="equal-width"):
        ppd.cut(int_series, bins=[0, 1, 3], right=False)
    with pytest.raises(NotImplementedError, match="equal-width"):
        ppd.cut(float_series, bins=[0.0, 1.0, 2.5], right=False)
    with pytest.raises(NotImplementedError, match="labels"):
        ppd.cut(int_series, bins=[0, 1, 2], labels=["a", "b"], right=False)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="unique IEEE-754"):
        ppd.cut(int_series, bins=[0, 1, 2], labels=[0.0, 0.0], right=False)
    with pytest.raises(ValueError, match="finite"):
        ppd.cut(int_series, bins=[0, 1, 2], labels=[0.0, float("inf")], right=False)
    with pytest.raises(ValueError, match="strictly increasing"):
        ppd.cut(int_series, bins=[0, 0, 1], right=False)


def test_pandas_cut_int_input_float_bins_requires_safe_public_range() -> None:
    no_range = pj.PrivSeries(
        value=pd.Series([1, 2], dtype="int64"),
        domain=pj.int64(pj.any()),
        align=0,
        bound=1,
        maxRecords=2,
    )
    with pytest.raises(DPError, match="requires int64 range metadata"):
        ppd.cut(no_range, bins=[0.0, 1.0, 2.0], right=False)

    overflow_range = pj.PrivSeries(
        value=pd.Series([1, 2], dtype="int64"),
        domain=pj.int64(pj.intRange(pj.interval(0, 2**63 - 1))),
        align=0,
        bound=1,
        maxRecords=2,
    )
    with pytest.raises(ValueError, match="overflows after dyadic scaling"):
        ppd.cut(overflow_range, bins=[0.0, 1.0, 2.0], right=False)


def test_pandas_cut_public_wrapper_over_egrpc(tmp_path: Path) -> None:
    csv_path = tmp_path / "pandas_cut.csv"
    schema_path = tmp_path / "pandas_cut.json"
    pd.DataFrame({"age": [-1, 0, 5, 19]}).to_csv(csv_path, index=False)
    schema_path.write_text(
        json.dumps(
            {
                "unit": "row",
                "maxRecords": 4,
                "bound": 1,
                "columns": {
                    "age": {"type": "int64", "range": [-1, 20]},
                },
            }
        )
    )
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
        series = df["age"]
        out = ppd.cut(series, bins=[0, 10, 20], labels=[0, 1], right=False)

        released = out.value_counts().reveal(mech="laplace", scale=8.0)
        assert isinstance(released, pd.Series)
        assert list(released.index) == [0, 1]
        assert np.isfinite(released.to_numpy(dtype=np.float64)).all()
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


def test_float_categorical_uses_bit_exact_cells_and_pandas_unique_keys() -> None:
    from privjail.pandas.domain import check_series_domain

    with pytest.raises(ValueError, match="unique pandas equality keys"):
        pj.floatCategorical([0.0, -0.0])

    positive_zero = pj.float64(pj.floatCategorical([0.0]))
    check_series_domain(pd.Series([0.0], dtype="float64"), positive_zero)
    with pytest.raises(pj.DomainError, match="series values do not satisfy domain"):
        check_series_domain(pd.Series([-0.0], dtype="float64"), positive_zero)


def test_priv_dataframe_dropna_filters_missing_rows() -> None:
    accountant = pj.DummyAccountant()
    value = pd.DataFrame(
        {
            "age": pd.Series([31, pd.NA, 42], dtype="Int64"),
            "label": pd.Series(pd.Categorical(["x", "y", None], categories=["x", "y"])),
        }
    )
    df = pj.PrivDataFrame(
        value=value,
        domain=[
            pj.nullableInt64(pj.intRange(pj.interval(0, 100))),
            pj.nullableString(pj.stringCategorical(["x", "y"])),
        ],
        align=17,
        bound=1,
        unit=pj.row(),
        maxRecords=3,
        accountant=accountant,
    )

    out = df.dropna()

    pd.testing.assert_frame_equal(out._value, value.dropna())
    assert out.domain == [
        pj.int64(pj.intRange(pj.interval(0, 100))),
        pj.string(pj.stringCategorical(["x", "y"])),
    ]
    assert out.bound == df.bound
    assert out.maxRecords == df.maxRecords
    assert out.align != df.align
    assert out.accountant is accountant


def test_priv_dataframe_dropna_over_egrpc(tmp_path: Path) -> None:
    csv_path = tmp_path / "dropna_remote.csv"
    schema_path = tmp_path / "dropna_remote_schema.json"
    pd.DataFrame(
        {
            "age": pd.Series([31, 42], dtype="int64"),
            "label": pd.Series(pd.Categorical(["x", "y"], categories=["x", "y"])),
        }
    ).to_csv(csv_path, index=False)
    schema_path.write_text(
        json.dumps(
            {
                "unit": "row",
                "maxRecords": 2,
                "bound": 1,
                "columns": {
                    "age": {"type": "int64", "range": [0, 100]},
                    "label": {"type": "category", "categories": ["x", "y"]},
                },
            }
        )
    )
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
        counts = (
            df.dropna()["label"]
            .value_counts(sort=False)
            .reveal(
                mech="laplace",
                scale=8.0,
            )
        )

        assert isinstance(counts, pd.Series)
        assert list(counts.index) == ["x", "y"]
        assert np.isfinite(counts.to_numpy(dtype=np.float64)).all()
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


def test_pandas_cut_out_of_window_coordinates_should_be_na_before_dropna() -> None:
    series = pj.PrivSeries(
        value=pd.Series([39.6, 39.8, 40.3], dtype="float64"),
        domain=pj.float64(pj.floatRange(pj.floatInterval(39.0, 41.0))),
        align=0,
        bound=1,
        maxRecords=3,
    )

    out = ppd.cut(
        series,
        bins=[39.7, 39.8, 39.9],
        labels=[0.0, 1.0],
        right=False,
    )

    assert out._value.isna().tolist() == [True, False, True]
    expected = pd.cut(
        pd.Series([39.8]),
        bins=[39.7, 39.8, 39.9],
        right=False,
        labels=[0.0, 1.0],
    )
    pd.testing.assert_series_equal(out._value.dropna().reset_index(drop=True), expected)


def test_construct_priv_dataframe_with_unit_and_max_records() -> None:
    frame = pd.DataFrame(
        {
            "user_id": pd.Series([1, 1, 2], dtype="int64"),
            "ok": pd.Series([True, False, True], dtype="bool"),
        }
    )
    term = pj.PrivDataFrame(
        value=frame,
        domain=[
            pj.int64(pj.intRange(pj.interval(0, 10))),
            pj.bool(pj.boolCategorical([True, False])),
        ],
        align=2,
        bound=1,
        unit=pj.user(keyCol=0, maxFreq=2),
        maxRecords=3,
    )

    assert term._value is frame
    assert term.unit.maxFreq == 2


def test_generated_dataframe_is_row_method() -> None:
    frame = pd.DataFrame({"user_id": pd.Series([1, 2], dtype="int64")})
    domain = [pj.int64(pj.intRange(pj.interval(0, 10)))]
    row_df = pj.PrivDataFrame(
        value=frame,
        domain=domain,
        align=0,
        bound=1,
        unit=pj.row(),
        maxRecords=2,
    )
    user_df = pj.PrivDataFrame(
        value=frame,
        domain=domain,
        align=0,
        bound=1,
        unit=pj.user(keyCol=0, maxFreq=1),
        maxRecords=2,
    )

    assert row_df.is_row() is True
    assert user_df.is_row() is False


def test_pandas_dropna_refines_legacy_nullable_schema(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "adult_nullable.csv"
    schema_path = tmp_path / "adult_nullable_schema.json"
    pd.DataFrame(
        {
            "age": ["31", "?", "42"],
            "education": ["Doctorate", "Bachelors", "?"],
            "income": [">50K", "<=50K", ">50K"],
        }
    ).to_csv(csv_path, index=False)
    schema_path.write_text(
        json.dumps(
            {
                "maxRecords": 3,
                "bound": 1,
                "age": {"type": "Int64", "na_value": "?", "range": [17, 91]},
                "education": {
                    "type": "category",
                    "na_value": "?",
                    "categories": ["Doctorate", "Bachelors", "HS-grad"],
                },
                "income": {
                    "type": "category",
                    "na_value": "?",
                    "categories": ["<=50K", ">50K"],
                },
            }
        )
    )

    df = ppd.read_csv(str(csv_path), str(schema_path)).dropna()

    pd.testing.assert_frame_equal(
        df._value.reset_index(drop=True),
        pd.DataFrame(
            {
                "age": pd.Series([31], dtype="Int64"),
                "education": pd.Series(
                    pd.Categorical(
                        ["Doctorate"],
                        categories=["Doctorate", "Bachelors", "HS-grad"],
                    )
                ),
                "income": pd.Series(
                    pd.Categorical([">50K"], categories=["<=50K", ">50K"])
                ),
            }
        ),
    )
    assert str(df._value["age"].dtype) == "Int64"
    assert df.maxRecords == runtime.some(3)
    assert df.domain == [
        pj.int64(pj.intRange(pj.interval(17, 91))),
        pj.string(pj.stringCategorical(["Doctorate", "Bachelors", "HS-grad"])),
        pj.string(pj.stringCategorical(["<=50K", ">50K"])),
    ]
    assert df.domains["age"].range == (17, 91)
    assert df.domains["education"].categories == ["Doctorate", "Bachelors", "HS-grad"]

    nullable_df = ppd.read_csv(str(csv_path), str(schema_path))
    assert nullable_df.domain == [
        pj.nullableInt64(pj.intRange(pj.interval(17, 91))),
        pj.nullableString(pj.stringCategorical(["Doctorate", "Bachelors", "HS-grad"])),
        pj.nullableString(pj.stringCategorical(["<=50K", ">50K"])),
    ]
    assert nullable_df._value["age"].dtype == "Int64"
    assert nullable_df._value["education"].isna().tolist() == [False, False, True]


def test_pandas_domain_validation_distinguishes_nullable_domains() -> None:
    from privjail.pandas.domain import check_series_domain

    with pytest.raises(pj.DomainError, match="missing values"):
        check_series_domain(
            pd.Series([1, pd.NA], dtype="Int64"),
            pj.int64(pj.intRange(pj.interval(0, 2))),
        )

    with pytest.raises(pj.DomainError, match="missing values"):
        check_series_domain(
            pd.Series(pd.Categorical(["in", None], categories=["in", "out"])),
            pj.string(pj.stringCategorical(["in", "out"])),
        )

    check_series_domain(
        pd.Series([1, pd.NA], dtype="Int64"),
        pj.nullableInt64(pj.intRange(pj.interval(0, 2))),
    )
    check_series_domain(
        pd.Series(pd.Categorical(["in", None], categories=["in", "out"])),
        pj.nullableString(pj.stringCategorical(["in", "out"])),
    )
