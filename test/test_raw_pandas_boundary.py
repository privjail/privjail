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

from pathlib import Path

import pandas as pd
import pytest
from test.lean_test_support import assert_lean_succeeded, run_lean

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_ROOT = REPO_ROOT / "privjail-lean"


def test_float_cut_labels_reject_pandas_duplicate_signed_zeros(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="labels must be unique"):
        pd.cut(
            pd.Series([0, 1]),
            bins=[0, 1, 2],
            labels=[0.0, -0.0],
            right=False,
            include_lowest=True,
        )

    result = run_lean(
        tmp_path,
        "raw_pandas_boundary.lean",
        """
        import PrivJail.Rules.Series.Impls

        open PrivJail

        example : ¬ FloatLabelsGuard [0.0, -0.0] := by native_decide
        """,
    )
    assert_lean_succeeded(result)


def test_assignment_core_rejects_short_input_but_derived_path_truncates() -> None:
    frame = pd.DataFrame({"a": [1, 2, 3]})
    values = pd.Series([9, 8], index=["reordered", "labels"])

    with pytest.raises(ValueError):
        frame.copy(deep=False).isetitem(0, values.array)

    n = min(len(frame), len(values))
    result = frame.iloc[:n].copy(deep=False)
    result.isetitem(0, values.iloc[:n].array)
    assert result["a"].tolist() == [9, 8]


def test_raw_boundary_subset_and_series_metadata_correspondence(tmp_path: Path) -> None:
    result = run_lean(
        tmp_path,
        "raw_pandas_subset.lean",
        """
        import PrivJail.Raw.Pandas.Derived

        open PrivJail

        def iv (n : Nat) : RawIndexValue :=
          .int64 (Int64.ofNat n)

        def rv (n : Nat) : RawValue :=
          .int64 (Int64.ofNat n)

        def row (n : Nat) : RawRow := [rv n]

        def implicitDf : RawDataFrame :=
          { rows := [row 0, row 0, row 1]
            columns := ["k"] }

        def missingDf : RawDataFrame :=
          { rows := [[rv 1], [RawValue.missing], [rv 3]]
            columns := ["v"] }

        def explicitDf : RawDataFrame :=
          { rows := [row 0, row 1, row 2]
            columns := ["v"]
            index := [iv 9, iv 7, iv 8] }

        def indexedSeries : RawSeries :=
          RawSeries.ofValuesWithIndex (.int64 [1, 2]) [iv 4, iv 5] (some "value")

        example : (implicitDf.maskRows [true, false, true]).index = [iv 0, iv 2] := by
          rfl

        example : missingDf.dropna.index = [iv 0, iv 2] := by
          rfl

        example : (implicitDf.groupbyHeadK 0 1).index = [iv 0, iv 2] := by
          rfl

        example : (implicitDf.headRows 2).index = [] := by
          rfl

        example : (implicitDf.tailRows 2).index = [iv 1, iv 2] := by
          rfl

        example : (explicitDf.maskRows [true, false, true]).index = [iv 9, iv 8] := by
          rfl

        example : (explicitDf.headRows 2).index = [iv 9, iv 7] := by
          rfl

        example : (explicitDf.tailRows 2).index = [iv 7, iv 8] := by
          rfl

        example : indexedSeries.index = [iv 4, iv 5] := by
          rfl

        example : indexedSeries.name = some "value" := by
          rfl
        """,
    )
    assert_lean_succeeded(result)
