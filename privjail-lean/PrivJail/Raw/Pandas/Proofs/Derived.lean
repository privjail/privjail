/-
Copyright 2026 TOYOTA MOTOR CORPORATION.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-/

import PrivJail.Raw.Pandas.Derived

/-! Theorem and simp companions for executable RawDataFrame derived
    compositions. The executable definitions remain in the Derived module;
    this module is imported by the public raw hub after that module. -/

namespace PrivJail

namespace RawSeries

@[simp] theorem quantizeFloat_values (lo hi scale : Float) (qlo qhi : Int64)
    (s : RawSeries) :
    (s.quantizeFloat lo hi scale qlo qhi).values =
      RawSeriesValues.int64 (SeriesPrim.clipInt64 qlo qhi
        (SeriesPrim.floatViewToInt64
          (SeriesPrim.mulConstFloatView scale
            (SeriesPrim.clipFloatView lo hi
              (SeriesPrim.toFloatView s.values.toFloat64List))))) := by
  unfold quantizeFloat
  simp [RawSeries.withInt64Values]


@[simp] theorem quantizeFloat_toRawValues (lo hi scale : Float) (qlo qhi : Int64)
    (s : RawSeries) :
    (s.quantizeFloat lo hi scale qlo qhi).toRawValues =
      (SeriesPrim.clipInt64 qlo qhi
        (SeriesPrim.floatViewToInt64
          (SeriesPrim.mulConstFloatView scale
            (SeriesPrim.clipFloatView lo hi
              (SeriesPrim.toFloatView s.values.toFloat64List))))).map
        RawValue.int64 := by
  unfold quantizeFloat
  simp [RawSeries.withInt64Values, RawSeriesValues.toRawValues]


end RawSeries

namespace RawDataFrame

@[simp] theorem maskRows_rows (df : RawDataFrame) (bs : List Bool) :
    (df.maskRows bs).rows =
      (df.rows.zip bs).filterMap (fun (r, b) => if b then some r else none) := rfl


@[simp] theorem maskRows_columns (df : RawDataFrame) (bs : List Bool) :
    (df.maskRows bs).columns = df.columns := rfl


@[simp] theorem setColumnByIndex_rows (i : ℕ) (df : RawDataFrame) (s : RawSeries) :
    (df.setColumnByIndex i s).rows =
      ((df.headRows (min df.rows.length s.values.length)).rows.zip
        (s.takeRows (min df.rows.length s.values.length)).toRawValues).map
          (fun (r, v) => r.set i v) := by
  rfl


@[simp] theorem setColumnByIndex_columns (i : ℕ) (df : RawDataFrame) (s : RawSeries) :
    (df.setColumnByIndex i s).columns = df.columns := by
  rfl


@[simp] theorem appendColumnByName_rows (name : String) (df : RawDataFrame)
    (s : RawSeries) :
    (df.appendColumnByName name s).rows =
      ((df.headRows (min df.rows.length s.values.length)).rows.zip
        (s.takeRows (min df.rows.length s.values.length)).toRawValues).map
          (fun (r, v) => r ++ [v]) := by
  rfl


@[simp] theorem appendColumnByName_columns (name : String) (df : RawDataFrame)
    (s : RawSeries) :
    (df.appendColumnByName name s).columns = df.columns ++ [name] := by
  rfl


@[simp] theorem headByUser_rows (key k : ℕ) (df : RawDataFrame) :
    (df.headByUser key k).rows = RawRows.headKPerUser key k df.rows := rfl


@[simp] theorem headByUser_columns (key k : ℕ) (df : RawDataFrame) :
    (df.headByUser key k).columns = df.columns := rfl


@[simp] theorem headByUser_index (key k : ℕ) (df : RawDataFrame) :
    (df.headByUser key k).index = [] := rfl

/- Single-group pandas consumer
    `df.groupby(df.iloc[:, i]).get_group(target).reset_index(drop=True)`.
    Extraction unfolds the per-API chain; the only trusted unit is
    `groupbyGetGroup`. Rows/columns agree with `filterByValue`
    definitionally (`groupbyGetGroupByCol_rows`). -/

@[simp] theorem groupbyGetGroupByCol_rows (i : ℕ) (target : RawValue)
    (df : RawDataFrame) :
    (df.groupbyGetGroupByCol i target).rows
      = df.rows.filter (rowEqValueAt i target) := rfl


@[simp] theorem groupbyGetGroupByCol_columns (i : ℕ) (target : RawValue)
    (df : RawDataFrame) :
    (df.groupbyGetGroupByCol i target).columns = df.columns := rfl


@[simp] theorem groupbyGetGroupByCol_index (i : ℕ) (target : RawValue)
    (df : RawDataFrame) :
    (df.groupbyGetGroupByCol i target).index = [] := rfl


@[simp] theorem groupbyGroupsByCol_length (i : ℕ) (targets : List RawValue) (df : RawDataFrame) :
    (df.groupbyGroupsByCol i targets).length = targets.length := by
  unfold groupbyGroupsByCol
  rw [List.length_map]


@[simp] theorem groupbySizeByCol_index (i : ℕ) (targets : List RawValue) (df : RawDataFrame) :
    (df.groupbySizeByCol i targets).index = targets.map RawValue.toRawIndex := by
  simp [groupbySizeByCol, RawSeries.reindexByRawValues, groupbySizeObserved]


@[simp] theorem groupbySizeByCol_name (i : ℕ) (targets : List RawValue) (df : RawDataFrame) :
    (df.groupbySizeByCol i targets).name = some "size" := rfl


@[simp] theorem groupbySizeByCols2_index (i j : ℕ)
    (targets₁ targets₂ : List RawValue) (df : RawDataFrame) :
    (df.groupbySizeByCols2 i j targets₁ targets₂).index =
      (groupbyPairTargets targets₁ targets₂).map (fun p =>
        RawIndexValue.tuple [p.1, p.2]) := by
  simp [groupbySizeByCols2, RawSeries.reindexByRawIndex,
    RawDataFrame.groupbySizeByCols2Terminal, RawIndex.multiIndexFromProduct]


@[simp] theorem groupbySumByCol_columns (i : ℕ) (targets : List RawValue) (df : RawDataFrame) :
    (df.groupbySumByCol i targets).columns = df.columns.eraseIdx i := rfl


@[simp] theorem groupbySumByCol_index (i : ℕ) (targets : List RawValue) (df : RawDataFrame) :
    (df.groupbySumByCol i targets).index = targets.map RawValue.toRawIndex := rfl


end RawDataFrame

namespace RawSeries

@[simp] theorem crosstabStringColumns_columns
    (rowTargets : List RawValue) (colTargets : List String)
    (index columns : RawSeries) :
    (RawSeries.crosstabStringColumns rowTargets colTargets index columns).columns =
      colTargets := by
  simp [crosstabStringColumns]


@[simp] theorem crosstabStringColumns_index
    (rowTargets : List RawValue) (colTargets : List String)
    (index columns : RawSeries) :
    (RawSeries.crosstabStringColumns rowTargets colTargets index columns).index =
      rowTargets.map RawValue.toRawIndex := by
  simp [crosstabStringColumns]

end RawSeries

end PrivJail
