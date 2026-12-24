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

import PrivJail.Raw.Pandas.Primitive
import PrivJail.Raw.Pandas.Proofs.Model

/-!
  Small structural facts needed while elaborating RawDataFrame derived
  compositions. The theorem-only layer lives under Proofs; it is imported
  by Derived only where Lean elaboration requires a local correspondence
  fact and does not own executable definitions.
-/

namespace PrivJail

namespace RawSeries

theorem takeValues_length (k : ℕ) (values : RawSeriesValues) :
    (takeValues k values).length = min k values.length := by
  cases values <;> simp [takeValues, List.length_take]

@[simp] theorem geConstInt_values (k : Int64) (s : RawSeries) :
    (s.geConstInt k).values =
      .bool (s.values.toInt64List.map (fun x => decide (x ≥ k))) := rfl

@[simp] theorem subConstInt_values (k : Int64) (s : RawSeries) :
    (s.subConstInt k).values =
      .int64 (s.values.toInt64List.map (fun x => x - k)) := rfl

@[simp] theorem whereConstInt_values (cond : RawSeries) (other : Int64) (s : RawSeries) :
    (RawSeries.whereConstInt cond other s).values =
      .int64 (s.values.toInt64List.zipWith
        (fun x keep => if keep then x else other)
        cond.values.toBoolList) := rfl

theorem whereNeZeroDenominators_nonzero (s : RawSeries) :
    ∀ d ∈ (RawSeries.whereConstInt (s.neConstInt 0) 1 s).values.toInt64List,
      d ≠ 0 := by
  have hnonzero : ∀ xs : List Int64,
      ∀ d ∈ xs.zipWith (fun x keep => if keep then x else 1)
          (xs.map (fun x => decide (x ≠ 0))),
        d ≠ 0 := by
    intro xs
    induction xs with
    | nil => simp
    | cons x xs ih =>
        intro d hd
        simp only [List.map_cons, List.zipWith_cons_cons, List.mem_cons] at hd
        rcases hd with hdx | hd
        · subst d
          by_cases hx : x = 0 <;> simp [hx]
        · exact ih d hd
  exact hnonzero s.values.toInt64List

@[simp] theorem rename_index (name : String) (s : RawSeries) :
    (s.rename name).index = s.index := rfl

end RawSeries

namespace RawDataFrame

@[simp] theorem squareInt_rows (df : RawDataFrame)
    (hcells : ∀ row, row ∈ df.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n) :
    (df.squareInt hcells).rows = df.rows.map squareIntRow := rfl

@[simp] theorem squareInt_columns (df : RawDataFrame)
    (hcells : ∀ row, row ∈ df.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n) :
    (df.squareInt hcells).columns = df.columns := rfl

theorem squareInt_columns_nonempty (df : RawDataFrame)
    (hcells : ∀ row, row ∈ df.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n)
    (hcolumns : df.columns ≠ []) :
    (df.squareInt hcells).columns ≠ [] := by
  simpa using hcolumns

theorem squareInt_rows_int64 (df : RawDataFrame)
    (hcells : ∀ row, row ∈ df.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n) :
    ∀ row, row ∈ (df.squareInt hcells).rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n := by
  intro row hrow cell hcell
  simp only [squareInt_rows, List.mem_map] at hrow
  rcases hrow with ⟨sourceRow, _hsourceRow, rfl⟩
  simp only [squareIntRow, List.mem_map] at hcell
  rcases hcell with ⟨sourceCell, _hsourceCell, rfl⟩
  cases sourceCell <;> exact ⟨_, rfl⟩

@[simp] theorem reindexRowsByRawValues_columns (targets : List RawValue)
    (fill : Int64) (df : RawDataFrame) (hunique : RawDataFrame.IndexUnique df) :
    (df.reindexRowsByRawValues targets fill hunique).columns = df.columns := rfl

@[simp] theorem reindexRowsByRawValues_index (targets : List RawValue)
    (fill : Int64) (df : RawDataFrame) (hunique : RawDataFrame.IndexUnique df) :
    (df.reindexRowsByRawValues targets fill hunique).index
      = targets.map RawValue.toRawIndex := rfl

@[simp] theorem reindexColumnsByStrings_columns (targets : List String)
    (fill : Int64) (df : RawDataFrame) (hunique : RawDataFrame.ColumnsUnique df) :
    (df.reindexColumnsByStrings targets fill hunique).columns = targets := rfl

@[simp] theorem astypeInt64_columns (df : RawDataFrame) :
    df.astypeInt64.columns = df.columns := rfl

@[simp] theorem astypeInt64_index (df : RawDataFrame) :
    df.astypeInt64.index = df.index := rfl

end RawDataFrame

end PrivJail
