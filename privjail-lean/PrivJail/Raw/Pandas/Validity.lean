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

/-!
  Structural validity facts for derived raw DataFrame operations.

  These theorems describe representation invariants needed as erased
  arguments by executable definitions. Mathematical distance and
  sensitivity results remain in `RawDataFrame.Proofs` and rule proof
  modules.
-/

namespace PrivJail

private theorem filterMap_zip_pred_length
    {α β : Type} (xs : List α) (ys : List β) (p : β → Bool)
    (h : xs.length = ys.length) :
    ((xs.zip ys).filterMap (fun (x, y) => if p y then some x else none)).length =
      (ys.filter p).length := by
  induction xs generalizing ys with
  | nil =>
      cases ys with
      | nil => simp
      | cons y ys => simp at h
  | cons x xs ih =>
      cases ys with
      | nil => simp at h
      | cons y ys =>
        have htail : xs.length = ys.length := by simpa using h
        by_cases hp : p y
        · simp [hp, ih ys htail]
        · simp [hp, ih ys htail]

private theorem map_filter_bool_length
    {α : Type} (xs : List α) (p : α → Bool) :
    ((xs.map p).filter id).length = (xs.filter p).length := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
      by_cases hp : p x
      · simp [hp, ih]
      · simp [hp, ih]

theorem RawDataFrame.filterRows_indexValid
    (df : RawDataFrame) (pred : RawRow → Bool)
    (hidx : RawDataFrame.IndexValid df) :
    RawDataFrame.IndexValid (RawDataFrame.filterRows df pred) := by
  unfold RawDataFrame.IndexValid RawDataFrame.filterRows
  have heff : df.effectiveIndex.length = df.rows.length := by
    unfold RawDataFrame.effectiveIndex
    by_cases hi : df.index = []
    · simp [hi, RawDataFrame.rangeIndex]
    · have hlen := hidx.resolve_left hi
      simp [hi, hlen]
  have hlabels :
      ((df.effectiveIndex.zip (df.rows.map pred)).filterMap
        (fun (i, k) => if k then some i else none)).length =
        (df.rows.filter pred).length := by
    rw [filterMap_zip_pred_length df.effectiveIndex (df.rows.map pred)
      (fun k => k) (by simpa using heff)]
    exact map_filter_bool_length df.rows pred
  let labels : RawIndex := (df.effectiveIndex.zip (df.rows.map pred)).filterMap
    (fun (i, k) => if k then some i else none)
  simp only [RawDataFrame.subsetIndex]
  change (if df.index = [] ∧ labels = RawDataFrame.rangeIndex labels.length
      then [] else labels) = [] ∨
    (if df.index = [] ∧ labels = RawDataFrame.rangeIndex labels.length
      then [] else labels).length = (df.rows.filter pred).length
  by_cases hcanon : df.index = [] ∧
      labels = RawDataFrame.rangeIndex (df.rows.filter pred).length
  · left
    have hlen : labels.length = (df.rows.filter pred).length := by
      dsimp [labels]
      exact hlabels
    have hcanon' : df.index = [] ∧ labels = RawDataFrame.rangeIndex labels.length :=
      ⟨hcanon.1, by rw [hlen]; exact hcanon.2⟩
    rw [if_pos hcanon']
  · right
    have hlen : labels.length = (df.rows.filter pred).length := by
      dsimp [labels]
      exact hlabels
    have hcanon' : ¬(df.index = [] ∧ labels = RawDataFrame.rangeIndex labels.length) := by
      intro h
      apply hcanon
      exact ⟨h.1, by rw [← hlen]; exact h.2⟩
    rw [if_neg hcanon']
    exact hlabels

theorem RawDataFrame.subsetIndex_indexValid
    (df : RawDataFrame) (rows : List RawRow) (labels : RawIndex)
    (hlen : labels.length = rows.length) :
    RawDataFrame.IndexValid
      { rows := rows, columns := df.columns, index := df.subsetIndex labels } := by
  unfold RawDataFrame.IndexValid RawDataFrame.subsetIndex
  by_cases hcanon : df.index = [] ∧ labels = RawDataFrame.rangeIndex labels.length
  · left
    rw [if_pos hcanon]
  · right
    rw [if_neg hcanon]
    exact hlen

theorem RawSeries.takeRows_valid (k : ℕ) (s : RawSeries)
    (hvalid : RawSeries.Valid s) : RawSeries.Valid (RawSeries.takeRows k s) := by
  rcases hvalid with hidx | hlen
  · left
    simp [RawSeries.takeRows, hidx]
  · right
    cases s with
    | mk vals idx name =>
        cases vals <;>
          simp [RawSeries.takeRows, RawSeries.takeValues, List.length_take, hlen]

theorem RawDataFrame.headRows_indexValid (k : ℕ) (df : RawDataFrame)
    (hidx : RawDataFrame.IndexValid df) :
    RawDataFrame.IndexValid (RawDataFrame.headRows k df) := by
  have heff : df.effectiveIndex.length = df.rows.length := by
    unfold RawDataFrame.effectiveIndex
    by_cases hi : df.index = []
    · simp [hi, RawDataFrame.rangeIndex]
    · have hlen := hidx.resolve_left hi
      simp [hi, hlen]
  apply RawDataFrame.subsetIndex_indexValid df (df.rows.take k)
    (df.effectiveIndex.take k)
  simp [List.length_take, heff]

theorem RawDataFrame.tailRows_indexValid (k : ℕ) (df : RawDataFrame)
    (hidx : RawDataFrame.IndexValid df) :
    RawDataFrame.IndexValid (RawDataFrame.tailRows k df) := by
  have heff : df.effectiveIndex.length = df.rows.length := by
    unfold RawDataFrame.effectiveIndex
    by_cases hi : df.index = []
    · simp [hi, RawDataFrame.rangeIndex]
    · have hlen := hidx.resolve_left hi
      simp [hi, hlen]
  apply RawDataFrame.subsetIndex_indexValid df
    ((df.rows.reverse.take k).reverse)
    ((df.effectiveIndex.reverse.take k).reverse)
  simp [List.length_take, heff]

theorem RawDataFrame.dropna_indexValid (df : RawDataFrame)
    (hidx : RawDataFrame.IndexValid df) :
    RawDataFrame.IndexValid df.dropna := by
  simpa [RawDataFrame.dropna, RawDataFrame.filterRows] using
    RawDataFrame.filterRows_indexValid df (fun row => !RawDataFrame.rowHasMissing row) hidx

private theorem filterMap_zip_keep_same_length
    {α β γ : Type} (xs : List α) (ys : List β) (bs : List γ)
    (p : γ → Bool) (hlen : xs.length = ys.length) :
    ((xs.zip bs).filterMap (fun (x, b) => if p b then some x else none)).length =
      ((ys.zip bs).filterMap (fun (y, b) => if p b then some y else none)).length := by
  induction xs generalizing ys bs with
  | nil =>
      cases ys with
      | nil => simp
      | cons y ys => simp at hlen
  | cons x xs ih =>
      cases ys with
      | nil => simp at hlen
      | cons y ys =>
          cases bs with
          | nil => simp
          | cons b bs =>
              have htail : xs.length = ys.length := by simpa using hlen
              by_cases hb : p b <;> simp [hb, ih ys bs htail]

theorem RawDataFrame.maskRowsBySeriesCore_indexValid
    (df : RawDataFrame) (mask : RawSeries)
    (hidx : RawDataFrame.IndexValid df)
    (hlen : df.rows.length = mask.values.length) :
    RawDataFrame.IndexValid (RawDataFrame.maskRowsBySeriesCore df mask hlen) := by
  have heff : df.effectiveIndex.length = df.rows.length := by
    unfold RawDataFrame.effectiveIndex
    by_cases hi : df.index = []
    · simp [hi, RawDataFrame.rangeIndex]
    · have hlen := hidx.resolve_left hi
      simp [hi, hlen]
  let rows := (df.rows.zip mask.toBoolList).filterMap
    (fun (r, b) => if b then some r else none)
  let labels := (df.effectiveIndex.zip mask.toBoolList).filterMap
    (fun (i, b) => if b then some i else none)
  have hlen : labels.length = rows.length := by
    dsimp [labels, rows]
    exact filterMap_zip_keep_same_length df.effectiveIndex df.rows
      mask.toBoolList (fun b => b) heff
  simpa [RawDataFrame.maskRowsBySeriesCore, labels, rows] using
    RawDataFrame.subsetIndex_indexValid df rows labels hlen

theorem RawDataFrame.maskRowsBySeries_indexValid (df : RawDataFrame) (mask : RawSeries)
    (hidx : RawDataFrame.IndexValid df) :
    RawDataFrame.IndexValid (RawDataFrame.maskRowsBySeries df mask) := by
  unfold RawDataFrame.maskRowsBySeries
  apply RawDataFrame.maskRowsBySeriesCore_indexValid
  · exact RawDataFrame.headRows_indexValid _ _ hidx

theorem RawDataFrame.setColumnByIndexCore_indexValid (i : ℕ)
    (df : RawDataFrame) (s : RawSeries) (hidx : RawDataFrame.IndexValid df) :
    RawDataFrame.IndexValid (df.setColumnByIndexCore i s) := by
  unfold RawDataFrame.IndexValid RawDataFrame.setColumnByIndexCore
  by_cases hi : df.index = []
  · exact Or.inl (by simp [hi])
  · right
    have hlen := hidx.resolve_left hi
    simp [hi, List.length_map, List.length_zip, hlen]

theorem RawDataFrame.appendColumnByNameCore_indexValid (name : String)
    (df : RawDataFrame) (s : RawSeries) (hidx : RawDataFrame.IndexValid df) :
    RawDataFrame.IndexValid (df.appendColumnByNameCore name s) := by
  unfold RawDataFrame.IndexValid RawDataFrame.appendColumnByNameCore
  by_cases hi : df.index = []
  · exact Or.inl (by simp [hi])
  · right
    have hlen := hidx.resolve_left hi
    simp [hi, List.length_map, List.length_zip, hlen]

theorem RawDataFrame.setColumnByIndex_indexValid (i : ℕ)
    (df : RawDataFrame) (s : RawSeries) (hidx : RawDataFrame.IndexValid df) :
    RawDataFrame.IndexValid (df.setColumnByIndex i s) := by
  unfold RawDataFrame.setColumnByIndex
  exact RawDataFrame.setColumnByIndexCore_indexValid i _ _
    (RawDataFrame.headRows_indexValid _ _ hidx)

theorem RawDataFrame.appendColumnByName_indexValid (name : String)
    (df : RawDataFrame) (s : RawSeries) (hidx : RawDataFrame.IndexValid df) :
    RawDataFrame.IndexValid (df.appendColumnByName name s) := by
  unfold RawDataFrame.appendColumnByName
  exact RawDataFrame.appendColumnByNameCore_indexValid name _ _
    (RawDataFrame.headRows_indexValid _ _ hidx)

theorem RawDataFrame.selectColumns_indexValid (cols : List ℕ) (df : RawDataFrame)
    (hidx : RawDataFrame.IndexValid df) :
    RawDataFrame.IndexValid (RawDataFrame.selectColumns cols df) := by
  simpa [RawDataFrame.IndexValid, RawDataFrame.selectColumns, List.length_map] using hidx

private theorem RawSeries.crosstabObservedStringColumns_rows_int64
    (index columns : RawSeries) :
    ∀ row, row ∈ (index.crosstabObservedStringColumns columns).rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n := by
  intro row hrow
  unfold RawSeries.crosstabObservedStringColumns at hrow
  obtain ⟨rowTarget, _hrowTarget, hroweq⟩ := List.mem_map.mp hrow
  subst row
  intro cell hcell
  obtain ⟨colTarget, _hcolTarget, hcelleq⟩ := List.mem_map.mp hcell
  rw [← hcelleq]
  exact ⟨_, rfl⟩

private theorem RawDataFrame.reindexColumnsByStrings_rows_int64_of
    {df : RawDataFrame} {targets : List String} {fill : Int64}
    (hunique : RawDataFrame.ColumnsUnique df)
    (hdf : ∀ row, row ∈ df.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n) :
    ∀ row, row ∈ (df.reindexColumnsByStrings targets fill hunique).rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n := by
  intro row hrow cell hcell
  unfold RawDataFrame.reindexColumnsByStrings at hrow
  simp only [List.mem_map] at hrow
  rcases hrow with ⟨srcRow, hsrcRow, rfl⟩
  simp only [List.mem_map] at hcell
  rcases hcell with ⟨target, _htarget, rfl⟩
  cases hidx : df.columns.idxOf? target with
  | none => exact ⟨fill, rfl⟩
  | some j =>
      cases hget : srcRow[j]? with
      | none => simp [hget]
      | some c =>
          rcases hdf srcRow hsrcRow c (List.mem_of_getElem? hget) with ⟨n, rfl⟩
          simp [hget]

private theorem RawDataFrame.reindexRowsByRawValues_rows_int64_of
    {df : RawDataFrame} {targets : List RawValue} {fill : Int64}
    (hunique : RawDataFrame.IndexUnique df)
    (hdf : ∀ row, row ∈ df.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n) :
    ∀ row, row ∈ (df.reindexRowsByRawValues targets fill hunique).rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n := by
  intro row hrow cell hcell
  unfold RawDataFrame.reindexRowsByRawValues at hrow
  simp only [List.mem_map] at hrow
  rcases hrow with ⟨target, _htarget, rfl⟩
  cases hidx : df.effectiveIndex.idxOf? target.toRawIndex with
  | none =>
      rw [hidx] at hcell
      change cell ∈ (df.columns.map (fun _ => RawValue.int64 fill)) at hcell
      simp only [List.mem_map] at hcell
      rcases hcell with ⟨_col, _hcol, rfl⟩
      exact ⟨fill, rfl⟩
  | some k =>
      rw [hidx] at hcell
      change cell ∈ (df.rows[k]?.getD
        (df.columns.map (fun _ => RawValue.int64 fill))) at hcell
      cases hget : df.rows[k]? with
      | none =>
          rw [hget] at hcell
          simp only [Option.getD_none, List.mem_map] at hcell
          rcases hcell with ⟨_col, _hcol, rfl⟩
          exact ⟨fill, rfl⟩
      | some srcRow =>
          rw [hget] at hcell
          exact hdf srcRow (List.mem_of_getElem? hget) cell hcell

private theorem RawDataFrame.astypeInt64_rows_int64_of
    {df : RawDataFrame}
    (hdf : ∀ row, row ∈ df.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n) :
    ∀ row, row ∈ df.astypeInt64.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n := by
  intro row hrow cell hcell
  unfold RawDataFrame.astypeInt64 at hrow
  simp only [List.mem_map] at hrow
  rcases hrow with ⟨srcRow, hsrcRow, rfl⟩
  simp only [List.mem_map] at hcell
  rcases hcell with ⟨srcCell, hsrcCell, rfl⟩
  rcases hdf srcRow hsrcRow srcCell hsrcCell with ⟨n, rfl⟩
  exact ⟨n, rfl⟩

/-- Every cell in a materialized crosstab is an integer count. -/
theorem RawSeries.crosstabStringColumns_rows_int64
    (rowTargets : List RawValue) (colTargets : List String)
    (index columns : RawSeries) :
    ∀ row, row ∈ (index.crosstabStringColumns rowTargets colTargets columns).rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n := by
  apply RawDataFrame.astypeInt64_rows_int64_of
  apply RawDataFrame.reindexRowsByRawValues_rows_int64_of
  apply RawDataFrame.reindexColumnsByStrings_rows_int64_of
  exact RawSeries.crosstabObservedStringColumns_rows_int64 index columns

end PrivJail
