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

import PrivJail.RuleHelpers
import PrivJail.RuleHelpers.Pandas.Proofs
import PrivJail.Rules.Series.Impls.Crosstab

noncomputable section

namespace PrivJail

private theorem filter_length_le {α : Type} (p : α → Bool) (xs : List α) :
    (xs.filter p).length ≤ xs.length := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
      simp only [List.filter]
      split
      · simp_all
      · simp_all
        omega

private theorem takeRows_toRawValues (k : ℕ) (s : RawSeries) :
    (s.takeRows k).toRawValues = s.toRawValues.take k := by
  cases s with
  | mk values index name =>
      cases values <;>
        simp [RawSeries.takeRows, RawSeries.takeValues,
          RawSeriesValues.toRawValues]

private theorem toRawValues_length (s : RawSeries) :
    s.toRawValues.length = s.values.length := by
  cases s with
  | mk values index name =>
      cases values <;> simp [RawSeries.toRawValues, RawSeriesValues.toRawValues]

private theorem reindex_lookup_dedup_map {α : Type _} (keys : List RawValue)
    (t : RawValue) (f : RawValue → α) (fill : α) :
    (match (keys.dedup.map RawValue.toRawIndex).idxOf? t.toRawIndex with
     | some k => (keys.dedup.map f)[k]?.getD fill
     | none => fill) = if t ∈ keys then f t else fill := by
  by_cases ht : t ∈ keys.dedup
  · have hIdxSome : ∃ k, (keys.dedup.map RawValue.toRawIndex).idxOf? t.toRawIndex = some k := by
      have htmap : t.toRawIndex ∈ keys.dedup.map RawValue.toRawIndex := List.mem_map.mpr ⟨t, ht, rfl⟩
      cases h : (keys.dedup.map RawValue.toRawIndex).idxOf? t.toRawIndex with
      | none => exact False.elim ((List.idxOf?_eq_none_iff.mp h) htmap)
      | some k => exact ⟨k, rfl⟩
    rcases hIdxSome with ⟨k, hk⟩
    simp only [hk]
    rcases (List.idxOf?_eq_some_iff.mp hk) with ⟨hklt, hgetIndex, _⟩
    have hgetIndex? : (keys.dedup.map RawValue.toRawIndex)[k]? = some t.toRawIndex := by
      rw [List.getElem?_eq_getElem hklt]; exact congrArg some hgetIndex
    rw [List.getElem?_map] at hgetIndex?
    have hgetDedup? : keys.dedup[k]? = some t := by
      cases hg : keys.dedup[k]? with
      | none => simp [hg] at hgetIndex?
      | some v => simp [hg] at hgetIndex?; exact congrArg some (RawValue.toRawIndex_injective hgetIndex?)
    rw [List.getElem?_map, hgetDedup?]
    simp [List.mem_dedup.mp ht]
  · have htmap_not : t.toRawIndex ∉ keys.dedup.map RawValue.toRawIndex := by
      intro hm; rcases List.mem_map.mp hm with ⟨v, hv, hv_eq⟩
      exact ht (RawValue.toRawIndex_injective hv_eq ▸ hv)
    simp only [List.idxOf?_eq_none_iff.mpr htmap_not]
    rw [if_neg (fun h => ht (List.mem_dedup.mpr h))]

private theorem crosstab_observed_effective_index
    (index columns : RawSeries) :
    (index.crosstabObservedStringColumns columns).effectiveIndex =
      (RawSeries.crosstabObservedRowTargets
        (index.takeRows (min index.values.length columns.values.length)).toRawValues
        (columns.takeRows (min index.values.length columns.values.length)).toRawValues).map
        RawValue.toRawIndex := by
  unfold RawSeries.crosstabObservedStringColumns RawDataFrame.effectiveIndex
  let pairs := RawSeries.crosstabObservedPairs
    (index.takeRows (min index.values.length columns.values.length))
    (columns.takeRows (min index.values.length columns.values.length))
  let targets := RawSeries.crosstabObservedRowTargets
    (index.takeRows (min index.values.length columns.values.length)).toRawValues
    (columns.takeRows (min index.values.length columns.values.length)).toRawValues
  by_cases ht : targets = []
  · simp [RawSeries.crosstabObservedStringColumnsCore, RawSeries.toPositionalValues,
      targets, ht, RawDataFrame.rangeIndex]
  · simp [RawSeries.crosstabObservedStringColumnsCore, RawSeries.toPositionalValues,
      targets, ht]

private theorem reindexColumns_effective_index
    (df : RawDataFrame) (targets : List String) (fill : Int64)
    (hunique : RawDataFrame.ColumnsUnique df) :
    (df.reindexColumnsByStrings targets fill hunique).effectiveIndex =
      df.effectiveIndex := by
  unfold RawDataFrame.reindexColumnsByStrings RawDataFrame.effectiveIndex
  by_cases hi : df.index = []
  · simp [hi]
  · simp [hi]

private theorem effectiveIndex_of_rows
    (rowTargets : List RawValue) (f : RawValue → List RawValue)
    (columns : List String) :
    ({ rows := rowTargets.map f,
       columns := columns,
       index := rowTargets.map RawValue.toRawIndex } : RawDataFrame).effectiveIndex =
      rowTargets.map RawValue.toRawIndex := by
  unfold RawDataFrame.effectiveIndex
  by_cases h : rowTargets = []
  · simp [h, RawDataFrame.rangeIndex]
  · simp [h]

def crosstabTargets (rowTargets : List RawValue) (colTargets : List String) :
    List (RawValue × RawValue) :=
  colTargets.flatMap (fun colTarget =>
    rowTargets.map (fun rowTarget => (rowTarget, RawValue.string colTarget)))

def crosstabObservedStringTargets
    (pairs : List (RawValue × RawValue)) : List String :=
  (pairs.filterMap (fun p =>
    match p.2 with
    | .string s => some s
    | _ => none)).dedup.mergeSort (fun a b => decide (a ≤ b))

private theorem crosstabTargets_nodup {rowTargets : List RawValue}
    {colTargets : List String}
    (hrow : rowTargets.Nodup) (hcol : colTargets.Nodup) :
    (crosstabTargets rowTargets colTargets).Nodup := by
  unfold crosstabTargets
  rw [List.nodup_flatMap]
  constructor
  · intro col _hmem
    exact hrow.map (fun _ _ h => congrArg Prod.fst h)
  · exact hcol.imp (by
      intro c1 c2 hne
      rw [Function.onFun]
      simp only [List.disjoint_left]
      intro p hp1 hp2
      simp only [List.mem_map] at hp1 hp2
      obtain ⟨r1, _hr1, hp1eq⟩ := hp1
      obtain ⟨r2, _hr2, hp2eq⟩ := hp2
      cases hp1eq
      injection hp2eq with _ hcoleq
      exact hne (RawValue.string.inj hcoleq.symm))

private theorem range_flatMap_getD_eq_flatMap {α β : Type} [Inhabited α]
    (xs : List α) (f : α → List β) :
    (List.range xs.length).flatMap (fun j => f (xs[j]?.getD default)) =
      xs.flatMap f := by
  rw [← List.flatMap_map]
  congr 1
  apply List.ext_getElem
  · simp
  · intro n h1 _h2
    simp only [List.length_map, List.length_range] at h1
    simp only [List.getElem_map, List.getElem_range]
    simp [List.getElem?_eq_getElem h1]

private theorem catCount_pair_eq_filter_length (rowTarget : RawValue)
    (colTarget : String) (pairs : List (RawValue × RawValue)) :
    catCount (rowTarget, RawValue.string colTarget) pairs =
      (pairs.filter (fun p =>
        p.1 = rowTarget ∧ p.2 = RawValue.string colTarget)).length := by
  unfold catCount
  congr 1
  apply List.filter_congr
  intro p _hp
  cases p with
  | mk a b =>
      simp only [Prod.mk.injEq]

private theorem reindex_lookup_dedup_string_map {α : Type _}
    (keys : List String) (t : String) (f : String → α) (fill : α) :
    (match keys.dedup.idxOf? t with
     | some k => (keys.dedup.map f)[k]?.getD fill
     | none => fill)
      = if t ∈ keys then f t else fill := by
  by_cases ht : t ∈ keys.dedup
  · have hIdxSome : ∃ k, keys.dedup.idxOf? t = some k := by
      cases h : keys.dedup.idxOf? t with
      | none => exact False.elim ((List.idxOf?_eq_none_iff.mp h) ht)
      | some k => exact ⟨k, rfl⟩
    rcases hIdxSome with ⟨k, hk⟩
    simp only [hk]
    rcases (List.idxOf?_eq_some_iff.mp hk) with ⟨hklt, hget, _⟩
    have hget? : keys.dedup[k]? = some t := by
      rw [List.getElem?_eq_getElem hklt]
      exact congrArg some hget
    rw [List.getElem?_map, hget?]
    simp [List.mem_dedup.mp ht]
  · have hiNone : keys.dedup.idxOf? t = none :=
      List.idxOf?_eq_none_iff.mpr ht
    rw [hiNone]
    rw [if_neg (fun h => ht (List.mem_dedup.mpr h))]

private theorem reindex_lookup_unique_string_map {α : Type _}
    (keys : List String) (t : String) (f : String → α) (fill : α)
    (hkeys : keys.Nodup) :
    (match keys.idxOf? t with
     | some k => (keys.map f)[k]?.getD fill
     | none => fill)
      = if t ∈ keys then f t else fill := by
  simpa [List.dedup_eq_self.mpr hkeys, List.getElem?_map] using
    (reindex_lookup_dedup_string_map keys t f fill)

private theorem crosstab_count_zero_of_row_not_mem
    (pairs : List (RawValue × RawValue)) {rowTarget : RawValue}
    (hrow : rowTarget ∉ pairs.map Prod.fst) (colTarget : String) :
    (pairs.filter (fun p =>
      p.1 = rowTarget ∧ p.2 = RawValue.string colTarget)).length = 0 := by
  apply List.length_eq_zero_iff.mpr
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro p hp
  simp only [List.mem_filter] at hp
  have hcond : p.1 = rowTarget ∧ p.2 = RawValue.string colTarget :=
    of_decide_eq_true hp.2
  exact hrow (List.mem_map.mpr ⟨p, hp.1, hcond.1⟩)

private theorem crosstab_count_zero_of_col_not_mem
    (pairs : List (RawValue × RawValue)) (rowTarget : RawValue)
    {colTarget : String}
    (hcol : colTarget ∉ crosstabObservedStringTargets pairs) :
    (pairs.filter (fun p =>
      p.1 = rowTarget ∧ p.2 = RawValue.string colTarget)).length = 0 := by
  apply List.length_eq_zero_iff.mpr
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro p hp
  simp only [List.mem_filter] at hp
  have hcond : p.1 = rowTarget ∧ p.2 = RawValue.string colTarget :=
    of_decide_eq_true hp.2
  apply hcol
  rw [crosstabObservedStringTargets]
  apply List.mem_mergeSort.mpr
  apply List.mem_dedup.mpr
  simp only [List.mem_filterMap]
  exact ⟨p, hp.1, by simp [hcond.2]⟩

private theorem crosstab_count_zero_bool_of_row_not_mem
    (pairs : List (RawValue × RawValue)) {rowTarget : RawValue}
    (hrow : rowTarget ∉ pairs.map Prod.fst) (colTarget : String) :
    (pairs.filter (fun p =>
      decide (p.1 = rowTarget) &&
        decide (p.2 = RawValue.string colTarget))).length = 0 := by
  apply List.length_eq_zero_iff.mpr
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro p hp
  simp only [List.mem_filter, Bool.and_eq_true, decide_eq_true_eq] at hp
  exact hrow (List.mem_map.mpr ⟨p, hp.1, hp.2.1⟩)

private theorem crosstab_count_zero_bool_of_col_not_mem
    (pairs : List (RawValue × RawValue)) (rowTarget : RawValue)
    {colTarget : String}
    (hcol : colTarget ∉ crosstabObservedStringTargets pairs) :
    (pairs.filter (fun p =>
      decide (p.1 = rowTarget) &&
        decide (p.2 = RawValue.string colTarget))).length = 0 := by
  apply List.length_eq_zero_iff.mpr
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro p hp
  simp only [List.mem_filter, Bool.and_eq_true, decide_eq_true_eq] at hp
  apply hcol
  rw [crosstabObservedStringTargets]
  apply List.mem_mergeSort.mpr
  apply List.mem_dedup.mpr
  simp only [List.mem_filterMap]
  exact ⟨p, hp.1, by simp [hp.2.2]⟩

private theorem RawSeries.crosstabStringColumns_colInt64Cells_eq
    (rowTargets : List RawValue) (colTargets : List String)
    (index columns : RawSeries) {j : Nat} (hj : j < colTargets.length) :
    RawDataFrame.colInt64Cells
      (RawSeries.crosstabStringColumns rowTargets colTargets index columns) j =
      rowTargets.map (fun rowTarget =>
        Int64.ofNat
          (((RawSeries.crosstabObservedPairs
            (index.takeRows (min index.values.length columns.values.length))
            (columns.takeRows (min index.values.length columns.values.length))).filter (fun p =>
            p.1 = rowTarget ∧
              p.2 = RawValue.string (colTargets[j]?.getD default))).length)) := by
  let pairs := RawSeries.crosstabObservedPairs
    (index.takeRows (min index.values.length columns.values.length))
    (columns.takeRows (min index.values.length columns.values.length))
  let observedRows :=
    RawSeries.crosstabObservedRowTargets
      (index.takeRows (min index.values.length columns.values.length)).toRawValues
      (columns.takeRows (min index.values.length columns.values.length)).toRawValues
  let observedCols := crosstabObservedStringTargets pairs
  have observedRowsNodup : observedRows.Nodup := by
    dsimp [observedRows]
    unfold RawSeries.crosstabObservedRowTargets
    exact List.Nodup.mergeSort (List.nodup_dedup _)
  have observedRowsDedup : observedRows.dedup = observedRows :=
    List.dedup_eq_self.mpr observedRowsNodup
  let observedRowFor := fun observedRow =>
    observedCols.map (fun observedCol =>
      RawValue.int64 (Int64.ofNat
        ((pairs.filter (fun p =>
          p.1 = observedRow ∧ p.2 = RawValue.string observedCol)).length)))
  let reindexCols := fun (row : List RawValue) =>
    colTargets.map (fun target =>
      match observedCols.idxOf? target with
      | some j => row[j]?.getD (RawValue.int64 0)
      | none => RawValue.int64 0)
  let rowFor := reindexCols ∘ observedRowFor
  let rowFill := colTargets.map (fun _ => RawValue.int64 0)
  have hjget : colTargets[j]?.getD default = colTargets[j] := by
    simp [List.getElem?_eq_getElem hj]
  simp only [RawSeries.crosstabStringColumns,
    RawSeries.crosstabObservedStringColumns,
    RawDataFrame.reindexRowsByRawValues,
    RawSeries.crosstabObservedStringColumnsCore,
    RawSeries.toPositionalValues,
    RawDataFrame.astypeInt64,
    RawDataFrame.colInt64Cells,

    List.map_map]
  rw [reindexColumns_effective_index]
  simp only [RawDataFrame.reindexColumnsByStrings]
  rw [effectiveIndex_of_rows]
  apply List.map_congr_left
  intro rowTarget _hrowTarget
  rw [hjget]
  simp only [Function.comp_apply, List.getElem?_map,
    ]
  simp only [Option.map_map]
  have hrowLookup := reindex_lookup_dedup_map observedRows rowTarget rowFor rowFill
  have hrowLookup' :
      (match (observedRows.map RawValue.toRawIndex).idxOf?
          rowTarget.toRawIndex with
      | some k => (Option.map rowFor observedRows[k]?).getD rowFill
      | none => rowFill)
        = if rowTarget ∈ observedRows then rowFor rowTarget else rowFill := by
    simpa [observedRowsDedup, List.getElem?_map] using hrowLookup
  have hrowLookupCell := congrArg (fun row => row[j]?) hrowLookup'
  simp only at hrowLookupCell
  have hrowLookupCellMap :=
    congrArg (Option.map RawValue.astypeInt64Cell) hrowLookupCell
  let decodeInt64? := fun opt : Option RawValue =>
    match opt with
    | some (RawValue.int64 x) => x
    | _ => 0
  change decodeInt64?
      (Option.map RawValue.astypeInt64Cell
        ((match (observedRows.map RawValue.toRawIndex).idxOf?
            rowTarget.toRawIndex with
          | some k => (Option.map rowFor observedRows[k]?).getD rowFill
          | none => rowFill)[j]?))
      = Int64.ofNat
        (((RawSeries.crosstabObservedPairs
          (index.takeRows (min index.values.length columns.values.length))
          (columns.takeRows (min index.values.length columns.values.length))).filter (fun p =>
          p.1 = rowTarget ∧ p.2 = RawValue.string colTargets[j])).length)
  have hrowLookupCellDecode := congrArg decodeInt64? hrowLookupCellMap
  rw [hrowLookupCellDecode]
  by_cases hrowObs : rowTarget ∈ observedRows
  · rw [if_pos hrowObs]
    let colKeys := pairs.filterMap (fun p =>
      match p.2 with
      | .string s => some s
      | _ => none)
    let cellFor := fun observedCol =>
      RawValue.int64 (Int64.ofNat
        ((pairs.filter (fun p =>
          p.1 = rowTarget ∧ p.2 = RawValue.string observedCol)).length))
    have observedColsNodup : observedCols.Nodup := by
      dsimp [observedCols, crosstabObservedStringTargets]
      exact List.Nodup.mergeSort (List.nodup_dedup _)
    have hcolLookup := reindex_lookup_unique_string_map
      observedCols colTargets[j] cellFor (RawValue.int64 0) observedColsNodup
    simp only [rowFor, reindexCols, observedRowFor, Function.comp_apply,
      List.getElem?_map,
      List.getElem?_eq_getElem hj, Option.map_some]
    have hcolLookup' :
        (match observedCols.idxOf? colTargets[j] with
        | some k => (Option.map cellFor observedCols[k]?).getD (RawValue.int64 0)
        | none => RawValue.int64 0)
          = if colTargets[j] ∈ observedCols then
              cellFor colTargets[j]
            else RawValue.int64 0 := by
      simpa [List.getElem?_map] using hcolLookup
    have hcolLookupDecode :=
      congrArg (fun cell => decodeInt64?
        (some (RawValue.astypeInt64Cell cell))) hcolLookup'
    simp only at hcolLookupDecode
    change decodeInt64?
        (some
          ((match observedCols.idxOf? colTargets[j] with
            | some k => (Option.map cellFor observedCols[k]?).getD (RawValue.int64 0)
            | none => RawValue.int64 0).astypeInt64Cell))
        = Int64.ofNat
          ((pairs.filter (fun p =>
            p.1 = rowTarget ∧ p.2 = RawValue.string colTargets[j])).length)
    rw [hcolLookupDecode]
    by_cases hcolObs : colTargets[j] ∈ observedCols
    · simp [hcolObs, cellFor, RawValue.astypeInt64Cell, decodeInt64?]
    · rw [if_neg hcolObs]
      simp [RawValue.astypeInt64Cell, decodeInt64?]
      rw [crosstab_count_zero_bool_of_col_not_mem pairs rowTarget
        (colTarget := colTargets[j]) (by
          intro hmem
          apply hcolObs
          simpa [observedCols, crosstabObservedStringTargets] using hmem)]
      rfl
  · rw [if_neg hrowObs]
    simp only [rowFill, List.getElem?_map, List.getElem?_eq_getElem hj,
      Option.map_some, RawValue.astypeInt64Cell_int64]
    simp [decodeInt64?]
    rw [crosstab_count_zero_bool_of_row_not_mem pairs (by
      intro hmem
      apply hrowObs
      have hmem' : rowTarget ∈
          (pairs.map Prod.fst).dedup.mergeSort RawValue.crosstabLE := by
        apply List.mem_mergeSort.mpr
        apply List.mem_dedup.mpr
        exact hmem
      simpa [observedRows, RawSeries.crosstabObservedRowTargets,
        RawSeries.crosstabObservedPairs, pairs] using hmem') colTargets[j]]
    rfl

/-- Row-major mathematical view of the target-materialized crosstab.
    Every requested row/column pair contains its exact natural count lifted
    to `Int64`, including zero-filled unobserved targets. -/
theorem RawSeries.crosstabStringColumns_rows_eq_counts
    (rowTargets : List RawValue) (colTargets : List String)
    (index columns : RawSeries) :
    (index.crosstabStringColumns rowTargets colTargets columns).rows =
      rowTargets.map (fun rowTarget =>
        colTargets.map (fun colTarget =>
          RawValue.int64
            (Int64.ofNat
              (catCount (rowTarget, RawValue.string colTarget)
                (RawSeries.crosstabObservedPairs
                  (index.takeRows (min index.values.length columns.values.length))
                  (columns.takeRows (min index.values.length columns.values.length))))))) := by
  let table := index.crosstabStringColumns rowTargets colTargets columns
  let observed := index.crosstabObservedStringColumns columns
  let hcols : RawDataFrame.ColumnsUnique observed := by
    change List.Nodup (RawSeries.crosstabObservedColumnTargets
      (index.takeRows (min index.values.length columns.values.length)).toRawValues
      (columns.takeRows (min index.values.length columns.values.length)).toRawValues)
    unfold RawSeries.crosstabObservedColumnTargets
    exact List.Nodup.mergeSort (List.nodup_dedup _)
  let cols := observed.reindexColumnsByStrings colTargets 0 hcols
  let hrows : RawDataFrame.IndexUnique cols := by
    right
    change List.Nodup (List.map RawValue.toRawIndex
      (RawSeries.crosstabObservedRowTargets
        (index.takeRows (min index.values.length columns.values.length)).toRawValues
        (columns.takeRows (min index.values.length columns.values.length)).toRawValues))
    apply RawValue.nodup_toRawIndex_map
    unfold RawSeries.crosstabObservedRowTargets
    exact List.Nodup.mergeSort (List.nodup_dedup _)
  let rows := cols.reindexRowsByRawValues rowTargets 0 hrows
  have htableLength : table.rows.length = rowTargets.length := by
    simp [table, RawSeries.crosstabStringColumns,
      RawSeries.crosstabObservedStringColumns,
      RawDataFrame.reindexRowsByRawValues, RawDataFrame.reindexColumnsByStrings,
      RawDataFrame.astypeInt64]
  have hcolsWidth : ∀ row, row ∈ cols.rows →
      row.length = colTargets.length := by
    intro row hrow
    simp only [cols, RawDataFrame.reindexColumnsByStrings, List.mem_map] at hrow
    rcases hrow with ⟨sourceRow, _hsourceRow, rfl⟩
    simp
  have hrowsWidth : ∀ row, row ∈ rows.rows →
      row.length = colTargets.length := by
    intro row hrow
    simp only [rows, RawDataFrame.reindexRowsByRawValues, List.mem_map] at hrow
    rcases hrow with ⟨rowTarget, _hrowTarget, rfl⟩
    cases hidx : cols.effectiveIndex.idxOf? rowTarget.toRawIndex with
    | none => simp [cols]
    | some i =>
        change (cols.rows[i]?.getD
          (cols.columns.map (fun _ => RawValue.int64 0))).length =
            colTargets.length
        cases hget : cols.rows[i]? with
        | none => simp [cols]
        | some sourceRow =>
            simp only [Option.getD_some]
            exact hcolsWidth sourceRow (List.mem_of_getElem? hget)
  have htableWidth : ∀ row, row ∈ table.rows →
      row.length = colTargets.length := by
    intro row hrow
    have htable : table = rows.astypeInt64 := rfl
    rw [htable] at hrow
    simp only [RawDataFrame.astypeInt64, List.mem_map] at hrow
    rcases hrow with ⟨sourceRow, hsourceRow, rfl⟩
    simpa using hrowsWidth sourceRow hsourceRow
  apply List.ext_getElem
  · simpa [htableLength]
  · intro i hi _hiRight
    change i < table.rows.length at hi
    have hiTargets : i < rowTargets.length := by simpa [htableLength] using hi
    have hrowMem : table.rows[i] ∈ table.rows := List.getElem_mem hi
    have hrowLength : table.rows[i].length = colTargets.length :=
      htableWidth table.rows[i] hrowMem
    apply List.ext_getElem
    · simpa [hrowLength]
    · intro j hj _hjRight
      change j < table.rows[i].length at hj
      have hjTargets : j < colTargets.length := by simpa [hrowLength] using hj
      have hjRow : j < table.rows[i].length := hj
      have hcellMem : table.rows[i][j] ∈ table.rows[i] :=
        List.getElem_mem hjRow
      obtain ⟨cell, hcell⟩ := RawSeries.crosstabStringColumns_rows_int64
        rowTargets colTargets index columns table.rows[i] hrowMem
          table.rows[i][j] hcellMem
      have hcol := RawSeries.crosstabStringColumns_colInt64Cells_eq
        rowTargets colTargets index columns hjTargets
      have hcolGet := congrArg (fun cells => cells[i]?) hcol
      change (table.colInt64Cells j)[i]? = _ at hcolGet
      simp only [RawDataFrame.colInt64Cells, List.getElem?_map,
        List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hiTargets,
        Option.map_some] at hcolGet
      rw [List.getElem?_eq_getElem hjRow, hcell] at hcolGet
      rw [hcell]
      simpa [List.getElem?_eq_getElem hjTargets,
        catCount_pair_eq_filter_length] using hcolGet

private theorem RawSeries.crosstabStringColumns_flat_eq_catHistInt64
    (rowTargets : List RawValue) (colTargets : List String)
    (index columns : RawSeries) :
    (List.range
        (RawSeries.crosstabStringColumns rowTargets colTargets index columns).columns.length).flatMap
        (RawDataFrame.colInt64Cells
          (RawSeries.crosstabStringColumns rowTargets colTargets index columns)) =
      catHistInt64 (crosstabTargets rowTargets colTargets)
        (RawSeries.crosstabObservedPairs
          (index.takeRows (min index.values.length columns.values.length))
          (columns.takeRows (min index.values.length columns.values.length))) := by
  unfold crosstabTargets catHistInt64 catHist
  simp only [List.map_flatMap, List.map_map]
  apply Eq.trans
  · apply List.flatMap_congr
    intro j hj
    have hjlt : j < colTargets.length := by
      simpa using List.mem_range.mp hj
    rw [RawSeries.crosstabStringColumns_colInt64Cells_eq
      rowTargets colTargets index columns hjlt]
  · rw [show (RawSeries.crosstabStringColumns rowTargets colTargets index columns).columns.length =
        colTargets.length by simp [RawSeries.crosstabStringColumns]]
    rw [range_flatMap_getD_eq_flatMap (xs := colTargets) (f := fun colTarget =>
      rowTargets.map (fun rowTarget =>
        Int64.ofNat
          (((RawSeries.crosstabObservedPairs
            (index.takeRows (min index.values.length columns.values.length))
            (columns.takeRows (min index.values.length columns.values.length))).filter (fun p =>
            p.1 = rowTarget ∧ p.2 = RawValue.string colTarget)).length)))]
    apply List.flatMap_congr
    intro colTarget _hcol
    apply List.map_congr_left
    intro rowTarget _hrow
    simp [catCount_pair_eq_filter_length]

/-- Adult/basic-query scoped crosstab over two aligned categorical Series.
    Row labels come from the first Series's categorical targets; output
    columns are restricted to string categorical targets because
    `RawDataFrame.columns` is `List String`. -/

private theorem crosstabSeriesImpl_counter (env : Env [.privSeries, .privSeries])
    (c : ℕ) : (crosstabSeriesImpl env c).2 = c := by
  dsimp only [crosstabSeriesImpl, RuleImpl]
  repeat (first | split | rfl)

noncomputable def crosstabSeriesRuleSound : RuleSoundness crosstabSeriesImpl where
  counter_sound := counter_sound_same crosstabSeriesImpl_counter
  control_sound := control_sound_same_counter crosstabSeriesImpl_counter (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨ha₁, hd₁, hb₁, hmr₁⟩ := hctrl.lookup .here
    obtain ⟨ha₂, hd₂, _hb₂, _hmr₂⟩ := hctrl.lookup (.there .here)
    dsimp only [crosstabSeriesImpl, RuleImpl]
    cases hM : (env.lookup .here).maxRecords with
    | none =>
        have hM' : (env'.lookup .here).maxRecords = none := hmr₁.1 ▸ hM
        simp [ hM', ResultControlRel]
    | some N =>
        have hM' : (env'.lookup .here).maxRecords = some N := hmr₁.1 ▸ hM
        simp only [ hM']
        by_cases hN : N < 2^63
        · simp only [hN, dite_true]
          by_cases halign : (env.lookup .here).align =
              (env.lookup (.there .here)).align
          · have halign' : (env'.lookup .here).align =
                (env'.lookup (.there .here)).align := by
              rw [← ha₁, ← ha₂]
              exact halign
            simp only [halign, halign', dite_true]
            by_cases hColUnit : (env.lookup (.there .here)).unit = .row
            · have hColUnit' : (env'.lookup (.there .here)).unit = .row := by
                rw [← _hmr₂.2]
                exact hColUnit
              simp only [hColUnit, hColUnit', dite_true]
              cases hRow : (env.lookup .here).domain.categoricalTargets with
              | none =>
                  have hRow' : (env'.lookup .here).domain.categoricalTargets = none :=
                    hd₁ ▸ hRow
                  simp [ hRow', ResultControlRel]
              | some rowTargets =>
                  have hRow' : (env'.lookup .here).domain.categoricalTargets =
                      some rowTargets := hd₁ ▸ hRow
                  simp only [ hRow']
                  cases hCol : (env.lookup (.there .here)).domain.stringCategoricalTargets? with
                  | none =>
                      have hCol' : (env'.lookup (.there .here)).domain.stringCategoricalTargets? =
                          none := hd₂ ▸ hCol
                      simp [ hCol', ResultControlRel]
                  | some colTargets =>
                      have hCol' : (env'.lookup (.there .here)).domain.stringCategoricalTargets? =
                          some colTargets := hd₂ ▸ hCol
                      simp only [ hCol']
                      cases hF : (env.lookup .here).finiteBound with
                      | ok B =>
                          have hF' : (env'.lookup .here).finiteBound = .ok B := by
                            rw [PrivSeries.finiteBound_eq_of_bound_unit hb₁ hmr₁.2, hF]
                          simp only [ hF', ResultControlRel]
                          show ControlRel .privAggDataFrame _ _
                          refine ⟨rfl, rfl, ?_, rfl, rfl⟩
                          show (_ : List AggBound) = _
                          rfl
                      | error e =>
                          have hF' : (env'.lookup .here).finiteBound = .error e := by
                            rw [PrivSeries.finiteBound_eq_of_bound_unit hb₁ hmr₁.2, hF]
                          simp [ hF', ResultControlRel]
            · have hColUnit' : ¬ (env'.lookup (.there .here)).unit = .row := by
                intro h'
                apply hColUnit
                rw [_hmr₂.2]
                exact h'
              simp [hColUnit, hColUnit', ResultControlRel]
          · have halign' : ¬ ((env'.lookup .here).align =
                (env'.lookup (.there .here)).align) := by
              intro h'
              apply halign
              rw [ha₁, ha₂]
              exact h'
            simp [halign, halign', ResultControlRel]
        · simp only [hN, dite_false, ResultControlRel]
  )
  metadata_sound := by
    intro env w c c' _hvalid happly
    refine ⟨?_, ?_, trivial⟩
    · dsimp only [crosstabSeriesImpl, RuleImpl] at happly
      cases hM : (env.lookup .here).maxRecords with
      | none => rw [hM] at happly; simp at happly
      | some N =>
          rw [hM] at happly
          by_cases hN : N < 2^63
          · simp only [hN, dite_true] at happly
            by_cases halign : (env.lookup .here).align =
                (env.lookup (.there .here)).align
            · simp only [halign, dite_true] at happly
              by_cases hColUnit : (env.lookup (.there .here)).unit = .row
              · simp only [hColUnit, dite_true] at happly
                cases hRow : (env.lookup .here).domain.categoricalTargets with
                | none => rw [hRow] at happly; simp at happly
                | some rowTargets =>
                    rw [hRow] at happly
                    cases hCol : (env.lookup (.there .here)).domain.stringCategoricalTargets? with
                    | none => rw [hCol] at happly; simp at happly
                    | some colTargets =>
                        rw [hCol] at happly
                        cases hF : (env.lookup .here).finiteBound with
                        | error e => rw [hF] at happly; simp at happly
                        | ok B =>
                            rw [hF] at happly
                            simp only [Prod.mk.injEq, Result.ok.injEq] at happly
                            obtain ⟨hw, _⟩ := happly
                            subst hw
                            exact ⟨rfl, rfl⟩
              · simp [hColUnit] at happly
            · simp only [halign, dite_false] at happly; simp at happly
          · simp only [hN, dite_false] at happly; simp at happly
    · dsimp only [crosstabSeriesImpl, RuleImpl] at happly
      cases hM : (env.lookup .here).maxRecords with
      | none => rw [hM] at happly; simp at happly
      | some N =>
          rw [hM] at happly
          by_cases hN : N < 2^63
          · simp only [hN, dite_true] at happly
            by_cases halign : (env.lookup .here).align =
                (env.lookup (.there .here)).align
            · simp only [halign, dite_true] at happly
              by_cases hColUnit : (env.lookup (.there .here)).unit = .row
              · simp only [hColUnit, dite_true] at happly
                cases hRow : (env.lookup .here).domain.categoricalTargets with
                | none => rw [hRow] at happly; simp at happly
                | some rowTargets =>
                    rw [hRow] at happly
                    cases hCol : (env.lookup (.there .here)).domain.stringCategoricalTargets? with
                    | none => rw [hCol] at happly; simp at happly
                    | some colTargets =>
                        rw [hCol] at happly
                        cases hF : (env.lookup .here).finiteBound with
                        | error e => rw [hF] at happly; simp at happly
                        | ok B =>
                            rw [hF] at happly
                            simp only [Prod.mk.injEq, Result.ok.injEq] at happly
                            obtain ⟨hw, _⟩ := happly
                            subst hw
                            intro _ _ cell _hcell
                            rename_i hrow
                            rcases RawSeries.crosstabStringColumns_rows_int64
                                rowTargets colTargets (env.lookup .here).value
                                (env.lookup (.there .here)).value
                                _ hrow cell _hcell with ⟨n, rfl⟩
                            exact ⟨n, rfl, trivial⟩
              · simp [hColUnit] at happly
            · simp only [halign, dite_false] at happly; simp at happly
          · simp only [hN, dite_false] at happly; simp at happly
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have hctrl := hinv.control
    have happly₁ := hrun
    have happly₂ := hrun'
    have hctrl_out := hout
    obtain ⟨ha₁, hd₁, hb₁, hmr₁⟩ := hctrl.lookup .here
    obtain ⟨ha₂, hd₂, _hb₂, _hmr₂⟩ := hctrl.lookup (.there .here)
    have hSizeEnv : MetadataComponent.SizeValid .privSeries (env.lookup .here) :=
      (hinv.valid.metadata .here).size
    have hSizeEnv' : MetadataComponent.SizeValid .privSeries (env'.lookup .here) :=
      (hinv.valid'.metadata .here).size
    dsimp only [crosstabSeriesImpl, RuleImpl] at happly₁ happly₂
    cases hM : (env.lookup .here).maxRecords with
    | none => rw [hM] at happly₁; simp at happly₁
    | some N =>
        have hM' : (env'.lookup .here).maxRecords = some N := hmr₁.1 ▸ hM
        rw [hM] at happly₁
        rw [hM'] at happly₂
        by_cases hN : N < 2^63
        · simp only [hN, dite_true] at happly₁ happly₂
          by_cases halign : (env.lookup .here).align =
              (env.lookup (.there .here)).align
          · have halign' : (env'.lookup .here).align =
                (env'.lookup (.there .here)).align := by
              rw [← ha₁, ← ha₂]
              exact halign
            simp only [halign, halign', dite_true] at happly₁ happly₂
            by_cases hColUnit : (env.lookup (.there .here)).unit = .row
            · have hColUnit' : (env'.lookup (.there .here)).unit = .row := by
                rw [← _hmr₂.2]
                exact hColUnit
              simp only [hColUnit, hColUnit', dite_true] at happly₁ happly₂
              cases hRow : (env.lookup .here).domain.categoricalTargets with
              | none => rw [hRow] at happly₁; simp at happly₁
              | some rowTargets =>
                  have hRow' : (env'.lookup .here).domain.categoricalTargets =
                      some rowTargets := hd₁ ▸ hRow
                  rw [hRow] at happly₁
                  rw [hRow'] at happly₂
                  cases hCol : (env.lookup (.there .here)).domain.stringCategoricalTargets? with
                  | none => rw [hCol] at happly₁; simp at happly₁
                  | some colTargets =>
                      have hCol' : (env'.lookup (.there .here)).domain.stringCategoricalTargets? =
                          some colTargets := hd₂ ▸ hCol
                      rw [hCol] at happly₁
                      rw [hCol'] at happly₂
                      cases hF : (env.lookup .here).finiteBound with
                      | error e => rw [hF] at happly₁; simp at happly₁
                      | ok B =>
                          rw [hF] at happly₁
                          have hIndexUnit : (env.lookup .here).unit = .row :=
                            PrivSeries.unit_eq_row_of_finiteBound_ok hF
                          have hBopt : (env.lookup .here).bound = some B :=
                            PrivSeries.bound_eq_some_of_finiteBound_ok hF
                          have hF' : (env'.lookup .here).finiteBound = .ok B := by
                            rw [PrivSeries.finiteBound_eq_of_bound_unit hb₁ hmr₁.2, hF]
                          rw [hF'] at happly₂
                          simp only [Prod.mk.injEq, Result.ok.injEq] at happly₁ happly₂
                          obtain ⟨hw, _⟩ := happly₁; subst hw
                          obtain ⟨hw', _⟩ := happly₂; subst hw'
                          have hrowNodup : rowTargets.Nodup :=
                            ValueDomain.categoricalTargets_nodup hRow
                          have hcolNodup : colTargets.Nodup :=
                            ValueDomain.stringCategoricalTargets?_nodup hCol
                          have htargetsNodup :
                              (crosstabTargets rowTargets colTargets).Nodup :=
                            crosstabTargets_nodup hrowNodup hcolNodup
                          have hLen : (env.lookup .here).value.toRawValues.length < 2^63 := by
                            change recordsCappedBy (env.lookup .here).maxRecords
                              (env.lookup .here).value.toRawValues at hSizeEnv
                            rw [hM] at hSizeEnv
                            exact Nat.lt_of_le_of_lt hSizeEnv hN
                          have hLen' : (env'.lookup .here).value.toRawValues.length < 2^63 := by
                            change recordsCappedBy (env'.lookup .here).maxRecords
                              (env'.lookup .here).value.toRawValues at hSizeEnv'
                            rw [hM'] at hSizeEnv'
                            exact Nat.lt_of_le_of_lt hSizeEnv' hN
                          have hfin : RecordCap.privSeries.HasSourceBound (env.lookup .here) := by
                            change (match (env.lookup .here).unit with
                              | .row => (env.lookup .here).boundOpt =
                                  some ((env.lookup .here).bound.getD 0)
                              | .user _ => (env.lookup .here).bound =
                                  some ((env.lookup .here).bound.getD 0))
                            rw [hIndexUnit]
                            simp [PrivSeries.boundOpt, hIndexUnit, hBopt]
                          have hkindSeries :
                              (RecordCap.privSeries).recordMetricMode (env.lookup .here) =
                                (RecordCap.privSeries).recordMetricMode
                                  (env.lookup (.there .here)) := by
                            rw [RecordCap.recordMetricMode_privSeries_row _ hIndexUnit,
                              RecordCap.recordMetricMode_privSeries_row _ hColUnit]
                          obtain ⟨σ, kind, xs, ys, proj₁, proj₂,
                                  h1, h1', h2, h2', hxsys, hkind, _hne₁, _hne₂⟩ :=
                            hinv.sourceAlign.sharedSources.sharedSourceOfRef
                              (.privSeries) (.privSeries) .here (.there .here)
                              hkindSeries
                              (RecordCap.recordMetricMode_privSeries_row _
                                hIndexUnit)
                              halign hfin
                          change (env.lookup .here).value.toRawValues = xs.map proj₁ at h1
                          change (env'.lookup .here).value.toRawValues = ys.map proj₁ at h1'
                          change (env.lookup (.there .here)).value.toRawValues = xs.map proj₂ at h2
                          change (env'.lookup (.there .here)).value.toRawValues = ys.map proj₂ at h2'
                          have hxsLen : xs.length < 2^63 := by
                            change recordsCappedBy (env.lookup .here).maxRecords
                              (env.lookup .here).value.toRawValues at hSizeEnv
                            rw [hM] at hSizeEnv
                            rw [h1] at hSizeEnv
                            simpa [List.length_map] using Nat.lt_of_le_of_lt hSizeEnv hN
                          have hysLen : ys.length < 2^63 := by
                            change recordsCappedBy (env'.lookup .here).maxRecords
                              (env'.lookup .here).value.toRawValues at hSizeEnv'
                            rw [hM'] at hSizeEnv'
                            rw [h1'] at hSizeEnv'
                            simpa [List.length_map] using Nat.lt_of_le_of_lt hSizeEnv' hN
                          refine ⟨rfl, ?_, ?_, ?_⟩
                          · exact PrivAggDataFrame.ControlRel.domain_eq hctrl_out
                          · exact PrivAggDataFrame.ControlRel.bound_eq hctrl_out
                          · show PrivAggDataFrame.BoundRelBody .flat
                              [{ l0 := none, l1 := some (.nat B), linf := none, l2 := none }]
                              (RawSeries.crosstabStringColumns rowTargets colTargets
                                (env.lookup .here).value (env.lookup (.there .here)).value)
                              (RawSeries.crosstabStringColumns rowTargets colTargets
                                (env'.lookup .here).value (env'.lookup (.there .here)).value)
                            unfold PrivAggDataFrame.BoundRelBody
                            constructor
                            · simp [RawSeries.crosstabStringColumns]
                            · rw [RawSeries.crosstabStringColumns_flat_eq_catHistInt64,
                                  RawSeries.crosstabStringColumns_flat_eq_catHistInt64]
                              have h1_D : (env.lookup .here).value.toRawValues = xs.map proj₁ := h1
                              have h2_D : (env.lookup (.there .here)).value.toRawValues = xs.map proj₂ := h2
                              have h1_D' : (env'.lookup .here).value.toRawValues = ys.map proj₁ := h1'
                              have h2_D' : (env'.lookup (.there .here)).value.toRawValues = ys.map proj₂ := h2'
                              have hlen1 : (env.lookup .here).value.values.length = xs.length := by
                                calc
                                  _ = (env.lookup .here).value.toRawValues.length :=
                                    (toRawValues_length _).symm
                                  _ = (xs.map proj₁).length := congrArg List.length h1_D
                                  _ = xs.length := by simp
                              have hlen2 : (env.lookup (.there .here)).value.values.length = xs.length := by
                                calc
                                  _ = (env.lookup (.there .here)).value.toRawValues.length :=
                                    (toRawValues_length _).symm
                                  _ = (xs.map proj₂).length := congrArg List.length h2_D
                                  _ = xs.length := by simp
                              have hlen1' : (env'.lookup .here).value.values.length = ys.length := by
                                calc
                                  _ = (env'.lookup .here).value.toRawValues.length :=
                                    (toRawValues_length _).symm
                                  _ = (ys.map proj₁).length := congrArg List.length h1_D'
                                  _ = ys.length := by simp
                              have hlen2' : (env'.lookup (.there .here)).value.values.length = ys.length := by
                                calc
                                  _ = (env'.lookup (.there .here)).value.toRawValues.length :=
                                    (toRawValues_length _).symm
                                  _ = (ys.map proj₂).length := congrArg List.length h2_D'
                                  _ = ys.length := by simp
                              have hmin :
                                  min (env.lookup .here).value.values.length
                                      (env.lookup (.there .here)).value.values.length = xs.length := by
                                simp [hlen1, hlen2]
                              have hmin' :
                                  min (env'.lookup .here).value.values.length
                                      (env'.lookup (.there .here)).value.values.length = ys.length := by
                                simp [hlen1', hlen2']
                              simp only [RawSeries.crosstabObservedPairs, takeRows_toRawValues]
                              rw [h1_D, h2_D, h1_D', h2_D']
                              simp [hmin, hmin']
                              have htake₁ : List.take xs.length (List.map proj₁ xs) =
                                  List.map proj₁ xs := by simp
                              have htake₂ : List.take xs.length (List.map proj₂ xs) =
                                  List.map proj₂ xs := by simp
                              have htake₁' : List.take ys.length (List.map proj₁ ys) =
                                  List.map proj₁ ys := by simp
                              have htake₂' : List.take ys.length (List.map proj₂ ys) =
                                  List.map proj₂ ys := by simp
                              rw [htake₁, htake₂, htake₁', htake₂']
                              simp only [RawSeries.crosstabObservedPairsFromValues]
                              rw [show (List.map proj₁ xs).zip (List.map proj₂ xs) =
                                    xs.map (fun z => (proj₁ z, proj₂ z)) by
                                  change List.zipWith Prod.mk (xs.map proj₁) (xs.map proj₂) = _
                                  rw [List.zipWith_map, List.zipWith_self],
                                  show (List.map proj₁ ys).zip (List.map proj₂ ys) =
                                    ys.map (fun z => (proj₁ z, proj₂ z)) by
                                  change List.zipWith Prod.mk (ys.map proj₁) (ys.map proj₂) = _
                                  rw [List.zipWith_map, List.zipWith_self]]
                              change Metric.l1Int64List.dist
                                (catHistInt64 (crosstabTargets rowTargets colTargets)
                                  ((xs.map (fun z => (proj₁ z, proj₂ z))).filter (fun p =>
                                    match p.1, p.2 with
                                    | .missing, _ => false
                                    | _, .string _ => true
                                    | _, _ => false)))
                                (catHistInt64 (crosstabTargets rowTargets colTargets)
                                  ((ys.map (fun z => (proj₁ z, proj₂ z))).filter (fun p =>
                                    match p.1, p.2 with
                                    | .missing, _ => false
                                    | _, .string _ => true
                                    | _, _ => false))) ≤ B
                              have hcat := catHistInt64_l1_le_lcsDist
                                (crosstabTargets rowTargets colTargets) htargetsNodup
                                ((xs.map (fun z => (proj₁ z, proj₂ z))).filter (fun p =>
                                  match p.1, p.2 with
                                  | .missing, _ => false
                                  | _, .string _ => true
                                  | _, _ => false))
                                ((ys.map (fun z => (proj₁ z, proj₂ z))).filter (fun p =>
                                  match p.1, p.2 with
                                  | .missing, _ => false
                                  | _, .string _ => true
                                  | _, _ => false))
                                (by
                                  exact Nat.lt_of_le_of_lt
                                    (filter_length_le _ _)
                                    (by simpa using hxsLen))
                                (by
                                  exact Nat.lt_of_le_of_lt
                                    (filter_length_le _ _)
                                    (by simpa using hysLen))
                              have hsource_lcs : lcsDist
                                  (xs.map (fun z => (proj₁ z, proj₂ z)))
                                  (ys.map (fun z => (proj₁ z, proj₂ z))) ≤ B := by
                                have hcap_lcs :
                                    (RecordCap.privSeries).recordMetricMode
                                      (env.lookup .here) = .lcs :=
                                  RecordCap.recordMetricMode_privSeries_row _ hIndexUnit
                                have h := kind.lcs_bound_of_mode
                                  (hkind.trans hcap_lcs) hxsys
                                have hgetd : (env.lookup .here).bound.getD 0 = B := by
                                  simp [hBopt]
                                change lcsDist xs ys ≤ (env.lookup .here).bound.getD 0 at h
                                rw [hgetd] at h
                                exact (lcsDist_map_le _ _ _).trans h
                              have hxsys_lcs : lcsDist
                                  ((xs.map (fun z => (proj₁ z, proj₂ z))).filter (fun p =>
                                    match p.1, p.2 with
                                    | .missing, _ => false
                                    | _, .string _ => true
                                    | _, _ => false))
                                  ((ys.map (fun z => (proj₁ z, proj₂ z))).filter (fun p =>
                                    match p.1, p.2 with
                                    | .missing, _ => false
                                    | _, .string _ => true
                                    | _, _ => false)) ≤ B := by
                                have hfilter := lcsDist_filter_le
                                  (α := RawValue × RawValue) (fun p : RawValue × RawValue =>
                                  match p.1, p.2 with
                                  | .missing, _ => false
                                  | _, .string _ => true
                                  | _, _ => false)
                                  (xs.map (fun z => (proj₁ z, proj₂ z)))
                                  (ys.map (fun z => (proj₁ z, proj₂ z)))
                                exact hfilter.trans hsource_lcs
                              exact Nat.le_trans hcat hxsys_lcs
            · simp [hColUnit] at happly₁
          · have halign' : ¬ ((env'.lookup .here).align =
                (env'.lookup (.there .here)).align) := by
              intro h'
              apply halign
              rw [ha₁, ha₂]
              exact h'
            simp [halign] at happly₁
        · simp only at happly₁
          rw [dif_neg hN] at happly₁
          simp at happly₁
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

end PrivJail
