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
import PrivJail.Rules.DataFrame.Impls.Aggregate
import PrivJail.Raw.Pandas.Proofs

noncomputable section

namespace PrivJail

private theorem reindex_lookup_dedup_map {α : Type _} (keys : List RawValue)
    (t : RawValue) (f : RawValue → α) (fill : α) :
    (match ((firstOccurrences keys).map RawValue.toRawIndex).idxOf? t.toRawIndex with
     | some k => ((firstOccurrences keys).map f)[k]?.getD fill
     | none => fill)
      = if t ∈ keys then f t else fill := by
  by_cases ht : t ∈ firstOccurrences keys
  · have hIdxSome :
        ∃ k, ((firstOccurrences keys).map RawValue.toRawIndex).idxOf? t.toRawIndex = some k := by
      have htmap : t.toRawIndex ∈ (firstOccurrences keys).map RawValue.toRawIndex :=
        List.mem_map.mpr ⟨t, ht, rfl⟩
      cases h : ((firstOccurrences keys).map RawValue.toRawIndex).idxOf? t.toRawIndex with
      | none => exact False.elim ((List.idxOf?_eq_none_iff.mp h) htmap)
      | some k => exact ⟨k, rfl⟩
    rcases hIdxSome with ⟨k, hk⟩
    simp only [hk]
    rcases (List.idxOf?_eq_some_iff.mp hk) with ⟨hklt, hgetIndex, _⟩
    have hgetIndex? :
        ((firstOccurrences keys).map RawValue.toRawIndex)[k]? = some t.toRawIndex := by
      rw [List.getElem?_eq_getElem hklt]
      exact congrArg some hgetIndex
    rw [List.getElem?_map] at hgetIndex?
    have hgetDedup? : (firstOccurrences keys)[k]? = some t := by
      cases hg : (firstOccurrences keys)[k]? with
      | none => simp [hg] at hgetIndex?
      | some v =>
          simp [hg] at hgetIndex?
          exact congrArg some (RawValue.toRawIndex_injective hgetIndex?)
    rw [List.getElem?_map, hgetDedup?]
    simp [mem_firstOccurrences.mp ht]
  · have htmap_not : t.toRawIndex ∉ (firstOccurrences keys).map RawValue.toRawIndex := by
      intro hm
      rcases List.mem_map.mp hm with ⟨v, hv, hv_eq⟩
      exact ht (RawValue.toRawIndex_injective hv_eq ▸ hv)
    simp only [List.idxOf?_eq_none_iff.mpr htmap_not]
    rw [if_neg (fun h => ht (mem_firstOccurrences.mpr h))]

/-- Column-`i` cell-count of `t` equals the `filterByValue` row count. -/

private theorem filterMap_count_eq_filter_length (i : ℕ) (t : RawValue)
    (rows : List RawRow) :
    (rows.filterMap (fun r => r[i]?)).count t
      = (rows.filter (RawDataFrame.rowEqValueAt i t)).length := by
  induction rows with
  | nil => rfl
  | cons r rs ih =>
      rw [List.filterMap_cons, List.filter_cons]
      cases hr : r[i]? with
      | none => simp [RawDataFrame.rowEqValueAt, hr, ih]
      | some v =>
          by_cases hv : v = t
          · subst hv
            simp [RawDataFrame.rowEqValueAt, hr,  ih]
          · simp [RawDataFrame.rowEqValueAt, hr, hv,  ih]

private theorem filterMap_nonmissing_count_eq_filter_length (i : ℕ) (t : RawValue)
    (rows : List RawRow) (ht : t ≠ RawValue.missing) :
    ((rows.filterMap (fun r => r[i]?)).filter
        (fun v => v != RawValue.missing)).count t
      = (rows.filter (RawDataFrame.rowEqValueAt i t)).length := by
  induction rows with
  | nil => rfl
  | cons r rs ih =>
      cases hr : r[i]? with
      | none => simp [hr, RawDataFrame.rowEqValueAt, ih]
      | some v =>
          by_cases hv : v = RawValue.missing
          · subst v
            have hrow : RawDataFrame.rowEqValueAt i t r = false := by
              unfold RawDataFrame.rowEqValueAt
              rw [hr]
              simp [Ne.symm ht]
            simp [hr, hrow, ih]
          · by_cases hvt : v = t
            · subst v
              simp [hr, RawDataFrame.rowEqValueAt, hv, ih]
            · simp [hr, RawDataFrame.rowEqValueAt, hv, hvt, ih]

private theorem categoricalTargets_no_missing
    {d : ValueDomain} {targets : List RawValue}
    (h : d.categoricalTargets = some targets) :
    ∀ t ∈ targets, t ≠ RawValue.missing := by
  cases d with
  | int64 s =>
      cases s with
      | any => simp [ValueDomain.categoricalTargets] at h
      | intRange _ => simp [ValueDomain.categoricalTargets] at h
      | categorical cd =>
          simp [ValueDomain.categoricalTargets] at h
          subst targets
          intro t ht
          rcases List.mem_map.mp ht with ⟨x, _, rfl⟩
          simp
  | nullableInt64 s =>
      cases s with
      | any => simp [ValueDomain.categoricalTargets] at h
      | intRange _ => simp [ValueDomain.categoricalTargets] at h
      | categorical cd =>
          simp [ValueDomain.categoricalTargets] at h
          subst targets
          intro t ht
          rcases List.mem_map.mp ht with ⟨x, _, rfl⟩
          simp
  | uint64 s =>
      cases s with
      | any => simp [ValueDomain.categoricalTargets] at h
      | categorical cd =>
          simp [ValueDomain.categoricalTargets] at h
          subst targets
          intro t ht
          rcases List.mem_map.mp ht with ⟨x, _, rfl⟩
          simp
  | nullableUInt64 s =>
      cases s with
      | any => simp [ValueDomain.categoricalTargets] at h
      | categorical cd =>
          simp [ValueDomain.categoricalTargets] at h
          subst targets
          intro t ht
          rcases List.mem_map.mp ht with ⟨x, _, rfl⟩
          simp
  | bool s =>
      cases s with
      | any => simp [ValueDomain.categoricalTargets] at h
      | categorical cd =>
          simp [ValueDomain.categoricalTargets] at h
          subst targets
          intro t ht
          rcases List.mem_map.mp ht with ⟨x, _, rfl⟩
          simp
  | nullableBool s =>
      cases s with
      | any => simp [ValueDomain.categoricalTargets] at h
      | categorical cd =>
          simp [ValueDomain.categoricalTargets] at h
          subst targets
          intro t ht
          rcases List.mem_map.mp ht with ⟨x, _, rfl⟩
          simp
  | string s =>
      cases s with
      | any => simp [ValueDomain.categoricalTargets] at h
      | categorical cd =>
          simp [ValueDomain.categoricalTargets] at h
          subst targets
          intro t ht
          rcases List.mem_map.mp ht with ⟨x, _, rfl⟩
          simp
  | nullableString s =>
      cases s with
      | any => simp [ValueDomain.categoricalTargets] at h
      | categorical cd =>
          simp [ValueDomain.categoricalTargets] at h
          subst targets
          intro t ht
          rcases List.mem_map.mp ht with ⟨x, _, rfl⟩
          simp
  | float64 s =>
      cases s with
      | any => simp [ValueDomain.categoricalTargets] at h
      | floatRange _ => simp [ValueDomain.categoricalTargets] at h
      | categorical cd =>
          simp [ValueDomain.categoricalTargets] at h
          subst targets
          intro t ht
          rcases List.mem_map.mp ht with ⟨x, _, rfl⟩
          simp
  | nullableFloat64 s =>
      cases s with
      | any => simp [ValueDomain.categoricalTargets] at h
      | floatRange _ => simp [ValueDomain.categoricalTargets] at h
      | categorical cd =>
          simp [ValueDomain.categoricalTargets] at h
          subst targets
          intro t ht
          rcases List.mem_map.mp ht with ⟨x, _, rfl⟩
          simp

private theorem categoricalAt_no_missing
    {pd : ProdDomain} {i : ℕ} {targets : List RawValue}
    (h : pd.categoricalAt i = some targets) :
    ∀ t ∈ targets, t ≠ RawValue.missing := by
  unfold ProdDomain.categoricalAt at h
  cases hd : pd[i]? with
  | none => simp [hd] at h
  | some d =>
      rw [hd] at h
      exact categoricalTargets_no_missing h

/-- Non-key positional column list has the same length as the key-erased
    column-name list. -/

private theorem range_filter_ne_length_eq_eraseIdx {α : Type _}
    (l : List α) (i : ℕ) :
    ((List.range l.length).filter (fun j => j ≠ i)).length
      = (l.eraseIdx i).length := by
  have hpred : (fun j => decide (j ≠ i)) = (fun j : ℕ => j != i) := by
    funext j
    by_cases h : j = i
    · subst h; simp
    · simp [h]
  rw [show ((List.range l.length).filter (fun j => j ≠ i))
      = ((List.range l.length).filter (fun j : ℕ => j != i)) from by rw [hpred]]
  rw [← List.Nodup.erase_eq_filter (List.nodup_range) i,
    List.length_erase, List.length_eraseIdx]
  simp [List.mem_range]

theorem RawDataFrame.groupbySizeByCol_eq (i : ℕ) (targets : List RawValue)
    (df : RawDataFrame)
    (hTargets : ∀ t ∈ targets, t ≠ RawValue.missing) :
    df.groupbySizeByCol i targets =
      { values := .int64 (targets.map (fun t =>
          Int64.ofNat (df.filterByValue i t).rows.length))
        index := targets.map RawValue.toRawIndex
        name := some "size" } := by
  unfold RawDataFrame.groupbySizeByCol RawDataFrame.groupbySizeObserved
  simp only [RawSeries.reindexByRawValues, RawSeries.rename]
  congr 1
  refine congrArg RawSeriesValues.int64 (List.map_congr_left fun t _ => ?_)
  by_cases hsource :
      ((firstOccurrences ((df.rows.filterMap (fun r => r[i]?)).filter
        (fun v => v != RawValue.missing))).map RawValue.toRawIndex).isEmpty = true
  · have hsource' :
        (firstOccurrences ((df.rows.filterMap (fun r => r[i]?)).filter
          (fun v => v != RawValue.missing))).map RawValue.toRawIndex = [] := by
      simpa using hsource
    have hdedup :
        firstOccurrences ((df.rows.filterMap (fun r => r[i]?)).filter
          (fun v => v != RawValue.missing)) = [] :=
      (List.map_eq_nil_iff.mp hsource')
    have hkeys :
        (df.rows.filterMap (fun r => r[i]?)).filter
          (fun v => v != RawValue.missing) = [] :=
      firstOccurrences_eq_nil.mp hdedup
    have htUnfiltered : t ∉ df.rows.filterMap (fun r => r[i]?) := by
      intro ht
      have : t ∈ (df.rows.filterMap (fun r => r[i]?)).filter
          (fun v => v != RawValue.missing) := by
        exact List.mem_filter.mpr ⟨ht, by simp [hTargets t ‹t ∈ targets›]⟩
      simp [hkeys] at this
    have hcnt : (df.rows.filter (RawDataFrame.rowEqValueAt i t)).length = 0 := by
      rw [← filterMap_count_eq_filter_length]
      exact List.count_eq_zero_of_not_mem htUnfiltered
    have hnil : df.rows.filter (RawDataFrame.rowEqValueAt i t) = [] :=
      List.length_eq_zero_iff.mp hcnt
    simp [RawSeries.effectiveIndex, hkeys, hnil, firstOccurrences]
  · simp only [RawSeries.effectiveIndex, hsource]
    refine (RawSeries.valueCountsByTargets_lookup_eq_count
      ((df.rows.filterMap (fun r => r[i]?)).filter
        (fun v => v != RawValue.missing))
      (firstOccurrences ((df.rows.filterMap (fun r => r[i]?)).filter
        (fun v => v != RawValue.missing))) t (by simp)).trans ?_
    rw [filterMap_nonmissing_count_eq_filter_length i t df.rows
      (hTargets t ‹t ∈ targets›)]

theorem RawDataFrame.groupbySumByCol_eq (i : ℕ) (targets : List RawValue)
    (df : RawDataFrame)
    (hTargets : ∀ t ∈ targets, t ≠ RawValue.missing) :
    df.groupbySumByCol i targets =
      { rows := targets.map (fun t =>
          ((List.range df.columns.length).filter (· ≠ i)).map (fun j =>
            RawValue.int64 (RawDataFrame.sumInt64ColAt j
              (df.filterByValue i t).rows)))
        columns := df.columns.eraseIdx i
        index := targets.map RawValue.toRawIndex } := by
  unfold RawDataFrame.groupbySumByCol RawDataFrame.groupbySumObserved
    RawDataFrame.groupbySumObservedModel RawDataFrame.reindexRowsByRawValues
    RawDataFrame.reindexRowsByRawValuesModel
  dsimp [RawDataFrame.groupbySumByCol]
  unfold RawDataFrame.astypeInt64
  rw [List.map_map]
  congr 1
  refine List.map_congr_left fun t _ => ?_
  by_cases hsource :
      ((firstOccurrences ((df.rows.filterMap (fun r => r[i]?)).filter
        (fun v => v != RawValue.missing))).map RawValue.toRawIndex).isEmpty = true
  · have hsource' :
        (firstOccurrences ((df.rows.filterMap (fun r => r[i]?)).filter
          (fun v => v != RawValue.missing))).map RawValue.toRawIndex = [] := by
      simpa using hsource
    have hdedup :
        firstOccurrences ((df.rows.filterMap (fun r => r[i]?)).filter
          (fun v => v != RawValue.missing)) = [] :=
      List.map_eq_nil_iff.mp hsource'
    have hkeys :
        (df.rows.filterMap (fun r => r[i]?)).filter
          (fun v => v != RawValue.missing) = [] :=
      firstOccurrences_eq_nil.mp hdedup
    have htUnfiltered : t ∉ df.rows.filterMap (fun r => r[i]?) := by
      intro ht
      have hm : t ∈ (df.rows.filterMap (fun r => r[i]?)).filter
          (fun v => v != RawValue.missing) :=
        List.mem_filter.mpr ⟨ht, by simp [hTargets t ‹t ∈ targets›]⟩
      simp [hkeys] at hm
    have hnil : df.rows.filter (RawDataFrame.rowEqValueAt i t) = [] := by
      have hcnt : (df.rows.filter (RawDataFrame.rowEqValueAt i t)).length = 0 := by
        rw [← filterMap_count_eq_filter_length]
        exact List.count_eq_zero_of_not_mem htUnfiltered
      exact List.length_eq_zero_iff.mp hcnt
    have hsum0 : ∀ j, RawDataFrame.sumInt64ColAt j ([] : List RawRow) = 0 := by
      intro j
      show Int64.ofInt 0 = 0
      decide
    have hlen : (df.columns.eraseIdx i).length =
        (List.filter (fun x => !decide (x = i))
          (List.range df.columns.length)).length := by
      have hpred : (fun j : ℕ => !decide (j = i)) =
          (fun j : ℕ => decide (j ≠ i)) := by
        funext j
        simp
      rw [hpred]
      exact (range_filter_ne_length_eq_eraseIdx df.columns i).symm
    simp [RawDataFrame.effectiveIndex, RawDataFrame.rangeIndex, hkeys, hnil,
      hsum0, firstOccurrences]
    exact hlen
  · simp only [RawDataFrame.effectiveIndex, hsource]
    show (match ((firstOccurrences ((df.rows.filterMap (fun r => r[i]?)).filter
            (fun v => v != RawValue.missing))).map
            RawValue.toRawIndex).idxOf? t.toRawIndex with
        | some k => ((firstOccurrences ((df.rows.filterMap (fun r => r[i]?)).filter
            (fun v => v != RawValue.missing))).map (fun t =>
              ((List.range df.columns.length).filter (· ≠ i)).map (fun j =>
                RawValue.int64 (RawDataFrame.sumInt64ColAt j
                  (df.filterByValue i t).rows))))[k]?.getD
            ((df.columns.eraseIdx i).map (fun _ => RawValue.int64 0))
        | none => (df.columns.eraseIdx i).map (fun _ => RawValue.int64 0)).map
          RawValue.astypeInt64Cell = _
    refine (congrArg (List.map RawValue.astypeInt64Cell)
      (reindex_lookup_dedup_map
        ((df.rows.filterMap (fun r => r[i]?)).filter
          (fun v => v != RawValue.missing)) t
        (fun t => ((List.range df.columns.length).filter (· ≠ i)).map (fun j =>
          RawValue.int64 (RawDataFrame.sumInt64ColAt j
            (df.filterByValue i t).rows)))
        ((df.columns.eraseIdx i).map (fun _ => RawValue.int64 0)))).trans ?_
    by_cases ht : t ∈ (df.rows.filterMap (fun r => r[i]?)).filter
        (fun v => v != RawValue.missing)
    · rw [if_pos ht]
      simp
    · rw [if_neg ht]
      have htUnfiltered : t ∉ df.rows.filterMap (fun r => r[i]?) := by
        intro htu
        apply ht
        exact List.mem_filter.mpr ⟨htu, by simp [hTargets t ‹t ∈ targets›]⟩
      have hnil : df.rows.filter (RawDataFrame.rowEqValueAt i t) = [] := by
        have hcnt : (df.rows.filter (RawDataFrame.rowEqValueAt i t)).length = 0 := by
          rw [← filterMap_count_eq_filter_length]
          exact List.count_eq_zero_of_not_mem htUnfiltered
        exact List.length_eq_zero_iff.mp hcnt
      have hsum0 : ∀ j, RawDataFrame.sumInt64ColAt j ([] : List RawRow) = 0 := by
        intro j
        show Int64.ofInt 0 = 0
        decide
      simp only [hnil, hsum0, List.map_map]
      calc (df.columns.eraseIdx i).map (fun _ => RawValue.int64 0)
          = List.replicate (df.columns.eraseIdx i).length (RawValue.int64 0) := by
            rw [List.map_const']
        _ = List.replicate ((List.range df.columns.length).filter
              (fun j => j ≠ i)).length (RawValue.int64 0) := by
            rw [range_filter_ne_length_eq_eraseIdx]
        _ = ((List.range df.columns.length).filter (fun j => j ≠ i)).map
              (fun _ => RawValue.int64 0) := by
            rw [List.map_const']

/-! ### `groupBySizeDataFrameRule`: categorical DataFrame column → AggSeries

DataFrame analogue of `valueCountsSeriesRule`. Partitions input by column `i`'s
categorical domain (from the DataFrame's `ProdDomain`) and emits a count
vector per category. Calls the raw primitive
`RawDataFrame.groupbySizeByCol`.

Sensitivity: under one LCS row-edit on `df.rows`, exactly one bin's
count changes by `±1` (the row's `i`-th column value selects which bin),
so `L1 = 1` per step. Composing over `B` LCS row-edits gives `L1 ≤ B`.

The reduction to the `List RawValue` LCS metric uses the row → `row[i]?`
projection composed with `lcsDist_map_le`, then
`catHistInt64_l1_le_lcsDist` over `targets.map some`. -/

/-- Per-row bridge: option equality matches the row equality predicate. -/

private theorem decide_getElem?_eq_some_eq_rowEqValueAt
    (i : ℕ) (target : RawValue) (row : RawRow) :
    decide ((row[i]? : Option RawValue) = some target)
      = RawDataFrame.rowEqValueAt i target row := by
  unfold RawDataFrame.rowEqValueAt
  cases row[i]? with
  | none => simp
  | some v => simp

/-- Per-target bridge: the row filter length equals the `(some target)`
    count over `rows.map (fun row => row[i]?)`. -/

private theorem catCount_some_getElem?_eq_filter_rowEqValueAt_length
    (i : ℕ) (target : RawValue) (rows : List RawRow) :
    catCount (some target) (rows.map (fun row => row[i]?))
      = (rows.filter (RawDataFrame.rowEqValueAt i target)).length := by
  induction rows with
  | nil => simp [catCount]
  | cons row rest ih =>
      have hcell := decide_getElem?_eq_some_eq_rowEqValueAt i target row
      unfold catCount at ih ⊢
      simp only [List.map_cons, List.filter_cons, hcell]
      cases h : RawDataFrame.rowEqValueAt i target row
      · simp ; exact ih
      · simp ; exact ih

/-- Bridge: `groupbySizeByCol`'s Int64 count list equals
    `catHistInt64 (targets.map some) (rows.map (·[i]?))`. -/

private theorem groupbySizeByCol_counts_eq_catHistInt64_some_getElem?
    (i : ℕ) (targets : List RawValue) (df : RawDataFrame)
    (_hTargets : ∀ t ∈ targets, t ≠ RawValue.missing) :
    targets.map (fun t => Int64.ofNat (df.filterByValue i t).rows.length)
      = catHistInt64 (targets.map some)
          (df.rows.map (fun row => row[i]?)) := by
  unfold catHistInt64 catHist
  rw [List.map_map, List.map_map]
  apply List.map_congr_left
  intro t _
  congr 1
  show (df.rows.filter (RawDataFrame.rowEqValueAt i t)).length
       = catCount (some t) (df.rows.map (fun row => row[i]?))
  exact (catCount_some_getElem?_eq_filter_rowEqValueAt_length i t df.rows).symm

/-- `groupBySizeDataFrameRule(df, i)`: column-`i` groupby `.size()` reindexed by the
    column's categorical targets. Row-level DataFrame only; output bound
    inherits `df.bound` on the L1 component. -/

noncomputable def groupBySizeDataFrameRuleSound : RuleSoundness groupBySizeDataFrameImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [groupBySizeDataFrameImpl, RuleImpl]
    split
    · rfl
    · split
      · rfl
      · split
        · split <;> rfl
        · rfl)
  control_sound := by
    intro env env' c ctx
    have hcounter : ∀ env c, (groupBySizeDataFrameImpl env c).2 = c := by
      intro env c
      dsimp only [groupBySizeDataFrameImpl, RuleImpl]
      split
      · rfl
      · split
        · rfl
        · split
          · split <;> rfl
          · rfl
    refine ⟨by rw [hcounter env c, hcounter env' c], ?_⟩
    have hctrl_cs := ctx.control
    obtain ⟨_, hd, hb, _, hu, hmr⟩ := hctrl_cs.lookup .here
    have hi : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    dsimp only [groupBySizeDataFrameImpl, RuleImpl]
    cases hU : (env.lookup .here).unit with
    | user key mf =>
        have hU' : (env'.lookup .here).unit = .user key mf := hu ▸ hU
        simp [ hU', ResultControlRel]
    | row =>
        have hU' : (env'.lookup .here).unit = .row := hu ▸ hU
        simp only [ hU']
        match hM : (env.lookup .here).maxRecords with
        | none =>
            have hM' : (env'.lookup .here).maxRecords = none := hmr ▸ hM
            simp [ hM', ResultControlRel]
        | some N =>
            have hM' : (env'.lookup .here).maxRecords = some N := hmr ▸ hM
            simp only [ hM']
            by_cases hN : N < 2^63
            · simp only [hN, dite_true]
              match hT : (env.lookup .here).domain.categoricalAt
                  (env.lookup (.there .here)) with
              | none =>
                  have hT' : (env'.lookup .here).domain.categoricalAt
                      (env'.lookup (.there .here)) = none := by
                    rw [← hi]; exact hd ▸ hT
                  simp [ hT', ResultControlRel]
              | some t =>
                  have hT' : (env'.lookup .here).domain.categoricalAt
                      (env'.lookup (.there .here)) = some t := by
                    rw [← hi]; exact hd ▸ hT
                  simp only [ hT']
                  show ControlRel .privAggSeries _ _
                  refine ⟨rfl, rfl, ?_, rfl, rfl⟩
                  show (_ : List AggBound) = _
                  rw [hb]
            · simp only [hN, dite_false, ResultControlRel]
  metadata_sound := by
    intro env w c c' hvalid happly
    refine ⟨?_, ?_, trivial⟩
    -- shape: .flat with singleton domain/bound lists.
    · dsimp only [groupBySizeDataFrameImpl, RuleImpl] at happly
      cases hU : (env.lookup .here).unit with
      | user _ _ => rw [hU] at happly; simp at happly
      | row =>
          rw [hU] at happly
          cases hM : (env.lookup .here).maxRecords with
          | none => rw [hM] at happly; simp at happly
          | some N =>
              rw [hM] at happly
              by_cases hN : N < 2^63
              · simp only [hN, dite_true] at happly
                cases hT : (env.lookup .here).domain.categoricalAt
                    (env.lookup (.there .here)) with
                | none => rw [hT] at happly; simp at happly
                | some _ =>
                    rw [hT] at happly
                    simp only [Prod.mk.injEq, Result.ok.injEq] at happly
                    obtain ⟨hw, _⟩ := happly; subst hw
                    exact ⟨rfl, rfl⟩
              · simp only [dite_false, hN] at happly; simp at happly
    -- domain: output domain[0] = .int64 .any, vacuous checkInt64.
    · dsimp only [groupBySizeDataFrameImpl, RuleImpl] at happly
      cases hU : (env.lookup .here).unit with
      | user _ _ => rw [hU] at happly; simp at happly
      | row =>
          rw [hU] at happly
          cases hM : (env.lookup .here).maxRecords with
          | none => rw [hM] at happly; simp at happly
          | some N =>
              rw [hM] at happly
              by_cases hN : N < 2^63
              · simp only [hN, dite_true] at happly
                cases hT : (env.lookup .here).domain.categoricalAt
                    (env.lookup (.there .here)) with
                | none => rw [hT] at happly; simp at happly
                | some _ =>
                    rw [hT] at happly
                    simp only [Prod.mk.injEq, Result.ok.injEq] at happly
                    obtain ⟨hw, _⟩ := happly; subst hw
                    intro _ _; trivial
              · simp only [dite_false, hN] at happly; simp at happly
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    obtain ⟨_, hd, hbeq, _, hu, hmr⟩ := hctrl.lookup .here
    have hi : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    have hSizeEnv : MetadataComponent.SizeValid .privDataFrame (env.lookup .here) :=
      (hinv.valid.metadata .here).size
    have hSizeEnv' : MetadataComponent.SizeValid .privDataFrame (env'.lookup .here) :=
      (hinv.valid'.metadata .here).size
    obtain ⟨hCap, _⟩ := hSizeEnv
    obtain ⟨hCap', _⟩ := hSizeEnv'
    dsimp only [groupBySizeDataFrameImpl, RuleImpl] at happly₁ happly₂
    cases hU : (env.lookup .here).unit with
    | user _ _ => rw [hU] at happly₁; simp at happly₁
    | row =>
        have hU' : (env'.lookup .here).unit = .row := hu ▸ hU
        rw [hU] at happly₁
        rw [hU'] at happly₂
        cases hM : (env.lookup .here).maxRecords with
        | none => rw [hM] at happly₁; simp at happly₁
        | some N =>
            have hM' : (env'.lookup .here).maxRecords = some N := hmr ▸ hM
            rw [hM] at happly₁
            rw [hM'] at happly₂
            by_cases hN : N < 2^63
            · simp only [hN, dite_true] at happly₁ happly₂
              cases hT : (env.lookup .here).domain.categoricalAt
                  (env.lookup (.there .here)) with
              | none => rw [hT] at happly₁; simp at happly₁
              | some targets =>
                  have hT' : (env'.lookup .here).domain.categoricalAt
                      (env'.lookup (.there .here)) = some targets := by
                    rw [← hi]; exact hd ▸ hT
                  rw [hT] at happly₁
                  rw [hT'] at happly₂
                  simp only [Prod.mk.injEq, Result.ok.injEq] at happly₁ happly₂
                  obtain ⟨hw, _⟩ := happly₁; subst hw
                  obtain ⟨hw', _⟩ := happly₂; subst hw'
                  have hnodup : targets.Nodup := ProdDomain.categoricalAt_nodup hT
                  have hnodupSome : (targets.map some).Nodup :=
                    hnodup.map (fun _ _ heq => Option.some.inj heq)
                  -- rows.length < 2^63
                  have hLen : (env.lookup .here).value.rows.length < 2^63 := by
                    change recordsCappedBy (env.lookup .here).maxRecords
                      (env.lookup .here).value.rows at hCap
                    rw [hM] at hCap
                    exact Nat.lt_of_le_of_lt hCap hN
                  have hLen' : (env'.lookup .here).value.rows.length < 2^63 := by
                    change recordsCappedBy (env'.lookup .here).maxRecords
                      (env'.lookup .here).value.rows at hCap'
                    rw [hM'] at hCap'
                    exact Nat.lt_of_le_of_lt hCap' hN
                  -- Map-of-rows length is the same.
                  have hMapLen : ((env.lookup .here).value.rows.map
                      (fun row => row[(env.lookup (.there .here) : ℕ)]?)).length < 2^63 := by
                    rw [List.length_map]; exact hLen
                  have hMapLen' : ((env'.lookup .here).value.rows.map
                      (fun row => row[(env'.lookup (.there .here) : ℕ)]?)).length < 2^63 := by
                    rw [List.length_map]; exact hLen'
                  -- DB-free strict: the context provides DataFrame BoundRel directly.
                  have ⟨_, hdist⟩ : PrivDataFrame.BoundRel
                      (env.lookup .here) (env'.lookup .here) := hinv.bound.boundRel .here
                  -- BoundRel under `.row` matches on env's unit.
                  rw [hU] at hdist
                  refine ⟨rfl, ?_, ?_, ?_⟩
                  · exact PrivAggSeries.ControlRel.domain_eq hctrl_out
                  · exact PrivAggSeries.ControlRel.bound_eq hctrl_out
                  rw [RawDataFrame.groupbySizeByCol_eq _ _ _
                        (categoricalAt_no_missing hT),
                    RawDataFrame.groupbySizeByCol_eq _ _ _
                        (categoricalAt_no_missing hT')]
                  show Metric.l1Int64List.dist
                    (targets.map (fun t => Int64.ofNat
                      ((env.lookup .here).value.filterByValue
                        (env.lookup (.there .here)) t).rows.length))
                    (targets.map (fun t => Int64.ofNat
                      ((env'.lookup .here).value.filterByValue
                        (env'.lookup (.there .here)) t).rows.length))
                    ≤ _
                  rw [show (env'.lookup (.there .here) : ℕ)
                        = env.lookup (.there .here) from hi.symm]
                  rw [groupbySizeByCol_counts_eq_catHistInt64_some_getElem?
                        (env.lookup (.there .here)) targets (env.lookup .here).value
                        (categoricalAt_no_missing hT),
                      groupbySizeByCol_counts_eq_catHistInt64_some_getElem?
                        (env.lookup (.there .here)) targets (env'.lookup .here).value
                        (categoricalAt_no_missing hT')]
                  exact Nat.le_trans
                    (catHistInt64_l1_le_lcsDist (targets.map some) hnodupSome
                      ((env.lookup .here).value.rows.map (fun row =>
                        row[(env.lookup (.there .here) : ℕ)]?))
                      ((env'.lookup .here).value.rows.map (fun row =>
                        row[(env.lookup (.there .here) : ℕ)]?))
                      hMapLen
                      (by rw [List.length_map]; exact hLen'))
                    (Nat.le_trans
                      (lcsDist_map_le _ _ _)
                      hdist)
            · simp only at happly₁
              rw [dif_neg hN] at happly₁
              simp at happly₁
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def perColumnMaxAbsOfCols? (cols : List ℕ) (pd : ProdDomain) :
    Option (List ℕ) :=
  match cols with
  | [] => some []
  | j :: js =>
      match pd[j]? with
      | none => none
      | some d =>
          match d.intMaxAbs?, perColumnMaxAbsOfCols? js pd with
          | some C, some Cs => some (C :: Cs)
          | _, _ => none

private def groupbyPairIndex (p : RawValue × RawValue) : RawIndexValue :=
  .tuple [p.1, p.2]

private theorem groupbyPairIndex_injective : Function.Injective groupbyPairIndex := by
  intro a b h
  cases a with
  | mk a₁ a₂ =>
      cases b with
      | mk b₁ b₂ =>
          cases h
          rfl

private theorem pairCountSeries_effectiveIndex
    (pairs : List (RawValue × RawValue)) :
    let observed := firstOccurrences pairs
    ({ values := .int64 (observed.map (fun p => Int64.ofNat (pairs.count p)))
       index := observed.map groupbyPairIndex
       name := none } : RawSeries).effectiveIndex = observed.map groupbyPairIndex := by
  dsimp only
  cases h : firstOccurrences pairs with
  | nil => simp [RawSeries.effectiveIndex]
  | cons p ps => simp [RawSeries.effectiveIndex]

private theorem pairCountSeries_lookup_eq_count
    (pairs observed : List (RawValue × RawValue)) (p : RawValue × RawValue)
    (hmem : p ∈ observed ↔ p ∈ pairs) :
    (match (observed.map groupbyPairIndex).idxOf? (groupbyPairIndex p) with
     | some k => (observed.map (fun q => Int64.ofNat (pairs.count q)))[k]?.getD 0
     | none => 0) = Int64.ofNat (pairs.count p) := by
  by_cases hp : p ∈ observed
  · have hIdxSome :
        ∃ k, (observed.map groupbyPairIndex).idxOf? (groupbyPairIndex p) = some k := by
      have hpmap : groupbyPairIndex p ∈ observed.map groupbyPairIndex :=
        List.mem_map.mpr ⟨p, hp, rfl⟩
      cases h : (observed.map groupbyPairIndex).idxOf? (groupbyPairIndex p) with
      | none => exact False.elim ((List.idxOf?_eq_none_iff.mp h) hpmap)
      | some k => exact ⟨k, rfl⟩
    rcases hIdxSome with ⟨k, hk⟩
    rw [hk]
    rcases (List.idxOf?_eq_some_iff.mp hk) with ⟨hklt, hgetIndex, _⟩
    have hgetIndex? :
        (observed.map groupbyPairIndex)[k]? = some (groupbyPairIndex p) := by
      rw [List.getElem?_eq_getElem hklt]
      exact congrArg some hgetIndex
    rw [List.getElem?_map] at hgetIndex?
    have hgetObserved? : observed[k]? = some p := by
      cases hg : observed[k]? with
      | none => simp [hg] at hgetIndex?
      | some q =>
          simp [hg] at hgetIndex?
          exact congrArg some (groupbyPairIndex_injective hgetIndex?)
    have hgetCounts :
        (observed.map (fun q => Int64.ofNat (pairs.count q)))[k]? =
          some (Int64.ofNat (pairs.count p)) := by
      rw [List.getElem?_map, hgetObserved?]
      rfl
    simp [hgetCounts]
  · have hpmap_not : groupbyPairIndex p ∉ observed.map groupbyPairIndex := by
      intro hm
      rcases List.mem_map.mp hm with ⟨q, hq, hqeq⟩
      exact hp (groupbyPairIndex_injective hqeq ▸ hq)
    simp [List.idxOf?_eq_none_iff.mpr hpmap_not,
      List.count_eq_zero_of_not_mem (fun h => hp (hmem.mpr h))]

private theorem filteredRowPairs_count_eq_option_count
    (i j : ℕ) (p : RawValue × RawValue) (rows : List RawRow)
    (hp₁ : p.1 ≠ RawValue.missing) (hp₂ : p.2 ≠ RawValue.missing) :
    (((rows.filterMap (RawDataFrame.rowPairAt? i j)).filter
        (fun q => q.1 != RawValue.missing ∧ q.2 != RawValue.missing)).count p)
      = (rows.map (RawDataFrame.rowPairAt? i j)).count (some p) := by
  let nonmissing : RawValue × RawValue → Prop := fun q =>
    q.1 ≠ RawValue.missing ∧ q.2 ≠ RawValue.missing
  have hpKeep : nonmissing p := ⟨hp₁, hp₂⟩
  have hfilterAux : ∀ xs : List (RawValue × RawValue),
      (xs.filter nonmissing).count p = xs.count p := by
    intro xs
    induction xs with
    | nil => rfl
    | cons q qs ih =>
        by_cases hq : q = p
        · subst q
          simp [hpKeep, ih]
        · by_cases hqKeep : nonmissing q
          · simp [hq, hqKeep, ih]
          · simp [hq, hqKeep, ih]
  have hoptionAux : ∀ rows : List RawRow,
      (rows.filterMap (RawDataFrame.rowPairAt? i j)).count p =
        (rows.map (RawDataFrame.rowPairAt? i j)).count (some p) := by
    intro rows
    induction rows with
    | nil => rfl
    | cons row rows ih =>
        cases hrow : RawDataFrame.rowPairAt? i j row with
        | none => simp [hrow, ih]
        | some q =>
            by_cases hqp : q = p
            · subst q
              simp [hrow, ih]
            · simp [hrow, hqp, ih]
  have hpred :
      (fun q : RawValue × RawValue => decide
        ((q.1 != RawValue.missing) = true ∧
          (q.2 != RawValue.missing) = true)) =
      (fun q => decide (nonmissing q)) := by
    funext q
    simp [nonmissing]
  rw [hpred]
  exact (hfilterAux _).trans (hoptionAux rows)

private theorem optionPair_count_eq_catCount
    (p : RawValue × RawValue) (xs : List (Option (RawValue × RawValue))) :
    xs.count (some p) = catCount (some p) xs := by
  unfold catCount
  rw [List.count_eq_length_filter]
  congr with x
  exact Lean.Grind.beq_eq_decide_eq x (some p)

private theorem groupbyPairTarget_components
    {targets₁ targets₂ : List RawValue} {p : RawValue × RawValue}
    (hp : p ∈ RawDataFrame.groupbyPairTargets targets₁ targets₂) :
    p.1 ∈ targets₁ ∧ p.2 ∈ targets₂ := by
  rcases List.mem_flatMap.mp hp with ⟨a, ha, hp⟩
  rcases List.mem_map.mp hp with ⟨b, hb, rfl⟩
  exact ⟨ha, hb⟩

private theorem RawDataFrame.groupbySizeByCols2Terminal_effectiveIndex
    (i j : ℕ) (df : RawDataFrame) :
    (df.groupbySizeByCols2Terminal i j).effectiveIndex =
      (firstOccurrences ((df.rows.filterMap (RawDataFrame.rowPairAt? i j)).filter
        (fun p => p.1 != RawValue.missing ∧ p.2 != RawValue.missing))).map
          groupbyPairIndex := by
  unfold RawDataFrame.groupbySizeByCols2Terminal
    RawDataFrame.groupbySizeByCols2TerminalModel
  simpa [groupbyPairIndex] using pairCountSeries_effectiveIndex
    ((df.rows.filterMap (RawDataFrame.rowPairAt? i j)).filter
      (fun p => p.1 != RawValue.missing ∧ p.2 != RawValue.missing))

private theorem RawDataFrame.groupbySizeByCols2_values_eq_catHistInt64
    (i j : ℕ) (targets₁ targets₂ : List RawValue) (df : RawDataFrame)
    (hTargets₁ : ∀ t ∈ targets₁, t ≠ RawValue.missing)
    (hTargets₂ : ∀ t ∈ targets₂, t ≠ RawValue.missing) :
    (df.groupbySizeByCols2 i j targets₁ targets₂).values =
      .int64 (catHistInt64
        ((RawDataFrame.groupbyPairTargets targets₁ targets₂).map some)
        (df.rows.map (RawDataFrame.rowPairAt? i j))) := by
  unfold RawDataFrame.groupbySizeByCols2
  simp only [RawSeries.rename, RawSeries.reindexByRawIndex,
    RawSeries.reindexByRawIndexModel]
  have hvalues : (df.groupbySizeByCols2Terminal i j).values =
      .int64 ((firstOccurrences
        ((df.rows.filterMap (RawDataFrame.rowPairAt? i j)).filter
          (fun p => p.1 != RawValue.missing ∧ p.2 != RawValue.missing))).map
            (fun p => Int64.ofNat
              (((df.rows.filterMap (RawDataFrame.rowPairAt? i j)).filter
                (fun q => q.1 != RawValue.missing ∧ q.2 != RawValue.missing)).count p))) := rfl
  simp only [hvalues]
  rw [RawDataFrame.groupbySizeByCols2Terminal_effectiveIndex]
  congr 1
  unfold RawIndex.multiIndexFromProduct catHistInt64 catHist
  change List.map _
      ((RawDataFrame.groupbyPairTargets targets₁ targets₂).map groupbyPairIndex) = _
  simp only [List.map_map]
  refine List.map_congr_left fun p hp => ?_
  simp only [Function.comp_apply]
  calc
    _ = Int64.ofNat
        ((((df.rows.filterMap (RawDataFrame.rowPairAt? i j)).filter
          (fun q => q.1 != RawValue.missing ∧ q.2 != RawValue.missing)).count p)) :=
      pairCountSeries_lookup_eq_count
        ((df.rows.filterMap (RawDataFrame.rowPairAt? i j)).filter
          (fun q => q.1 != RawValue.missing ∧ q.2 != RawValue.missing))
        (firstOccurrences
          ((df.rows.filterMap (RawDataFrame.rowPairAt? i j)).filter
            (fun q => q.1 != RawValue.missing ∧ q.2 != RawValue.missing))) p (by simp)
    _ = Int64.ofNat
        ((df.rows.map (RawDataFrame.rowPairAt? i j)).count (some p)) := by
      rw [filteredRowPairs_count_eq_option_count i j p df.rows
        (hTargets₁ p.1 (groupbyPairTarget_components hp).1)
        (hTargets₂ p.2 (groupbyPairTarget_components hp).2)]
    _ = Int64.ofNat
        (catCount (some p) (df.rows.map (RawDataFrame.rowPairAt? i j))) := by
      exact congrArg Int64.ofNat
        (optionPair_count_eq_catCount p
          (df.rows.map (RawDataFrame.rowPairAt? i j)))

private theorem RawDataFrame.groupbySizeByCols2_toInt64List_eq_catHistInt64
    (i j : ℕ) (targets₁ targets₂ : List RawValue) (df : RawDataFrame)
    (hTargets₁ : ∀ t ∈ targets₁, t ≠ RawValue.missing)
    (hTargets₂ : ∀ t ∈ targets₂, t ≠ RawValue.missing) :
    (df.groupbySizeByCols2 i j targets₁ targets₂).toInt64List =
      catHistInt64 ((RawDataFrame.groupbyPairTargets targets₁ targets₂).map some)
        (df.rows.map (RawDataFrame.rowPairAt? i j)) := by
  have hvalues := congrArg RawSeriesValues.toInt64List
    (RawDataFrame.groupbySizeByCols2_values_eq_catHistInt64
      i j targets₁ targets₂ df hTargets₁ hTargets₂)
  simpa [RawSeries.toInt64List] using hvalues

private theorem groupbyPairTargets_nodup {targets₁ targets₂ : List RawValue}
    (h₁ : targets₁.Nodup) (h₂ : targets₂.Nodup) :
    (RawDataFrame.groupbyPairTargets targets₁ targets₂).Nodup := by
  unfold RawDataFrame.groupbyPairTargets
  rw [List.nodup_flatMap]
  constructor
  · intro a _hmem
    exact h₂.map (fun _ _ h => congrArg Prod.snd h)
  · exact h₁.imp (by
      intro a₁ a₂ hne
      rw [Function.onFun]
      simp only [List.disjoint_left]
      intro p hp₁ hp₂
      simp only [List.mem_map] at hp₁ hp₂
      obtain ⟨b₁, _hb₁, hp₁eq⟩ := hp₁
      obtain ⟨b₂, _hb₂, hp₂eq⟩ := hp₂
      cases hp₁eq
      injection hp₂eq with haeq _
      exact hne haeq.symm)

/-! ### `groupBySizeTwoColumnsDataFrameRule`: two categorical DataFrame columns → AggSeries

Drive-heatmap scoped `df.groupby([lat_bin, lon_bin]).size()`. The output
is a flat count vector indexed by the public categorical target product.
The Python raw primitive materializes a pandas `MultiIndex`; the privacy
bound is the same `L1` histogram bound as single-key `groupBySizeDataFrameRule`. -/

noncomputable def groupBySizeTwoColumnsDataFrameRuleSound : RuleSoundness groupBySizeTwoColumnsDataFrameImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [groupBySizeTwoColumnsDataFrameImpl, RuleImpl]
    split
    · rfl
    · split
      · rfl
      · split
        · split <;> rfl
        · rfl)
  control_sound := by
    intro env env' c ctx
    have hcounter : ∀ env c, (groupBySizeTwoColumnsDataFrameImpl env c).2 = c := by
      intro env c
      dsimp only [groupBySizeTwoColumnsDataFrameImpl, RuleImpl]
      split
      · rfl
      · split
        · rfl
        · split
          · split <;> rfl
          · rfl
    refine ⟨by rw [hcounter env c, hcounter env' c], ?_⟩
    have hctrl_cs := ctx.control
    obtain ⟨_, hd, hb, _, hu, hmr⟩ := hctrl_cs.lookup .here
    have hi : (env.lookup (.there .here) : ℕ) =
        env'.lookup (.there .here) := hctrl_cs.lookup (.there .here)
    have hj : (env.lookup (.there (.there .here)) : ℕ) =
        env'.lookup (.there (.there .here)) :=
      hctrl_cs.lookup (.there (.there .here))
    dsimp only [groupBySizeTwoColumnsDataFrameImpl, RuleImpl]
    cases hU : (env.lookup .here).unit with
    | user key mf =>
        have hU' : (env'.lookup .here).unit = .user key mf := hu ▸ hU
        simp [ hU', ResultControlRel]
    | row =>
        have hU' : (env'.lookup .here).unit = .row := hu ▸ hU
        simp only [ hU']
        match hM : (env.lookup .here).maxRecords with
        | none =>
            have hM' : (env'.lookup .here).maxRecords = none := hmr ▸ hM
            simp [ hM', ResultControlRel]
        | some N =>
            have hM' : (env'.lookup .here).maxRecords = some N := hmr ▸ hM
            simp only [ hM']
            by_cases hN : N < 2^63
            · simp only [hN, dite_true]
              cases hT₁ : (env.lookup .here).domain.categoricalAt
                  (env.lookup (.there .here)) with
              | none =>
                  have hT₁' : (env'.lookup .here).domain.categoricalAt
                      (env'.lookup (.there .here)) = none := by
                    rw [← hi]; exact hd ▸ hT₁
                  simp [ hT₁', ResultControlRel]
              | some targets₁ =>
                  have hT₁' : (env'.lookup .here).domain.categoricalAt
                      (env'.lookup (.there .here)) = some targets₁ := by
                    rw [← hi]; exact hd ▸ hT₁
                  cases hT₂ : (env.lookup .here).domain.categoricalAt
                      (env.lookup (.there (.there .here))) with
                  | none =>
                      have hT₂' : (env'.lookup .here).domain.categoricalAt
                          (env'.lookup (.there (.there .here))) = none := by
                        rw [← hj]; exact hd ▸ hT₂
                      simp [ hT₁',  hT₂', ResultControlRel]
                  | some targets₂ =>
                      have hT₂' : (env'.lookup .here).domain.categoricalAt
                          (env'.lookup (.there (.there .here))) = some targets₂ := by
                        rw [← hj]; exact hd ▸ hT₂
                      simp only [ hT₁',  hT₂']
                      show ControlRel .privAggSeries _ _
                      refine ⟨rfl, rfl, ?_, rfl, rfl⟩
                      show (_ : List AggBound) = _
                      rw [hb]
            · simp only [hN, dite_false, ResultControlRel]
  metadata_sound := by
    intro env w c c' hvalid happly
    refine ⟨?_, ?_, trivial⟩
    · dsimp only [groupBySizeTwoColumnsDataFrameImpl, RuleImpl] at happly
      cases hU : (env.lookup .here).unit with
      | user _ _ => rw [hU] at happly; simp at happly
      | row =>
          rw [hU] at happly
          cases hM : (env.lookup .here).maxRecords with
          | none => rw [hM] at happly; simp at happly
          | some N =>
              rw [hM] at happly
              by_cases hN : N < 2^63
              · simp only [hN, dite_true] at happly
                cases hT₁ : (env.lookup .here).domain.categoricalAt
                    (env.lookup (.there .here)) with
                | none => rw [hT₁] at happly; simp at happly
                | some _ =>
                    rw [hT₁] at happly
                    cases hT₂ : (env.lookup .here).domain.categoricalAt
                        (env.lookup (.there (.there .here))) with
                    | none => rw [hT₂] at happly; simp at happly
                    | some _ =>
                        rw [hT₂] at happly
                        simp only [Prod.mk.injEq, Result.ok.injEq] at happly
                        obtain ⟨hw, _⟩ := happly; subst hw
                        exact ⟨rfl, rfl⟩
              · simp only [dite_false, hN] at happly; simp at happly
    · dsimp only [groupBySizeTwoColumnsDataFrameImpl, RuleImpl] at happly
      cases hU : (env.lookup .here).unit with
      | user _ _ => rw [hU] at happly; simp at happly
      | row =>
          rw [hU] at happly
          cases hM : (env.lookup .here).maxRecords with
          | none => rw [hM] at happly; simp at happly
          | some N =>
              rw [hM] at happly
              by_cases hN : N < 2^63
              · simp only [hN, dite_true] at happly
                cases hT₁ : (env.lookup .here).domain.categoricalAt
                    (env.lookup (.there .here)) with
                | none => rw [hT₁] at happly; simp at happly
                | some targets₁ =>
                    rw [hT₁] at happly
                    cases hT₂ : (env.lookup .here).domain.categoricalAt
                        (env.lookup (.there (.there .here))) with
                    | none => rw [hT₂] at happly; simp at happly
                    | some targets₂ =>
                        rw [hT₂] at happly
                        simp only [Prod.mk.injEq, Result.ok.injEq] at happly
                        obtain ⟨hw, _⟩ := happly; subst hw
                        intro x hx
                        have hxCat : x ∈ catHistInt64
                            ((RawDataFrame.groupbyPairTargets targets₁ targets₂).map some)
                            ((env.lookup .here).value.rows.map
                              (RawDataFrame.rowPairAt?
                                (env.lookup (.there .here))
                                (env.lookup (.there (.there .here))))) := by
                          rw [← RawDataFrame.groupbySizeByCols2_toInt64List_eq_catHistInt64
                            (env.lookup (.there .here))
                            (env.lookup (.there (.there .here))) targets₁ targets₂
                            (env.lookup .here).value
                            (categoricalAt_no_missing hT₁)
                            (categoricalAt_no_missing hT₂)]
                          exact hx
                        have hSize : MetadataComponent.SizeValid .privDataFrame
                            (env.lookup .here) := (hvalid.metadata .here).size
                        obtain ⟨hCap, _⟩ := hSize
                        have hLen : ((env.lookup .here).value.rows.map
                            (RawDataFrame.rowPairAt?
                              (env.lookup (.there .here))
                              (env.lookup (.there (.there .here))))).length ≤ N := by
                          rw [List.length_map]
                          change recordsCappedBy (env.lookup .here).maxRecords
                            (env.lookup .here).value.rows at hCap
                          rw [hM] at hCap
                          exact hCap
                        exact catHistInt64_mem_countValueDomain
                          (List.map some (RawDataFrame.groupbyPairTargets _ _))
                          ((env.lookup .here).value.rows.map
                            (RawDataFrame.rowPairAt?
                              (env.lookup (.there .here))
                              (env.lookup (.there (.there .here)))))
                          hLen
                          hN hxCat
              · simp only [dite_false, hN] at happly; simp at happly
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    obtain ⟨_, hd, hbeq, _, hu, hmr⟩ := hctrl.lookup .here
    have hi : (env.lookup (.there .here) : ℕ) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have hj : (env.lookup (.there (.there .here)) : ℕ) =
        env'.lookup (.there (.there .here)) :=
      hctrl.lookup (.there (.there .here))
    have hSizeEnv : MetadataComponent.SizeValid .privDataFrame
        (env.lookup .here) := (hinv.valid.metadata .here).size
    have hSizeEnv' : MetadataComponent.SizeValid .privDataFrame
        (env'.lookup .here) := (hinv.valid'.metadata .here).size
    obtain ⟨hCap, _⟩ := hSizeEnv
    obtain ⟨hCap', _⟩ := hSizeEnv'
    dsimp only [groupBySizeTwoColumnsDataFrameImpl, RuleImpl] at happly₁ happly₂
    cases hU : (env.lookup .here).unit with
    | user _ _ => rw [hU] at happly₁; simp at happly₁
    | row =>
        have hU' : (env'.lookup .here).unit = .row := hu ▸ hU
        rw [hU] at happly₁
        rw [hU'] at happly₂
        cases hM : (env.lookup .here).maxRecords with
        | none => rw [hM] at happly₁; simp at happly₁
        | some N =>
            have hM' : (env'.lookup .here).maxRecords = some N := hmr ▸ hM
            rw [hM] at happly₁
            rw [hM'] at happly₂
            by_cases hN : N < 2^63
            · simp only [hN, dite_true] at happly₁ happly₂
              cases hT₁ : (env.lookup .here).domain.categoricalAt
                  (env.lookup (.there .here)) with
              | none => rw [hT₁] at happly₁; simp at happly₁
              | some targets₁ =>
                  have hT₁' : (env'.lookup .here).domain.categoricalAt
                      (env'.lookup (.there .here)) = some targets₁ := by
                    rw [← hi]; exact hd ▸ hT₁
                  rw [hT₁] at happly₁
                  rw [hT₁'] at happly₂
                  cases hT₂ : (env.lookup .here).domain.categoricalAt
                      (env.lookup (.there (.there .here))) with
                  | none => rw [hT₂] at happly₁; simp at happly₁
                  | some targets₂ =>
                      have hT₂' : (env'.lookup .here).domain.categoricalAt
                          (env'.lookup (.there (.there .here))) = some targets₂ := by
                        rw [← hj]; exact hd ▸ hT₂
                      rw [hT₂] at happly₁
                      rw [hT₂'] at happly₂
                      simp only [Prod.mk.injEq, Result.ok.injEq] at happly₁ happly₂
                      obtain ⟨hw, _⟩ := happly₁; subst hw
                      obtain ⟨hw', _⟩ := happly₂; subst hw'
                      have hnodup₁ : targets₁.Nodup := ProdDomain.categoricalAt_nodup hT₁
                      have hnodup₂ : targets₂.Nodup := ProdDomain.categoricalAt_nodup hT₂
                      have htargetsNodup :
                          (RawDataFrame.groupbyPairTargets targets₁ targets₂).Nodup :=
                        groupbyPairTargets_nodup hnodup₁ hnodup₂
                      have htargetsSomeNodup :
                          ((RawDataFrame.groupbyPairTargets targets₁ targets₂).map some).Nodup :=
                        htargetsNodup.map (fun _ _ heq => Option.some.inj heq)
                      have hLen : (env.lookup .here).value.rows.length < 2^63 := by
                        change recordsCappedBy (env.lookup .here).maxRecords
                          (env.lookup .here).value.rows at hCap
                        rw [hM] at hCap
                        exact Nat.lt_of_le_of_lt hCap hN
                      have hLen' : (env'.lookup .here).value.rows.length < 2^63 := by
                        change recordsCappedBy (env'.lookup .here).maxRecords
                          (env'.lookup .here).value.rows at hCap'
                        rw [hM'] at hCap'
                        exact Nat.lt_of_le_of_lt hCap' hN
                      have hMapLen :
                          ((env.lookup .here).value.rows.map
                            (RawDataFrame.rowPairAt?
                              (env.lookup (.there .here))
                              (env.lookup (.there (.there .here))))).length < 2^63 := by
                        rw [List.length_map]; exact hLen
                      have hMapLen' :
                          ((env'.lookup .here).value.rows.map
                            (RawDataFrame.rowPairAt?
                              (env.lookup (.there .here))
                              (env.lookup (.there (.there .here))))).length < 2^63 := by
                        rw [List.length_map]; exact hLen'
                      have ⟨_, hdist⟩ : PrivDataFrame.BoundRel
                          (env.lookup .here) (env'.lookup .here) := hinv.bound.boundRel .here
                      rw [hU] at hdist
                      refine ⟨rfl, ?_, ?_, ?_⟩
                      · exact PrivAggSeries.ControlRel.domain_eq hctrl_out
                      · exact PrivAggSeries.ControlRel.bound_eq hctrl_out
                      rw [RawDataFrame.groupbySizeByCols2_values_eq_catHistInt64
                            (env.lookup (.there .here))
                            (env.lookup (.there (.there .here))) targets₁ targets₂
                            (env.lookup .here).value
                            (categoricalAt_no_missing hT₁)
                            (categoricalAt_no_missing hT₂),
                          RawDataFrame.groupbySizeByCols2_values_eq_catHistInt64
                            (env'.lookup (.there .here))
                            (env'.lookup (.there (.there .here))) targets₁ targets₂
                            (env'.lookup .here).value
                            (categoricalAt_no_missing hT₁')
                            (categoricalAt_no_missing hT₂')]
                      show Metric.l1Int64List.dist
                        (catHistInt64
                          ((RawDataFrame.groupbyPairTargets targets₁ targets₂).map some)
                          ((env.lookup .here).value.rows.map
                            (RawDataFrame.rowPairAt?
                              (env.lookup (.there .here))
                              (env.lookup (.there (.there .here))))))
                        (catHistInt64
                          ((RawDataFrame.groupbyPairTargets targets₁ targets₂).map some)
                          ((env'.lookup .here).value.rows.map
                            (RawDataFrame.rowPairAt?
                              (env'.lookup (.there .here))
                              (env'.lookup (.there (.there .here))))))
                        ≤ _
                      rw [show (env'.lookup (.there .here) : ℕ)
                            = env.lookup (.there .here) from hi.symm]
                      rw [show (env'.lookup (.there (.there .here)) : ℕ)
                            = env.lookup (.there (.there .here)) from hj.symm]
                      exact Nat.le_trans
                        (catHistInt64_l1_le_lcsDist
                          ((RawDataFrame.groupbyPairTargets targets₁ targets₂).map some)
                          htargetsSomeNodup
                          ((env.lookup .here).value.rows.map
                            (RawDataFrame.rowPairAt?
                              (env.lookup (.there .here))
                              (env.lookup (.there (.there .here)))))
                          ((env'.lookup .here).value.rows.map
                            (RawDataFrame.rowPairAt?
                              (env.lookup (.there .here))
                              (env.lookup (.there (.there .here)))))
                          hMapLen hMapLen')
                        (Nat.le_trans
                          (lcsDist_map_le _ _ _)
                          hdist)
            · simp only at happly₁
              rw [dif_neg hN] at happly₁
              simp at happly₁
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

theorem filterByValue_rows_eq_filter_getElem?_eq_some
    (keyCol : ℕ) (t : RawValue) (df : RawDataFrame) :
    (df.filterByValue keyCol t).rows =
      df.rows.filter (fun row => decide (row[keyCol]? = some t)) := by
  show (df.rows.filter (RawDataFrame.rowEqValueAt keyCol t))
       = df.rows.filter (fun row => decide (row[keyCol]? = some t))
  apply List.filter_congr
  intro row _
  rw [decide_getElem?_eq_some_eq_rowEqValueAt]

theorem filterByValue_cellInt_sum_eq_keyedSumPerTarget
    (keyCol : ℕ) (t : RawValue) (df : RawDataFrame) (origJ : ℕ) :
    (((df.filterByValue keyCol t).rows.map (RawRow.cellInt origJ))).sum =
      keyedSumPerTarget t (fun row : RawRow => row[keyCol]?)
        (RawRow.cellInt origJ) df.rows := by
  rw [filterByValue_rows_eq_filter_getElem?_eq_some]
  rfl

theorem groupbySumByCol_colInt64Cells_eq_sumInt64ColAt
    (keyCol : ℕ) (targets : List RawValue) (df : RawDataFrame)
    (j origJ : ℕ)
    (hget : ((List.range df.columns.length).filter (· ≠ keyCol))[j]? = some origJ)
    (hTargets : ∀ t ∈ targets, t ≠ RawValue.missing) :
    RawDataFrame.colInt64Cells (df.groupbySumByCol keyCol targets) j =
      targets.map (fun t => RawDataFrame.sumInt64ColAt origJ
        (df.filterByValue keyCol t).rows) := by
  rw [RawDataFrame.groupbySumByCol_eq _ _ _ hTargets]
  unfold RawDataFrame.colInt64Cells
  simp only [List.map_map]
  apply List.map_congr_left
  intro t _
  show (match (((List.range df.columns.length).filter (· ≠ keyCol)).map
              (fun j' => RawValue.int64 (RawDataFrame.sumInt64ColAt j'
                  (df.filterByValue keyCol t).rows)))[j]? with
        | some (RawValue.int64 x) => x
        | _ => 0)
       = RawDataFrame.sumInt64ColAt origJ (df.filterByValue keyCol t).rows
  rw [List.getElem?_map, hget]
  rfl

theorem groupbySumByCol_colInt64Cells_toInt_eq_keyedSumInt
    (keyCol : ℕ) (targets : List RawValue) (df : RawDataFrame)
    (j origJ : ℕ)
    (hget : ((List.range df.columns.length).filter (· ≠ keyCol))[j]? = some origJ)
    (hTargets : ∀ t ∈ targets, t ≠ RawValue.missing)
    (hfit : ∀ t ∈ targets, ((((df.filterByValue keyCol t).rows.map
              (RawRow.cellInt origJ))).sum).natAbs
              ≤ Int64.maxValue.toInt.natAbs) :
    (RawDataFrame.colInt64Cells (df.groupbySumByCol keyCol targets) j).map Int64.toInt =
      keyedSumInt targets (fun row : RawRow => row[keyCol]?)
        (RawRow.cellInt origJ) df.rows := by
  rw [groupbySumByCol_colInt64Cells_eq_sumInt64ColAt keyCol targets df j origJ hget
    hTargets]
  rw [List.map_map]
  unfold keyedSumInt
  apply List.map_congr_left
  intro t ht
  show (RawDataFrame.sumInt64ColAt origJ (df.filterByValue keyCol t).rows).toInt =
    keyedSumPerTarget t (fun row : RawRow => row[keyCol]?)
      (RawRow.cellInt origJ) df.rows
  rw [sumInt64ColAt_toInt_of_in_range origJ _ (hfit t ht)]
  exact filterByValue_cellInt_sum_eq_keyedSumPerTarget keyCol t df origJ

theorem groupbySumByCol_colInt64Cells_l1_le_mul
    (keyCol : ℕ) (targets : List RawValue) (hnodup : targets.Nodup)
    (df df' : RawDataFrame)
    (j origJ : ℕ)
    (hget : ((List.range df.columns.length).filter (· ≠ keyCol))[j]? = some origJ)
    (hget' : ((List.range df'.columns.length).filter (· ≠ keyCol))[j]? = some origJ)
    (hTargets : ∀ t ∈ targets, t ≠ RawValue.missing)
    (maxAbs : ℕ)
    (hmax_df  : ∀ row ∈ df.rows,  (RawRow.cellInt origJ row).natAbs ≤ maxAbs)
    (hmax_df' : ∀ row ∈ df'.rows, (RawRow.cellInt origJ row).natAbs ≤ maxAbs)
    (hfit_df  : ∀ t ∈ targets, ((((df.filterByValue keyCol t).rows.map
                (RawRow.cellInt origJ))).sum).natAbs ≤ Int64.maxValue.toInt.natAbs)
    (hfit_df' : ∀ t ∈ targets, ((((df'.filterByValue keyCol t).rows.map
                (RawRow.cellInt origJ))).sum).natAbs ≤ Int64.maxValue.toInt.natAbs) :
    Metric.l1Int64List.dist
      (RawDataFrame.colInt64Cells (df.groupbySumByCol keyCol targets) j)
      (RawDataFrame.colInt64Cells (df'.groupbySumByCol keyCol targets) j)
    ≤ Metric.lcs.dist df.rows df'.rows * maxAbs := by
  have hto_df :
      (RawDataFrame.colInt64Cells (df.groupbySumByCol keyCol targets) j).map Int64.toInt =
        keyedSumInt targets (fun row : RawRow => row[keyCol]?)
          (RawRow.cellInt origJ) df.rows :=
    groupbySumByCol_colInt64Cells_toInt_eq_keyedSumInt
      keyCol targets df j origJ hget hTargets hfit_df
  have hto_df' :
      (RawDataFrame.colInt64Cells (df'.groupbySumByCol keyCol targets) j).map Int64.toInt =
        keyedSumInt targets (fun row : RawRow => row[keyCol]?)
          (RawRow.cellInt origJ) df'.rows :=
    groupbySumByCol_colInt64Cells_toInt_eq_keyedSumInt
      keyCol targets df' j origJ hget' hTargets hfit_df'
  show Metric.l1IntList.dist
      ((RawDataFrame.colInt64Cells (df.groupbySumByCol keyCol targets) j).map Int64.toInt)
      ((RawDataFrame.colInt64Cells (df'.groupbySumByCol keyCol targets) j).map Int64.toInt)
    ≤ Metric.lcs.dist df.rows df'.rows * maxAbs
  rw [hto_df, hto_df']
  exact keyedSumInt_l1_le_mul_lcsDist hnodup _ _ maxAbs _ _ hmax_df hmax_df'

/-! ### `groupBySumDataFrameRule`: categorical key column → AggDataFrame sums -/

private theorem perColumnMaxAbsOfCols?_eq_mapM (cols : List ℕ)
    (pd : ProdDomain) :
    perColumnMaxAbsOfCols? cols pd
      = cols.mapM (fun j => (pd[j]?).bind ValueDomain.intMaxAbs?) := by
  induction cols with
  | nil => rfl
  | cons j js ih =>
      rw [List.mapM_cons, ← ih, perColumnMaxAbsOfCols?]
      cases hj : pd[j]? with
      | none => rfl
      | some d =>
          cases hC : d.intMaxAbs? with
          | none => simp [hC]
          | some C =>
              cases hrest : perColumnMaxAbsOfCols? js pd with
              | none => simp [hC]
              | some Cs => simp [hC]

/-- Collect the bounded-int `maxAbs` certificate for every non-key column.

    Defined in the `List.mapM (m := Option)` form so the extractor
    derives the Python directly from this body (a `_list_mapm_option`
    comprehension over `range(len(pd))` filtered by `j != i`, with the
    `intMaxAbs?` ternary chain auto-unfolded per cell) — no hand-written
    Python template to keep in sync. The recursive proof-side form is
    `perColumnMaxAbsOfCols?`; the two agree by
    `perColumnMaxAbsOfCols?_eq_mapM`. -/
private theorem perColumnMaxAbs?_eq_ofCols (i : ℕ) (pd : ProdDomain) :
    perColumnMaxAbs? i pd
      = perColumnMaxAbsOfCols? (nonKeyColumns i pd.length) pd :=
  (perColumnMaxAbsOfCols?_eq_mapM _ _).symm

/-- Collect bounded-int `maxAbs` certificates for every DataFrame column. -/
private theorem maxAbsFits_forall {N : ℕ} {Cs : List ℕ}
    (h : maxAbsFits N Cs = true) :
    ∀ C ∈ Cs, N * C ≤ Int64.maxValue.toInt.natAbs := by
  unfold maxAbsFits at h
  rw [List.all_eq_true] at h
  intro C hmem
  exact of_decide_eq_true (h C hmem)

private theorem perColumnMaxAbsOfCols?_length
    {cols : List ℕ} {pd : ProdDomain} {Cs : List ℕ}
    (h : perColumnMaxAbsOfCols? cols pd = some Cs) :
    Cs.length = cols.length := by
  induction cols generalizing Cs with
  | nil =>
      simp [perColumnMaxAbsOfCols?] at h
      subst Cs
      rfl
  | cons j js ih =>
      simp [perColumnMaxAbsOfCols?] at h
      cases hj : pd[j]? with
      | none => simp [hj] at h
      | some d =>
          cases hC : d.intMaxAbs? with
          | none => simp [hj, hC] at h
          | some C =>
              cases hrest : perColumnMaxAbsOfCols? js pd with
              | none => simp [hj, hC, hrest] at h
              | some Cs' =>
                  simp [hj, hC, hrest] at h
                  subst Cs
                  simp [ih hrest]

private theorem perColumnMaxAbs?_length
    {i : ℕ} {pd : ProdDomain} {Cs : List ℕ}
    (h : perColumnMaxAbs? i pd = some Cs) :
    Cs.length = (nonKeyColumns i pd.length).length :=
  perColumnMaxAbsOfCols?_length (perColumnMaxAbs?_eq_ofCols i pd ▸ h)

private theorem perColumnMaxAbsAll?_length
    {pd : ProdDomain} {Cs : List ℕ}
    (h : perColumnMaxAbsAll? pd = some Cs) :
    Cs.length = pd.length := by
  have h' : perColumnMaxAbsOfCols? (List.range pd.length) pd = some Cs := by
    simpa [perColumnMaxAbsAll?, perColumnMaxAbsOfCols?_eq_mapM]
      using h
  simpa using perColumnMaxAbsOfCols?_length h'

private theorem perColumnMaxAbsOfCols?_get
    {cols : List ℕ} {pd : ProdDomain} {Cs : List ℕ}
    (h : perColumnMaxAbsOfCols? cols pd = some Cs)
    {j origJ C : ℕ}
    (hcol : cols[j]? = some origJ)
    (hC : Cs[j]? = some C) :
    (pd[origJ]?).bind ValueDomain.intMaxAbs? = some C := by
  induction cols generalizing Cs j with
  | nil =>
      simp at hcol
  | cons col cols ih =>
      simp [perColumnMaxAbsOfCols?] at h
      cases hpd : pd[col]? with
      | none => simp [hpd] at h
      | some d =>
          cases hmax : d.intMaxAbs? with
          | none => simp [hpd, hmax] at h
          | some C₀ =>
              cases hrest : perColumnMaxAbsOfCols? cols pd with
              | none => simp [hpd, hmax, hrest] at h
              | some Cs' =>
                  simp [hpd, hmax, hrest] at h
                  subst Cs
                  cases j with
                  | zero =>
                      simp at hcol hC
                      subst origJ
                      subst C
                      simp [hpd, hmax]
                  | succ j =>
                      simp at hcol hC
                      exact ih hrest hcol hC

private theorem perColumnMaxAbsAll?_get
    {pd : ProdDomain} {Cs : List ℕ}
    (h : perColumnMaxAbsAll? pd = some Cs)
    {j C : ℕ}
    (hj : j < pd.length)
    (hC : Cs[j]? = some C) :
    (pd[j]?).bind ValueDomain.intMaxAbs? = some C := by
  have h' : perColumnMaxAbsOfCols? (List.range pd.length) pd = some Cs := by
    simpa [perColumnMaxAbsAll?, perColumnMaxAbsOfCols?_eq_mapM]
      using h
  have hjRange : j < (List.range pd.length).length := by
    simpa using hj
  exact perColumnMaxAbsOfCols?_get (h := h')
    (by simpa using List.getElem?_eq_getElem (l := List.range pd.length) hjRange)
    hC

theorem sumInt64Series_toInt64List_eq
    (df : RawDataFrame) :
    df.sumInt64Series.toInt64List =
      List.ofFn (fun j : Fin df.columns.length =>
        RawDataFrame.sumInt64ColAt j.val df.rows) := by
  rfl

theorem sumInt64ColAt_singleton_l1_le_mul
    (df df' : RawDataFrame) {j : ℕ}
    (maxAbs : ℕ)
    (hmax_df  : ∀ row ∈ df.rows,  (RawRow.cellInt j row).natAbs ≤ maxAbs)
    (hmax_df' : ∀ row ∈ df'.rows, (RawRow.cellInt j row).natAbs ≤ maxAbs)
    (hfit_df  : (((df.rows.map (RawRow.cellInt j))).sum).natAbs
        ≤ Int64.maxValue.toInt.natAbs)
    (hfit_df' : (((df'.rows.map (RawRow.cellInt j))).sum).natAbs
        ≤ Int64.maxValue.toInt.natAbs) :
    Metric.l1Int64List.dist
      [RawDataFrame.sumInt64ColAt j df.rows]
      [RawDataFrame.sumInt64ColAt j df'.rows]
    ≤ Metric.lcs.dist df.rows df'.rows * maxAbs := by
  show Metric.l1IntList.dist
      [(RawDataFrame.sumInt64ColAt j df.rows).toInt]
      [(RawDataFrame.sumInt64ColAt j df'.rows).toInt]
    ≤ Metric.lcs.dist df.rows df'.rows * maxAbs
  rw [sumInt64ColAt_toInt_of_in_range j df.rows hfit_df,
    sumInt64ColAt_toInt_of_in_range j df'.rows hfit_df']
  simpa [keyedSumInt, keyedSumPerTarget] using
    keyedSumInt_l1_le_mul_lcsDist (by simp) (targets := [()])
      (key := fun _ : RawRow => some ()) (val := RawRow.cellInt j)
      (C := maxAbs) df.rows df'.rows hmax_df hmax_df'

private theorem filter_range_eq_single (n i : ℕ) (hi : i < n) :
    (List.range n).filter (fun j => j = i) = [i] := by
  induction n with
  | zero => omega
  | succ n ih =>
      have hle : i ≤ n := Nat.le_of_lt_succ hi
      cases Nat.lt_or_eq_of_le hle with
      | inl hlt =>
          have hne : n ≠ i := by omega
          simp [List.range_succ, hne, ih hlt]
      | inr heq =>
          subst i
          have hnone : (List.range n).filter (fun j => j = n) = [] := by
            apply List.eq_nil_iff_forall_not_mem.2
            intro x hx
            rcases (List.mem_filter.mp hx) with ⟨hxmem, hxeq⟩
            simp only [List.mem_range] at hxmem
            simp at hxeq
            omega
          simp [List.range_succ, hnone]

private theorem nonKeyColumns_length_add_one
    {i n : ℕ} (hi : i < n) :
    (nonKeyColumns i n).length + 1 = n := by
  unfold nonKeyColumns
  have hsplit := (List.range n).length_eq_length_filter_add (fun j => j != i)
  have hfilterLen : ((List.range n).filter (fun j => j != i)).length =
      ((List.range n).filter (fun j => j ≠ i)).length := by
    congr 1
    apply List.filter_congr
    intro x _hx
    by_cases h : x = i <;> simp [h]
  have hsingle : ((List.range n).filter (fun x => !(x != i))).length = 1 := by
    rw [show (List.range n).filter (fun x => !(x != i)) =
        (List.range n).filter (fun x => x = i) by
      apply List.filter_congr
      intro x _hx
      by_cases h : x = i <;> simp [h]]
    simp [filter_range_eq_single n i hi]
  rw [List.length_range, hfilterLen, hsingle] at hsplit
  omega

private theorem nonKeyColumns_length_eq_eraseIdx
    {α : Type*} (xs : List α) {i : ℕ} (hi : i < xs.length) :
    (nonKeyColumns i xs.length).length = (xs.eraseIdx i).length := by
  have h₁ := nonKeyColumns_length_add_one (i := i) (n := xs.length) hi
  have h₂ := List.length_eraseIdx_add_one (l := xs) (i := i) hi
  omega

private theorem nonKeyColumns_length_eq_eraseIdx_of_len
    {α : Type*} {cols : List α} {n i : ℕ}
    (hlen : cols.length = n) (hi : i < n) :
    (nonKeyColumns i n).length = (cols.eraseIdx i).length := by
  subst n
  exact nonKeyColumns_length_eq_eraseIdx cols hi

private theorem categoricalAt_getElem?_isSome
    {pd : ProdDomain} {i : ℕ} {targets : List RawValue}
    (h : pd.categoricalAt i = some targets) : ∃ d, pd[i]? = some d := by
  unfold ProdDomain.categoricalAt at h
  cases hd : pd[i]? with
  | none => rw [hd] at h; simp at h
  | some d => exact ⟨d, rfl⟩

private theorem cellInt_natAbs_le_of_domain
    {pd : ProdDomain} {df : RawDataFrame} {origJ C : ℕ}
    (hdom : ProdDomain.checkDataFrame pd df)
    (hmax : (pd[origJ]?).bind ValueDomain.intMaxAbs? = some C) :
    ∀ row ∈ df.rows, (RawRow.cellInt origJ row).natAbs ≤ C := by
  intro row hrow
  cases hpd : pd[origJ]? with
  | none => simp [hpd] at hmax
  | some dom =>
      have hmaxDom : dom.intMaxAbs? = some C := by simpa [hpd] using hmax
      obtain ⟨d, hdomEq, hdmax⟩ := ValueDomain.intMaxAbs?_eq_some hmaxDom
      subst hdomEq
      have hcell := hdom.2 origJ (.int64 (.intRange d)) hpd row hrow
      unfold RawRow.cellInt
      cases hrowget : row[origJ]? with
      | none => simp [hrowget] at hcell
      | some cell =>
          cases cell with
          | int64 x =>
              simp [hrowget] at hcell
              exact IntDomain.contains_natAbs_le hdmax hcell
          | uint64 x => simp [hrowget] at hcell
          | bool b => simp [hrowget] at hcell
          | string s => simp [hrowget] at hcell
          | float64 b => simp [hrowget] at hcell
          | missing => simp [hrowget] at hcell

private theorem int_sum_natAbs_le_length_mul (xs : List ℤ) (C : ℕ)
    (h : ∀ x ∈ xs, x.natAbs ≤ C) :
    xs.sum.natAbs ≤ xs.length * C := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
      have hx : x.natAbs ≤ C := h x (by simp)
      have htail : xs.sum.natAbs ≤ xs.length * C := ih (by
        intro y hy
        exact h y (by simp [hy]))
      simp only [List.sum_cons, List.length_cons]
      calc
        (x + xs.sum).natAbs ≤ x.natAbs + xs.sum.natAbs := Int.natAbs_add_le x xs.sum
        _ ≤ C + xs.length * C := Nat.add_le_add hx htail
        _ = (xs.length + 1) * C := by ring

private theorem filterByValue_rows_length_le (keyCol : ℕ) (t : RawValue)
    (df : RawDataFrame) :
    (df.filterByValue keyCol t).rows.length ≤ df.rows.length := by
  rw [filterByValue_rows_eq_filter_getElem?_eq_some]
  exact List.Sublist.length_le List.filter_sublist

private theorem groupbySum_sum_abs_le_mul
    {df : RawDataFrame} {N keyCol origJ C : ℕ}
    (hcap : df.rows.length ≤ N)
    (hmaxRows : ∀ row ∈ df.rows, (RawRow.cellInt origJ row).natAbs ≤ C) :
    ∀ t, ((((df.filterByValue keyCol t).rows.map
        (RawRow.cellInt origJ))).sum).natAbs ≤ N * C := by
  intro t
  have hsum : ((((df.filterByValue keyCol t).rows.map
        (RawRow.cellInt origJ))).sum).natAbs ≤
      (df.filterByValue keyCol t).rows.length * C := by
    have hsum' := int_sum_natAbs_le_length_mul
      (((df.filterByValue keyCol t).rows.map (RawRow.cellInt origJ))) C (by
        intro x hx
        simp only [List.mem_map] at hx
        obtain ⟨row, hrow, rfl⟩ := hx
        exact hmaxRows row
          (List.Sublist.subset (by
            exact List.filter_sublist) hrow))
    simpa [List.length_map] using hsum'
  have hlen : (df.filterByValue keyCol t).rows.length ≤ N :=
    Nat.le_trans (filterByValue_rows_length_le keyCol t df) hcap
  exact Nat.le_trans hsum (Nat.mul_le_mul_right C hlen)

private theorem groupbySum_sum_fit
    {df : RawDataFrame} {N keyCol origJ C : ℕ} {targets : List RawValue}
    (hcap : df.rows.length ≤ N)
    (hmaxRows : ∀ row ∈ df.rows, (RawRow.cellInt origJ row).natAbs ≤ C)
    (hguard : N * C ≤ Int64.maxValue.toInt.natAbs) :
    ∀ t ∈ targets, ((((df.filterByValue keyCol t).rows.map
        (RawRow.cellInt origJ))).sum).natAbs ≤ Int64.maxValue.toInt.natAbs := by
  intro t _ht
  exact Nat.le_trans (groupbySum_sum_abs_le_mul hcap hmaxRows t) hguard

/-- `groupBySumDataFrameRule(df, keyCol)`: categorical row-level DataFrame
    groupby `.sum()` over every non-key bounded-int64 column. -/

private theorem groupBySumDataFrameImpl_counter (env : Env [.privDataFrame, .pub ℕ]) (c : ℕ) :
    (groupBySumDataFrameImpl env c).2 = c := by
  dsimp only [groupBySumDataFrameImpl, RuleImpl]
  repeat (first | split | rfl)

noncomputable def groupBySumDataFrameRuleSound : RuleSoundness groupBySumDataFrameImpl where
  counter_sound := by
    intro env c
    rw [groupBySumDataFrameImpl_counter env c]
  control_sound := by
    intro env env' c ctx
    refine ⟨by rw [groupBySumDataFrameImpl_counter env c, groupBySumDataFrameImpl_counter env' c], ?_⟩
    have hctrl_cs := ctx.control
    obtain ⟨_, hd, hb, hcols, hu, hmr⟩ := hctrl_cs.lookup .here
    have hi : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    dsimp only [groupBySumDataFrameImpl, RuleImpl]
    cases hU : (env.lookup .here).unit with
    | user key mf =>
        have hU' : (env'.lookup .here).unit = .user key mf := hu ▸ hU
        simp [ hU', ResultControlRel]
    | row =>
        have hU' : (env'.lookup .here).unit = .row := hu ▸ hU
        simp only [ hU']
        cases hM : (env.lookup .here).maxRecords with
        | none =>
            have hM' : (env'.lookup .here).maxRecords = none := hmr ▸ hM
            simp [ hM', ResultControlRel]
        | some N =>
            have hM' : (env'.lookup .here).maxRecords = some N := hmr ▸ hM
            simp only [ hM']
            by_cases hcolsLen : (env.lookup .here).value.columns.length =
                (env.lookup .here).domain.length
            · have hcolsLen' : (env'.lookup .here).value.columns.length =
                  (env'.lookup .here).domain.length := by
                rw [← hcols, ← hd]
                exact hcolsLen
              simp only [hcolsLen, hcolsLen', dite_true]
              cases hT : (env.lookup .here).domain.categoricalAt
                  (env.lookup (.there .here)) with
              | none =>
                  have hT' : (env'.lookup .here).domain.categoricalAt
                      (env'.lookup (.there .here)) = none := by
                    rw [← hi, ← hd]
                    exact hT
                  simp [ hT', ResultControlRel]
              | some targets =>
                  have hT' : (env'.lookup .here).domain.categoricalAt
                      (env'.lookup (.there .here)) = some targets := by
                    rw [← hi, ← hd]
                    exact hT
                  simp only [ hT']
                  cases hMax : perColumnMaxAbs? (env.lookup (.there .here))
                      (env.lookup .here).domain with
                  | none =>
                      have hMax' : perColumnMaxAbs? (env'.lookup (.there .here))
                          (env'.lookup .here).domain = none := by
                        rw [← hi, ← hd]
                        exact hMax
                      simp [ hMax', ResultControlRel]
                  | some Cs =>
                      have hMax' : perColumnMaxAbs? (env'.lookup (.there .here))
                          (env'.lookup .here).domain = some Cs := by
                        rw [← hi, ← hd]
                        exact hMax
                      simp only [ hMax']
                      cases hfit : maxAbsFits N Cs with
                      | false =>
                          simp [ ResultControlRel]
                      | true =>
                        simp
                        show ControlRel .privAggDataFrame _ _
                        refine ⟨rfl, rfl, ?_, rfl, ?_⟩
                        · show outputBoundList (env.lookup .here).bound Cs =
                            outputBoundList (env'.lookup .here).bound Cs
                          rw [hb]
                        · simp [hcols, hi]
            · have hcolsLen' : ¬ (env'.lookup .here).value.columns.length =
                  (env'.lookup .here).domain.length := by
                intro h'
                apply hcolsLen
                rw [hcols, hd]
                exact h'
              simp [hcolsLen, hcolsLen', ResultControlRel]
  metadata_sound := by
    intro env w c c' hvalid happly
    refine ⟨?_, ?_, trivial⟩
    · dsimp only [groupBySumDataFrameImpl, RuleImpl] at happly
      cases hU : (env.lookup .here).unit with
      | user _ _ => rw [hU] at happly; simp at happly
      | row =>
          rw [hU] at happly
          cases hM : (env.lookup .here).maxRecords with
          | none => rw [hM] at happly; simp at happly
          | some N =>
              rw [hM] at happly
              by_cases hcolsLen : (env.lookup .here).value.columns.length =
                  (env.lookup .here).domain.length
              · simp only [hcolsLen, dite_true] at happly
                cases hT : (env.lookup .here).domain.categoricalAt
                    (env.lookup (.there .here)) with
                | none => rw [hT] at happly; simp at happly
                | some targets =>
                    rw [hT] at happly
                    cases hMax : perColumnMaxAbs? (env.lookup (.there .here))
                        (env.lookup .here).domain with
                    | none => rw [hMax] at happly; simp at happly
                    | some Cs =>
                        rw [hMax] at happly
                        cases hfit : maxAbsFits N Cs with
                        | false =>
                            simp [hfit] at happly
                        | true =>
                          have hfitAll := maxAbsFits_forall hfit
                          simp [hfit] at happly
                          obtain ⟨hw, _⟩ := happly; subst hw
                          have hkey : (env.lookup (.there .here) : ℕ) <
                              (env.lookup .here).domain.length := by
                            obtain ⟨d, hdget⟩ := categoricalAt_getElem?_isSome hT
                            exact (List.getElem?_eq_some_iff.mp hdget).1
                          have hcolsKey : (env.lookup (.there .here) : ℕ) <
                              (env.lookup .here).value.columns.length := by
                            rw [hcolsLen]
                            exact hkey
                          have hCsLen := perColumnMaxAbs?_length hMax
                          constructor
                          · show (outputDomainList N Cs).length =
                              (RawDataFrame.groupbySumByCol (env.lookup (.there .here))
                                targets (env.lookup .here).value).columns.length
                            rw [RawDataFrame.groupbySumByCol_columns]
                            simp only [outputDomainList, List.length_map]
                            rw [hCsLen]
                            exact nonKeyColumns_length_eq_eraseIdx_of_len
                              (cols := (env.lookup .here).value.columns)
                              hcolsLen hkey
                          · show (outputBoundList (env.lookup .here).bound Cs).length =
                              (RawDataFrame.groupbySumByCol (env.lookup (.there .here))
                                targets (env.lookup .here).value).columns.length
                            rw [RawDataFrame.groupbySumByCol_columns]
                            simp only [outputBoundList, List.length_map]
                            rw [hCsLen]
                            exact nonKeyColumns_length_eq_eraseIdx_of_len
                              (cols := (env.lookup .here).value.columns)
                              hcolsLen hkey
              · simp only [hcolsLen, dite_false] at happly; simp at happly
    · dsimp only [groupBySumDataFrameImpl, RuleImpl] at happly
      cases hU : (env.lookup .here).unit with
      | user _ _ => rw [hU] at happly; simp at happly
      | row =>
          rw [hU] at happly
          cases hM : (env.lookup .here).maxRecords with
          | none => rw [hM] at happly; simp at happly
          | some N =>
              rw [hM] at happly
              by_cases hcolsLen : (env.lookup .here).value.columns.length =
                  (env.lookup .here).domain.length
              · simp only [hcolsLen, dite_true] at happly
                cases hT : (env.lookup .here).domain.categoricalAt
                    (env.lookup (.there .here)) with
                | none => rw [hT] at happly; simp at happly
                | some targets =>
                    rw [hT] at happly
                    cases hMax : perColumnMaxAbs? (env.lookup (.there .here))
                        (env.lookup .here).domain with
                    | none => rw [hMax] at happly; simp at happly
                    | some Cs =>
                        rw [hMax] at happly
                        cases hfit : maxAbsFits N Cs with
                        | false =>
                            simp [hfit] at happly
                        | true =>
                          have hfitAll := maxAbsFits_forall hfit
                          simp [hfit] at happly
                          obtain ⟨hw, _⟩ := happly; subst hw
                          constructor
                          · rw [RawDataFrame.groupbySumByCol_columns]
                            simp only [outputDomainList, List.length_map]
                            rw [perColumnMaxAbs?_length hMax]
                            apply nonKeyColumns_length_eq_eraseIdx_of_len
                              (cols := (env.lookup .here).value.columns) hcolsLen
                            obtain ⟨d, hdget⟩ := categoricalAt_getElem?_isSome hT
                            exact (List.getElem?_eq_some_iff.mp hdget).1
                          · intro row hrow
                            rw [RawDataFrame.groupbySumByCol_eq _ _ _
                              (categoricalAt_no_missing hT)] at hrow
                            simp only [List.mem_map] at hrow
                            obtain ⟨t, ht, hrowEq⟩ := hrow
                            subst row
                            constructor
                            · simp only [List.length_map]
                              rw [RawDataFrame.groupbySumByCol_columns]
                              obtain ⟨d, hdget⟩ := categoricalAt_getElem?_isSome hT
                              exact nonKeyColumns_length_eq_eraseIdx
                                (env.lookup .here).value.columns
                                (by
                                  rw [hcolsLen]
                                  exact (List.getElem?_eq_some_iff.mp hdget).1)
                            · intro j hj hd
                              simp only [List.length_map] at hj
                              rw [List.getElem_map]
                              let cols := nonKeyColumns (env.lookup (.there .here))
                                (env.lookup .here).domain.length
                              have hcolsRaw : nonKeyColumns (env.lookup (.there .here))
                                  (env.lookup .here).value.columns.length = cols := by
                                unfold cols
                                rw [hcolsLen]
                              have hcolsLenCs : Cs.length = cols.length := by
                                simpa [cols] using perColumnMaxAbs?_length hMax
                              have hcolsLenRaw : (nonKeyColumns (env.lookup (.there .here))
                                  (env.lookup .here).value.columns.length).length = Cs.length := by
                                rw [hcolsRaw, hcolsLenCs]
                              have hjCs : j < Cs.length := by
                                rw [← hcolsLenRaw]
                                exact hj
                              have horig : (nonKeyColumns (env.lookup (.there .here))
                                  (env.lookup .here).value.columns.length)[j]? =
                                  some ((nonKeyColumns (env.lookup (.there .here))
                                    (env.lookup .here).value.columns.length)[j]'hj) := by
                                exact List.getElem?_eq_getElem hj
                              have horigDom : cols[j]? =
                                  some ((nonKeyColumns (env.lookup (.there .here))
                                    (env.lookup .here).value.columns.length)[j]'hj) := by
                                calc
                                  cols[j]? =
                                      (nonKeyColumns (env.lookup (.there .here))
                                        (env.lookup .here).value.columns.length)[j]? := by
                                    simp only [hcolsRaw]
                                  _ = some ((nonKeyColumns (env.lookup (.there .here))
                                    (env.lookup .here).value.columns.length)[j]'hj) := horig
                              have hCget : Cs[j]? = some (Cs[j]'hjCs) :=
                                List.getElem?_eq_getElem hjCs
                              have hmaxCol := perColumnMaxAbsOfCols?_get
                                (h := perColumnMaxAbs?_eq_ofCols _ _ ▸ hMax)
                                horigDom hCget
                              have hdomIn : ProdDomain.checkDataFrame
                                  (env.lookup .here).domain (env.lookup .here).value :=
                                (hvalid.metadata .here).domain
                              have hrowsMax := cellInt_natAbs_le_of_domain hdomIn hmaxCol
                              have hcap : (env.lookup .here).value.rows.length ≤ N := by
                                have hsz : MetadataComponent.SizeValid .privDataFrame
                                    (env.lookup .here) := (hvalid.metadata .here).size
                                obtain ⟨hcap, _⟩ := hsz
                                change recordsCappedBy (env.lookup .here).maxRecords
                                  (env.lookup .here).value.rows at hcap
                                rw [hM] at hcap
                                exact hcap
                              have hsumFit := groupbySum_sum_fit
                                (df := (env.lookup .here).value) (N := N)
                                (keyCol := env.lookup (.there .here))
                                (origJ := (nonKeyColumns (env.lookup (.there .here))
                                    (env.lookup .here).value.columns.length)[j]'hj)
                                (C := Cs[j]'hjCs) (targets := targets) hcap hrowsMax
                                (hfitAll _ (List.getElem_mem _))
                              let sumZ : ℤ :=
                                (((env.lookup .here).value.filterByValue
                                  (env.lookup (.there .here)) t).rows.map
                                  (RawRow.cellInt
                                    ((nonKeyColumns (env.lookup (.there .here))
                                      (env.lookup .here).value.columns.length)[j]'hj))).sum
                              have hsumAbsBound : sumZ.natAbs ≤ N * Cs[j]'hjCs := by
                                unfold sumZ
                                exact groupbySum_sum_abs_le_mul
                                  (df := (env.lookup .here).value) (N := N)
                                  (keyCol := env.lookup (.there .here))
                                  (origJ := (nonKeyColumns (env.lookup (.there .here))
                                      (env.lookup .here).value.columns.length)[j]'hj)
                                  (C := Cs[j]'hjCs) hcap hrowsMax t
                              have hsumAbsBoundInt :
                                  (sumZ.natAbs : ℤ) ≤ ((N * Cs[j]'hjCs : ℕ) : ℤ) := by
                                exact_mod_cast hsumAbsBound
                              have hsumUpper : sumZ ≤ ((N * Cs[j]'hjCs : ℕ) : ℤ) :=
                                le_trans (Int.le_natAbs (a := sumZ)) hsumAbsBoundInt
                              have hsumLower : -(((N * Cs[j]'hjCs : ℕ) : ℤ)) ≤ sumZ := by
                                have hnegUpper : -sumZ ≤ ((N * Cs[j]'hjCs : ℕ) : ℤ) := by
                                  have hnegAbs : -sumZ ≤ ((-sumZ).natAbs : ℤ) :=
                                    Int.le_natAbs (a := -sumZ)
                                  rw [Int.natAbs_neg] at hnegAbs
                                  exact le_trans hnegAbs hsumAbsBoundInt
                                omega
                              refine ⟨_, rfl, ?_⟩
                              show ((outputDomainList N Cs)[j]'hd).checkInt64
                                  (RawDataFrame.sumInt64ColAt
                                    ((nonKeyColumns (env.lookup (.there .here))
                                      (env.lookup .here).value.columns.length)[j]'hj)
                                    ((env.lookup .here).value.filterByValue
                                      (env.lookup (.there .here)) t).rows)
                              simp [outputDomainList, ValueDomain.checkInt64,
                                ValueDomainSpec.check, IntDomain.contains_interval]
                              rw [sumInt64ColAt_toInt_of_in_range _ _ (hsumFit t ht)]
                              change -(((N * Cs[j]'hjCs : ℕ) : ℤ)) ≤ sumZ ∧
                                sumZ ≤ ((N * Cs[j]'hjCs : ℕ) : ℤ)
                              exact ⟨hsumLower, hsumUpper⟩
              · simp only [hcolsLen, dite_false] at happly; simp at happly
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    obtain ⟨_, hd, hbeq, hcols, hu, hmr⟩ := hctrl.lookup .here
    have hi : (env.lookup (.there .here) : ℕ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [groupBySumDataFrameImpl, RuleImpl] at happly₁ happly₂
    cases hU : (env.lookup .here).unit with
    | user _ _ => rw [hU] at happly₁; simp at happly₁
    | row =>
        have hU' : (env'.lookup .here).unit = .row := hu ▸ hU
        rw [hU] at happly₁
        rw [hU'] at happly₂
        cases hM : (env.lookup .here).maxRecords with
        | none => rw [hM] at happly₁; simp at happly₁
        | some N =>
            have hM' : (env'.lookup .here).maxRecords = some N := hmr ▸ hM
            rw [hM] at happly₁
            rw [hM'] at happly₂
            by_cases hcolsLen : (env.lookup .here).value.columns.length =
                (env.lookup .here).domain.length
            · have hcolsLen' : (env'.lookup .here).value.columns.length =
                  (env'.lookup .here).domain.length := by
                rw [← hcols, ← hd]
                exact hcolsLen
              simp only [hcolsLen, hcolsLen', dite_true] at happly₁ happly₂
              cases hT : (env.lookup .here).domain.categoricalAt
                  (env.lookup (.there .here)) with
              | none => rw [hT] at happly₁; simp at happly₁
              | some targets =>
                  have hT' : (env'.lookup .here).domain.categoricalAt
                      (env'.lookup (.there .here)) = some targets := by
                    rw [← hi, ← hd]
                    exact hT
                  rw [hT] at happly₁
                  rw [hT'] at happly₂
                  cases hMax : perColumnMaxAbs? (env.lookup (.there .here))
                      (env.lookup .here).domain with
                  | none => rw [hMax] at happly₁; simp at happly₁
                  | some Cs =>
                      have hMax' : perColumnMaxAbs? (env'.lookup (.there .here))
                          (env'.lookup .here).domain = some Cs := by
                        rw [← hi, ← hd]
                        exact hMax
                      rw [hMax] at happly₁
                      rw [hMax'] at happly₂
                      cases hfit : maxAbsFits N Cs with
                      | false =>
                          simp [hfit] at happly₁
                      | true =>
                        have hfitAll := maxAbsFits_forall hfit
                        simp [hfit] at happly₁ happly₂
                        obtain ⟨hw, _⟩ := happly₁; subst hw
                        obtain ⟨hw', _⟩ := happly₂; subst hw'
                        have hnodup : targets.Nodup := ProdDomain.categoricalAt_nodup hT
                        have hcap : (env.lookup .here).value.rows.length ≤ N := by
                          have hsz : MetadataComponent.SizeValid .privDataFrame
                              (env.lookup .here) := (hvalid.metadata .here).size
                          obtain ⟨hcap, _⟩ := hsz
                          change recordsCappedBy (env.lookup .here).maxRecords
                            (env.lookup .here).value.rows at hcap
                          rw [hM] at hcap
                          exact hcap
                        have hcap' : (env'.lookup .here).value.rows.length ≤ N := by
                          have hsz : MetadataComponent.SizeValid .privDataFrame
                              (env'.lookup .here) := (hvalid'.metadata .here).size
                          obtain ⟨hcap, _⟩ := hsz
                          change recordsCappedBy (env'.lookup .here).maxRecords
                            (env'.lookup .here).value.rows at hcap
                          rw [hM'] at hcap
                          exact hcap
                        have hdomIn : ProdDomain.checkDataFrame
                            (env.lookup .here).domain (env.lookup .here).value :=
                          (hvalid.metadata .here).domain
                        have hdomIn' : ProdDomain.checkDataFrame
                            (env'.lookup .here).domain (env'.lookup .here).value :=
                          (hvalid'.metadata .here).domain
                        have ⟨_, hdist⟩ : PrivDataFrame.BoundRel
                            (env.lookup .here) (env'.lookup .here) := hinv.bound.boundRel .here
                        rw [hU] at hdist
                        refine ⟨rfl, ?_, ?_, ?_⟩
                        · exact PrivAggDataFrame.ControlRel.domain_eq hctrl_out
                        · exact PrivAggDataFrame.ControlRel.bound_eq hctrl_out
                        · constructor
                          · simp [RawDataFrame.groupbySumByCol_columns, hcols, hi]
                          · constructor
                            · rw [RawDataFrame.groupbySumByCol_columns]
                              simp only [outputBoundList, List.length_map]
                              rw [perColumnMaxAbs?_length hMax]
                              apply nonKeyColumns_length_eq_eraseIdx_of_len
                                (cols := (env.lookup .here).value.columns) hcolsLen
                              obtain ⟨d, hdget⟩ := categoricalAt_getElem?_isSome hT
                              exact (List.getElem?_eq_some_iff.mp hdget).1
                            · intro j hj hb
                              simp [outputBoundList] at hb ⊢
                              let cols := nonKeyColumns (env.lookup (.there .here))
                                (env.lookup .here).domain.length
                              have hcolsRaw : nonKeyColumns (env.lookup (.there .here))
                                  (env.lookup .here).value.columns.length = cols := by
                                unfold cols
                                rw [hcolsLen]
                              have hcolsRaw' : nonKeyColumns (env'.lookup (.there .here))
                                  (env'.lookup .here).value.columns.length = cols := by
                                unfold cols
                                rw [← hi, hcolsLen', hd]
                              have hCsLen : Cs.length = cols.length := by
                                simpa [cols] using perColumnMaxAbs?_length hMax
                              have hjCs : j < Cs.length := by
                                exact hb
                              have hjRaw : j < (nonKeyColumns (env.lookup (.there .here))
                                  (env.lookup .here).value.columns.length).length := by
                                rw [hcolsRaw, ← hCsLen]
                                exact hjCs
                              have hjRaw' : j < (nonKeyColumns (env'.lookup (.there .here))
                                  (env'.lookup .here).value.columns.length).length := by
                                rw [hcolsRaw', ← hCsLen]
                                exact hjCs
                              let origJ := (nonKeyColumns (env.lookup (.there .here))
                                (env.lookup .here).value.columns.length)[j]'hjRaw
                              have hget : (nonKeyColumns (env.lookup (.there .here))
                                  (env.lookup .here).value.columns.length)[j]? = some origJ := by
                                exact List.getElem?_eq_getElem hjRaw
                              have hget' : (nonKeyColumns (env'.lookup (.there .here))
                                  (env'.lookup .here).value.columns.length)[j]? = some origJ := by
                                have heqCols : nonKeyColumns (env'.lookup (.there .here))
                                    (env'.lookup .here).value.columns.length =
                                    nonKeyColumns (env.lookup (.there .here))
                                      (env.lookup .here).value.columns.length := by
                                  rw [hcolsRaw', hcolsRaw]
                                rw [heqCols]
                                exact hget
                              have hgetDom : cols[j]? = some origJ := by
                                simpa [hcolsRaw] using hget
                              have hCget : Cs[j]? = some (Cs[j]'hjCs) :=
                                List.getElem?_eq_getElem hjCs
                              have hmaxCol := perColumnMaxAbsOfCols?_get
                                (h := perColumnMaxAbs?_eq_ofCols _ _ ▸ hMax)
                                hgetDom hCget
                              have hmaxRows := cellInt_natAbs_le_of_domain hdomIn hmaxCol
                              have hmaxRows' : ∀ row ∈ (env'.lookup .here).value.rows,
                                  (RawRow.cellInt origJ row).natAbs ≤ Cs[j]'hjCs := by
                                apply cellInt_natAbs_le_of_domain hdomIn'
                                rw [← hd]
                                exact hmaxCol
                              have hfitCol : N * Cs[j]'hjCs ≤ Int64.maxValue.toInt.natAbs :=
                                hfitAll _ (List.getElem_mem _)
                              have hfitDf := groupbySum_sum_fit
                                (df := (env.lookup .here).value) (N := N)
                                (keyCol := env.lookup (.there .here)) (origJ := origJ)
                                (C := Cs[j]'hjCs) (targets := targets) hcap hmaxRows hfitCol
                              have hfitDf' := groupbySum_sum_fit
                                (df := (env'.lookup .here).value) (N := N)
                                (keyCol := env'.lookup (.there .here)) (origJ := origJ)
                                (C := Cs[j]'hjCs) (targets := targets) hcap' hmaxRows' hfitCol
                              have hmul : Metric.lcs.dist (env.lookup .here).value.rows
                                  (env'.lookup .here).value.rows * Cs[j]'hjCs ≤
                                  (env.lookup .here).bound * Cs[j]'hjCs :=
                                Nat.mul_le_mul_right _ hdist
                              rw [← hi]
                              exact Nat.le_trans
                                (groupbySumByCol_colInt64Cells_l1_le_mul
                                  (env.lookup (.there .here)) targets hnodup
                                  (env.lookup .here).value (env'.lookup .here).value
                                  j origJ hget (by
                                    rw [← hi] at hget'
                                    exact hget')
                                  (categoricalAt_no_missing hT)
                                  (Cs[j]'hjCs) hmaxRows hmaxRows' hfitDf
                                  (by
                                    rw [← hi] at hfitDf'
                                    exact hfitDf'))
                                hmul
            · simp only [hcolsLen, dite_false] at happly₁; simp at happly₁
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

private theorem dataFrameSum_sum_abs_le_mul
    {df : RawDataFrame} {N origJ C : ℕ}
    (hcap : df.rows.length ≤ N)
    (hmaxRows : ∀ row ∈ df.rows, (RawRow.cellInt origJ row).natAbs ≤ C) :
    (((df.rows.map (RawRow.cellInt origJ))).sum).natAbs ≤ N * C := by
  have hsum : (((df.rows.map (RawRow.cellInt origJ))).sum).natAbs ≤
      df.rows.length * C := by
    simpa [List.length_map] using int_sum_natAbs_le_length_mul
      (df.rows.map (RawRow.cellInt origJ)) C (by
        intro x hx
        simp only [List.mem_map] at hx
        obtain ⟨row, hrow, rfl⟩ := hx
        exact hmaxRows row hrow)
  exact Nat.le_trans hsum (Nat.mul_le_mul_right C hcap)

private theorem dataFrameSum_sum_fit
    {df : RawDataFrame} {N origJ C : ℕ}
    (hcap : df.rows.length ≤ N)
    (hmaxRows : ∀ row ∈ df.rows, (RawRow.cellInt origJ row).natAbs ≤ C)
    (hguard : N * C ≤ Int64.maxValue.toInt.natAbs) :
    (((df.rows.map (RawRow.cellInt origJ))).sum).natAbs
      ≤ Int64.maxValue.toInt.natAbs :=
  Nat.le_trans (dataFrameSum_sum_abs_le_mul hcap hmaxRows) hguard

/-- `df.sum()`: row-level DataFrame column-wise sums over bounded Int64
    columns. Runtime is pandas `DataFrame.sum()`; the all-Int64 input contract
    and fixed-width overflow guard ensure that pandas returns Int64 sums. -/

private theorem sumDataFrameImpl_counter (env : Env [.privDataFrame]) (c : ℕ) :
    (sumDataFrameImpl env c).2 = c := by
  dsimp only [sumDataFrameImpl, RuleImpl]
  repeat (first | split | rfl)

noncomputable def sumDataFrameRuleSound : RuleSoundness sumDataFrameImpl where
  counter_sound := by
    intro env c
    rw [sumDataFrameImpl_counter env c]
  control_sound := by
    intro env env' c ctx
    refine ⟨by rw [sumDataFrameImpl_counter env c, sumDataFrameImpl_counter env' c], ?_⟩
    obtain ⟨_, hd, hb, hcols, hu, hmr⟩ := ctx.control.lookup .here
    dsimp only [sumDataFrameImpl, RuleImpl]
    cases hU : (env.lookup .here).unit with
    | user key mf =>
        have hU' : (env'.lookup .here).unit = .user key mf := hu ▸ hU
        simp [ hU', ResultControlRel]
    | row =>
        have hU' : (env'.lookup .here).unit = .row := hu ▸ hU
        simp only [ hU']
        cases hM : (env.lookup .here).maxRecords with
        | none =>
            have hM' : (env'.lookup .here).maxRecords = none := hmr ▸ hM
            simp [ hM', ResultControlRel]
        | some N =>
            have hM' : (env'.lookup .here).maxRecords = some N := hmr ▸ hM
            simp only [ hM']
            by_cases hcolsLen : (env.lookup .here).value.columns.length =
                (env.lookup .here).domain.length
            · have hcolsLen' : (env'.lookup .here).value.columns.length =
                  (env'.lookup .here).domain.length := by
                rw [← hcols, ← hd]
                exact hcolsLen
              simp only [hcolsLen, hcolsLen', dite_true]
              cases hMax : perColumnMaxAbsAll? (env.lookup .here).domain with
              | none =>
                  have hMax' : perColumnMaxAbsAll? (env'.lookup .here).domain = none := by
                    rw [← hd]
                    exact hMax
                  simp [ hMax', ResultControlRel]
              | some Cs =>
                  have hMax' : perColumnMaxAbsAll? (env'.lookup .here).domain = some Cs := by
                    rw [← hd]
                    exact hMax
                  simp only [ hMax']
                  cases hfit : maxAbsFits N Cs with
                  | false =>
                      simp [ ResultControlRel]
                  | true =>
                      simp
                      show ControlRel .privAggSeries _ _
                      refine ⟨rfl, rfl, ?_, ?_, rfl⟩
                      · show outputBoundList (env.lookup .here).bound Cs =
                          outputBoundList (env'.lookup .here).bound Cs
                        rw [hb]
                      · simp only [RawDataFrame.sumInt64Series_index, hcols]
            · have hcolsLen' : ¬ (env'.lookup .here).value.columns.length =
                  (env'.lookup .here).domain.length := by
                intro h'
                apply hcolsLen
                rw [hcols, hd]
                exact h'
              simp [hcolsLen, hcolsLen', ResultControlRel]
  metadata_sound := by
    intro env w c c' hvalid happly
    refine ⟨?_, ?_, trivial⟩
    · dsimp only [sumDataFrameImpl, RuleImpl] at happly
      cases hU : (env.lookup .here).unit with
      | user _ _ => rw [hU] at happly; simp at happly
      | row =>
          rw [hU] at happly
          cases hM : (env.lookup .here).maxRecords with
          | none => rw [hM] at happly; simp at happly
          | some N =>
              rw [hM] at happly
              by_cases hcolsLen : (env.lookup .here).value.columns.length =
                  (env.lookup .here).domain.length
              · simp only [hcolsLen, dite_true] at happly
                cases hMax : perColumnMaxAbsAll? (env.lookup .here).domain with
                | none => rw [hMax] at happly; simp at happly
                | some Cs =>
                    rw [hMax] at happly
                    cases hfit : maxAbsFits N Cs with
                    | false => simp [hfit] at happly
                    | true =>
                        simp [hfit] at happly
                        obtain ⟨hw, _⟩ := happly; subst hw
                        constructor
                        · show (outputDomainList N Cs).length =
                            (env.lookup .here).value.sumInt64Series.length
                          rw [RawSeries.length_eq, RawDataFrame.sumInt64Series_values]
                          simp only [RawSeriesValues.length, List.length_ofFn,
                            outputDomainList, List.length_map]
                          rw [perColumnMaxAbsAll?_length hMax]
                          exact hcolsLen.symm
                        · show (outputBoundList (env.lookup .here).bound Cs).length =
                            (env.lookup .here).value.sumInt64Series.length
                          rw [RawSeries.length_eq, RawDataFrame.sumInt64Series_values]
                          simp only [RawSeriesValues.length, List.length_ofFn,
                            outputBoundList, List.length_map]
                          rw [perColumnMaxAbsAll?_length hMax]
                          exact hcolsLen.symm
              · simp only [hcolsLen, dite_false] at happly; simp at happly
    · dsimp only [sumDataFrameImpl, RuleImpl] at happly
      cases hU : (env.lookup .here).unit with
      | user _ _ => rw [hU] at happly; simp at happly
      | row =>
          rw [hU] at happly
          cases hM : (env.lookup .here).maxRecords with
          | none => rw [hM] at happly; simp at happly
          | some N =>
              rw [hM] at happly
              by_cases hcolsLen : (env.lookup .here).value.columns.length =
                  (env.lookup .here).domain.length
              · simp only [hcolsLen, dite_true] at happly
                cases hMax : perColumnMaxAbsAll? (env.lookup .here).domain with
                | none => rw [hMax] at happly; simp at happly
                | some Cs =>
                    rw [hMax] at happly
                    cases hfit : maxAbsFits N Cs with
                    | false => simp [hfit] at happly
                    | true =>
                        have hfitAll := maxAbsFits_forall hfit
                        simp [hfit] at happly
                        obtain ⟨hw, _⟩ := happly; subst hw
                        simp only [PrivAggSeries.DomainValid,
                          RawDataFrame.sumInt64Series_values]
                        constructor
                        · simp only [outputDomainList, List.length_map,
                             List.length_ofFn]
                          rw [perColumnMaxAbsAll?_length hMax]
                          exact hcolsLen.symm
                        · intro j hj hd
                          simp only [
                             List.length_ofFn] at hj
                          have hjDom : j < (env.lookup .here).domain.length := by
                            rw [← hcolsLen]
                            exact hj
                          have hjCs : j < Cs.length := by
                            simpa [outputDomainList] using hd
                          have hCget : Cs[j]? = some (Cs[j]'hjCs) :=
                            List.getElem?_eq_getElem hjCs
                          have hmaxCol := perColumnMaxAbsAll?_get
                            (h := hMax) hjDom hCget
                          have hdomIn : ProdDomain.checkDataFrame
                              (env.lookup .here).domain (env.lookup .here).value :=
                            (hvalid.metadata .here).domain
                          have hrowsMax := cellInt_natAbs_le_of_domain hdomIn hmaxCol
                          have hcap : (env.lookup .here).value.rows.length ≤ N := by
                            have hsz : MetadataComponent.SizeValid .privDataFrame
                                (env.lookup .here) := (hvalid.metadata .here).size
                            obtain ⟨hcap, _⟩ := hsz
                            change recordsCappedBy (env.lookup .here).maxRecords
                              (env.lookup .here).value.rows at hcap
                            rw [hM] at hcap
                            exact hcap
                          have hsumFit := dataFrameSum_sum_fit
                            (df := (env.lookup .here).value) (N := N) (origJ := j)
                            (C := Cs[j]'hjCs) hcap hrowsMax
                            (hfitAll _ (List.getElem_mem _))
                          let sumZ : ℤ := (((env.lookup .here).value.rows.map
                            (RawRow.cellInt j))).sum
                          have hsumAbsBound : sumZ.natAbs ≤ N * Cs[j]'hjCs := by
                            unfold sumZ
                            exact dataFrameSum_sum_abs_le_mul
                              (df := (env.lookup .here).value) (N := N)
                              (origJ := j) (C := Cs[j]'hjCs) hcap hrowsMax
                          have hsumAbsBoundInt :
                              (sumZ.natAbs : ℤ) ≤ ((N * Cs[j]'hjCs : ℕ) : ℤ) := by
                            exact_mod_cast hsumAbsBound
                          have hsumUpper : sumZ ≤ ((N * Cs[j]'hjCs : ℕ) : ℤ) :=
                            le_trans (Int.le_natAbs (a := sumZ)) hsumAbsBoundInt
                          have hsumLower : -(((N * Cs[j]'hjCs : ℕ) : ℤ)) ≤ sumZ := by
                            have hnegUpper : -sumZ ≤ ((N * Cs[j]'hjCs : ℕ) : ℤ) := by
                              have hnegAbs : -sumZ ≤ ((-sumZ).natAbs : ℤ) :=
                                Int.le_natAbs (a := -sumZ)
                              rw [Int.natAbs_neg] at hnegAbs
                              exact le_trans hnegAbs hsumAbsBoundInt
                            omega
                          have hjOfFn : j < (List.ofFn
                              (fun j : Fin (env.lookup .here).value.columns.length =>
                                RawDataFrame.sumInt64ColAt j.val
                                  (env.lookup .here).value.rows)).length := by
                            simpa using hj
                          show ((outputDomainList N Cs)[j]'hd).checkInt64
                              ((List.ofFn (fun j : Fin (env.lookup .here).value.columns.length =>
                                RawDataFrame.sumInt64ColAt j.val
                                  (env.lookup .here).value.rows))[j]'hjOfFn)
                          rw [List.getElem_ofFn]
                          simp [outputDomainList, ValueDomain.checkInt64,
                            ValueDomainSpec.check, IntDomain.contains_interval]
                          rw [sumInt64ColAt_toInt_of_in_range _ _ hsumFit]
                          change -(((N * Cs[j]'hjCs : ℕ) : ℤ)) ≤ sumZ ∧
                            sumZ ≤ ((N * Cs[j]'hjCs : ℕ) : ℤ)
                          exact ⟨hsumLower, hsumUpper⟩
              · simp only [hcolsLen, dite_false] at happly; simp at happly
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    obtain ⟨_, hd, hbeq, hcols, hu, hmr⟩ := hinv.control.lookup .here
    dsimp only [sumDataFrameImpl, RuleImpl] at happly₁ happly₂
    cases hU : (env.lookup .here).unit with
    | user _ _ => rw [hU] at happly₁; simp at happly₁
    | row =>
        have hU' : (env'.lookup .here).unit = .row := hu ▸ hU
        rw [hU] at happly₁
        rw [hU'] at happly₂
        cases hM : (env.lookup .here).maxRecords with
        | none => rw [hM] at happly₁; simp at happly₁
        | some N =>
            have hM' : (env'.lookup .here).maxRecords = some N := hmr ▸ hM
            rw [hM] at happly₁
            rw [hM'] at happly₂
            by_cases hcolsLen : (env.lookup .here).value.columns.length =
                (env.lookup .here).domain.length
            · have hcolsLen' : (env'.lookup .here).value.columns.length =
                  (env'.lookup .here).domain.length := by
                rw [← hcols, ← hd]
                exact hcolsLen
              simp only [hcolsLen, hcolsLen', dite_true] at happly₁ happly₂
              cases hMax : perColumnMaxAbsAll? (env.lookup .here).domain with
              | none => rw [hMax] at happly₁; simp at happly₁
              | some Cs =>
                  have hMax' : perColumnMaxAbsAll? (env'.lookup .here).domain = some Cs := by
                    rw [← hd]
                    exact hMax
                  rw [hMax] at happly₁
                  rw [hMax'] at happly₂
                  cases hfit : maxAbsFits N Cs with
                  | false => simp [hfit] at happly₁
                  | true =>
                      have hfitAll := maxAbsFits_forall hfit
                      simp [hfit] at happly₁ happly₂
                      obtain ⟨hw, _⟩ := happly₁; subst hw
                      obtain ⟨hw', _⟩ := happly₂; subst hw'
                      have hcap : (env.lookup .here).value.rows.length ≤ N := by
                        have hsz : MetadataComponent.SizeValid .privDataFrame
                            (env.lookup .here) := (hvalid.metadata .here).size
                        obtain ⟨hcap, _⟩ := hsz
                        change recordsCappedBy (env.lookup .here).maxRecords
                          (env.lookup .here).value.rows at hcap
                        rw [hM] at hcap
                        exact hcap
                      have hcap' : (env'.lookup .here).value.rows.length ≤ N := by
                        have hsz : MetadataComponent.SizeValid .privDataFrame
                            (env'.lookup .here) := (hvalid'.metadata .here).size
                        obtain ⟨hcap, _⟩ := hsz
                        change recordsCappedBy (env'.lookup .here).maxRecords
                          (env'.lookup .here).value.rows at hcap
                        rw [hM'] at hcap
                        exact hcap
                      have hdomIn : ProdDomain.checkDataFrame
                          (env.lookup .here).domain (env.lookup .here).value :=
                        (hvalid.metadata .here).domain
                      have hdomIn' : ProdDomain.checkDataFrame
                          (env'.lookup .here).domain (env'.lookup .here).value :=
                        (hvalid'.metadata .here).domain
                      have ⟨_, hdist⟩ : PrivDataFrame.BoundRel
                          (env.lookup .here) (env'.lookup .here) := hinv.bound.boundRel .here
                      rw [hU] at hdist
                      refine ⟨rfl, ?_, ?_, ?_⟩
                      · exact PrivAggSeries.ControlRel.domain_eq hctrl_out
                      · exact PrivAggSeries.ControlRel.bound_eq hctrl_out
                      · constructor
                        · simp only [outputBoundList, List.length_map,
                            List.length_ofFn]
                          have hCsLenLeft : Cs.length =
                              (env.lookup .here).value.columns.length := by
                            rw [perColumnMaxAbsAll?_length hMax]
                            exact hcolsLen.symm
                          exact hCsLenLeft
                        · constructor
                          · simp only [List.length_ofFn]
                            exact congrArg List.length hcols
                          · intro j hj hj' hb
                            simp only [List.length_ofFn] at hj hj'
                            simp [outputBoundList] at hb ⊢
                            have hjDom : j < (env.lookup .here).domain.length := by
                              rw [← hcolsLen]
                              exact hj
                            have hjCs : j < Cs.length := hb
                            have hCget : Cs[j]? = some (Cs[j]'hjCs) :=
                              List.getElem?_eq_getElem hjCs
                            have hmaxCol := perColumnMaxAbsAll?_get
                              (h := hMax) hjDom hCget
                            have hmaxRows := cellInt_natAbs_le_of_domain hdomIn hmaxCol
                            have hmaxRows' : ∀ row ∈ (env'.lookup .here).value.rows,
                                (RawRow.cellInt j row).natAbs ≤ Cs[j]'hjCs := by
                              apply cellInt_natAbs_le_of_domain hdomIn'
                              rw [← hd]
                              exact hmaxCol
                            have hfitCol : N * Cs[j]'hjCs ≤ Int64.maxValue.toInt.natAbs :=
                              hfitAll _ (List.getElem_mem _)
                            have hfitDf := dataFrameSum_sum_fit
                              (df := (env.lookup .here).value) (N := N) (origJ := j)
                              (C := Cs[j]'hjCs) hcap hmaxRows hfitCol
                            have hfitDf' := dataFrameSum_sum_fit
                              (df := (env'.lookup .here).value) (N := N) (origJ := j)
                              (C := Cs[j]'hjCs) hcap' hmaxRows' hfitCol
                            have hmul : Metric.lcs.dist (env.lookup .here).value.rows
                                (env'.lookup .here).value.rows * Cs[j]'hjCs ≤
                                (env.lookup .here).bound * Cs[j]'hjCs :=
                              Nat.mul_le_mul_right _ hdist
                            exact Nat.le_trans
                              (sumInt64ColAt_singleton_l1_le_mul
                                (env.lookup .here).value (env'.lookup .here).value
                                (Cs[j]'hjCs) hmaxRows hmaxRows' hfitDf hfitDf')
                              hmul
            · simp only [hcolsLen, dite_false] at happly₁; simp at happly₁
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

end PrivJail
