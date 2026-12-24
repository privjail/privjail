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

import PrivJail.Raw.Pandas.Basic
import PrivJail.Raw.Pandas.Primitive
import PrivJail.Raw.Pandas.Derived
import PrivJail.Raw.Pandas.Proofs.Derived
import PrivJail.Raw.Pandas.Validity
import PrivJail.Raw.Pandas.Proofs.Model
import PrivJail.Raw.Pandas.Proofs.Primitive
import PrivJail.Int64

/-!
  Raw DataFrame proofs layer: theorem-heavy material. Proofs may
  import Basic / Primitive / Derived but no rule / template content.

  Primitive structural contracts are imported from
  `Proofs/Primitive.lean`. This file contains the mathematical bridges
  for fixed-width arithmetic, clipping, aggregation, and structural
  DataFrame operations.
-/

namespace PrivJail
/-! Positional Series correspondence proofs. Executable compositions remain in Derived. -/

namespace RawSeries

@[simp] theorem addIntSeries_values (s1 s2 : RawSeries) :
    (s1.addIntSeries s2).values =
      .int64 (s1.values.toInt64List.zipWith (fun x y => x + y) s2.values.toInt64List) := by
  cases s1 with
  | mk v1 i1 n1 =>
    cases s2 with
    | mk v2 i2 n2 =>
      cases v1 <;> cases v2 <;>
        unfold addIntSeries
      all_goals simp only [takeRows, takeValues, withInt64Values,
        addIntSeriesArray, RawSeriesValues.toInt64List, RawSeriesValues.length]
      all_goals
        first
        | (congr 1; exact List.zipWith_eq_zipWith_take_min.symm)
        | simp only [List.zipWith_nil_right, List.zipWith_nil_left]

@[simp] theorem addIntSeries_toRawValues (s1 s2 : RawSeries) :
    (s1.addIntSeries s2).toRawValues =
      (s1.values.toInt64List.zipWith (fun x y => x + y) s2.values.toInt64List).map RawValue.int64 := by
  rw [RawSeries.toRawValues_eq, addIntSeries_values]
  rfl

@[simp] theorem subIntSeries_values (s1 s2 : RawSeries) :
    (s1.subIntSeries s2).values =
      .int64 (s1.values.toInt64List.zipWith (fun x y => x - y) s2.values.toInt64List) := by
  cases s1 with
  | mk v1 i1 n1 =>
    cases s2 with
    | mk v2 i2 n2 =>
      cases v1 <;> cases v2 <;>
        unfold subIntSeries
      all_goals simp only [takeRows, takeValues, withInt64Values,
        subIntSeriesArray, RawSeriesValues.toInt64List, RawSeriesValues.length]
      all_goals
        first
        | (congr 1; exact List.zipWith_eq_zipWith_take_min.symm)
        | simp only [List.zipWith_nil_right, List.zipWith_nil_left]

@[simp] theorem subIntSeries_toRawValues (s1 s2 : RawSeries) :
    (s1.subIntSeries s2).toRawValues =
      (s1.values.toInt64List.zipWith (fun x y => x - y) s2.values.toInt64List).map RawValue.int64 := by
  rw [RawSeries.toRawValues_eq, subIntSeries_values]
  rfl

@[simp] theorem mulIntSeries_values (s1 s2 : RawSeries) :
    (s1.mulIntSeries s2).values =
      .int64 (s1.values.toInt64List.zipWith (fun x y => x * y) s2.values.toInt64List) := by
  cases s1 with
  | mk v1 i1 n1 =>
    cases s2 with
    | mk v2 i2 n2 =>
      cases v1 <;> cases v2 <;>
        unfold mulIntSeries
      all_goals simp only [takeRows, takeValues, withInt64Values,
        mulIntSeriesArray, RawSeriesValues.toInt64List, RawSeriesValues.length]
      all_goals
        first
        | (congr 1; exact List.zipWith_eq_zipWith_take_min.symm)
        | simp only [List.zipWith_nil_right, List.zipWith_nil_left]

@[simp] theorem mulIntSeries_toRawValues (s1 s2 : RawSeries) :
    (s1.mulIntSeries s2).toRawValues =
      (s1.values.toInt64List.zipWith (fun x y => x * y) s2.values.toInt64List).map RawValue.int64 := by
  rw [RawSeries.toRawValues_eq, mulIntSeries_values]
  rfl

@[simp] theorem floorDivIntSeries_values (s1 s2 : RawSeries)
    (hden : ∀ d ∈ s2.values.toInt64List, d ≠ 0) :
    (s1.floorDivIntSeries s2 hden).values =
      .int64 (s1.values.toInt64List.zipWith (fun x y => Int64.ofInt (Int.fdiv x.toInt y.toInt)) s2.values.toInt64List) := by
  cases s1 with
  | mk v1 i1 n1 =>
    cases s2 with
    | mk v2 i2 n2 =>
      cases v1 <;> cases v2 <;>
        unfold floorDivIntSeries
      all_goals simp only [takeRows, takeValues, withInt64Values,
        floorDivIntSeriesArray, RawSeriesValues.toInt64List, RawSeriesValues.length]
      all_goals
        first
        | (congr 1; exact List.zipWith_eq_zipWith_take_min.symm)
        | simp only [List.zipWith_nil_right, List.zipWith_nil_left]

@[simp] theorem floorDivIntSeries_toRawValues (s1 s2 : RawSeries)
    (hden : ∀ d ∈ s2.values.toInt64List, d ≠ 0) :
    (s1.floorDivIntSeries s2 hden).toRawValues =
      (s1.values.toInt64List.zipWith (fun x y => Int64.ofInt (Int.fdiv x.toInt y.toInt)) s2.values.toInt64List).map RawValue.int64 := by
  rw [RawSeries.toRawValues_eq, floorDivIntSeries_values]
  rfl

@[simp] theorem ltIntSeries_values (s1 s2 : RawSeries) :
    (s1.ltIntSeries s2).values =
      .bool (s1.values.toInt64List.zipWith (fun x y => decide (x < y)) s2.values.toInt64List) := by
  cases s1 with
  | mk v1 i1 n1 =>
    cases s2 with
    | mk v2 i2 n2 =>
      cases v1 <;> cases v2 <;>
        unfold ltIntSeries
      all_goals simp only [takeRows, takeValues, withBoolValues,
        ltIntSeriesArray, RawSeriesValues.toInt64List, RawSeriesValues.length]
      all_goals
        first
        | (congr 1; exact List.zipWith_eq_zipWith_take_min.symm)
        | simp only [List.zipWith_nil_right, List.zipWith_nil_left]

@[simp] theorem ltIntSeries_toRawValues (s1 s2 : RawSeries) :
    (s1.ltIntSeries s2).toRawValues =
      (s1.values.toInt64List.zipWith (fun x y => decide (x < y)) s2.values.toInt64List).map RawValue.bool := by
  rw [RawSeries.toRawValues_eq, ltIntSeries_values]
  rfl

@[simp] theorem leIntSeries_values (s1 s2 : RawSeries) :
    (s1.leIntSeries s2).values =
      .bool (s1.values.toInt64List.zipWith (fun x y => decide (x ≤ y)) s2.values.toInt64List) := by
  cases s1 with
  | mk v1 i1 n1 =>
    cases s2 with
    | mk v2 i2 n2 =>
      cases v1 <;> cases v2 <;>
        unfold leIntSeries
      all_goals simp only [takeRows, takeValues, withBoolValues,
        leIntSeriesArray, RawSeriesValues.toInt64List, RawSeriesValues.length]
      all_goals
        first
        | (congr 1; exact List.zipWith_eq_zipWith_take_min.symm)
        | simp only [List.zipWith_nil_right, List.zipWith_nil_left]

@[simp] theorem leIntSeries_toRawValues (s1 s2 : RawSeries) :
    (s1.leIntSeries s2).toRawValues =
      (s1.values.toInt64List.zipWith (fun x y => decide (x ≤ y)) s2.values.toInt64List).map RawValue.bool := by
  rw [RawSeries.toRawValues_eq, leIntSeries_values]
  rfl

@[simp] theorem gtIntSeries_values (s1 s2 : RawSeries) :
    (s1.gtIntSeries s2).values =
      .bool (s1.values.toInt64List.zipWith (fun x y => decide (x > y)) s2.values.toInt64List) := by
  cases s1 with
  | mk v1 i1 n1 =>
    cases s2 with
    | mk v2 i2 n2 =>
      cases v1 <;> cases v2 <;>
        unfold gtIntSeries
      all_goals simp only [takeRows, takeValues, withBoolValues,
        gtIntSeriesArray, RawSeriesValues.toInt64List, RawSeriesValues.length]
      all_goals
        first
        | (congr 1; exact List.zipWith_eq_zipWith_take_min.symm)
        | simp only [List.zipWith_nil_right, List.zipWith_nil_left]

@[simp] theorem gtIntSeries_toRawValues (s1 s2 : RawSeries) :
    (s1.gtIntSeries s2).toRawValues =
      (s1.values.toInt64List.zipWith (fun x y => decide (x > y)) s2.values.toInt64List).map RawValue.bool := by
  rw [RawSeries.toRawValues_eq, gtIntSeries_values]
  rfl

@[simp] theorem geIntSeries_values (s1 s2 : RawSeries) :
    (s1.geIntSeries s2).values =
      .bool (s1.values.toInt64List.zipWith (fun x y => decide (x ≥ y)) s2.values.toInt64List) := by
  cases s1 with
  | mk v1 i1 n1 =>
    cases s2 with
    | mk v2 i2 n2 =>
      cases v1 <;> cases v2 <;>
        unfold geIntSeries
      all_goals simp only [takeRows, takeValues, withBoolValues,
        geIntSeriesArray, RawSeriesValues.toInt64List, RawSeriesValues.length]
      all_goals
        first
        | (congr 1; exact List.zipWith_eq_zipWith_take_min.symm)
        | simp only [List.zipWith_nil_right, List.zipWith_nil_left]

@[simp] theorem geIntSeries_toRawValues (s1 s2 : RawSeries) :
    (s1.geIntSeries s2).toRawValues =
      (s1.values.toInt64List.zipWith (fun x y => decide (x ≥ y)) s2.values.toInt64List).map RawValue.bool := by
  rw [RawSeries.toRawValues_eq, geIntSeries_values]
  rfl

@[simp] theorem eqIntSeries_values (s1 s2 : RawSeries) :
    (s1.eqIntSeries s2).values =
      .bool (s1.values.toInt64List.zipWith (fun x y => decide (x = y)) s2.values.toInt64List) := by
  cases s1 with
  | mk v1 i1 n1 =>
    cases s2 with
    | mk v2 i2 n2 =>
      cases v1 <;> cases v2 <;>
        unfold eqIntSeries
      all_goals simp only [takeRows, takeValues, withBoolValues,
        eqIntSeriesArray, RawSeriesValues.toInt64List, RawSeriesValues.length]
      all_goals
        first
        | (congr 1; exact List.zipWith_eq_zipWith_take_min.symm)
        | simp only [List.zipWith_nil_right, List.zipWith_nil_left]

@[simp] theorem eqIntSeries_toRawValues (s1 s2 : RawSeries) :
    (s1.eqIntSeries s2).toRawValues =
      (s1.values.toInt64List.zipWith (fun x y => decide (x = y)) s2.values.toInt64List).map RawValue.bool := by
  rw [RawSeries.toRawValues_eq, eqIntSeries_values]
  rfl

@[simp] theorem neIntSeries_values (s1 s2 : RawSeries) :
    (s1.neIntSeries s2).values =
      .bool (s1.values.toInt64List.zipWith (fun x y => decide (x ≠ y)) s2.values.toInt64List) := by
  cases s1 with
  | mk v1 i1 n1 =>
    cases s2 with
    | mk v2 i2 n2 =>
      cases v1 <;> cases v2 <;>
        unfold neIntSeries
      all_goals simp only [takeRows, takeValues, withBoolValues,
        neIntSeriesArray, RawSeriesValues.toInt64List, RawSeriesValues.length]
      all_goals
        first
        | (congr 1; exact List.zipWith_eq_zipWith_take_min.symm)
        | simp only [List.zipWith_nil_right, List.zipWith_nil_left]

@[simp] theorem neIntSeries_toRawValues (s1 s2 : RawSeries) :
    (s1.neIntSeries s2).toRawValues =
      (s1.values.toInt64List.zipWith (fun x y => decide (x ≠ y)) s2.values.toInt64List).map RawValue.bool := by
  rw [RawSeries.toRawValues_eq, neIntSeries_values]
  rfl

@[simp] theorem andBoolSeries_values (s1 s2 : RawSeries) :
    (s1.andBoolSeries s2).values =
      .bool (s1.values.toBoolList.zipWith (fun x y => x && y) s2.values.toBoolList) := by
  cases s1 with
  | mk v1 i1 n1 =>
    cases s2 with
    | mk v2 i2 n2 =>
      cases v1 <;> cases v2 <;>
        unfold andBoolSeries
      all_goals simp only [takeRows, takeValues, withBoolValues,
        andBoolSeriesArray, RawSeriesValues.toBoolList, RawSeriesValues.length]
      all_goals
        first
        | (congr 1; exact List.zipWith_eq_zipWith_take_min.symm)
        | simp only [List.zipWith_nil_right, List.zipWith_nil_left]

@[simp] theorem andBoolSeries_toRawValues (s1 s2 : RawSeries) :
    (s1.andBoolSeries s2).toRawValues =
      (s1.values.toBoolList.zipWith (fun x y => x && y) s2.values.toBoolList).map RawValue.bool := by
  rw [RawSeries.toRawValues_eq, andBoolSeries_values]
  rfl

@[simp] theorem orBoolSeries_values (s1 s2 : RawSeries) :
    (s1.orBoolSeries s2).values =
      .bool (s1.values.toBoolList.zipWith (fun x y => x || y) s2.values.toBoolList) := by
  cases s1 with
  | mk v1 i1 n1 =>
    cases s2 with
    | mk v2 i2 n2 =>
      cases v1 <;> cases v2 <;>
        unfold orBoolSeries
      all_goals simp only [takeRows, takeValues, withBoolValues,
        orBoolSeriesArray, RawSeriesValues.toBoolList, RawSeriesValues.length]
      all_goals
        first
        | (congr 1; exact List.zipWith_eq_zipWith_take_min.symm)
        | simp only [List.zipWith_nil_right, List.zipWith_nil_left]

@[simp] theorem orBoolSeries_toRawValues (s1 s2 : RawSeries) :
    (s1.orBoolSeries s2).toRawValues =
      (s1.values.toBoolList.zipWith (fun x y => x || y) s2.values.toBoolList).map RawValue.bool := by
  rw [RawSeries.toRawValues_eq, orBoolSeries_values]
  rfl

end RawSeries


/-! ### Fixed-width DataFrame bridges -/

private theorem foldl_add_eq_add_sum_int {α : Type*} (f : α → ℤ)
    (xs : List α) (acc : ℤ) :
    xs.foldl (fun acc x => acc + f x) acc = acc + (xs.map f).sum := by
  induction xs generalizing acc with
  | nil => simp
  | cons x xs ih =>
      simp [List.foldl, ih]
      ring

theorem sumInt64ColAt_foldl_eq_sum (j : ℕ) (rows : List RawRow) :
    rows.foldl (fun acc row => acc + match row[j]? with
       | some (.int64 n) => n.toInt | _ => 0) (0 : ℤ)
    = (rows.map (RawRow.cellInt j)).sum := by
  have h := foldl_add_eq_add_sum_int (α := RawRow) (RawRow.cellInt j) rows 0
  show rows.foldl (fun acc row => acc + RawRow.cellInt j row) 0
       = (rows.map (RawRow.cellInt j)).sum
  rw [h]; ring

theorem sumInt64ColAt_eq_ofInt_sum (j : ℕ) (rows : List RawRow) :
    RawDataFrame.sumInt64ColAt j rows
    = Int64.ofInt ((rows.map (RawRow.cellInt j)).sum) := by
  unfold RawDataFrame.sumInt64ColAt
  congr 1
  exact sumInt64ColAt_foldl_eq_sum j rows

theorem sumInt64ColAt_toInt_of_in_range (j : ℕ) (rows : List RawRow)
    (hfit : ((rows.map (RawRow.cellInt j)).sum).natAbs ≤
      Int64.maxValue.toInt.natAbs) :
    (RawDataFrame.sumInt64ColAt j rows).toInt =
      (rows.map (RawRow.cellInt j)).sum := by
  rw [sumInt64ColAt_eq_ofInt_sum]
  exact Int64.toInt_ofInt_of_natAbs_le hfit

namespace SeriesPrim

theorem labelAtOrLast_mem : ∀ {labels : List Float} (i : Nat),
    labels ≠ [] → labelAtOrLast labels i ∈ labels
  | [], _, h => by contradiction
  | [x], _, _ => by simp [labelAtOrLast]
  | x :: y :: ys, 0, _ => by simp [labelAtOrLast]
  | x :: y :: ys, i + 1, h => by
      have htail : y :: ys ≠ [] := by simp
      have hmem := labelAtOrLast_mem (labels := y :: ys) i htail
      simp [labelAtOrLast, hmem]

theorem labelFloatBits_mem {labels : List Float} (i : UInt64)
    (hlabels : labels ≠ []) :
    labelFloatBits labels i ∈ labels.map floatBits := by
  unfold labelFloatBits
  exact List.mem_map.mpr ⟨labelAtOrLast labels i.toNat,
    labelAtOrLast_mem (labels := labels) i.toNat hlabels, rfl⟩

/-! ### Int64 clip proof bridges -/

/-- Per-cell `[lo, hi]` bound for `clipInt64`, lifted through
    `Int64.toInt` so it can feed `IntDomain.contains_interval`. The
    only Int → ℤ bridge in the clip soundness path. -/
theorem clipInt64_toInt_mem_interval
    {lo hi n : Int64} (h : lo ≤ hi) :
    lo.toInt ≤ (if n < lo then lo else if hi < n then hi else n).toInt ∧
    (if n < lo then lo else if hi < n then hi else n).toInt ≤ hi.toInt := by
  have hLe : lo.toInt ≤ hi.toInt := Int64.le_iff_toInt_le.mp h
  by_cases h1 : n < lo
  · rw [if_pos h1]
    exact ⟨Int.le_refl _, hLe⟩
  · rw [if_neg h1]
    by_cases h2 : hi < n
    · rw [if_pos h2]
      exact ⟨hLe, Int.le_refl _⟩
    · rw [if_neg h2]
      exact ⟨Int64.le_iff_toInt_le.mp (Int64.not_lt.mp h1),
             Int64.le_iff_toInt_le.mp (Int64.not_lt.mp h2)⟩

/-- The clamp's magnitude is bounded by the endpoint magnitudes:
    feeds the quantize output's `linf` domain fact. -/
theorem clipInt64_cell_natAbs_le {lo hi n : Int64} (h : lo ≤ hi) :
    (if n < lo then lo else if hi < n then hi else n).toInt.natAbs
      ≤ max lo.toInt.natAbs hi.toInt.natAbs := by
  obtain ⟨h1, h2⟩ := clipInt64_toInt_mem_interval (n := n) h
  omega

end SeriesPrim

namespace RawDataFrame

/-! ### Stable sort correspondence

The executable sort boundary remains in `Primitive.lean`; these length,
membership, shape, and sensitivity proofs belong to this module. -/

private theorem filter_zip_length {α β γ : Type} [DecidableEq β]
    (key : α → β) (labels : List γ) (xs : List α)
    (hlen : labels.length = xs.length) (target : β) :
    ((labels.zip xs).filter (fun pair => decide (key pair.2 = target))).length =
      (xs.filter (fun x => decide (key x = target))).length := by
  induction labels generalizing xs with
  | nil =>
      cases xs <;> simp_all
  | cons label labels ih =>
      cases xs with
      | nil => simp_all
      | cons x xs =>
          have htail : labels.length = xs.length := by simpa using hlen
          by_cases hx : key x = target
          · simp [List.zip, List.zipWith, List.filter, hx]
            simpa [List.zip] using ih xs htail
          · simp [List.zip, List.zipWith, List.filter, hx]
            simpa [List.zip] using ih xs htail

private theorem bucketBy_zip_length {α β γ : Type} [DecidableEq β]
    (targets : List β) (key : α → β) (labels : List γ) (xs : List α)
    (hlen : labels.length = xs.length) :
    (bucketBy targets (fun pair : γ × α => key pair.2) (labels.zip xs)).length =
      (bucketBy targets key xs).length := by
  induction targets generalizing labels xs with
  | nil => simp [bucketBy]
  | cons target targets ih =>
      simp only [bucketBy, List.flatMap_cons, List.length_append]
      rw [filter_zip_length key labels xs hlen target]
      have hflat_len :
          (List.flatMap (fun t => (labels.zip xs).filter
            (fun pair => decide (key pair.2 = t))) targets).length =
          (List.flatMap (fun t => xs.filter (fun x => decide (key x = t))) targets).length := by
        have htail_len :
            (List.flatMap (fun t => (labels.zip xs).filter
              (fun pair => decide (key pair.2 = t))) targets).length =
            (List.flatMap (fun t => xs.filter (fun x => decide (key x = t))) targets).length := by
          simpa only [bucketBy] using ih labels xs hlen
        exact htail_len
      rw [hflat_len]

private theorem sortIndexByInt64Targets_length
    (i : ℕ) (targets : List ℤ) (df : RawDataFrame)
    (heff : df.effectiveIndex.length = df.rows.length) :
    (sortIndexByInt64Targets i targets df).length =
      (sortRowsByInt64Targets i targets df).length := by
  simp only [sortIndexByInt64Targets, sortRowsByInt64Targets, List.length_map]
  exact bucketBy_zip_length targets (fun row => (RawRow.colInt64 i row).toInt)
    df.effectiveIndex df.rows heff

theorem sortValuesByInt64Targets_indexValid
    (targets : List ℤ) (col : String) (df : RawDataFrame)
    (hdf : IndexValid df) :
    IndexValid (df.sortValuesByInt64Targets targets col) := by
  unfold sortValuesByInt64Targets sortValuesByInt64TargetsModel
  cases hidx : df.columns.idxOf? col with
  | some i =>
    right
    have heff : df.effectiveIndex.length = df.rows.length := by
      unfold effectiveIndex
      split
      · simp [rangeIndex]
      · exact hdf.resolve_left (by simpa using ‹¬df.index.isEmpty›)
    rw [sortIndexByInt64Targets_length i targets df heff]
  | none => exact hdf

@[simp] theorem sortValuesByInt64Targets_columns
    (targets : List ℤ) (col : String) (df : RawDataFrame) :
    (df.sortValuesByInt64Targets targets col).columns = df.columns := by
  unfold sortValuesByInt64Targets sortValuesByInt64TargetsModel
  split <;> rfl

theorem mem_of_mem_sortRowsByInt64Targets {df : RawDataFrame} {i : ℕ}
    {targets : List ℤ} {row : RawRow}
    (h : row ∈ sortRowsByInt64Targets i targets df) : row ∈ df.rows := by
  exact mem_of_mem_bucketBy h

theorem mem_of_mem_sortValuesByInt64Targets {df : RawDataFrame} {targets : List ℤ}
    {col : String} {row : RawRow}
    (h : row ∈ (df.sortValuesByInt64Targets targets col).rows) : row ∈ df.rows := by
  unfold sortValuesByInt64Targets sortValuesByInt64TargetsModel at h
  split at h
  · exact mem_of_mem_sortRowsByInt64Targets (i := _) (targets := targets) h
  · exact h

theorem sortRowsByInt64Targets_length_le
    (i : ℕ) (targets : List ℤ) (hnodup : targets.Nodup) (df : RawDataFrame) :
    (sortRowsByInt64Targets i targets df).length ≤ df.rows.length := by
  simpa [sortRowsByInt64Targets] using
    bucketBy_length_le targets hnodup (fun row => (RawRow.colInt64 i row).toInt) df.rows

theorem sortValuesByInt64Targets_rows_length_le
    (targets : List ℤ) (hnodup : targets.Nodup) (col : String) (df : RawDataFrame) :
    (df.sortValuesByInt64Targets targets col).rows.length ≤ df.rows.length := by
  unfold sortValuesByInt64Targets sortValuesByInt64TargetsModel
  split
  · exact sortRowsByInt64Targets_length_le _ targets hnodup df
  · exact Nat.le_refl _

theorem sortRowsByInt64Targets_lcs_le
    (i : ℕ) (targets : List ℤ) (hnodup : targets.Nodup)
    (rows rows' : List RawRow) :
    Metric.lcs.dist
      (bucketBy targets (fun row => (RawRow.colInt64 i row).toInt) rows)
      (bucketBy targets (fun row => (RawRow.colInt64 i row).toInt) rows')
      ≤ Metric.lcs.dist rows rows' :=
  lcsDist_bucketBy_le targets hnodup (fun row => (RawRow.colInt64 i row).toInt) rows rows'

theorem sortValuesByInt64Targets_lcs_le
    (targets : List ℤ) (hnodup : targets.Nodup) {col : String}
    {df df' : RawDataFrame} (hcol : df.columns = df'.columns) :
    Metric.lcs.dist
      (df.sortValuesByInt64Targets targets col).rows
      (df'.sortValuesByInt64Targets targets col).rows
      ≤ Metric.lcs.dist df.rows df'.rows := by
  unfold sortValuesByInt64Targets sortValuesByInt64TargetsModel
  rw [← hcol]
  split
  · exact sortRowsByInt64Targets_lcs_le _ targets hnodup df.rows df'.rows
  · exact Nat.le_refl _

/-! ### Mask-row structural proof bridges -/

/-- Masking only drops rows, so the result's length is at most the
    input's length. Used by `maskDataFrameRule`'s `metadata_sound`
    (specifically its `MetadataComponent.SizeValid` component) to lift `recordsCappedBy`
    through the filter. -/
theorem maskRows_length_le (df : RawDataFrame) (bs : List Bool) :
    (df.maskRows bs).rows.length ≤ df.rows.length := by
  simp only [maskRows_rows]
  refine Nat.le_trans (List.length_filterMap_le _ _) ?_
  simp [List.length_zip]

/-- `maskRows` produces a sublist of the input rows. Used by
    `maskUserDataFrameRule.metadata_sound` to lift `userBoundedBatch`
    through the mask (sublist preserves per-user counts). -/
theorem maskRows_sublist (df : RawDataFrame) (bs : List Bool) :
    (df.maskRows bs).rows.Sublist df.rows := by
  simp only [maskRows_rows]
  -- `(rows.zip bs).filterMap g` where `g (r,b) = if b then some r else none`
  -- is a sublist of `rows` (zip preserves order, filterMap drops).
  induction df.rows generalizing bs with
  | nil => simp
  | cons r rest ih =>
      cases bs with
      | nil => simp
      | cons b bs' =>
          simp only [List.zip_cons_cons, List.filterMap_cons]
          by_cases hb : b = true
          · -- when b = true the head of filterMap is `some r`
            rw [if_pos hb]
            exact List.Sublist.cons_cons r (ih bs')
          · -- when b ≠ true the head of filterMap is `none`
            rw [if_neg hb]
            exact List.Sublist.cons r (ih bs')

/-- Bridge: when the mask is a row-wise predicate `bs = rows.map f`, the
    mask result equals `rows.filter f`. Used by
    `maskUserDataFrameRule.bound_sound` proof to apply
    `userBatchRows_filter_le` (which works on `.filter f` directly).

    `f` is the same predicate on both runs. This shared predicate is the
    provenance condition needed to compare the two filtered record
    sequences pointwise. -/
theorem maskRows_predicate_rows (df : RawDataFrame) (f : RawRow → Bool) :
    (df.maskRows (df.rows.map f)).rows = df.rows.filter f := by
  simp only [maskRows_rows]
  -- (df.rows.zip (df.rows.map f)).filterMap (·.2 ? some ·.1 : none) = df.rows.filter f
  induction df.rows with
  | nil => rfl
  | cons x rest ih =>
      simp only [List.map_cons, List.zip_cons_cons, List.filterMap_cons, List.filter_cons]
      by_cases hf : f x
      · simp [hf, ih]
      · simp [hf, ih]

end RawDataFrame
/-! ### `RawSeries.valueCountsByTargets`

The safe composition `(value_counts).reindex(targets, 0).astype(int64)`.
The bridge theorem below connects the composition-shaped raw operation
back to the compact `catHistInt64` form used by the sensitivity proof. -/

private theorem RawValue.count_eq_catCount (t : RawValue) (xs : List RawValue) :
    xs.count t = catCount t xs := by
  unfold catCount
  rw [List.count_eq_length_filter]
  congr with x

theorem RawSeries.valueCountsByTargets_lookup_eq_count
    (xs distinct : List RawValue) (t : RawValue)
    (hmem : t ∈ distinct ↔ t ∈ xs) :
    (match (distinct.map RawValue.toRawIndex).idxOf? t.toRawIndex with
     | some i => (distinct.map (fun v => Int64.ofNat (xs.count v)))[i]?.getD 0
     | none => 0)
      = Int64.ofNat (xs.count t) := by
  by_cases ht : t ∈ distinct
  · have hIdxSome :
        ∃ i, (distinct.map RawValue.toRawIndex).idxOf? t.toRawIndex = some i := by
      have htmap : t.toRawIndex ∈ distinct.map RawValue.toRawIndex :=
        List.mem_map.mpr ⟨t, ht, rfl⟩
      by_cases hidx : (distinct.map RawValue.toRawIndex).idxOf? t.toRawIndex = none
      · exact False.elim ((List.idxOf?_eq_none_iff.mp hidx) htmap)
      · cases h : (distinct.map RawValue.toRawIndex).idxOf? t.toRawIndex with
        | none => exact False.elim (hidx h)
        | some i => exact ⟨i, by simp⟩
    rcases hIdxSome with ⟨i, hi⟩
    rw [hi]
    rcases (List.idxOf?_eq_some_iff.mp hi) with ⟨hilt, hgetIndex, _hfirst⟩
    have hgetIndex? :
        (distinct.map RawValue.toRawIndex)[i]? = some t.toRawIndex := by
      rw [List.getElem?_eq_getElem hilt]
      exact congrArg some hgetIndex
    rw [List.getElem?_map] at hgetIndex?
    have hgetDistinct? : distinct[i]? = some t := by
      cases hgetDistinct : distinct[i]? with
      | none => simp [hgetDistinct] at hgetIndex?
      | some v =>
          simp [hgetDistinct] at hgetIndex?
          exact congrArg some (RawValue.toRawIndex_injective hgetIndex?)
    have hgetCounts :
        (distinct.map (fun v => Int64.ofNat (xs.count v)))[i]? =
          some (Int64.ofNat (xs.count t)) := by
      rw [List.getElem?_map, hgetDistinct?]
      rfl
    simp [hgetCounts]
  · have htmap_not : t.toRawIndex ∉ distinct.map RawValue.toRawIndex := by
      intro hm
      rcases List.mem_map.mp hm with ⟨v, hv, hv_eq⟩
      have hv_t : v = t := RawValue.toRawIndex_injective hv_eq
      exact ht (by simpa [hv_t] using hv)
    have hiNone : (distinct.map RawValue.toRawIndex).idxOf? t.toRawIndex = none :=
      List.idxOf?_eq_none_iff.mpr htmap_not
    rw [hiNone]
    have ht_not_xs : t ∉ xs := by
      intro hx
      exact ht (hmem.mpr hx)
    simp [List.count_eq_zero_of_not_mem ht_not_xs]

private theorem RawSeries.valueCountsByTargets_lookup_dedup_eq_catCount
    (xs : List RawValue) (t : RawValue) :
    (match ((firstOccurrences xs).map RawValue.toRawIndex).idxOf? t.toRawIndex with
     | some i =>
        (Option.map (fun v => Int64.ofNat (xs.count v)) (firstOccurrences xs)[i]?).getD 0
     | none => 0)
      = Int64.ofNat (catCount t xs) := by
  rw [← RawValue.count_eq_catCount]
  simpa [List.getElem?_map] using
    RawSeries.valueCountsByTargets_lookup_eq_count xs (firstOccurrences xs) t (by simp)

theorem RawSeries.valueCountsByTargets_lookup_dedup_map_eq_catHistInt64
    (targets xs : List RawValue) :
    targets.map (fun t =>
      match ((firstOccurrences xs).map RawValue.toRawIndex).idxOf? t.toRawIndex with
      | some i =>
          (Option.map (fun v => Int64.ofNat (xs.count v))
            (firstOccurrences xs)[i]?).getD 0
      | none => 0) =
        catHistInt64 targets xs := by
  unfold catHistInt64 catHist
  rw [List.map_map]
  apply List.map_congr_left
  intro t _ht
  exact RawSeries.valueCountsByTargets_lookup_dedup_eq_catCount xs t

theorem RawSeries.valueCountsByTargets_eq_catHistInt64_form
    (targets : List RawValue) (s : RawSeries) :
    s.valueCountsByTargets targets =
      { values := .int64 (catHistInt64 targets s.toRawValues),
        index := targets.map RawValue.toRawIndex,
        name := some "count" } := by
  unfold RawSeries.valueCountsByTargets RawSeries.astypeInt64FromInt64
    RawSeries.reindexByRawValues RawSeries.valueCounts RawSeries.forgetCategories
    RawSeries.valueCountsObserved RawSeries.astypeInt64FromInt64Model
    RawSeries.reindexByRawValuesModel RawSeries.valueCountsObservedModel
  cases s with
  | mk vals idx name =>
      let xsRaw := vals.toRawValues
      cases vals <;> by_cases hxs : xsRaw = []
      all_goals
        simpa [xsRaw, hxs, RawSeries.effectiveIndex] using
          RawSeries.valueCountsByTargets_lookup_dedup_map_eq_catHistInt64 targets xsRaw

@[simp] theorem RawSeries.valueCountsByTargets_values
    (targets : List RawValue) (s : RawSeries) :
    (s.valueCountsByTargets targets).values =
      .int64 (catHistInt64 targets s.toRawValues) := by
  rw [RawSeries.valueCountsByTargets_eq_catHistInt64_form]

@[simp] theorem RawSeries.valueCountsByTargets_index
    (targets : List RawValue) (s : RawSeries) :
    (s.valueCountsByTargets targets).index = targets.map RawValue.toRawIndex := by
  rw [RawSeries.valueCountsByTargets_eq_catHistInt64_form]

@[simp] theorem RawSeries.valueCountsByTargets_name
    (targets : List RawValue) (s : RawSeries) :
    (s.valueCountsByTargets targets).name = some "count" := by
  rw [RawSeries.valueCountsByTargets_eq_catHistInt64_form]

@[simp] theorem RawSeries.valueCountsByTargets_toRawValues
    (targets : List RawValue) (s : RawSeries) :
    (s.valueCountsByTargets targets).toRawValues =
      (catHistInt64 targets s.toRawValues).map RawValue.int64 := by
  rw [RawSeries.valueCountsByTargets_eq_catHistInt64_form]
  rfl

/-- Raw-pandas L1 bridge: per-cell count L1 distance between two
    `valueCountsByTargets`-outputs is bounded by the input `lcsDist`
    when targets are `Nodup` and the cells fit in `Int64`. Reuses the
    generic `catHistInt64_l1_le_lcsDist` from `Metric/List.lean`. -/
theorem RawSeries.valueCountsByTargets_l1_le_lcsDist
    (targets : List RawValue) (hnodup : targets.Nodup)
    (s s' : RawSeries)
    (hs  : s.toRawValues.length < 2^63)
    (hs' : s'.toRawValues.length < 2^63) :
    Metric.l1Int64List.dist
      ((s.valueCountsByTargets targets).toInt64List)
      ((s'.valueCountsByTargets targets).toInt64List)
      ≤ Metric.lcs.dist s.toRawValues s'.toRawValues := by
  rw [RawSeries.valueCountsByTargets_eq_catHistInt64_form targets s,
    RawSeries.valueCountsByTargets_eq_catHistInt64_form targets s']
  show Metric.l1Int64List.dist
      (catHistInt64 targets s.toRawValues)
      (catHistInt64 targets s'.toRawValues)
    ≤ _
  exact catHistInt64_l1_le_lcsDist _ hnodup _ _ hs hs'

end PrivJail
