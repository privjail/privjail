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
import PrivJail.PrivTerm.DataFrame
import PrivJail.Raw.Pandas.Proofs
import PrivJail.Rules.Extra.Impls
import PrivJail.Rules.Series.Proofs.Crosstab

noncomputable section

namespace PrivJail

namespace Extra

private theorem zip_take_right_extra {α β : Type} (xs : List α) (ys : List β)
    (h : xs.length ≤ ys.length) :
    xs.zip (ys.take xs.length) = xs.zip ys := by
  induction xs generalizing ys with
  | nil => simp
  | cons x xs ih =>
      cases ys with
      | nil => simp at h
      | cons y ys =>
          have htail : xs.length ≤ ys.length := by simpa using h
          simp [ih ys htail]

private theorem zip_take_left_extra {α β : Type} (xs : List α) (ys : List β)
    (h : ys.length ≤ xs.length) :
    (xs.take ys.length).zip ys = xs.zip ys := by
  induction ys generalizing xs with
  | nil => simp
  | cons y ys ih =>
      cases xs with
      | nil => simp at h
      | cons x xs =>
          have htail : ys.length ≤ xs.length := by simpa using h
          simp [ih xs htail]

private theorem zip_take_min_extra {α β : Type} (xs : List α) (ys : List β) :
    (xs.take (min xs.length ys.length)).zip
        (ys.take (min xs.length ys.length)) = xs.zip ys := by
  induction xs generalizing ys with
  | nil => simp
  | cons x xs ih =>
      cases ys with
      | nil => simp
      | cons y ys =>
          by_cases h : xs.length ≤ ys.length
          · simpa [Nat.min_eq_left h] using
              congrArg (fun zs => (x, y) :: zs) (zip_take_right_extra xs ys h)
          · have h' : ys.length ≤ xs.length := Nat.le_of_lt (Nat.lt_of_not_ge h)
            simpa [Nat.min_eq_right h'] using
              congrArg (fun zs => (x, y) :: zs) (zip_take_left_extra xs ys h')

private theorem takeRows_toRawValues_extra (k : ℕ) (s : RawSeries) :
    (s.takeRows k).toRawValues = s.toRawValues.take k := by
  cases s with
  | mk values index name =>
      cases values <;>
        simp [RawSeries.takeRows, RawSeries.takeValues,
          RawSeriesValues.toRawValues]

/-- Sum of squared nonnegative class counts is bounded by the square of
the row total. This is the arithmetic invariant `S ≤ n²` used by the
DiffPID3 Gini insertion proof. -/
theorem sum_sq_le_sum_sq (counts : List ℕ) :
    (counts.map (fun x => x * x)).sum ≤ counts.sum * counts.sum := by
  induction counts with
  | nil => simp
  | cons hd tl ih =>
      simp only [List.map_cons, List.sum_cons]
      calc
        hd * hd + (tl.map (fun x => x * x)).sum
            ≤ hd * hd + tl.sum * tl.sum := Nat.add_le_add_left ih _
        _ ≤ hd * hd + (2 * hd * tl.sum + tl.sum * tl.sum) := by omega
        _ = (hd + tl.sum) * (hd + tl.sum) := by ring

/-- Any class count in a row is bounded by the row total. -/
theorem mem_le_sum {a : ℕ} {counts : List ℕ} (ha : a ∈ counts) :
    a ≤ counts.sum := by
  induction counts with
  | nil => cases ha
  | cons hd tl ih =>
      simp only [List.mem_cons] at ha
      cases ha with
      | inl h =>
          subst h
          simp
      | inr h =>
          have hle := ih h
          simp only [List.sum_cons]
          exact Nat.le_trans hle (Nat.le_add_left _ _)

/-! ### Guarded runtime/spec bridge -/

private def giniCountRow (counts : List ℕ) : RawRow :=
  counts.map (fun n => RawValue.int64 (Int64.ofNat n))

private def giniCountFrame
    (rowLabels : List RawValue) (columns : List String)
    (rows : List (List ℕ)) : RawDataFrame :=
  { rows := rows.map giniCountRow
    columns := columns
    index := rowLabels.map RawValue.toRawIndex }

private def giniRowExecInt64 (scale : Int64) (counts : List ℕ) : Int64 :=
  let cells := counts.map Int64.ofNat
  let total := Int64.ofInt (cells.map Int64.toInt).sum
  let squares := cells.map (fun x => x * x)
  let squareTotal := Int64.ofInt (squares.map Int64.toInt).sum
  if total = 0 then 0 else
    Int64.ofInt (Int.fdiv (squareTotal * scale).toInt total.toInt) -
      total * scale

private theorem giniCountFrame_rows_int64
    (rowLabels : List RawValue) (columns : List String)
    (rows : List (List ℕ)) :
    ∀ row, row ∈ (giniCountFrame rowLabels columns rows).rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n := by
  intro row hrow cell hcell
  simp only [giniCountFrame, List.mem_map] at hrow
  rcases hrow with ⟨counts, _hcounts, rfl⟩
  simp only [giniCountRow, List.mem_map] at hcell
  rcases hcell with ⟨n, _hn, rfl⟩
  exact ⟨Int64.ofNat n, rfl⟩

private theorem giniScoreInt64_countFrame
    (scale : Int64) (rowLabels : List RawValue) (columns : List String)
    (hcolumns : columns ≠ []) (rows : List (List ℕ)) :
    (giniCountFrame rowLabels columns rows).giniScoreInt64 scale (by
        simpa [giniCountFrame] using hcolumns)
      (giniCountFrame_rows_int64 rowLabels columns rows) =
      (rows.map (fun counts => (giniRowExecInt64 scale counts).toInt)).sum := by
  unfold RawDataFrame.giniScoreInt64 giniCountFrame giniCountRow
    giniRowExecInt64
  have htake_map {α β : Type} (l : List α) (f : α → β) :
      (l.map f).take l.length = l.map f := by
    simp
  have hzip_map {α β γ δ : Type} (l : List α) (f : β → γ → δ)
      (g : α → β) (h : α → γ) :
      List.zipWith f (l.map g) (l.map h) =
        l.map (fun x => f (g x) (h x)) := by
    induction l with
    | nil => simp
    | cons x xs ih => simp [ih]
  simp [RawDataFrame.sumRowsInt64, RawDataFrame.squareInt,
    RawSeries.neConstInt,
    RawSeries.whereConstInt, RawSeries.mulConstInt,
    RawSeries.floorDivIntSeries, RawSeries.subIntSeries,
    RawSeries.floorDivIntSeriesArray, RawSeries.withInt64Values,
    RawSeries.subIntSeriesArray,
    RawSeries.takeRows, RawSeries.takeValues, RawSeries.materializeInt64,
    RawSeries.sumInt64, SeriesPrim.fastSumInt64,
    RawSeriesValues.toInt64List, RawSeriesValues.toBoolList,
    RawSeriesValues.length, List.map_map, htake_map, hzip_map]
  simp only [Function.comp_def, RawDataFrame.sumInt64Row]
  simp only [List.map_map, RawDataFrame.squareIntRow]
  apply congrArg List.sum
  apply List.map_congr_left
  intro counts _hcounts
  simp only [Function.comp_def, RawValue.toInt,
    RawDataFrame.squareIntCell, Int64.toInt]
  by_cases htotal :
      Int64.ofInt (counts.map (fun x => (Int64.ofNat x).toInt)).sum = 0
  · have htotal' :
        Int64.ofInt (counts.map (fun x => (BitVec.ofNat 64 x).toInt)).sum = 0 := by
      simpa [Int64.toInt] using htotal
    simp [htotal']
  · have htotal' :
        ¬Int64.ofInt (counts.map (fun x => (BitVec.ofNat 64 x).toInt)).sum = 0 := by
      intro h
      apply htotal
      simpa [Int64.toInt] using h
    simp [htotal', Int64.size]

private theorem giniScoreInt64_congr
    (scale : Int64) {left right : RawDataFrame} (hframe : left = right)
    (hleftColumns : left.columns ≠ [])
    (hleftCells : ∀ row, row ∈ left.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n)
    (hrightColumns : right.columns ≠ [])
    (hrightCells : ∀ row, row ∈ right.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n) :
    left.giniScoreInt64 scale hleftColumns hleftCells =
      right.giniScoreInt64 scale hrightColumns hrightCells := by
  subst right
  rfl

private theorem crosstabStringColumns_eq_giniCountFrame
    (rowTargets : List RawValue) (colTargets : List String)
    (index columns : RawSeries) :
    index.crosstabStringColumns rowTargets colTargets columns =
      giniCountFrame rowTargets colTargets
        (rowTargets.map (fun rowTarget =>
          giniPairRowCounts rowTarget colTargets
            (RawSeries.crosstabObservedPairs index columns))) := by
  let table := index.crosstabStringColumns rowTargets colTargets columns
  let frame := giniCountFrame rowTargets colTargets
    (rowTargets.map (fun rowTarget =>
      giniPairRowCounts rowTarget colTargets
        (RawSeries.crosstabObservedPairs index columns)))
  change table = frame
  have hrows : table.rows = frame.rows := by
    change (index.crosstabStringColumns rowTargets colTargets columns).rows =
      frame.rows
    rw [RawSeries.crosstabStringColumns_rows_eq_counts]
    simp only [frame, giniCountFrame, List.map_map]
    apply List.map_congr_left
    intro rowTarget _hrowTarget
    unfold giniCountRow giniPairRowCounts
    simp only [Function.comp_apply, List.map_map]
    have hpairs :
        RawSeries.crosstabObservedPairs
            (index.takeRows (min index.values.length columns.values.length))
            (columns.takeRows (min index.values.length columns.values.length)) =
          RawSeries.crosstabObservedPairs index columns := by
      simp only [RawSeries.crosstabObservedPairs, takeRows_toRawValues_extra]
      unfold RawSeries.crosstabObservedPairsFromValues
      have hn :
          min index.values.length columns.values.length =
            min index.toRawValues.length columns.toRawValues.length := by
        simp only [RawSeries.toRawValues_length]
      rw [hn]
      rw [zip_take_min_extra]
    rw [hpairs]
    rfl
  have hcolumns : table.columns = frame.columns := by
    simp [table, frame, giniCountFrame]
  have hindex : table.index = frame.index := by
    simp [table, frame, giniCountFrame]
  generalize htable : table = left
  generalize hframe : frame = right
  cases left
  cases right
  simp only [htable, hframe] at hrows hcolumns hindex
  cases hrows
  cases hcolumns
  cases hindex
  rfl

private theorem giniScoreStringColumnsFixed_cons_eq_exec
    (rowTargets : List RawValue) (col : String) (colTargets : List String)
    (index columns : RawSeries) (k : ℕ) :
    index.giniScoreStringColumnsFixed rowTargets (col :: colTargets) columns k =
      ((rowTargets.map (fun rowTarget =>
        giniPairRowCounts rowTarget (col :: colTargets)
          (RawSeries.crosstabObservedPairs index columns))).map
        (fun counts =>
          (giniRowExecInt64 (Int64.ofNat (fixedScale k)) counts).toInt)).sum := by
  let countRows := rowTargets.map (fun rowTarget =>
    giniPairRowCounts rowTarget (col :: colTargets)
      (RawSeries.crosstabObservedPairs index columns))
  let counts := index.crosstabStringColumns rowTargets (col :: colTargets) columns
  let frame := giniCountFrame rowTargets (col :: colTargets) countRows
  have hframe : counts = frame := by
    simpa [counts, frame, countRows] using
      crosstabStringColumns_eq_giniCountFrame
        rowTargets (col :: colTargets) index columns
  have hframeColumns : frame.columns ≠ [] := by
    simp [frame, giniCountFrame]
  have hframeCells : ∀ row, row ∈ frame.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n := by
    simpa [frame] using
      giniCountFrame_rows_int64 rowTargets (col :: colTargets) countRows
  unfold RawSeries.giniScoreStringColumnsFixed
  change counts.giniScoreInt64 (Int64.ofNat (fixedScale k)) _ _ = _
  calc
    _ = frame.giniScoreInt64 (Int64.ofNat (fixedScale k))
        hframeColumns hframeCells :=
      giniScoreInt64_congr (Int64.ofNat (fixedScale k)) hframe _ _
        hframeColumns hframeCells
    _ = (countRows.map (fun counts =>
          (giniRowExecInt64 (Int64.ofNat (fixedScale k)) counts).toInt)).sum := by
      simpa [frame] using
        giniScoreInt64_countFrame (Int64.ofNat (fixedScale k)) rowTargets
          (col :: colTargets) (by simp) countRows
    _ = _ := by rfl

private theorem catHistSumLeLength {alpha : Type*} [DecidableEq alpha]
    (cats : List alpha) (hcats : cats.Nodup) (xs : List alpha) :
    (catHist cats xs).sum ≤ xs.length := by
  induction xs with
  | nil => simp [catHist, catCount]
  | cons x xs ih =>
      have hstep : ListNatL1.dist (catHist cats xs)
          (catHist cats (x :: xs)) ≤ 1 := by
        simpa using catHist_insert_l1_le_one cats hcats x [] xs
      have hsum := ListNatL1.sum_dist_le_l1
        (catHist cats xs) (catHist cats (x :: xs))
      have hdist : Metric.nat.dist (catHist cats xs).sum
          (catHist cats (x :: xs)).sum ≤ 1 := hsum.trans hstep
      have hnew : (catHist cats (x :: xs)).sum ≤
          (catHist cats xs).sum + 1 := by
        simp only [Metric.nat] at hdist
        split at hdist <;> omega
      simp only [List.length_cons]
      omega

private theorem giniPairRowCounts_sum_le_length
    (rowTarget : RawValue) (colTargets : List String)
    (hcols : colTargets.Nodup) (pairs : List (RawValue × RawValue)) :
    (giniPairRowCounts rowTarget colTargets pairs).sum ≤ pairs.length := by
  let cats := colTargets.map (fun colTarget =>
    (rowTarget, RawValue.string colTarget))
  have hcats : cats.Nodup := hcols.map (by
    intro a b hab
    exact RawValue.string.inj (congrArg Prod.snd hab))
  have hhist := catHistSumLeLength cats hcats pairs
  simpa [cats, giniPairRowCounts, catHist] using hhist

private theorem giniSumMapNatCast (xs : List ℕ) :
    (xs.map Int.ofNat).sum = Int.ofNat xs.sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      simp only [List.map_cons, List.sum_cons]
      rw [ih]
      rfl

private theorem giniExecutionSafeBounds {N k : ℕ}
    (hSafe : giniScoreExecutionSafe N k) :
    N < 2 ^ 63 ∧
      fixedScale k < 2 ^ 63 ∧
      N * fixedScale k ≤ Int64.maxValue.toInt.natAbs ∧
      N * N * fixedScale k ≤ Int64.maxValue.toInt.natAbs := by
  rcases hSafe with ⟨hk, hlinear, hquadratic⟩
  have hNmax : N ≤ max 1 N := Nat.le_max_right 1 N
  have hmpos : 0 < max 1 N := by omega
  have hspos : 0 < fixedScale k := by simp [fixedScale]
  have hNproductAssoc : N ≤ max 1 N * (max 1 N * fixedScale k) :=
    hNmax.trans (Nat.le_mul_of_pos_right _ (Nat.mul_pos hmpos hspos))
  have hNproduct : N ≤ max 1 N * max 1 N * fixedScale k := by
    simpa only [Nat.mul_assoc] using hNproductAssoc
  have hmaxAbs : Int64.maxValue.toInt.natAbs = 2 ^ 63 - 1 := by decide
  have hNfit : N < 2 ^ 63 := by
    have hNleMax := hNproduct.trans hquadratic
    rw [hmaxAbs] at hNleMax
    omega
  have hscaleFit : fixedScale k < 2 ^ 63 := by
    exact Nat.pow_lt_pow_right (by omega) hk
  have hlinear' : N * fixedScale k ≤ Int64.maxValue.toInt.natAbs := by
    calc
      N * fixedScale k ≤ max 1 N * fixedScale k :=
        Nat.mul_le_mul_right _ hNmax
      _ ≤ 2 ^ 53 := hlinear
      _ ≤ Int64.maxValue.toInt.natAbs := by rw [hmaxAbs]; norm_num
  have hquadratic' :
      N * N * fixedScale k ≤ Int64.maxValue.toInt.natAbs := by
    exact (Nat.mul_le_mul_right (fixedScale k)
      (Nat.mul_le_mul hNmax hNmax)).trans hquadratic
  exact ⟨hNfit, hscaleFit, hlinear', hquadratic'⟩

private theorem intFdivOfNatEqOfNatDiv (a b : ℕ) :
    Int.fdiv (Int.ofNat a) (Int.ofNat b) = Int.ofNat (a / b) := by
  change (a : Int).fdiv (b : Int) = ((a / b : Nat) : Int)
  rw [Int.fdiv_eq_ediv_of_nonneg _ (Int.natCast_nonneg b)]
  exact (Int.natCast_ediv a b).symm

private theorem giniRowExecInt64_eq_spec
    (N k : ℕ) (counts : List ℕ)
    (hcounts : counts.sum ≤ N)
    (hSafe : giniScoreExecutionSafe N k) :
    (giniRowExecInt64 (Int64.ofNat (fixedScale k)) counts).toInt =
      giniRowScoreNatFixed k counts := by
  rcases giniExecutionSafeBounds hSafe with
    ⟨hNfit, hscaleFit, hlinear, hquadratic⟩
  let n := counts.sum
  let sq := (counts.map (fun x => x * x)).sum
  let scaleNat := fixedScale k
  have hmaxAbs : Int64.maxValue.toInt.natAbs = 2 ^ 63 - 1 := by decide
  have hmaxCast : Int.ofNat Int64.maxValue.toInt.natAbs =
      Int64.maxValue.toInt := by decide
  have hnN : n ≤ N := hcounts
  have hsqNN : sq ≤ N * N := by
    exact (sum_sq_le_sum_sq counts).trans
      (Nat.mul_le_mul hcounts hcounts)
  have hnFit : n < 2 ^ 63 := hnN.trans_lt hNfit
  have hcountFit : ∀ x ∈ counts, x < 2 ^ 63 := by
    intro x hx
    exact (mem_le_sum hx).trans_lt hnFit
  have hcells :
      (counts.map Int64.ofNat).map Int64.toInt = counts.map Int.ofNat := by
    simp only [List.map_map]
    apply List.map_congr_left
    intro x hx
    exact Int64.toInt_ofNat_of_lt (hcountFit x hx)
  have htotalSum :
      ((counts.map Int64.ofNat).map Int64.toInt).sum = Int.ofNat n := by
    rw [hcells, giniSumMapNatCast]
  have hspos : 0 < scaleNat := by simp [scaleNat, fixedScale]
  have hnMax : n ≤ Int64.maxValue.toInt.natAbs := by
    calc
      n ≤ N := hnN
      _ ≤ N * scaleNat := Nat.le_mul_of_pos_right _ hspos
      _ ≤ Int64.maxValue.toInt.natAbs := hlinear
  have htotalToInt :
      (Int64.ofInt
        ((counts.map Int64.ofNat).map Int64.toInt).sum).toInt = Int.ofNat n := by
    rw [htotalSum]
    exact Int64.toInt_ofInt_of_natAbs_le (by simpa using hnMax)
  have htotalZero :
      Int64.ofInt ((counts.map Int64.ofNat).map Int64.toInt).sum = 0 ↔ n = 0 := by
    constructor
    · intro h
      have hz := congrArg Int64.toInt h
      rw [htotalToInt] at hz
      simpa using hz
    · intro h
      rw [htotalSum, h]
      rfl
  have hsquares :
      ((counts.map Int64.ofNat).map (fun x => x * x)).map Int64.toInt =
        (counts.map (fun x => x * x)).map Int.ofNat := by
    simp only [List.map_map]
    apply List.map_congr_left
    intro x hx
    have hxN : x ≤ N := (mem_le_sum hx).trans hcounts
    have hxxNN : x * x ≤ N * N := Nat.mul_le_mul hxN hxN
    have hxxScaled : x * x * scaleNat ≤
        Int64.maxValue.toInt.natAbs :=
      (Nat.mul_le_mul_right scaleNat hxxNN).trans hquadratic
    have hxxMax : x * x ≤ Int64.maxValue.toInt.natAbs :=
      (Nat.le_mul_of_pos_right _ hspos).trans hxxScaled
    have hxtoint := Int64.toInt_ofNat_of_lt (hcountFit x hx)
    have hlo : Int64.minValue.toInt ≤
        (Int64.ofNat x).toInt * (Int64.ofNat x).toInt := by
      calc
        Int64.minValue.toInt ≤ 0 := by decide
        _ ≤ (Int64.ofNat x).toInt * (Int64.ofNat x).toInt :=
          hxtoint ▸ mul_nonneg (Int.natCast_nonneg x) (Int.natCast_nonneg x)
    have hhi : (Int64.ofNat x).toInt * (Int64.ofNat x).toInt ≤
        Int64.maxValue.toInt := by
      rw [hxtoint]
      calc
        Int.ofNat x * Int.ofNat x = Int.ofNat (x * x) := by norm_num
        _ ≤ Int.ofNat Int64.maxValue.toInt.natAbs := Int.ofNat_le.mpr hxxMax
        _ = Int64.maxValue.toInt := hmaxCast
    simp only [Function.comp_apply]
    rw [Int64.toInt_mul_of_in_range hlo hhi, hxtoint]
    norm_num
  have hsquareSum :
      (((counts.map Int64.ofNat).map (fun x => x * x)).map
        Int64.toInt).sum = Int.ofNat sq := by
    rw [hsquares, giniSumMapNatCast]
  have hsqMax : sq ≤ Int64.maxValue.toInt.natAbs := by
    calc
      sq ≤ N * N := hsqNN
      _ ≤ N * N * scaleNat := Nat.le_mul_of_pos_right _ hspos
      _ ≤ Int64.maxValue.toInt.natAbs := hquadratic
  have hsquareTotalToInt :
      (Int64.ofInt
        (((counts.map Int64.ofNat).map (fun x => x * x)).map
          Int64.toInt).sum).toInt = Int.ofNat sq := by
    rw [hsquareSum]
    exact Int64.toInt_ofInt_of_natAbs_le (by simpa using hsqMax)
  have hscaleToInt : (Int64.ofNat scaleNat).toInt = Int.ofNat scaleNat :=
    Int64.toInt_ofNat_of_lt hscaleFit
  have hsqScaledMax : sq * scaleNat ≤ Int64.maxValue.toInt.natAbs :=
    (Nat.mul_le_mul_right scaleNat hsqNN).trans hquadratic
  have hscaledSquareToInt :
      (Int64.ofInt
          (((counts.map Int64.ofNat).map (fun x => x * x)).map
            Int64.toInt).sum *
        Int64.ofNat scaleNat).toInt = Int.ofNat (sq * scaleNat) := by
    have hlo : Int64.minValue.toInt ≤
        (Int64.ofInt
          (((counts.map Int64.ofNat).map (fun x => x * x)).map
            Int64.toInt).sum).toInt *
          (Int64.ofNat scaleNat).toInt := by
      rw [hsquareTotalToInt, hscaleToInt]
      calc
        Int64.minValue.toInt ≤ 0 := by decide
        _ ≤ Int.ofNat sq * Int.ofNat scaleNat :=
          mul_nonneg (Int.natCast_nonneg _) (Int.natCast_nonneg _)
    have hhi :
        (Int64.ofInt
          (((counts.map Int64.ofNat).map (fun x => x * x)).map
            Int64.toInt).sum).toInt *
          (Int64.ofNat scaleNat).toInt ≤ Int64.maxValue.toInt := by
      rw [hsquareTotalToInt, hscaleToInt]
      calc
        Int.ofNat sq * Int.ofNat scaleNat = Int.ofNat (sq * scaleNat) := by
          norm_num
        _ ≤ Int.ofNat Int64.maxValue.toInt.natAbs :=
          Int.ofNat_le.mpr hsqScaledMax
        _ = Int64.maxValue.toInt := hmaxCast
    rw [Int64.toInt_mul_of_in_range hlo hhi, hsquareTotalToInt,
      hscaleToInt]
    norm_num
  have hnScaledMax : n * scaleNat ≤ Int64.maxValue.toInt.natAbs :=
    (Nat.mul_le_mul_right scaleNat hnN).trans hlinear
  have hscaledTotalToInt :
      (Int64.ofInt ((counts.map Int64.ofNat).map Int64.toInt).sum *
        Int64.ofNat scaleNat).toInt = Int.ofNat (n * scaleNat) := by
    have hlo : Int64.minValue.toInt ≤
        (Int64.ofInt ((counts.map Int64.ofNat).map Int64.toInt).sum).toInt *
          (Int64.ofNat scaleNat).toInt := by
      rw [htotalToInt, hscaleToInt]
      calc
        Int64.minValue.toInt ≤ 0 := by decide
        _ ≤ Int.ofNat n * Int.ofNat scaleNat :=
          mul_nonneg (Int.natCast_nonneg _) (Int.natCast_nonneg _)
    have hhi :
        (Int64.ofInt ((counts.map Int64.ofNat).map Int64.toInt).sum).toInt *
          (Int64.ofNat scaleNat).toInt ≤ Int64.maxValue.toInt := by
      rw [htotalToInt, hscaleToInt]
      calc
        Int.ofNat n * Int.ofNat scaleNat = Int.ofNat (n * scaleNat) := by
          norm_num
        _ ≤ Int.ofNat Int64.maxValue.toInt.natAbs :=
          Int.ofNat_le.mpr hnScaledMax
        _ = Int64.maxValue.toInt := hmaxCast
    rw [Int64.toInt_mul_of_in_range hlo hhi, htotalToInt, hscaleToInt]
    norm_num
  by_cases hn : n = 0
  · unfold giniRowExecInt64 giniRowScoreNatFixed
    rw [if_pos (htotalZero.mpr hn), if_pos hn]
    rfl
  · have hnpos : 0 < n := Nat.pos_of_ne_zero hn
    have hquotientToInt :
        (Int64.ofInt (Int.fdiv
          (Int64.ofInt
              (((counts.map Int64.ofNat).map (fun x => x * x)).map
                Int64.toInt).sum *
            Int64.ofNat scaleNat).toInt
          (Int64.ofInt
            ((counts.map Int64.ofNat).map Int64.toInt).sum).toInt)).toInt =
          Int.ofNat (sq * scaleNat / n) := by
      rw [hscaledSquareToInt, htotalToInt, intFdivOfNatEqOfNatDiv]
      exact Int64.toInt_ofInt_of_natAbs_le (by
        simpa using (Nat.div_le_self (sq * scaleNat) n).trans hsqScaledMax)
    have hquotientMax : sq * scaleNat / n ≤
        Int64.maxValue.toInt.natAbs :=
      (Nat.div_le_self _ _).trans hsqScaledMax
    have hquotientMaxInt : Int.ofNat (sq * scaleNat / n) ≤
        Int64.maxValue.toInt := by
      calc
        Int.ofNat (sq * scaleNat / n) ≤
            Int.ofNat Int64.maxValue.toInt.natAbs :=
          Int.ofNat_le.mpr hquotientMax
        _ = Int64.maxValue.toInt := hmaxCast
    have hnScaledMaxInt : Int.ofNat (n * scaleNat) ≤
        Int64.maxValue.toInt := by
      calc
        Int.ofNat (n * scaleNat) ≤
            Int.ofNat Int64.maxValue.toInt.natAbs :=
          Int.ofNat_le.mpr hnScaledMax
        _ = Int64.maxValue.toInt := hmaxCast
    have hlo : Int64.minValue.toInt ≤
        (Int64.ofInt (Int.fdiv
          (Int64.ofInt
              (((counts.map Int64.ofNat).map (fun x => x * x)).map
                Int64.toInt).sum *
            Int64.ofNat scaleNat).toInt
          (Int64.ofInt
            ((counts.map Int64.ofNat).map Int64.toInt).sum).toInt)).toInt -
          (Int64.ofInt
            ((counts.map Int64.ofNat).map Int64.toInt).sum *
              Int64.ofNat scaleNat).toInt := by
      rw [hquotientToInt, hscaledTotalToInt]
      calc
        Int64.minValue.toInt ≤ -Int64.maxValue.toInt := by decide
        _ ≤ -Int.ofNat (n * scaleNat) := neg_le_neg hnScaledMaxInt
        _ ≤ Int.ofNat (sq * scaleNat / n) -
            Int.ofNat (n * scaleNat) := by
          simpa only [zero_sub] using
            sub_le_sub_right (Int.natCast_nonneg (sq * scaleNat / n))
              (Int.ofNat (n * scaleNat))
    have hhi :
        (Int64.ofInt (Int.fdiv
          (Int64.ofInt
              (((counts.map Int64.ofNat).map (fun x => x * x)).map
                Int64.toInt).sum *
            Int64.ofNat scaleNat).toInt
          (Int64.ofInt
            ((counts.map Int64.ofNat).map Int64.toInt).sum).toInt)).toInt -
          (Int64.ofInt
            ((counts.map Int64.ofNat).map Int64.toInt).sum *
              Int64.ofNat scaleNat).toInt ≤ Int64.maxValue.toInt := by
      rw [hquotientToInt, hscaledTotalToInt]
      calc
        Int.ofNat (sq * scaleNat / n) - Int.ofNat (n * scaleNat) ≤
            Int.ofNat (sq * scaleNat / n) :=
          sub_le_self _ (Int.natCast_nonneg _)
        _ ≤ Int64.maxValue.toInt := hquotientMaxInt
    unfold giniRowExecInt64 giniRowScoreNatFixed
    rw [if_neg (fun h => hn (htotalZero.mp h)), if_neg hn]
    rw [Int64.toInt_sub_of_in_range hlo hhi, hquotientToInt,
      hscaledTotalToInt]
    norm_num [sq, n, scaleNat, Nat.mul_comm]

/-- Under the public fixed-width execution envelope, the vectorized pandas
    crosstab arithmetic computes the existing pair-list Gini specification. -/
theorem RawSeries.giniScoreStringColumnsFixed_eq_spec
    (N : ℕ) (rowTargets : List RawValue) (colTargets : List String)
    (index columns : RawSeries) (k : ℕ)
    (hcols : colTargets.Nodup)
    (hpairs : (RawSeries.crosstabObservedPairs index columns).length ≤ N)
    (hSafe : giniScoreExecutionSafe N k) :
    index.giniScoreStringColumnsFixed rowTargets colTargets columns k =
      giniScorePairsFixed k rowTargets colTargets
        (RawSeries.crosstabObservedPairs index columns) := by
  cases colTargets with
  | nil =>
      simp [RawSeries.giniScoreStringColumnsFixed, giniScorePairsFixed,
        giniPairRowCounts, giniRowScoreNatFixed]
  | cons col colTargets =>
      rw [giniScoreStringColumnsFixed_cons_eq_exec]
      unfold giniScorePairsFixed
      simp only [List.map_map]
      apply congrArg List.sum
      apply List.map_congr_left
      intro rowTarget _hrowTarget
      exact giniRowExecInt64_eq_spec N k
        (giniPairRowCounts rowTarget (col :: colTargets)
          (RawSeries.crosstabObservedPairs index columns))
        ((giniPairRowCounts_sum_le_length rowTarget (col :: colTargets) hcols
          (RawSeries.crosstabObservedPairs index columns)).trans hpairs)
        hSafe

/-- Inserting one record into an existing class changes the row total
from `n` to `n + 1`. -/
@[simp] theorem sum_insert_count (pre : List ℕ) (a : ℕ) (suf : List ℕ) :
    (pre ++ (a + 1) :: suf).sum = (pre ++ a :: suf).sum + 1 := by
  simp [List.sum_append]
  omega

/-- Inserting one record into a class with old count `a` changes the
squared-count sum from `S` to `S + 2a + 1`. -/
@[simp] theorem sum_sq_insert_count (pre : List ℕ) (a : ℕ) (suf : List ℕ) :
    ((pre ++ (a + 1) :: suf).map (fun x => x * x)).sum =
      ((pre ++ a :: suf).map (fun x => x * x)).sum + 2 * a + 1 := by
  simp [List.map_append, List.sum_append]
  nlinarith

/-- Dividing a bounded numerator by `n` is at most one `scale` larger
than dividing it by `n+1`.

This is the fixed-point floor step used in the DiffPID3 row insertion
argument. The proof avoids rational floors: if the inequality failed,
the quotient by `n+1` would be at least `scale*n`, contradicting
`S ≤ n²`. -/
theorem fixed_mul_div_le_succ_div_add_scale
    (scale S n : ℕ) (hn : 0 < n) (hS : S ≤ n * n) :
    scale * S / n ≤ scale * S / (n + 1) + scale := by
  by_cases hscale : scale = 0
  · subst hscale
    simp
  have hspos : 0 < scale := Nat.pos_of_ne_zero hscale
  let A := scale * S
  let q := A / (n + 1)
  have hA_bound : A ≤ scale * (n * n) := by
    dsimp [A]
    exact Nat.mul_le_mul_left scale hS
  by_contra hnot
  have hgt : q + scale < A / n := Nat.lt_of_not_ge hnot
  have hsucc_le : q + scale + 1 ≤ A / n := Nat.succ_le_of_lt hgt
  have hlower : (q + scale + 1) * n ≤ A :=
    (Nat.le_div_iff_mul_le hn).mp hsucc_le
  have hqeq : A / (n + 1) = q := rfl
  have hupper : A < (q + 1) * (n + 1) := by
    rw [← (Nat.div_lt_iff_lt_mul (Nat.succ_pos n))]
    rw [hqeq]
    exact Nat.lt_succ_self q
  have hineq : (q + scale + 1) * n < (q + 1) * (n + 1) :=
    Nat.lt_of_le_of_lt hlower hupper
  have hsn_le_q : scale * n ≤ q := by
    have hleft : (q + scale + 1) * n = q * n + scale * n + n := by ring
    have hright : (q + 1) * (n + 1) = q * n + q + n + 1 := by ring
    rw [hleft, hright] at hineq
    omega
  have hq_lower : (scale * n) * (n + 1) ≤ A :=
    (Nat.le_div_iff_mul_le (Nat.succ_pos n)).mp hsn_le_q
  have hstrict : scale * (n * n) < (scale * n) * (n + 1) := by
    nlinarith [hspos, hn]
  exact (Nat.not_lt_of_ge (Nat.le_trans hq_lower hA_bound)) hstrict

/-- Core fixed-point floor inequality for inserting one record into a
Gini row. The inserted class count `a` only increases the right-hand
numerator, so the proof needs the row invariant `S ≤ n²`. -/
theorem fixed_mul_sq_div_le_insert_div_add_scale
    (scale S a n : ℕ) (hn : 0 < n) (hS : S ≤ n * n) :
    scale * S / n ≤
      scale * (S + 2 * a + 1) / (n + 1) + scale := by
  have hbase := fixed_mul_div_le_succ_div_add_scale scale S n hn hS
  have hnum : scale * S ≤ scale * (S + 2 * a + 1) := by
    exact Nat.mul_le_mul_left scale (by omega)
  have hdiv :
      scale * S / (n + 1) ≤ scale * (S + 2 * a + 1) / (n + 1) :=
    Nat.div_le_div_right hnum
  exact Nat.le_trans hbase (Nat.add_le_add_right hdiv scale)

/-- Paper-shaped fixed-point inequality for inserting one record into a
Gini row. The `a ≤ n` premise is retained for the row-vector proof even
though this direction only needs `S ≤ n²`. -/
theorem gini_floor_insert_div_le {scale S a n : ℕ}
    (hn : 0 < n) (hS : S ≤ n * n) (_ha : a ≤ n) :
    scale * S / n ≤ scale * (S + 2 * a + 1) / (n + 1) + scale :=
  fixed_mul_sq_div_le_insert_div_add_scale scale S a n hn hS

/-- The converse one-sided fixed-point inequality needed to turn the
insert bound into an absolute-distance bound. Here `a² ≤ S` says the
inserted class's old count is included in the old squared-count total. -/
theorem gini_floor_insert_div_ge_sub_scale {scale S a n : ℕ}
    (hn : 0 < n) (hSa : a * a ≤ S) (ha : a ≤ n) :
    scale * (S + 2 * a + 1) / (n + 1) ≤ scale * S / n + scale := by
  let A := scale * S
  let q := A / n
  let r := A % n
  have hA : A = q * n + r := by
    dsimp [q, r]
    rw [Nat.mul_comm]
    exact (Nat.div_add_mod A n).symm
  have hrSucc : r + 1 ≤ n := by
    have hlt : r < n := by
      dsimp [r]
      exact Nat.mod_lt A hn
    exact Nat.succ_le_of_lt hlt
  rw [Nat.div_le_iff_le_mul_add_pred (Nat.succ_pos n)]
  have hmul : n * (scale * (S + 2 * a + 1)) ≤
      n * ((n + 1) * (q + scale) + n) := by
    have hAz : (scale : ℤ) * (S : ℤ) = (q : ℤ) * (n : ℤ) + (r : ℤ) := by
      exact_mod_cast hA
    have hSaz : (a : ℤ) * (a : ℤ) ≤ (S : ℤ) := by
      exact_mod_cast hSa
    have haz : (a : ℤ) ≤ (n : ℤ) := by
      exact_mod_cast ha
    have hrzSucc : (r : ℤ) + 1 ≤ (n : ℤ) := by
      exact_mod_cast hrSucc
    have hrz : (r : ℤ) ≤ (n : ℤ) - 1 := by
      omega
    exact_mod_cast (show
        (n : ℤ) * ((scale : ℤ) * ((S : ℤ) + 2 * (a : ℤ) + 1)) ≤
          (n : ℤ) * (((n : ℤ) + 1) * ((q : ℤ) + (scale : ℤ)) + (n : ℤ)) by
      nlinarith [hAz, hSaz, haz, hrz, sq_nonneg ((n : ℤ) - (a : ℤ))])
  exact Nat.le_of_mul_le_mul_left hmul hn


@[simp] theorem giniRowScoreFixed_eq_giniRowScoreNatFixed
    (k : ℕ) (cells : List Int64) :
    giniRowScoreFixed k cells =
      giniRowScoreNatFixed k (cells.map nonnegInt64ToNat) := rfl

private theorem int_dist_le_of_le_of_le_add {x y : ℤ} {B : ℕ}
    (hyx : y ≤ x) (hxy : x ≤ y + (B : ℤ)) :
    Metric.int.dist x y ≤ B := by
  unfold Metric.int
  change (x - y).natAbs ≤ B
  have hnonneg : 0 ≤ x - y := by omega
  rw [← Int.ofNat_le]
  rw [Int.natAbs_of_nonneg hnonneg]
  omega

/-- Inserting one record into a class changes one row's fixed-point Gini
score by at most `2 * 2^k` in integer witness units. -/
theorem giniRowScoreNatFixed_insert_count_dist_le
    (k : ℕ) (pre : List ℕ) (a : ℕ) (suf : List ℕ) :
    Metric.int.dist
      (giniRowScoreNatFixed k (pre ++ a :: suf))
      (giniRowScoreNatFixed k (pre ++ (a + 1) :: suf))
        ≤ 2 * fixedScale k := by
  let oldCounts := pre ++ a :: suf
  let newCounts := pre ++ (a + 1) :: suf
  let n := oldCounts.sum
  let S := (oldCounts.map (fun x => x * x)).sum
  let scale := fixedScale k
  have hS : S ≤ n * n := by
    dsimp [S, n]
    exact sum_sq_le_sum_sq oldCounts
  have hSa : a * a ≤ S := by
    dsimp [S, oldCounts]
    simp [List.map_append, List.sum_append]
    omega
  have ha : a ≤ n := by
    dsimp [n, oldCounts]
    exact mem_le_sum (by simp)
  have hnewSum : newCounts.sum = n + 1 := by
    dsimp [newCounts, oldCounts, n]
    exact sum_insert_count pre a suf
  have hnewSq : (newCounts.map (fun x => x * x)).sum = S + 2 * a + 1 := by
    dsimp [newCounts, oldCounts, S]
    exact sum_sq_insert_count pre a suf
  have hOldLeNewAdd :
      giniRowScoreNatFixed k oldCounts ≤
        giniRowScoreNatFixed k newCounts + ((2 * fixedScale k : ℕ) : ℤ) := by
    by_cases hn0 : n = 0
    · have ha0 : a = 0 := by omega
      have hS0 : S = 0 := by
        have hSle := hS
        rw [hn0] at hSle
        simp at hSle
        exact hSle
      have hnewSum1 : newCounts.sum = 1 := by omega
      have hnewSq1 : (newCounts.map (fun x => x * x)).sum = 1 := by
        rw [hnewSq, hS0, ha0]
      unfold giniRowScoreNatFixed
      have hOldIf : oldCounts.sum = 0 := hn0
      rw [hOldIf]
      have hNewNe : ¬ newCounts.sum = 0 := by omega
      rw [if_neg hNewNe]
      rw [hnewSum1, hnewSq1]
      simp [Nat.div_one]
    · have hn : 0 < n := Nat.pos_of_ne_zero hn0
      have hfloor := gini_floor_insert_div_le
        (scale := scale) (S := S) (a := a) (n := n) hn hS ha
      unfold giniRowScoreNatFixed
      have hOldNe : ¬ oldCounts.sum = 0 := by
        simpa [n] using hn0
      rw [if_neg hOldNe]
      have hNewNe : ¬ newCounts.sum = 0 := by
        omega
      rw [if_neg hNewNe]
      rw [hnewSum, hnewSq]
      change ((scale * S / n : ℕ) : ℤ) - ((scale * n : ℕ) : ℤ) ≤
        (((scale * (S + 2 * a + 1) / (n + 1) : ℕ) : ℤ) -
          ((scale * (n + 1) : ℕ) : ℤ)) + ((2 * scale : ℕ) : ℤ)
      have hfloorz : ((scale * S / n : ℕ) : ℤ) ≤
          ((scale * (S + 2 * a + 1) / (n + 1) : ℕ) : ℤ) + (scale : ℤ) := by
        exact_mod_cast hfloor
      have hsn : ((scale * n : ℕ) : ℤ) = (scale : ℤ) * (n : ℤ) := by
        norm_num
      have hsn1 : ((scale * (n + 1) : ℕ) : ℤ) =
          (scale : ℤ) * (n : ℤ) + (scale : ℤ) := by
        norm_num
        ring
      have h2s : ((2 * scale : ℕ) : ℤ) = (scale : ℤ) + (scale : ℤ) := by
        norm_num
        ring
      rw [hsn, hsn1, h2s]
      nlinarith [hfloorz]
  have hNewLeOld :
      giniRowScoreNatFixed k newCounts ≤ giniRowScoreNatFixed k oldCounts := by
    by_cases hn0 : n = 0
    · have ha0 : a = 0 := by omega
      have hS0 : S = 0 := by
        have hSle := hS
        rw [hn0] at hSle
        simp at hSle
        exact hSle
      have hnewSum1 : newCounts.sum = 1 := by omega
      have hnewSq1 : (newCounts.map (fun x => x * x)).sum = 1 := by
        rw [hnewSq, hS0, ha0]
      unfold giniRowScoreNatFixed
      have hOldIf : oldCounts.sum = 0 := hn0
      rw [hOldIf]
      have hNewNe : ¬ newCounts.sum = 0 := by omega
      rw [if_neg hNewNe]
      rw [hnewSum1, hnewSq1]
      simp [Nat.div_one]
    · have hn : 0 < n := Nat.pos_of_ne_zero hn0
      have hfloor := gini_floor_insert_div_ge_sub_scale
        (scale := scale) (S := S) (a := a) (n := n) hn hSa ha
      unfold giniRowScoreNatFixed
      have hOldNe : ¬ oldCounts.sum = 0 := by
        simpa [n] using hn0
      rw [if_neg hOldNe]
      have hNewNe : ¬ newCounts.sum = 0 := by omega
      rw [if_neg hNewNe]
      rw [hnewSum, hnewSq]
      change (((scale * (S + 2 * a + 1) / (n + 1) : ℕ) : ℤ) -
          ((scale * (n + 1) : ℕ) : ℤ)) ≤
        ((scale * S / n : ℕ) : ℤ) - ((scale * n : ℕ) : ℤ)
      have hfloorz : ((scale * (S + 2 * a + 1) / (n + 1) : ℕ) : ℤ) ≤
          ((scale * S / n : ℕ) : ℤ) + (scale : ℤ) := by
        exact_mod_cast hfloor
      have hsn : ((scale * n : ℕ) : ℤ) = (scale : ℤ) * (n : ℤ) := by
        norm_num
      have hsn1 : ((scale * (n + 1) : ℕ) : ℤ) =
          (scale : ℤ) * (n : ℤ) + (scale : ℤ) := by
        norm_num
        ring
      rw [hsn, hsn1]
      nlinarith [hfloorz]
  exact int_dist_le_of_le_of_le_add hNewLeOld hOldLeNewAdd

/-- Deleting one record is the symmetric direction of the insertion
sensitivity bound. -/
theorem giniRowScoreNatFixed_delete_count_dist_le
    (k : ℕ) (pre : List ℕ) (a : ℕ) (suf : List ℕ) :
    Metric.int.dist
      (giniRowScoreNatFixed k (pre ++ (a + 1) :: suf))
      (giniRowScoreNatFixed k (pre ++ a :: suf))
        ≤ 2 * fixedScale k := by
  rw [Metric.int.dist_symm]
  exact giniRowScoreNatFixed_insert_count_dist_le k pre a suf

/-! ### Direct pair-list Gini scorer -/

/-- Count vector for one split-child row over the target-class columns. -/

private theorem giniPairRowCounts_insert_step
    (rowTarget : RawValue) {colTargets : List String}
    (hcols : colTargets.Nodup)
    (pre : List (RawValue × RawValue)) (x : RawValue × RawValue)
    (suf : List (RawValue × RawValue)) :
    giniPairRowCounts rowTarget colTargets (pre ++ x :: suf) =
        giniPairRowCounts rowTarget colTargets (pre ++ suf) ∨
      ∃ preC a sufC,
        giniPairRowCounts rowTarget colTargets (pre ++ suf) = preC ++ a :: sufC ∧
        giniPairRowCounts rowTarget colTargets (pre ++ x :: suf) =
          preC ++ (a + 1) :: sufC := by
  induction colTargets with
  | nil =>
      left
      rfl
  | cons col rest ih =>
      have hrest : rest.Nodup := (List.nodup_cons.mp hcols).2
      have hcol_not_rest : col ∉ rest := (List.nodup_cons.mp hcols).1
      have ih' := ih hrest
      unfold giniPairRowCounts
      simp only [List.map_cons]
      have hcount :
          catCount (rowTarget, RawValue.string col) (pre ++ x :: suf) =
            catCount (rowTarget, RawValue.string col) (pre ++ suf) +
              if x = (rowTarget, RawValue.string col) then 1 else 0 := by
        exact catCount_insert_cons (rowTarget, RawValue.string col) x pre suf
      by_cases hxcol : x = (rowTarget, RawValue.string col)
      · right
        refine ⟨[], catCount (rowTarget, RawValue.string col) (pre ++ suf),
          rest.map (fun colTarget =>
            catCount (rowTarget, RawValue.string colTarget) (pre ++ suf)), ?_, ?_⟩
        · rfl
        · have htail_eq :
              rest.map (fun colTarget =>
                  catCount (rowTarget, RawValue.string colTarget) (pre ++ x :: suf)) =
                rest.map (fun colTarget =>
                  catCount (rowTarget, RawValue.string colTarget) (pre ++ suf)) := by
            have hxnot :
                (rowTarget, RawValue.string col) ∉
                  rest.map (fun colTarget => (rowTarget, RawValue.string colTarget)) := by
              intro hmem
              rcases List.mem_map.mp hmem with ⟨col', hcol', heq⟩
              have hraw : RawValue.string col' = RawValue.string col :=
                congrArg Prod.snd heq
              exact hcol_not_rest ((RawValue.string.inj hraw) ▸ hcol')
            rw [hxcol]
            simpa [giniPairRowCounts, catHist] using
              (catHist_insert_eq_of_not_mem
                (cats := rest.map (fun colTarget =>
                  (rowTarget, RawValue.string colTarget)))
                (x := (rowTarget, RawValue.string col)) pre suf hxnot)
          rw [hcount]
          rw [htail_eq]
          simp [hxcol]
      · rw [hcount]
        simp only [if_neg hxcol, Nat.add_zero]
        cases ih' with
        | inl htail =>
            left
            have htailMap :
                rest.map (fun colTarget =>
                    catCount (rowTarget, RawValue.string colTarget) (pre ++ x :: suf)) =
                  rest.map (fun colTarget =>
                    catCount (rowTarget, RawValue.string colTarget) (pre ++ suf)) := by
              simpa [giniPairRowCounts] using htail
            exact congrArg
              (fun tail => catCount (rowTarget, RawValue.string col) (pre ++ suf) :: tail)
              htailMap
        | inr htail =>
            right
            obtain ⟨preC, a, sufC, hold, hnew⟩ := htail
            refine ⟨catCount (rowTarget, RawValue.string col) (pre ++ suf) :: preC,
              a, sufC, ?_, ?_⟩
            · have holdMap :
                  rest.map (fun colTarget =>
                      catCount (rowTarget, RawValue.string colTarget) (pre ++ suf)) =
                    preC ++ a :: sufC := by
                simpa [giniPairRowCounts] using hold
              rw [holdMap]
              simp
            · have hnewMap :
                  rest.map (fun colTarget =>
                      catCount (rowTarget, RawValue.string colTarget) (pre ++ x :: suf)) =
                    preC ++ (a + 1) :: sufC := by
                simpa [giniPairRowCounts] using hnew
              rw [hnewMap]
              simp

private theorem giniPairRowScore_insert_dist_le
    (k : ℕ) (rowTarget : RawValue) {colTargets : List String}
    (hcols : colTargets.Nodup)
    (pre : List (RawValue × RawValue)) (x : RawValue × RawValue)
    (suf : List (RawValue × RawValue)) :
    Metric.int.dist
      (giniRowScoreNatFixed k (giniPairRowCounts rowTarget colTargets (pre ++ suf)))
      (giniRowScoreNatFixed k (giniPairRowCounts rowTarget colTargets (pre ++ x :: suf)))
        ≤ 2 * fixedScale k := by
  have hstep := giniPairRowCounts_insert_step rowTarget hcols pre x suf
  cases hstep with
  | inl hEq =>
      rw [hEq]
      simp [Metric.int.dist_self]
  | inr hIns =>
      obtain ⟨preC, a, sufC, hold, hnew⟩ := hIns
      rw [hold, hnew]
      exact giniRowScoreNatFixed_insert_count_dist_le k preC a sufC

private theorem giniPairRowCounts_insert_eq_of_row_ne
    (rowTarget : RawValue) (colTargets : List String)
    (pre : List (RawValue × RawValue)) {x : RawValue × RawValue}
    (suf : List (RawValue × RawValue))
    (hne : x.1 ≠ rowTarget) :
    giniPairRowCounts rowTarget colTargets (pre ++ x :: suf) =
      giniPairRowCounts rowTarget colTargets (pre ++ suf) := by
  unfold giniPairRowCounts
  apply List.map_congr_left
  intro colTarget _hmem
  have hxne : x ≠ (rowTarget, RawValue.string colTarget) := by
    intro hx
    exact hne (congrArg Prod.fst hx)
  rw [catCount_insert_cons]
  simp [hxne]

private theorem giniScorePairsFixed_insert_eq_of_row_not_mem
    (k : ℕ) (rowTargets : List RawValue) (colTargets : List String)
    (pre : List (RawValue × RawValue)) {x : RawValue × RawValue}
    (suf : List (RawValue × RawValue))
    (hnot : x.1 ∉ rowTargets) :
    giniScorePairsFixed k rowTargets colTargets (pre ++ x :: suf) =
      giniScorePairsFixed k rowTargets colTargets (pre ++ suf) := by
  induction rowTargets with
  | nil =>
      simp [giniScorePairsFixed]
  | cons row rest ih =>
      have hrow_ne : x.1 ≠ row := by
        intro hrow
        exact hnot (by simp [hrow])
      have hrest_not : x.1 ∉ rest := by
        intro hmem
        exact hnot (List.mem_cons_of_mem row hmem)
      have hhead :=
        giniPairRowCounts_insert_eq_of_row_ne row colTargets pre suf hrow_ne
      have htail := ih hrest_not
      have htailSum :
          (rest.map (fun rowTarget =>
            giniRowScoreNatFixed k
              (giniPairRowCounts rowTarget colTargets (pre ++ x :: suf)))).sum =
          (rest.map (fun rowTarget =>
            giniRowScoreNatFixed k
              (giniPairRowCounts rowTarget colTargets (pre ++ suf)))).sum := by
        simpa [giniScorePairsFixed] using htail
      simp [giniScorePairsFixed, hhead, htailSum]

private theorem int_dist_add_left (z x y : ℤ) :
    Metric.int.dist (z + x) (z + y) = Metric.int.dist x y := by
  simp [Metric.int]

private theorem int_dist_add_right (z x y : ℤ) :
    Metric.int.dist (x + z) (y + z) = Metric.int.dist x y := by
  simp [Metric.int]

private theorem giniScorePairsFixed_insert_dist_le
    (k : ℕ) {rowTargets : List RawValue} {colTargets : List String}
    (hrows : rowTargets.Nodup) (hcols : colTargets.Nodup)
    (pre : List (RawValue × RawValue)) (x : RawValue × RawValue)
    (suf : List (RawValue × RawValue)) :
    Metric.int.dist
      (giniScorePairsFixed k rowTargets colTargets (pre ++ suf))
      (giniScorePairsFixed k rowTargets colTargets (pre ++ x :: suf))
        ≤ 2 * fixedScale k := by
  induction rowTargets with
  | nil =>
      simp [giniScorePairsFixed, Metric.int]
  | cons row rest ih =>
      have hnodup := List.nodup_cons.mp hrows
      have hrow_not_rest : row ∉ rest := hnodup.1
      have hrest : rest.Nodup := hnodup.2
      by_cases hxrow : x.1 = row
      · have htail_eq :
            giniScorePairsFixed k rest colTargets (pre ++ x :: suf) =
              giniScorePairsFixed k rest colTargets (pre ++ suf) := by
          apply giniScorePairsFixed_insert_eq_of_row_not_mem
          intro hmem
          exact hrow_not_rest (hxrow ▸ hmem)
        have hhead :=
          giniPairRowScore_insert_dist_le k row hcols pre x suf
        simp only [giniScorePairsFixed, List.map_cons, List.sum_cons] at htail_eq ⊢
        rw [htail_eq]
        rw [int_dist_add_right]
        exact hhead
      · have hhead_eq :
            giniPairRowCounts row colTargets (pre ++ x :: suf) =
              giniPairRowCounts row colTargets (pre ++ suf) :=
          giniPairRowCounts_insert_eq_of_row_ne row colTargets pre suf hxrow
        have htail := ih hrest
        simp only [giniScorePairsFixed, List.map_cons, List.sum_cons] at htail ⊢
        rw [hhead_eq]
        rw [int_dist_add_left]
        exact htail

private theorem giniScorePairsFixed_delete_dist_le
    (k : ℕ) {rowTargets : List RawValue} {colTargets : List String}
    (hrows : rowTargets.Nodup) (hcols : colTargets.Nodup)
    (pre : List (RawValue × RawValue)) (x : RawValue × RawValue)
    (suf : List (RawValue × RawValue)) :
    Metric.int.dist
      (giniScorePairsFixed k rowTargets colTargets (pre ++ x :: suf))
      (giniScorePairsFixed k rowTargets colTargets (pre ++ suf))
        ≤ 2 * fixedScale k := by
  rw [Metric.int.dist_symm]
  exact giniScorePairsFixed_insert_dist_le k hrows hcols pre x suf

private theorem giniScorePairsFixed_editStep_dist_le
    (k : ℕ) {rowTargets : List RawValue} {colTargets : List String}
    (hrows : rowTargets.Nodup) (hcols : colTargets.Nodup)
    {pairs pairs' : List (RawValue × RawValue)}
    (hstep : EditStep pairs pairs') :
    Metric.int.dist
      (giniScorePairsFixed k rowTargets colTargets pairs)
      (giniScorePairsFixed k rowTargets colTargets pairs')
        ≤ 2 * fixedScale k := by
  cases hstep with
  | ins pre x suf =>
      simpa [List.singleton_append, List.append_assoc] using
        (giniScorePairsFixed_insert_dist_le k hrows hcols pre x suf)
  | del pre x suf =>
      simpa [List.singleton_append, List.append_assoc] using
        (giniScorePairsFixed_delete_dist_le k hrows hcols pre x suf)

/-- The fixed-point Gini score is `2 * 2^k`-Lipschitz per edit, so an
`n`-step insertion/deletion path changes it by at most
`n * (2 * 2^k)`. -/
theorem giniScorePairsFixed_editPath_dist_le
    (k : ℕ) {rowTargets : List RawValue} {colTargets : List String}
    (hrows : rowTargets.Nodup) (hcols : colTargets.Nodup)
    {pairs pairs' : List (RawValue × RawValue)} {n : ℕ}
    (hpath : EditPath pairs pairs' n) :
    Metric.int.dist
      (giniScorePairsFixed k rowTargets colTargets pairs)
      (giniScorePairsFixed k rowTargets colTargets pairs')
        ≤ n * (2 * fixedScale k) := by
  induction hpath with
  | refl pairs =>
      simp [Metric.int.dist_self]
  | @step pairs mid pairs' n hstep _ ih =>
      calc
        Metric.int.dist
            (giniScorePairsFixed k rowTargets colTargets pairs)
            (giniScorePairsFixed k rowTargets colTargets pairs')
          ≤ Metric.int.dist
              (giniScorePairsFixed k rowTargets colTargets pairs)
              (giniScorePairsFixed k rowTargets colTargets mid) +
            Metric.int.dist
              (giniScorePairsFixed k rowTargets colTargets mid)
              (giniScorePairsFixed k rowTargets colTargets pairs') :=
            Metric.int.dist_triangle _ _ _
        _ ≤ 2 * fixedScale k + n * (2 * fixedScale k) :=
          Nat.add_le_add
            (giniScorePairsFixed_editStep_dist_le k hrows hcols hstep) ih
        _ = (n + 1) * (2 * fixedScale k) := by ring

/-- Fixed-point Gini score over a crosstab matrix. Rows are split-child
groups and columns are target classes. -/

private theorem giniScoreSeriesImpl_counter
    (env : Env [.privSeries, .privSeries, .pub ℕ]) (c : ℕ) :
    (giniScoreSeriesImpl env c).2 = c := by
  dsimp only [giniScoreSeriesImpl, RuleImpl]
  repeat (first | split | rfl)

def giniScoreSeriesRuleSound : RuleSoundness giniScoreSeriesImpl where
  counter_sound := by
    intro env c
    rw [giniScoreSeriesImpl_counter env c]
  control_sound := by
    intro env env' c ctx
    refine ⟨by rw [giniScoreSeriesImpl_counter env c,
      giniScoreSeriesImpl_counter env' c], ?_⟩
    have hctrl := ctx.control
    obtain ⟨ha₁, hd₁, hb₁, hmr₁⟩ := hctrl.lookup .here
    obtain ⟨ha₂, hd₂, _hb₂, _hmr₂⟩ := hctrl.lookup (.there .here)
    have hk : (env.lookup (.there (.there .here)) : ℕ) =
        env'.lookup (.there (.there .here)) := hctrl.lookup (.there (.there .here))
    dsimp only [giniScoreSeriesImpl, RuleImpl]
    cases hM : (env.lookup .here).maxRecords with
    | none =>
        have hM' : (env'.lookup .here).maxRecords = none := hmr₁.1 ▸ hM
        simp [hM', ResultControlRel]
    | some N =>
        have hM' : (env'.lookup .here).maxRecords = some N := hmr₁.1 ▸ hM
        simp only [hM']
        by_cases hSafe : giniScoreExecutionSafe N
            (env.lookup (.there (.there .here)))
        · have hSafe' : giniScoreExecutionSafe N
              (env'.lookup (.there (.there .here))) := by
            rwa [← hk]
          simp only [hSafe, hSafe', dite_true]
          by_cases halign : (env.lookup .here).align =
              (env.lookup (.there .here)).align
          · have halign' : (env'.lookup .here).align =
                (env'.lookup (.there .here)).align := by
              rw [← ha₁, ← ha₂]
              exact halign
            simp only [halign, halign', dite_true]
            cases hColUnit : (env.lookup (.there .here)).unit with
            | row =>
              have hColUnit' : (env'.lookup (.there .here)).unit = .row := by
                rw [← _hmr₂.2]
                exact hColUnit
              simp only [hColUnit']
              cases hRow : (env.lookup .here).domain.categoricalTargets with
              | none =>
                  have hRow' : (env'.lookup .here).domain.categoricalTargets = none :=
                    hd₁ ▸ hRow
                  simp [hRow', ResultControlRel]
              | some rowTargets =>
                  have hRow' : (env'.lookup .here).domain.categoricalTargets =
                      some rowTargets := hd₁ ▸ hRow
                  simp only [hRow']
                  cases hCol : (env.lookup (.there .here)).domain.giniStringCategoricalTargets? with
                  | none =>
                      have hCol' :
                          (env'.lookup (.there .here)).domain.giniStringCategoricalTargets? =
                            none := hd₂ ▸ hCol
                      simp [hCol', ResultControlRel]
                  | some colTargets =>
                      have hCol' :
                          (env'.lookup (.there .here)).domain.giniStringCategoricalTargets? =
                            some colTargets := hd₂ ▸ hCol
                      simp only [hCol']
                      cases hF : (env.lookup .here).finiteBound with
                      | ok B =>
                          have hF' : (env'.lookup .here).finiteBound = .ok B := by
                            rw [PrivSeries.finiteBound_eq_of_bound_unit hb₁ hmr₁.2, hF]
                          simp only [hF', ResultControlRel]
                          exact ⟨hk, by rw [hk]⟩
                      | error e =>
                          have hF' : (env'.lookup .here).finiteBound = .error e := by
                            rw [PrivSeries.finiteBound_eq_of_bound_unit hb₁ hmr₁.2, hF]
                          simp [hF', ResultControlRel]
            | user maxFreq =>
              have hColUnit' :
                  (env'.lookup (.there .here)).unit = .user maxFreq := by
                rw [← _hmr₂.2]
                exact hColUnit
              simp [hColUnit', ResultControlRel]
          · have halign' : ¬ ((env'.lookup .here).align =
                (env'.lookup (.there .here)).align) := by
              intro h'
              apply halign
              rw [ha₁, ha₂]
              exact h'
            simp [halign, halign', ResultControlRel]
        · have hSafe' : ¬ giniScoreExecutionSafe N
              (env'.lookup (.there (.there .here))) := by
            rwa [← hk]
          simp only [hSafe, hSafe', dite_false, ResultControlRel]
  metadata_sound := by
    intro env w c c' _hvalid happly
    trivial
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    obtain ⟨ha₁, hd₁, hb₁, hmr₁⟩ := hctrl.lookup .here
    obtain ⟨ha₂, hd₂, _hb₂, _hmr₂⟩ := hctrl.lookup (.there .here)
    have hk : (env.lookup (.there (.there .here)) : ℕ) =
        env'.lookup (.there (.there .here)) := hctrl.lookup (.there (.there .here))
    have hSizeEnv : MetadataComponent.SizeValid .privSeries (env.lookup .here) :=
      (hinv.valid.metadata .here).size
    have hSizeEnv' : MetadataComponent.SizeValid .privSeries (env'.lookup .here) :=
      (hinv.valid'.metadata .here).size
    dsimp only [giniScoreSeriesImpl, RuleImpl] at happly₁ happly₂
    cases hM : (env.lookup .here).maxRecords with
    | none => rw [hM] at happly₁; simp at happly₁
    | some N =>
        have hM' : (env'.lookup .here).maxRecords = some N := hmr₁.1 ▸ hM
        rw [hM] at happly₁
        rw [hM'] at happly₂
        by_cases hSafe : giniScoreExecutionSafe N
            (env.lookup (.there (.there .here)))
        · have hSafe' : giniScoreExecutionSafe N
              (env'.lookup (.there (.there .here))) := by
            rwa [← hk]
          simp only [hSafe, hSafe', dite_true] at happly₁ happly₂
          by_cases halign : (env.lookup .here).align =
              (env.lookup (.there .here)).align
          · have halign' : (env'.lookup .here).align =
                (env'.lookup (.there .here)).align := by
              rw [← ha₁, ← ha₂]
              exact halign
            simp only [halign, halign', dite_true] at happly₁ happly₂
            cases hColUnit : (env.lookup (.there .here)).unit with
            | row =>
              have hColUnit' : (env'.lookup (.there .here)).unit = .row := by
                rw [← _hmr₂.2]
                exact hColUnit
              simp only [hColUnit, hColUnit'] at happly₁ happly₂
              cases hRow : (env.lookup .here).domain.categoricalTargets with
              | none => rw [hRow] at happly₁; simp at happly₁
              | some rowTargets =>
                  have hRow' : (env'.lookup .here).domain.categoricalTargets =
                      some rowTargets := hd₁ ▸ hRow
                  rw [hRow] at happly₁
                  rw [hRow'] at happly₂
                  cases hCol : (env.lookup (.there .here)).domain.giniStringCategoricalTargets? with
                  | none => rw [hCol] at happly₁; simp at happly₁
                  | some colTargets =>
                      have hCol' :
                          (env'.lookup (.there .here)).domain.giniStringCategoricalTargets? =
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
                          have hIndexCap :
                              (env.lookup .here).value.toRawValues.length ≤ N := by
                            change recordsCappedBy (env.lookup .here).maxRecords
                              (env.lookup .here).value.toRawValues at hSizeEnv
                            rw [hM] at hSizeEnv
                            exact hSizeEnv
                          have hIndexCap' :
                              (env'.lookup .here).value.toRawValues.length ≤ N := by
                            change recordsCappedBy (env'.lookup .here).maxRecords
                              (env'.lookup .here).value.toRawValues at hSizeEnv'
                            rw [hM'] at hSizeEnv'
                            exact hSizeEnv'
                          have hPairsCap :
                              ((env.lookup .here).value.toRawValues.zip
                                (env.lookup (.there .here)).value.toRawValues).length ≤ N := by
                            calc
                              _ ≤ (env.lookup .here).value.toRawValues.length := by
                                simp [List.length_zip]
                              _ ≤ N := hIndexCap
                          have hPairsCap' :
                              ((env'.lookup .here).value.toRawValues.zip
                                (env'.lookup (.there .here)).value.toRawValues).length ≤ N := by
                            calc
                              _ ≤ (env'.lookup .here).value.toRawValues.length := by
                                simp [List.length_zip]
                              _ ≤ N := hIndexCap'
                          have hObservedPairsCap :
                              (RawSeries.crosstabObservedPairs
                                (env.lookup .here).value
                                (env.lookup (.there .here)).value).length ≤ N := by
                            calc
                              _ ≤ ((env.lookup .here).value.toRawValues.zip
                                (env.lookup (.there .here)).value.toRawValues).length := by
                                  unfold RawSeries.crosstabObservedPairs
                                    RawSeries.crosstabObservedPairsFromValues
                                  exact List.length_filter_le _ _
                              _ ≤ N := hPairsCap
                          have hObservedPairsCap' :
                              (RawSeries.crosstabObservedPairs
                                (env'.lookup .here).value
                                (env'.lookup (.there .here)).value).length ≤ N := by
                            calc
                              _ ≤ ((env'.lookup .here).value.toRawValues.zip
                                (env'.lookup (.there .here)).value.toRawValues).length := by
                                  unfold RawSeries.crosstabObservedPairs
                                    RawSeries.crosstabObservedPairsFromValues
                                  exact List.length_filter_le _ _
                              _ ≤ N := hPairsCap'
                          obtain ⟨hk_out, hb_out⟩ := hctrl_out
                          have hk_eq : env.lookup (.there (.there .here)) =
                              env'.lookup (.there (.there .here)) := by
                            simpa using hk_out
                          have hExec :=
                            RawSeries.giniScoreStringColumnsFixed_eq_spec
                              N rowTargets colTargets (env.lookup .here).value
                              (env.lookup (.there .here)).value
                              (env.lookup (.there (.there .here)))
                              hcolNodup hObservedPairsCap hSafe
                          have hExec' :=
                            RawSeries.giniScoreStringColumnsFixed_eq_spec
                              N rowTargets colTargets (env'.lookup .here).value
                              (env'.lookup (.there .here)).value
                              (env'.lookup (.there (.there .here)))
                              hcolNodup hObservedPairsCap' hSafe'
                          refine ⟨hk_out, hb_out, ?_⟩
                          rw [hExec, hExec']
                          rw [← hk_eq]
                          simp only [RawSeries.crosstabObservedPairs,
                            RawSeries.crosstabObservedPairsFromValues]
                          rw [h1, h2, h1', h2']
                          rw [show List.zip (xs.map proj₁) (xs.map proj₂) =
                                xs.map (fun z => (proj₁ z, proj₂ z)) by
                              simp [List.zip],
                              show List.zip (ys.map proj₁) (ys.map proj₂) =
                                ys.map (fun z => (proj₁ z, proj₂ z)) by
                              simp [List.zip]]
                          let p : (RawValue × RawValue) → Bool := fun q =>
                            match q.1, q.2 with
                            | RawValue.missing, _ => false
                            | _, RawValue.string _ => true
                            | _, _ => false
                          change Metric.int.dist
                              (giniScorePairsFixed
                                (env.lookup (.there (.there .here))) rowTargets colTargets
                                ((xs.map (fun z => (proj₁ z, proj₂ z))).filter p))
                              (giniScorePairsFixed
                                (env.lookup (.there (.there .here))) rowTargets colTargets
                                ((ys.map (fun z => (proj₁ z, proj₂ z))).filter p)) ≤ _
                          have hxsys_lcs : lcsDist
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
                          have hxsys_filtered : lcsDist
                              ((xs.map (fun z => (proj₁ z, proj₂ z))).filter p)
                              ((ys.map (fun z => (proj₁ z, proj₂ z))).filter p) ≤ B := by
                            exact (lcsDist_filter_le p _ _).trans hxsys_lcs
                          calc
                            Metric.int.dist
                                (giniScorePairsFixed
                                  (env.lookup (.there (.there .here)))
                                  rowTargets colTargets
                                  ((xs.map (fun z => (proj₁ z, proj₂ z))).filter p))
                                (giniScorePairsFixed
                                  (env.lookup (.there (.there .here)))
                                  rowTargets colTargets
                                  ((ys.map (fun z => (proj₁ z, proj₂ z))).filter p))
                              ≤ lcsDist
                                  ((xs.map (fun z => (proj₁ z, proj₂ z))).filter p)
                                  ((ys.map (fun z => (proj₁ z, proj₂ z))).filter p) *
                                  (2 * fixedScale
                                    (env.lookup (.there (.there .here)))) :=
                                giniScorePairsFixed_editPath_dist_le
                                  (env.lookup (.there (.there .here)))
                                  hrowNodup hcolNodup
                                  (lcsDist_spec
                                    ((xs.map (fun z => (proj₁ z, proj₂ z))).filter p)
                                    ((ys.map (fun z => (proj₁ z, proj₂ z))).filter p))
                            _ ≤ B * (2 * fixedScale
                                  (env.lookup (.there (.there .here)))) :=
                                Nat.mul_le_mul_right _ hxsys_filtered
                            _ = giniScoreBoundInt B
                                  (env.lookup (.there (.there .here))) := by
                                unfold giniScoreBoundInt
                                ring
            | user maxFreq =>
              simp [hColUnit] at happly₁
          · have halign' : ¬ ((env'.lookup .here).align =
                (env'.lookup (.there .here)).align) := by
              intro h'
              apply halign
              rw [ha₁, ha₂]
              exact h'
            simp [halign] at happly₁
        · simp only at happly₁
          rw [dif_neg hSafe] at happly₁
          simp at happly₁
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono


end Extra

end PrivJail
