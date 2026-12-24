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

import PrivJail.Raw.Pandas.Validity
import PrivJail.Raw.Numpy.Proofs

/-!
  Structural contracts for raw pandas primitives that are consumed only by proof layers.
-/

namespace PrivJail

/-! ### Representation and conversion boundary facts -/

@[simp] theorem rawDataFrameColumnNames_model (df : RawDataFrame) :
    rawDataFrameColumnNames df = df.columns := rfl

namespace SeriesPrim

@[simp] theorem toFloatView_model (xs : List UInt64) :
    toFloatView xs = xs.map floatOfBits := rfl

end SeriesPrim

namespace RawSeries

@[simp] theorem withInt64Values_values (s : RawSeries) (xs : List Int64) :
    (s.withInt64Values xs).values = .int64 xs := rfl

@[simp] theorem withBoolValues_values (s : RawSeries) (xs : List Bool) :
    (s.withBoolValues xs).values = .bool xs := rfl

@[simp] theorem sumInt64_model (s : RawSeries) :
    sumInt64 s = SeriesPrim.fastSumInt64 s.toInt64List := rfl

@[simp] theorem maxInt64_model (s : RawSeries) :
    maxInt64 s = SeriesPrim.fastMaxInt64 s.toInt64List := rfl

end RawSeries

theorem RawDataFrame.toInt64NDArray_splitAxis0 (df : RawDataFrame) (ncols : ℕ) :
    (df.toInt64NDArray ncols).splitAxis0 =
      df.rows.map (RawRow.toInt64NDArrayRow ncols) := by
  have hper_block : ∀ b ∈ df.rows.map (RawRow.toInt64List ncols), b.length = ncols := by
    intro b hb
    rw [List.mem_map] at hb
    obtain ⟨row, _, rfl⟩ := hb
    exact RawRow.toInt64List_length ncols row
  show (⟨[df.rows.length, ncols], (df.rows.map (RawRow.toInt64List ncols)).flatten⟩
        : RawNDArray Int64).splitAxis0 = _
  rw [RawNDArray.splitAxis0_rank2]
  apply List.ext_getElem
  · simp [List.length_ofFn, List.length_map]
  · intro i hi₁ hi₂
    rw [List.length_ofFn] at hi₁
    rw [List.length_map] at hi₂
    have hi_blocks : i < (df.rows.map (RawRow.toInt64List ncols)).length := by
      rw [List.length_map]; exact hi₂
    have hext := flatten_block_extract (df.rows.map (RawRow.toInt64List ncols))
                    ncols hper_block i hi_blocks
    rw [List.getElem_ofFn, List.getElem_map]
    show (⟨[ncols],
        (((df.rows.map (RawRow.toInt64List ncols)).flatten).drop (i * ncols)).take ncols⟩
          : RawNDArray Int64) = RawRow.toInt64NDArrayRow ncols df.rows[i]
    rw [hext]
    rw [List.get_eq_getElem, List.getElem_map]
    rfl

theorem RawDataFrame.toInt64NDArray_data_length (df : RawDataFrame) (ncols : ℕ) :
    (df.toInt64NDArray ncols).data.length = df.rows.length * ncols := by
  show ((df.rows.map (RawRow.toInt64List ncols)).flatten).length = df.rows.length * ncols
  induction df.rows with
  | nil => simp
  | cons row rest ih =>
      show (((row :: rest).map (RawRow.toInt64List ncols)).flatten).length =
        (row :: rest).length * ncols
      rw [List.map_cons, List.flatten_cons, List.length_append,
          RawRow.toInt64List_length, ih]
      simp [Nat.succ_mul, Nat.add_comm]

theorem RawDataFrame.toInt64NDArray_valid (df : RawDataFrame) (ncols : ℕ) :
    (df.toInt64NDArray ncols).Valid := by
  show (df.toInt64NDArray ncols).data.length =
       (df.toInt64NDArray ncols).shape.natProd
  rw [RawDataFrame.toInt64NDArray_data_length]
  show df.rows.length * ncols = ([df.rows.length, ncols] : List ℕ).natProd
  show df.rows.length * ncols = df.rows.length * (ncols * 1)
  simp

theorem RawDataFrame.toFloat64NDArray_splitAxis0 (df : RawDataFrame) (ncols : ℕ) :
    (df.toFloat64NDArray ncols).splitAxis0 =
      df.rows.map (RawRow.toFloat64NDArrayRow ncols) := by
  have hper_block : ∀ b ∈ df.rows.map (RawRow.toFloat64List ncols), b.length = ncols := by
    intro b hb
    rw [List.mem_map] at hb
    obtain ⟨row, _, rfl⟩ := hb
    exact RawRow.toFloat64List_length ncols row
  show (⟨[df.rows.length, ncols], (df.rows.map (RawRow.toFloat64List ncols)).flatten⟩
        : RawNDArray Float).splitAxis0 = _
  rw [RawNDArray.splitAxis0_rank2]
  apply List.ext_getElem
  · simp [List.length_ofFn, List.length_map]
  · intro i hi₁ hi₂
    rw [List.length_ofFn] at hi₁
    rw [List.length_map] at hi₂
    have hi_blocks : i < (df.rows.map (RawRow.toFloat64List ncols)).length := by
      rw [List.length_map]; exact hi₂
    have hext := flatten_block_extract (df.rows.map (RawRow.toFloat64List ncols))
                    ncols hper_block i hi_blocks
    rw [List.getElem_ofFn, List.getElem_map]
    show (⟨[ncols],
        (((df.rows.map (RawRow.toFloat64List ncols)).flatten).drop (i * ncols)).take ncols⟩
          : RawNDArray Float) = RawRow.toFloat64NDArrayRow ncols df.rows[i]
    rw [hext]
    rw [List.get_eq_getElem, List.getElem_map]
    rfl

theorem RawDataFrame.toFloat64NDArray_data_length (df : RawDataFrame) (ncols : ℕ) :
    (df.toFloat64NDArray ncols).data.length = df.rows.length * ncols := by
  show ((df.rows.map (RawRow.toFloat64List ncols)).flatten).length = df.rows.length * ncols
  induction df.rows with
  | nil => simp
  | cons row rest ih =>
      show (((row :: rest).map (RawRow.toFloat64List ncols)).flatten).length =
        (row :: rest).length * ncols
      rw [List.map_cons, List.flatten_cons, List.length_append,
          RawRow.toFloat64List_length, ih]
      simp [Nat.succ_mul, Nat.add_comm]

theorem RawDataFrame.toFloat64NDArray_valid (df : RawDataFrame) (ncols : ℕ) :
    (df.toFloat64NDArray ncols).Valid := by
  show (df.toFloat64NDArray ncols).data.length =
       (df.toFloat64NDArray ncols).shape.natProd
  rw [RawDataFrame.toFloat64NDArray_data_length]
  show df.rows.length * ncols = ([df.rows.length, ncols] : List ℕ).natProd
  show df.rows.length * ncols = df.rows.length * (ncols * 1)
  simp

namespace RawSeries

@[simp] theorem cutIntNullableBins_values (bins : List Int64) (s : RawSeries) :
    (s.cutIntNullableBins bins).values =
      RawSeriesValues.nullableUInt64
        (s.values.toInt64List.map (SeriesPrim.cutIntBinsLabel bins)) := rfl

@[simp] theorem cutIntNullable_values (lo width : Int64) (nbins : Int) (s : RawSeries) :
    (s.cutIntNullable lo width nbins).values =
      RawSeriesValues.nullableUInt64
        (s.values.toInt64List.map (SeriesPrim.cutIntNullableLabel lo width nbins)) := by
  simp [RawSeries.cutIntNullable, SeriesPrim.cutIntNullableLabel]

@[simp] theorem cutIntNullable_toRawValues (lo width : Int64) (nbins : Int)
    (s : RawSeries) :
    (s.cutIntNullable lo width nbins).toRawValues =
      (s.values.toInt64List.map (SeriesPrim.cutIntNullableLabel lo width nbins)).map
        (RawSeriesValues.nullableCell RawValue.uint64) := by
  simp [cutIntNullable, cutIntNullableBins_values, SeriesPrim.cutIntNullableLabel,
    RawSeriesValues.toRawValues]

@[simp] theorem notBool_values (s : RawSeries) :
    s.notBool.values = .bool (s.values.toBoolList.map (fun x => !x)) := rfl

@[simp] theorem notBool_index (s : RawSeries) :
    s.notBool.index = s.index := rfl

@[simp] theorem notBool_name (s : RawSeries) :
    s.notBool.name = s.name := rfl

@[simp] theorem notBool_toRawValues (s : RawSeries) :
    s.notBool.toRawValues =
      (s.values.toBoolList.map (fun x => !x)).map RawValue.bool := rfl

@[simp] theorem absInt_values (s : RawSeries) :
    s.absInt.values =
      .int64 (s.values.toInt64List.map (fun x => if x < 0 then -x else x)) := rfl

@[simp] theorem absInt_index (s : RawSeries) :
    s.absInt.index = s.index := rfl

@[simp] theorem absInt_name (s : RawSeries) :
    s.absInt.name = s.name := rfl

@[simp] theorem absInt_toRawValues (s : RawSeries) :
    s.absInt.toRawValues =
      (s.values.toInt64List.map (fun x => if x < 0 then -x else x)).map RawValue.int64 := rfl

@[simp] theorem negInt_values (s : RawSeries) :
    s.negInt.values = .int64 (s.values.toInt64List.map (fun x => -x)) := rfl

@[simp] theorem negInt_index (s : RawSeries) :
    s.negInt.index = s.index := rfl

@[simp] theorem negInt_name (s : RawSeries) :
    s.negInt.name = s.name := rfl

@[simp] theorem negInt_toRawValues (s : RawSeries) :
    s.negInt.toRawValues =
      (s.values.toInt64List.map (fun x => -x)).map RawValue.int64 := rfl

@[simp] theorem gtConstInt_values (k : Int64) (s : RawSeries) :
    (s.gtConstInt k).values =
      .bool (s.values.toInt64List.map (fun x => decide (x > k))) := rfl

@[simp] theorem gtConstInt_index (k : Int64) (s : RawSeries) :
    (s.gtConstInt k).index = s.index := rfl

@[simp] theorem gtConstInt_name (k : Int64) (s : RawSeries) :
    (s.gtConstInt k).name = s.name := rfl

@[simp] theorem gtConstInt_toRawValues (k : Int64) (s : RawSeries) :
    (s.gtConstInt k).toRawValues =
      (s.values.toInt64List.map (fun x => decide (x > k))).map RawValue.bool := rfl

@[simp] theorem ltConstInt_values (k : Int64) (s : RawSeries) :
    (s.ltConstInt k).values =
      .bool (s.values.toInt64List.map (fun x => decide (x < k))) := rfl

@[simp] theorem ltConstInt_index (k : Int64) (s : RawSeries) :
    (s.ltConstInt k).index = s.index := rfl

@[simp] theorem ltConstInt_name (k : Int64) (s : RawSeries) :
    (s.ltConstInt k).name = s.name := rfl

@[simp] theorem ltConstInt_toRawValues (k : Int64) (s : RawSeries) :
    (s.ltConstInt k).toRawValues =
      (s.values.toInt64List.map (fun x => decide (x < k))).map RawValue.bool := rfl

@[simp] theorem geConstInt_index (k : Int64) (s : RawSeries) :
    (s.geConstInt k).index = s.index := rfl

@[simp] theorem geConstInt_name (k : Int64) (s : RawSeries) :
    (s.geConstInt k).name = s.name := rfl

@[simp] theorem geConstInt_toRawValues (k : Int64) (s : RawSeries) :
    (s.geConstInt k).toRawValues =
      (s.values.toInt64List.map (fun x => decide (x ≥ k))).map RawValue.bool := rfl

@[simp] theorem leConstInt_values (k : Int64) (s : RawSeries) :
    (s.leConstInt k).values =
      .bool (s.values.toInt64List.map (fun x => decide (x ≤ k))) := rfl

@[simp] theorem leConstInt_index (k : Int64) (s : RawSeries) :
    (s.leConstInt k).index = s.index := rfl

@[simp] theorem leConstInt_name (k : Int64) (s : RawSeries) :
    (s.leConstInt k).name = s.name := rfl

@[simp] theorem leConstInt_toRawValues (k : Int64) (s : RawSeries) :
    (s.leConstInt k).toRawValues =
      (s.values.toInt64List.map (fun x => decide (x ≤ k))).map RawValue.bool := rfl

@[simp] theorem eqConstInt_values (k : Int64) (s : RawSeries) :
    (s.eqConstInt k).values =
      .bool (s.values.toInt64List.map (fun x => decide (x = k))) := rfl

@[simp] theorem eqConstInt_index (k : Int64) (s : RawSeries) :
    (s.eqConstInt k).index = s.index := rfl

@[simp] theorem eqConstInt_name (k : Int64) (s : RawSeries) :
    (s.eqConstInt k).name = s.name := rfl

@[simp] theorem eqConstInt_toRawValues (k : Int64) (s : RawSeries) :
    (s.eqConstInt k).toRawValues =
      (s.values.toInt64List.map (fun x => decide (x = k))).map RawValue.bool := rfl

@[simp] theorem neConstInt_values (k : Int64) (s : RawSeries) :
    (s.neConstInt k).values =
      .bool (s.values.toInt64List.map (fun x => decide (x ≠ k))) := rfl

@[simp] theorem neConstInt_index (k : Int64) (s : RawSeries) :
    (s.neConstInt k).index = s.index := rfl

@[simp] theorem neConstInt_name (k : Int64) (s : RawSeries) :
    (s.neConstInt k).name = s.name := rfl

@[simp] theorem neConstInt_toRawValues (k : Int64) (s : RawSeries) :
    (s.neConstInt k).toRawValues =
      (s.values.toInt64List.map (fun x => decide (x ≠ k))).map RawValue.bool := rfl

@[simp] theorem gtConstFloat_values (k : Float) (s : RawSeries) :
    (s.gtConstFloat k).values =
      .bool (s.values.toFloat64List.map (fun b => decide (floatOfBits b > k))) := rfl

@[simp] theorem gtConstFloat_toRawValues (k : Float) (s : RawSeries) :
    (s.gtConstFloat k).toRawValues =
      (s.values.toFloat64List.map (fun b => decide (floatOfBits b > k))).map RawValue.bool := rfl

@[simp] theorem ltConstFloat_values (k : Float) (s : RawSeries) :
    (s.ltConstFloat k).values =
      .bool (s.values.toFloat64List.map (fun b => decide (floatOfBits b < k))) := rfl

@[simp] theorem ltConstFloat_toRawValues (k : Float) (s : RawSeries) :
    (s.ltConstFloat k).toRawValues =
      (s.values.toFloat64List.map (fun b => decide (floatOfBits b < k))).map RawValue.bool := rfl

@[simp] theorem geConstFloat_values (k : Float) (s : RawSeries) :
    (s.geConstFloat k).values =
      .bool (s.values.toFloat64List.map (fun b => decide (floatOfBits b ≥ k))) := rfl

@[simp] theorem geConstFloat_toRawValues (k : Float) (s : RawSeries) :
    (s.geConstFloat k).toRawValues =
      (s.values.toFloat64List.map (fun b => decide (floatOfBits b ≥ k))).map RawValue.bool := rfl

@[simp] theorem leConstFloat_values (k : Float) (s : RawSeries) :
    (s.leConstFloat k).values =
      .bool (s.values.toFloat64List.map (fun b => decide (floatOfBits b ≤ k))) := rfl

@[simp] theorem leConstFloat_toRawValues (k : Float) (s : RawSeries) :
    (s.leConstFloat k).toRawValues =
      (s.values.toFloat64List.map (fun b => decide (floatOfBits b ≤ k))).map RawValue.bool := rfl

@[simp] theorem gtConstUInt64_values (k : UInt64) (s : RawSeries) :
    (s.gtConstUInt64 k).values =
      .bool (s.values.toUInt64List.map (fun x => decide (x > k))) := rfl

@[simp] theorem gtConstUInt64_toRawValues (k : UInt64) (s : RawSeries) :
    (s.gtConstUInt64 k).toRawValues =
      (s.values.toUInt64List.map (fun x => decide (x > k))).map RawValue.bool := rfl

@[simp] theorem ltConstUInt64_values (k : UInt64) (s : RawSeries) :
    (s.ltConstUInt64 k).values =
      .bool (s.values.toUInt64List.map (fun x => decide (x < k))) := rfl

@[simp] theorem ltConstUInt64_toRawValues (k : UInt64) (s : RawSeries) :
    (s.ltConstUInt64 k).toRawValues =
      (s.values.toUInt64List.map (fun x => decide (x < k))).map RawValue.bool := rfl

@[simp] theorem geConstUInt64_values (k : UInt64) (s : RawSeries) :
    (s.geConstUInt64 k).values =
      .bool (s.values.toUInt64List.map (fun x => decide (x ≥ k))) := rfl

@[simp] theorem geConstUInt64_toRawValues (k : UInt64) (s : RawSeries) :
    (s.geConstUInt64 k).toRawValues =
      (s.values.toUInt64List.map (fun x => decide (x ≥ k))).map RawValue.bool := rfl

@[simp] theorem leConstUInt64_values (k : UInt64) (s : RawSeries) :
    (s.leConstUInt64 k).values =
      .bool (s.values.toUInt64List.map (fun x => decide (x ≤ k))) := rfl

@[simp] theorem leConstUInt64_toRawValues (k : UInt64) (s : RawSeries) :
    (s.leConstUInt64 k).toRawValues =
      (s.values.toUInt64List.map (fun x => decide (x ≤ k))).map RawValue.bool := rfl

@[simp] theorem eqConstUInt64_values (k : UInt64) (s : RawSeries) :
    (s.eqConstUInt64 k).values =
      .bool (s.values.toUInt64List.map (fun x => decide (x = k))) := rfl

@[simp] theorem eqConstUInt64_toRawValues (k : UInt64) (s : RawSeries) :
    (s.eqConstUInt64 k).toRawValues =
      (s.values.toUInt64List.map (fun x => decide (x = k))).map RawValue.bool := rfl

@[simp] theorem neConstUInt64_values (k : UInt64) (s : RawSeries) :
    (s.neConstUInt64 k).values =
      .bool (s.values.toUInt64List.map (fun x => decide (x ≠ k))) := rfl

@[simp] theorem neConstUInt64_toRawValues (k : UInt64) (s : RawSeries) :
    (s.neConstUInt64 k).toRawValues =
      (s.values.toUInt64List.map (fun x => decide (x ≠ k))).map RawValue.bool := rfl

@[simp] theorem eqConstBool_values (k : Bool) (s : RawSeries) :
    (s.eqConstBool k).values =
      .bool (s.values.toBoolList.map (fun x => decide (x = k))) := rfl

@[simp] theorem eqConstBool_toRawValues (k : Bool) (s : RawSeries) :
    (s.eqConstBool k).toRawValues =
      (s.values.toBoolList.map (fun x => decide (x = k))).map RawValue.bool := rfl

@[simp] theorem neConstBool_values (k : Bool) (s : RawSeries) :
    (s.neConstBool k).values =
      .bool (s.values.toBoolList.map (fun x => decide (x ≠ k))) := rfl

@[simp] theorem neConstBool_toRawValues (k : Bool) (s : RawSeries) :
    (s.neConstBool k).toRawValues =
      (s.values.toBoolList.map (fun x => decide (x ≠ k))).map RawValue.bool := rfl

@[simp] theorem eqConstString_values (k : String) (s : RawSeries) :
    (s.eqConstString k).values =
      .bool (s.values.toStringList.map (fun x => decide (x = k))) := rfl

@[simp] theorem eqConstString_toRawValues (k : String) (s : RawSeries) :
    (s.eqConstString k).toRawValues =
      (s.values.toStringList.map (fun x => decide (x = k))).map RawValue.bool := rfl

@[simp] theorem neConstString_values (k : String) (s : RawSeries) :
    (s.neConstString k).values =
      .bool (s.values.toStringList.map (fun x => decide (x ≠ k))) := rfl

@[simp] theorem neConstString_toRawValues (k : String) (s : RawSeries) :
    (s.neConstString k).toRawValues =
      (s.values.toStringList.map (fun x => decide (x ≠ k))).map RawValue.bool := rfl

@[simp] theorem andConstBool_values (k : Bool) (s : RawSeries) :
    (s.andConstBool k).values =
      .bool (s.values.toBoolList.map (fun x => x && k)) := rfl

@[simp] theorem andConstBool_toRawValues (k : Bool) (s : RawSeries) :
    (s.andConstBool k).toRawValues =
      (s.values.toBoolList.map (fun x => x && k)).map RawValue.bool := rfl

@[simp] theorem orConstBool_values (k : Bool) (s : RawSeries) :
    (s.orConstBool k).values =
      .bool (s.values.toBoolList.map (fun x => x || k)) := rfl

@[simp] theorem orConstBool_toRawValues (k : Bool) (s : RawSeries) :
    (s.orConstBool k).toRawValues =
      (s.values.toBoolList.map (fun x => x || k)).map RawValue.bool := rfl

@[simp] theorem addConstInt_values (k : Int64) (s : RawSeries) :
    (s.addConstInt k).values =
      .int64 (s.values.toInt64List.map (fun x => x + k)) := rfl

@[simp] theorem addConstInt_toRawValues (k : Int64) (s : RawSeries) :
    (s.addConstInt k).toRawValues =
      (s.values.toInt64List.map (fun x => x + k)).map RawValue.int64 := rfl

@[simp] theorem subConstInt_toRawValues (k : Int64) (s : RawSeries) :
    (s.subConstInt k).toRawValues =
      (s.values.toInt64List.map (fun x => x - k)).map RawValue.int64 := rfl

@[simp] theorem mulConstInt_values (k : Int64) (s : RawSeries) :
    (s.mulConstInt k).values =
      .int64 (s.values.toInt64List.map (fun x => x * k)) := rfl

@[simp] theorem mulConstInt_toRawValues (k : Int64) (s : RawSeries) :
    (s.mulConstInt k).toRawValues =
      (s.values.toInt64List.map (fun x => x * k)).map RawValue.int64 := rfl

@[simp] theorem mulConstFloat_values (k : Float) (s : RawSeries) :
    (s.mulConstFloat k).values =
      .float64 (s.values.toFloat64List.map (fun b => floatBits (floatOfBits b * k))) := rfl

@[simp] theorem mulConstFloat_toRawValues (k : Float) (s : RawSeries) :
    (s.mulConstFloat k).toRawValues =
      (s.values.toFloat64List.map (fun b => floatBits (floatOfBits b * k))).map
        RawValue.float64 := rfl

@[simp] theorem addConstFloat_values (k : Float) (s : RawSeries) :
    (s.addConstFloat k).values =
      .float64 (s.values.toFloat64List.map (fun b => floatBits (floatOfBits b + k))) := rfl

@[simp] theorem addConstFloat_toRawValues (k : Float) (s : RawSeries) :
    (s.addConstFloat k).toRawValues =
      (s.values.toFloat64List.map (fun b => floatBits (floatOfBits b + k))).map
        RawValue.float64 := rfl

@[simp] theorem floorFloat_values (s : RawSeries) :
    s.floorFloat.values =
      .float64 (s.values.toFloat64List.map (fun b => floatBits (Float.floor (floatOfBits b)))) := rfl

@[simp] theorem floorFloat_toRawValues (s : RawSeries) :
    s.floorFloat.toRawValues =
      (s.values.toFloat64List.map (fun b => floatBits (Float.floor (floatOfBits b)))).map
        RawValue.float64 := rfl

@[simp] theorem whereConstInt_toRawValues (cond : RawSeries) (other : Int64) (s : RawSeries) :
    (RawSeries.whereConstInt cond other s).toRawValues =
      (s.values.toInt64List.zipWith
        (fun x keep => if keep then x else other)
        cond.values.toBoolList).map RawValue.int64 := rfl

@[simp] theorem clipFloat_values (lo hi : Float) (s : RawSeries) :
    (s.clipFloat lo hi).values =
      .float64 (s.values.toFloat64List.map (fun b =>
        SeriesPrim.clipFloatBitsCell lo hi b)) := rfl

@[simp] theorem clipFloat_toRawValues (lo hi : Float) (s : RawSeries) :
    (s.clipFloat lo hi).toRawValues =
      (s.values.toFloat64List.map (fun b =>
        SeriesPrim.clipFloatBitsCell lo hi b)).map
        RawValue.float64 := rfl

@[simp] theorem clipInt_values (lo hi : Int64) (s : RawSeries) :
    (s.clipInt lo hi).values =
      .int64 (s.values.toInt64List.map
        (fun n => if n < lo then lo else if hi < n then hi else n)) := rfl

@[simp] theorem clipInt_toRawValues (lo hi : Int64) (s : RawSeries) :
    (s.clipInt lo hi).toRawValues =
      (s.values.toInt64List.map
        (fun n => if n < lo then lo else if hi < n then hi else n)).map RawValue.int64 := rfl

@[simp] theorem betweenInt_values (lo hi : Int64) (s : RawSeries) :
    (s.betweenInt lo hi).values =
      .bool (s.values.toInt64List.map (fun n => decide (lo ≤ n) && decide (n ≤ hi))) := rfl

@[simp] theorem betweenInt_toRawValues (lo hi : Int64) (s : RawSeries) :
    (s.betweenInt lo hi).toRawValues =
      (s.values.toInt64List.map (fun n => decide (lo ≤ n) && decide (n ≤ hi))).map RawValue.bool := rfl

@[simp] theorem rename_values (name : String) (s : RawSeries) :
    (s.rename name).values = s.values := rfl

@[simp] theorem rename_name (name : String) (s : RawSeries) :
    (s.rename name).name = some name := rfl

@[simp] theorem astypeInt64FromUInt64_values (xs : List UInt64) (idx : RawIndex)
    (name : Option String) :
    ({ values := .uint64 xs, index := idx, name := name } : RawSeries).astypeInt64FromUInt64.values =
      .int64 (xs.map (fun u => Int64.ofNat u.toNat)) := rfl

@[simp] theorem astypeInt64FromBool_values (xs : List Bool) (idx : RawIndex)
    (name : Option String) :
    ({ values := .bool xs, index := idx, name := name } : RawSeries).astypeInt64FromBool.values =
      .int64 (xs.map (fun b => if b then 1 else 0)) := rfl

@[simp] theorem astypeInt64FromUInt64_toRawValues (xs : List UInt64) (idx : RawIndex)
    (name : Option String) :
    ({ values := .uint64 xs, index := idx, name := name } : RawSeries).astypeInt64FromUInt64.toRawValues =
      (xs.map (fun u => Int64.ofNat u.toNat)).map RawValue.int64 := rfl

@[simp] theorem astypeInt64FromBool_toRawValues (xs : List Bool) (idx : RawIndex)
    (name : Option String) :
    ({ values := .bool xs, index := idx, name := name } : RawSeries).astypeInt64FromBool.toRawValues =
      (xs.map (fun b => if b then 1 else 0)).map RawValue.int64 := rfl

@[simp] theorem reindexByRawValues_index (targets : List RawValue)
    (fill : Int64) (s : RawSeries) (hunique : RawSeries.IndexUnique s) :
    (s.reindexByRawValues targets fill hunique).index
      = targets.map RawValue.toRawIndex := by
  cases s with
  | mk v idx n => cases v <;> rfl

@[simp] theorem reindexByRawValues_name (targets : List RawValue)
    (fill : Int64) (s : RawSeries) (hunique : RawSeries.IndexUnique s) :
    (s.reindexByRawValues targets fill hunique).name = s.name := by
  cases s with
  | mk v idx n => cases v <;> rfl

@[simp] theorem cutIntNullableFloatLabelsBins_values
    (bins : List Int64) (labels : List Float) (s : RawSeries) :
    (s.cutIntNullableFloatLabelsBins bins labels).values =
      RawSeriesValues.nullableFloat64
        (s.values.toInt64List.map (fun x =>
          (SeriesPrim.cutIntBinsLabel bins x).map
            (SeriesPrim.labelFloatBits labels))) := rfl

@[simp] theorem cutIntNullableFloatLabels_values
    (lo width : Int64) (nbins : Int) (labels : List Float) (s : RawSeries) :
    (s.cutIntNullableFloatLabels lo width nbins labels).values =
      RawSeriesValues.nullableFloat64
        (s.values.toInt64List.map (fun x =>
          (SeriesPrim.cutIntNullableLabel lo width nbins x).map
            (SeriesPrim.labelFloatBits labels))) := by
  simp [RawSeries.cutIntNullableFloatLabels, SeriesPrim.cutIntNullableLabel]

end RawSeries

namespace RawDataFrame

private theorem zip_take_right {α β : Type} (xs : List α) (ys : List β)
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

private theorem zip_take_left {α β : Type} (xs : List α) (ys : List β)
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

private theorem zip_take_min {α β : Type} (xs : List α) (ys : List β) :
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
              congrArg (fun zs => (x, y) :: zs) (zip_take_right xs ys h)
          · have h' : ys.length ≤ xs.length := Nat.le_of_lt (Nat.lt_of_not_ge h)
            simpa [Nat.min_eq_right h'] using
              congrArg (fun zs => (x, y) :: zs) (zip_take_left xs ys h')

@[simp] theorem squareInt_index (df : RawDataFrame)
    (hcells : ∀ row, row ∈ df.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n) :
    (df.squareInt hcells).index = df.index := rfl

@[simp] theorem sumRowsInt64_values (df : RawDataFrame) (hcolumns : df.columns ≠ [])
    (hcells : ∀ row, row ∈ df.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n) :
    (df.sumRowsInt64 hcolumns hcells).values =
      .int64 (df.rows.map sumInt64Row) := rfl

@[simp] theorem sumRowsInt64_index (df : RawDataFrame) (hcolumns : df.columns ≠ [])
    (hcells : ∀ row, row ∈ df.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n) :
    (df.sumRowsInt64 hcolumns hcells).index = df.index := rfl

@[simp] theorem sumRowsInt64_name (df : RawDataFrame) (hcolumns : df.columns ≠ [])
    (hcells : ∀ row, row ∈ df.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n) :
    (df.sumRowsInt64 hcolumns hcells).name = none := rfl

@[simp] theorem maskRowsBySeriesCore_rows (df : RawDataFrame) (mask : RawSeries)
    (hlen : df.rows.length = mask.values.length) :
    (df.maskRowsBySeriesCore mask hlen).rows =
      (df.rows.zip mask.toBoolList).filterMap
        (fun (r, b) => if b then some r else none) := rfl

@[simp] theorem maskRowsBySeries_rows (df : RawDataFrame) (mask : RawSeries) :
    (df.maskRowsBySeries mask).rows =
      (df.rows.zip mask.toBoolList).filterMap
        (fun (r, b) => if b then some r else none) := by
  cases mask with
  | mk values index name =>
      cases values with
      | bool xs =>
          change ((df.rows.take (min df.rows.length xs.length)).zip
              (xs.take (min df.rows.length xs.length))).filterMap
              (fun (r, b) => if b then some r else none) =
            (df.rows.zip xs).filterMap
              (fun (r, b) => if b then some r else none)
          exact congrArg (List.filterMap (fun (r, b) => if b then some r else none))
            (zip_take_min df.rows xs)
      | int64 xs => simp [RawDataFrame.maskRowsBySeries,
          RawDataFrame.maskRowsBySeriesCore, RawDataFrame.headRows,
          RawSeries.takeRows, RawSeries.takeValues, RawSeries.materializeBool,
          RawSeries.toBoolList, RawSeriesValues.toBoolList]
      | nullableInt64 xs => simp [RawDataFrame.maskRowsBySeries,
          RawDataFrame.maskRowsBySeriesCore, RawDataFrame.headRows,
          RawSeries.takeRows, RawSeries.takeValues, RawSeries.materializeBool,
          RawSeries.toBoolList, RawSeriesValues.toBoolList]
      | uint64 xs => simp [RawDataFrame.maskRowsBySeries,
          RawDataFrame.maskRowsBySeriesCore, RawDataFrame.headRows,
          RawSeries.takeRows, RawSeries.takeValues, RawSeries.materializeBool,
          RawSeries.toBoolList, RawSeriesValues.toBoolList]
      | nullableUInt64 xs => simp [RawDataFrame.maskRowsBySeries,
          RawDataFrame.maskRowsBySeriesCore, RawDataFrame.headRows,
          RawSeries.takeRows, RawSeries.takeValues, RawSeries.materializeBool,
          RawSeries.toBoolList, RawSeriesValues.toBoolList]
      | nullableBool xs => simp [RawDataFrame.maskRowsBySeries,
          RawDataFrame.maskRowsBySeriesCore, RawDataFrame.headRows,
          RawSeries.takeRows, RawSeries.takeValues, RawSeries.materializeBool,
          RawSeries.toBoolList, RawSeriesValues.toBoolList]
      | string xs => simp [RawDataFrame.maskRowsBySeries,
          RawDataFrame.maskRowsBySeriesCore, RawDataFrame.headRows,
          RawSeries.takeRows, RawSeries.takeValues, RawSeries.materializeBool,
          RawSeries.toBoolList, RawSeriesValues.toBoolList]
      | nullableString xs => simp [RawDataFrame.maskRowsBySeries,
          RawDataFrame.maskRowsBySeriesCore, RawDataFrame.headRows,
          RawSeries.takeRows, RawSeries.takeValues, RawSeries.materializeBool,
          RawSeries.toBoolList, RawSeriesValues.toBoolList]
      | float64 xs => simp [RawDataFrame.maskRowsBySeries,
          RawDataFrame.maskRowsBySeriesCore, RawDataFrame.headRows,
          RawSeries.takeRows, RawSeries.takeValues, RawSeries.materializeBool,
          RawSeries.toBoolList, RawSeriesValues.toBoolList]
      | nullableFloat64 xs => simp [RawDataFrame.maskRowsBySeries,
          RawDataFrame.maskRowsBySeriesCore, RawDataFrame.headRows,
          RawSeries.takeRows, RawSeries.takeValues, RawSeries.materializeBool,
          RawSeries.toBoolList, RawSeriesValues.toBoolList]

@[simp] theorem maskRowsBySeries_columns (df : RawDataFrame) (mask : RawSeries) :
    (df.maskRowsBySeries mask).columns = df.columns := rfl

@[simp] theorem dropna_rows (df : RawDataFrame) :
    df.dropna.rows = df.rows.filter (fun row => !rowHasMissing row) := rfl

@[simp] theorem dropna_columns (df : RawDataFrame) :
    df.dropna.columns = df.columns := rfl

@[simp] theorem setColumnByIndexCore_rows (i : ℕ) (df : RawDataFrame) (s : RawSeries) :
    (df.setColumnByIndexCore i s).rows =
      (df.rows.zip s.toRawValues).map (fun (r, v) => r.set i v) := rfl

@[simp] theorem setColumnByIndexCore_columns (i : ℕ) (df : RawDataFrame) (s : RawSeries) :
    (df.setColumnByIndexCore i s).columns = df.columns := rfl

@[simp] theorem appendColumnByNameCore_rows (name : String) (df : RawDataFrame)
    (s : RawSeries) :
    (df.appendColumnByNameCore name s).rows =
      (df.rows.zip s.toRawValues).map (fun (r, v) => r ++ [v]) := rfl

@[simp] theorem appendColumnByNameCore_columns (name : String) (df : RawDataFrame)
    (s : RawSeries) :
    (df.appendColumnByNameCore name s).columns = df.columns ++ [name] := rfl

@[simp] theorem colInt64Series_values (i : ℕ) (df : RawDataFrame) :
    (df.colInt64Series i).values = .int64 (df.colInt64 i) := rfl

@[simp] theorem colNullableInt64Series_values (i : ℕ) (df : RawDataFrame) :
    (df.colNullableInt64Series i).values = .nullableInt64 (df.colNullableInt64 i) := rfl

@[simp] theorem colUInt64Series_values (i : ℕ) (df : RawDataFrame) :
    (df.colUInt64Series i).values = .uint64 (df.colUInt64 i) := rfl

@[simp] theorem colNullableUInt64Series_values (i : ℕ) (df : RawDataFrame) :
    (df.colNullableUInt64Series i).values = .nullableUInt64 (df.colNullableUInt64 i) := rfl

@[simp] theorem colBoolSeries_values (i : ℕ) (df : RawDataFrame) :
    (df.colBoolSeries i).values = .bool (df.colBool i) := rfl

@[simp] theorem colNullableBoolSeries_values (i : ℕ) (df : RawDataFrame) :
    (df.colNullableBoolSeries i).values = .nullableBool (df.colNullableBool i) := rfl

@[simp] theorem colStringSeries_values (i : ℕ) (df : RawDataFrame) :
    (df.colStringSeries i).values = .string (df.colString i) := rfl

@[simp] theorem colNullableStringSeries_values (i : ℕ) (df : RawDataFrame) :
    (df.colNullableStringSeries i).values = .nullableString (df.colNullableString i) := rfl

@[simp] theorem colFloat64Series_values (i : ℕ) (df : RawDataFrame) :
    (df.colFloat64Series i).values = .float64 (df.colFloat64 i) := rfl

@[simp] theorem colNullableFloat64Series_values (i : ℕ) (df : RawDataFrame) :
    (df.colNullableFloat64Series i).values = .nullableFloat64 (df.colNullableFloat64 i) := rfl

@[simp] theorem colInt64Series_index (i : ℕ) (df : RawDataFrame) :
    (df.colInt64Series i).index = df.index := rfl

@[simp] theorem colNullableInt64Series_index (i : ℕ) (df : RawDataFrame) :
    (df.colNullableInt64Series i).index = df.index := rfl

@[simp] theorem colUInt64Series_index (i : ℕ) (df : RawDataFrame) :
    (df.colUInt64Series i).index = df.index := rfl

@[simp] theorem colNullableUInt64Series_index (i : ℕ) (df : RawDataFrame) :
    (df.colNullableUInt64Series i).index = df.index := rfl

@[simp] theorem colBoolSeries_index (i : ℕ) (df : RawDataFrame) :
    (df.colBoolSeries i).index = df.index := rfl

@[simp] theorem colNullableBoolSeries_index (i : ℕ) (df : RawDataFrame) :
    (df.colNullableBoolSeries i).index = df.index := rfl

@[simp] theorem colStringSeries_index (i : ℕ) (df : RawDataFrame) :
    (df.colStringSeries i).index = df.index := rfl

@[simp] theorem colNullableStringSeries_index (i : ℕ) (df : RawDataFrame) :
    (df.colNullableStringSeries i).index = df.index := rfl

@[simp] theorem colFloat64Series_index (i : ℕ) (df : RawDataFrame) :
    (df.colFloat64Series i).index = df.index := rfl

@[simp] theorem colNullableFloat64Series_index (i : ℕ) (df : RawDataFrame) :
    (df.colNullableFloat64Series i).index = df.index := rfl

@[simp] theorem colInt64Series_name (i : ℕ) (df : RawDataFrame) :
    (df.colInt64Series i).name = df.columns[i]? := rfl

@[simp] theorem colNullableInt64Series_name (i : ℕ) (df : RawDataFrame) :
    (df.colNullableInt64Series i).name = df.columns[i]? := rfl

@[simp] theorem colUInt64Series_name (i : ℕ) (df : RawDataFrame) :
    (df.colUInt64Series i).name = df.columns[i]? := rfl

@[simp] theorem colNullableUInt64Series_name (i : ℕ) (df : RawDataFrame) :
    (df.colNullableUInt64Series i).name = df.columns[i]? := rfl

@[simp] theorem colBoolSeries_name (i : ℕ) (df : RawDataFrame) :
    (df.colBoolSeries i).name = df.columns[i]? := rfl

@[simp] theorem colNullableBoolSeries_name (i : ℕ) (df : RawDataFrame) :
    (df.colNullableBoolSeries i).name = df.columns[i]? := rfl

@[simp] theorem colStringSeries_name (i : ℕ) (df : RawDataFrame) :
    (df.colStringSeries i).name = df.columns[i]? := rfl

@[simp] theorem colNullableStringSeries_name (i : ℕ) (df : RawDataFrame) :
    (df.colNullableStringSeries i).name = df.columns[i]? := rfl

@[simp] theorem colFloat64Series_name (i : ℕ) (df : RawDataFrame) :
    (df.colFloat64Series i).name = df.columns[i]? := rfl

@[simp] theorem colNullableFloat64Series_name (i : ℕ) (df : RawDataFrame) :
    (df.colNullableFloat64Series i).name = df.columns[i]? := rfl

@[simp] theorem colInt64Series_toRawValues (i : ℕ) (df : RawDataFrame) :
    (df.colInt64Series i).toRawValues = (df.colInt64 i).map RawValue.int64 := by
  simp [colInt64Series, RawSeries.toRawValues_eq, RawSeriesValues.toRawValues]

@[simp] theorem colNullableInt64Series_toRawValues (i : ℕ) (df : RawDataFrame) :
    (df.colNullableInt64Series i).toRawValues =
      (df.colNullableInt64 i).map (RawSeriesValues.nullableCell RawValue.int64) := by
  simp [colNullableInt64Series, RawSeries.toRawValues_eq, RawSeriesValues.toRawValues]

@[simp] theorem colUInt64Series_toRawValues (i : ℕ) (df : RawDataFrame) :
    (df.colUInt64Series i).toRawValues = (df.colUInt64 i).map RawValue.uint64 := by
  simp [colUInt64Series, RawSeries.toRawValues_eq, RawSeriesValues.toRawValues]

@[simp] theorem colNullableUInt64Series_toRawValues (i : ℕ) (df : RawDataFrame) :
    (df.colNullableUInt64Series i).toRawValues =
      (df.colNullableUInt64 i).map (RawSeriesValues.nullableCell RawValue.uint64) := by
  simp [colNullableUInt64Series, RawSeries.toRawValues_eq, RawSeriesValues.toRawValues]

@[simp] theorem colBoolSeries_toRawValues (i : ℕ) (df : RawDataFrame) :
    (df.colBoolSeries i).toRawValues = (df.colBool i).map RawValue.bool := by
  simp [colBoolSeries, RawSeries.toRawValues_eq, RawSeriesValues.toRawValues]

@[simp] theorem colNullableBoolSeries_toRawValues (i : ℕ) (df : RawDataFrame) :
    (df.colNullableBoolSeries i).toRawValues =
      (df.colNullableBool i).map (RawSeriesValues.nullableCell RawValue.bool) := by
  simp [colNullableBoolSeries, RawSeries.toRawValues_eq, RawSeriesValues.toRawValues]

@[simp] theorem colStringSeries_toRawValues (i : ℕ) (df : RawDataFrame) :
    (df.colStringSeries i).toRawValues = (df.colString i).map RawValue.string := by
  simp [colStringSeries, RawSeries.toRawValues_eq, RawSeriesValues.toRawValues]

@[simp] theorem colNullableStringSeries_toRawValues (i : ℕ) (df : RawDataFrame) :
    (df.colNullableStringSeries i).toRawValues =
      (df.colNullableString i).map (RawSeriesValues.nullableCell RawValue.string) := by
  simp [colNullableStringSeries, RawSeries.toRawValues_eq, RawSeriesValues.toRawValues]

@[simp] theorem colFloat64Series_toRawValues (i : ℕ) (df : RawDataFrame) :
    (df.colFloat64Series i).toRawValues = (df.colFloat64 i).map RawValue.float64 := by
  simp [colFloat64Series, RawSeries.toRawValues_eq, RawSeriesValues.toRawValues]

@[simp] theorem colNullableFloat64Series_toRawValues (i : ℕ) (df : RawDataFrame) :
    (df.colNullableFloat64Series i).toRawValues =
      (df.colNullableFloat64 i).map (RawSeriesValues.nullableCell RawValue.float64) := by
  simp [colNullableFloat64Series, RawSeries.toRawValues_eq, RawSeriesValues.toRawValues]

@[simp] theorem headRows_rows (k : ℕ) (df : RawDataFrame) :
    (df.headRows k).rows = df.rows.take k := rfl

@[simp] theorem headRows_columns (k : ℕ) (df : RawDataFrame) :
    (df.headRows k).columns = df.columns := rfl

@[simp] theorem tailRows_rows (k : ℕ) (df : RawDataFrame) :
    (df.tailRows k).rows = (df.rows.reverse.take k).reverse := rfl

@[simp] theorem tailRows_columns (k : ℕ) (df : RawDataFrame) :
    (df.tailRows k).columns = df.columns := rfl

@[simp] theorem filterRows_rows (df : RawDataFrame) (pred : RawRow → Bool) :
    (df.filterRows pred).rows = df.rows.filter pred := rfl

@[simp] theorem filterRows_columns (df : RawDataFrame) (pred : RawRow → Bool) :
    (df.filterRows pred).columns = df.columns := rfl

@[simp] theorem groupbySizeByCols2_name (i j : ℕ)
    (targets₁ targets₂ : List RawValue) (df : RawDataFrame) :
    (df.groupbySizeByCols2 i j targets₁ targets₂).name = some "size" := rfl

@[simp] theorem sumInt64Series_values (df : RawDataFrame) :
    df.sumInt64Series.values =
      .int64 (List.ofFn (fun j : Fin df.columns.length =>
        sumInt64ColAt j.val df.rows)) := rfl

@[simp] theorem sumInt64Series_index (df : RawDataFrame) :
    df.sumInt64Series.index = df.columns.map RawIndexValue.string := rfl

@[simp] theorem sumInt64Series_name (df : RawDataFrame) :
    df.sumInt64Series.name = none := rfl

@[simp] theorem reindexColumnsByStrings_index (targets : List String)
    (fill : Int64) (df : RawDataFrame) (hunique : RawDataFrame.ColumnsUnique df) :
    (df.reindexColumnsByStrings targets fill hunique).index = df.index := rfl

@[simp] theorem selectColumns_columns (cols : List ℕ) (df : RawDataFrame) :
    (df.selectColumns cols).columns = cols.map (fun j => match df.columns[j]? with
                                                          | some n => n
                                                          | none => "") := rfl

@[simp] theorem selectColumns_index (cols : List ℕ) (df : RawDataFrame) :
    (df.selectColumns cols).index = df.index := rfl

@[simp] theorem selectColumns_rows_length (cols : List ℕ) (df : RawDataFrame) :
    (df.selectColumns cols).rows.length = df.rows.length := by
  show (df.rows.map _).length = _
  rw [List.length_map]

end RawDataFrame

end PrivJail
