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

import PrivJail.Raw.Numpy.Proofs.PrimitiveFacts

/-!
  Direct structural facts for raw ndarray Python primitives.

  These theorem statements are separated from the executable primitive module
  so `Primitive.lean` remains a reviewable list of trusted execution
  boundaries. Facts required while defining derived compositions stay in the
  smaller `Proofs/PrimitiveFacts.lean` dependency layer.
-/

namespace PrivJail

namespace NDArrayScalarPrim

@[simp] theorem l1NormInt64Exact_eq (x : RawNDArray Int64) :
    l1NormInt64Exact x =
      Int.ofNat ((x.data.map (fun v => v.toInt.natAbs)).sum) := rfl

end NDArrayScalarPrim

@[simp] theorem RawNDArrayValue.reshape_wrapRaw
    (κ : NDArrayDType) (x : RawNDArray κ.denote) (newShape : List Nat) :
    (RawNDArrayValue.wrapRaw κ x).reshape newShape =
      RawNDArrayValue.wrapRaw κ (RawNDArray.reshape x newShape) := by
  cases κ <;> rfl

@[simp] theorem RawNDArrayValue.reshape_dtype
    (newShape : List Nat) (v : RawNDArrayValue) :
    (v.reshape newShape).dtype = v.dtype := by
  cases v <;> rfl

@[simp] theorem RawNDArrayValue.reshape_shape
    (newShape : List Nat) (v : RawNDArrayValue) :
    (v.reshape newShape).shape = newShape := by
  cases v <;> rfl

@[simp] theorem RawNDArrayValue.toInt64_int64 (x : RawNDArray Int64) :
    (RawNDArrayValue.int64 x).toInt64 = x := rfl

theorem RawNDArrayValue.eq_int64_toInt64_of_dtype_int64
    {v : RawNDArrayValue} (h : v.dtype = .int64) :
    v = .int64 v.toInt64 := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.toInt64] at h ⊢

@[simp] theorem RawNDArrayValue.toFloat64_float64 (x : RawNDArray Float) :
    (RawNDArrayValue.float64 x).toFloat64 = x := rfl

theorem RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64
    {v : RawNDArrayValue} (h : v.dtype = .float64) :
    v = .float64 v.toFloat64 := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.toFloat64] at h ⊢

@[simp] theorem RawNDArrayValue.toUInt64_uint64 (x : RawNDArray UInt64) :
    (RawNDArrayValue.uint64 x).toUInt64 = x := rfl

theorem RawNDArrayValue.eq_uint64_toUInt64_of_dtype_uint64
    {v : RawNDArrayValue} (h : v.dtype = .uint64) :
    v = .uint64 v.toUInt64 := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.toUInt64] at h ⊢

theorem RawNDArray.sumColumnsInt64_shape {x : RawNDArray Int64}
    {n : Nat} {inner : List Nat} (hshape : x.shape = n :: inner) :
    (RawNDArray.sumColumnsInt64 x).shape = inner := by
  unfold sumColumnsInt64 sumColumnsInt64Model
  rw [hshape]

/-- Unconditional form, including the scalar junk fallback. -/
theorem RawNDArray.sumColumnsInt64_shape_eq_tail (x : RawNDArray Int64) :
    (RawNDArray.sumColumnsInt64 x).shape = x.shape.tail := by
  unfold sumColumnsInt64 sumColumnsInt64Model
  cases x.shape with
  | nil => rfl
  | cons _ _ => rfl

@[simp] theorem RawNDArray.reshape_shape (x : RawNDArray α) (newShape : List Nat) :
    (RawNDArray.reshape x newShape).shape = newShape := rfl

@[simp] theorem RawNDArray.reshape_data (x : RawNDArray α) (newShape : List Nat) :
    (RawNDArray.reshape x newShape).data = x.data := rfl

theorem RawNDArray.subConstFloat_shape (x : RawNDArray Float) (c : Float) :
    (RawNDArray.subConstFloat x c).shape = x.shape := rfl

@[simp] theorem RawNDArray.histogramDDInt64_shape
    (x : RawNDArray Int64) (edges : List (List Int)) :
    (RawNDArray.histogramDDInt64 x edges).shape =
      edges.map (fun e => e.length - 1) := rfl

theorem RawNDArray.castInt64ToFloat64_shape (x : RawNDArray Int64) :
    (RawNDArray.castInt64ToFloat64 x).shape = x.shape := rfl

theorem RawNDArray.clipFloat_shape (lo hi : Float) (x : RawNDArray Float) :
    (RawNDArray.clipFloat lo hi x).shape = x.shape := rfl

theorem RawNDArray.mulConstFloat_shape (a : Float) (x : RawNDArray Float) :
    (RawNDArray.mulConstFloat a x).shape = x.shape := rfl

theorem RawNDArray.mulScalarFloatToInt64_shape
    (x : RawNDArray Float) (scale : Float) :
    (RawNDArray.mulScalarFloatToInt64 x scale).shape = x.shape := rfl

theorem RawNDArray.addConstFloat_shape (a : Float) (x : RawNDArray Float) :
    (RawNDArray.addConstFloat a x).shape = x.shape := rfl

theorem RawNDArray.floorFloat_shape (x : RawNDArray Float) :
    (RawNDArray.floorFloat x).shape = x.shape := rfl

theorem RawNDArray.clipInt64Cells_shape (lo hi : Int64) (x : RawNDArray Int64) :
    (RawNDArray.clipInt64Cells lo hi x).shape = x.shape := rfl

theorem RawNDArray.absInt64_shape (x : RawNDArray Int64) :
    (RawNDArray.absInt64 x).shape = x.shape := rfl

theorem RawNDArray.signInt64_shape (x : RawNDArray Int64) :
    (RawNDArray.signInt64 x).shape = x.shape := rfl

theorem RawNDArray.squareInt64_shape (x : RawNDArray Int64) :
    (RawNDArray.squareInt64 x).shape = x.shape := rfl

theorem RawNDArray.squareInt64_data_length (x : RawNDArray Int64) :
    (RawNDArray.squareInt64 x).data.length = x.data.length := by
  show (x.data.map _).length = _; rw [List.length_map]

theorem RawNDArray.mulScalarIntInt64_shape (C : Int) (x : RawNDArray Int64) :
    (RawNDArray.mulScalarIntInt64 C x).shape = x.shape := rfl

theorem RawNDArray.floorDivScalarIntInt64_shape (x : RawNDArray Int64) (D : Int) :
    (RawNDArray.floorDivScalarIntInt64 x D).shape = x.shape := rfl

theorem RawNDArray.floorDivScalarPositiveFloorInt64_shape
    (x : RawNDArray Int64) (D : Nat) :
    (RawNDArray.floorDivScalarPositiveFloorInt64 x D).shape = x.shape := rfl

theorem RawNDArray.floorDivScalarPositiveFloorInt64_data_length
    (x : RawNDArray Int64) (D : Nat) :
    (RawNDArray.floorDivScalarPositiveFloorInt64 x D).data.length = x.data.length := by
  show (x.data.map _).length = _; rw [List.length_map]

theorem RawNDArray.mulElementwiseInt64_shape (a b : RawNDArray Int64) :
    (RawNDArray.mulElementwiseInt64 a b).shape = a.shape := rfl

theorem RawNDArray.subElementwiseInt64_shape (a b : RawNDArray Int64) :
    (RawNDArray.subElementwiseInt64 a b).shape = a.shape := rfl

theorem RawNDArray.subElementwiseInt64_data_length_of_eq
    {a b : RawNDArray Int64} (hL : a.data.length = b.data.length) :
    (RawNDArray.subElementwiseInt64 a b).data.length = a.data.length := by
  show (List.zipWith _ _ _).length = _
  rw [List.length_zipWith, hL, Nat.min_self]

theorem RawNDArray.absFloat_shape (x : RawNDArray Float) :
    (RawNDArray.absFloat x).shape = x.shape := rfl

theorem RawNDArray.absFloat_data_length (x : RawNDArray Float) :
    (RawNDArray.absFloat x).data.length = x.data.length := by
  show (x.data.map _).length = _; rw [List.length_map]

theorem RawNDArray.mulScalarFloat_shape (x : RawNDArray Float) (c : Float) :
    (RawNDArray.mulScalarFloat x c).shape = x.shape := rfl

theorem RawNDArray.mulScalarFloat_data_length (x : RawNDArray Float) (c : Float) :
    (RawNDArray.mulScalarFloat x c).data.length = x.data.length := by
  show (x.data.map _).length = _; rw [List.length_map]

theorem RawNDArray.squareFloat_shape (x : RawNDArray Float) :
    (RawNDArray.squareFloat x).shape = x.shape := rfl

theorem RawNDArray.squareFloat_data_length (x : RawNDArray Float) :
    (RawNDArray.squareFloat x).data.length = x.data.length := by
  show (x.data.map _).length = _; rw [List.length_map]

@[simp] theorem RawNDArray.rowSelfDotInt64_eq_sumRows_square
    (x : RawNDArray Int64) :
    RawNDArray.rowSelfDotInt64 x =
    RawNDArray.sumRowsInt64 (RawNDArray.squareInt64 x) := by
  unfold RawNDArray.rowSelfDotInt64
  rfl

theorem RawNDArray.matMulInt64Lattice_shape
    (D M : Nat) (left right : RawNDArray Int64) :
    (RawNDArray.matMulInt64Lattice D M left right).shape = [D, M] := rfl

theorem RawNDArray.matMulInt64Lattice_data_length
    (D M : Nat) (left right : RawNDArray Int64) :
    (RawNDArray.matMulInt64Lattice D M left right).data.length = D * M := by
  unfold RawNDArray.matMulInt64Lattice
  simp

theorem RawNDArray.subFloat_shape (a b : RawNDArray Float) :
    (RawNDArray.subFloat a b).shape = a.shape := rfl

theorem RawNDArray.mulFloat_shape (a b : RawNDArray Float) :
    (RawNDArray.mulFloat a b).shape = a.shape := rfl

theorem RawNDArray.castInt64ToUInt64_shape (x : RawNDArray Int64) :
    (RawNDArray.castInt64ToUInt64 x).shape = x.shape := rfl

theorem RawNDArray.gatherRows_shape (table : RawNDArray Float) (D : Nat)
    (labels : RawNDArray UInt64) :
    (RawNDArray.gatherRows table D labels).shape =
      [labels.data.length, D] := rfl

end PrivJail
