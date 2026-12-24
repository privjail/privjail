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

import PrivJail.Raw.Numpy.Model

/-!
  Structural facts for the pure RawNDArray reference model.

  `Model.lean` contains only executable reference definitions. These facts are
  consumed by proof modules and are not needed to elaborate primitive or
  derived execution definitions.
-/

namespace PrivJail

@[simp] theorem RawNDArrayValue.wrapRaw_dtype (κ : NDArrayDType)
    (x : RawNDArray κ.denote) : (RawNDArrayValue.wrapRaw κ x).dtype = κ := by
  cases κ <;> rfl

@[simp] theorem RawNDArrayValue.wrapRaw_shape (κ : NDArrayDType)
    (x : RawNDArray κ.denote) : (RawNDArrayValue.wrapRaw κ x).shape = x.shape := by
  cases κ <;> rfl

@[simp] theorem RawNDArrayValue.wrapRaw_Valid (κ : NDArrayDType)
    (x : RawNDArray κ.denote) :
    (RawNDArrayValue.wrapRaw κ x).Valid ↔ x.Valid := by
  cases κ <;> rfl

theorem RawNDArrayValue.exists_wrapRaw (v : RawNDArrayValue) :
    ∃ (κ : NDArrayDType) (x : RawNDArray κ.denote),
      v = RawNDArrayValue.wrapRaw κ x := by
  cases v with
  | int64 x => exact ⟨.int64, x, rfl⟩
  | float64 x => exact ⟨.float64, x, rfl⟩
  | uint64 x => exact ⟨.uint64, x, rfl⟩

@[simp] theorem RawNDArrayValue.shape_int64 (x : RawNDArray Int64) :
    (RawNDArrayValue.int64 x).shape = x.shape := rfl

@[simp] theorem RawNDArrayValue.shape_float64 (x : RawNDArray Float) :
    (RawNDArrayValue.float64 x).shape = x.shape := rfl

@[simp] theorem RawNDArrayValue.shape_uint64 (x : RawNDArray UInt64) :
    (RawNDArrayValue.uint64 x).shape = x.shape := rfl

@[simp] theorem RawNDArrayValue.asInt64?_int64 (raw : RawNDArray Int64) :
    (RawNDArrayValue.int64 raw).asInt64? = some raw := rfl

theorem RawNDArrayValue.asInt64?_eq_some
    {v : RawNDArrayValue} {raw : RawNDArray Int64}
    (h : v.asInt64? = some raw) : v = .int64 raw := by
  cases v with
  | int64 r => simp only [RawNDArrayValue.asInt64?, Option.some.injEq] at h; rw [h]
  | float64 _ => simp [RawNDArrayValue.asInt64?] at h
  | uint64 _ => simp [RawNDArrayValue.asInt64?] at h

theorem RawNDArrayValue.asInt64?_eq_none_iff (v : RawNDArrayValue) :
    v.asInt64? = none ↔ v.dtype ≠ .int64 := by
  cases v <;> simp [RawNDArrayValue.asInt64?, RawNDArrayValue.dtype]

@[simp] theorem RawNDArrayValue.intView_int64 (raw : RawNDArray Int64) :
    (RawNDArrayValue.int64 raw).intView = raw.intView := rfl

theorem RawNDArray.intView_shape (x : RawNDArray Int64) :
    x.intView.shape = x.shape := rfl

theorem RawNDArray.intView_data_length (x : RawNDArray Int64) :
    x.intView.data.length = x.data.length := by
  show (x.data.map _).length = _
  rw [List.length_map]

theorem RawNDArray.rowMaxKeepdimFloat_shape (r : RawNDArray Float) :
    (RawNDArray.rowMaxKeepdimFloat r).shape = [1] := rfl

theorem RawNDArray.rowSumKeepdimFloat_shape (r : RawNDArray Float) :
    (RawNDArray.rowSumKeepdimFloat r).shape = [1] := rfl

theorem RawNDArray.rowMaxKeepdimFloat_data_length (shape : List Nat)
    (data : List Float) :
    (RawNDArray.rowMaxKeepdimFloat ⟨shape, data⟩).data.length = 1 := rfl

theorem RawNDArray.rowSumKeepdimFloat_data_length (shape : List Nat)
    (data : List Float) :
    (RawNDArray.rowSumKeepdimFloat ⟨shape, data⟩).data.length = 1 := rfl

theorem RawNDArray.mapAxis0_shape {α : Type} (M : Nat)
    (f : RawNDArray α → RawNDArray α) {x : RawNDArray α} {N rest}
    (hsh : x.shape = N :: rest) :
    (x.mapAxis0 M f).shape = [N, M] := by
  unfold mapAxis0
  rw [hsh]

@[simp] theorem RawNDArray.vecMatFloat_shape (w row : RawNDArray Float) :
    (RawNDArray.vecMatFloat w row).shape = [(w.shape[1]?).getD 0] := rfl

@[simp] theorem RawNDArray.vecMatFloat_data_length (w row : RawNDArray Float) :
    (RawNDArray.vecMatFloat w row).data.length = (w.shape[1]?).getD 0 := by
  show (List.ofFn _).length = _
  rw [List.length_ofFn]

theorem RawNDArray.zipWithByLeft_shape (proj : Float → Float → Float)
    (a b : RawNDArray Float) :
    (RawNDArray.zipWithByLeft proj a b).shape = a.shape := rfl

theorem RawNDArray.singleRowBroadcastOuterAt_shape (D M : Nat)
    (ra rb : RawNDArray Float) :
    (RawNDArray.singleRowBroadcastOuterAt D M ra rb).shape = [D, M] := rfl

theorem RawNDArray.singleRowBroadcastOuterAt_data_length (D M : Nat)
    (ra rb : RawNDArray Float) :
    (RawNDArray.singleRowBroadcastOuterAt D M ra rb).data.length = D * M := by
  show (List.ofFn _).length = D * M
  rw [List.length_ofFn]

theorem RawNDArray.mapAxis0BinaryRank3_shape {α β γ : Type _} (D M : Nat)
    (f : RawNDArray α → RawNDArray β → RawNDArray γ)
    (a : RawNDArray α) (b : RawNDArray β) :
    (RawNDArray.mapAxis0BinaryRank3 D M f a b).shape =
      [(List.zipWith f a.splitAxis0 b.splitAxis0).length, D, M] := rfl

theorem RawNDArray.mapAxis0Binary_shape {α β γ : Type _} (M : Nat)
    (f : RawNDArray α → RawNDArray β → RawNDArray γ)
    (a : RawNDArray α) (b : RawNDArray β) :
    (RawNDArray.mapAxis0Binary M f a b).shape =
      [(List.zipWith f a.splitAxis0 b.splitAxis0).length, M] := rfl

theorem RawNDArray.singleRowConcatAt_shape (D1 D2 : Nat)
    (ra rb : RawNDArray Float) :
    (RawNDArray.singleRowConcatAt D1 D2 ra rb).shape = [D1 + D2] := rfl

theorem RawNDArray.singleRowConcatAt_data_length (D1 D2 : Nat)
    (ra rb : RawNDArray Float) :
    (RawNDArray.singleRowConcatAt D1 D2 ra rb).data.length = D1 + D2 := by
  show (List.ofFn _).length = D1 + D2
  rw [List.length_ofFn]

theorem RawNDArray.singleRowSubKeepdimFloat_shape (D : Nat)
    (row offsets : RawNDArray Float) :
    (RawNDArray.singleRowSubKeepdimFloat D row offsets).shape = [D] := rfl

theorem RawNDArray.singleRowSubKeepdimFloat_data_length (D : Nat)
    (row offsets : RawNDArray Float) :
    (RawNDArray.singleRowSubKeepdimFloat D row offsets).data.length = D := by
  show (List.ofFn _).length = D
  rw [List.length_ofFn]

theorem RawNDArray.singleRowDivKeepdimFloat_shape (D : Nat)
    (row denoms : RawNDArray Float) :
    (RawNDArray.singleRowDivKeepdimFloat D row denoms).shape = [D] := rfl

theorem RawNDArray.singleRowDivKeepdimFloat_data_length (D : Nat)
    (row denoms : RawNDArray Float) :
    (RawNDArray.singleRowDivKeepdimFloat D row denoms).data.length = D := by
  show (List.ofFn _).length = D
  rw [List.length_ofFn]

end PrivJail
