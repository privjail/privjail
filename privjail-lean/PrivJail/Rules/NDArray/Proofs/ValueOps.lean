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

import PrivJail.Rules.NDArray.Impls.ValueOps

noncomputable section

namespace PrivJail

/-! Shape, dtype, and validity facts for operation-specific value wrappers. -/

@[simp] theorem RawNDArrayValue.castInt64ToFloat64_dtype
    (v : RawNDArrayValue) :
    v.castInt64ToFloat64.dtype = .float64 := rfl

theorem RawNDArrayValue.castInt64ToFloat64_shape_of_dtype
    (v : RawNDArrayValue) :
    v.dtype = .int64 → v.castInt64ToFloat64.shape = v.shape := by
  intro h
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.castInt64ToFloat64,
    RawNDArrayValue.toInt64, RawNDArray.castInt64ToFloat64_shape] at h ⊢

theorem RawNDArrayValue.castInt64ToFloat64_valid
    {v : RawNDArrayValue} (hd : v.dtype = .int64) (h : v.Valid) :
    v.castInt64ToFloat64.Valid := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.Valid,
    RawNDArrayValue.castInt64ToFloat64, RawNDArrayValue.toInt64] at hd h ⊢
  exact RawNDArray.castInt64ToFloat64_valid h

@[simp] theorem RawNDArrayValue.sumColumnsInt64_dtype
    (v : RawNDArrayValue) :
    v.sumColumnsInt64.dtype = .int64 := rfl

theorem RawNDArrayValue.sumColumnsInt64_shape_of_dtype
    (v : RawNDArrayValue) :
    v.dtype = .int64 → v.sumColumnsInt64.shape = v.shape.tail := by
  intro h
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.sumColumnsInt64,
    RawNDArray.sumColumnsInt64_shape_eq_tail] at h ⊢

theorem RawNDArrayValue.sumColumnsInt64_valid
    {v : RawNDArrayValue} (hd : v.dtype = .int64) (h : v.Valid) :
    v.sumColumnsInt64.Valid := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.Valid,
    RawNDArrayValue.sumColumnsInt64] at hd h ⊢
  exact RawNDArray.sumColumnsInt64_valid h

@[simp] theorem RawNDArrayValue.castInt64ToUInt64_dtype
    (v : RawNDArrayValue) :
    v.castInt64ToUInt64.dtype = .uint64 := rfl

theorem RawNDArrayValue.castInt64ToUInt64_shape_of_dtype
    (v : RawNDArrayValue) :
    v.dtype = .int64 → v.castInt64ToUInt64.shape = v.shape := by
  intro h
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.castInt64ToUInt64,
    RawNDArrayValue.toInt64, RawNDArray.castInt64ToUInt64_shape] at h ⊢

theorem RawNDArrayValue.castInt64ToUInt64_valid
    {v : RawNDArrayValue} (hd : v.dtype = .int64) (h : v.Valid) :
    v.castInt64ToUInt64.Valid := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.Valid,
    RawNDArrayValue.castInt64ToUInt64, RawNDArrayValue.toInt64] at hd h ⊢
  exact RawNDArray.castInt64ToUInt64_valid h

@[simp] theorem RawNDArrayValue.clipUInt64_dtype
    (K : Nat) (v : RawNDArrayValue) :
    (v.clipUInt64 K).dtype = .uint64 := rfl

theorem RawNDArrayValue.clipUInt64_shape_of_dtype
    (K : Nat) (v : RawNDArrayValue) :
    v.dtype = .uint64 → (v.clipUInt64 K).shape = v.shape := by
  intro h
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.clipUInt64,
    RawNDArrayValue.toUInt64, RawNDArray.clipUInt64_shape] at h ⊢

theorem RawNDArrayValue.clipUInt64_valid
    {K : Nat} {v : RawNDArrayValue} (hd : v.dtype = .uint64) (h : v.Valid) :
    (v.clipUInt64 K).Valid := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.Valid,
    RawNDArrayValue.clipUInt64, RawNDArrayValue.toUInt64] at hd h ⊢
  exact RawNDArray.clipUInt64_valid h

@[simp] theorem RawNDArrayValue.clipInt64_dtype
    (lo hi : Int64) (v : RawNDArrayValue) :
    (v.clipInt64 lo hi).dtype = .int64 := rfl

theorem RawNDArrayValue.clipInt64_shape_of_dtype
    (lo hi : Int64) (v : RawNDArrayValue) :
    v.dtype = .int64 → (v.clipInt64 lo hi).shape = v.shape := by
  intro h
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.clipInt64,
    RawNDArrayValue.toInt64, RawNDArray.clipInt64Cells_shape] at h ⊢

theorem RawNDArrayValue.clipInt64_valid
    {lo hi : Int64} {v : RawNDArrayValue} (hd : v.dtype = .int64) (h : v.Valid) :
    (v.clipInt64 lo hi).Valid := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.Valid,
    RawNDArrayValue.clipInt64, RawNDArrayValue.toInt64] at hd h ⊢
  exact RawNDArray.clipInt64Cells_valid h

@[simp] theorem RawNDArrayValue.expFloat_dtype
    (v : RawNDArrayValue) :
    v.expFloat.dtype = .float64 := rfl

theorem RawNDArrayValue.expFloat_shape_of_dtype
    (v : RawNDArrayValue) :
    v.dtype = .float64 → v.expFloat.shape = v.shape := by
  intro h
  cases v with
  | float64 _ => rfl
  | int64 _ => simp [RawNDArrayValue.dtype] at h
  | uint64 _ => simp [RawNDArrayValue.dtype] at h

theorem RawNDArrayValue.expFloat_valid
    {v : RawNDArrayValue} (hd : v.dtype = .float64) (h : v.Valid) :
    v.expFloat.Valid := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.Valid,
    RawNDArrayValue.expFloat] at hd h ⊢
  exact RawNDArray.map_valid h

@[simp] theorem RawNDArrayValue.maxConstFloat_dtype
    (a : Float) (v : RawNDArrayValue) :
    (v.maxConstFloat a).dtype = .float64 := rfl

theorem RawNDArrayValue.maxConstFloat_shape_of_dtype
    (a : Float) (v : RawNDArrayValue) :
    v.dtype = .float64 → (v.maxConstFloat a).shape = v.shape := by
  intro h
  cases v with
  | float64 _ => rfl
  | int64 _ => simp [RawNDArrayValue.dtype] at h
  | uint64 _ => simp [RawNDArrayValue.dtype] at h

theorem RawNDArrayValue.maxConstFloat_valid
    {a : Float} {v : RawNDArrayValue}
    (hd : v.dtype = .float64) (h : v.Valid) :
    (v.maxConstFloat a).Valid := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.Valid,
    RawNDArrayValue.maxConstFloat] at hd h ⊢
  exact RawNDArray.map_valid h

@[simp] theorem RawNDArrayValue.gtConstFloat_dtype
    (a : Float) (v : RawNDArrayValue) :
    (v.gtConstFloat a).dtype = .float64 := rfl

theorem RawNDArrayValue.gtConstFloat_shape_of_dtype
    (a : Float) (v : RawNDArrayValue) :
    v.dtype = .float64 → (v.gtConstFloat a).shape = v.shape := by
  intro h
  cases v with
  | float64 _ => rfl
  | int64 _ => simp [RawNDArrayValue.dtype] at h
  | uint64 _ => simp [RawNDArrayValue.dtype] at h

theorem RawNDArrayValue.gtConstFloat_valid
    {a : Float} {v : RawNDArrayValue}
    (hd : v.dtype = .float64) (h : v.Valid) :
    (v.gtConstFloat a).Valid := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.Valid,
    RawNDArrayValue.gtConstFloat] at hd h ⊢
  exact RawNDArray.map_valid h

@[simp] theorem RawNDArrayValue.mulConstFloat_dtype
    (a : Float) (v : RawNDArrayValue) :
    (v.mulConstFloat a).dtype = .float64 := rfl

theorem RawNDArrayValue.mulConstFloat_shape_of_dtype
    (a : Float) (v : RawNDArrayValue) :
    v.dtype = .float64 → (v.mulConstFloat a).shape = v.shape := by
  intro h
  cases v with
  | float64 _ => rfl
  | int64 _ => simp [RawNDArrayValue.dtype] at h
  | uint64 _ => simp [RawNDArrayValue.dtype] at h

theorem RawNDArrayValue.mulConstFloat_valid
    {a : Float} {v : RawNDArrayValue}
    (hd : v.dtype = .float64) (h : v.Valid) :
    (v.mulConstFloat a).Valid := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.Valid,
    RawNDArrayValue.mulConstFloat] at hd h ⊢
  exact RawNDArray.map_valid h

@[simp] theorem RawNDArrayValue.addConstFloat_dtype
    (a : Float) (v : RawNDArrayValue) :
    (v.addConstFloat a).dtype = .float64 := rfl

theorem RawNDArrayValue.addConstFloat_shape_of_dtype
    (a : Float) (v : RawNDArrayValue) :
    v.dtype = .float64 → (v.addConstFloat a).shape = v.shape := by
  intro h
  cases v with
  | float64 _ => rfl
  | int64 _ => simp [RawNDArrayValue.dtype] at h
  | uint64 _ => simp [RawNDArrayValue.dtype] at h

theorem RawNDArrayValue.addConstFloat_valid
    {a : Float} {v : RawNDArrayValue}
    (hd : v.dtype = .float64) (h : v.Valid) :
    (v.addConstFloat a).Valid := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.Valid,
    RawNDArrayValue.addConstFloat] at hd h ⊢
  exact RawNDArray.map_valid h

@[simp] theorem RawNDArrayValue.sanitizeFloat_dtype
    (a : Float) (v : RawNDArrayValue) :
    (v.sanitizeFloat a).dtype = .float64 := rfl

theorem RawNDArrayValue.sanitizeFloat_shape_of_dtype
    (a : Float) (v : RawNDArrayValue) :
    v.dtype = .float64 → (v.sanitizeFloat a).shape = v.shape := by
  intro h
  cases v with
  | float64 x => exact RawNDArray.sanitizeFloat_shape a x
  | int64 _ => simp [RawNDArrayValue.dtype] at h
  | uint64 _ => simp [RawNDArrayValue.dtype] at h

theorem RawNDArrayValue.sanitizeFloat_valid
    {a : Float} {v : RawNDArrayValue}
    (hd : v.dtype = .float64) (h : v.Valid) :
    (v.sanitizeFloat a).Valid := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.Valid,
    RawNDArrayValue.sanitizeFloat] at hd h ⊢
  exact RawNDArray.sanitizeFloat_valid h

@[simp] theorem RawNDArrayValue.divConstFloat_dtype
    (a : Float) (v : RawNDArrayValue) :
    (v.divConstFloat a).dtype = .float64 := rfl

theorem RawNDArrayValue.divConstFloat_shape_of_dtype
    (a : Float) (v : RawNDArrayValue) :
    v.dtype = .float64 → (v.divConstFloat a).shape = v.shape := by
  intro h
  cases v with
  | float64 _ => rfl
  | int64 _ => simp [RawNDArrayValue.dtype] at h
  | uint64 _ => simp [RawNDArrayValue.dtype] at h

theorem RawNDArrayValue.divConstFloat_valid
    {a : Float} {v : RawNDArrayValue}
    (hd : v.dtype = .float64) (h : v.Valid) :
    (v.divConstFloat a).Valid := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.Valid,
    RawNDArrayValue.divConstFloat] at hd h ⊢
  exact RawNDArray.map_valid h

@[simp] theorem RawNDArrayValue.subFloat_dtype
    (v1 v2 : RawNDArrayValue) :
    (v1.subFloat v2).dtype = .float64 := rfl

@[simp] theorem RawNDArrayValue.mulFloat_dtype
    (v1 v2 : RawNDArrayValue) :
    (v1.mulFloat v2).dtype = .float64 := rfl

@[simp] theorem RawNDArrayValue.rowMaxsKeepdimsFloat_dtype
    (v : RawNDArrayValue) :
    v.rowMaxsKeepdimsFloat.dtype = .float64 := rfl

@[simp] theorem RawNDArrayValue.rowSumsKeepdimsFloat_dtype
    (v : RawNDArrayValue) :
    v.rowSumsKeepdimsFloat.dtype = .float64 := rfl

@[simp] theorem RawNDArrayValue.subByRowsKeepdimsFloat_dtype
    (v rows : RawNDArrayValue) :
    (v.subByRowsKeepdimsFloat rows).dtype = .float64 := rfl

@[simp] theorem RawNDArrayValue.divByRowsKeepdimsFloat_dtype
    (v rows : RawNDArrayValue) :
    (v.divByRowsKeepdimsFloat rows).dtype = .float64 := rfl

@[simp] theorem RawNDArrayValue.clipFloat_dtype
    (lo hi : Float) (v : RawNDArrayValue) :
    (v.clipFloat lo hi).dtype = .float64 := rfl

theorem RawNDArrayValue.clipFloat_shape_of_dtype
    (lo hi : Float) (v : RawNDArrayValue) (hdt : v.dtype = .float64) :
    (v.clipFloat lo hi).shape = v.shape := by
  have hv := RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 hdt
  rw [hv]
  rfl

@[simp] theorem RawNDArrayValue.matMulRowsFloat_dtype
    (w : RawNDArray Float) (v : RawNDArrayValue) :
    (v.matMulRowsFloat w).dtype = .float64 := rfl

@[simp] theorem RawNDArrayValue.broadcastMulRank3_dtype
    (v1 v2 : RawNDArrayValue) :
    (v1.broadcastMulRank3 v2).dtype = .float64 := rfl

@[simp] theorem RawNDArrayValue.concatAxis1Float_dtype
    (v1 v2 : RawNDArrayValue) :
    (v1.concatAxis1Float v2).dtype = .float64 := rfl

@[simp] theorem RawNDArrayValue.gatherRowsFloat_dtype
    (labels : RawNDArrayValue) (table : RawNDArray Float) (D : ℕ) :
    (labels.gatherRowsFloat table D).dtype = .float64 := rfl

@[simp] theorem RawNDArrayValue.normalizeFloat_dtype
    (v : RawNDArrayValue) :
    v.normalizeFloat.dtype = .float64 := rfl

@[simp] theorem RawNDArrayValue.softmaxFloat_dtype
    (v : RawNDArrayValue) :
    v.softmaxFloat.dtype = .float64 := rfl

@[simp] theorem RawNDArrayValue.l1ClipRowsInt64_dtype
    (C : Nat) (v : RawNDArrayValue) :
    (v.l1ClipRowsInt64 C).dtype = .int64 := rfl

@[simp] theorem RawNDArrayValue.l2ClipRowsInt64_dtype
    (C : Nat) (v : RawNDArrayValue) :
    (v.l2ClipRowsInt64 C).dtype = .int64 := rfl

@[simp] theorem RawNDArrayValue.l2NormalizeRowsInt64_dtype
    (C : Nat) (v : RawNDArrayValue) :
    (v.l2NormalizeRowsInt64 C).dtype = .int64 := rfl

theorem RawNDArrayValue.l1ClipRowsInt64_shape_of_dtype
    (C : Nat) (v : RawNDArrayValue) :
    v.dtype = .int64 → (v.l1ClipRowsInt64 C).shape = v.shape := by
  intro h
  cases v <;> simp [RawNDArrayValue.dtype] at h ⊢
  exact RawNDArray.l1ClipRowsInt64FloorSlack_shape C _

theorem RawNDArrayValue.l2ClipRowsInt64_shape_of_dtype
    (C : Nat) (v : RawNDArrayValue) :
    v.dtype = .int64 → (v.l2ClipRowsInt64 C).shape = v.shape := by
  intro h
  cases v <;> simp [RawNDArrayValue.dtype] at h ⊢
  exact RawNDArray.l2ClipRowsInt64FloorSlack_shape C _

theorem RawNDArrayValue.l2NormalizeRowsInt64_shape_of_dtype
    (C : Nat) (v : RawNDArrayValue) :
    v.dtype = .int64 → (v.l2NormalizeRowsInt64 C).shape = v.shape := by
  intro h
  cases v <;> simp [RawNDArrayValue.dtype] at h ⊢
  exact RawNDArray.l2NormalizeRowsInt64_shape C _

theorem RawNDArrayValue.l1ClipRowsInt64_valid
    {C : Nat} {v : RawNDArrayValue} (hd : v.dtype = .int64) (h : v.Valid) :
    (v.l1ClipRowsInt64 C).Valid := by
  cases v <;> simp [RawNDArrayValue.dtype] at hd ⊢
  exact RawNDArray.l1ClipRowsInt64FloorSlack_valid h

theorem RawNDArrayValue.l2ClipRowsInt64_valid
    {C : Nat} {v : RawNDArrayValue} (hd : v.dtype = .int64) (h : v.Valid) :
    (v.l2ClipRowsInt64 C).Valid := by
  cases v <;> simp [RawNDArrayValue.dtype] at hd ⊢
  exact RawNDArray.l2ClipRowsInt64FloorSlack_valid h

theorem RawNDArrayValue.l2NormalizeRowsInt64_valid
    {C : Nat} {v : RawNDArrayValue} (hd : v.dtype = .int64) (h : v.Valid) :
    (v.l2NormalizeRowsInt64 C).Valid := by
  cases v <;> simp [RawNDArrayValue.dtype] at hd ⊢
  exact RawNDArray.l2NormalizeRowsInt64_valid h

@[simp] theorem RawNDArrayValue.l1ScaleRowsToRadiusInt64_dtype
    (C : Nat) (v : RawNDArrayValue) :
    (v.l1ScaleRowsToRadiusInt64 C).dtype = .int64 := rfl

theorem RawNDArrayValue.l1ScaleRowsToRadiusInt64_shape_of_dtype
    (C : Nat) (v : RawNDArrayValue) :
    v.dtype = .int64 → (v.l1ScaleRowsToRadiusInt64 C).shape = v.shape := by
  intro h
  cases v <;> simp [RawNDArrayValue.dtype,
    RawNDArrayValue.l1ScaleRowsToRadiusInt64, RawNDArrayValue.toInt64,
    RawNDArray.l1ScaleRowsToRadiusInt64_shape] at h ⊢

theorem RawNDArrayValue.l1ScaleRowsToRadiusInt64_valid
    {C : Nat} {v : RawNDArrayValue} (hd : v.dtype = .int64) (h : v.Valid) :
    (v.l1ScaleRowsToRadiusInt64 C).Valid := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.Valid,
    RawNDArrayValue.l1ScaleRowsToRadiusInt64, RawNDArrayValue.toInt64] at hd h ⊢
  exact RawNDArray.l1ScaleRowsToRadiusInt64_valid h

end PrivJail
