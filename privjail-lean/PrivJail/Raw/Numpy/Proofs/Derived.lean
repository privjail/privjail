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

import PrivJail.Raw.Numpy.Derived
import PrivJail.Raw.Numpy.Proofs.PrimitiveFacts
import Mathlib.Tactic.Ring

/-!
  Structural and correspondence facts for RawNDArray derived compositions.

  `Derived.lean` stays focused on executable compositions and mathematical
  reference definitions. Proof-only list workers and all theorems about those
  definitions live here.
-/

namespace PrivJail

@[simp] theorem RawNDArray.subScaledInt64Public_shape
    (x : RawNDArray Int64) (k : Nat) (estimate : List Int) :
    (RawNDArray.subScaledInt64Public x k estimate).shape = x.shape := rfl

theorem RawNDArray.subScaledInt64Public_data_length
    {x : RawNDArray Int64} {k : Nat} {estimate : List Int}
    (hlen : estimate.length = x.data.length) :
    (RawNDArray.subScaledInt64Public x k estimate).data.length = x.data.length := by
  simp [RawNDArray.subScaledInt64Public, RawNDArray.subElementwiseInt64,
    RawNDArray.mulScalarIntInt64, NDArrayListPrim.int64FromIntList,
    RawNDArray.reshape, List.length_zipWith, hlen]

theorem RawNDArray.sanitizeFloat_shape (lo : Float) (x : RawNDArray Float) :
    (RawNDArray.sanitizeFloat lo x).shape = x.shape := rfl

theorem RawNDArray.sanitizeFloat_valid {lo : Float} {x : RawNDArray Float}
    (h : x.Valid) : (RawNDArray.sanitizeFloat lo x).Valid := by
  unfold RawNDArray.sanitizeFloat RawNDArray.whereFloatConstElse RawNDArray.isFiniteFloat
  simp [RawNDArray.Valid, RawNDArray.map, List.length_zipWith, h]

theorem RawNDArray.descaleInt64ToFloat64_shape (x : RawNDArray Int64) (k : Nat) :
    (RawNDArray.descaleInt64ToFloat64 x k).shape = x.shape := by
  simp [RawNDArray.descaleInt64ToFloat64, RawNDArray.mulConstFloat,
    RawNDArray.castInt64ToFloat64, RawNDArray.map]

theorem RawNDArray.descaleInt64ToFloat64_data_length (x : RawNDArray Int64) (k : Nat) :
    (RawNDArray.descaleInt64ToFloat64 x k).data.length = x.data.length := by
  rw [RawNDArray.descaleInt64ToFloat64]
  show ((RawNDArray.castInt64ToFloat64 x).data.map _).length = x.data.length
  rw [List.length_map, RawNDArray.castInt64ToFloat64_data_length]

theorem RawNDArray.clipUInt64Upper_shape (x : RawNDArray UInt64) (upper : ℕ) :
    (RawNDArray.clipUInt64Upper x upper).shape = x.shape := by
  rw [RawNDArray.clipUInt64Upper]
  split
  · exact RawNDArray.clipUInt64UpperBounded_shape _ _ _
  · rfl

theorem RawNDArray.clipUInt64_shape (x : RawNDArray UInt64) (K : ℕ) :
    (RawNDArray.clipUInt64 x K).shape = x.shape := by
  rw [RawNDArray.clipUInt64, RawNDArray.clipUInt64Upper_shape]

private theorem flattenBlockExtract
    (blocks : List (List α)) (blockSize : Nat)
    (hlen : ∀ b ∈ blocks, b.length = blockSize)
    (i : Nat) (hi : i < blocks.length) :
    List.take blockSize (List.drop (i * blockSize) (List.flatten blocks)) = blocks.get ⟨i, hi⟩ := by
  induction blocks generalizing i with
  | nil => exact absurd hi (Nat.not_lt_zero i)
  | cons hd tl ih =>
      have hhd : hd.length = blockSize := hlen hd (List.mem_cons_self ..)
      have htl : ∀ b ∈ tl, b.length = blockSize := fun b hb => hlen b (List.mem_cons_of_mem _ hb)
      simp only [List.flatten_cons]
      cases i with
      | zero =>
          simp only [Nat.zero_mul, List.drop_zero]
          simp [hhd]
      | succ j =>
          simp only [List.get_cons_succ]
          have hmul : (j + 1) * blockSize = blockSize + j * blockSize := by
            rw [Nat.succ_mul, Nat.add_comm]
          rw [hmul]
          have hdropHd : List.drop (blockSize + j * blockSize) hd = [] :=
            List.drop_eq_nil_of_le (by rw [hhd]; exact Nat.le_add_right ..)
          rw [List.drop_append, hdropHd, List.nil_append]
          have hsub : blockSize + j * blockSize - hd.length = j * blockSize := by
            rw [hhd]; exact Nat.add_sub_cancel_left ..
          rw [hsub]
          have hj : j < tl.length := Nat.lt_of_succ_lt_succ hi
          exact ih htl j hj

private theorem flattenOfFnBlockExtract
    {α : Type} {n blockSize : Nat}
    (rows : Fin n → RawNDArray α)
    (hlen : ∀ i : Fin n, (rows i).data.length = blockSize)
    (i : Nat) (hi : i < n) :
    List.take blockSize
        (List.drop (i * blockSize)
          ((List.ofFn rows).flatMap (fun x => x.data))) =
      (rows ⟨i, hi⟩).data := by
  have hblocks : ∀ b ∈ (List.ofFn rows).map (fun x => x.data),
      b.length = blockSize := by
    intro b hb
    rw [List.mem_map] at hb
    obtain ⟨row, hrow, rfl⟩ := hb
    rw [List.mem_iff_getElem] at hrow
    obtain ⟨j, hj, hrow_eq⟩ := hrow
    have hjn : j < n := by
      simpa [List.length_ofFn] using hj
    subst hrow_eq
    rw [List.getElem_ofFn] at *
    exact hlen ⟨j, hjn⟩
  have hflat :
      (List.ofFn rows).flatMap (fun x => x.data) =
        ((List.ofFn rows).map (fun x => x.data)).flatten := by
    simp [List.flatMap]
  rw [hflat]
  have hext := flattenBlockExtract
    ((List.ofFn rows).map (fun x => x.data)) blockSize hblocks i
    (by simpa [List.length_map, List.length_ofFn] using hi)
  rw [hext]
  rw [List.get_eq_getElem, List.getElem_map, List.getElem_ofFn]

private theorem takeDropBlockLength
    {α : Type} {xs : List α} {n blockSize i : Nat}
    (hxs : xs.length = n * blockSize) (hi : i < n) :
    (List.take blockSize (List.drop (i * blockSize) xs)).length = blockSize := by
  rw [List.length_take, List.length_drop, hxs]
  apply Nat.min_eq_left
  apply Nat.le_sub_of_add_le
  have h := Nat.mul_le_mul_right blockSize (Nat.succ_le_of_lt hi)
  rw [Nat.succ_mul] at h
  simpa [Nat.add_comm] using h

private theorem length_flatMap_ofFn_data
    {α : Type} {n blockSize : Nat}
    (rows : Fin n → RawNDArray α)
    (hlen : ∀ i : Fin n, (rows i).data.length = blockSize) :
    ((List.ofFn rows).flatMap (fun x => x.data)).length = n * blockSize := by
  rw [List.length_flatMap]
  rw [show (List.ofFn rows).map (fun x => x.data.length) =
      List.ofFn (fun i => (rows i).data.length) from List.map_ofFn ..]
  have hsum : (List.ofFn (fun i : Fin n => (rows i).data.length)).sum =
      n * blockSize := by
    induction n with
    | zero => simp [List.ofFn_zero]
    | succ n ih =>
        rw [List.ofFn_succ]
        simp only [List.sum_cons]
        have hhead : (rows 0).data.length = blockSize := hlen 0
        have htail :
            (List.ofFn (fun i : Fin n => (rows i.succ).data.length)).sum =
              n * blockSize := by
          apply ih (fun i => rows i.succ)
          intro i
          exact hlen i.succ
        calc
          (rows 0).data.length +
              (List.ofFn (fun i : Fin n => (rows i.succ).data.length)).sum =
              blockSize + n * blockSize := by
                rw [hhead, htail]
          _ = (n + 1) * blockSize := by
            rw [Nat.succ_mul]
            omega
  exact hsum

theorem RawNDArray.normalizeRowFloat_shape (r : RawNDArray Float) :
    (RawNDArray.normalizeRowFloat r).shape = r.shape := by
  unfold normalizeRowFloat
  dsimp only
  split
  · exact RawNDArray.divScalarFloat_shape r _
  · rfl

theorem RawNDArray.normalizeRowFloat_data_length (shape : List Nat)
    (data : List Float) :
    (RawNDArray.normalizeRowFloat ⟨shape, data⟩).data.length = data.length := by
  unfold normalizeRowFloat
  dsimp only
  split
  · exact RawNDArray.divScalarFloat_data_length ⟨shape, data⟩ _
  · rfl

@[simp] theorem RawNDArray.l2NormalizeRowsFloat_eq_mapRows
    {x : RawNDArray Float} (hvalid : x.Valid) :
    x.l2NormalizeRowsFloat = x.mapRows RawNDArray.normalizeRowFloat := by
  cases x with
  | mk shape data =>
      cases shape with
      | nil => rfl
      | cons n inner =>
          simp only [RawNDArray.Valid, List.natProd_cons] at hvalid
          rw [RawNDArray.mk.injEq]
          constructor
          · rfl
          · dsimp [RawNDArray.l2NormalizeRowsFloat, RawNDArray.mapRows,
              RawNDArray.normalizeRowFloat, RawNDArray.rowL2NormsFloat,
              RawNDArray.divByPositiveRowsFloat, RawNDArray.reshapeRowsLikeFloat,
              RawNDArray.divBroadcastPositiveFloat,
              RawNDArray.divBroadcastPositiveFloatModel,
              RawNDArray.whereRowsGtConstFloat, RawNDArray.gtConstRowsFloat,
              RawNDArray.reshapeBoolRowsLikeFloat, RawNDArray.whereBroadcastFloat,
              RawNDArray.map]
            apply congrArg (fun rows : List (RawNDArray Float) =>
              rows.flatMap (fun x => x.data))
            apply List.ext_getElem
            · simp
            · intro i hiL hiR
              simp [List.getElem_ofFn]
              have hi : i < n := by
                simpa [List.length_ofFn] using hiR
              let rowNorm : Nat → Float := fun k =>
                ScalarPrim.sqrtFloat
                  ({ shape := inner,
                     data := List.take inner.natProd
                       (List.drop (k * inner.natProd) data) } :
                    RawNDArray Float).squareFloat.sumFloatCells
              have hnormSome :
                  ((({ shape := n :: inner, data := data } :
                        RawNDArray Float).flattenRows).squareFloat.sumRowsFloat.sqrtRowsFloat.data[i]?) =
                    some (rowNorm i) := by
                dsimp [rowNorm, RawNDArray.flattenRows, RawNDArray.reshape, RawNDArray.squareFloat,
                  RawNDArray.sumRowsFloat, RawNDArray.sqrtRowsFloat, RawNDArray.map,
                  RawNDArray.sumFloatCells, ScalarPrim.sqrtFloat]
                simp [hi, List.getElem_ofFn, List.natProd]
              by_cases hnorm : 0 < rowNorm i
              · have hcond :
                    0 <
                      ScalarPrim.sqrtFloat
                        ((⟨inner,
                          List.take inner.natProd
                            (List.drop (i * inner.natProd) data)⟩ :
                          RawNDArray Float).squareFloat.sumFloatCells) := by
                    simpa [rowNorm] using hnorm
                simp [RawNDArray.reshape, hnormSome, hnorm, hcond]
                let scaledRows : Fin n → RawNDArray Float := fun j =>
                  let denom :=
                    (((({ shape := n :: inner, data := data } :
                          RawNDArray Float).flattenRows).squareFloat.sumRowsFloat.sqrtRowsFloat.data[j.val]?).getD
                      1.0)
                  let row :=
                    (⟨inner, data.drop (j.val * inner.natProd) |>.take inner.natProd⟩ :
                      RawNDArray Float)
                  if 0 < denom then
                    ⟨inner, List.take inner.natProd
                      (List.drop (j.val * inner.natProd)
                        (data.map (fun v => v / denom)))⟩
                  else row
                have hscaledRowsLen :
                      ∀ j : Fin n, (scaledRows j).data.length = inner.natProd := by
                    intro j
                    dsimp [scaledRows]
                    split
                    · apply takeDropBlockLength
                        (by rw [List.length_map, hvalid]) j.isLt
                    · exact takeDropBlockLength hvalid j.isLt
                rw [RawNDArray.mk.injEq]
                constructor
                · rfl
                · rw [flattenOfFnBlockExtract
                      (blockSize := inner.natProd) (rows := scaledRows)
                      (hlen := hscaledRowsLen) (i := i) (hi := hi)]
                  simp [scaledRows, hnormSome, rowNorm, hcond,
                    RawNDArray.divScalarFloat, List.map_take, List.map_drop]
              · have hcond :
                    ¬(0 <
                      ScalarPrim.sqrtFloat
                        ((⟨inner,
                          List.take inner.natProd
                            (List.drop (i * inner.natProd) data)⟩ :
                          RawNDArray Float).squareFloat.sumFloatCells)) := by
                    simpa [rowNorm] using hnorm
                simp [RawNDArray.reshape, hnormSome, hnorm, hcond]

theorem RawNDArray.l1Clip_valid {C : Nat} {x : RawNDArray Int}
    (h : x.Valid) : (x.l1Clip C).Valid := by
  unfold l1Clip; split
  · exact h
  · show (x.data.map _).length = x.shape.natProd
    rw [List.length_map]; exact h

theorem RawNDArray.l1Clip_shape (C : Nat) (x : RawNDArray Int) :
    (x.l1Clip C).shape = x.shape := by
  unfold l1Clip; split <;> rfl

theorem RawNDArray.l1Clip_data_length (C : Nat) (x : RawNDArray Int) :
    (x.l1Clip C).data.length = x.data.length := by
  unfold l1Clip; split
  · rfl
  · exact List.length_map ..

private theorem foldl_add_natAbs (n : ℕ) :
    ∀ (l : List ℤ),
      l.foldl (fun acc v => acc + v.natAbs) n = n + (l.map Int.natAbs).sum
  | [] => by simp
  | hd :: tl => by
      show ((hd :: tl).foldl _ n) = _
      simp only [List.foldl_cons, List.map_cons, List.sum_cons]
      rw [foldl_add_natAbs (n + hd.natAbs) tl]
      omega

theorem RawNDArray.l1Norm_eq_sum_map_natAbs (x : RawNDArray Int) :
    x.l1Norm = (x.data.map Int.natAbs).sum := by
  show x.data.foldl _ 0 = _
  rw [foldl_add_natAbs]; simp

theorem RawNDArray.l1Clip_of_l1Norm_le {C : Nat} {x : RawNDArray Int}
    (h : x.l1Norm ≤ C) : x.l1Clip C = x := by
  unfold l1Clip; rw [if_pos h]

theorem ceilSqrt_spec (m : Nat) : m ≤ ceilSqrt m * ceilSqrt m := by
  by_cases h : Nat.sqrt m * Nat.sqrt m = m
  · simp [ceilSqrt, ScalarPrim.natIsqrt, h]
  · have h2 := Nat.lt_succ_sqrt' m
    rw [pow_two] at h2
    simpa [ceilSqrt, ScalarPrim.natIsqrt, h] using Nat.le_of_lt h2

theorem ceilSqrt_pos {m : Nat} (hm : 0 < m) : 0 < ceilSqrt m := by
  by_contra h
  have hz : ceilSqrt m = 0 := Nat.eq_zero_of_not_pos h
  have hs := ceilSqrt_spec m
  rw [hz] at hs
  simp at hs
  omega

private theorem foldl_add_natAbs_sq (n : ℕ) :
    ∀ (l : List ℤ),
      l.foldl (fun acc v => acc + v.natAbs * v.natAbs) n
        = n + (l.map (fun v => v.natAbs * v.natAbs)).sum
  | [] => by simp
  | hd :: tl => by
      show ((hd :: tl).foldl _ n) = _
      simp only [List.foldl_cons, List.map_cons, List.sum_cons]
      rw [foldl_add_natAbs_sq (n + hd.natAbs * hd.natAbs) tl]
      omega

theorem RawNDArray.l2NormSq_eq_sum (x : RawNDArray Int) :
    x.l2NormSq = (x.data.map (fun v => v.natAbs * v.natAbs)).sum := by
  show x.data.foldl (fun acc v => acc + v.natAbs * v.natAbs) 0 = _
  rw [foldl_add_natAbs_sq]; simp

theorem RawNDArray.l2Clip_valid {C : Nat} {x : RawNDArray Int}
    (h : x.Valid) : (x.l2Clip C).Valid := by
  unfold l2Clip; split
  · exact h
  · show (x.data.map _).length = x.shape.natProd
    rw [List.length_map]; exact h

theorem RawNDArray.l2Clip_of_l2NormSq_le {C : Nat} {x : RawNDArray Int}
    (h : x.l2NormSq ≤ C * C) : x.l2Clip C = x := by
  unfold l2Clip; rw [if_pos h]

theorem RawNDArray.outerProductInt64AsInt_shape
    (D M : Nat) (x y : RawNDArray Int64) :
    (RawNDArray.outerProductInt64AsInt D M x y).shape = [D, M] := rfl

theorem RawNDArray.outerProductInt64AsInt_data_length
    {D M : Nat} {x y : RawNDArray Int64}
    (hxLen : x.data.length = D) (hyLen : y.data.length = M) :
    (RawNDArray.outerProductInt64AsInt D M x y).data.length = D * M := by
  unfold RawNDArray.outerProductInt64AsInt
  rw [List.length_flatMap]
  have hlengths :
      (x.data.map fun xv => (y.data.map fun yv => xv.toInt * yv.toInt).length)
        = List.replicate x.data.length M := by
    apply List.ext_getElem
    · simp [hyLen]
    · intro i hi₁ _hi₂
      rw [List.getElem_map, List.getElem_replicate]
      simp [hyLen]
  rw [hlengths]
  have sum_repl : ∀ k, (List.replicate k M).sum = k * M := by
    intro k
    induction k with
    | zero => simp
    | succ n ih => rw [List.replicate_succ, List.sum_cons, ih]; ring
  rw [sum_repl, hxLen]

theorem RawNDArray.outerProductInt64AsInt_valid
    {D M : Nat} {x y : RawNDArray Int64}
    (hxLen : x.data.length = D) (hyLen : y.data.length = M) :
    (RawNDArray.outerProductInt64AsInt D M x y).Valid := by
  unfold RawNDArray.Valid
  rw [RawNDArray.outerProductInt64AsInt_data_length hxLen hyLen]
  show D * M = D * (M * 1)
  ring

@[simp] theorem RawNDArray.swapAxes01?_eq_withDefault
    (x : RawNDArray α) [Inhabited α] :
    x.swapAxes01? = x.swapAxes01WithDefault? default := by
  unfold RawNDArray.swapAxes01? RawNDArray.swapAxes01WithDefault?
  cases h : x.shape with
  | nil => simp
  | cons a t =>
      cases t with
      | nil => simp
      | cons b r => simp [RawNDArray.swapAxes01]

@[simp] theorem RawNDArray.swapAxes01Int64?_eq (x : RawNDArray Int64) :
    x.swapAxes01Int64? = x.swapAxes01? := by
  unfold RawNDArray.swapAxes01Int64? RawNDArray.swapAxes01?
  cases h : x.shape with
  | nil => simp
  | cons a t =>
      cases t with
      | nil => simp
      | cons b r => simp

@[simp] theorem RawNDArray.swapAxes01Float64?_eq (x : RawNDArray Float) :
    x.swapAxes01Float64? = x.swapAxes01? := by
  unfold RawNDArray.swapAxes01Float64? RawNDArray.swapAxes01?
  cases h : x.shape with
  | nil => simp
  | cons a t =>
      cases t with
      | nil => simp
      | cons b r => simp

theorem RawNDArray.softmaxRowFloat_shape (r : RawNDArray Float) :
    (RawNDArray.softmaxRowFloat r).shape = r.shape := by
  unfold softmaxRowFloat
  dsimp only
  split
  · show (RawNDArray.divScalarFloat _ _).shape = r.shape
    rw [RawNDArray.divScalarFloat_shape]
    show (RawNDArray.expFloat (RawNDArray.subConstFloat r _)).shape = r.shape
    rfl
  · show (RawNDArray.expFloat (RawNDArray.subConstFloat r _)).shape = r.shape
    rfl

theorem RawNDArray.softmaxRowFloat_data_length (shape : List Nat)
    (data : List Float) :
    (RawNDArray.softmaxRowFloat ⟨shape, data⟩).data.length = data.length := by
  unfold softmaxRowFloat
  dsimp only
  split
  · show (RawNDArray.divScalarFloat
            (RawNDArray.expFloat (RawNDArray.subConstFloat ⟨shape, data⟩ _)) _).data.length
         = data.length
    rw [RawNDArray.divScalarFloat_data_length]
    show (RawNDArray.expFloat (RawNDArray.subConstFloat ⟨shape, data⟩ _)).data.length
       = data.length
    show ((data.map _).map _).length = _
    rw [List.length_map, List.length_map]
  · show (RawNDArray.expFloat (RawNDArray.subConstFloat ⟨shape, data⟩ _)).data.length
       = data.length
    show ((data.map _).map _).length = _
    rw [List.length_map, List.length_map]

private theorem flatMap_expData_ofFn {n : Nat}
    (rows : Fin n → RawNDArray Float) :
    List.flatMap (fun a => List.map Float.exp a.data) (List.ofFn rows) =
      List.flatMap (fun x => x.data)
        (List.ofFn fun j => { rows j with data := List.map Float.exp (rows j).data }) := by
  induction n with
  | zero =>
      simp [List.ofFn_zero]
  | succ n ih =>
      rw [List.ofFn_succ, List.ofFn_succ]
      simp [ih]

@[simp] theorem RawNDArray.softmaxRowsFloat_eq_mapRows
    {x : RawNDArray Float} (hvalid : x.Valid) (hshape : x.shape ≠ []) :
    x.softmaxRowsFloat = x.mapRows RawNDArray.softmaxRowFloat := by
  cases x with
  | mk shape data =>
      cases shape with
      | nil => exact (hshape rfl).elim
      | cons n inner =>
          simp only [RawNDArray.Valid, List.natProd_cons] at hvalid
          rw [RawNDArray.mk.injEq]
          constructor
          · rfl
          · dsimp [RawNDArray.softmaxRowsFloat, RawNDArray.mapRows,
              RawNDArray.softmaxRowFloat, RawNDArray.rowMaxsFloat,
              RawNDArray.rowSumsFloat, RawNDArray.subByRowsFloat,
              RawNDArray.divByPositiveRowsFloat, RawNDArray.flattenRows,
              RawNDArray.reshape, RawNDArray.maxRowsFloat,
              RawNDArray.subBroadcastFloat,
              RawNDArray.sumRowsFloat, RawNDArray.reshapeRowsLikeFloat,
              RawNDArray.divBroadcastPositiveFloat,
              RawNDArray.whereRowsGtConstFloat,
              RawNDArray.gtConstRowsFloat, RawNDArray.reshapeBoolRowsLikeFloat,
              RawNDArray.whereBroadcastFloat, RawNDArray.map,
              RawNDArray.sumFloatCells]
            apply congrArg (fun rows : List (RawNDArray Float) =>
              rows.flatMap (fun x => x.data))
            apply List.ext_getElem
            · simp
            · intro i hiL hiR
              simp [List.getElem_ofFn]
              have hi : i < n := by
                simpa [List.length_ofFn] using hiR
              let row : Nat → RawNDArray Float := fun k =>
                ⟨inner, List.take inner.natProd
                  (List.drop (k * inner.natProd) data)⟩
              let rowMax : Nat → Float := fun k => (row k).maxFloatCellsModel
              let rowExp : Nat → RawNDArray Float := fun k =>
                RawNDArray.expFloat (RawNDArray.subConstFloat (row k) (rowMax k))
              let rowSum : Nat → Float := fun k => (rowExp k).sumFloatCells
              let full : RawNDArray Float := { shape := n :: inner, data := data }
              let maxRows : RawNDArray Float := full.flattenRows.maxRowsFloat
              let shifted : RawNDArray Float := RawNDArray.subByRowsFloat full maxRows
              let exps : RawNDArray Float := shifted.expFloat
              let sums : RawNDArray Float := exps.rowSumsFloat
              have hmaxSome :
                  (maxRows.data[i]?) =
                    some (rowMax i) := by
                dsimp [full, maxRows, row, rowMax, RawNDArray.flattenRows, RawNDArray.reshape,
                  RawNDArray.maxRowsFloat]
                simp [hi, List.getElem_ofFn, List.natProd]
              let shiftedRows : Fin n → RawNDArray Float := fun j =>
                RawNDArray.subConstFloat (row j) (rowMax j)
              let expRows : Fin n → RawNDArray Float := fun j =>
                { shiftedRows j with data := List.map Float.exp ((shiftedRows j).data) }
              have hexpRowsLen :
                  ∀ j : Fin n, (expRows j).data.length = inner.natProd := by
                intro j
                dsimp [expRows, shiftedRows, row]
                rw [List.length_map, RawNDArray.subConstFloat_data_length]
                exact takeDropBlockLength hvalid j.isLt
              have hsumRaw :
                  List.foldl (fun x1 x2 => x1 + x2) 0
                    (List.take inner.natProd
                      (List.drop (i * inner.natProd)
                        (List.map Float.exp
                          (List.flatMap (fun x => x.data) (List.ofFn shiftedRows)))))
                    = rowSum i := by
                rw [List.map_flatMap]
                rw [flatMap_expData_ofFn shiftedRows]
                change List.foldl (fun x1 x2 => x1 + x2) 0
                    (List.take inner.natProd
                      (List.drop (i * inner.natProd)
                        (List.flatMap (fun x => x.data) (List.ofFn expRows))))
                    = rowSum i
                rw [flattenOfFnBlockExtract
                  (blockSize := inner.natProd) (rows := expRows)
                  (hlen := hexpRowsLen) (i := i) (hi := hi)]
                simp [expRows, shiftedRows, rowExp, rowSum, RawNDArray.expFloat,
                  RawNDArray.map, RawNDArray.sumFloatCells]
              have hsumSome :
                  (sums.data[i]?) =
                    some (rowSum i) := by
                dsimp [full, maxRows, shifted, exps, sums, row, rowMax, rowExp, rowSum,
                  RawNDArray.subByRowsFloat,
                  RawNDArray.reshapeRowsLikeFloat, RawNDArray.subBroadcastFloat,
                  RawNDArray.expFloat, RawNDArray.rowSumsFloat, RawNDArray.flattenRows,
                  RawNDArray.reshape, RawNDArray.sumRowsFloat, RawNDArray.sumFloatCells,
                  RawNDArray.maxRowsFloat, RawNDArray.map]
                simp [hi, List.getElem_ofFn, List.natProd]
                exact hsumRaw
              by_cases hsum : 0 < rowSum i
              · have hcond : 0 < (rowExp i).sumFloatCells := by
                  simpa [rowSum] using hsum
                have hsumRawPos :
                    0 <
                      List.foldl (fun x1 x2 => x1 + x2) 0
                        (List.take inner.natProd
                          (List.drop (i * inner.natProd)
                            (List.map Float.exp
                              (List.flatMap (fun x => x.data) (List.ofFn shiftedRows))))) := by
                  rw [hsumRaw]
                  exact hsum
                have hshiftedBlock :
                    List.take inner.natProd
                        (List.drop (i * inner.natProd) shifted.data) =
                      (shiftedRows ⟨i, hi⟩).data := by
                  dsimp [shifted, full, RawNDArray.subByRowsFloat,
                    RawNDArray.reshapeRowsLikeFloat, RawNDArray.subBroadcastFloat,
                    RawNDArray.flattenRows, RawNDArray.reshape]
                  have hactualLen :
                      ∀ j : Fin n,
                        ((row j).subConstFloat (maxRows.data[j]?.getD 0.0)).data.length =
                          inner.natProd := by
                    intro j
                    rw [RawNDArray.subConstFloat_data_length]
                    exact takeDropBlockLength hvalid j.isLt
                  change List.take inner.natProd
                    (List.drop (i * inner.natProd)
                      (List.flatMap (fun x => x.data)
                        (List.ofFn (fun j =>
                          (⟨inner, List.take inner.natProd
                            (List.drop (j.val * inner.natProd) data)⟩ : RawNDArray Float).subConstFloat
                            (maxRows.data[j]?.getD 0.0))))) = _
                  rw [flattenOfFnBlockExtract
                    (blockSize := inner.natProd)
                    (rows := fun j =>
                      (⟨inner, List.take inner.natProd
                        (List.drop (j.val * inner.natProd) data)⟩ : RawNDArray Float).subConstFloat
                        (maxRows.data[j]?.getD 0.0))
                    (hlen := hactualLen) (i := i) (hi := hi)]
                  simp [shiftedRows, hmaxSome, row, rowMax]
                have hsumCond :
                    ((List.map (fun v => decide (0 < v)) sums.data)[i]?).getD false = true := by
                  rw [List.getElem?_map, hsumSome]
                  simp [hsum]
                rw [if_pos (by
                  simpa [rowExp, rowSum, row, rowMax, full, maxRows, shifted,
                    exps, sums, RawNDArray.subByRowsFloat,
                    RawNDArray.reshapeRowsLikeFloat, RawNDArray.subBroadcastFloat,
                    RawNDArray.expFloat, RawNDArray.rowSumsFloat,
                    RawNDArray.flattenRows, RawNDArray.reshape, RawNDArray.sumRowsFloat,
                    RawNDArray.sumFloatCells, RawNDArray.sumFloatCellsModel,
                    RawNDArray.maxRowsFloat, RawNDArray.maxFloatCells,
                    RawNDArray.maxFloatCellsModel,
                    RawNDArray.map, List.getElem?_map, List.natProd] using hsumCond)]
                rw [if_pos (by
                  simpa [rowExp, rowSum, row, rowMax, RawNDArray.expFloat,
                    RawNDArray.subConstFloat, RawNDArray.map, RawNDArray.sumFloatCellsModel,
                    List.map_take, List.map_drop, Function.comp_def] using hsum)]
                let normalizedRows : Fin n → RawNDArray Float := fun j =>
                  let row :=
                    (⟨inner, List.take inner.natProd
                      (List.drop (j.val * inner.natProd)
                        exps.data)⟩ :
                      RawNDArray Float)
                  let denom := (sums.data[j.val]?).getD 1.0
                  if 0 < denom then RawNDArray.divScalarFloat row denom else row
                have hnormalizedRowsLen :
                    ∀ j : Fin n, (normalizedRows j).data.length = inner.natProd := by
                  have hexpsLen : exps.data.length = n * inner.natProd := by
                    have hshiftedLen : shifted.data.length = n * inner.natProd := by
                      dsimp [shifted, full, RawNDArray.subByRowsFloat,
                        RawNDArray.reshapeRowsLikeFloat, RawNDArray.subBroadcastFloat,
                        RawNDArray.flattenRows, RawNDArray.reshape]
                      apply length_flatMap_ofFn_data
                      intro j
                      rw [RawNDArray.subConstFloat_data_length]
                      exact takeDropBlockLength hvalid j.isLt
                    dsimp [exps, RawNDArray.expFloat, RawNDArray.map]
                    rw [List.length_map]
                    exact hshiftedLen
                  intro j
                  dsimp [normalizedRows]
                  split
                  · rw [RawNDArray.divScalarFloat_data_length]
                    simpa [List.natProd] using takeDropBlockLength hexpsLen j.isLt
                  · simpa [List.natProd] using takeDropBlockLength hexpsLen j.isLt
                rw [RawNDArray.mk.injEq]
                constructor
                · rfl
                · dsimp [full, maxRows, shifted, exps, sums, row, rowMax, rowExp,
                    rowSum, RawNDArray.subByRowsFloat,
                    RawNDArray.reshapeRowsLikeFloat, RawNDArray.subBroadcastFloat,
                    RawNDArray.expFloat, RawNDArray.rowSumsFloat,
                    RawNDArray.flattenRows, RawNDArray.reshape, RawNDArray.sumRowsFloat,
                    RawNDArray.sumRowsFloatModel, RawNDArray.sumFloatCellsModel,
                    RawNDArray.maxRowsFloat, RawNDArray.maxFloatCellsModel,
                    RawNDArray.map, RawNDArray.divByPositiveRowsFloat,
                    RawNDArray.divBroadcastPositiveFloat, RawNDArray.divScalarFloat]
                  refine Eq.trans (b := (normalizedRows ⟨i, hi⟩).data) ?_ ?_
                  · simpa [normalizedRows, full, maxRows, shifted, exps, sums,
                      row, rowMax, rowExp, rowSum, RawNDArray.subByRowsFloat,
                      RawNDArray.reshapeRowsLikeFloat, RawNDArray.subBroadcastFloat,
                      RawNDArray.expFloat, RawNDArray.rowSumsFloat,
                      RawNDArray.flattenRows, RawNDArray.reshape, RawNDArray.sumRowsFloat,
                      RawNDArray.sumRowsFloatModel, RawNDArray.sumFloatCellsModel,
                      RawNDArray.maxRowsFloat, RawNDArray.maxFloatCellsModel,
                      RawNDArray.map, RawNDArray.divByPositiveRowsFloat,
                      RawNDArray.divBroadcastPositiveFloat, RawNDArray.divScalarFloat,
                      List.natProd] using
                      (flattenOfFnBlockExtract
                        (blockSize := inner.natProd) (rows := normalizedRows)
                        (hlen := hnormalizedRowsLen) (i := i) (hi := hi))
                  simp [normalizedRows, hsumSome, hsum]
                  simp [RawNDArray.divScalarFloat, exps, RawNDArray.expFloat,
                    RawNDArray.map]
                  rw [← List.map_drop, ← List.map_take, hshiftedBlock]
                  have hrowSum :
                      List.foldl (fun x1 x2 => x1 + x2) 0
                          (List.map Float.exp (shiftedRows ⟨i, hi⟩).data) =
                        rowSum i := by
                    have h := hsumRaw
                    rw [List.map_flatMap, flatMap_expData_ofFn shiftedRows] at h
                    rw [flattenOfFnBlockExtract
                      (blockSize := inner.natProd) (rows := expRows)
                      (hlen := hexpRowsLen) (i := i) (hi := hi)] at h
                    simpa [expRows] using h
                  have hdenomModel :
                      List.foldl (fun x1 x2 => x1 + x2) 0
                          (List.map Float.exp
                            ((row i).subConstFloat (row i).maxFloatCellsModel).data) =
                        rowSum i := by
                    simpa [rowSum, rowExp, shiftedRows, row, rowMax,
                      RawNDArray.expFloat, RawNDArray.map,
                      RawNDArray.subConstFloat, List.map_map,
                      List.map_take, List.map_drop,
                      Function.comp_apply] using hrowSum
                  simp only [Function.comp_def]
                  simp only [RawNDArray.maxFloatCells]
                  rw [hdenomModel]
              · have hcond : ¬0 < (rowExp i).sumFloatCells := by
                  simpa [rowSum] using hsum
                have hsumRawNonpos :
                    ¬0 <
                      List.foldl (fun x1 x2 => x1 + x2) 0
                        (List.take inner.natProd
                          (List.drop (i * inner.natProd)
                            (List.map Float.exp
                              (List.flatMap (fun x => x.data) (List.ofFn shiftedRows))))) := by
                  intro h
                  exact hsum (by
                    rw [← hsumRaw]
                    exact h)
                have hsumCond :
                    ((List.map (fun v => decide (0 < v)) sums.data)[i]?).getD false = false := by
                  rw [List.getElem?_map, hsumSome]
                  simp [hsum]
                rw [if_neg (by
                  simpa [rowExp, rowSum, row, rowMax, full, maxRows, shifted,
                    exps, sums, RawNDArray.subByRowsFloat,
                    RawNDArray.reshapeRowsLikeFloat, RawNDArray.subBroadcastFloat,
                    RawNDArray.expFloat, RawNDArray.rowSumsFloat,
                    RawNDArray.flattenRows, RawNDArray.reshape, RawNDArray.sumRowsFloat,
                    RawNDArray.sumFloatCells, RawNDArray.sumFloatCellsModel,
                    RawNDArray.maxRowsFloat, RawNDArray.maxFloatCells,
                    RawNDArray.map, List.getElem?_map, List.natProd] using hsumCond)]
                rw [if_neg (by
                  simpa [rowExp, rowSum, row, rowMax, RawNDArray.expFloat,
                    RawNDArray.subConstFloat, RawNDArray.map, RawNDArray.sumFloatCells,
                    List.map_take, List.map_drop, Function.comp_def] using hsum)]
                simp only [List.natProd, Nat.mul_one]
                rw [RawNDArray.mk.injEq]
                constructor
                · rfl
                · dsimp [full, exps, shifted, rowExp, row, rowMax, RawNDArray.expFloat,
                    RawNDArray.subConstFloat, RawNDArray.maxFloatCells,
                    RawNDArray.map, RawNDArray.subByRowsFloat,
                    RawNDArray.reshapeRowsLikeFloat, RawNDArray.subBroadcastFloat,
                    RawNDArray.flattenRows, RawNDArray.reshape]
                  rw [List.map_flatMap]
                  change List.take inner.natProd
                      (List.drop (i * inner.natProd)
                        (List.flatMap (fun a => List.map Float.exp a.data)
                          (List.ofFn shiftedRows))) =
                    (rowExp i).data
                  rw [flatMap_expData_ofFn shiftedRows]
                  change List.take inner.natProd
                      (List.drop (i * inner.natProd)
                        (List.flatMap (fun x => x.data) (List.ofFn expRows))) =
                    (rowExp i).data
                  rw [flattenOfFnBlockExtract
                    (blockSize := inner.natProd) (rows := expRows)
                    (hlen := hexpRowsLen) (i := i) (hi := hi)]
                  simp [expRows, shiftedRows, rowExp, RawNDArray.expFloat,
                    RawNDArray.map]

theorem RawNDArray.l1NormInt64_eq (x : RawNDArray Int64) :
    x.l1NormInt64 = x.intView.l1Norm := rfl

theorem RawNDArray.l1ClipInt64Native_shape (C : Nat) (x : RawNDArray Int64) :
    (RawNDArray.l1ClipInt64Native C x).shape = x.shape := by
  unfold RawNDArray.l1ClipInt64Native
  by_cases h : RawNDArray.sumIntCells (RawNDArray.absInt64 x) ≤ (C : Int)
  · rw [if_pos h]
  · rw [if_neg h]
    rfl

theorem RawNDArray.l1ClipInt64Native_data_length (C : Nat) (x : RawNDArray Int64) :
    (RawNDArray.l1ClipInt64Native C x).data.length = x.data.length := by
  unfold RawNDArray.l1ClipInt64Native
  by_cases h : RawNDArray.sumIntCells (RawNDArray.absInt64 x) ≤ (C : Int)
  · rw [if_pos h]
  · rw [if_neg h]
    rw [RawNDArray.mulElementwiseInt64_data_length_of_eq
          (by rw [RawNDArray.signInt64_data_length,
                  RawNDArray.floorDivScalarIntInt64_data_length,
                  RawNDArray.mulScalarIntInt64_data_length,
                  RawNDArray.absInt64_data_length]),
        RawNDArray.signInt64_data_length]

theorem RawNDArray.l1ClipInt64Native_valid {C : Nat} {x : RawNDArray Int64}
    (h : x.Valid) : (RawNDArray.l1ClipInt64Native C x).Valid := by
  show (RawNDArray.l1ClipInt64Native C x).data.length =
       (RawNDArray.l1ClipInt64Native C x).shape.natProd
  rw [RawNDArray.l1ClipInt64Native_shape, RawNDArray.l1ClipInt64Native_data_length]
  exact h

theorem RawNDArray.l2NormSqInt64_eq (x : RawNDArray Int64) :
    x.l2NormSqInt64 = x.intView.l2NormSq := rfl

theorem RawNDArray.l2ClipInt64Native_shape (C : Nat) (x : RawNDArray Int64) :
    (RawNDArray.l2ClipInt64Native C x).shape = x.shape := by
  unfold RawNDArray.l2ClipInt64Native
  by_cases h : RawNDArray.sumIntCells (RawNDArray.squareInt64 x) ≤ ((C : Int) * (C : Int))
  · rw [if_pos h]
  · rw [if_neg h]
    rfl

theorem RawNDArray.l2ClipInt64Native_data_length (C : Nat) (x : RawNDArray Int64) :
    (RawNDArray.l2ClipInt64Native C x).data.length = x.data.length := by
  unfold RawNDArray.l2ClipInt64Native
  by_cases h : RawNDArray.sumIntCells (RawNDArray.squareInt64 x) ≤ ((C : Int) * (C : Int))
  · rw [if_pos h]
  · rw [if_neg h]
    rw [RawNDArray.mulElementwiseInt64_data_length_of_eq
          (by rw [RawNDArray.signInt64_data_length,
                  RawNDArray.floorDivScalarIntInt64_data_length,
                  RawNDArray.mulScalarIntInt64_data_length,
                  RawNDArray.absInt64_data_length]),
        RawNDArray.signInt64_data_length]

theorem RawNDArray.l2ClipInt64Native_valid {C : Nat} {x : RawNDArray Int64}
    (h : x.Valid) : (RawNDArray.l2ClipInt64Native C x).Valid := by
  show (RawNDArray.l2ClipInt64Native C x).data.length =
       (RawNDArray.l2ClipInt64Native C x).shape.natProd
  rw [RawNDArray.l2ClipInt64Native_shape, RawNDArray.l2ClipInt64Native_data_length]
  exact h

end PrivJail
