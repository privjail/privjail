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

import PrivJail.Rules.NDArray.Impls.Reductions
import PrivJail.Rules.NDArray.Proofs.ClipNormalize

noncomputable section

namespace PrivJail

/-! NDArray aggregate reduction proofs. -/
theorem sumRowsAggParams?_some {v : PrivNDArray} {p : SumRowsAggParams}
    (h : sumRowsAggParams? v = some p) :
    v.pshape = .record :: p.rest ∧
      v.domain.signedRecordL1Bound? = some (p.C + 1) ∧
      v.maxRecords = some p.N ∧
      p.N * (p.C + 1) ≤ Int64.maxValue.toInt.natAbs := by
  unfold sumRowsAggParams? at h
  cases hps : v.pshape with
  | nil => rw [hps] at h; simp at h
  | cons hd rest =>
    cases hd with
    | fixed _ => rw [hps] at h; simp at h
    | record =>
      cases hmr : v.maxRecords with
      | none => rw [hps, hmr] at h; simp at h
      | some N =>
        cases hdom : v.domain with
        | float64 _ _ _ _ => rw [hps, hmr, hdom] at h; simp at h
        | uint64 _ => rw [hps, hmr, hdom] at h; simp at h
        | int64 linf l1 l2 =>
          cases l1 with
          | none => rw [hps, hmr, hdom] at h; simp at h
          | some C =>
            cases C with
            | zero => rw [hps, hmr, hdom] at h; simp at h
            | succ C =>
              rw [hps, hmr, hdom] at h
              by_cases hOver : N * (C + 1) ≤ Int64.maxValue.toInt.natAbs
              · simp [hOver] at h
                cases h
                exact ⟨rfl, rfl, rfl, hOver⟩
              · simp [hOver] at h

theorem sumRowsAggParams?_eq_of_controlRel
    {v v' : PrivNDArray}
    (hc : ControlRel .privNDArray v v') :
    sumRowsAggParams? v = sumRowsAggParams? v' := by
  unfold sumRowsAggParams?
  rw [hc.1, hc.2.2.1, hc.2.2.2.2.1]

theorem sumRowsAggL2Params?_some {v : PrivNDArray} {p : SumRowsAggParams}
    (h : sumRowsAggL2Params? v = some p) :
    v.pshape = .record :: p.rest ∧
      v.domain.signedRecordL2Bound? = some (p.C + 1) ∧
      v.maxRecords = some p.N ∧
      p.N * (p.C + 1) ≤ Int64.maxValue.toInt.natAbs := by
  unfold sumRowsAggL2Params? at h
  cases hps : v.pshape with
  | nil => rw [hps] at h; simp at h
  | cons hd rest =>
    cases hd with
    | fixed _ => rw [hps] at h; simp at h
    | record =>
      cases hmr : v.maxRecords with
      | none => rw [hps, hmr] at h; simp at h
      | some N =>
        cases hdom : v.domain with
        | float64 _ _ _ _ => rw [hps, hmr, hdom] at h; simp at h
        | uint64 _ => rw [hps, hmr, hdom] at h; simp at h
        | int64 linf l1 l2 =>
          cases l2 with
          | none => rw [hps, hmr, hdom] at h; simp at h
          | some C =>
            cases C with
            | zero => rw [hps, hmr, hdom] at h; simp at h
            | succ C =>
              rw [hps, hmr, hdom] at h
              by_cases hOver : N * (C + 1) ≤ Int64.maxValue.toInt.natAbs
              · simp [hOver] at h
                cases h
                exact ⟨rfl, rfl, rfl, hOver⟩
              · simp [hOver] at h

theorem sumRowsAggL2Params?_eq_of_controlRel
    {v v' : PrivNDArray}
    (hc : ControlRel .privNDArray v v') :
    sumRowsAggL2Params? v = sumRowsAggL2Params? v' := by
  unfold sumRowsAggL2Params?
  rw [hc.1, hc.2.2.1, hc.2.2.2.2.1]

theorem sumRowsAggL2ErrorKind_eq_of_controlRel
    {v v' : PrivNDArray}
    (hc : ControlRel .privNDArray v v') :
    sumRowsAggL2ErrorKind v = sumRowsAggL2ErrorKind v' := by
  unfold sumRowsAggL2ErrorKind
  rw [hc.1, hc.2.2.1]

theorem sumRowsAggErrorKind_eq_of_controlRel
    {v v' : PrivNDArray}
    (hc : ControlRel .privNDArray v v') :
    sumRowsAggErrorKind v = sumRowsAggErrorKind v' := by
  unfold sumRowsAggErrorKind
  rw [hc.1, hc.2.2.1]



/-- Inversion: `sumRowsAggResult v = .ok out` decomposes into the
    parameters and underlying raw buffer. -/
theorem sumRowsAggResult_ok_inv {v : PrivNDArray}
    {out : PrivAggNDArray}
    (h : sumRowsAggResult v = .ok out) :
    ∃ p raw, sumRowsAggParams? v = some p ∧ raw = v.value.toInt64 ∧
             out = {
               value  := v.value.sumColumnsInt64,
               shape  := raw.shape.tail,
               layout := .flat,
               domain := [NDArrayDomain.int64 (some (p.N * (p.C + 1))) none none],
               bound  := [{ l0 := none,
                            l1 := some (.nat (v.bound * (p.C + 1))),
                            linf := none,
                            l2 := none }] } := by
  unfold sumRowsAggResult at h
  cases hP : sumRowsAggParams? v with
  | none => rw [hP] at h; cases h
  | some p =>
      refine ⟨p, v.value.toInt64, rfl, rfl, ?_⟩
      rw [hP] at h
      cases h
      rfl

/-- Aggregate value-domain Linf for the column-sum output: each cell
    of `sumColumnsInt64 raw` has `|cell| ≤ N * (C+1)` when `v`'s
    metadata + `sumRowsAggParams` extract `p.N` row count + `p.C`
    per-record L1 bound. Bridges the input DomainValid through the
    `sumColumnsInt64_cell_natAbs_le` lemma. -/
theorem sumRowsAggResult_output_cell_natAbs_le
    {v : PrivNDArray} {p : SumRowsAggParams} {raw : RawNDArray Int64}
    (hP : sumRowsAggParams? v = some p)
    (hR : raw = v.value.toInt64)
    (hvalid : PrivNDArray.MetadataValid v) :
    ∀ c ∈ (RawNDArray.sumColumnsInt64 raw).data,
        c.toInt.natAbs ≤ p.N * (p.C + 1) := by
  have hps : v.pshape = .record :: p.rest := (sumRowsAggParams?_some hP).1
  have hDom : v.domain.signedRecordL1Bound? = some (p.C + 1) :=
    (sumRowsAggParams?_some hP).2.1
  have hMaxR : v.maxRecords = some p.N := (sumRowsAggParams?_some hP).2.2.1
  have hOverflow : p.N * (p.C + 1) ≤ Int64.maxValue.toInt.natAbs :=
    (sumRowsAggParams?_some hP).2.2.2
  have hdtc := PrivNDArray.value_dtype_eq_domain_dtype hvalid
  have hdt_dom : v.domain.dtype = .int64 :=
    NDArrayDomain.dtype_eq_int64_of_signedRecordL1Bound?_some hDom
  have hdt : v.value.dtype = .int64 := by rw [hdtc, hdt_dom]
  have hv0 := RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt
  have hv : v.value = .int64 raw := by
    rw [← hR] at hv0
    exact hv0
  have hShv := hvalid.shape
  have hraw_valid : raw.Valid := by
    have hValRaw : v.value.Valid := hShv.1
    rw [hv] at hValRaw; exact hValRaw
  have hSV : shapeValid v.pshape v.value.shape := hShv.2.1
  have hHasOne : hasOneRecordAxis v.pshape := hShv.2.2.1
  rw [hps, hv, RawNDArrayValue.shape_int64] at hSV
  rw [hps] at hHasOne
  cases hRS : raw.shape with
  | nil => rw [hRS] at hSV; exact absurd hSV id
  | cons N₀ inner =>
    rw [hRS] at hSV
    -- Per-cell input bound via DomainValid + L1 fact.
    have hPerCell : ∀ row ∈ raw.splitAxis0,
        ∀ c ∈ row.data, c.toInt.natAbs ≤ p.C + 1 := by
      intro row hrow_in c hc
      have hDomValid : ∀ rec ∈ v.value.recordsAlongBottom v.pshape,
          NDArrayDomain.checkRawRecord v.domain rec := hvalid.domain
      have h_rec_in :
          (RawNDArrayValue.int64 row) ∈ v.value.recordsAlongBottom v.pshape := by
        rw [hv, hps, RawNDArrayValue.recordsAlongBottom_int64,
            RawNDArray.recordsAlongBottom_record_head]
        exact List.mem_map.mpr ⟨row, hrow_in, rfl⟩
      have hCheck := hDomValid _ h_rec_in
      have hL1 : RawNDArray.checkL1Le (p.C + 1) row := by
        have hDomCases : ∃ linf? l2?,
            v.domain = .int64 linf? (some (p.C + 1)) l2? := by
          cases hd : v.domain with
          | int64 linf? l1? l2? =>
            rw [hd] at hDom
            unfold NDArrayDomain.signedRecordL1Bound? NDArrayDomain.recordL1Bound? at hDom
            cases l1? with
            | none => simp at hDom
            | some C =>
              simp at hDom; cases hDom; exact ⟨linf?, l2?, rfl⟩
          | float64 _ _ _ _ =>
            rw [hd] at hDom
            simp [NDArrayDomain.signedRecordL1Bound?,
                  NDArrayDomain.recordL1Bound?] at hDom
          | uint64 _ =>
            rw [hd] at hDom
            simp [NDArrayDomain.signedRecordL1Bound?,
                  NDArrayDomain.recordL1Bound?] at hDom
        obtain ⟨linf?, l2?, hdEq⟩ := hDomCases
        rw [hdEq] at hCheck
        exact hCheck.2.1 _ rfl
      unfold RawNDArray.checkL1Le at hL1
      have : c.toInt.natAbs ∈ ((row.map Int64.toInt).data.map Int.natAbs) := by
        apply List.mem_map.mpr
        refine ⟨c.toInt, ?_, rfl⟩
        apply List.mem_map.mpr
        exact ⟨c, hc, rfl⟩
      have := nat_single_le_sum _ _ this
      rw [← RawNDArray.l1Norm_eq_sum_map_natAbs] at this
      exact Nat.le_trans this hL1
    -- Row count bound via SizeValid.
    have hSizeRaw : raw.splitAxis0.length ≤ p.N := by
      have hSize : PrivNDArray.SizeValid v := hvalid.size
      unfold PrivNDArray.SizeValid at hSize
      rw [hMaxR, hv, hps, RawNDArrayValue.recordsAlongBottom_int64,
          RawNDArray.recordsAlongBottom_record_head] at hSize
      simp only [recordsCappedBy, List.length_map] at hSize
      exact hSize
    have hOverRaw : raw.splitAxis0.length * (p.C + 1) ≤
        Int64.maxValue.toInt.natAbs :=
      Nat.le_trans (Nat.mul_le_mul_right _ hSizeRaw) hOverflow
    -- Apply the column-sum cell bound, then tighten via row count.
    intro c hc
    have := RawNDArray.sumColumnsInt64_cell_natAbs_le hRS hraw_valid
              (p.C + 1) hPerCell hOverRaw c hc
    exact Nat.le_trans this (Nat.mul_le_mul_right _ hSizeRaw)

/-- `sumRowsAggParams? v = some p` plus dtype coherence forces the
    executable value tag to be `.int64`. -/
theorem sumRowsAggParams?_value_int64 {v : PrivNDArray} {p : SumRowsAggParams}
    (h : sumRowsAggParams? v = some p)
    (hdtc : v.value.dtype = v.domain.dtype) :
    ∃ raw, v.value = .int64 raw := by
  have ⟨_, hdom, _, _⟩ := sumRowsAggParams?_some h
  cases hv : v.value with
  | int64 raw => exact ⟨raw, rfl⟩
  | float64 raw =>
      have hdt : v.domain.dtype = .int64 :=
        NDArrayDomain.dtype_eq_int64_of_signedRecordL1Bound?_some hdom
      rw [hv, hdt] at hdtc
      simp [RawNDArrayValue.dtype] at hdtc
  | uint64 raw =>
      have hdt : v.domain.dtype = .int64 :=
        NDArrayDomain.dtype_eq_int64_of_signedRecordL1Bound?_some hdom
      rw [hv, hdt] at hdtc
      simp [RawNDArrayValue.dtype] at hdtc

theorem sumRowsAggParams?_value_eq_int64_toInt64 {v : PrivNDArray}
    {p : SumRowsAggParams}
    (h : sumRowsAggParams? v = some p)
    (hvalid : PrivNDArray.MetadataValid v) :
    v.value = .int64 v.value.toInt64 := by
  have hdtc := PrivNDArray.value_dtype_eq_domain_dtype hvalid
  have hDom : v.domain.signedRecordL1Bound? = some (p.C + 1) :=
    (sumRowsAggParams?_some h).2.1
  have hdt_dom : v.domain.dtype = .int64 :=
    NDArrayDomain.dtype_eq_int64_of_signedRecordL1Bound?_some hDom
  have hdt : v.value.dtype = .int64 := by rw [hdtc, hdt_dom]
  exact RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt

def sumRowsL1NDArrayRuleSound :
    RuleSoundness sumRowsL1NDArrayImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hvalid_cs := ctx.valid
    have hvalid_cs' := ctx.valid'
    have hc := ctx.control.lookup .here
    have hPeq := sumRowsAggParams?_eq_of_controlRel hc
    have hEKeq := sumRowsAggErrorKind_eq_of_controlRel hc
    show ResultControlRel .privAggNDArray
                          (sumRowsAggResult (env.lookup .here))
                          (sumRowsAggResult (env'.lookup .here))
    unfold sumRowsAggResult
    cases hP : sumRowsAggParams? (env.lookup .here) with
    | none =>
        rw [hPeq] at hP; rw [hP]; simp; exact hEKeq
    | some p =>
        have hP' : sumRowsAggParams? (env'.lookup .here) = some p := hPeq ▸ hP
        obtain ⟨raw, hv⟩ := sumRowsAggParams?_value_int64 hP
          (PrivNDArray.value_dtype_eq_domain_dtype (hvalid_cs.metadata .here))
        obtain ⟨raw', hv'⟩ := sumRowsAggParams?_value_int64 hP'
          (PrivNDArray.value_dtype_eq_domain_dtype (hvalid_cs'.metadata .here))
        rw [hP', hv, hv']
        show PrivAggNDArray.ControlRel _ _
        refine ⟨rfl, ?shape, rfl, ?bound, ?zb⟩
        case shape =>
                  -- raw.shape.tail = raw'.shape.tail via pshape pinning the inner shape.
                  -- pshape = .record :: p.rest with p.rest all-fixed (hasOneRecordAxis),
                  -- so shapeValid p.rest pins the tail uniquely on both sides.
                  have hv  : (env.lookup .here).value  = .int64 raw  := hv
                  have hv' : (env'.lookup .here).value = .int64 raw' := hv'
                  have hps  : (env.lookup .here).pshape  = .record :: p.rest :=
                    (sumRowsAggParams?_some hP).1
                  have hps' : (env'.lookup .here).pshape = .record :: p.rest :=
                    (sumRowsAggParams?_some hP').1
                  have hShv  := (hvalid_cs.metadata  .here).shape
                  have hShv' := (hvalid_cs'.metadata .here).shape
                  have hSV  : shapeValid (env.lookup .here).pshape  (env.lookup .here).value.shape  := hShv.2.1
                  have hSV' : shapeValid (env'.lookup .here).pshape (env'.lookup .here).value.shape := hShv'.2.1
                  have hHasOne : hasOneRecordAxis (env.lookup .here).pshape := hShv.2.2.1
                  rw [hps, hv, RawNDArrayValue.shape_int64] at hSV
                  rw [hps] at hHasOne
                  rw [hps', hv', RawNDArrayValue.shape_int64] at hSV'
                  -- hSV : shapeValid (.record :: p.rest) raw.shape
                  -- hHasOne : p.rest.all (· matches .fixed _)
                  -- Decompose raw.shape via .record case.
                  cases hRS : raw.shape with
                  | nil => rw [hRS] at hSV; exact absurd hSV id
                  | cons N inner =>
                    cases hRS' : raw'.shape with
                    | nil => rw [hRS'] at hSV'; exact absurd hSV' id
                    | cons N' inner' =>
                      rw [hRS] at hSV
                      rw [hRS'] at hSV'
                      have h_inner : shapeValid p.rest inner := hSV
                      have h_inner' : shapeValid p.rest inner' := hSV'
                      have h_eq : inner = inner' :=
                        shapeValid_all_fixed_eq p.rest hHasOne h_inner h_inner'
                      show inner = inner'
                      exact h_eq
        case bound =>
                  show ([AggBound.mk none (some (.nat ((env.lookup .here).bound * (p.C + 1)))) none none] : List AggBound) =
                       [AggBound.mk none (some (.nat ((env'.lookup .here).bound * (p.C + 1)))) none none]
                  rw [hc.2.2.2.1]
        case zb =>
                  -- IsZeroBound requires bound.head = AggBound.uniform 0 ⇒ all four
                  -- components some 0; here l0 = none ≠ some 0, vacuous.
                  intro hzb
                  simp [PrivAggNDArray.IsZeroBound, PrivAggNDArray.isZeroBoundBool] at hzb
    )
  metadata_sound := by
    intro env w c c' hvalid happly
    simp only [sumRowsL1NDArrayImpl, Prod.mk.injEq] at happly
    obtain ⟨hres, _⟩ := happly
    obtain ⟨p, raw, hP, hR, hw⟩ := sumRowsAggResult_ok_inv hres
    have hv0 := sumRowsAggParams?_value_eq_int64_toInt64 hP
      (hvalid.metadata .here)
    have hv : (env.lookup .here).value = .int64 raw := by
      rw [← hR] at hv0
      exact hv0
    have hShv := (hvalid.metadata .here).shape
    have hraw_valid : raw.Valid := by
      have hValRaw : (env.lookup .here).value.Valid := hShv.1
      rw [hv] at hValRaw
      exact hValRaw
    cases hw
    refine ⟨⟨?val_shape, ?val_valid, ?layout_valid, ?dtype⟩, ?domain, trivial⟩
    case val_shape =>
      change ((env.lookup .here).value.sumColumnsInt64).shape = raw.shape.tail
      rw [hv]
      simp only [RawNDArrayValue.sumColumnsInt64, RawNDArrayValue.shape_int64]
      exact RawNDArray.sumColumnsInt64_shape_eq_tail raw
    case val_valid =>
      change ((env.lookup .here).value.sumColumnsInt64).Valid
      rw [hv]
      show (RawNDArrayValue.int64 (RawNDArray.sumColumnsInt64 raw)).Valid
      exact RawNDArray.sumColumnsInt64_valid hraw_valid
    case domain =>
      show PrivAggNDArray.DomainValid _
      simp only [PrivAggNDArray.DomainValid]
      -- Output domain = [.int64 (some (p.N * (p.C + 1))) none none].
      -- checkRawRecord reduces to (Linf bound) ∧ True ∧ True.
      refine ⟨?linf, ?_, ?_⟩
      · intro B hB
        injection hB with hBeq
        rw [← hBeq]
        unfold RawNDArray.checkLinfLe
        rw [← hR]
        exact sumRowsAggResult_output_cell_natAbs_le
          (v := env.lookup .here) (p := p) (raw := raw)
          hP hR (hvalid.metadata .here)
      · intro _ hC; cases hC
      · intro _ hC; cases hC
    case layout_valid =>
      exact ⟨rfl, rfl⟩
    case dtype =>
      rfl
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    have hctrlH := hinv.control.lookup .here
    simp only [sumRowsL1NDArrayImpl, Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := happly₁
    obtain ⟨hres₂, _⟩ := happly₂
    obtain ⟨p, raw, hP, hR, hw⟩ := sumRowsAggResult_ok_inv hres₁
    obtain ⟨p', raw', hP', hR', hw'⟩ := sumRowsAggResult_ok_inv hres₂
    have hPeq : sumRowsAggParams? (env.lookup .here) = sumRowsAggParams? (env'.lookup .here) :=
      sumRowsAggParams?_eq_of_controlRel hctrlH
    rw [hP, hP'] at hPeq
    have hpp : p = p' := Option.some.inj hPeq
    subst hpp
    have hv0 := sumRowsAggParams?_value_eq_int64_toInt64 hP
      (hvalid.metadata .here)
    have hv0' := sumRowsAggParams?_value_eq_int64_toInt64 hP'
      (hvalid'.metadata .here)
    have hv  : (env.lookup .here).value  = .int64 raw  := by
      rw [← hR] at hv0
      exact hv0
    have hv' : (env'.lookup .here).value = .int64 raw' := by
      rw [← hR'] at hv0'
      exact hv0'
    have hps  : (env.lookup .here).pshape  = .record :: p.rest := (sumRowsAggParams?_some hP).1
    have hps' : (env'.lookup .here).pshape = .record :: p.rest := (sumRowsAggParams?_some hP').1
    have hDom  : (env.lookup .here).domain.signedRecordL1Bound?  = some (p.C + 1) := (sumRowsAggParams?_some hP).2.1
    have hMaxR : (env.lookup .here).maxRecords = some p.N := (sumRowsAggParams?_some hP).2.2.1
    have hOverflow : p.N * (p.C + 1) ≤ Int64.maxValue.toInt.natAbs := (sumRowsAggParams?_some hP).2.2.2
    cases hw; cases hw'
    rw [hv, hv']
    refine ⟨hctrl_out.1, hctrl_out.2.1, hctrl_out.2.2.1, hctrl_out.2.2.2.1, ?_⟩
    -- Extract `raw.shape = N₀ :: inner` via shapeValid on `.record :: p.rest`.
    have hShv := (hvalid.metadata .here).shape
    have hShv' := (hvalid'.metadata .here).shape
    have hraw_valid : raw.Valid := by have := hShv.1; rw [hv] at this; exact this
    have hraw'_valid : raw'.Valid := by have := hShv'.1; rw [hv'] at this; exact this
    have hSV  : shapeValid (env.lookup .here).pshape  (env.lookup .here).value.shape  := hShv.2.1
    have hSV' : shapeValid (env'.lookup .here).pshape (env'.lookup .here).value.shape := hShv'.2.1
    have hHasOne : hasOneRecordAxis (env.lookup .here).pshape := hShv.2.2.1
    rw [hps, hv, RawNDArrayValue.shape_int64] at hSV
    rw [hps] at hHasOne
    rw [hps', hv', RawNDArrayValue.shape_int64] at hSV'
    -- Cases on raw.shape and raw'.shape; nil contradicts shapeValid.
    cases hRS : raw.shape with
    | nil => rw [hRS] at hSV; exact absurd hSV id
    | cons N₀ inner =>
      cases hRS' : raw'.shape with
      | nil => rw [hRS'] at hSV'; exact absurd hSV' id
      | cons N₀' inner' =>
        rw [hRS] at hSV
        rw [hRS'] at hSV'
        have h_inner_eq : inner = inner' :=
          shapeValid_all_fixed_eq p.rest hHasOne hSV hSV'
        -- Extract per-cell bound on raw / raw' from DomainValid.
        have hPerCell : ∀ row ∈ raw.splitAxis0, ∀ c ∈ row.data, c.toInt.natAbs ≤ p.C + 1 := by
          intro row hrow_in c hc
          have hDomValid : ∀ rec ∈ (env.lookup .here).value.recordsAlongBottom (env.lookup .here).pshape,
              NDArrayDomain.checkRawRecord (env.lookup .here).domain rec :=
            (hvalid.metadata .here).domain
          -- Specialize to row.
          have h_rec_in :
              (RawNDArrayValue.int64 row) ∈ (env.lookup .here).value.recordsAlongBottom (env.lookup .here).pshape := by
            rw [hv, hps, RawNDArrayValue.recordsAlongBottom_int64,
                RawNDArray.recordsAlongBottom_record_head]
            exact List.mem_map.mpr ⟨row, hrow_in, rfl⟩
          have hCheck := hDomValid _ h_rec_in
          -- Extract the L1 conjunct.
          have hL1 : RawNDArray.checkL1Le (p.C + 1) row := by
            -- domain = .int64 linf? l1? l2? with l1? = some (p.C+1) per hDom.
            have hDomCases : ∃ linf? l2?, (env.lookup .here).domain = .int64 linf? (some (p.C + 1)) l2? := by
              cases hd : (env.lookup .here).domain with
              | int64 linf? l1? l2? =>
                rw [hd] at hDom
                unfold NDArrayDomain.signedRecordL1Bound? NDArrayDomain.recordL1Bound? at hDom
                cases l1? with
                | none => simp at hDom
                | some C =>
                  simp at hDom
                  cases hDom
                  exact ⟨linf?, l2?, rfl⟩
              | float64 _ _ _ _ => rw [hd] at hDom; simp [NDArrayDomain.signedRecordL1Bound?, NDArrayDomain.recordL1Bound?] at hDom
              | uint64 _ => rw [hd] at hDom; simp [NDArrayDomain.signedRecordL1Bound?, NDArrayDomain.recordL1Bound?] at hDom
            obtain ⟨linf?, l2?, hdEq⟩ := hDomCases
            rw [hdEq] at hCheck
            -- hCheck : checkRawRecord (.int64 linf? (some (p.C+1)) l2?) (.int64 row)
            exact hCheck.2.1 _ rfl
          -- L1 bound on row.intView ⇒ per-cell bound.
          unfold RawNDArray.checkL1Le at hL1
          have : c.toInt.natAbs ∈ ((row.map Int64.toInt).data.map Int.natAbs) := by
            apply List.mem_map.mpr
            refine ⟨c.toInt, ?_, rfl⟩
            apply List.mem_map.mpr
            exact ⟨c, hc, rfl⟩
          have := nat_single_le_sum _ _ this
          rw [← RawNDArray.l1Norm_eq_sum_map_natAbs] at this
          exact Nat.le_trans this hL1
        -- Same for raw' (symmetric).
        have hPerCell' : ∀ row ∈ raw'.splitAxis0, ∀ c ∈ row.data, c.toInt.natAbs ≤ p.C + 1 := by
          intro row hrow_in c hc
          have hDomValid' : ∀ rec ∈ (env'.lookup .here).value.recordsAlongBottom (env'.lookup .here).pshape,
              NDArrayDomain.checkRawRecord (env'.lookup .here).domain rec :=
            (hvalid'.metadata .here).domain
          have h_rec_in :
              (RawNDArrayValue.int64 row) ∈ (env'.lookup .here).value.recordsAlongBottom (env'.lookup .here).pshape := by
            rw [hv', hps', RawNDArrayValue.recordsAlongBottom_int64,
                RawNDArray.recordsAlongBottom_record_head]
            exact List.mem_map.mpr ⟨row, hrow_in, rfl⟩
          have hCheck := hDomValid' _ h_rec_in
          -- env'.domain via hctrl: env'.domain = env.domain.
          have hDom' : (env'.lookup .here).domain.signedRecordL1Bound? = some (p.C + 1) := by
            rw [← hctrlH.2.2.1]; exact hDom
          have hL1 : RawNDArray.checkL1Le (p.C + 1) row := by
            have hDomCases : ∃ linf? l2?, (env'.lookup .here).domain = .int64 linf? (some (p.C + 1)) l2? := by
              cases hd : (env'.lookup .here).domain with
              | int64 linf? l1? l2? =>
                rw [hd] at hDom'
                unfold NDArrayDomain.signedRecordL1Bound? NDArrayDomain.recordL1Bound? at hDom'
                cases l1? with
                | none => simp at hDom'
                | some C =>
                  simp at hDom'
                  cases hDom'
                  exact ⟨linf?, l2?, rfl⟩
              | float64 _ _ _ _ => rw [hd] at hDom'; simp [NDArrayDomain.signedRecordL1Bound?, NDArrayDomain.recordL1Bound?] at hDom'
              | uint64 _ => rw [hd] at hDom'; simp [NDArrayDomain.signedRecordL1Bound?, NDArrayDomain.recordL1Bound?] at hDom'
            obtain ⟨linf?, l2?, hdEq⟩ := hDomCases
            rw [hdEq] at hCheck
            exact hCheck.2.1 _ rfl
          unfold RawNDArray.checkL1Le at hL1
          have : c.toInt.natAbs ∈ ((row.map Int64.toInt).data.map Int.natAbs) := by
            apply List.mem_map.mpr
            refine ⟨c.toInt, ?_, rfl⟩
            apply List.mem_map.mpr
            exact ⟨c, hc, rfl⟩
          have := nat_single_le_sum _ _ this
          rw [← RawNDArray.l1Norm_eq_sum_map_natAbs] at this
          exact Nat.le_trans this hL1
        -- Overflow guard: raw.splitAxis0.length ≤ p.N, so length * (C+1) ≤ N * (C+1) ≤ Int64.max.
        have hSizeRaw : raw.splitAxis0.length ≤ p.N := by
          have hSize : PrivNDArray.SizeValid (env.lookup .here) := (hvalid.metadata .here).size
          unfold PrivNDArray.SizeValid at hSize
          rw [hMaxR, hv, hps, RawNDArrayValue.recordsAlongBottom_int64,
              RawNDArray.recordsAlongBottom_record_head] at hSize
          -- hSize : recordsCappedBy (some p.N) (raw.splitAxis0.map .int64)
          simp only [recordsCappedBy, List.length_map] at hSize
          exact hSize
        have hSizeRaw' : raw'.splitAxis0.length ≤ p.N := by
          have hSize : PrivNDArray.SizeValid (env'.lookup .here) := (hvalid'.metadata .here).size
          have hMaxR' : (env'.lookup .here).maxRecords = some p.N := by
            rw [← hctrlH.2.2.2.2.1]; exact hMaxR
          unfold PrivNDArray.SizeValid at hSize
          rw [hMaxR', hv', hps', RawNDArrayValue.recordsAlongBottom_int64,
              RawNDArray.recordsAlongBottom_record_head] at hSize
          simp only [recordsCappedBy, List.length_map] at hSize
          exact hSize
        have hOverRaw : raw.splitAxis0.length * (p.C + 1) ≤ Int64.maxValue.toInt.natAbs :=
          Nat.le_trans (Nat.mul_le_mul_right _ hSizeRaw) hOverflow
        have hOverRaw' : raw'.splitAxis0.length * (p.C + 1) ≤ Int64.maxValue.toInt.natAbs :=
          Nat.le_trans (Nat.mul_le_mul_right _ hSizeRaw') hOverflow
        -- Bridge both sumColumnsInt64 outputs.
        have hBridge :=
          RawNDArray.sumColumnsInt64_intView_data_eq hRS hraw_valid (p.C + 1) hPerCell hOverRaw
        have hBridge' :=
          RawNDArray.sumColumnsInt64_intView_data_eq hRS' hraw'_valid (p.C + 1) hPerCell' hOverRaw'
        -- Extract input lcsDist bound.
        obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
        have hrec := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
          (env.lookup .here) (by rw [hv]; rfl)
        have hrec' := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
          (env'.lookup .here) (by rw [hv']; rfl)
        rw [hv, hps, RawNDArrayValue.recordsAlongBottom_int64,
          RawNDArray.recordsAlongBottom_record_head] at hrec
        rw [hv', hps', RawNDArrayValue.recordsAlongBottom_int64,
          RawNDArray.recordsAlongBottom_record_head] at hrec'
        rw [hrec, hrec'] at hdist
        -- hdist : lcsDist (raw.splitAxis0.map .int64) (raw'.splitAxis0.map .int64) ≤ v.bound
        have hLcsRaw : lcsDist raw.splitAxis0 raw'.splitAxis0 ≤ (env.lookup .here).bound := by
          have h_map := lcsDist_map_le RawNDArrayValue.toInt64
            (raw.splitAxis0.map RawNDArrayValue.int64)
            (raw'.splitAxis0.map RawNDArrayValue.int64)
          simp only [List.map_map] at h_map
          have hid : (RawNDArrayValue.toInt64 ∘ RawNDArrayValue.int64) = id := by
            funext x; rfl
          rw [hid, List.map_id, List.map_id] at h_map
          exact Nat.le_trans h_map hdist
        -- Hypotheses for sumList_dist_le_lcsDist.
        have hShapeIntView :
            ∀ z ∈ raw.splitAxis0 ++ raw'.splitAxis0, (RawNDArray.intView z).data.length = inner.natProd := by
          intro z hz
          rcases List.mem_append.mp hz with hL | hR
          · rw [RawNDArray.intView_data_length]
            exact RawNDArray.splitAxis0_row_data_length hRS hraw_valid z hL
          · rw [RawNDArray.intView_data_length, h_inner_eq]
            exact RawNDArray.splitAxis0_row_data_length hRS' hraw'_valid z hR
        have hL1IntView :
            ∀ z ∈ raw.splitAxis0 ++ raw'.splitAxis0, (RawNDArray.intView z).l1Norm ≤ p.C + 1 := by
          intro z hz
          rcases List.mem_append.mp hz with hL | hR
          · -- L1 bound from per-cell via checkL1Le (already extracted in hPerCell, but
            -- we need l1Norm form). Re-derive via DomainValid.
            have hDomValid : ∀ rec ∈ (env.lookup .here).value.recordsAlongBottom (env.lookup .here).pshape,
                NDArrayDomain.checkRawRecord (env.lookup .here).domain rec :=
              (hvalid.metadata .here).domain
            have h_rec_in :
                (RawNDArrayValue.int64 z) ∈ (env.lookup .here).value.recordsAlongBottom (env.lookup .here).pshape := by
              rw [hv, hps, RawNDArrayValue.recordsAlongBottom_int64,
                  RawNDArray.recordsAlongBottom_record_head]
              exact List.mem_map.mpr ⟨z, hL, rfl⟩
            have hCheck := hDomValid _ h_rec_in
            have hDomCases : ∃ linf? l2?, (env.lookup .here).domain = .int64 linf? (some (p.C + 1)) l2? := by
              cases hd : (env.lookup .here).domain with
              | int64 linf? l1? l2? =>
                rw [hd] at hDom
                unfold NDArrayDomain.signedRecordL1Bound? NDArrayDomain.recordL1Bound? at hDom
                cases l1? with
                | none => simp at hDom
                | some C =>
                  simp at hDom; cases hDom; exact ⟨linf?, l2?, rfl⟩
              | float64 _ _ _ _ => rw [hd] at hDom; simp [NDArrayDomain.signedRecordL1Bound?, NDArrayDomain.recordL1Bound?] at hDom
              | uint64 _ => rw [hd] at hDom; simp [NDArrayDomain.signedRecordL1Bound?, NDArrayDomain.recordL1Bound?] at hDom
            obtain ⟨linf?, l2?, hdEq⟩ := hDomCases
            rw [hdEq] at hCheck
            exact hCheck.2.1 _ rfl
          · -- Symmetric for raw'.
            have hDomValid' : ∀ rec ∈ (env'.lookup .here).value.recordsAlongBottom (env'.lookup .here).pshape,
                NDArrayDomain.checkRawRecord (env'.lookup .here).domain rec :=
              (hvalid'.metadata .here).domain
            have h_rec_in :
                (RawNDArrayValue.int64 z) ∈ (env'.lookup .here).value.recordsAlongBottom (env'.lookup .here).pshape := by
              rw [hv', hps', RawNDArrayValue.recordsAlongBottom_int64,
                  RawNDArray.recordsAlongBottom_record_head]
              exact List.mem_map.mpr ⟨z, hR, rfl⟩
            have hCheck := hDomValid' _ h_rec_in
            have hDom' : (env'.lookup .here).domain.signedRecordL1Bound? = some (p.C + 1) := by
              rw [← hctrlH.2.2.1]; exact hDom
            have hDomCases : ∃ linf? l2?, (env'.lookup .here).domain = .int64 linf? (some (p.C + 1)) l2? := by
              cases hd : (env'.lookup .here).domain with
              | int64 linf? l1? l2? =>
                rw [hd] at hDom'
                unfold NDArrayDomain.signedRecordL1Bound? NDArrayDomain.recordL1Bound? at hDom'
                cases l1? with
                | none => simp at hDom'
                | some C =>
                  simp at hDom'; cases hDom'; exact ⟨linf?, l2?, rfl⟩
              | float64 _ _ _ _ => rw [hd] at hDom'; simp [NDArrayDomain.signedRecordL1Bound?, NDArrayDomain.recordL1Bound?] at hDom'
              | uint64 _ => rw [hd] at hDom'; simp [NDArrayDomain.signedRecordL1Bound?, NDArrayDomain.recordL1Bound?] at hDom'
            obtain ⟨linf?, l2?, hdEq⟩ := hDomCases
            rw [hdEq] at hCheck
            exact hCheck.2.1 _ rfl
        -- `sumList_dist_le_lcsDist` requires `∀ z, ...`, while we only know the
        -- shape/L1 facts for `z ∈ raw.splitAxis0 ∪ raw'.splitAxis0`. We wrap
        -- `intView` with a safe default outside the union so the universal
        -- hypotheses hold, then show the wrapper agrees with `intView` on the
        -- two lists via `List.map_congr_left`.
        classical
        let f : RawNDArray Int64 → RawNDArray Int := fun z =>
          if z ∈ raw.splitAxis0 ∨ z ∈ raw'.splitAxis0 then z.intView
          else ⟨inner, List.replicate inner.natProd 0⟩
        have hShapeF : ∀ z, (f z).data.length = inner.natProd := by
          intro z
          show (if z ∈ raw.splitAxis0 ∨ z ∈ raw'.splitAxis0 then z.intView
                else (⟨inner, List.replicate inner.natProd 0⟩ : RawNDArray Int)).data.length = inner.natProd
          split
          · rename_i hmem
            rcases hmem with h | h
            · rw [RawNDArray.intView_data_length]
              exact RawNDArray.splitAxis0_row_data_length hRS hraw_valid z h
            · rw [RawNDArray.intView_data_length, h_inner_eq]
              exact RawNDArray.splitAxis0_row_data_length hRS' hraw'_valid z h
          · exact List.length_replicate
        have hCF : ∀ z, (f z).l1Norm ≤ p.C + 1 := by
          intro z
          show (if z ∈ raw.splitAxis0 ∨ z ∈ raw'.splitAxis0 then z.intView
                else (⟨inner, List.replicate inner.natProd 0⟩ : RawNDArray Int)).l1Norm ≤ p.C + 1
          split
          · rename_i hmem
            rcases hmem with h | h
            · exact hL1IntView z (List.mem_append.mpr (Or.inl h))
            · exact hL1IntView z (List.mem_append.mpr (Or.inr h))
          · -- l1Norm of replicate-0 array = 0
            show RawNDArray.l1Norm ⟨inner, List.replicate inner.natProd 0⟩ ≤ p.C + 1
            have h_zero : RawNDArray.l1Norm ⟨inner, List.replicate inner.natProd 0⟩ = 0 := by
              show (List.replicate inner.natProd (0 : Int)).foldl
                      (fun acc v => acc + v.natAbs) 0 = 0
              induction inner.natProd with
              | zero => simp
              | succ k ih =>
                simp only [List.replicate_succ, List.foldl_cons]
                exact ih
            rw [h_zero]; exact Nat.zero_le _
        have hSumDist :=
          RawNDArray.sumList_dist_le_lcsDist inner f hShapeF (p.C + 1) hCF
            raw.splitAxis0 raw'.splitAxis0
        -- Replace `raw.splitAxis0.map f` with `raw.splitAxis0.map intView` (in-union ⇒ f = intView).
        have hMapR : raw.splitAxis0.map f = raw.splitAxis0.map RawNDArray.intView := by
          apply List.map_congr_left
          intro z hz
          show (if z ∈ raw.splitAxis0 ∨ z ∈ raw'.splitAxis0 then z.intView
                else (⟨inner, List.replicate inner.natProd 0⟩ : RawNDArray Int)) = z.intView
          rw [if_pos (Or.inl hz)]
        have hMapR' : raw'.splitAxis0.map f = raw'.splitAxis0.map RawNDArray.intView := by
          apply List.map_congr_left
          intro z hz
          show (if z ∈ raw.splitAxis0 ∨ z ∈ raw'.splitAxis0 then z.intView
                else (⟨inner, List.replicate inner.natProd 0⟩ : RawNDArray Int)) = z.intView
          rw [if_pos (Or.inr hz)]
        rw [hMapR, hMapR'] at hSumDist
        -- hSumDist : l1IntList.dist (sumList (raw.splitAxis0.map intView) inner).data
        --                            (sumList (raw'.splitAxis0.map intView) inner).data
        --             ≤ lcsDist raw.splitAxis0 raw'.splitAxis0 * (p.C + 1)
        -- BoundRelBody is now `L1 ∧ L2`; our bound has l2 = none so the L2
        -- arm is vacuous (`True`). Split via `refine ⟨?l1, ?l2⟩`.
        refine ⟨?l1arm, ?l2arm⟩
        case l2arm => trivial
        case l1arm =>
          show Metric.l1Int64List.dist (RawNDArray.sumColumnsInt64 raw).data
                                         (RawNDArray.sumColumnsInt64 raw').data
             ≤ (env.lookup .here).bound * (p.C + 1)
          unfold Metric.l1Int64List at *
          show Metric.l1IntList.dist ((RawNDArray.sumColumnsInt64 raw).data.map Int64.toInt)
                                      ((RawNDArray.sumColumnsInt64 raw').data.map Int64.toInt)
             ≤ (env.lookup .here).bound * (p.C + 1)
          rw [hBridge]
          rw [show (RawNDArray.sumColumnsInt64 raw').data.map Int64.toInt =
                   (RawNDArray.sumList (raw'.splitAxis0.map RawNDArray.intView) inner).data from by
                rw [hBridge', h_inner_eq]]
          exact Nat.le_trans hSumDist
                (Nat.mul_le_mul_right _ hLcsRaw)
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

/-- Inversion: `sumRowsAggL2Result v = .ok out` decomposes into the
    parameters and underlying raw buffer. -/
theorem sumRowsAggL2Result_ok_inv {v : PrivNDArray}
    {out : PrivAggNDArray}
    (h : sumRowsAggL2Result v = .ok out) :
    ∃ p raw, sumRowsAggL2Params? v = some p ∧ raw = v.value.toInt64 ∧
             out = {
               value  := v.value.sumColumnsInt64,
               shape  := raw.shape.tail,
               layout := .flat,
               domain := [NDArrayDomain.int64 (some (p.N * (p.C + 1))) none none],
               bound  := [{ l0 := none,
                            l1 := none,
                            linf := none,
                            l2 := some (.nat (v.bound * (p.C + 1))) }] } := by
  unfold sumRowsAggL2Result at h
  cases hP : sumRowsAggL2Params? v with
  | none => rw [hP] at h; cases h
  | some p =>
      refine ⟨p, v.value.toInt64, rfl, rfl, ?_⟩
      rw [hP] at h
      cases h
      rfl

/-- `sumRowsAggL2Params? v = some p` plus dtype coherence forces the
    executable value tag to be `.int64`. -/
theorem sumRowsAggL2Params?_value_int64 {v : PrivNDArray} {p : SumRowsAggParams}
    (h : sumRowsAggL2Params? v = some p)
    (hdtc : v.value.dtype = v.domain.dtype) :
    ∃ raw, v.value = .int64 raw := by
  have ⟨_, hdom, _, _⟩ := sumRowsAggL2Params?_some h
  cases hv : v.value with
  | int64 raw => exact ⟨raw, rfl⟩
  | float64 raw =>
      have hdt : v.domain.dtype = .int64 :=
        NDArrayDomain.dtype_eq_int64_of_signedRecordL2Bound?_some hdom
      rw [hv, hdt] at hdtc
      simp [RawNDArrayValue.dtype] at hdtc
  | uint64 raw =>
      have hdt : v.domain.dtype = .int64 :=
        NDArrayDomain.dtype_eq_int64_of_signedRecordL2Bound?_some hdom
      rw [hv, hdt] at hdtc
      simp [RawNDArrayValue.dtype] at hdtc

theorem sumRowsAggL2Params?_value_eq_int64_toInt64 {v : PrivNDArray}
    {p : SumRowsAggParams}
    (h : sumRowsAggL2Params? v = some p)
    (hvalid : PrivNDArray.MetadataValid v) :
    v.value = .int64 v.value.toInt64 := by
  have hdtc := PrivNDArray.value_dtype_eq_domain_dtype hvalid
  have hDom : v.domain.signedRecordL2Bound? = some (p.C + 1) :=
    (sumRowsAggL2Params?_some h).2.1
  have hdt_dom : v.domain.dtype = .int64 :=
    NDArrayDomain.dtype_eq_int64_of_signedRecordL2Bound?_some hDom
  have hdt : v.value.dtype = .int64 := by rw [hdtc, hdt_dom]
  exact RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt

/-- L2 mirror of `sumRowsAggResult_output_cell_natAbs_le`. Same
    `p.N * (p.C + 1)` per-cell
    bound on the column-sum output, but the per-row input bound comes
    from `signedRecordL2Bound?` (L2 norm ≤ p.C+1) which implies
    per-cell |.| ≤ p.C+1 via squared cell ≤ l2NormSq ≤ (p.C+1)². -/
theorem sumRowsAggL2Result_output_cell_natAbs_le
    {v : PrivNDArray} {p : SumRowsAggParams} {raw : RawNDArray Int64}
    (hP : sumRowsAggL2Params? v = some p)
    (hR : raw = v.value.toInt64)
    (hvalid : PrivNDArray.MetadataValid v) :
    ∀ c ∈ (RawNDArray.sumColumnsInt64 raw).data,
        c.toInt.natAbs ≤ p.N * (p.C + 1) := by
  have hps : v.pshape = .record :: p.rest := (sumRowsAggL2Params?_some hP).1
  have hDom : v.domain.signedRecordL2Bound? = some (p.C + 1) :=
    (sumRowsAggL2Params?_some hP).2.1
  have hMaxR : v.maxRecords = some p.N := (sumRowsAggL2Params?_some hP).2.2.1
  have hOverflow : p.N * (p.C + 1) ≤ Int64.maxValue.toInt.natAbs :=
    (sumRowsAggL2Params?_some hP).2.2.2
  have hv0 := sumRowsAggL2Params?_value_eq_int64_toInt64 hP hvalid
  have hv : v.value = .int64 raw := by
    rw [← hR] at hv0
    exact hv0
  have hShv := hvalid.shape
  have hraw_valid : raw.Valid := by
    have hValRaw : v.value.Valid := hShv.1
    rw [hv] at hValRaw; exact hValRaw
  have hSV : shapeValid v.pshape v.value.shape := hShv.2.1
  have hHasOne : hasOneRecordAxis v.pshape := hShv.2.2.1
  rw [hps, hv, RawNDArrayValue.shape_int64] at hSV
  rw [hps] at hHasOne
  cases hRS : raw.shape with
  | nil => rw [hRS] at hSV; exact absurd hSV id
  | cons N₀ inner =>
    rw [hRS] at hSV
    -- Per-cell input bound via DomainValid + L2² fact.
    have hPerCell : ∀ row ∈ raw.splitAxis0,
        ∀ c ∈ row.data, c.toInt.natAbs ≤ p.C + 1 := by
      intro row hrow_in c hc
      have hDomValid : ∀ rec ∈ v.value.recordsAlongBottom v.pshape,
          NDArrayDomain.checkRawRecord v.domain rec := hvalid.domain
      have h_rec_in :
          (RawNDArrayValue.int64 row) ∈ v.value.recordsAlongBottom v.pshape := by
        rw [hv, hps, RawNDArrayValue.recordsAlongBottom_int64,
            RawNDArray.recordsAlongBottom_record_head]
        exact List.mem_map.mpr ⟨row, hrow_in, rfl⟩
      have hCheck := hDomValid _ h_rec_in
      have hL2 : RawNDArray.checkL2SqLe (p.C + 1) row := by
        have hDomCases : ∃ linf? l1?,
            v.domain = .int64 linf? l1? (some (p.C + 1)) := by
          cases hd : v.domain with
          | int64 linf? l1? l2? =>
            rw [hd] at hDom
            unfold NDArrayDomain.signedRecordL2Bound? NDArrayDomain.recordL2Bound? at hDom
            cases l2? with
            | none => simp at hDom
            | some C =>
              simp at hDom; cases hDom; exact ⟨linf?, l1?, rfl⟩
          | float64 _ _ _ _ =>
            rw [hd] at hDom
            simp [NDArrayDomain.signedRecordL2Bound?,
                  NDArrayDomain.recordL2Bound?] at hDom
          | uint64 _ =>
            rw [hd] at hDom
            simp [NDArrayDomain.signedRecordL2Bound?,
                  NDArrayDomain.recordL2Bound?] at hDom
        obtain ⟨linf?, l1?, hdEq⟩ := hDomCases
        rw [hdEq] at hCheck
        exact hCheck.2.2 _ rfl
      -- Per-cell bound from L2²: cell.natAbs ≤ p.C + 1.
      unfold RawNDArray.checkL2SqLe at hL2
      show c.toInt.natAbs ≤ p.C + 1
      have : (row.intView).l2NormSq = (row.map Int64.toInt).l2NormSq := rfl
      rw [← this] at hL2
      exact RawNDArray.cell_natAbs_le_of_l2NormSq_le_sq row (p.C + 1) hL2 c hc
    -- Row count bound via SizeValid.
    have hSizeRaw : raw.splitAxis0.length ≤ p.N := by
      have hSize : PrivNDArray.SizeValid v := hvalid.size
      unfold PrivNDArray.SizeValid at hSize
      rw [hMaxR, hv, hps, RawNDArrayValue.recordsAlongBottom_int64,
          RawNDArray.recordsAlongBottom_record_head] at hSize
      simp only [recordsCappedBy, List.length_map] at hSize
      exact hSize
    have hOverRaw : raw.splitAxis0.length * (p.C + 1) ≤
        Int64.maxValue.toInt.natAbs :=
      Nat.le_trans (Nat.mul_le_mul_right _ hSizeRaw) hOverflow
    intro c hc
    have := RawNDArray.sumColumnsInt64_cell_natAbs_le hRS hraw_valid
              (p.C + 1) hPerCell hOverRaw c hc
    exact Nat.le_trans this (Nat.mul_le_mul_right _ hSizeRaw)

def sumRowsL2NDArrayRuleSound :
    RuleSoundness sumRowsL2NDArrayImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hvalid_cs := ctx.valid
    have hvalid_cs' := ctx.valid'
    have hc := ctx.control.lookup .here
    have hPeq := sumRowsAggL2Params?_eq_of_controlRel hc
    have hEKeq := sumRowsAggL2ErrorKind_eq_of_controlRel hc
    show ResultControlRel .privAggNDArray
                          (sumRowsAggL2Result (env.lookup .here))
                          (sumRowsAggL2Result (env'.lookup .here))
    unfold sumRowsAggL2Result
    cases hP : sumRowsAggL2Params? (env.lookup .here) with
    | none =>
        rw [hPeq] at hP; rw [hP]; simp; exact hEKeq
    | some p =>
        have hP' : sumRowsAggL2Params? (env'.lookup .here) = some p := hPeq ▸ hP
        obtain ⟨raw, hv⟩ := sumRowsAggL2Params?_value_int64 hP
          (PrivNDArray.value_dtype_eq_domain_dtype (hvalid_cs.metadata .here))
        obtain ⟨raw', hv'⟩ := sumRowsAggL2Params?_value_int64 hP'
          (PrivNDArray.value_dtype_eq_domain_dtype (hvalid_cs'.metadata .here))
        rw [hP', hv, hv']
        show PrivAggNDArray.ControlRel _ _
        refine ⟨rfl, ?shape, rfl, ?bound, ?zb⟩
        case shape =>
                  -- Mirror of L1: shape eq via all-fixed tail of pshape.
                  have hv  : (env.lookup .here).value  = .int64 raw  := hv
                  have hv' : (env'.lookup .here).value = .int64 raw' := hv'
                  have hps  : (env.lookup .here).pshape  = .record :: p.rest :=
                    (sumRowsAggL2Params?_some hP).1
                  have hps' : (env'.lookup .here).pshape = .record :: p.rest :=
                    (sumRowsAggL2Params?_some hP').1
                  have hShv  := (hvalid_cs.metadata  .here).shape
                  have hShv' := (hvalid_cs'.metadata .here).shape
                  have hSV  : shapeValid (env.lookup .here).pshape  (env.lookup .here).value.shape  := hShv.2.1
                  have hSV' : shapeValid (env'.lookup .here).pshape (env'.lookup .here).value.shape := hShv'.2.1
                  have hHasOne : hasOneRecordAxis (env.lookup .here).pshape := hShv.2.2.1
                  rw [hps, hv, RawNDArrayValue.shape_int64] at hSV
                  rw [hps] at hHasOne
                  rw [hps', hv', RawNDArrayValue.shape_int64] at hSV'
                  cases hRS : raw.shape with
                  | nil => rw [hRS] at hSV; exact absurd hSV id
                  | cons N₀ inner =>
                    cases hRS' : raw'.shape with
                    | nil => rw [hRS'] at hSV'; exact absurd hSV' id
                    | cons N₀' inner' =>
                      rw [hRS] at hSV
                      rw [hRS'] at hSV'
                      exact shapeValid_all_fixed_eq p.rest hHasOne hSV hSV'
        case bound =>
                  show ([AggBound.mk none none none (some (.nat ((env.lookup .here).bound * (p.C + 1))))] : List AggBound) =
                       [AggBound.mk none none none (some (.nat ((env'.lookup .here).bound * (p.C + 1))))]
                  rw [hc.2.2.2.1]
        case zb =>
                  -- IsZeroBound: bound.head = AggBound.uniform 0 ⇒ all four some 0;
                  -- l0 = none ≠ some 0, vacuous.
                  intro hzb
                  simp [PrivAggNDArray.IsZeroBound, PrivAggNDArray.isZeroBoundBool] at hzb
    )
  metadata_sound := by
    intro env w c c' hvalid happly
    simp only [sumRowsL2NDArrayImpl, Prod.mk.injEq] at happly
    obtain ⟨hres, _⟩ := happly
    obtain ⟨p, raw, hP, hR, hw⟩ := sumRowsAggL2Result_ok_inv hres
    have hv0 := sumRowsAggL2Params?_value_eq_int64_toInt64 hP
      (hvalid.metadata .here)
    have hv : (env.lookup .here).value = .int64 raw := by
      rw [← hR] at hv0
      exact hv0
    have hShv := (hvalid.metadata .here).shape
    have hraw_valid : raw.Valid := by
      have hValRaw : (env.lookup .here).value.Valid := hShv.1
      rw [hv] at hValRaw
      exact hValRaw
    cases hw
    refine ⟨⟨?val_shape, ?val_valid, ?layout_valid, ?dtype⟩, ?domain, trivial⟩
    case val_shape =>
      change ((env.lookup .here).value.sumColumnsInt64).shape = raw.shape.tail
      rw [hv]
      simp only [RawNDArrayValue.sumColumnsInt64, RawNDArrayValue.shape_int64]
      exact RawNDArray.sumColumnsInt64_shape_eq_tail raw
    case val_valid =>
      change ((env.lookup .here).value.sumColumnsInt64).Valid
      rw [hv]
      show (RawNDArrayValue.int64 (RawNDArray.sumColumnsInt64 raw)).Valid
      exact RawNDArray.sumColumnsInt64_valid hraw_valid
    case domain =>
      show PrivAggNDArray.DomainValid _
      simp only [PrivAggNDArray.DomainValid]
      refine ⟨?linf, ?_, ?_⟩
      · intro B hB
        injection hB with hBeq
        rw [← hBeq]
        unfold RawNDArray.checkLinfLe
        rw [← hR]
        exact sumRowsAggL2Result_output_cell_natAbs_le
          (v := env.lookup .here) (p := p) (raw := raw)
          hP hR (hvalid.metadata .here)
      · intro _ hC; cases hC
      · intro _ hC; cases hC
    case layout_valid =>
      exact ⟨rfl, rfl⟩
    case dtype =>
      rfl
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    have hctrlH := hinv.control.lookup .here
    simp only [sumRowsL2NDArrayImpl, Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := happly₁
    obtain ⟨hres₂, _⟩ := happly₂
    obtain ⟨p, raw, hP, hR, hw⟩ := sumRowsAggL2Result_ok_inv hres₁
    obtain ⟨p', raw', hP', hR', hw'⟩ := sumRowsAggL2Result_ok_inv hres₂
    have hPeq : sumRowsAggL2Params? (env.lookup .here) = sumRowsAggL2Params? (env'.lookup .here) :=
      sumRowsAggL2Params?_eq_of_controlRel hctrlH
    rw [hP, hP'] at hPeq
    have hpp : p = p' := Option.some.inj hPeq
    subst hpp
    have hv0 := sumRowsAggL2Params?_value_eq_int64_toInt64 hP
      (hvalid.metadata .here)
    have hv0' := sumRowsAggL2Params?_value_eq_int64_toInt64 hP'
      (hvalid'.metadata .here)
    have hv  : (env.lookup .here).value  = .int64 raw  := by
      rw [← hR] at hv0
      exact hv0
    have hv' : (env'.lookup .here).value = .int64 raw' := by
      rw [← hR'] at hv0'
      exact hv0'
    have hps  : (env.lookup .here).pshape  = .record :: p.rest := (sumRowsAggL2Params?_some hP).1
    have hps' : (env'.lookup .here).pshape = .record :: p.rest := (sumRowsAggL2Params?_some hP').1
    have hDom  : (env.lookup .here).domain.signedRecordL2Bound?  = some (p.C + 1) :=
      (sumRowsAggL2Params?_some hP).2.1
    have hMaxR : (env.lookup .here).maxRecords = some p.N := (sumRowsAggL2Params?_some hP).2.2.1
    have hOverflow : p.N * (p.C + 1) ≤ Int64.maxValue.toInt.natAbs :=
      (sumRowsAggL2Params?_some hP).2.2.2
    cases hw; cases hw'
    rw [hv, hv']
    refine ⟨hctrl_out.1, hctrl_out.2.1, hctrl_out.2.2.1, hctrl_out.2.2.2.1, ?_⟩
    -- Extract `raw.shape = N₀ :: inner` via shapeValid on `.record :: p.rest`.
    have hShv := (hvalid.metadata .here).shape
    have hShv' := (hvalid'.metadata .here).shape
    have hraw_valid : raw.Valid := by have := hShv.1; rw [hv] at this; exact this
    have hraw'_valid : raw'.Valid := by have := hShv'.1; rw [hv'] at this; exact this
    have hSV  : shapeValid (env.lookup .here).pshape  (env.lookup .here).value.shape  := hShv.2.1
    have hSV' : shapeValid (env'.lookup .here).pshape (env'.lookup .here).value.shape := hShv'.2.1
    have hHasOne : hasOneRecordAxis (env.lookup .here).pshape := hShv.2.2.1
    rw [hps, hv, RawNDArrayValue.shape_int64] at hSV
    rw [hps] at hHasOne
    rw [hps', hv', RawNDArrayValue.shape_int64] at hSV'
    cases hRS : raw.shape with
    | nil => rw [hRS] at hSV; exact absurd hSV id
    | cons N₀ inner =>
      cases hRS' : raw'.shape with
      | nil => rw [hRS'] at hSV'; exact absurd hSV' id
      | cons N₀' inner' =>
        rw [hRS] at hSV
        rw [hRS'] at hSV'
        have h_inner_eq : inner = inner' :=
          shapeValid_all_fixed_eq p.rest hHasOne hSV hSV'
        -- L2 domain ⇒ per-record L2² bound: (row.intView).l2NormSq ≤ (p.C+1)²
        have h_perRow_l2 : ∀ row ∈ raw.splitAxis0,
            (RawNDArray.intView row).l2NormSq ≤ (p.C + 1) * (p.C + 1) := by
          intros row hrow_in
          have hDomValid : ∀ rec ∈ (env.lookup .here).value.recordsAlongBottom (env.lookup .here).pshape,
              NDArrayDomain.checkRawRecord (env.lookup .here).domain rec :=
            (hvalid.metadata .here).domain
          have h_rec_in :
              (RawNDArrayValue.int64 row) ∈ (env.lookup .here).value.recordsAlongBottom (env.lookup .here).pshape := by
            rw [hv, hps, RawNDArrayValue.recordsAlongBottom_int64,
                RawNDArray.recordsAlongBottom_record_head]
            exact List.mem_map.mpr ⟨row, hrow_in, rfl⟩
          have hCheck := hDomValid _ h_rec_in
          have hDomCases : ∃ linf? l1?, (env.lookup .here).domain = .int64 linf? l1? (some (p.C + 1)) := by
            cases hd : (env.lookup .here).domain with
            | int64 linf? l1? l2? =>
              rw [hd] at hDom
              unfold NDArrayDomain.signedRecordL2Bound? NDArrayDomain.recordL2Bound? at hDom
              cases l2? with
              | none => simp at hDom
              | some C =>
                simp at hDom
                cases hDom
                exact ⟨linf?, l1?, rfl⟩
            | float64 _ _ _ _ => rw [hd] at hDom; simp [NDArrayDomain.signedRecordL2Bound?, NDArrayDomain.recordL2Bound?] at hDom
            | uint64 _ => rw [hd] at hDom; simp [NDArrayDomain.signedRecordL2Bound?, NDArrayDomain.recordL2Bound?] at hDom
          obtain ⟨linf?, l1?, hdEq⟩ := hDomCases
          rw [hdEq] at hCheck
          -- hCheck.2.2 gives checkL2SqLe (p.C+1) row
          have hL2 : RawNDArray.checkL2SqLe (p.C + 1) row := hCheck.2.2 _ rfl
          unfold RawNDArray.checkL2SqLe at hL2
          exact hL2
        -- Per-cell bound from per-row L2: |cell|² ≤ l2NormSq ≤ (p.C+1)² so |cell| ≤ p.C+1.
        have hPerCell : ∀ row ∈ raw.splitAxis0, ∀ c ∈ row.data, c.toInt.natAbs ≤ p.C + 1 := by
          intros row hrow_in c hc
          have h_l2 := h_perRow_l2 row hrow_in
          -- c.toInt.natAbs² ≤ l2NormSq ≤ (p.C+1)² ⇒ c.toInt.natAbs ≤ p.C+1.
          have h_cell_sq : c.toInt.natAbs * c.toInt.natAbs ≤ (RawNDArray.intView row).l2NormSq := by
            rw [RawNDArray.l2NormSq_eq_sum]
            apply nat_single_le_sum
            refine List.mem_map.mpr ⟨c.toInt, ?_, rfl⟩
            refine List.mem_map.mpr ⟨c, hc, rfl⟩
          have h_cell_sq_C : c.toInt.natAbs * c.toInt.natAbs ≤ (p.C + 1) * (p.C + 1) :=
            Nat.le_trans h_cell_sq h_l2
          exact Nat.le_of_mul_le_mul_left (by nlinarith [h_cell_sq_C]) (by omega : 0 < p.C + 1) |>.trans (le_refl _)
        -- Same for raw'.
        have h_perRow_l2' : ∀ row ∈ raw'.splitAxis0,
            (RawNDArray.intView row).l2NormSq ≤ (p.C + 1) * (p.C + 1) := by
          intros row hrow_in
          have hDomValid' : ∀ rec ∈ (env'.lookup .here).value.recordsAlongBottom (env'.lookup .here).pshape,
              NDArrayDomain.checkRawRecord (env'.lookup .here).domain rec :=
            (hvalid'.metadata .here).domain
          have h_rec_in :
              (RawNDArrayValue.int64 row) ∈ (env'.lookup .here).value.recordsAlongBottom (env'.lookup .here).pshape := by
            rw [hv', hps', RawNDArrayValue.recordsAlongBottom_int64,
                RawNDArray.recordsAlongBottom_record_head]
            exact List.mem_map.mpr ⟨row, hrow_in, rfl⟩
          have hCheck := hDomValid' _ h_rec_in
          have hDom' : (env'.lookup .here).domain.signedRecordL2Bound? = some (p.C + 1) := by
            rw [← hctrlH.2.2.1]; exact hDom
          have hDomCases : ∃ linf? l1?, (env'.lookup .here).domain = .int64 linf? l1? (some (p.C + 1)) := by
            cases hd : (env'.lookup .here).domain with
            | int64 linf? l1? l2? =>
              rw [hd] at hDom'
              unfold NDArrayDomain.signedRecordL2Bound? NDArrayDomain.recordL2Bound? at hDom'
              cases l2? with
              | none => simp at hDom'
              | some C => simp at hDom'; cases hDom'; exact ⟨linf?, l1?, rfl⟩
            | float64 _ _ _ _ => rw [hd] at hDom'; simp [NDArrayDomain.signedRecordL2Bound?, NDArrayDomain.recordL2Bound?] at hDom'
            | uint64 _ => rw [hd] at hDom'; simp [NDArrayDomain.signedRecordL2Bound?, NDArrayDomain.recordL2Bound?] at hDom'
          obtain ⟨linf?, l1?, hdEq⟩ := hDomCases
          rw [hdEq] at hCheck
          have hL2 : RawNDArray.checkL2SqLe (p.C + 1) row := hCheck.2.2 _ rfl
          unfold RawNDArray.checkL2SqLe at hL2
          exact hL2
        have hPerCell' : ∀ row ∈ raw'.splitAxis0, ∀ c ∈ row.data, c.toInt.natAbs ≤ p.C + 1 := by
          intros row hrow_in c hc
          have h_l2 := h_perRow_l2' row hrow_in
          have h_cell_sq : c.toInt.natAbs * c.toInt.natAbs ≤ (RawNDArray.intView row).l2NormSq := by
            rw [RawNDArray.l2NormSq_eq_sum]
            apply nat_single_le_sum
            refine List.mem_map.mpr ⟨c.toInt, ?_, rfl⟩
            refine List.mem_map.mpr ⟨c, hc, rfl⟩
          have h_cell_sq_C : c.toInt.natAbs * c.toInt.natAbs ≤ (p.C + 1) * (p.C + 1) :=
            Nat.le_trans h_cell_sq h_l2
          exact Nat.le_of_mul_le_mul_left (by nlinarith [h_cell_sq_C]) (by omega : 0 < p.C + 1) |>.trans (le_refl _)
        -- Overflow guard.
        have hSizeRaw : raw.splitAxis0.length ≤ p.N := by
          have hSize : PrivNDArray.SizeValid (env.lookup .here) := (hvalid.metadata .here).size
          unfold PrivNDArray.SizeValid at hSize
          rw [hMaxR, hv, hps, RawNDArrayValue.recordsAlongBottom_int64,
              RawNDArray.recordsAlongBottom_record_head] at hSize
          simp only [recordsCappedBy, List.length_map] at hSize
          exact hSize
        have hSizeRaw' : raw'.splitAxis0.length ≤ p.N := by
          have hSize : PrivNDArray.SizeValid (env'.lookup .here) := (hvalid'.metadata .here).size
          have hMaxR' : (env'.lookup .here).maxRecords = some p.N := by
            rw [← hctrlH.2.2.2.2.1]; exact hMaxR
          unfold PrivNDArray.SizeValid at hSize
          rw [hMaxR', hv', hps', RawNDArrayValue.recordsAlongBottom_int64,
              RawNDArray.recordsAlongBottom_record_head] at hSize
          simp only [recordsCappedBy, List.length_map] at hSize
          exact hSize
        have hOverRaw : raw.splitAxis0.length * (p.C + 1) ≤ Int64.maxValue.toInt.natAbs :=
          Nat.le_trans (Nat.mul_le_mul_right _ hSizeRaw) hOverflow
        have hOverRaw' : raw'.splitAxis0.length * (p.C + 1) ≤ Int64.maxValue.toInt.natAbs :=
          Nat.le_trans (Nat.mul_le_mul_right _ hSizeRaw') hOverflow
        -- Bridge both sumColumnsInt64 outputs.
        have hBridge :=
          RawNDArray.sumColumnsInt64_intView_data_eq hRS hraw_valid (p.C + 1) hPerCell hOverRaw
        have hBridge' :=
          RawNDArray.sumColumnsInt64_intView_data_eq hRS' hraw'_valid (p.C + 1) hPerCell' hOverRaw'
        -- Extract input lcsDist bound.
        obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
        have hrec := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
          (env.lookup .here) (by rw [hv]; rfl)
        have hrec' := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
          (env'.lookup .here) (by rw [hv']; rfl)
        rw [hv, hps, RawNDArrayValue.recordsAlongBottom_int64,
          RawNDArray.recordsAlongBottom_record_head] at hrec
        rw [hv', hps', RawNDArrayValue.recordsAlongBottom_int64,
          RawNDArray.recordsAlongBottom_record_head] at hrec'
        rw [hrec, hrec'] at hdist
        have hLcsRaw : lcsDist raw.splitAxis0 raw'.splitAxis0 ≤ (env.lookup .here).bound := by
          have h_map := lcsDist_map_le RawNDArrayValue.toInt64
            (raw.splitAxis0.map RawNDArrayValue.int64)
            (raw'.splitAxis0.map RawNDArrayValue.int64)
          simp only [List.map_map] at h_map
          have hid : (RawNDArrayValue.toInt64 ∘ RawNDArrayValue.int64) = id := by
            funext x; rfl
          rw [hid, List.map_id, List.map_id] at h_map
          exact Nat.le_trans h_map hdist
        -- L2 conjunction (L1 arm is trivial; L2 arm is the substantive bound).
        refine ⟨?l1arm, ?l2arm⟩
        case l1arm => trivial
        case l2arm =>
          -- Goal: l2SqInt64List_dist (sumColumnsInt64 raw).data (sumColumnsInt64 raw').data
          --   ≤ ((env.lookup .here).bound * (p.C + 1)) * ((env.lookup .here).bound * (p.C + 1))
          show Metric.l2SqInt64List_dist (RawNDArray.sumColumnsInt64 raw).data
                                          (RawNDArray.sumColumnsInt64 raw').data
             ≤ ((env.lookup .here).bound * (p.C + 1)) * ((env.lookup .here).bound * (p.C + 1))
          unfold Metric.l2SqInt64List_dist
          rw [hBridge]
          rw [show (RawNDArray.sumColumnsInt64 raw').data.map Int64.toInt =
                   (RawNDArray.sumList (raw'.splitAxis0.map RawNDArray.intView) inner).data from by
                rw [hBridge', h_inner_eq]]
          -- Apply sumList_l2Sq_dist_le_lcsDist with classical wrapper for ∀ z guards
          classical
          let f : RawNDArray Int64 → RawNDArray Int := fun z =>
            if z ∈ raw.splitAxis0 ∨ z ∈ raw'.splitAxis0 then z.intView
            else ⟨inner, List.replicate inner.natProd 0⟩
          have hShapeF : ∀ z, (f z).data.length = inner.natProd := by
            intro z
            show (if z ∈ raw.splitAxis0 ∨ z ∈ raw'.splitAxis0 then z.intView
                  else (⟨inner, List.replicate inner.natProd 0⟩ : RawNDArray Int)).data.length = inner.natProd
            split
            · rename_i hmem
              rcases hmem with h | h
              · rw [RawNDArray.intView_data_length]
                exact RawNDArray.splitAxis0_row_data_length hRS hraw_valid z h
              · rw [RawNDArray.intView_data_length, h_inner_eq]
                exact RawNDArray.splitAxis0_row_data_length hRS' hraw'_valid z h
            · exact List.length_replicate
          have hCF : ∀ z, (f z).l2NormSq ≤ (p.C + 1) * (p.C + 1) := by
            intro z
            show (if z ∈ raw.splitAxis0 ∨ z ∈ raw'.splitAxis0 then z.intView
                  else (⟨inner, List.replicate inner.natProd 0⟩ : RawNDArray Int)).l2NormSq ≤ _
            split
            · rename_i hmem
              rcases hmem with h | h
              · exact h_perRow_l2 z h
              · -- For raw' element, l2NormSq same bound (∀ row in raw'.splitAxis0)
                exact h_perRow_l2' z h
            · -- replicate-0 has l2NormSq = 0
              show RawNDArray.l2NormSq ⟨inner, List.replicate inner.natProd 0⟩ ≤ (p.C + 1) * (p.C + 1)
              have h_zero : RawNDArray.l2NormSq ⟨inner, List.replicate inner.natProd 0⟩ = 0 := by
                show (List.replicate inner.natProd (0 : Int)).foldl
                        (fun acc v => acc + v.natAbs * v.natAbs) 0 = 0
                induction inner.natProd with
                | zero => simp
                | succ k ih =>
                  simp only [List.replicate_succ, List.foldl_cons]
                  exact ih
              rw [h_zero]; exact Nat.zero_le _
          have hSumDist :=
            RawNDArray.sumList_l2Sq_dist_le_lcsDist inner f hShapeF (p.C + 1) hCF
              raw.splitAxis0 raw'.splitAxis0
          have hMapR : raw.splitAxis0.map f = raw.splitAxis0.map RawNDArray.intView := by
            apply List.map_congr_left
            intro z hz
            show (if z ∈ raw.splitAxis0 ∨ z ∈ raw'.splitAxis0 then z.intView
                  else (⟨inner, List.replicate inner.natProd 0⟩ : RawNDArray Int)) = z.intView
            rw [if_pos (Or.inl hz)]
          have hMapR' : raw'.splitAxis0.map f = raw'.splitAxis0.map RawNDArray.intView := by
            apply List.map_congr_left
            intro z hz
            show (if z ∈ raw.splitAxis0 ∨ z ∈ raw'.splitAxis0 then z.intView
                  else (⟨inner, List.replicate inner.natProd 0⟩ : RawNDArray Int)) = z.intView
            rw [if_pos (Or.inr hz)]
          rw [hMapR, hMapR'] at hSumDist
          -- hSumDist: ListIntSqL2.dist (sumList (raw.splitAxis0.map intView) inner).data
          --                            (sumList (raw'.splitAxis0.map intView) inner).data
          --            ≤ (lcsDist raw.splitAxis0 raw'.splitAxis0 * (p.C + 1)) ^ 2 form
          -- Combine with hLcsRaw to bound by (env.bound * (p.C + 1))^2.
          have h_lcs_mul :
              lcsDist raw.splitAxis0 raw'.splitAxis0 * (p.C + 1)
                ≤ (env.lookup .here).bound * (p.C + 1) :=
            Nat.mul_le_mul_right _ hLcsRaw
          have h_lcs_sq :
              (lcsDist raw.splitAxis0 raw'.splitAxis0 * (p.C + 1)) *
              (lcsDist raw.splitAxis0 raw'.splitAxis0 * (p.C + 1))
                ≤ ((env.lookup .here).bound * (p.C + 1)) *
                  ((env.lookup .here).bound * (p.C + 1)) :=
            Nat.mul_le_mul h_lcs_mul h_lcs_mul
          exact Nat.le_trans hSumDist h_lcs_sq
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)


end PrivJail
