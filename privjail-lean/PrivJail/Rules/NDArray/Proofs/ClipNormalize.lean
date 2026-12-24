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

import PrivJail.Rules.NDArray.Impls.ClipNormalize
import PrivJail.Rules.NDArray.Proofs.Cellwise

noncomputable section

namespace PrivJail

/-! NDArray integer row clipping and lattice normalization proofs. -/

/-- Records-bridge for the executable floor+slack L1 row clip. The raw
    implementation is vectorized, so it is not definitionally a
    `mapRows`; this bridge exposes the record-level map shape used by
    rule `bound_sound` and `align_sound`. -/
theorem recordsAlongBottom_l1ClipRowsInt64FloorSlack_recordHead
    (C : Nat) (raw : RawNDArray Int64) (rest : PrivShape)
    {n : Nat} {inner : List Nat}
    (hshape : raw.shape = n :: inner)
    (hvalid : raw.Valid) :
    (RawNDArrayValue.int64 (raw.l1ClipRowsInt64FloorSlack C)).recordsAlongBottom
        (.record :: rest) =
      ((RawNDArrayValue.int64 raw).recordsAlongBottom (.record :: rest)).map
        (liftMapRowsInt64 (RawNDArray.l1ClipInt64FloorSlack C inner.natProd)) := by
  rw [RawNDArrayValue.recordsAlongBottom_int64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArrayValue.recordsAlongBottom_int64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.l1ClipRowsInt64FloorSlack_splitAxis0_eq_map
        C raw hshape hvalid,
      List.map_map, List.map_map]
  rfl

/-- Records bridge for the L1 scale-to-radius stage. The vectorized runtime
    composition is exposed as one deterministic map over axis-0 records. -/
theorem recordsAlongBottom_l1ScaleRowsToRadiusInt64_recordHead
    (C : Nat) (raw : RawNDArray Int64) (rest : PrivShape)
    {n : Nat} {inner : List Nat}
    (hshape : raw.shape = n :: inner)
    (hvalid : raw.Valid) :
    (RawNDArrayValue.int64 (raw.l1ScaleRowsToRadiusInt64 C)).recordsAlongBottom
        (.record :: rest) =
      ((RawNDArrayValue.int64 raw).recordsAlongBottom (.record :: rest)).map
        (liftMapRowsInt64 (RawNDArray.l1ScaleToRadiusInt64NativeDenom C)) := by
  rw [RawNDArrayValue.recordsAlongBottom_int64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArrayValue.recordsAlongBottom_int64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.l1ScaleRowsToRadiusInt64_splitAxis0_eq_map_native
        C raw hshape hvalid,
      List.map_map, List.map_map]
  rfl

/-- Records-bridge for the executable floor+slack L2 row clip. The raw
    implementation is vectorized, so it is not definitionally a
    `mapRows`; this bridge exposes the same record-level map shape used
    by rule `bound_sound` and `align_sound`. -/
theorem recordsAlongBottom_l2ClipRowsInt64FloorSlack_recordHead
    (C : Nat) (raw : RawNDArray Int64) (rest : PrivShape)
    {n : Nat} {inner : List Nat}
    (hshape : raw.shape = n :: inner)
    (hvalid : raw.Valid)
    (hsqBound : ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 raw).data,
      0 ≤ m ∧ m.toNat ≤ 9223372036854775807) :
    (RawNDArrayValue.int64 (raw.l2ClipRowsInt64FloorSlack C)).recordsAlongBottom
        (.record :: rest) =
      ((RawNDArrayValue.int64 raw).recordsAlongBottom (.record :: rest)).map
        (liftMapRowsInt64 (RawNDArray.l2ClipInt64FloorSlack C inner.natProd)) := by
  rw [RawNDArrayValue.recordsAlongBottom_int64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArrayValue.recordsAlongBottom_int64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.l2ClipRowsInt64FloorSlack_splitAxis0_eq_map
        C raw hshape hvalid hsqBound,
      List.map_map, List.map_map]
  rfl

theorem normClipNativeParams?_eq_of_controlRel {v v' : PrivNDArray}
    (hc : ControlRel .privNDArray v v') :
    normClipNativeParams? v = normClipNativeParams? v' := by
  unfold normClipNativeParams?
  rw [hc.1, hc.2.2.1]

theorem normClipNativeParams?_some {v : PrivNDArray} {p : NormClipNativeParams}
    (h : normClipNativeParams? v = some p) :
    v.pshape = [.record, .fixed p.D] := by
  cases hps : v.pshape with
  | nil => simp [normClipNativeParams?, hps] at h
  | cons d rest =>
      cases d with
      | fixed _ => simp [normClipNativeParams?, hps] at h
      | record =>
          cases rest with
          | nil => simp [normClipNativeParams?, hps] at h
          | cons d2 rest2 =>
              cases d2 with
              | record => simp [normClipNativeParams?, hps] at h
              | fixed D =>
                  cases rest2 with
                  | cons _ _ => simp [normClipNativeParams?, hps] at h
                  | nil =>
                      cases hdom : v.domain with
                      | float64 fin linf l1 l2 =>
                          simp [normClipNativeParams?, hps, hdom] at h
                      | uint64 _ =>
                          simp [normClipNativeParams?, hps, hdom] at h
                      | int64 linf l1 l2 =>
                          cases linf with
                          | none => simp [normClipNativeParams?, hps, hdom] at h
                          | some B =>
                              simp [normClipNativeParams?, hps, hdom] at h
                              cases h
                              rfl

/-- Parallel domain-form extractor for `normClipNativeParams?`: when
    `normClipNativeParams? v = some p`, the domain matches
    `.int64 (some p.B) _ _`. Used by the L1/L2 ClipRows rules to derive
    per-cell `linf ≤ p.B` for the records-along-bottom of the input. -/
theorem normClipNativeParams?_some_domain {v : PrivNDArray} {p : NormClipNativeParams}
    (h : normClipNativeParams? v = some p) :
    ∃ l1 l2, v.domain = .int64 (some p.B) l1 l2 := by
  cases hps : v.pshape with
  | nil => simp [normClipNativeParams?, hps] at h
  | cons d rest =>
      cases d with
      | fixed _ => simp [normClipNativeParams?, hps] at h
      | record =>
          cases rest with
          | nil => simp [normClipNativeParams?, hps] at h
          | cons d2 rest2 =>
              cases d2 with
              | record => simp [normClipNativeParams?, hps] at h
              | fixed D =>
                  cases rest2 with
                  | cons _ _ => simp [normClipNativeParams?, hps] at h
                  | nil =>
                      cases hdom : v.domain with
                      | float64 fin linf l1 l2 =>
                          simp [normClipNativeParams?, hps, hdom] at h
                      | uint64 _ =>
                          simp [normClipNativeParams?, hps, hdom] at h
                      | int64 linf l1 l2 =>
                          cases linf with
                          | none => simp [normClipNativeParams?, hps, hdom] at h
                          | some B =>
                              simp [normClipNativeParams?, hps, hdom] at h
                              cases h
                              -- `cases hdom :` substituted v.domain in the
                              -- goal to `.int64 (some B) l1 l2`; `cases h`
                              -- substituted p to ⟨B, D⟩, so p.B reduces to B.
                              -- The target equation is reflexive.
                              exact ⟨l1, l2, rfl⟩

/-- A successful native row-clip parameter extraction forces the runtime
    value to be int64 once the usual NDArray dtype coherence metadata is
    available. This keeps the executable result path on a named
    value-level raw kernel instead of extracting through `asInt64?`. -/
theorem normClipNativeParams?_value_int64 {v : PrivNDArray} {p : NormClipNativeParams}
    (h : normClipNativeParams? v = some p)
    (hdtc : v.value.dtype = v.domain.dtype) :
    v.value = .int64 v.value.toInt64 := by
  obtain ⟨l1, l2, hdom⟩ := normClipNativeParams?_some_domain h
  have hdt : v.value.dtype = .int64 := by
    rw [hdtc, hdom]
    rfl
  exact RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt

/-- Materialized output of `l1ClipRowsResult` on the success branch. -/
@[reducible] def l1ClipRowsOutput (v : PrivNDArray) (C : Nat) :
    PrivNDArray :=
  { storage := .plain (v.value.l1ClipRowsInt64 C)
    pshape := v.pshape
    align := v.align
    bound := v.bound
    domain := .int64 (some C) (some C) none
    maxRecords := v.maxRecords }

structure L1ClipRowsOk (v : PrivNDArray) (C : Nat) (out : PrivNDArray) : Type where
  p : NormClipNativeParams
  hC : C ≤ Int64.maxValue.toInt.natAbs
  hP : normClipNativeParams? v = some p
  hguard : p.D * p.B ≤ Int64.maxValue.toInt.natAbs ∧
           p.B * C ≤ Int64.maxValue.toInt.natAbs
  hOut : out = l1ClipRowsOutput v C

def l1ClipRowsResult_ok_inv {v : PrivNDArray} {C : Nat} {out : PrivNDArray}
    (h : l1ClipRowsResult v C = .ok out) : L1ClipRowsOk v C out := by
  unfold l1ClipRowsResult at h
  by_cases hC : C ≤ Int64.maxValue.toInt.natAbs
  · simp only [dif_pos hC] at h
    cases hP : normClipNativeParams? v with
    | none => rw [hP] at h; cases h
    | some p =>
        rw [hP] at h
        dsimp only at h
        by_cases hg : p.D * p.B ≤ Int64.maxValue.toInt.natAbs ∧
            p.B * C ≤ Int64.maxValue.toInt.natAbs
        · simp only [dif_pos hg] at h
          cases h
          exact ⟨p, hC, hP, hg, rfl⟩
        · simp only [dif_neg hg] at h; cases h
  · simp only [dif_neg hC] at h; cases h

def clipL1RowsInt64NDArrayRuleSound :
    RuleSoundness clipL1RowsInt64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    simp only [clipL1RowsInt64NDArrayImpl]
    split <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env c
    simp only [clipL1RowsInt64NDArrayImpl]
    split <;> rfl) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    have hc := hctrl_cs.lookup .here
    have hpub_int : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    have hpub : ((env.lookup (.there .here) : ℤ)).toNat
              = ((env'.lookup (.there .here) : ℤ)).toNat := by rw [hpub_int]
    have hPeq := normClipNativeParams?_eq_of_controlRel hc
    show ResultControlRel .privNDArray
            (clipL1RowsInt64NDArrayImpl env c).1 (clipL1RowsInt64NDArrayImpl env' c).1
    unfold clipL1RowsInt64NDArrayImpl
    -- Both runs share the same public `C_int`, so the sign guard takes
    -- the same branch on each side.
    by_cases hguard : (0 : ℤ) ≤ env.lookup (.there .here)
    · have hguard' : (0 : ℤ) ≤ env'.lookup (.there .here) := hpub_int ▸ hguard
      simp only [if_pos hguard, if_pos hguard']
      unfold l1ClipRowsResult
      rw [← hpub]
      by_cases hC : ((env.lookup (.there .here) : ℤ)).toNat
                      ≤ Int64.maxValue.toInt.natAbs
      · simp only [dif_pos hC]
        cases hP : normClipNativeParams? (env.lookup .here) with
        | none =>
            have hP' : normClipNativeParams? (env'.lookup .here) = none := hPeq ▸ hP
            rw [hP']
            exact (rfl : PrivJailError.domainUnbounded = PrivJailError.domainUnbounded)
        | some p =>
            have hP' : normClipNativeParams? (env'.lookup .here) = some p := hPeq ▸ hP
            rw [hP']
            dsimp only
            split_ifs with hg
            · exact ⟨hc.1, hc.2.1, rfl, hc.2.2.2.1, hc.2.2.2.2.1, trivial⟩
            · exact (rfl : PrivJailError.valueError = PrivJailError.valueError)
      · simp only [dif_neg hC]
        exact (rfl : PrivJailError.valueError = PrivJailError.valueError)
    · have hguard' : ¬ (0 : ℤ) ≤ env'.lookup (.there .here) :=
        fun h => hguard (hpub_int ▸ h)
      simp only [if_neg hguard, if_neg hguard']
      rfl
    )
  metadata_sound := by
    intro env w c c' envVal happly
    -- Discharge the negative-`C_int` branch first, then continue with
    -- the Nat body using `C := C_int.toNat`.
    simp only [clipL1RowsInt64NDArrayImpl] at happly
    split at happly
    rotate_left
    · exact absurd happly (by simp)
    -- Guard passes; from here `happly : (l1ClipRowsResult arr C, c) = (.ok w, c')`
    -- with `C = (env.lookup (.there .here) : ℤ).toNat`.
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- shape
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, _hC, hP, _hg, hw⟩ := l1ClipRowsResult_ok_inv hres
      let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
      have hv := normClipNativeParams?_value_int64 hP hdtc
      rw [hv] at hvalid hsh
      subst hw
      unfold l1ClipRowsOutput
      refine ⟨?_, ?_, hone, ?_⟩
      · rw [hv]
        exact RawNDArray.l1ClipRowsInt64FloorSlack_valid hvalid
      · rw [hv]
        rw [RawNDArrayValue.l1ClipRowsInt64_shape_of_dtype]
        · exact hsh
        · rfl
      · rw [RawNDArrayValue.l1ClipRowsInt64_dtype]
        rfl
    · -- domain: proven linf (= C) and l1 (= C) facts
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      have hDV := (envVal.metadata (ty := .privNDArray) .here).domain
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, hC, hP, hg, hw⟩ := l1ClipRowsResult_ok_inv hres
      let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
      have hv := normClipNativeParams?_value_int64 hP hdtc
      have hps : (env.lookup .here).pshape = [.record, .fixed p.D] :=
        normClipNativeParams?_some hP
      have hDomEq := normClipNativeParams?_some_domain hP
      rw [hv] at hvalid hsh
      rw [hps] at hsh hone
      -- hDV depends on (env.lookup .here).value and .pshape; unfold
      -- through DomainValid so the rewrites can find the targets.
      change ∀ rec ∈ (env.lookup .here).value.recordsAlongBottom
            (env.lookup .here).pshape,
          NDArrayDomain.checkRawRecord (env.lookup .here).domain rec at hDV
      rw [hv, hps] at hDV
      obtain ⟨n, hrawShape⟩ := shapeValid_record_fixed_inv hsh
      subst hw
      unfold l1ClipRowsOutput
      intro rec hrec
      let C : Nat := ((env.lookup (.there .here) : ℤ)).toNat
      show NDArrayDomain.checkRawRecord (.int64 (some C) (some C) none) rec
      rw [hv] at hrec
      simp only [RawNDArrayValue.l1ClipRowsInt64] at hrec
      rw [hps,
          recordsAlongBottom_l1ClipRowsInt64FloorSlack_recordHead
            C raw [.fixed p.D] hrawShape (by simpa using hvalid),
          RawNDArrayValue.recordsAlongBottom_int64,
          RawNDArray.recordsAlongBottom_record_head, List.map_map] at hrec
      obtain ⟨rec', hrec'mem, hrec'eq⟩ := List.mem_map.mp hrec
      subst hrec'eq
      -- Derive per-cell linf bound on `rec'` from input DomainValid.
      have hMemEnv : (RawNDArrayValue.int64 rec') ∈
          (RawNDArrayValue.int64 raw).recordsAlongBottom [.record, .fixed p.D] := by
        rw [RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
              (κ := .int64) (raw := raw) rfl rfl]
        exact List.mem_map.mpr ⟨rec', hrec'mem, rfl⟩
      have hCheckRec : NDArrayDomain.checkRawRecord (env.lookup .here).domain
          (RawNDArrayValue.int64 rec') := hDV _ hMemEnv
      obtain ⟨l1opt, l2opt, hDom⟩ := hDomEq
      rw [hDom] at hCheckRec
      simp only [NDArrayDomain.checkRawRecord] at hCheckRec
      have hLinf : ∀ v ∈ rec'.data, v.toInt.natAbs ≤ p.B := hCheckRec.1 p.B rfl
      -- rec'.data length = p.D from splitAxis0 (i.e. recordsAlongBottom
      -- with [.record, .fixed p.D] pshape on a Valid raw).
      have hRecLen : rec'.data.length = p.D := by
        have hMemRecord : rec' ∈ raw.recordsAlongBottom [.record, .fixed p.D] := by
          rw [RawNDArray.recordsAlongBottom_record_head]; exact hrec'mem
        have := RawNDArray.recordsAlongBottom_record_data_length
          [.record, .fixed p.D] raw hvalid hsh hone rec' hMemRecord
        simpa [payloadShape, List.natProd] using this
      have hRecLenProd : rec'.data.length = [p.D].natProd := by
        simpa [List.natProd] using hRecLen
      -- Derive hStrict + hBC: p.B < 2^63 when rec'.data non-empty.
      have hMaxAbs : Int64.maxValue.toInt.natAbs = 2 ^ 63 - 1 := by decide
      have h63 : (2 : Nat) ^ 63 - 1 < 2 ^ 63 := by decide
      have hStrict : ∀ v ∈ rec'.data, v.toInt.natAbs < 2 ^ 63 := by
        intro v hvMem
        have hCell : v.toInt.natAbs ≤ p.B := hLinf v hvMem
        have hpDPos : 1 ≤ p.D := by
          rw [← hRecLen]
          exact List.length_pos_of_mem hvMem
        have hBleDB : p.B ≤ p.D * p.B := Nat.le_mul_of_pos_left _ hpDPos
        have hDB := hg.1
        rw [hMaxAbs] at hDB
        exact Nat.lt_of_le_of_lt (Nat.le_trans hCell (Nat.le_trans hBleDB hDB)) h63
      have hBC : ∀ v ∈ rec'.data, v.toInt.natAbs * C < 2 ^ 63 := by
        intro v hvMem
        have hCell : v.toInt.natAbs ≤ p.B := hLinf v hvMem
        have hBC' := hg.2
        rw [hMaxAbs] at hBC'
        have hMul : v.toInt.natAbs * C ≤ p.B * C := Nat.mul_le_mul_right _ hCell
        exact Nat.lt_of_le_of_lt (Nat.le_trans hMul hBC') h63
      show NDArrayDomain.checkRawRecord (.int64 (some C) (some C) none)
        (RawNDArrayValue.int64 (rec'.l1ClipInt64FloorSlack C [p.D].natProd))
      simp only [NDArrayDomain.checkRawRecord, Option.some.injEq]
      refine ⟨?_, ?_, ?_⟩
      · intro B hB
        subst hB
        exact RawNDArray.checkLinfLe_l1ClipInt64FloorSlack
          C [p.D].natProd rec' hRecLenProd hStrict hBC hC
      · intro C' hC'
        subst hC'
        exact RawNDArray.checkL1Le_l1ClipInt64FloorSlack
          C [p.D].natProd rec' hRecLenProd hStrict hBC hC
      · intro C' h
        cases h
    · -- size: l1ClipRowsInt64 (mapRows) preserves shape
      have ⟨hvalid, hsh_in, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, hC, hP, hg, hw⟩ := l1ClipRowsResult_ok_inv hres
      let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
      have hv := normClipNativeParams?_value_int64 hP hdtc
      rw [hv] at hvalid
      rw [hv] at hsh_in
      change shapeValid (env.lookup .here).pshape raw.shape at hsh_in
      subst hw
      unfold l1ClipRowsOutput
      have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      unfold PrivNDArray.SizeValid at hsz ⊢
      show recordsCappedBy (env.lookup .here).maxRecords _
      apply recordsCappedBy_of_length_eq hsz
      rw [hv]
      simp only [PrivNDArray.value, PrivNDArrayStorage.value]
      simp only [RawNDArrayValue.l1ClipRowsInt64,
                 RawNDArrayValue.recordsAlongBottom_int64, List.length_map]
      have hsh_out : shapeValid (env.lookup .here).pshape
          (raw.l1ClipRowsInt64FloorSlack
            ((env.lookup (.there .here) : ℤ)).toNat).shape := by
        rw [RawNDArray.l1ClipRowsInt64FloorSlack_shape]; exact hsh_in
      rw [RawNDArray.recordsAlongBottom_length _ _ hsh_out,
          RawNDArray.recordsAlongBottom_length _ _ hsh_in,
          RawNDArray.l1ClipRowsInt64FloorSlack_shape]
    · -- provenance
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, hC, hP, hg, hw⟩ := l1ClipRowsResult_ok_inv hres
      subst hw
      simp [PrivNDArray.ProvenanceValid,
        PrivNDArray.StorageValid]
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have ⟨hrawValid, hsh, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨hrawValid', hsh', _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hctrl.lookup .here
    have hpub_int : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    let C : Nat := ((env.lookup (.there .here) : ℤ)).toNat
    have hpub : ((env.lookup (.there .here) : ℤ)).toNat
              = ((env'.lookup (.there .here) : ℤ)).toNat := by rw [hpub_int]
    -- Discharge the negative-`C_int` branch first.
    simp only [clipL1RowsInt64NDArrayImpl] at happly₁ happly₂
    split at happly₁
    rotate_left
    · exact absurd happly₁ (by simp)
    split at happly₂
    rotate_left
    · exact absurd happly₂ (by simp)
    simp only [Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := happly₁; obtain ⟨hres₂, _⟩ := happly₂
    obtain ⟨p, _hC, hP, _hg, hw⟩ := l1ClipRowsResult_ok_inv hres₁
    obtain ⟨p', _hC', hP', _hg', hw'⟩ := l1ClipRowsResult_ok_inv hres₂
    let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
    let raw' : RawNDArray Int64 := (env'.lookup .here).value.toInt64
    have hv := normClipNativeParams?_value_int64 hP hdtc
    have hv' := normClipNativeParams?_value_int64 hP' hdtc'
    rw [hv] at hrawValid hsh
    rw [hv'] at hrawValid' hsh'
    have hps : (env.lookup .here).pshape = [.record, .fixed p.D] :=
      normClipNativeParams?_some hP
    have hps' : (env'.lookup .here).pshape = [.record, .fixed p'.D] :=
      normClipNativeParams?_some hP'
    have hPeq := normClipNativeParams?_eq_of_controlRel hctrlH
    rw [hP, hP'] at hPeq
    have hpp : p = p' := Option.some.inj hPeq
    subst hpp
    subst hw; subst hw'
    unfold l1ClipRowsOutput
    obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
    have hCeq : ((env'.lookup (.there .here) : ℤ)).toNat = C := hpub.symm
    have hshapeP : shapeValid [.record, .fixed p.D] raw.shape := by
      simpa [hps] using hsh
    have hshapeP' : shapeValid [.record, .fixed p.D] raw'.shape := by
      simpa [hps'] using hsh'
    obtain ⟨n, hrawShape⟩ := shapeValid_record_fixed_inv hshapeP
    obtain ⟨n', hrawShape'⟩ := shapeValid_record_fixed_inv hshapeP'
    have bridge_D := recordsAlongBottom_l1ClipRowsInt64FloorSlack_recordHead
      C raw [.fixed p.D] hrawShape (by simpa using hrawValid)
    have bridge_D' := recordsAlongBottom_l1ClipRowsInt64FloorSlack_recordHead
      C raw' [.fixed p.D] hrawShape' (by simpa using hrawValid')
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    show lcsDist _ _ ≤ (env.lookup .here).bound
    simp only [PrivNDArray.records, PrivNDArrayStorage.records]
    rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hctrlH.1.symm,
        hps,
        show ((env'.lookup (.there .here) : ℤ)).toNat
           = ((env.lookup (.there .here) : ℤ)).toNat from hpub.symm,
        hv, hv']
    simp only [RawNDArrayValue.l1ClipRowsInt64]
    rw [bridge_D, bridge_D']
    have hrec := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
      (env.lookup .here) (by rw [hv]; rfl)
    have hrec' := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
      (env'.lookup .here) (by rw [hv']; rfl)
    rw [hv, hps] at hrec
    rw [hv', hps'] at hrec'
    rw [← hrec, ← hrec']
    exact (lcsDist_map_le _ _ _).trans hdist
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have ⟨hrawValid, hsh, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨hrawValid', hsh', _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hctrl.lookup .here
    have hpub_int : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    let C : Nat := ((env.lookup (.there .here) : ℤ)).toNat
    have hpub : ((env.lookup (.there .here) : ℤ)).toNat
              = ((env'.lookup (.there .here) : ℤ)).toNat := by rw [hpub_int]
    -- Discharge the negative-`C_int` branch first.
    simp only [clipL1RowsInt64NDArrayImpl] at h₁ h₂
    split at h₁
    rotate_left
    · exact absurd h₁ (by simp)
    split at h₂
    rotate_left
    · exact absurd h₂ (by simp)
    simp only [Prod.mk.injEq] at h₁ h₂
    obtain ⟨hres₁, hc₁⟩ := h₁; obtain ⟨hres₂, hc₂⟩ := h₂
    cases hc₁; cases hc₂
    obtain ⟨p, _hC, hP, _hg, hw⟩ := l1ClipRowsResult_ok_inv hres₁
    obtain ⟨p', _hC', hP', _hg', hw'⟩ := l1ClipRowsResult_ok_inv hres₂
    let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
    let raw' : RawNDArray Int64 := (env'.lookup .here).value.toInt64
    have hv := normClipNativeParams?_value_int64 hP hdtc
    have hv' := normClipNativeParams?_value_int64 hP' hdtc'
    rw [hv] at hrawValid hsh
    rw [hv'] at hrawValid' hsh'
    have hps : (env.lookup .here).pshape = [.record, .fixed p.D] :=
      normClipNativeParams?_some hP
    have hps' : (env'.lookup .here).pshape = [.record, .fixed p'.D] :=
      normClipNativeParams?_some hP'
    have hPeq := normClipNativeParams?_eq_of_controlRel hctrlH
    rw [hP, hP'] at hPeq
    have hpp : p = p' := Option.some.inj hPeq
    subst hpp
    subst hw; subst hw'
    unfold l1ClipRowsOutput
    have hCeq : ((env'.lookup (.there .here) : ℤ)).toNat = C := hpub.symm
    have hshapeP : shapeValid [.record, .fixed p.D] raw.shape := by
      simpa [hps] using hsh
    have hshapeP' : shapeValid [.record, .fixed p.D] raw'.shape := by
      simpa [hps'] using hsh'
    refine alignPreserved hinv.sourceAlign .here
      .privNDArray .privNDArray
      (liftMapRowsInt64 (RawNDArray.l1ClipInt64FloorSlack C [p.D].natProd))
      rfl rfl ?_hcr ?_hcr'
      (Nat.le_refl _) rfl
      (fun xs ys => lcsDist_map_le _ _ _)
      (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
        simp [RecordMetricSpec.UserMapCoherentOn])
      (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
        simp [RecordMetricSpec.UserMetadataCoherent])
      hmono trivial
    case _hcr =>
      obtain ⟨n, hrawShape⟩ := shapeValid_record_fixed_inv hshapeP
      simp only [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [hv, hps]
      simp only [RawNDArrayValue.l1ClipRowsInt64]
      rw [recordsAlongBottom_l1ClipRowsInt64FloorSlack_recordHead
          C raw [.fixed p.D] hrawShape (by simpa using hrawValid)]
      have hrec := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
        (env.lookup .here) (by rw [hv]; rfl)
      rw [hv, hps] at hrec
      rw [← hrec]
      simp [PrivNDArray.records, PrivNDArrayStorage.records, hps]
    case _hcr' =>
      obtain ⟨n', hrawShape'⟩ := shapeValid_record_fixed_inv hshapeP'
      simp only [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [hv', hps', hCeq]
      simp only [RawNDArrayValue.l1ClipRowsInt64]
      rw [recordsAlongBottom_l1ClipRowsInt64FloorSlack_recordHead
          C raw' [.fixed p.D] hrawShape' (by simpa using hrawValid')]
      have hrec := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
        (env'.lookup .here) (by rw [hv']; rfl)
      rw [hv', hps'] at hrec
      rw [← hrec]
      simp [PrivNDArray.records, PrivNDArrayStorage.records, hps'])


private theorem rowL2SqSumsInt64_bound_of_split_linf
    (raw : RawNDArray Int64) {D B : Nat}
    (hvalid : raw.Valid)
    (hshape : shapeValid [.record, .fixed D] raw.shape)
    (hLinfRows : ∀ row ∈ raw.splitAxis0,
      ∀ v ∈ row.data, v.toInt.natAbs ≤ B)
    (hguard : D * B * B ≤ Int64.maxValue.toInt.natAbs) :
    ∀ n ∈ (RawNDArray.rowL2SqSumsInt64 raw).data,
      0 ≤ n ∧ n.toNat ≤ 9223372036854775807 := by
  cases raw with
  | mk shape data =>
      cases shape with
      | nil => cases hshape
      | cons recordCount rest =>
          cases rest with
          | nil => cases hshape
          | cons d rest2 =>
              simp only [shapeValid] at hshape
              obtain ⟨hD, htail⟩ := hshape
              subst hD
              cases rest2 with
              | cons _ _ => cases htail
              | nil =>
                  simp only [RawNDArray.Valid, List.natProd] at hvalid
                  intro z hz
                  simp [RawNDArray.rowL2SqSumsInt64] at hz
                  obtain ⟨i, hi⟩ := List.mem_ofFn.mp hz
                  rw [← hi]
                  let block : Nat := (D :: []).natProd
                  let row : RawNDArray Int64 :=
                    { shape := [D],
                      data := List.take block
                        (List.drop (i.val * block) data) }
                  have hrowLen : row.data.length = D := by
                    dsimp [row]
                    simpa [block, List.natProd] using
                      take_drop_block_length hvalid i.isLt
                  have hLinf : ∀ v ∈ row.data, v.toInt.natAbs ≤ B :=
                    hLinfRows row (by
                      unfold RawNDArray.splitAxis0
                      exact List.mem_ofFn.mpr ⟨i, by dsimp [row, block]⟩)
                  have hMaxAbs : Int64.maxValue.toInt.natAbs = 9223372036854775807 := by
                    decide
                  have h63 : 9223372036854775807 < 2 ^ 63 := by decide
                  have hSqStrict :
                      ∀ v ∈ row.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63 := by
                    intro v hv
                    have hCell : v.toInt.natAbs ≤ B := hLinf v hv
                    have hDPos : 1 ≤ D := by
                      rw [← hrowLen]
                      exact List.length_pos_of_mem hv
                    have hsq : v.toInt.natAbs * v.toInt.natAbs ≤ B * B :=
                      Nat.mul_le_mul hCell hCell
                    have hBB : B * B ≤ D * B * B := Nat.mul_le_mul_right _
                      (Nat.le_mul_of_pos_left _ hDPos)
                    have hDBB := hguard
                    rw [hMaxAbs] at hDBB
                    exact Nat.lt_of_le_of_lt
                      (Nat.le_trans hsq (Nat.le_trans hBB hDBB)) h63
                  have hSqSum :
                      RawNDArray.sumIntCells (RawNDArray.squareInt64 row) =
                        (row.intView.l2NormSq : Int) :=
                    RawNDArray.sumIntCells_squareInt64_eq_intView_l2NormSq row hSqStrict
                  have hNormBound : row.intView.l2NormSq ≤ D * B * B := by
                    have h :=
                      RawNDArray.intView_l2NormSq_le_length_mul_linf_sq row B hLinf
                    rw [hrowLen] at h
                    exact h
                  have hRowSq :
                      (⟨[([D].natProd)],
                          List.take [([D].natProd)].natProd
                            (List.drop (i.val * [([D].natProd)].natProd)
                              (({ shape := [recordCount, D], data := data } :
                                  RawNDArray Int64).flattenRows.squareInt64).data)⟩ :
                        RawNDArray Int64).sumIntCells =
                        row.squareInt64.sumIntCells := by
                    dsimp [row, block, RawNDArray.flattenRows, RawNDArray.reshape,
                      RawNDArray.squareInt64]
                    simp [List.natProd, List.map_take, List.map_drop]
                  have hRowSqModel :
                      (⟨[([D].natProd)],
                          List.take [([D].natProd)].natProd
                            (List.drop (i.val * [([D].natProd)].natProd)
                              (({ shape := [recordCount, D], data := data } :
                                  RawNDArray Int64).flattenRows.squareInt64).data)⟩ :
                        RawNDArray Int64).sumIntCellsModel =
                        row.squareInt64.sumIntCells := hRowSq
                  constructor
                  · rw [hRowSqModel, hSqSum]
                    exact Int.natCast_nonneg _
                  · rw [hRowSqModel, hSqSum, Int.toNat_natCast]
                    have hDBB := hguard
                    rw [hMaxAbs] at hDBB
                    exact Nat.le_trans hNormBound hDBB

private theorem rowL2SqSumsInt64_bound_of_domain
    (raw : RawNDArray Int64) (p : NormClipNativeParams)
    (domain : NDArrayDomain)
    (hvalid : raw.Valid)
    (hshape : shapeValid [.record, .fixed p.D] raw.shape)
    (hDV : ∀ rec ∈ (RawNDArrayValue.int64 raw).recordsAlongBottom
        [.record, .fixed p.D],
      NDArrayDomain.checkRawRecord domain rec)
    (hDom : ∃ l1 l2, domain = .int64 (some p.B) l1 l2)
    (hguard : p.D * p.B * p.B ≤ Int64.maxValue.toInt.natAbs) :
    ∀ n ∈ (RawNDArray.rowL2SqSumsInt64 raw).data,
      0 ≤ n ∧ n.toNat ≤ 9223372036854775807 := by
  apply rowL2SqSumsInt64_bound_of_split_linf raw hvalid hshape ?_ hguard
  intro row hrow v hv
  obtain ⟨l1, l2, hDomEq⟩ := hDom
  have hMem : RawNDArrayValue.int64 row ∈
      (RawNDArrayValue.int64 raw).recordsAlongBottom [.record, .fixed p.D] := by
    rw [RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
      (κ := .int64) (raw := raw) rfl rfl]
    exact List.mem_map.mpr ⟨row, hrow, rfl⟩
  have hCheck := hDV _ hMem
  rw [hDomEq] at hCheck
  simp only [NDArrayDomain.checkRawRecord] at hCheck
  exact hCheck.1 p.B rfl v hv

/-- Materialized output of `l2ClipRowsResult` on the success branch. -/
@[reducible] def l2ClipRowsOutput (v : PrivNDArray) (C : Nat) :
    PrivNDArray :=
  { storage := .plain (v.value.l2ClipRowsInt64 C)
    pshape := v.pshape
    align := v.align
    bound := v.bound
    domain := .int64 (some C) none (some C)
    maxRecords := v.maxRecords }

structure L2ClipRowsOk (v : PrivNDArray) (C : Nat) (out : PrivNDArray) : Type where
  p : NormClipNativeParams
  hC : C ≤ Int64.maxValue.toInt.natAbs
  hP : normClipNativeParams? v = some p
  hguard : p.D * p.B * p.B ≤ Int64.maxValue.toInt.natAbs ∧
           p.B * C ≤ Int64.maxValue.toInt.natAbs ∧
           C * C ≤ Int64.maxValue.toInt.natAbs
  hOut : out = l2ClipRowsOutput v C

def l2ClipRowsResult_ok_inv {v : PrivNDArray} {C : Nat} {out : PrivNDArray}
    (h : l2ClipRowsResult v C = .ok out) : L2ClipRowsOk v C out := by
  unfold l2ClipRowsResult at h
  by_cases hC : C ≤ Int64.maxValue.toInt.natAbs
  · simp only [dif_pos hC] at h
    cases hP : normClipNativeParams? v with
    | none => rw [hP] at h; cases h
    | some p =>
        rw [hP] at h
        dsimp only at h
        by_cases hg : p.D * p.B * p.B ≤ Int64.maxValue.toInt.natAbs ∧
            p.B * C ≤ Int64.maxValue.toInt.natAbs ∧
            C * C ≤ Int64.maxValue.toInt.natAbs
        · simp only [dif_pos hg] at h
          cases h
          exact ⟨p, hC, hP, hg, rfl⟩
        · simp only [dif_neg hg] at h; cases h
  · simp only [dif_neg hC] at h; cases h

def clipL2RowsInt64NDArrayRuleSound :
    RuleSoundness clipL2RowsInt64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    simp only [clipL2RowsInt64NDArrayImpl]
    split <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env c
    simp only [clipL2RowsInt64NDArrayImpl]
    split <;> rfl) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    have hc := hctrl_cs.lookup .here
    have hpub_int : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    have hpub : ((env.lookup (.there .here) : ℤ)).toNat
              = ((env'.lookup (.there .here) : ℤ)).toNat := by rw [hpub_int]
    have hPeq := normClipNativeParams?_eq_of_controlRel hc
    show ResultControlRel .privNDArray
            (clipL2RowsInt64NDArrayImpl env c).1 (clipL2RowsInt64NDArrayImpl env' c).1
    unfold clipL2RowsInt64NDArrayImpl
    by_cases hguard : (0 : ℤ) ≤ env.lookup (.there .here)
    · have hguard' : (0 : ℤ) ≤ env'.lookup (.there .here) := hpub_int ▸ hguard
      simp only [if_pos hguard, if_pos hguard']
      unfold l2ClipRowsResult
      rw [← hpub]
      by_cases hC : ((env.lookup (.there .here) : ℤ)).toNat
                      ≤ Int64.maxValue.toInt.natAbs
      · simp only [dif_pos hC]
        cases hP : normClipNativeParams? (env.lookup .here) with
        | none =>
            have hP' : normClipNativeParams? (env'.lookup .here) = none := hPeq ▸ hP
            rw [hP']
            exact (rfl : PrivJailError.domainUnbounded = PrivJailError.domainUnbounded)
        | some p =>
            have hP' : normClipNativeParams? (env'.lookup .here) = some p := hPeq ▸ hP
            rw [hP']
            dsimp only
            split_ifs with hg
            · exact ⟨hc.1, hc.2.1, rfl, hc.2.2.2.1, hc.2.2.2.2.1, trivial⟩
            · exact (rfl : PrivJailError.valueError = PrivJailError.valueError)
      · simp only [dif_neg hC]
        exact (rfl : PrivJailError.valueError = PrivJailError.valueError)
    · have hguard' : ¬ (0 : ℤ) ≤ env'.lookup (.there .here) :=
        fun h => hguard (hpub_int ▸ h)
      simp only [if_neg hguard, if_neg hguard']
      rfl
    )
  metadata_sound := by
    intro env w c c' envVal happly
    simp only [clipL2RowsInt64NDArrayImpl] at happly
    split at happly
    rotate_left
    · exact absurd happly (by simp)
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- shape
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, _hC, hP, _hg, hw⟩ := l2ClipRowsResult_ok_inv hres
      let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
      have hv := normClipNativeParams?_value_int64 hP hdtc
      rw [hv] at hvalid hsh
      subst hw
      unfold l2ClipRowsOutput
      refine ⟨?_, ?_, hone, ?_⟩
      · rw [hv]
        simpa [RawNDArrayValue.l2ClipRowsInt64] using
          (RawNDArray.l2ClipRowsInt64FloorSlack_valid
            (C := ((env.lookup (.there .here) : ℤ)).toNat) (x := raw) hvalid)
      · rw [hv]
        rw [RawNDArrayValue.l2ClipRowsInt64_shape_of_dtype]
        · exact hsh
        · rfl
      · rw [RawNDArrayValue.l2ClipRowsInt64_dtype]
        rfl
    · -- domain: proven linf (= C) and l2 (= C) facts
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      have hDV := (envVal.metadata (ty := .privNDArray) .here).domain
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, hC, hP, hg, hw⟩ := l2ClipRowsResult_ok_inv hres
      let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
      have hv := normClipNativeParams?_value_int64 hP hdtc
      have hps : (env.lookup .here).pshape = [.record, .fixed p.D] :=
        normClipNativeParams?_some hP
      have hDomEq := normClipNativeParams?_some_domain hP
      rw [hv] at hvalid hsh
      rw [hps] at hsh hone
      change ∀ rec ∈ (env.lookup .here).value.recordsAlongBottom
            (env.lookup .here).pshape,
          NDArrayDomain.checkRawRecord (env.lookup .here).domain rec at hDV
      rw [hv, hps] at hDV
      have hsqBound :
          ∀ n ∈ (RawNDArray.rowL2SqSumsInt64 raw).data,
            0 ≤ n ∧ n.toNat ≤ 9223372036854775807 :=
        rowL2SqSumsInt64_bound_of_domain raw p (env.lookup .here).domain
          (by simpa using hvalid) (by simpa using hsh) hDV hDomEq hg.1
      obtain ⟨n, hrawShape⟩ := shapeValid_record_fixed_inv hsh
      subst hw
      unfold l2ClipRowsOutput
      intro rec hrec
      let C : Nat := ((env.lookup (.there .here) : ℤ)).toNat
      show NDArrayDomain.checkRawRecord (.int64 (some C) none (some C)) rec
      rw [hv] at hrec
      simp only [RawNDArrayValue.l2ClipRowsInt64] at hrec
      rw [hps,
          recordsAlongBottom_l2ClipRowsInt64FloorSlack_recordHead
            C raw [.fixed p.D] hrawShape (by simpa using hvalid) hsqBound,
          RawNDArrayValue.recordsAlongBottom_int64,
          RawNDArray.recordsAlongBottom_record_head, List.map_map] at hrec
      obtain ⟨rec', hrec'mem, hrec'eq⟩ := List.mem_map.mp hrec
      subst hrec'eq
      -- Derive per-cell linf bound on `rec'` from input DomainValid.
      have hMemEnv : (RawNDArrayValue.int64 rec') ∈
          (RawNDArrayValue.int64 raw).recordsAlongBottom [.record, .fixed p.D] := by
        rw [RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
              (κ := .int64) (raw := raw) rfl rfl]
        exact List.mem_map.mpr ⟨rec', hrec'mem, rfl⟩
      have hCheckRec : NDArrayDomain.checkRawRecord (env.lookup .here).domain
          (RawNDArrayValue.int64 rec') := hDV _ hMemEnv
      obtain ⟨l1opt, l2opt, hDom⟩ := hDomEq
      rw [hDom] at hCheckRec
      simp only [NDArrayDomain.checkRawRecord] at hCheckRec
      have hLinf : ∀ v ∈ rec'.data, v.toInt.natAbs ≤ p.B := hCheckRec.1 p.B rfl
      have hRecLen : rec'.data.length = p.D := by
        have hMemRecord : rec' ∈ raw.recordsAlongBottom [.record, .fixed p.D] := by
          rw [RawNDArray.recordsAlongBottom_record_head]; exact hrec'mem
        have := RawNDArray.recordsAlongBottom_record_data_length
          [.record, .fixed p.D] raw hvalid hsh hone rec' hMemRecord
        simpa [payloadShape, List.natProd] using this
      have hRecLenProd : rec'.data.length = [p.D].natProd := by
        simpa [List.natProd] using hRecLen
      have hMaxAbs : Int64.maxValue.toInt.natAbs = 2 ^ 63 - 1 := by decide
      have h63 : (2 : Nat) ^ 63 - 1 < 2 ^ 63 := by decide
      -- L2 hg.1 has shape `p.D * p.B * p.B ≤ Int64.max.natAbs`. Derive
      -- both p.B < 2^63 (via p.D ≥ 1) and p.B² < 2^63.
      have hStrict : ∀ v ∈ rec'.data, v.toInt.natAbs < 2 ^ 63 := by
        intro v hvMem
        have hCell : v.toInt.natAbs ≤ p.B := hLinf v hvMem
        have hpDPos : 1 ≤ p.D := by
          rw [← hRecLen]
          exact List.length_pos_of_mem hvMem
        -- p.B ≤ p.D * p.B * p.B when p.D, p.B ≥ 1; or 0 ≤ p.B trivially.
        by_cases hBzero : p.B = 0
        · rw [hBzero] at hCell; exact Nat.lt_of_le_of_lt hCell (by decide)
        · have hBpos : 1 ≤ p.B := Nat.one_le_iff_ne_zero.mpr hBzero
          have hDBB := hg.1
          rw [hMaxAbs] at hDBB
          -- p.B ≤ p.D * p.B ≤ p.D * p.B * p.B
          have h1 : p.B ≤ p.D * p.B := Nat.le_mul_of_pos_left _ hpDPos
          have h2 : p.D * p.B ≤ p.D * p.B * p.B := Nat.le_mul_of_pos_right _ hBpos
          exact Nat.lt_of_le_of_lt (Nat.le_trans hCell (Nat.le_trans h1 (Nat.le_trans h2 hDBB))) h63
      have hBC : ∀ v ∈ rec'.data, v.toInt.natAbs * C < 2 ^ 63 := by
        intro v hvMem
        have hCell : v.toInt.natAbs ≤ p.B := hLinf v hvMem
        have hBC' := hg.2.1
        rw [hMaxAbs] at hBC'
        have hMul : v.toInt.natAbs * C ≤ p.B * C := Nat.mul_le_mul_right _ hCell
        exact Nat.lt_of_le_of_lt (Nat.le_trans hMul hBC') h63
      have hSqStrict : ∀ v ∈ rec'.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63 := by
        intro v hvMem
        have hCell : v.toInt.natAbs ≤ p.B := hLinf v hvMem
        have hpDPos : 1 ≤ p.D := by
          rw [← hRecLen]
          exact List.length_pos_of_mem hvMem
        have hDBB := hg.1
        rw [hMaxAbs] at hDBB
        -- v.natAbs² ≤ p.B² ≤ p.D * p.B * p.B
        have hsq : v.toInt.natAbs * v.toInt.natAbs ≤ p.B * p.B :=
          Nat.mul_le_mul hCell hCell
        have hBB : p.B * p.B ≤ p.D * p.B * p.B := Nat.mul_le_mul_right _
          (Nat.le_mul_of_pos_left _ hpDPos)
        exact Nat.lt_of_le_of_lt (Nat.le_trans hsq (Nat.le_trans hBB hDBB)) h63
      show NDArrayDomain.checkRawRecord (.int64 (some C) none (some C))
        (RawNDArrayValue.int64 (rec'.l2ClipInt64FloorSlack C [p.D].natProd))
      simp only [NDArrayDomain.checkRawRecord, Option.some.injEq]
      refine ⟨?_, ?_, ?_⟩
      · intro B hB
        subst hB
        exact RawNDArray.checkLinfLe_l2ClipInt64FloorSlack
          C [p.D].natProd rec' hRecLenProd hBC hSqStrict hC
      · intro C' h
        cases h
      · intro C' hC'
        subst hC'
        exact RawNDArray.checkL2SqLe_l2ClipInt64FloorSlack
          C [p.D].natProd rec' hRecLenProd hBC hSqStrict hC
    · -- size: l2ClipRowsInt64 (mapRows) preserves shape
      have ⟨hvalid, hsh_in, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      have hDV := (envVal.metadata (ty := .privNDArray) .here).domain
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, _hC, hP, hg, hw⟩ := l2ClipRowsResult_ok_inv hres
      let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
      have hv := normClipNativeParams?_value_int64 hP hdtc
      rw [hv] at hvalid
      rw [hv] at hsh_in
      change shapeValid (env.lookup .here).pshape raw.shape at hsh_in
      have hps : (env.lookup .here).pshape = [.record, .fixed p.D] :=
        normClipNativeParams?_some hP
      have hDomEq := normClipNativeParams?_some_domain hP
      have hshapeP : shapeValid [.record, .fixed p.D] raw.shape := by
        simpa [hps] using hsh_in
      have hDVraw : ∀ rec ∈ (RawNDArrayValue.int64 raw).recordsAlongBottom
          [.record, .fixed p.D],
        NDArrayDomain.checkRawRecord (env.lookup .here).domain rec := by
        change ∀ rec ∈ (env.lookup .here).value.recordsAlongBottom
              (env.lookup .here).pshape,
            NDArrayDomain.checkRawRecord (env.lookup .here).domain rec at hDV
        rw [hv, hps] at hDV
        exact hDV
      have hsqBound :
          ∀ n ∈ (RawNDArray.rowL2SqSumsInt64 raw).data,
            0 ≤ n ∧ n.toNat ≤ 9223372036854775807 :=
        rowL2SqSumsInt64_bound_of_domain raw p (env.lookup .here).domain
          (by simpa using hvalid) hshapeP hDVraw hDomEq hg.1
      subst hw
      unfold l2ClipRowsOutput
      have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      unfold PrivNDArray.SizeValid at hsz ⊢
      show recordsCappedBy (env.lookup .here).maxRecords _
      apply recordsCappedBy_of_length_eq hsz
      rw [hv]
      simp only [PrivNDArray.value, PrivNDArrayStorage.value]
      simp only [RawNDArrayValue.l2ClipRowsInt64,
        RawNDArrayValue.recordsAlongBottom_int64, List.length_map]
      have hsh_out : shapeValid (env.lookup .here).pshape
          (raw.l2ClipRowsInt64FloorSlack
            ((env.lookup (.there .here) : ℤ)).toNat).shape := by
        rw [RawNDArray.l2ClipRowsInt64FloorSlack_shape]; exact hsh_in
      rw [RawNDArray.recordsAlongBottom_length _ _ hsh_out,
          RawNDArray.recordsAlongBottom_length _ _ hsh_in,
          RawNDArray.l2ClipRowsInt64FloorSlack_shape]
    · -- provenance
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, _hC, hP, hg, hw⟩ := l2ClipRowsResult_ok_inv hres
      subst hw
      simp [PrivNDArray.ProvenanceValid,
        PrivNDArray.StorageValid]
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have hvalid_env := hinv.valid
    have hvalid_env' := hinv.valid'
    have ⟨hrawValid, hsh, _, hdtc⟩ := (hvalid_env.metadata (ty := .privNDArray) .here).shape
    have ⟨hrawValid', hsh', _, hdtc'⟩ := (hvalid_env'.metadata (ty := .privNDArray) .here).shape
    have hDV := (hvalid_env.metadata (ty := .privNDArray) .here).domain
    have hDV' := (hvalid_env'.metadata (ty := .privNDArray) .here).domain
    have hctrlH := hctrl.lookup .here
    have hpub_int : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    let C : Nat := ((env.lookup (.there .here) : ℤ)).toNat
    have hpub : ((env.lookup (.there .here) : ℤ)).toNat
              = ((env'.lookup (.there .here) : ℤ)).toNat := by rw [hpub_int]
    simp only [clipL2RowsInt64NDArrayImpl] at happly₁ happly₂
    split at happly₁
    rotate_left
    · exact absurd happly₁ (by simp)
    split at happly₂
    rotate_left
    · exact absurd happly₂ (by simp)
    simp only [Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := happly₁; obtain ⟨hres₂, _⟩ := happly₂
    obtain ⟨p, _hC, hP, hg, hw⟩ := l2ClipRowsResult_ok_inv hres₁
    obtain ⟨p', _hC', hP', hg', hw'⟩ := l2ClipRowsResult_ok_inv hres₂
    let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
    let raw' : RawNDArray Int64 := (env'.lookup .here).value.toInt64
    have hv := normClipNativeParams?_value_int64 hP hdtc
    have hv' := normClipNativeParams?_value_int64 hP' hdtc'
    rw [hv] at hrawValid hsh
    rw [hv'] at hrawValid' hsh'
    have hps : (env.lookup .here).pshape = [.record, .fixed p.D] :=
      normClipNativeParams?_some hP
    have hps' : (env'.lookup .here).pshape = [.record, .fixed p'.D] :=
      normClipNativeParams?_some hP'
    have hDomEq := normClipNativeParams?_some_domain hP
    have hDomEq' := normClipNativeParams?_some_domain hP'
    have hPeq := normClipNativeParams?_eq_of_controlRel hctrlH
    rw [hP, hP'] at hPeq
    have hpp : p = p' := Option.some.inj hPeq
    subst hpp
    have hshapeP : shapeValid [.record, .fixed p.D] raw.shape := by
      simpa [hps] using hsh
    have hshapeP' : shapeValid [.record, .fixed p.D] raw'.shape := by
      simpa [hps'] using hsh'
    have hDVraw : ∀ rec ∈ (RawNDArrayValue.int64 raw).recordsAlongBottom
        [.record, .fixed p.D],
      NDArrayDomain.checkRawRecord (env.lookup .here).domain rec := by
      change ∀ rec ∈ (env.lookup .here).value.recordsAlongBottom
            (env.lookup .here).pshape,
          NDArrayDomain.checkRawRecord (env.lookup .here).domain rec at hDV
      rw [hv, hps] at hDV
      exact hDV
    have hDVraw' : ∀ rec ∈ (RawNDArrayValue.int64 raw').recordsAlongBottom
        [.record, .fixed p.D],
      NDArrayDomain.checkRawRecord (env'.lookup .here).domain rec := by
      change ∀ rec ∈ (env'.lookup .here).value.recordsAlongBottom
            (env'.lookup .here).pshape,
          NDArrayDomain.checkRawRecord (env'.lookup .here).domain rec at hDV'
      rw [hv', hps'] at hDV'
      exact hDV'
    have hsqBound :
        ∀ n ∈ (RawNDArray.rowL2SqSumsInt64 raw).data,
          0 ≤ n ∧ n.toNat ≤ 9223372036854775807 :=
      rowL2SqSumsInt64_bound_of_domain raw p (env.lookup .here).domain
        (by simpa using hrawValid) hshapeP hDVraw hDomEq hg.1
    have hsqBound' :
        ∀ n ∈ (RawNDArray.rowL2SqSumsInt64 raw').data,
          0 ≤ n ∧ n.toNat ≤ 9223372036854775807 :=
      rowL2SqSumsInt64_bound_of_domain raw' p (env'.lookup .here).domain
        (by simpa using hrawValid') hshapeP' hDVraw' hDomEq' hg'.1
    subst hw; subst hw'
    unfold l2ClipRowsOutput
    obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
    have hCeq : ((env'.lookup (.there .here) : ℤ)).toNat = C := hpub.symm
    obtain ⟨n, hrawShape⟩ := shapeValid_record_fixed_inv hshapeP
    obtain ⟨n', hrawShape'⟩ := shapeValid_record_fixed_inv hshapeP'
    have bridge_D := recordsAlongBottom_l2ClipRowsInt64FloorSlack_recordHead
      C raw [.fixed p.D] hrawShape (by simpa using hrawValid) hsqBound
    have bridge_D' := recordsAlongBottom_l2ClipRowsInt64FloorSlack_recordHead
      C raw' [.fixed p.D] hrawShape' (by simpa using hrawValid') hsqBound'
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    show lcsDist _ _ ≤ (env.lookup .here).bound
    simp only [PrivNDArray.records, PrivNDArrayStorage.records]
    rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hctrlH.1.symm,
        hps,
        show ((env'.lookup (.there .here) : ℤ)).toNat
           = ((env.lookup (.there .here) : ℤ)).toNat from hpub.symm,
        hv, hv']
    simp only [RawNDArrayValue.l2ClipRowsInt64]
    rw [bridge_D, bridge_D']
    have hrec := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
      (env.lookup .here) (by rw [hv]; rfl)
    have hrec' := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
      (env'.lookup .here) (by rw [hv']; rfl)
    rw [hv, hps] at hrec
    rw [hv', hps'] at hrec'
    rw [← hrec, ← hrec']
    exact (lcsDist_map_le _ _ _).trans hdist
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have hvalid_env := hinv.valid
    have hvalid_env' := hinv.valid'
    have ⟨hrawValid, hsh, _, hdtc⟩ := (hvalid_env.metadata (ty := .privNDArray) .here).shape
    have ⟨hrawValid', hsh', _, hdtc'⟩ := (hvalid_env'.metadata (ty := .privNDArray) .here).shape
    have hDV := (hvalid_env.metadata (ty := .privNDArray) .here).domain
    have hDV' := (hvalid_env'.metadata (ty := .privNDArray) .here).domain
    have hctrlH := hctrl.lookup .here
    have hpub_int : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    let C : Nat := ((env.lookup (.there .here) : ℤ)).toNat
    have hpub : ((env.lookup (.there .here) : ℤ)).toNat
              = ((env'.lookup (.there .here) : ℤ)).toNat := by rw [hpub_int]
    simp only [clipL2RowsInt64NDArrayImpl] at h₁ h₂
    split at h₁
    rotate_left
    · exact absurd h₁ (by simp)
    split at h₂
    rotate_left
    · exact absurd h₂ (by simp)
    simp only [Prod.mk.injEq] at h₁ h₂
    obtain ⟨hres₁, hc₁⟩ := h₁; obtain ⟨hres₂, hc₂⟩ := h₂
    cases hc₁; cases hc₂
    obtain ⟨p, _hC, hP, hg, hw⟩ := l2ClipRowsResult_ok_inv hres₁
    obtain ⟨p', _hC', hP', hg', hw'⟩ := l2ClipRowsResult_ok_inv hres₂
    let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
    let raw' : RawNDArray Int64 := (env'.lookup .here).value.toInt64
    have hv := normClipNativeParams?_value_int64 hP hdtc
    have hv' := normClipNativeParams?_value_int64 hP' hdtc'
    rw [hv] at hrawValid hsh
    rw [hv'] at hrawValid' hsh'
    have hps : (env.lookup .here).pshape = [.record, .fixed p.D] :=
      normClipNativeParams?_some hP
    have hps' : (env'.lookup .here).pshape = [.record, .fixed p'.D] :=
      normClipNativeParams?_some hP'
    have hDomEq := normClipNativeParams?_some_domain hP
    have hDomEq' := normClipNativeParams?_some_domain hP'
    have hPeq := normClipNativeParams?_eq_of_controlRel hctrlH
    rw [hP, hP'] at hPeq
    have hpp : p = p' := Option.some.inj hPeq
    subst hpp
    have hshapeP : shapeValid [.record, .fixed p.D] raw.shape := by
      simpa [hps] using hsh
    have hshapeP' : shapeValid [.record, .fixed p.D] raw'.shape := by
      simpa [hps'] using hsh'
    have hDVraw : ∀ rec ∈ (RawNDArrayValue.int64 raw).recordsAlongBottom
        [.record, .fixed p.D],
      NDArrayDomain.checkRawRecord (env.lookup .here).domain rec := by
      change ∀ rec ∈ (env.lookup .here).value.recordsAlongBottom
            (env.lookup .here).pshape,
          NDArrayDomain.checkRawRecord (env.lookup .here).domain rec at hDV
      rw [hv, hps] at hDV
      exact hDV
    have hDVraw' : ∀ rec ∈ (RawNDArrayValue.int64 raw').recordsAlongBottom
        [.record, .fixed p.D],
      NDArrayDomain.checkRawRecord (env'.lookup .here).domain rec := by
      change ∀ rec ∈ (env'.lookup .here).value.recordsAlongBottom
            (env'.lookup .here).pshape,
          NDArrayDomain.checkRawRecord (env'.lookup .here).domain rec at hDV'
      rw [hv', hps'] at hDV'
      exact hDV'
    have hsqBound :
        ∀ n ∈ (RawNDArray.rowL2SqSumsInt64 raw).data,
          0 ≤ n ∧ n.toNat ≤ 9223372036854775807 :=
      rowL2SqSumsInt64_bound_of_domain raw p (env.lookup .here).domain
        (by simpa using hrawValid) hshapeP hDVraw hDomEq hg.1
    have hsqBound' :
        ∀ n ∈ (RawNDArray.rowL2SqSumsInt64 raw').data,
          0 ≤ n ∧ n.toNat ≤ 9223372036854775807 :=
      rowL2SqSumsInt64_bound_of_domain raw' p (env'.lookup .here).domain
        (by simpa using hrawValid') hshapeP' hDVraw' hDomEq' hg'.1
    subst hw; subst hw'
    unfold l2ClipRowsOutput
    have hCeq : ((env'.lookup (.there .here) : ℤ)).toNat = C := hpub.symm
    refine alignPreserved hinv.sourceAlign .here
      .privNDArray .privNDArray
      (liftMapRowsInt64 (RawNDArray.l2ClipInt64FloorSlack C [p.D].natProd))
      rfl rfl ?_hcr ?_hcr'
      (Nat.le_refl _) rfl
      (fun xs ys => lcsDist_map_le _ _ _)
      (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
        simp [RecordMetricSpec.UserMapCoherentOn])
      (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
        simp [RecordMetricSpec.UserMetadataCoherent])
      hmono trivial
    case _hcr =>
      obtain ⟨n, hrawShape⟩ := shapeValid_record_fixed_inv hshapeP
      simp only [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [hv, hps]
      simp only [RawNDArrayValue.l2ClipRowsInt64]
      rw [recordsAlongBottom_l2ClipRowsInt64FloorSlack_recordHead
          C raw [.fixed p.D] hrawShape (by simpa using hrawValid) hsqBound]
      have hrec := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
        (env.lookup .here) (by rw [hv]; rfl)
      rw [hv, hps] at hrec
      rw [← hrec]
      simp [PrivNDArray.records, PrivNDArrayStorage.records, hps]
    case _hcr' =>
      obtain ⟨n', hrawShape'⟩ := shapeValid_record_fixed_inv hshapeP'
      simp only [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [hv', hps', hCeq]
      simp only [RawNDArrayValue.l2ClipRowsInt64]
      rw [recordsAlongBottom_l2ClipRowsInt64FloorSlack_recordHead
          C raw' [.fixed p.D] hrawShape' (by simpa using hrawValid') hsqBound']
      have hrec := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
        (env'.lookup .here) (by rw [hv']; rfl)
      rw [hv', hps'] at hrec
      rw [← hrec]
      simp [PrivNDArray.records, PrivNDArrayStorage.records, hps'])

@[reducible] def l2NormalizeRowsInt64Output (v : PrivNDArray) (C : Nat) :
    PrivNDArray :=
  { storage := .plain (v.value.l2NormalizeRowsInt64 C)
    pshape := v.pshape
    align := v.align
    bound := v.bound
    domain := .int64 (some C) none (some C)
    maxRecords := v.maxRecords }

structure L2NormalizeRowsInt64Ok
    (v : PrivNDArray) (C : Nat) (out : PrivNDArray) : Type where
  p : NormClipNativeParams
  hC : C ≤ Int64.maxValue.toInt.natAbs
  hP : normClipNativeParams? v = some p
  hguard : p.D * p.B * p.B ≤ Int64.maxValue.toInt.natAbs ∧
           p.B * C ≤ Int64.maxValue.toInt.natAbs ∧
           C * C ≤ Int64.maxValue.toInt.natAbs ∧
           p.D * C * C ≤ Int64.maxValue.toInt.natAbs
  hOut : out = l2NormalizeRowsInt64Output v C

def l2NormalizeRowsInt64Result_ok_inv
    {v : PrivNDArray} {C : Nat} {out : PrivNDArray}
    (h : l2NormalizeRowsInt64Result v C = .ok out) :
    L2NormalizeRowsInt64Ok v C out := by
  unfold l2NormalizeRowsInt64Result at h
  by_cases hC : C ≤ Int64.maxValue.toInt.natAbs
  · simp only [dif_pos hC] at h
    cases hP : normClipNativeParams? v with
    | none => rw [hP] at h; cases h
    | some p =>
        rw [hP] at h
        dsimp only at h
        by_cases hg : p.D * p.B * p.B ≤ Int64.maxValue.toInt.natAbs ∧
            p.B * C ≤ Int64.maxValue.toInt.natAbs ∧
            C * C ≤ Int64.maxValue.toInt.natAbs ∧
            p.D * C * C ≤ Int64.maxValue.toInt.natAbs
        · simp only [dif_pos hg] at h
          cases h
          exact ⟨p, hC, hP, hg, rfl⟩
        · simp only [dif_neg hg] at h; cases h
  · simp only [dif_neg hC] at h; cases h

private theorem normClipNativeParams_raw_checkLinfLe
    {v : PrivNDArray} {p : NormClipNativeParams} {raw : RawNDArray Int64}
    (hvalid : raw.Valid)
    (hshapeP : shapeValid [.record, .fixed p.D] raw.shape)
    (hDVraw : ∀ rec ∈ (RawNDArrayValue.int64 raw).recordsAlongBottom
        [.record, .fixed p.D],
      NDArrayDomain.checkRawRecord v.domain rec)
    (hDomEq : ∃ l1 l2, v.domain = .int64 (some p.B) l1 l2) :
    RawNDArray.checkLinfLe p.B raw := by
  obtain ⟨n, hrawShape⟩ := shapeValid_record_fixed_inv hshapeP
  refine RawNDArray.checkLinfLe_of_rows_splitAxis0 hrawShape hvalid ?_
  intro row hrow vcell hvcell
  have hMem : RawNDArrayValue.int64 row ∈
      (RawNDArrayValue.int64 raw).recordsAlongBottom [.record, .fixed p.D] := by
    rw [RawNDArrayValue.recordsAlongBottom_int64,
        RawNDArray.recordsAlongBottom_record_head]
    exact List.mem_map.mpr ⟨row, hrow, rfl⟩
  have hCheck := hDVraw _ hMem
  obtain ⟨l1, l2, hDom⟩ := hDomEq
  rw [hDom] at hCheck
  exact hCheck.1 p.B rfl vcell hvcell

@[reducible] def l1ScaleRowsOutput (v : PrivNDArray) (C : Nat) :
    PrivNDArray :=
  { storage := .plain (v.value.l1ScaleRowsToRadiusInt64 C)
    pshape := v.pshape
    align := v.align
    bound := v.bound
    domain := .int64 (some C) (some C) none
    maxRecords := v.maxRecords }

structure L1ScaleRowsOk (v : PrivNDArray) (C : Nat) (out : PrivNDArray) : Type where
  p : NormClipNativeParams
  hC : C ≤ Int64.maxValue.toInt.natAbs
  hP : normClipNativeParams? v = some p
  hguard : p.D * p.B ≤ Int64.maxValue.toInt.natAbs ∧
           p.B * C ≤ Int64.maxValue.toInt.natAbs
  hOut : out = l1ScaleRowsOutput v C

def l1ScaleRowsResult_ok_inv {v : PrivNDArray} {C : Nat} {out : PrivNDArray}
    (h : l1ScaleRowsResult v C = .ok out) : L1ScaleRowsOk v C out := by
  unfold l1ScaleRowsResult at h
  by_cases hC : C ≤ Int64.maxValue.toInt.natAbs
  · simp only [dif_pos hC] at h
    cases hP : normClipNativeParams? v with
    | none => rw [hP] at h; cases h
    | some p =>
        rw [hP] at h
        dsimp only at h
        by_cases hg : p.D * p.B ≤ Int64.maxValue.toInt.natAbs ∧
            p.B * C ≤ Int64.maxValue.toInt.natAbs
        · simp only [dif_pos hg] at h
          cases h
          exact ⟨p, hC, hP, hg, rfl⟩
        · simp only [dif_neg hg] at h; cases h
  · simp only [dif_neg hC] at h; cases h

def scaleL1RowsInt64NDArrayRuleSound : RuleSoundness scaleL1RowsInt64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    simp only [scaleL1RowsInt64NDArrayImpl]
    split <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env c
    simp only [scaleL1RowsInt64NDArrayImpl]
    split <;> rfl) (by
    intro env env' c ctx
    have hc := ctx.control.lookup .here
    have hpubInt : (env.lookup (.there .here) : ℤ) =
        env'.lookup (.there .here) := ctx.control.lookup (.there .here)
    have hpub : ((env.lookup (.there .here) : ℤ)).toNat =
        ((env'.lookup (.there .here) : ℤ)).toNat := by rw [hpubInt]
    have hPeq := normClipNativeParams?_eq_of_controlRel hc
    show ResultControlRel .privNDArray
      (scaleL1RowsInt64NDArrayImpl env c).1 (scaleL1RowsInt64NDArrayImpl env' c).1
    unfold scaleL1RowsInt64NDArrayImpl
    by_cases hnonneg : (0 : ℤ) ≤ env.lookup (.there .here)
    · have hnonneg' : (0 : ℤ) ≤ env'.lookup (.there .here) := hpubInt ▸ hnonneg
      simp only [if_pos hnonneg, if_pos hnonneg']
      unfold l1ScaleRowsResult
      rw [← hpub]
      by_cases hC : ((env.lookup (.there .here) : ℤ)).toNat ≤
          Int64.maxValue.toInt.natAbs
      · simp only [dif_pos hC]
        cases hP : normClipNativeParams? (env.lookup .here) with
        | none =>
            have hP' : normClipNativeParams? (env'.lookup .here) = none := hPeq ▸ hP
            rw [hP']
            rfl
        | some p =>
            have hP' : normClipNativeParams? (env'.lookup .here) = some p := hPeq ▸ hP
            rw [hP']
            dsimp only
            split_ifs
            · exact ⟨hc.1, hc.2.1, rfl, hc.2.2.2.1, hc.2.2.2.2.1, trivial⟩
            · rfl
      · simp only [dif_neg hC]
        rfl
    · have hnonneg' : ¬ (0 : ℤ) ≤ env'.lookup (.there .here) :=
        fun h => hnonneg (hpubInt ▸ h)
      simp only [if_neg hnonneg, if_neg hnonneg']
      rfl)
  metadata_sound := by
    intro env w c c' envVal happly
    simp only [scaleL1RowsInt64NDArrayImpl] at happly
    split at happly
    rotate_left
    · exact absurd happly (by simp)
    refine ⟨?_, ?_, ?_, ?_⟩
    · have ⟨hvalid, hshape, hone, hdtc⟩ :=
        (envVal.metadata (ty := .privNDArray) .here).shape
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, _hC, hP, _hg, hw⟩ := l1ScaleRowsResult_ok_inv hres
      have hv := normClipNativeParams?_value_int64 hP hdtc
      subst hw
      unfold l1ScaleRowsOutput
      refine ⟨?_, ?_, hone, ?_⟩
      · exact RawNDArrayValue.l1ScaleRowsToRadiusInt64_valid
          (by rw [hdtc]; obtain ⟨l1, l2, hd⟩ := normClipNativeParams?_some_domain hP;
              rw [hd]; rfl) hvalid
      · rw [RawNDArrayValue.l1ScaleRowsToRadiusInt64_shape_of_dtype]
        · exact hshape
        · rw [hdtc]
          obtain ⟨l1, l2, hd⟩ := normClipNativeParams?_some_domain hP
          rw [hd]
          rfl
      · exact RawNDArrayValue.l1ScaleRowsToRadiusInt64_dtype _ _
    · have ⟨hvalid, hshape, hone, hdtc⟩ :=
        (envVal.metadata (ty := .privNDArray) .here).shape
      have hDV := (envVal.metadata (ty := .privNDArray) .here).domain
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, hC, hP, hg, hw⟩ := l1ScaleRowsResult_ok_inv hres
      let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
      have hv := normClipNativeParams?_value_int64 hP hdtc
      have hps : (env.lookup .here).pshape = [.record, .fixed p.D] :=
        normClipNativeParams?_some hP
      have hDomEq := normClipNativeParams?_some_domain hP
      rw [hv] at hvalid hshape
      change raw.Valid at hvalid
      change shapeValid (env.lookup .here).pshape raw.shape at hshape
      rw [hps] at hshape hone
      change ∀ rec ∈ (env.lookup .here).value.recordsAlongBottom
          (env.lookup .here).pshape,
        NDArrayDomain.checkRawRecord (env.lookup .here).domain rec at hDV
      rw [hv, hps] at hDV
      have hLinfRaw : RawNDArray.checkLinfLe p.B raw :=
        normClipNativeParams_raw_checkLinfLe
          (by simpa using hvalid) (by simpa using hshape) hDV hDomEq
      obtain ⟨n, hrawShape⟩ := shapeValid_record_fixed_inv hshape
      have hMaxAbs : Int64.maxValue.toInt.natAbs = 2 ^ 63 - 1 := by decide
      have h63 : (2 : Nat) ^ 63 - 1 < 2 ^ 63 := by decide
      have hStrict : ∀ v ∈ raw.data, v.toInt.natAbs < 2 ^ 63 := by
        intro v hmem
        have hCell := hLinfRaw v hmem
        have hlenPos : 0 < raw.data.length := List.length_pos_of_mem hmem
        have hDPos : 1 ≤ p.D := by
          have hlen := hvalid
          change raw.data.length = raw.shape.natProd at hlen
          rw [hrawShape] at hlen
          simp only [List.natProd] at hlen
          rw [hlen] at hlenPos
          apply Nat.one_le_iff_ne_zero.mpr
          intro hD
          simp [hD] at hlenPos
        have hBDB : p.B ≤ p.D * p.B := Nat.le_mul_of_pos_left _ hDPos
        have hDB := hg.1
        rw [hMaxAbs] at hDB
        exact Nat.lt_of_le_of_lt (hCell.trans (hBDB.trans hDB)) h63
      have hBC : ∀ v ∈ raw.data,
          v.toInt.natAbs * ((env.lookup (.there .here) : ℤ)).toNat < 2 ^ 63 := by
        intro v hmem
        have hCell := hLinfRaw v hmem
        have hMul := Nat.mul_le_mul_right
          ((env.lookup (.there .here) : ℤ)).toNat hCell
        have hBC' := hg.2
        rw [hMaxAbs] at hBC'
        exact Nat.lt_of_le_of_lt (hMul.trans hBC') h63
      have hScaled := RawNDArray.checkLinfLe_l1ScaleRowsToRadiusInt64
        ((env.lookup (.there .here) : ℤ)).toNat hrawShape
        (by simpa using hvalid) hStrict hBC hC
      have hScaledL1 := RawNDArray.checkL1Le_rows_l1ScaleRowsToRadiusInt64
        ((env.lookup (.there .here) : ℤ)).toNat hrawShape
        (by simpa using hvalid) hStrict hBC hC
      subst hw
      unfold l1ScaleRowsOutput
      intro rec hrec
      show NDArrayDomain.checkRawRecord
        (.int64 (some ((env.lookup (.there .here) : ℤ)).toNat)
          (some ((env.lookup (.there .here) : ℤ)).toNat) none) rec
      rw [hv] at hrec
      simp only [RawNDArrayValue.l1ScaleRowsToRadiusInt64] at hrec
      rw [hps, RawNDArrayValue.recordsAlongBottom_int64,
        RawNDArray.recordsAlongBottom_record_head] at hrec
      obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hrec
      simp only [NDArrayDomain.checkRawRecord, Option.some.injEq]
      refine ⟨?_, ?_, ?_⟩
      · intro C hCeq
        subst hCeq
        exact RawNDArray.checkLinfLe_rows_of_splitAxis0 hScaled row hrow
      · intro C hCeq
        subst hCeq
        exact hScaledL1 row hrow
      · intro _ h; cases h
    · have ⟨hvalid, hshape, _, hdtc⟩ :=
        (envVal.metadata (ty := .privNDArray) .here).shape
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, _hC, hP, _hg, hw⟩ := l1ScaleRowsResult_ok_inv hres
      let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
      have hv := normClipNativeParams?_value_int64 hP hdtc
      rw [hv] at hshape
      change shapeValid (env.lookup .here).pshape raw.shape at hshape
      subst hw
      unfold l1ScaleRowsOutput
      have hsz := (envVal.metadata (ty := .privNDArray) .here).size
      unfold PrivNDArray.SizeValid at hsz ⊢
      apply recordsCappedBy_of_length_eq hsz
      rw [hv]
      simp only [PrivNDArray.value, PrivNDArrayStorage.value,
        RawNDArrayValue.l1ScaleRowsToRadiusInt64,
        RawNDArrayValue.recordsAlongBottom_int64, List.length_map]
      have hshapeOut : shapeValid (env.lookup .here).pshape
          (raw.l1ScaleRowsToRadiusInt64
            ((env.lookup (.there .here) : ℤ)).toNat).shape := by
        rw [RawNDArray.l1ScaleRowsToRadiusInt64_shape]
        exact hshape
      rw [RawNDArray.recordsAlongBottom_length _ _ hshapeOut,
        RawNDArray.recordsAlongBottom_length _ _ hshape,
        RawNDArray.l1ScaleRowsToRadiusInt64_shape]
    · simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨_p, _hC, _hP, _hg, hw⟩ := l1ScaleRowsResult_ok_inv hres
      subst hw
      simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrlOut
    have hctrl := hinv.control
    have ⟨hvalid, hshape, _, hdtc⟩ :=
      (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨hvalid', hshape', _, hdtc'⟩ :=
      (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlIn := hctrl.lookup .here
    have hpubInt : (env.lookup (.there .here) : ℤ) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    let C := ((env.lookup (.there .here) : ℤ)).toNat
    have hpub : ((env.lookup (.there .here) : ℤ)).toNat =
        ((env'.lookup (.there .here) : ℤ)).toNat := by rw [hpubInt]
    simp only [scaleL1RowsInt64NDArrayImpl] at happly₁ happly₂
    split at happly₁
    rotate_left
    · exact absurd happly₁ (by simp)
    split at happly₂
    rotate_left
    · exact absurd happly₂ (by simp)
    simp only [Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := happly₁
    obtain ⟨hres₂, _⟩ := happly₂
    obtain ⟨p, _hC, hP, _hg, hw⟩ := l1ScaleRowsResult_ok_inv hres₁
    obtain ⟨p', _hC', hP', _hg', hw'⟩ := l1ScaleRowsResult_ok_inv hres₂
    let raw := (env.lookup .here).value.toInt64
    let raw' := (env'.lookup .here).value.toInt64
    have hv := normClipNativeParams?_value_int64 hP hdtc
    have hv' := normClipNativeParams?_value_int64 hP' hdtc'
    rw [hv] at hvalid hshape
    rw [hv'] at hvalid' hshape'
    have hps := normClipNativeParams?_some hP
    have hps' := normClipNativeParams?_some hP'
    have hPeq := normClipNativeParams?_eq_of_controlRel hctrlIn
    rw [hP, hP'] at hPeq
    have hp : p = p' := Option.some.inj hPeq
    subst hp
    subst hw
    subst hw'
    unfold l1ScaleRowsOutput
    obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
    have hshapeP : shapeValid [.record, .fixed p.D] raw.shape := by
      simpa [hps] using hshape
    have hshapeP' : shapeValid [.record, .fixed p.D] raw'.shape := by
      simpa [hps'] using hshape'
    obtain ⟨n, hrawShape⟩ := shapeValid_record_fixed_inv hshapeP
    obtain ⟨n', hrawShape'⟩ := shapeValid_record_fixed_inv hshapeP'
    have bridge := recordsAlongBottom_l1ScaleRowsToRadiusInt64_recordHead
      C raw [.fixed p.D] hrawShape (by simpa using hvalid)
    have bridge' := recordsAlongBottom_l1ScaleRowsToRadiusInt64_recordHead
      C raw' [.fixed p.D] hrawShape' (by simpa using hvalid')
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrlOut, ?_⟩
    show lcsDist _ _ ≤ (env.lookup .here).bound
    simp only [PrivNDArray.records, PrivNDArrayStorage.records]
    rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hctrlIn.1.symm,
      hps, show ((env'.lookup (.there .here) : ℤ)).toNat = C from hpub.symm,
      hv, hv']
    simp only [RawNDArrayValue.l1ScaleRowsToRadiusInt64]
    rw [bridge, bridge']
    have hrec := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
      (env.lookup .here) (by rw [hv]; rfl)
    have hrec' := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
      (env'.lookup .here) (by rw [hv']; rfl)
    rw [hv, hps] at hrec
    rw [hv', hps'] at hrec'
    rw [← hrec, ← hrec']
    exact (lcsDist_map_le _ _ _).trans hdist
  align_sound := by
    intro env env' w w' c c' hinv h₁ h₂ _hctrlOut hmono
    have hctrl := hinv.control
    have ⟨hvalid, hshape, _, hdtc⟩ :=
      (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨hvalid', hshape', _, hdtc'⟩ :=
      (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlIn := hctrl.lookup .here
    have hpubInt : (env.lookup (.there .here) : ℤ) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    let C := ((env.lookup (.there .here) : ℤ)).toNat
    have hpub : ((env.lookup (.there .here) : ℤ)).toNat =
        ((env'.lookup (.there .here) : ℤ)).toNat := by rw [hpubInt]
    simp only [scaleL1RowsInt64NDArrayImpl] at h₁ h₂
    split at h₁
    rotate_left
    · exact absurd h₁ (by simp)
    split at h₂
    rotate_left
    · exact absurd h₂ (by simp)
    simp only [Prod.mk.injEq] at h₁ h₂
    obtain ⟨hres₁, hc₁⟩ := h₁
    obtain ⟨hres₂, hc₂⟩ := h₂
    cases hc₁
    cases hc₂
    obtain ⟨p, _hC, hP, _hg, hw⟩ := l1ScaleRowsResult_ok_inv hres₁
    obtain ⟨p', _hC', hP', _hg', hw'⟩ := l1ScaleRowsResult_ok_inv hres₂
    let raw := (env.lookup .here).value.toInt64
    let raw' := (env'.lookup .here).value.toInt64
    have hv := normClipNativeParams?_value_int64 hP hdtc
    have hv' := normClipNativeParams?_value_int64 hP' hdtc'
    rw [hv] at hvalid hshape
    rw [hv'] at hvalid' hshape'
    have hps := normClipNativeParams?_some hP
    have hps' := normClipNativeParams?_some hP'
    have hPeq := normClipNativeParams?_eq_of_controlRel hctrlIn
    rw [hP, hP'] at hPeq
    have hp : p = p' := Option.some.inj hPeq
    subst hp
    subst hw
    subst hw'
    unfold l1ScaleRowsOutput
    have hshapeP : shapeValid [.record, .fixed p.D] raw.shape := by
      simpa [hps] using hshape
    have hshapeP' : shapeValid [.record, .fixed p.D] raw'.shape := by
      simpa [hps'] using hshape'
    refine alignPreserved hinv.sourceAlign .here
      .privNDArray .privNDArray
      (liftMapRowsInt64 (RawNDArray.l1ScaleToRadiusInt64NativeDenom C))
      rfl rfl ?_hcr ?_hcr'
      (Nat.le_refl _) rfl
      (fun xs ys => lcsDist_map_le _ _ _)
      (fun {sigma} (kind : RecordMetricSpec sigma) proj Valid _hcoh => by
        simp [RecordMetricSpec.UserMapCoherentOn])
      (fun {sigma} (kind : RecordMetricSpec sigma) _hmeta => by
        simp [RecordMetricSpec.UserMetadataCoherent])
      hmono trivial
    case _hcr =>
      obtain ⟨n, hrawShape⟩ := shapeValid_record_fixed_inv hshapeP
      simp only [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [hv, hps]
      simp only [RawNDArrayValue.l1ScaleRowsToRadiusInt64]
      rw [recordsAlongBottom_l1ScaleRowsToRadiusInt64_recordHead
        C raw [.fixed p.D] hrawShape (by simpa using hvalid)]
      have hrec := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
        (env.lookup .here) (by rw [hv]; rfl)
      rw [hv, hps] at hrec
      rw [← hrec]
      simp [PrivNDArray.records, PrivNDArrayStorage.records, hps]
    case _hcr' =>
      obtain ⟨n', hrawShape'⟩ := shapeValid_record_fixed_inv hshapeP'
      simp only [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [hv', hps', show ((env'.lookup (.there .here) : ℤ)).toNat = C from hpub.symm]
      simp only [RawNDArrayValue.l1ScaleRowsToRadiusInt64]
      rw [recordsAlongBottom_l1ScaleRowsToRadiusInt64_recordHead
        C raw' [.fixed p.D] hrawShape' (by simpa using hvalid')]
      have hrec := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
        (env'.lookup .here) (by rw [hv']; rfl)
      rw [hv', hps'] at hrec
      rw [← hrec]
      simp [PrivNDArray.records, PrivNDArrayStorage.records, hps']

def normalizeL2RowsInt64NDArrayRuleSound :
    RuleSoundness normalizeL2RowsInt64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    simp only [normalizeL2RowsInt64NDArrayImpl]
    split <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env c
    simp only [normalizeL2RowsInt64NDArrayImpl]
    split <;> rfl) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    have hc := hctrl_cs.lookup .here
    have hpub_int : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    have hpub : ((env.lookup (.there .here) : ℤ)).toNat
              = ((env'.lookup (.there .here) : ℤ)).toNat := by rw [hpub_int]
    have hPeq := normClipNativeParams?_eq_of_controlRel hc
    show ResultControlRel .privNDArray
            (normalizeL2RowsInt64NDArrayImpl env c).1 (normalizeL2RowsInt64NDArrayImpl env' c).1
    unfold normalizeL2RowsInt64NDArrayImpl
    by_cases hguard : (0 : ℤ) ≤ env.lookup (.there .here)
    · have hguard' : (0 : ℤ) ≤ env'.lookup (.there .here) := hpub_int ▸ hguard
      simp only [if_pos hguard, if_pos hguard']
      unfold l2NormalizeRowsInt64Result
      rw [← hpub]
      by_cases hC : ((env.lookup (.there .here) : ℤ)).toNat
                      ≤ Int64.maxValue.toInt.natAbs
      · simp only [dif_pos hC]
        cases hP : normClipNativeParams? (env.lookup .here) with
        | none =>
            have hP' : normClipNativeParams? (env'.lookup .here) = none := hPeq ▸ hP
            rw [hP']
            exact (rfl : PrivJailError.domainUnbounded = PrivJailError.domainUnbounded)
        | some p =>
            have hP' : normClipNativeParams? (env'.lookup .here) = some p := hPeq ▸ hP
            rw [hP']
            dsimp only
            split_ifs with hg
            · exact ⟨hc.1, hc.2.1, rfl, hc.2.2.2.1, hc.2.2.2.2.1, trivial⟩
            · exact (rfl : PrivJailError.valueError = PrivJailError.valueError)
      · simp only [dif_neg hC]
        exact (rfl : PrivJailError.valueError = PrivJailError.valueError)
    · have hguard' : ¬ (0 : ℤ) ≤ env'.lookup (.there .here) :=
        fun h => hguard (hpub_int ▸ h)
      simp only [if_neg hguard, if_neg hguard']
      rfl
    )
  metadata_sound := by
    intro env w c c' envVal happly
    simp only [normalizeL2RowsInt64NDArrayImpl] at happly
    split at happly
    rotate_left
    · exact absurd happly (by simp)
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- shape
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, _hC, hP, _hg, hw⟩ := l2NormalizeRowsInt64Result_ok_inv hres
      let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
      have hv := normClipNativeParams?_value_int64 hP hdtc
      rw [hv] at hvalid hsh
      subst hw
      unfold l2NormalizeRowsInt64Output
      refine ⟨?_, ?_, hone, ?_⟩
      · rw [hv]
        exact RawNDArray.l2NormalizeRowsInt64_valid hvalid
      · rw [hv]
        rw [RawNDArrayValue.l2NormalizeRowsInt64_shape_of_dtype]
        · exact hsh
        · rfl
      · rw [RawNDArrayValue.l2NormalizeRowsInt64_dtype]
        rfl
    · -- domain
      have ⟨hvalid, hsh, _hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      have hDV := (envVal.metadata (ty := .privNDArray) .here).domain
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, hC, hP, hg, hw⟩ := l2NormalizeRowsInt64Result_ok_inv hres
      let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
      have hv := normClipNativeParams?_value_int64 hP hdtc
      have hps : (env.lookup .here).pshape = [.record, .fixed p.D] :=
        normClipNativeParams?_some hP
      have hDomEq := normClipNativeParams?_some_domain hP
      rw [hv] at hvalid hsh
      have hshapeP : shapeValid [.record, .fixed p.D] raw.shape := by
        simpa [hps] using hsh
      obtain ⟨n, hrawShape⟩ := shapeValid_record_fixed_inv hshapeP
      have hDVraw : ∀ rec ∈ (RawNDArrayValue.int64 raw).recordsAlongBottom
          [.record, .fixed p.D],
        NDArrayDomain.checkRawRecord (env.lookup .here).domain rec := by
        change ∀ rec ∈ (env.lookup .here).value.recordsAlongBottom
              (env.lookup .here).pshape,
            NDArrayDomain.checkRawRecord (env.lookup .here).domain rec at hDV
        rw [hv, hps] at hDV
        exact hDV
      have hLinfRaw : RawNDArray.checkLinfLe p.B raw :=
        normClipNativeParams_raw_checkLinfLe
          (by simpa using hvalid) hshapeP hDVraw hDomEq
      let C : Nat := ((env.lookup (.there .here) : ℤ)).toNat
      have hNormLinf : RawNDArray.checkLinfLe C (raw.l2NormalizeRowsInt64 C) :=
        RawNDArray.checkLinfLe_l2NormalizeRowsInt64_of_rank2_linf
          C p.B n p.D hrawShape (by simpa using hvalid) hLinfRaw
          hg.1 hg.2.1 hg.2.2.2 hC
      have hNormL2 :
          ∀ row ∈ (raw.l2NormalizeRowsInt64 C).splitAxis0,
            RawNDArray.checkL2SqLe C row := by
        intro row hrow
        exact RawNDArray.checkL2SqLe_l2NormalizeRowsInt64_of_rank2_linf
          C p.B n p.D hrawShape (by simpa using hvalid) hLinfRaw
          hg.1 hg.2.1 hg.2.2.2 hC hrow
      subst hw
      unfold l2NormalizeRowsInt64Output
      intro rec hrec
      rw [hv] at hrec
      simp only [RawNDArrayValue.l2NormalizeRowsInt64] at hrec
      rw [hps, RawNDArrayValue.recordsAlongBottom_int64,
          RawNDArray.recordsAlongBottom_record_head] at hrec
      obtain ⟨rawRec, hrawRec, rfl⟩ := List.mem_map.mp hrec
      show NDArrayDomain.checkRawRecord (.int64 (some C) none (some C))
        (RawNDArrayValue.int64 rawRec)
      simp only [NDArrayDomain.checkRawRecord, Option.some.injEq]
      refine ⟨?_, ?_, ?_⟩
      · intro B hB
        subst hB
        exact RawNDArray.checkLinfLe_rows_of_splitAxis0 hNormLinf rawRec hrawRec
      · intro C' h
        cases h
      · intro C' hC'
        subst hC'
        exact hNormL2 rawRec hrawRec
    · -- size
      have ⟨hvalid, hsh_in, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, _hC, hP, _hg, hw⟩ := l2NormalizeRowsInt64Result_ok_inv hres
      let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
      have hv := normClipNativeParams?_value_int64 hP hdtc
      rw [hv] at hvalid hsh_in
      have hps : (env.lookup .here).pshape = [.record, .fixed p.D] :=
        normClipNativeParams?_some hP
      subst hw
      unfold l2NormalizeRowsInt64Output
      have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      unfold PrivNDArray.SizeValid at hsz ⊢
      show recordsCappedBy (env.lookup .here).maxRecords _
      apply recordsCappedBy_of_length_eq hsz
      rw [hv]
      simp only [PrivNDArray.value, PrivNDArrayStorage.value]
      simp only [RawNDArrayValue.l2NormalizeRowsInt64,
                 RawNDArrayValue.recordsAlongBottom_int64, List.length_map]
      have hsh_out : shapeValid (env.lookup .here).pshape
          (raw.l2NormalizeRowsInt64 ((env.lookup (.there .here) : ℤ)).toNat).shape := by
        rw [RawNDArray.l2NormalizeRowsInt64_shape]
        exact hsh_in
      rw [RawNDArray.recordsAlongBottom_length _ _ hsh_out,
          RawNDArray.recordsAlongBottom_length _ _ hsh_in,
          RawNDArray.l2NormalizeRowsInt64_shape]
    · -- provenance
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨_p, _hC, _hP, _hg, hw⟩ := l2NormalizeRowsInt64Result_ok_inv hres
      subst hw
      simp [PrivNDArray.ProvenanceValid,
        PrivNDArray.StorageValid]
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have hvalid_env := hinv.valid
    have hvalid_env' := hinv.valid'
    have ⟨hrawValid, hsh, _, hdtc⟩ := (hvalid_env.metadata (ty := .privNDArray) .here).shape
    have ⟨hrawValid', hsh', _, hdtc'⟩ := (hvalid_env'.metadata (ty := .privNDArray) .here).shape
    have hDV := (hvalid_env.metadata (ty := .privNDArray) .here).domain
    have hDV' := (hvalid_env'.metadata (ty := .privNDArray) .here).domain
    have hctrlH := hctrl.lookup .here
    have hpub_int : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    let C : Nat := ((env.lookup (.there .here) : ℤ)).toNat
    have hpub : ((env.lookup (.there .here) : ℤ)).toNat
              = ((env'.lookup (.there .here) : ℤ)).toNat := by rw [hpub_int]
    simp only [normalizeL2RowsInt64NDArrayImpl] at happly₁ happly₂
    split at happly₁
    rotate_left
    · exact absurd happly₁ (by simp)
    split at happly₂
    rotate_left
    · exact absurd happly₂ (by simp)
    simp only [Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := happly₁; obtain ⟨hres₂, _⟩ := happly₂
    obtain ⟨p, hC, hP, hg, hw⟩ := l2NormalizeRowsInt64Result_ok_inv hres₁
    obtain ⟨p', hC', hP', hg', hw'⟩ := l2NormalizeRowsInt64Result_ok_inv hres₂
    let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
    let raw' : RawNDArray Int64 := (env'.lookup .here).value.toInt64
    have hv := normClipNativeParams?_value_int64 hP hdtc
    have hv' := normClipNativeParams?_value_int64 hP' hdtc'
    rw [hv] at hrawValid hsh
    rw [hv'] at hrawValid' hsh'
    have hps : (env.lookup .here).pshape = [.record, .fixed p.D] :=
      normClipNativeParams?_some hP
    have hps' : (env'.lookup .here).pshape = [.record, .fixed p'.D] :=
      normClipNativeParams?_some hP'
    have hDomEq := normClipNativeParams?_some_domain hP
    have hDomEq' := normClipNativeParams?_some_domain hP'
    have hPeq := normClipNativeParams?_eq_of_controlRel hctrlH
    rw [hP, hP'] at hPeq
    have hpp : p = p' := Option.some.inj hPeq
    subst hpp
    have hshapeP : shapeValid [.record, .fixed p.D] raw.shape := by
      simpa [hps] using hsh
    have hshapeP' : shapeValid [.record, .fixed p.D] raw'.shape := by
      simpa [hps'] using hsh'
    obtain ⟨n, hrawShape⟩ := shapeValid_record_fixed_inv hshapeP
    obtain ⟨n', hrawShape'⟩ := shapeValid_record_fixed_inv hshapeP'
    have hDVraw : ∀ rec ∈ (RawNDArrayValue.int64 raw).recordsAlongBottom
        [.record, .fixed p.D],
      NDArrayDomain.checkRawRecord (env.lookup .here).domain rec := by
      change ∀ rec ∈ (env.lookup .here).value.recordsAlongBottom
            (env.lookup .here).pshape,
          NDArrayDomain.checkRawRecord (env.lookup .here).domain rec at hDV
      rw [hv, hps] at hDV
      exact hDV
    have hDVraw' : ∀ rec ∈ (RawNDArrayValue.int64 raw').recordsAlongBottom
        [.record, .fixed p.D],
      NDArrayDomain.checkRawRecord (env'.lookup .here).domain rec := by
      change ∀ rec ∈ (env'.lookup .here).value.recordsAlongBottom
            (env'.lookup .here).pshape,
          NDArrayDomain.checkRawRecord (env'.lookup .here).domain rec at hDV'
      rw [hv', hps'] at hDV'
      exact hDV'
    have hLinfRaw : RawNDArray.checkLinfLe p.B raw :=
      normClipNativeParams_raw_checkLinfLe
        (by simpa using hrawValid) hshapeP hDVraw hDomEq
    have hLinfRaw' : RawNDArray.checkLinfLe p.B raw' :=
      normClipNativeParams_raw_checkLinfLe
        (by simpa using hrawValid') hshapeP' hDVraw' hDomEq'
    have bridge_D := RawNDArray.l2NormalizeRowsInt64_splitAxis0_eq_map_of_rank2_linf
      C p.B n p.D hrawShape (by simpa using hrawValid) hLinfRaw
      hg.1 hg.2.1 hg.2.2.2 hC
    have hCeq : ((env'.lookup (.there .here) : ℤ)).toNat = C := hpub.symm
    have bridge_D' : (raw'.l2NormalizeRowsInt64 C).splitAxis0 =
        raw'.splitAxis0.map
          (fun row =>
            (row.l2ScaleToRadiusInt64NativeDenom C).l2ClipInt64FloorSlack C [p.D].natProd) := by
      rw [← hCeq]
      exact RawNDArray.l2NormalizeRowsInt64_splitAxis0_eq_map_of_rank2_linf
        ((env'.lookup (.there .here) : ℤ)).toNat p.B n' p.D hrawShape'
        (by simpa using hrawValid') hLinfRaw' hg'.1 hg'.2.1 hg'.2.2.2 hC'
    subst hw; subst hw'
    unfold l2NormalizeRowsInt64Output
    obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    show lcsDist _ _ ≤ (env.lookup .here).bound
    simp only [PrivNDArray.records, PrivNDArrayStorage.records]
    rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hctrlH.1.symm,
        hps,
        show ((env'.lookup (.there .here) : ℤ)).toNat
           = ((env.lookup (.there .here) : ℤ)).toNat from hpub.symm,
        hv, hv']
    simp only [RawNDArrayValue.l2NormalizeRowsInt64]
    rw [RawNDArrayValue.recordsAlongBottom_int64,
        RawNDArray.recordsAlongBottom_record_head,
        bridge_D,
        RawNDArrayValue.recordsAlongBottom_int64,
        RawNDArray.recordsAlongBottom_record_head,
        bridge_D',
        List.map_map, List.map_map]
    have hrec := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
      (env.lookup .here) (by rw [hv]; rfl)
    have hrec' := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
      (env'.lookup .here) (by rw [hv']; rfl)
    rw [hv, hps, RawNDArrayValue.recordsAlongBottom_int64,
      RawNDArray.recordsAlongBottom_record_head] at hrec
    rw [hv', hps', RawNDArrayValue.recordsAlongBottom_int64,
      RawNDArray.recordsAlongBottom_record_head] at hrec'
    exact (by
      simpa [Function.comp, liftMapRowsInt64, hrec, hrec'] using
        (lcsDist_map_le
          (liftMapRowsInt64
            (fun row =>
              (row.l2ScaleToRadiusInt64NativeDenom C).l2ClipInt64FloorSlack C [p.D].natProd))
          (env.lookup .here).records
          (env'.lookup .here).records).trans hdist)
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have hvalid_env := hinv.valid
    have hvalid_env' := hinv.valid'
    have ⟨hrawValid, hsh, _, hdtc⟩ := (hvalid_env.metadata (ty := .privNDArray) .here).shape
    have ⟨hrawValid', hsh', _, hdtc'⟩ := (hvalid_env'.metadata (ty := .privNDArray) .here).shape
    have hDV := (hvalid_env.metadata (ty := .privNDArray) .here).domain
    have hDV' := (hvalid_env'.metadata (ty := .privNDArray) .here).domain
    have hctrlH := hctrl.lookup .here
    have hpub_int : (env.lookup (.there .here) : ℤ) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    let C : Nat := ((env.lookup (.there .here) : ℤ)).toNat
    have hpub : ((env.lookup (.there .here) : ℤ)).toNat
              = ((env'.lookup (.there .here) : ℤ)).toNat := by rw [hpub_int]
    simp only [normalizeL2RowsInt64NDArrayImpl] at h₁ h₂
    split at h₁
    rotate_left
    · exact absurd h₁ (by simp)
    split at h₂
    rotate_left
    · exact absurd h₂ (by simp)
    simp only [Prod.mk.injEq] at h₁ h₂
    obtain ⟨hres₁, hc₁⟩ := h₁; obtain ⟨hres₂, hc₂⟩ := h₂
    cases hc₁; cases hc₂
    obtain ⟨p, hC, hP, hg, hw⟩ := l2NormalizeRowsInt64Result_ok_inv hres₁
    obtain ⟨p', hC', hP', hg', hw'⟩ := l2NormalizeRowsInt64Result_ok_inv hres₂
    let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
    let raw' : RawNDArray Int64 := (env'.lookup .here).value.toInt64
    have hv := normClipNativeParams?_value_int64 hP hdtc
    have hv' := normClipNativeParams?_value_int64 hP' hdtc'
    rw [hv] at hrawValid hsh
    rw [hv'] at hrawValid' hsh'
    have hps : (env.lookup .here).pshape = [.record, .fixed p.D] :=
      normClipNativeParams?_some hP
    have hps' : (env'.lookup .here).pshape = [.record, .fixed p'.D] :=
      normClipNativeParams?_some hP'
    have hDomEq := normClipNativeParams?_some_domain hP
    have hDomEq' := normClipNativeParams?_some_domain hP'
    have hPeq := normClipNativeParams?_eq_of_controlRel hctrlH
    rw [hP, hP'] at hPeq
    have hpp : p = p' := Option.some.inj hPeq
    subst hpp
    have hshapeP : shapeValid [.record, .fixed p.D] raw.shape := by
      simpa [hps] using hsh
    have hshapeP' : shapeValid [.record, .fixed p.D] raw'.shape := by
      simpa [hps'] using hsh'
    obtain ⟨n, hrawShape⟩ := shapeValid_record_fixed_inv hshapeP
    obtain ⟨n', hrawShape'⟩ := shapeValid_record_fixed_inv hshapeP'
    have hDVraw : ∀ rec ∈ (RawNDArrayValue.int64 raw).recordsAlongBottom
        [.record, .fixed p.D],
      NDArrayDomain.checkRawRecord (env.lookup .here).domain rec := by
      change ∀ rec ∈ (env.lookup .here).value.recordsAlongBottom
            (env.lookup .here).pshape,
          NDArrayDomain.checkRawRecord (env.lookup .here).domain rec at hDV
      rw [hv, hps] at hDV
      exact hDV
    have hDVraw' : ∀ rec ∈ (RawNDArrayValue.int64 raw').recordsAlongBottom
        [.record, .fixed p.D],
      NDArrayDomain.checkRawRecord (env'.lookup .here).domain rec := by
      change ∀ rec ∈ (env'.lookup .here).value.recordsAlongBottom
            (env'.lookup .here).pshape,
          NDArrayDomain.checkRawRecord (env'.lookup .here).domain rec at hDV'
      rw [hv', hps'] at hDV'
      exact hDV'
    have hLinfRaw : RawNDArray.checkLinfLe p.B raw :=
      normClipNativeParams_raw_checkLinfLe
        (by simpa using hrawValid) hshapeP hDVraw hDomEq
    have hLinfRaw' : RawNDArray.checkLinfLe p.B raw' :=
      normClipNativeParams_raw_checkLinfLe
        (by simpa using hrawValid') hshapeP' hDVraw' hDomEq'
    have bridge_D := RawNDArray.l2NormalizeRowsInt64_splitAxis0_eq_map_of_rank2_linf
      C p.B n p.D hrawShape (by simpa using hrawValid) hLinfRaw
      hg.1 hg.2.1 hg.2.2.2 hC
    have hCeq : ((env'.lookup (.there .here) : ℤ)).toNat = C := hpub.symm
    have bridge_D' : (raw'.l2NormalizeRowsInt64 C).splitAxis0 =
        raw'.splitAxis0.map
          (fun row =>
            (row.l2ScaleToRadiusInt64NativeDenom C).l2ClipInt64FloorSlack C [p.D].natProd) := by
      rw [← hCeq]
      exact RawNDArray.l2NormalizeRowsInt64_splitAxis0_eq_map_of_rank2_linf
        ((env'.lookup (.there .here) : ℤ)).toNat p.B n' p.D hrawShape'
        (by simpa using hrawValid') hLinfRaw' hg'.1 hg'.2.1 hg'.2.2.2 hC'
    subst hw; subst hw'
    unfold l2NormalizeRowsInt64Output
    refine alignPreserved hinv.sourceAlign .here
      .privNDArray .privNDArray
      (liftMapRowsInt64
        (fun row =>
          (row.l2ScaleToRadiusInt64NativeDenom C).l2ClipInt64FloorSlack C [p.D].natProd))
      rfl rfl ?_hcr ?_hcr'
      (Nat.le_refl _) rfl
      (fun xs ys => lcsDist_map_le _ _ _)
      (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
        simp [RecordMetricSpec.UserMapCoherentOn])
      (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
        simp [RecordMetricSpec.UserMetadataCoherent])
      hmono trivial
    case _hcr =>
      simp only [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [hv, hps]
      simp only [RawNDArrayValue.l2NormalizeRowsInt64]
      rw [RawNDArrayValue.recordsAlongBottom_int64,
          RawNDArray.recordsAlongBottom_record_head,
          bridge_D]
      simp only [List.map_map]
      have hrec := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
        (env.lookup .here) (by rw [hv]; rfl)
      rw [hv, hps, RawNDArrayValue.recordsAlongBottom_int64,
        RawNDArray.recordsAlongBottom_record_head] at hrec
      simpa [PrivNDArray.records, PrivNDArrayStorage.records, hps,
        Function.comp, liftMapRowsInt64] using
        (congrArg
          (List.map (liftMapRowsInt64
            (fun row =>
              (row.l2ScaleToRadiusInt64NativeDenom C).l2ClipInt64FloorSlack C [p.D].natProd)))
          hrec).symm
    case _hcr' =>
      simp only [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [hv', hps', hCeq]
      simp only [RawNDArrayValue.l2NormalizeRowsInt64]
      rw [RawNDArrayValue.recordsAlongBottom_int64,
          RawNDArray.recordsAlongBottom_record_head,
          bridge_D']
      simp only [List.map_map]
      have hrec := PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
        (env'.lookup .here) (by rw [hv']; rfl)
      rw [hv', hps', RawNDArrayValue.recordsAlongBottom_int64,
        RawNDArray.recordsAlongBottom_record_head] at hrec
      simpa [PrivNDArray.records, PrivNDArrayStorage.records, hps',
        Function.comp, liftMapRowsInt64] using
        (congrArg
          (List.map (liftMapRowsInt64
            (fun row =>
              (row.l2ScaleToRadiusInt64NativeDenom C).l2ClipInt64FloorSlack C [p.D].natProd)))
          hrec).symm)

theorem normalizeInt64LatticeScaleKOption_eq_of_controlRel
    {v v' : PrivNDArray}
    (hc : ControlRel .privNDArray v v') :
    normalizeInt64LatticeScaleKOption v =
      normalizeInt64LatticeScaleKOption v' := by
  unfold normalizeInt64LatticeScaleKOption
  rw [normClipNativeParams?_eq_of_controlRel hc,
    PrivNDArray.ControlRel.maxRecords_eq hc]

def normalizeL2Int64LatticeScaleKNDArrayRuleSound :
    RuleSoundness normalizeL2Int64LatticeScaleKNDArrayImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hK := normalizeInt64LatticeScaleKOption_eq_of_controlRel
      (ctx.control.lookup .here)
    dsimp [normalizeL2Int64LatticeScaleKNDArrayImpl, RuleImpl,
      normalizeInt64LatticeScaleKResult]
    rw [hK]
    cases normalizeInt64LatticeScaleKOption (env'.lookup .here) <;>
      simp [ResultControlRel]
    )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intros
    trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

theorem normalizeInt64L1LatticeScaleKOption_eq_of_controlRel
    {v v' : PrivNDArray}
    (hc : ControlRel .privNDArray v v') :
    normalizeInt64L1LatticeScaleKOption v =
      normalizeInt64L1LatticeScaleKOption v' := by
  unfold normalizeInt64L1LatticeScaleKOption
  rw [normClipNativeParams?_eq_of_controlRel hc,
    PrivNDArray.ControlRel.maxRecords_eq hc]

def normalizeL1Int64LatticeScaleKNDArrayRuleSound :
    RuleSoundness normalizeL1Int64LatticeScaleKNDArrayImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hK := normalizeInt64L1LatticeScaleKOption_eq_of_controlRel
      (ctx.control.lookup .here)
    dsimp [normalizeL1Int64LatticeScaleKNDArrayImpl, RuleImpl,
      normalizeInt64L1LatticeScaleKResult]
    rw [hK]
    cases normalizeInt64L1LatticeScaleKOption (env'.lookup .here) <;>
      simp [ResultControlRel]
    )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intros
    trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

end PrivJail
