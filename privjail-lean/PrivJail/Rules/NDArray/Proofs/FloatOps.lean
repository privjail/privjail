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

import PrivJail.Rules.NDArray.Impls.FloatOps
import PrivJail.Rules.NDArray.Proofs.Reductions

noncomputable section

namespace PrivJail

/-! NDArray private/public matmul, row reductions, and float nonlinear-operation proofs. -/

@[reducible] def liftSubKeepdimFloat64 (D : ℕ) :
    RawNDArrayValue → RawNDArrayValue → RawNDArrayValue
  | .float64 row, .float64 offsets =>
      .float64 (RawNDArray.singleRowSubKeepdimFloat D row offsets)
  | v, _ => v

@[reducible] def liftDivKeepdimFloat64 (D : ℕ) :
    RawNDArrayValue → RawNDArrayValue → RawNDArrayValue
  | .float64 row, .float64 denoms =>
      .float64 (RawNDArray.singleRowDivKeepdimFloat D row denoms)
  | v, _ => v

theorem recordsAlongBottom_subByRowsKeepdimsFloat_recordHead
    {B D : ℕ} (a rows : RawNDArray Float)
    (hash : a.shape = [B, D]) (_hrowsh : rows.shape = [B, 1]) :
    (RawNDArrayValue.float64
        (RawNDArray.subByRowsKeepdimsFloat a rows)).recordsAlongBottom
        (.record :: [.fixed D])
      = List.zipWith (liftSubKeepdimFloat64 D)
          ((RawNDArrayValue.float64 a).recordsAlongBottom
              (.record :: [.fixed D]))
          ((RawNDArrayValue.float64 rows).recordsAlongBottom
              (.record :: [.fixed 1])) := by
  rw [RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.recordsAlongBottom_record_head]
  unfold RawNDArray.subByRowsKeepdimsFloat
  rw [show (a.shape[1]?).getD 0 = D from by rw [hash]; rfl]
  rw [RawNDArray.mapAxis0Binary_splitAxis0 D
        (RawNDArray.singleRowSubKeepdimFloat D) a rows
        (fun ra rb => RawNDArray.singleRowSubKeepdimFloat_data_length D ra rb)
        (fun ra rb => RawNDArray.singleRowSubKeepdimFloat_shape D ra rb)]
  apply List.ext_getElem
  · simp [List.length_zipWith]
  · intro i hi _
    simp only [List.getElem_map, List.getElem_zipWith,
      liftSubKeepdimFloat64]

theorem recordsAlongBottom_divByRowsKeepdimsFloat_recordHead
    {B D : ℕ} (a rows : RawNDArray Float)
    (hash : a.shape = [B, D]) (_hrowsh : rows.shape = [B, 1]) :
    (RawNDArrayValue.float64
        (RawNDArray.divByRowsKeepdimsFloat a rows)).recordsAlongBottom
        (.record :: [.fixed D])
      = List.zipWith (liftDivKeepdimFloat64 D)
          ((RawNDArrayValue.float64 a).recordsAlongBottom
              (.record :: [.fixed D]))
          ((RawNDArrayValue.float64 rows).recordsAlongBottom
              (.record :: [.fixed 1])) := by
  rw [RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.recordsAlongBottom_record_head]
  unfold RawNDArray.divByRowsKeepdimsFloat
  rw [show (a.shape[1]?).getD 0 = D from by rw [hash]; rfl]
  rw [RawNDArray.mapAxis0Binary_splitAxis0 D
        (RawNDArray.singleRowDivKeepdimFloat D) a rows
        (fun ra rb => RawNDArray.singleRowDivKeepdimFloat_data_length D ra rb)
        (fun ra rb => RawNDArray.singleRowDivKeepdimFloat_shape D ra rb)]
  apply List.ext_getElem
  · simp [List.length_zipWith]
  · intro i hi _
    simp only [List.getElem_map, List.getElem_zipWith,
      liftDivKeepdimFloat64]

theorem matMulFloatParams?_eq_of_controlRel {v v' : PrivNDArray}
    {w : RawNDArray Float}
    (hc : ControlRel .privNDArray v v') :
    matMulFloatParams? v w = matMulFloatParams? v' w := by
  unfold matMulFloatParams?
  rw [hc.1]

theorem matMulFloatParams?_some {v : PrivNDArray} {w : RawNDArray Float}
    {p : MatMulFloatParams}
    (h : matMulFloatParams? v w = some p) :
    v.pshape = [.record, .fixed p.D] ∧ w.shape = [p.D, p.M] := by
  cases hps : v.pshape with
  | nil => simp [matMulFloatParams?, hps] at h
  | cons d rest =>
      cases d with
      | fixed _ => simp [matMulFloatParams?, hps] at h
      | record =>
          cases rest with
          | nil => simp [matMulFloatParams?, hps] at h
          | cons d2 rest2 =>
              cases d2 with
              | record => simp [matMulFloatParams?, hps] at h
              | fixed D =>
                  cases rest2 with
                  | cons _ _ => simp [matMulFloatParams?, hps] at h
                  | nil =>
                      cases hw : w.shape with
                      | nil => simp [matMulFloatParams?, hps, hw] at h
                      | cons d0 wrest =>
                          cases wrest with
                          | nil => simp [matMulFloatParams?, hps, hw] at h
                          | cons M wrest2 =>
                              cases wrest2 with
                              | cons _ _ =>
                                  simp [matMulFloatParams?, hps, hw] at h
                              | nil =>
                                  by_cases hd : d0 = D
                                  · subst hd
                                    simp [matMulFloatParams?, hps, hw] at h
                                    cases h
                                    exact ⟨rfl, rfl⟩
                                  · simp [matMulFloatParams?, hps, hw, hd] at h

structure MatMulFloatOk (v : PrivNDArray) (w : RawNDArray Float)
    (out : PrivNDArray) : Type where
  p : MatMulFloatParams
  hP : matMulFloatParams? v w = some p
  finite : Bool
  linf : Option Float
  l1 : Option Float
  l2 : Option Float
  hdom : v.domain = .float64 finite linf l1 l2
  hOut : out = { storage := .plain (v.value.matMulRowsFloat w),
                 pshape := [.record, .fixed p.M],
                 align := v.align,
                 bound := v.bound,
                 domain := .float64 false none none none,
                 maxRecords := v.maxRecords }

def matMulFloatNDArrayResult_ok_inv {v : PrivNDArray} {w : RawNDArray Float}
    {out : PrivNDArray}
    (h : matMulFloatNDArrayResult v w = .ok out) : MatMulFloatOk v w out := by
  unfold matMulFloatNDArrayResult at h
  cases hP : matMulFloatParams? v w with
  | none => rw [hP] at h; cases h
  | some p =>
      rw [hP] at h
      dsimp only at h
      cases hdom : v.domain with
      | int64 _ _ _ => rw [hdom] at h; cases h
      | uint64 _ => rw [hdom] at h; cases h
      | float64 finite linf l1 l2 =>
          rw [hdom] at h
          cases h
          exact ⟨p, hP, finite, linf, l1, l2, hdom, rfl⟩

/-- The matmul kernel as a row-image map, instantiated at the params
    (`(w.shape[1]?).getD 0 = p.M` under `w.shape = [p.D, p.M]`). -/
theorem matMulRowsFloat_M {w : RawNDArray Float} {p : MatMulFloatParams}
    (hw : w.shape = [p.D, p.M]) :
    (w.shape[1]?).getD 0 = p.M := by
  rw [hw]; rfl

def matMulFloat64NDArrayRuleSound :
    RuleSoundness matMulFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [matMulFloat64NDArrayImpl, RuleImpl])
  control_sound := control_sound_same_counter (by
    intro env c
    dsimp only [matMulFloat64NDArrayImpl, RuleImpl]) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    have hc := hctrl_cs.lookup .here
    obtain ⟨hps, ha, hd, hb, hmr⟩ := hc
    have hW : (env.lookup (.there .here) : RawNDArray Float)
        = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    have hPeq := matMulFloatParams?_eq_of_controlRel
      (w := env.lookup (.there .here)) (hctrl_cs.lookup .here)
    show ResultControlRel _ (matMulFloat64NDArrayImpl env c).1
      (matMulFloat64NDArrayImpl env' c).1
    dsimp only [matMulFloat64NDArrayImpl, RuleImpl]
    rw [← hW]
    unfold matMulFloatNDArrayResult
    cases hP : matMulFloatParams? (env.lookup .here) (env.lookup (.there .here)) with
    | none =>
        have hP' : matMulFloatParams? (env'.lookup .here)
            (env.lookup (.there .here)) = none := hPeq ▸ hP
        rw [hP']
        exact (rfl : PrivJailError.shapeMismatch = PrivJailError.shapeMismatch)
    | some p =>
        have hP' : matMulFloatParams? (env'.lookup .here)
            (env.lookup (.there .here)) = some p := hPeq ▸ hP
        rw [hP']
        dsimp only
        cases hdom : (env.lookup .here).domain with
        | float64 finite linf l1 l2 =>
            have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
              rw [← hd]; exact hdom
            rw [hdom']
            exact ⟨rfl, ha, rfl, hb, hmr.1, trivial⟩
        | int64 linf l1 l2 =>
            have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
              rw [← hd]; exact hdom
            rw [hdom']
            exact (rfl : PrivJailError.domainMismatch = PrivJailError.domainMismatch)
        | uint64 linf =>
            have hdom' : (env'.lookup .here).domain = .uint64 linf := by
              rw [← hd]; exact hdom
            rw [hdom']
            exact (rfl : PrivJailError.domainMismatch = PrivJailError.domainMismatch)
    )
  metadata_sound := by
    intro env w c c' envVal happly
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- shape
      have ⟨hvalid, hsh, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      dsimp only [matMulFloat64NDArrayImpl, RuleImpl] at happly
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, hP, finite, linf, l1, l2, hdom, hw⟩ :=
        matMulFloatNDArrayResult_ok_inv hres
      obtain ⟨hpsv, hwsh⟩ := matMulFloatParams?_some hP
      let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
      have hv : (env.lookup .here).value = .float64 raw :=
        RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
          rw [hdtc, hdom]; rfl)
      rw [hv] at hvalid hsh
      simp only [RawNDArrayValue.shape_float64] at hsh
      rw [hpsv] at hsh
      obtain ⟨N, D₀, hshape⟩ := shapeValid_rank2_eq hsh
      subst hw
      refine ⟨?_, ?_, ?_, rfl⟩
      · rw [hv]
        show (RawNDArrayValue.float64 (RawNDArray.matMulRowsFloat _ raw)).Valid
        simp only [RawNDArrayValue.Valid]
        unfold RawNDArray.matMulRowsFloat
        exact RawNDArray.mapAxis0_valid _ _ hshape
          (fun r => RawNDArray.vecMatFloat_data_length _ r)
      · rw [hv]
        simp only [RawNDArrayValue.matMulRowsFloat]
        show shapeValid [.record, .fixed p.M]
          (RawNDArray.matMulRowsFloat _ raw).shape
        unfold RawNDArray.matMulRowsFloat
        rw [RawNDArray.mapAxis0_shape _ _ hshape,
            matMulRowsFloat_M hwsh]
        exact ⟨rfl, trivial⟩
      · show hasOneRecordAxis [.record, .fixed p.M]
        simp [hasOneRecordAxis]
    · -- domain: claim-free output
      dsimp only [matMulFloat64NDArrayImpl, RuleImpl] at happly
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, hP, finite, linf, l1, l2, hdom, hw⟩ :=
        matMulFloatNDArrayResult_ok_inv hres
      subst hw
      intro rec hrec
      exact NDArrayDomain.checkRawRecord_top_float64
        (RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec)
    · -- size: matmul preserves record-axis count (output shape[0] = N = input shape[0])
      have ⟨_, hsh_in, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      dsimp only [matMulFloat64NDArrayImpl, RuleImpl] at happly
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, hP, finite, linf, l1, l2, hdom, hw⟩ :=
        matMulFloatNDArrayResult_ok_inv hres
      obtain ⟨hpsv, hwsh⟩ := matMulFloatParams?_some hP
      let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
      have hv : (env.lookup .here).value = .float64 raw :=
        RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
          rw [hdtc, hdom]; rfl)
      rw [hv] at hsh_in
      simp only [RawNDArrayValue.shape_float64] at hsh_in
      have hsh_in_raw : shapeValid (env.lookup .here).pshape raw.shape := hsh_in
      have hsh_in_p : shapeValid [.record, .fixed p.D] raw.shape := hpsv ▸ hsh_in_raw
      obtain ⟨N, D₀, hraw_sh⟩ := shapeValid_rank2_eq hsh_in_p
      subst hw
      have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      unfold PrivNDArray.SizeValid at hsz ⊢
      rw [hv] at hsz
      show recordsCappedBy (env.lookup .here).maxRecords _
      rw [hv]
      simp only [PrivNDArray.value, PrivNDArrayStorage.value]
      simp only [RawNDArrayValue.matMulRowsFloat]
      apply recordsCappedBy_of_length_eq hsz
      have hsh_out : shapeValid [.record, .fixed p.M]
          (RawNDArray.matMulRowsFloat (env.lookup (.there .here)) raw).shape := by
        unfold RawNDArray.matMulRowsFloat
        rw [RawNDArray.mapAxis0_shape _ _ hraw_sh, matMulRowsFloat_M hwsh]
        exact ⟨rfl, trivial⟩
      simp only [RawNDArrayValue.recordsAlongBottom_float64, List.length_map]
      rw [RawNDArray.recordsAlongBottom_length _ _ hsh_out,
          RawNDArray.recordsAlongBottom_length _ _ hsh_in_raw, hpsv]
      show recordCount [.record, .fixed p.M]
            (RawNDArray.matMulRowsFloat (env.lookup (.there .here)) raw).shape =
           recordCount [.record, .fixed p.D] raw.shape
      unfold RawNDArray.matMulRowsFloat
      rw [RawNDArray.mapAxis0_shape _ _ hraw_sh, hraw_sh]
      rfl
    · -- Plain float matmul materializes plain storage, so it does not
      -- preserve integer-lattice provenance.
      dsimp only [matMulFloat64NDArrayImpl, RuleImpl] at happly
      simp only [Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨p, hP, finite, linf, l1, l2, hdom, hw⟩ :=
        matMulFloatNDArrayResult_ok_inv hres
      subst hw
      simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have ⟨hvalid₀, hsh₀, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨hvalid₀', hsh₀', _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    obtain ⟨hps, _, _, _, _⟩ := hctrl.lookup .here
    have hW : (env.lookup (.there .here) : RawNDArray Float)
        = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [matMulFloat64NDArrayImpl, RuleImpl] at happly₁ happly₂
    simp only [Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := happly₁
    obtain ⟨hres₂, _⟩ := happly₂
    rw [← hW] at hres₂
    obtain ⟨p, hP, finite, linf, l1, l2, hdom, hw⟩ :=
      matMulFloatNDArrayResult_ok_inv hres₁
    obtain ⟨p', hP', finite', linf', l1', l2', hdom', hw'⟩ :=
      matMulFloatNDArrayResult_ok_inv hres₂
    obtain ⟨hpsv, hwsh⟩ := matMulFloatParams?_some hP
    obtain ⟨hpsv', hwsh'⟩ := matMulFloatParams?_some hP'
    have hPeq := matMulFloatParams?_eq_of_controlRel
      (w := env.lookup (.there .here)) (hctrl.lookup .here)
    rw [hP, hP'] at hPeq
    have hpp : p = p' := Option.some.inj hPeq
    subst hpp
    let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
    let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
    have hv : (env.lookup .here).value = .float64 raw :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc, hdom]; rfl)
    have hv' : (env'.lookup .here).value = .float64 raw' :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc', hdom']; rfl)
    rw [hv] at hvalid₀ hsh₀
    rw [hv'] at hvalid₀' hsh₀'
    simp only [RawNDArrayValue.shape_float64] at hsh₀ hsh₀'
    rw [hpsv] at hsh₀
    rw [hpsv'] at hsh₀'
    obtain ⟨N, D₀, hshape⟩ := shapeValid_rank2_eq hsh₀
    obtain ⟨N', D₀', hshape'⟩ := shapeValid_rank2_eq hsh₀'
    subst hw; subst hw'
    obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    rw [hv, hv']
    simp only [RawNDArrayValue.matMulRowsFloat]
    show lcsDist
      ((RawNDArrayValue.float64 (RawNDArray.matMulRowsFloat
          (env.lookup (.there .here)) raw)).recordsAlongBottom
        [.record, .fixed p.M])
      ((RawNDArrayValue.float64 (RawNDArray.matMulRowsFloat
          (env.lookup (.there .here)) raw')).recordsAlongBottom
        [.record, .fixed p.M])
      ≤ (env.lookup .here).bound
    unfold RawNDArray.matMulRowsFloat
    rw [show ([.record, .fixed p.M] : PrivShape)
          = .record :: [.fixed p.M] from rfl]
    rw [show ((env.lookup (.there .here)).shape[1]?).getD 0 = p.M from
          matMulRowsFloat_M hwsh]
    rw [recordsAlongBottom_mapAxis0_float64_recordHead p.M [.fixed p.D] _ hshape
          (fun r => by
            rw [show (RawNDArray.vecMatFloat (env.lookup (.there .here)) r).data.length
                  = ((env.lookup (.there .here)).shape[1]?).getD 0 from
                RawNDArray.vecMatFloat_data_length _ r,
              matMulRowsFloat_M hwsh])
          (fun r => by
            rw [show (RawNDArray.vecMatFloat (env.lookup (.there .here)) r).shape
                  = [((env.lookup (.there .here)).shape[1]?).getD 0] from rfl,
              matMulRowsFloat_M hwsh]),
        recordsAlongBottom_mapAxis0_float64_recordHead p.M [.fixed p.D] _ hshape'
          (fun r => by
            rw [show (RawNDArray.vecMatFloat (env.lookup (.there .here)) r).data.length
                  = ((env.lookup (.there .here)).shape[1]?).getD 0 from
                RawNDArray.vecMatFloat_data_length _ r,
              matMulRowsFloat_M hwsh])
          (fun r => by
            rw [show (RawNDArray.vecMatFloat (env.lookup (.there .here)) r).shape
                  = [((env.lookup (.there .here)).shape[1]?).getD 0] from rfl,
              matMulRowsFloat_M hwsh])]
    rw [show ((.record : PrivDim) :: [.fixed p.D] : PrivShape)
          = (env.lookup .here).pshape from hpsv.symm,
        show (RawNDArrayValue.float64 raw) = (env.lookup .here).value from hv.symm,
        show (RawNDArrayValue.float64 raw') = (env'.lookup .here).value from hv'.symm]
    have hrec := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
      (env.lookup .here)
    have hrec' := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
      (env'.lookup .here)
    rw [show (env'.lookup .here).pshape =
      (env.lookup .here).pshape from hps.symm] at hrec'
    rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
      (PrivNDArray.ControlRel.storage_eq (hctrl.lookup (ty := .privNDArray) .here))] at hrec'
    rw [hrec, hrec', List.map_map, List.map_map]
    exact (lcsDist_map_le _ _ _).trans hdist
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have ⟨hvalid₀, hsh₀, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨hvalid₀', hsh₀', _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hW : (env.lookup (.there .here) : RawNDArray Float)
        = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [matMulFloat64NDArrayImpl, RuleImpl] at h₁ h₂
    simp only [Prod.mk.injEq] at h₁ h₂
    obtain ⟨hres₁, hc₁⟩ := h₁
    obtain ⟨hres₂, hc₂⟩ := h₂
    cases hc₁; cases hc₂
    rw [← hW] at hres₂
    obtain ⟨p, hP, finite, linf, l1, l2, hdom, hw⟩ :=
      matMulFloatNDArrayResult_ok_inv hres₁
    obtain ⟨p', hP', finite', linf', l1', l2', hdom', hw'⟩ :=
      matMulFloatNDArrayResult_ok_inv hres₂
    obtain ⟨hpsv, hwsh⟩ := matMulFloatParams?_some hP
    obtain ⟨hpsv', hwsh'⟩ := matMulFloatParams?_some hP'
    have hPeq := matMulFloatParams?_eq_of_controlRel
      (w := env.lookup (.there .here)) (hctrl.lookup .here)
    rw [hP, hP'] at hPeq
    have hpp : p = p' := Option.some.inj hPeq
    subst hpp
    let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
    let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
    have hv : (env.lookup .here).value = .float64 raw :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc, hdom]; rfl)
    have hv' : (env'.lookup .here).value = .float64 raw' :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc', hdom']; rfl)
    rw [hv] at hvalid₀ hsh₀
    rw [hv'] at hvalid₀' hsh₀'
    simp only [RawNDArrayValue.shape_float64] at hsh₀ hsh₀'
    rw [hpsv] at hsh₀
    rw [hpsv'] at hsh₀'
    obtain ⟨N, D₀, hshape⟩ := shapeValid_rank2_eq hsh₀
    obtain ⟨N', D₀', hshape'⟩ := shapeValid_rank2_eq hsh₀'
    subst hw; subst hw'
    refine alignPreserved hinv.sourceAlign .here
      .privNDArray .privNDArray
      (fun r =>
        liftFloat64Buf (RawNDArray.vecMatFloat (env.lookup (.there .here)))
          ((env.lookup .here).storage.valueRecord r))
      rfl rfl ?_hcr ?_hcr'
      (Nat.le_refl _) rfl
      (fun xs ys => lcsDist_map_le _ _ _)
      (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
        simp [RecordMetricSpec.UserMapCoherentOn])
      (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
        simp [RecordMetricSpec.UserMetadataCoherent])
      hmono trivial
    case _hcr =>
      change (RawNDArrayValue.float64
          (RawNDArray.matMulRowsFloat (env.lookup (.there .here)) raw)).recordsAlongBottom
            [.record, .fixed p.M] =
        List.map
          (fun r =>
            liftFloat64Buf (RawNDArray.vecMatFloat (env.lookup (.there .here)))
              ((env.lookup .here).storage.valueRecord r))
          (env.lookup .here).records
      unfold RawNDArray.matMulRowsFloat
      rw [show ((env.lookup (.there .here)).shape[1]?).getD 0 = p.M from
            matMulRowsFloat_M hwsh]
      rw [show ([.record, .fixed p.M] : PrivShape)
            = .record :: [.fixed p.M] from rfl]
      rw [recordsAlongBottom_mapAxis0_float64_recordHead p.M [.fixed p.D] _ hshape
            (fun r => by
              rw [show (RawNDArray.vecMatFloat (env.lookup (.there .here)) r).data.length
                    = ((env.lookup (.there .here)).shape[1]?).getD 0 from
                  RawNDArray.vecMatFloat_data_length _ r,
                matMulRowsFloat_M hwsh])
            (fun r => by
              rw [show (RawNDArray.vecMatFloat (env.lookup (.there .here)) r).shape
                    = [((env.lookup (.there .here)).shape[1]?).getD 0] from rfl,
                matMulRowsFloat_M hwsh])]
      rw [show ((.record : PrivDim) :: [.fixed p.D] : PrivShape)
            = (env.lookup .here).pshape from hpsv.symm,
          show (RawNDArrayValue.float64 raw) = (env.lookup .here).value from hv.symm]
      have hrec := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env.lookup .here)
      rw [hrec, List.map_map]
      simp [Function.comp_def]
    case _hcr' =>
      change (RawNDArrayValue.float64
          (RawNDArray.matMulRowsFloat (env.lookup (.there .here)) raw')).recordsAlongBottom
            [.record, .fixed p.M] =
        List.map
          (fun r =>
            liftFloat64Buf (RawNDArray.vecMatFloat (env.lookup (.there .here)))
              ((env.lookup .here).storage.valueRecord r))
          (env'.lookup .here).records
      unfold RawNDArray.matMulRowsFloat
      rw [show ((env.lookup (.there .here)).shape[1]?).getD 0 = p.M from
            matMulRowsFloat_M hwsh]
      rw [show ([.record, .fixed p.M] : PrivShape)
            = .record :: [.fixed p.M] from rfl]
      rw [recordsAlongBottom_mapAxis0_float64_recordHead p.M [.fixed p.D] _ hshape'
            (fun r => by
              rw [show (RawNDArray.vecMatFloat (env.lookup (.there .here)) r).data.length
                    = ((env.lookup (.there .here)).shape[1]?).getD 0 from
                  RawNDArray.vecMatFloat_data_length _ r,
                matMulRowsFloat_M hwsh])
            (fun r => by
              rw [show (RawNDArray.vecMatFloat (env.lookup (.there .here)) r).shape
                    = [((env.lookup (.there .here)).shape[1]?).getD 0] from rfl,
                matMulRowsFloat_M hwsh])]
      rw [show ((.record : PrivDim) :: [.fixed p.D] : PrivShape)
            = (env'.lookup .here).pshape from hpsv'.symm,
          show (RawNDArrayValue.float64 raw') = (env'.lookup .here).value from hv'.symm]
      have hrec := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env'.lookup .here)
      rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup (ty := .privNDArray) .here))] at hrec
      rw [hrec, List.map_map]
      simp [Function.comp_def])

private theorem rowKeepdimsFloatParams?_some {allowEmpty : Bool}
    {v : PrivNDArray} {D : ℕ}
    (h : rowKeepdimsFloatParams? allowEmpty v = some D) :
    v.pshape = [.record, .fixed D] := by
  unfold rowKeepdimsFloatParams? at h
  revert h
  cases v.pshape with
  | nil => simp
  | cons d1 r1 =>
      cases d1 with
      | fixed _ => simp
      | record =>
          cases r1 with
          | nil => simp
          | cons d2 r2 =>
              cases d2 with
              | record => simp
              | fixed k =>
                  cases r2 with
                  | cons _ _ => simp
                  | nil =>
                      by_cases hzero : k = 0
                      · by_cases hallow : allowEmpty <;> simp [hzero, hallow]
                      · simp [hzero]

private theorem rowKeepdimsFloatParams?_eq_of_controlRel
    (allowEmpty : Bool)
    {v v' : PrivNDArray}
    (hc : ControlRel .privNDArray v v') :
    rowKeepdimsFloatParams? allowEmpty v =
      rowKeepdimsFloatParams? allowEmpty v' := by
  unfold rowKeepdimsFloatParams?
  rw [hc.1]

structure RowKeepdimsFloatOk
    (allowEmpty : Bool)
    (valueKernel : RawNDArrayValue → RawNDArrayValue)
    (v : PrivNDArray) (out : PrivNDArray) : Type where
  D : ℕ
  finite : Bool
  linf : Option Float
  l1 : Option Float
  l2 : Option Float
  hP : rowKeepdimsFloatParams? allowEmpty v = some D
  hdom : v.domain = .float64 finite linf l1 l2
  hOut : out = { storage := .plain (valueKernel v.value),
                 pshape := [.record, .fixed 1],
                 align := v.align,
                 bound := v.bound,
                 domain := .float64 false none none none,
                 maxRecords := v.maxRecords }

def rowKeepdimsFloatNDArrayResult_ok_inv
    {allowEmpty : Bool}
    {valueKernel : RawNDArrayValue → RawNDArrayValue}
    {v : PrivNDArray} {out : PrivNDArray}
    (h : rowKeepdimsFloatNDArrayResult allowEmpty valueKernel v = .ok out) :
    RowKeepdimsFloatOk allowEmpty valueKernel v out := by
  unfold rowKeepdimsFloatNDArrayResult at h
  cases hP : rowKeepdimsFloatParams? allowEmpty v with
  | none => rw [hP] at h; cases h
  | some D =>
      rw [hP] at h
      cases hdom : v.domain with
      | int64 _ _ _ => rw [hdom] at h; cases h
      | uint64 _ => rw [hdom] at h; cases h
      | float64 finite linf l1 l2 =>
          rw [hdom] at h
          cases h
          exact ⟨D, finite, linf, l1, l2, hP, hdom, rfl⟩

def rowKeepdimsFloat64NDArraySoundness
    (allowEmpty : Bool)
    (valueKernel : RawNDArrayValue → RawNDArrayValue)
    (rawKernel rowKernel : RawNDArray Float → RawNDArray Float)
    (h_valueKernel_eq : ∀ raw,
      valueKernel (.float64 raw) = .float64 (rawKernel raw))
    (h_raw_valid : ∀ {N D : ℕ} {raw : RawNDArray Float},
      raw.shape = [N, D] → (rawKernel raw).Valid)
    (h_raw_shape : ∀ {N D : ℕ} {raw : RawNDArray Float},
      raw.shape = [N, D] → (rawKernel raw).shape = [N, 1])
    (h_records : ∀ {N D : ℕ} {raw : RawNDArray Float},
      raw.shape = [N, D] →
      (RawNDArrayValue.float64 (rawKernel raw)).recordsAlongBottom
          (.record :: [.fixed 1])
        = ((RawNDArrayValue.float64 raw).recordsAlongBottom
            (.record :: [.fixed D])).map (liftFloat64Buf rowKernel)) :
    RuleSoundness (rowKeepdimsFloat64NDArrayImpl allowEmpty valueKernel) where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    obtain ⟨hps, ha, hd, hb, hmr⟩ := hctrl_cs.lookup .here
    have hPeq := rowKeepdimsFloatParams?_eq_of_controlRel allowEmpty
      (hctrl_cs.lookup .here)
    show ResultControlRel _ (rowKeepdimsFloat64NDArrayImpl allowEmpty valueKernel env c).1
      (rowKeepdimsFloat64NDArrayImpl allowEmpty valueKernel env' c).1
    dsimp only [rowKeepdimsFloat64NDArrayImpl, RuleImpl]
    unfold rowKeepdimsFloatNDArrayResult
    cases hP : rowKeepdimsFloatParams? allowEmpty (env.lookup .here) with
    | none =>
        have hP' : rowKeepdimsFloatParams? allowEmpty (env'.lookup .here) = none :=
          hPeq ▸ hP
        rw [hP']
        exact (rfl : PrivJailError.shapeMismatch = PrivJailError.shapeMismatch)
    | some D =>
        have hP' : rowKeepdimsFloatParams? allowEmpty (env'.lookup .here) = some D :=
          hPeq ▸ hP
        rw [hP']
        cases hdom : (env.lookup .here).domain with
        | float64 finite linf l1 l2 =>
            have hdom' : (env'.lookup .here).domain =
                .float64 finite linf l1 l2 := by
              rw [← hd]; exact hdom
            rw [hdom']
            exact ⟨rfl, ha, rfl, hb, hmr.1, trivial⟩
        | int64 linf l1 l2 =>
            have hdom' : (env'.lookup .here).domain =
                .int64 linf l1 l2 := by
              rw [← hd]; exact hdom
            rw [hdom']
            exact (rfl : PrivJailError.domainMismatch = PrivJailError.domainMismatch)
        | uint64 linf =>
            have hdom' : (env'.lookup .here).domain = .uint64 linf := by
              rw [← hd]; exact hdom
            rw [hdom']
            exact (rfl : PrivJailError.domainMismatch = PrivJailError.domainMismatch)
    )
  metadata_sound := by
    intro env w c c' envVal happly
    have ⟨hvalid, hsh, _hone, hdtc⟩ :=
      (envVal.metadata (ty := .privNDArray) .here).shape
    simp only [rowKeepdimsFloat64NDArrayImpl, Prod.mk.injEq] at happly
    obtain ⟨hres, _⟩ := happly
    obtain ⟨D, finite, linf, l1, l2, hP, hdom, hw⟩ :=
      rowKeepdimsFloatNDArrayResult_ok_inv hres
    let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
    have hv : (env.lookup .here).value = .float64 raw :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc, hdom]; rfl)
    rw [hv] at hvalid hsh
    have hps : (env.lookup .here).pshape = [.record, .fixed D] :=
      rowKeepdimsFloatParams?_some hP
    have hsh_in : shapeValid [.record, .fixed D] raw.shape := hps ▸ hsh
    obtain ⟨N, hraw_sh⟩ := shapeValid_record_fixed_inv hsh_in
    subst hw
    rw [hv, h_valueKernel_eq raw]
    refine ⟨?_, ?_, ?_, ?_⟩
    · refine ⟨?_, ?_, ?_, rfl⟩
      · exact h_raw_valid hraw_sh
      · show shapeValid [.record, .fixed 1] (rawKernel raw).shape
        rw [h_raw_shape hraw_sh]
        exact ⟨rfl, trivial⟩
      · show hasOneRecordAxis [.record, .fixed 1]
        simp [hasOneRecordAxis]
    · intro rec hrec
      exact NDArrayDomain.checkRawRecord_top_float64
        (RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec)
    · have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      unfold PrivNDArray.SizeValid at hsz ⊢
      show recordsCappedBy (env.lookup .here).maxRecords _
      apply recordsCappedBy_of_length_eq hsz
      change ((RawNDArrayValue.float64 (rawKernel raw)).recordsAlongBottom
          [.record, .fixed 1]).length =
        ((env.lookup .here).value.recordsAlongBottom
          (env.lookup .here).pshape).length
      rw [hv, hps]
      rw [h_records hraw_sh]
      simp only [List.length_map]
    · simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have ⟨_, hsh, _, hdtc⟩ :=
      (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, hsh', _, hdtc'⟩ :=
      (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hinv.control.lookup .here
    simp only [rowKeepdimsFloat64NDArrayImpl, Prod.mk.injEq]
      at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := happly₁
    obtain ⟨hres₂, _⟩ := happly₂
    obtain ⟨D, finite, linf, l1, l2, hP, hdom, hw⟩ :=
      rowKeepdimsFloatNDArrayResult_ok_inv hres₁
    obtain ⟨D', finite', linf', l1', l2', hP', hdom', hw'⟩ :=
      rowKeepdimsFloatNDArrayResult_ok_inv hres₂
    have hPeq := rowKeepdimsFloatParams?_eq_of_controlRel allowEmpty hctrlH
    rw [hP, hP'] at hPeq
    have hD : D = D' := Option.some.inj hPeq
    subst hD
    let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
    let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
    have hv : (env.lookup .here).value = .float64 raw :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc, hdom]; rfl)
    have hv' : (env'.lookup .here).value = .float64 raw' :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc', hdom']; rfl)
    rw [hv] at hsh
    rw [hv'] at hsh'
    have hps : (env.lookup .here).pshape = [.record, .fixed D] :=
      rowKeepdimsFloatParams?_some hP
    have hps' : (env'.lookup .here).pshape = [.record, .fixed D] :=
      rowKeepdimsFloatParams?_some hP'
    have hsh_in : shapeValid [.record, .fixed D] raw.shape := hps ▸ hsh
    have hsh_in' : shapeValid [.record, .fixed D] raw'.shape := hps' ▸ hsh'
    obtain ⟨N, hraw_sh⟩ := shapeValid_record_fixed_inv hsh_in
    obtain ⟨N', hraw_sh'⟩ := shapeValid_record_fixed_inv hsh_in'
    subst hw
    subst hw'
    obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    rw [hv, hv']
    simp only [h_valueKernel_eq]
    change lcsDist
      ((RawNDArrayValue.float64 (rawKernel raw)).recordsAlongBottom
        [.record, .fixed 1])
      ((RawNDArrayValue.float64 (rawKernel raw')).recordsAlongBottom
        [.record, .fixed 1]) ≤
      (env.lookup .here).bound
    rw [h_records hraw_sh, h_records hraw_sh']
    have hrec := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
      (env.lookup .here)
    have hrec' := PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
      (env'.lookup .here)
    rw [hv, hps] at hrec
    rw [hv', hps'] at hrec'
    rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
      (PrivNDArray.ControlRel.storage_eq hctrlH)] at hrec'
    rw [hrec, hrec', List.map_map, List.map_map]
    exact (lcsDist_map_le _ _ _).trans hdist
  align_sound := by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have ⟨_, hsh, _, hdtc⟩ :=
      (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, hsh', _, hdtc'⟩ :=
      (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hinv.control.lookup .here
    simp only [rowKeepdimsFloat64NDArrayImpl, Prod.mk.injEq] at h₁ h₂
    obtain ⟨hres₁, hc₁⟩ := h₁
    obtain ⟨hres₂, hc₂⟩ := h₂
    cases hc₁
    cases hc₂
    obtain ⟨D, finite, linf, l1, l2, hP, hdom, hw⟩ :=
      rowKeepdimsFloatNDArrayResult_ok_inv hres₁
    obtain ⟨D', finite', linf', l1', l2', hP', hdom', hw'⟩ :=
      rowKeepdimsFloatNDArrayResult_ok_inv hres₂
    have hPeq := rowKeepdimsFloatParams?_eq_of_controlRel allowEmpty hctrlH
    rw [hP, hP'] at hPeq
    have hD : D = D' := Option.some.inj hPeq
    subst hD
    let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
    let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
    have hv : (env.lookup .here).value = .float64 raw :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc, hdom]; rfl)
    have hv' : (env'.lookup .here).value = .float64 raw' :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc', hdom']; rfl)
    rw [hv] at hsh
    rw [hv'] at hsh'
    have hps : (env.lookup .here).pshape = [.record, .fixed D] :=
      rowKeepdimsFloatParams?_some hP
    have hps' : (env'.lookup .here).pshape = [.record, .fixed D] :=
      rowKeepdimsFloatParams?_some hP'
    have hsh_in : shapeValid [.record, .fixed D] raw.shape := hps ▸ hsh
    have hsh_in' : shapeValid [.record, .fixed D] raw'.shape := hps' ▸ hsh'
    obtain ⟨N, hraw_sh⟩ := shapeValid_record_fixed_inv hsh_in
    obtain ⟨N', hraw_sh'⟩ := shapeValid_record_fixed_inv hsh_in'
    subst hw
    subst hw'
    refine alignPreserved hinv.sourceAlign .here
      .privNDArray .privNDArray
      (fun rec =>
        liftFloat64Buf rowKernel
          ((env.lookup .here).storage.valueRecord rec))
      rfl rfl ?_hcr ?_hcr'
      (Nat.le_refl _) rfl
      (fun xs ys => lcsDist_map_le _ _ _)
      (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
        simp [RecordMetricSpec.UserMapCoherentOn])
      (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
        simp [RecordMetricSpec.UserMetadataCoherent])
      hmono trivial
    case _hcr =>
      have hval :
          RawNDArrayValue.recordsAlongBottom [.record, .fixed D] (.float64 raw) =
            (env.lookup .here).records.map
              (env.lookup .here).storage.valueRecord := by
        have hbase :=
          PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
            (env.lookup .here)
        rw [hv, hps] at hbase
        exact hbase
      rw [hv, h_valueKernel_eq raw]
      dsimp [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [← RawNDArrayValue.recordsAlongBottom_float64]
      rw [h_records hraw_sh, hval, List.map_map]
      simp [
        PrivNDArray.records, PrivNDArrayStorage.records, hps, Function.comp_def]
    case _hcr' =>
      have hvr :
          (env.lookup .here).storage.valueRecord =
            (env'.lookup .here).storage.valueRecord :=
        PrivNDArrayStorage.valueRecord_eq_of_controlRel
          (PrivNDArray.ControlRel.storage_eq hctrlH)
      have hval' :
          RawNDArrayValue.recordsAlongBottom [.record, .fixed D] (.float64 raw') =
            (env'.lookup .here).records.map
              (env.lookup .here).storage.valueRecord := by
        have hbase :=
          PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
            (env'.lookup .here)
        rw [hv', hps'] at hbase
        rw [← hvr] at hbase
        exact hbase
      rw [hv', h_valueKernel_eq raw']
      dsimp [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [← RawNDArrayValue.recordsAlongBottom_float64]
      rw [h_records hraw_sh', hval', List.map_map]
      simp [
        PrivNDArray.records, PrivNDArrayStorage.records, hps', Function.comp_def]

theorem rowMaxsKeepdimsFloat_records
    {N D : ℕ} {raw : RawNDArray Float} (hraw : raw.shape = [N, D]) :
    (RawNDArrayValue.float64
        (RawNDArray.rowMaxsKeepdimsFloat raw)).recordsAlongBottom
        (.record :: [.fixed 1])
      = ((RawNDArrayValue.float64 raw).recordsAlongBottom
          (.record :: [.fixed D])).map
          (liftFloat64Buf RawNDArray.rowMaxKeepdimFloat) := by
  unfold RawNDArray.rowMaxsKeepdimsFloat
  exact recordsAlongBottom_mapAxis0_float64_recordHead 1 [.fixed D]
    RawNDArray.rowMaxKeepdimFloat hraw
    (fun r => by
      cases r
      exact RawNDArray.rowMaxKeepdimFloat_data_length _ _)
    (fun r => RawNDArray.rowMaxKeepdimFloat_shape r)

theorem rowSumsKeepdimsFloat_records
    {N D : ℕ} {raw : RawNDArray Float} (hraw : raw.shape = [N, D]) :
    (RawNDArrayValue.float64
        (RawNDArray.rowSumsKeepdimsFloat raw)).recordsAlongBottom
        (.record :: [.fixed 1])
      = ((RawNDArrayValue.float64 raw).recordsAlongBottom
          (.record :: [.fixed D])).map
          (liftFloat64Buf RawNDArray.rowSumKeepdimFloat) := by
  unfold RawNDArray.rowSumsKeepdimsFloat
  exact recordsAlongBottom_mapAxis0_float64_recordHead 1 [.fixed D]
    RawNDArray.rowSumKeepdimFloat hraw
    (fun r => by
      cases r
      exact RawNDArray.rowSumKeepdimFloat_data_length _ _)
    (fun r => RawNDArray.rowSumKeepdimFloat_shape r)

theorem rowMaxsKeepdimsFloat_valid
    {N D : ℕ} {raw : RawNDArray Float} (hraw : raw.shape = [N, D]) :
    (RawNDArray.rowMaxsKeepdimsFloat raw).Valid := by
  unfold RawNDArray.rowMaxsKeepdimsFloat
  exact RawNDArray.mapAxis0_valid 1 RawNDArray.rowMaxKeepdimFloat hraw
    (fun r => by
      cases r
      exact RawNDArray.rowMaxKeepdimFloat_data_length _ _)

theorem rowSumsKeepdimsFloat_valid
    {N D : ℕ} {raw : RawNDArray Float} (hraw : raw.shape = [N, D]) :
    (RawNDArray.rowSumsKeepdimsFloat raw).Valid := by
  unfold RawNDArray.rowSumsKeepdimsFloat
  exact RawNDArray.mapAxis0_valid 1 RawNDArray.rowSumKeepdimFloat hraw
    (fun r => by
      cases r
      exact RawNDArray.rowSumKeepdimFloat_data_length _ _)

theorem rowMaxsKeepdimsFloat_shape {N D : ℕ}
    {raw : RawNDArray Float} (hraw : raw.shape = [N, D]) :
    (RawNDArray.rowMaxsKeepdimsFloat raw).shape = [N, 1] := by
  unfold RawNDArray.rowMaxsKeepdimsFloat
  exact RawNDArray.mapAxis0_shape 1 RawNDArray.rowMaxKeepdimFloat hraw

theorem rowSumsKeepdimsFloat_shape {N D : ℕ}
    {raw : RawNDArray Float} (hraw : raw.shape = [N, D]) :
    (RawNDArray.rowSumsKeepdimsFloat raw).shape = [N, 1] := by
  unfold RawNDArray.rowSumsKeepdimsFloat
  exact RawNDArray.mapAxis0_shape 1 RawNDArray.rowSumKeepdimFloat hraw

def maxRowsKeepdimsFloat64NDArrayRuleSound :
    RuleSoundness maxRowsKeepdimsFloat64NDArrayImpl :=
  rowKeepdimsFloat64NDArraySoundness false
    RawNDArrayValue.rowMaxsKeepdimsFloat
    RawNDArray.rowMaxsKeepdimsFloat
    RawNDArray.rowMaxKeepdimFloat
    (fun _ => rfl)
    rowMaxsKeepdimsFloat_valid
    (fun h => rowMaxsKeepdimsFloat_shape h)
    (fun h => rowMaxsKeepdimsFloat_records h)

def sumRowsKeepdimsFloat64NDArrayRuleSound :
    RuleSoundness sumRowsKeepdimsFloat64NDArrayImpl :=
  rowKeepdimsFloat64NDArraySoundness true
    RawNDArrayValue.rowSumsKeepdimsFloat
    RawNDArray.rowSumsKeepdimsFloat
    RawNDArray.rowSumKeepdimFloat
    (fun _ => rfl)
    rowSumsKeepdimsFloat_valid
    (fun h => rowSumsKeepdimsFloat_shape h)
    (fun h => rowSumsKeepdimsFloat_records h)

private theorem rowBroadcastKeepdimsFloatParams?_inv
    {v rows : PrivNDArray} {D : ℕ}
    (h : rowBroadcastKeepdimsFloatParams? v rows = some D) :
    v.pshape = [.record, .fixed D] ∧ rows.pshape = [.record, .fixed 1] := by
  unfold rowBroadcastKeepdimsFloatParams? at h
  revert h
  cases v.pshape with
  | nil => simp
  | cons d1 r1 =>
      cases d1 with
      | fixed _ => simp
      | record =>
          cases r1 with
          | nil => simp
          | cons d2 r2 =>
              cases d2 with
              | record => simp
              | fixed k =>
                  cases r2 with
                  | cons _ _ => simp
                  | nil =>
                      cases rows.pshape with
                      | nil => simp
                      | cons e1 s1 =>
                          cases e1 with
                          | fixed _ => simp
                          | record =>
                              cases s1 with
                              | nil => simp
                              | cons e2 s2 =>
                                  cases e2 with
                                  | record => simp
                                  | fixed m =>
                                      cases s2 with
                                      | cons _ _ => simp
                                      | nil =>
                                          cases m with
                                          | zero => simp
                                          | succ m' =>
                                              cases m' with
                                              | zero =>
                                                  intro hsm
                                                  simp at hsm
                                                  exact ⟨by rw [hsm], rfl⟩
                                              | succ _ => simp

private theorem rowBroadcastKeepdimsFloatParams?_eq_of_controlRel
    {v rows v' rows' : PrivNDArray}
    (hv : ControlRel .privNDArray v v')
    (hr : ControlRel .privNDArray rows rows') :
    rowBroadcastKeepdimsFloatParams? v rows =
      rowBroadcastKeepdimsFloatParams? v' rows' := by
  unfold rowBroadcastKeepdimsFloatParams?
  rw [hv.1, hr.1]

structure RowBroadcastKeepdimsFloatOk
    (valueKernel : RawNDArrayValue → RawNDArrayValue → RawNDArrayValue)
    (v rows : PrivNDArray) (out : PrivNDArray) : Type where
  D : ℕ
  finite1 : Bool
  linf1 : Option Float
  l1_1 : Option Float
  l2_1 : Option Float
  finite2 : Bool
  linf2 : Option Float
  l1_2 : Option Float
  l2_2 : Option Float
  hdom1 : v.domain = .float64 finite1 linf1 l1_1 l2_1
  hdom2 : rows.domain = .float64 finite2 linf2 l1_2 l2_2
  hp1 : v.pshape = [.record, .fixed D]
  hp2 : rows.pshape = [.record, .fixed 1]
  halign : v.align = rows.align
  hOut : out = { storage := .plain (valueKernel v.value rows.value),
                 pshape := [.record, .fixed D],
                 align := v.align,
                 bound := v.bound,
                 domain := .float64 false none none none,
                 maxRecords := v.maxRecords }

namespace RowBroadcastKeepdimsFloatOk

@[reducible] def raw1 {valueKernel v rows out}
    (_ok : RowBroadcastKeepdimsFloatOk valueKernel v rows out) :
    RawNDArray Float :=
  v.value.toFloat64

@[reducible] def raw2 {valueKernel v rows out}
    (_ok : RowBroadcastKeepdimsFloatOk valueKernel v rows out) :
    RawNDArray Float :=
  rows.value.toFloat64

end RowBroadcastKeepdimsFloatOk

def rowBroadcastKeepdimsFloatNDArrayResult_ok_inv
    {valueKernel : RawNDArrayValue → RawNDArrayValue → RawNDArrayValue}
    {v rows out : PrivNDArray}
    (h : rowBroadcastKeepdimsFloatNDArrayResult valueKernel v rows = .ok out) :
    RowBroadcastKeepdimsFloatOk valueKernel v rows out := by
  unfold rowBroadcastKeepdimsFloatNDArrayResult at h
  cases hdom1 : v.domain with
  | int64 _ _ _ => exact absurd (hdom1 ▸ h) (by simp)
  | uint64 _ => exact absurd (hdom1 ▸ h) (by simp)
  | float64 finite1 linf1 l1_1 l2_1 =>
      cases hdom2 : rows.domain with
      | int64 _ _ _ =>
          exact absurd (by rw [hdom1, hdom2] at h; exact h) (by simp)
      | uint64 _ =>
          exact absurd (by rw [hdom1, hdom2] at h; exact h) (by simp)
      | float64 finite2 linf2 l1_2 l2_2 =>
          cases hP : rowBroadcastKeepdimsFloatParams? v rows with
          | none =>
              exact absurd (by rw [hdom1, hdom2, hP] at h; exact h) (by simp)
          | some D =>
              by_cases halign : v.align = rows.align
              · simp only [hdom1, hdom2, hP, dif_pos halign,
                  Result.ok.injEq] at h
                cases h
                obtain ⟨hp1, hp2⟩ := rowBroadcastKeepdimsFloatParams?_inv hP
                exact ⟨D, finite1, linf1, l1_1, l2_1,
                  finite2, linf2, l1_2, l2_2, hdom1, hdom2,
                  hp1, hp2, halign, rfl⟩
              · exact absurd (by simp [hdom1, hdom2, hP, dif_neg halign] at h)
                  (False.elim)

private theorem rowBroadcastKeepdimsFloatNDArrayResult_control
    (valueKernel : RawNDArrayValue → RawNDArrayValue → RawNDArrayValue)
    {v rows v' rows' : PrivNDArray}
    (hp1 : v.pshape = v'.pshape) (ha1 : v.align = v'.align)
    (hb1 : v.bound = v'.bound) (hmr1 : v.maxRecords = v'.maxRecords)
    (hp2 : rows.pshape = rows'.pshape) (ha2 : rows.align = rows'.align)
    (hd1 : v.domain = v'.domain) (hd2 : rows.domain = rows'.domain) :
    ResultControlRel .privNDArray
      (rowBroadcastKeepdimsFloatNDArrayResult valueKernel v rows)
      (rowBroadcastKeepdimsFloatNDArrayResult valueKernel v' rows') := by
  unfold rowBroadcastKeepdimsFloatNDArrayResult
  rw [← hd1, ← hd2]
  cases hdom1 : v.domain <;> cases hdom2 : rows.domain <;>
    simp [ResultControlRel]
  have hPeq : rowBroadcastKeepdimsFloatParams? v rows =
      rowBroadcastKeepdimsFloatParams? v' rows' := by
    unfold rowBroadcastKeepdimsFloatParams?
    rw [hp1, hp2]
  cases hP : rowBroadcastKeepdimsFloatParams? v rows with
  | none =>
      have hP' : rowBroadcastKeepdimsFloatParams? v' rows' = none := by
        rw [← hPeq]; exact hP
      simp [hP']
  | some D =>
      have hP' : rowBroadcastKeepdimsFloatParams? v' rows' = some D := by
        rw [← hPeq]; exact hP
      simp only [hP']
      by_cases halign : v.align = rows.align
      · have halign' : v'.align = rows'.align := by
          rw [← ha1, halign, ha2]
        simp [halign, halign']
        exact ⟨rfl, ha2, rfl, hb1, hmr1, trivial⟩
      · have halign' : ¬ v'.align = rows'.align := by
          intro h; apply halign
          rw [ha1, h, ← ha2]
        simp [halign, halign']

def rowBroadcastKeepdimsFloat64NDArraySoundness
    (valueKernel : RawNDArrayValue → RawNDArrayValue → RawNDArrayValue)
    (rawKernel : RawNDArray Float → RawNDArray Float → RawNDArray Float)
    (liftKernel : Nat → RawNDArrayValue → RawNDArrayValue → RawNDArrayValue)
    (h_valueKernel_eq : ∀ a b,
      valueKernel (.float64 a) (.float64 b) = .float64 (rawKernel a b))
    (h_raw_valid : ∀ a b, (rawKernel a b).Valid)
    (h_raw_shapeValid : ∀ {B B2 D : ℕ} {a rows : RawNDArray Float},
      a.shape = [B, D] → rows.shape = [B2, 1] →
      shapeValid [.record, .fixed D] (rawKernel a rows).shape)
    (h_records_length_le_left : ∀ {B B2 D : ℕ} {a rows : RawNDArray Float},
      a.shape = [B, D] → rows.shape = [B2, 1] →
      ((RawNDArrayValue.float64 (rawKernel a rows)).recordsAlongBottom
          [.record, .fixed D]).length ≤
        ((RawNDArrayValue.float64 a).recordsAlongBottom
          [.record, .fixed D]).length)
    (h_records : ∀ {B D : ℕ} {a rows : RawNDArray Float},
      a.shape = [B, D] → rows.shape = [B, 1] →
      (RawNDArrayValue.float64 (rawKernel a rows)).recordsAlongBottom
          (.record :: [.fixed D])
        = List.zipWith (liftKernel D)
            ((RawNDArrayValue.float64 a).recordsAlongBottom
              (.record :: [.fixed D]))
            ((RawNDArrayValue.float64 rows).recordsAlongBottom
              (.record :: [.fixed 1]))) :
    RuleSoundness (rowBroadcastKeepdimsFloat64NDArrayImpl valueKernel) where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨hp1, ha1, hd1, hb1, hmr1⟩ := hctrl.lookup .here
    obtain ⟨hp2, ha2, hd2, _, _⟩ := hctrl.lookup (.there .here)
    show ResultControlRel _ (rowBroadcastKeepdimsFloat64NDArrayImpl valueKernel env c).1
      (rowBroadcastKeepdimsFloat64NDArrayImpl valueKernel env' c).1
    exact rowBroadcastKeepdimsFloatNDArrayResult_control valueKernel
      hp1 ha1 hb1 hmr1.1 hp2 ha2 hd1 hd2
    )
  metadata_sound := by
    intro env w c c' envVal happly
    simp only [rowBroadcastKeepdimsFloat64NDArrayImpl, Prod.mk.injEq]
      at happly
    obtain ⟨hres, _⟩ := happly
    obtain ⟨D, finite1, linf1, l1_1, l2_1, finite2, linf2, l1_2, l2_2,
      hdom1, hdom2, hp1, hp2, halign, hOut⟩ :=
        rowBroadcastKeepdimsFloatNDArrayResult_ok_inv hres
    subst hOut
    have ⟨hvalid1, hsh1, _, hdtc1⟩ :=
      (envVal.metadata (ty := .privNDArray) .here).shape
    have ⟨hvalid2, hsh2, _, hdtc2⟩ :=
      (envVal.metadata (ty := .privNDArray) (.there .here)).shape
    let raw1 : RawNDArray Float := (env.lookup .here).value.toFloat64
    let raw2 : RawNDArray Float := (env.lookup (.there .here)).value.toFloat64
    have hv1 : (env.lookup .here).value = .float64 raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1, hdom1]; rfl)
    have hv2 : (env.lookup (.there .here)).value = .float64 raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2, hdom2]; rfl)
    rw [hv1] at hvalid1 hsh1
    rw [hv2] at hvalid2 hsh2
    have hsh1' : shapeValid [.record, .fixed D] raw1.shape := hp1 ▸ hsh1
    have hsh2' : shapeValid [.record, .fixed 1] raw2.shape := hp2 ▸ hsh2
    obtain ⟨B, hraw1sh⟩ := shapeValid_record_fixed_inv hsh1'
    obtain ⟨B2, hraw2sh⟩ := shapeValid_record_fixed_inv hsh2'
    refine ⟨?_, ?_, ?_, ?_⟩
    · rw [hv1, hv2, h_valueKernel_eq]
      refine ⟨h_raw_valid raw1 raw2, ?_, ?_, rfl⟩
      · show shapeValid [.record, .fixed D] (rawKernel raw1 raw2).shape
        exact h_raw_shapeValid hraw1sh hraw2sh
      · simp [hasOneRecordAxis]
    · intro rec hrec
      rw [hv1, hv2, h_valueKernel_eq] at hrec
      exact NDArrayDomain.checkRawRecord_top_float64
        (RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec)
    · have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      unfold PrivNDArray.SizeValid at hsz ⊢
      rw [hv1, hp1] at hsz
      show recordsCappedBy (env.lookup .here).maxRecords _
      apply recordsCappedBy_of_length_le hsz
      rw [hv1, hv2, h_valueKernel_eq]
      exact h_records_length_le_left hraw1sh hraw2sh
    · rw [hv1, hv2, h_valueKernel_eq]
      simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have hvalid_env := hinv.valid
    have hvalid_env' := hinv.valid'
    simp only [rowBroadcastKeepdimsFloat64NDArrayImpl, Prod.mk.injEq]
      at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := happly₁
    obtain ⟨hres₂, _⟩ := happly₂
    obtain ⟨D, finite1, linf1, l1_1, l2_1, finite2, linf2, l1_2, l2_2,
      hdom1, hdom2, hp1, hp2, halign, hOut⟩ :=
        rowBroadcastKeepdimsFloatNDArrayResult_ok_inv hres₁
    obtain ⟨D', finite1', linf1', l1_1', l2_1', finite2', linf2', l1_2', l2_2',
      hdom1', hdom2', hp1', hp2', halign', hOut'⟩ :=
        rowBroadcastKeepdimsFloatNDArrayResult_ok_inv hres₂
    subst hOut
    subst hOut'
    obtain ⟨hps1, ha1, _, _, _⟩ := hctrl.lookup .here
    obtain ⟨hps2, ha2, _, _, _⟩ := hctrl.lookup (.there .here)
    have hD : D = D' := by
      have := hps1
      rw [hp1, hp1'] at this
      injection this with _ h
      injection h with hd _
      injection hd
    subst hD
    have ⟨_hva1, hsh1, _, hdtc1⟩ :=
      (hvalid_env.metadata (ty := .privNDArray) .here).shape
    have ⟨_hva2, hsh2, _, hdtc2⟩ :=
      (hvalid_env.metadata (ty := .privNDArray) (.there .here)).shape
    have ⟨_hva1', hsh1', _, hdtc1'⟩ :=
      (hvalid_env'.metadata (ty := .privNDArray) .here).shape
    have ⟨_hva2', hsh2', _, hdtc2'⟩ :=
      (hvalid_env'.metadata (ty := .privNDArray) (.there .here)).shape
    let raw1 : RawNDArray Float := (env.lookup .here).value.toFloat64
    let raw2 : RawNDArray Float := (env.lookup (.there .here)).value.toFloat64
    let raw1' : RawNDArray Float := (env'.lookup .here).value.toFloat64
    let raw2' : RawNDArray Float := (env'.lookup (.there .here)).value.toFloat64
    have hv1 : (env.lookup .here).value = .float64 raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1, hdom1]; rfl)
    have hv2 : (env.lookup (.there .here)).value = .float64 raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2, hdom2]; rfl)
    have hv1' : (env'.lookup .here).value = .float64 raw1' :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1', hdom1']; rfl)
    have hv2' : (env'.lookup (.there .here)).value = .float64 raw2' :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2', hdom2']; rfl)
    rw [hv1] at hsh1; rw [hv2] at hsh2
    rw [hv1'] at hsh1'; rw [hv2'] at hsh2'
    have hsh1rw : shapeValid [.record, .fixed D] raw1.shape := hp1 ▸ hsh1
    have hsh2rw : shapeValid [.record, .fixed 1] raw2.shape := hp2 ▸ hsh2
    have hsh1rw' : shapeValid [.record, .fixed D] raw1'.shape := hp1' ▸ hsh1'
    have hsh2rw' : shapeValid [.record, .fixed 1] raw2'.shape := hp2' ▸ hsh2'
    obtain ⟨B, hraw1sh⟩ := shapeValid_record_fixed_inv hsh1rw
    obtain ⟨B2, hraw2sh⟩ := shapeValid_record_fixed_inv hsh2rw
    obtain ⟨B', hraw1sh'⟩ := shapeValid_record_fixed_inv hsh1rw'
    obtain ⟨B2', hraw2sh'⟩ := shapeValid_record_fixed_inv hsh2rw'
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    have hfin1 : RecordCap.privNDArray.HasSourceBound (env.lookup .here) :=
      trivial
    obtain ⟨σ, kind, xs, ys, proj₁, proj₂,
            h1xs, h1ys, h2xs, h2ys, hxsys, hkind, _, _⟩ :=
      hinv.sourceAlign.sharedSources.sharedSourceOfRef
        (.privNDArray) (.privNDArray) .here (.there .here)
        rfl rfl halign hfin1
    have hn_env : B = B2 := by
      have hl1 : (raw1.recordsAlongBottom
          (env.lookup .here).pshape).length = xs.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv1 h1xs rfl
      have hl2 : (raw2.recordsAlongBottom
          (env.lookup (.there .here)).pshape).length = xs.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv2 h2xs rfl
      rw [hp1] at hl1; rw [hp2] at hl2
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw1sh]; show shapeValid _ [B, D];
            exact ⟨rfl, trivial⟩)] at hl1
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw2sh]; show shapeValid _ [B2, 1];
            exact ⟨rfl, trivial⟩)] at hl2
      rw [hraw1sh] at hl1; rw [hraw2sh] at hl2
      rw [show (recordCount [.record, .fixed D] [B, D]) = B from rfl] at hl1
      rw [show (recordCount [.record, .fixed 1] [B2, 1]) = B2 from rfl] at hl2
      rw [hl1, hl2]
    have hn_env' : B' = B2' := by
      have hl1 : (raw1'.recordsAlongBottom
          (env'.lookup .here).pshape).length = ys.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv1' h1ys rfl
      have hl2 : (raw2'.recordsAlongBottom
          (env'.lookup (.there .here)).pshape).length = ys.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv2' h2ys rfl
      rw [hp1'] at hl1; rw [hp2'] at hl2
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw1sh']; show shapeValid _ [B', D];
            exact ⟨rfl, trivial⟩)] at hl1
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw2sh']; show shapeValid _ [B2', 1];
            exact ⟨rfl, trivial⟩)] at hl2
      rw [hraw1sh'] at hl1; rw [hraw2sh'] at hl2
      rw [show (recordCount [.record, .fixed D] [B', D]) = B' from rfl] at hl1
      rw [show (recordCount [.record, .fixed 1] [B2', 1]) = B2' from rfl] at hl2
      rw [hl1, hl2]
    subst hn_env; subst hn_env'
    rw [hv1, hv2, hv1', hv2',
      h_valueKernel_eq raw1 raw2, h_valueKernel_eq raw1' raw2']
    show Metric.lcs.dist
      ((RawNDArrayValue.float64 (rawKernel raw1 raw2)).recordsAlongBottom
        [.record, .fixed D])
      ((RawNDArrayValue.float64 (rawKernel raw1' raw2')).recordsAlongBottom
        [.record, .fixed D]) ≤
      (env.lookup .here).bound
    rw [h_records hraw1sh hraw2sh, h_records hraw1sh' hraw2sh']
    have h1xs_f : (RawNDArrayValue.float64 raw1).recordsAlongBottom
        [.record, .fixed D] =
          xs.map (fun z => (env.lookup .here).storage.valueRecord (proj₁ z)) := by
      have hrec :=
        PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
          (env.lookup .here)
      have hxs : (env.lookup .here).records = xs.map proj₁ := by
        simpa [RecordCap.privNDArray] using h1xs
      rw [hv1, hp1] at hrec
      rw [hxs, List.map_map] at hrec
      simpa [Function.comp_def] using hrec
    have h2xs_f : (RawNDArrayValue.float64 raw2).recordsAlongBottom
        [.record, .fixed 1] =
          xs.map (fun z =>
            (env.lookup (.there .here)).storage.valueRecord (proj₂ z)) := by
      have hrec :=
        PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
          (env.lookup (.there .here))
      have hxs : (env.lookup (.there .here)).records = xs.map proj₂ := by
        simpa [RecordCap.privNDArray] using h2xs
      rw [hv2, hp2] at hrec
      rw [hxs, List.map_map] at hrec
      simpa [Function.comp_def] using hrec
    have h1ys_f : (RawNDArrayValue.float64 raw1').recordsAlongBottom
        [.record, .fixed D] =
          ys.map (fun z => (env.lookup .here).storage.valueRecord (proj₁ z)) := by
      have hrec :=
        PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
          (env'.lookup .here)
      have hys : (env'.lookup .here).records = ys.map proj₁ := by
        simpa [RecordCap.privNDArray] using h1ys
      rw [hv1', hp1'] at hrec
      rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup .here))] at hrec
      rw [hys, List.map_map] at hrec
      simpa [Function.comp_def] using hrec
    have h2ys_f : (RawNDArrayValue.float64 raw2').recordsAlongBottom
        [.record, .fixed 1] =
          ys.map (fun z =>
            (env.lookup (.there .here)).storage.valueRecord (proj₂ z)) := by
      have hrec :=
        PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
          (env'.lookup (.there .here))
      have hys : (env'.lookup (.there .here)).records = ys.map proj₂ := by
        simpa [RecordCap.privNDArray] using h2ys
      rw [hv2', hp2'] at hrec
      rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup (.there .here)))] at hrec
      rw [hys, List.map_map] at hrec
      simpa [Function.comp_def] using hrec
    rw [h1xs_f, h2xs_f, h1ys_f, h2ys_f,
      List.zipWith_map_same, List.zipWith_map_same]
    change lcsDist (xs.map _) (ys.map _) ≤ _
    exact (lcsDist_map_le _ _ _).trans
      (kind.lcs_bound_of_mode (hkind.trans rfl) hxsys)
  align_sound := by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have hvalid_env := hinv.valid
    have hvalid_env' := hinv.valid'
    have coreInv := hinv.sourceAlign
    simp only [rowBroadcastKeepdimsFloat64NDArrayImpl, Prod.mk.injEq]
      at h₁ h₂
    obtain ⟨hres₁, hc₁⟩ := h₁
    obtain ⟨hres₂, hc₂⟩ := h₂
    cases hc₁
    cases hc₂
    obtain ⟨D, finite1, linf1, l1_1, l2_1, finite2, linf2, l1_2, l2_2,
      hdom1, hdom2, hp1, hp2, halign, hOut⟩ :=
        rowBroadcastKeepdimsFloatNDArrayResult_ok_inv hres₁
    obtain ⟨D', finite1', linf1', l1_1', l2_1', finite2', linf2', l1_2', l2_2',
      hdom1', hdom2', hp1', hp2', halign', hOut'⟩ :=
        rowBroadcastKeepdimsFloatNDArrayResult_ok_inv hres₂
    subst hOut
    subst hOut'
    obtain ⟨hps1, ha1, _, _, _⟩ := hctrl.lookup .here
    have hD : D = D' := by
      have := hps1
      rw [hp1, hp1'] at this
      injection this with _ h
      injection h with hd _
      injection hd
    subst hD
    have ⟨_hva1, hsh1, _, hdtc1⟩ :=
      (hvalid_env.metadata (ty := .privNDArray) .here).shape
    have ⟨_hva2, hsh2, _, hdtc2⟩ :=
      (hvalid_env.metadata (ty := .privNDArray) (.there .here)).shape
    have ⟨_hva1', hsh1', _, hdtc1'⟩ :=
      (hvalid_env'.metadata (ty := .privNDArray) .here).shape
    have ⟨_hva2', hsh2', _, hdtc2'⟩ :=
      (hvalid_env'.metadata (ty := .privNDArray) (.there .here)).shape
    let raw1 : RawNDArray Float := (env.lookup .here).value.toFloat64
    let raw2 : RawNDArray Float := (env.lookup (.there .here)).value.toFloat64
    let raw1' : RawNDArray Float := (env'.lookup .here).value.toFloat64
    let raw2' : RawNDArray Float := (env'.lookup (.there .here)).value.toFloat64
    have hv1 : (env.lookup .here).value = .float64 raw1 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1, hdom1]; rfl)
    have hv2 : (env.lookup (.there .here)).value = .float64 raw2 :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2, hdom2]; rfl)
    have hv1' : (env'.lookup .here).value = .float64 raw1' :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc1', hdom1']; rfl)
    have hv2' : (env'.lookup (.there .here)).value = .float64 raw2' :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc2', hdom2']; rfl)
    rw [hv1] at hsh1; rw [hv2] at hsh2
    rw [hv1'] at hsh1'; rw [hv2'] at hsh2'
    have hsh1rw : shapeValid [.record, .fixed D] raw1.shape := hp1 ▸ hsh1
    have hsh2rw : shapeValid [.record, .fixed 1] raw2.shape := hp2 ▸ hsh2
    have hsh1rw' : shapeValid [.record, .fixed D] raw1'.shape := hp1' ▸ hsh1'
    have hsh2rw' : shapeValid [.record, .fixed 1] raw2'.shape := hp2' ▸ hsh2'
    obtain ⟨B, hraw1sh⟩ := shapeValid_record_fixed_inv hsh1rw
    obtain ⟨B2, hraw2sh⟩ := shapeValid_record_fixed_inv hsh2rw
    obtain ⟨B', hraw1sh'⟩ := shapeValid_record_fixed_inv hsh1rw'
    obtain ⟨B2', hraw2sh'⟩ := shapeValid_record_fixed_inv hsh2rw'
    have hfin1 : RecordCap.privNDArray.HasSourceBound (env.lookup .here) :=
      trivial
    have hn_env : B = B2 := by
      obtain ⟨_σ, _kind, xs, _ys, proj₁, proj₂,
              h1xs, _h1ys, h2xs, _h2ys, _, _, _, _⟩ :=
        coreInv.sharedSources.sharedSourceOfRef
          (.privNDArray) (.privNDArray) .here (.there .here)
          rfl rfl halign hfin1
      have hl1 : (raw1.recordsAlongBottom
          (env.lookup .here).pshape).length = xs.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv1 h1xs rfl
      have hl2 : (raw2.recordsAlongBottom
          (env.lookup (.there .here)).pshape).length = xs.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv2 h2xs rfl
      rw [hp1] at hl1; rw [hp2] at hl2
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw1sh]; show shapeValid _ [B, D];
            exact ⟨rfl, trivial⟩)] at hl1
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw2sh]; show shapeValid _ [B2, 1];
            exact ⟨rfl, trivial⟩)] at hl2
      rw [hraw1sh] at hl1; rw [hraw2sh] at hl2
      rw [show (recordCount [.record, .fixed D] [B, D]) = B from rfl] at hl1
      rw [show (recordCount [.record, .fixed 1] [B2, 1]) = B2 from rfl] at hl2
      rw [hl1, hl2]
    have hn_env' : B' = B2' := by
      obtain ⟨_σ, _kind, _xs, ys, proj₁, proj₂,
              _h1xs, h1ys, _h2xs, h2ys, _, _, _, _⟩ :=
        coreInv.sharedSources.sharedSourceOfRef
          (.privNDArray) (.privNDArray) .here (.there .here)
          rfl rfl halign hfin1
      have hl1 : (raw1'.recordsAlongBottom
          (env'.lookup .here).pshape).length = ys.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv1' h1ys rfl
      have hl2 : (raw2'.recordsAlongBottom
          (env'.lookup (.there .here)).pshape).length = ys.length :=
        PrivNDArray.records_length_eq_via_value_wrapRaw_eq
          (κ := .float64) hv2' h2ys rfl
      rw [hp1'] at hl1; rw [hp2'] at hl2
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw1sh']; show shapeValid _ [B', D];
            exact ⟨rfl, trivial⟩)] at hl1
      rw [RawNDArray.recordsAlongBottom_length _ _
        (by rw [hraw2sh']; show shapeValid _ [B2', 1];
            exact ⟨rfl, trivial⟩)] at hl2
      rw [hraw1sh'] at hl1; rw [hraw2sh'] at hl2
      rw [show (recordCount [.record, .fixed D] [B', D]) = B' from rfl] at hl1
      rw [show (recordCount [.record, .fixed 1] [B2', 1]) = B2' from rfl] at hl2
      rw [hl1, hl2]
    subst hn_env; subst hn_env'
    refine alignBinaryViewSidecar coreInv .here (.there .here)
      RecordCap.privNDArray RecordCap.privNDArray RecordCap.privNDArray
      (fun r1 r2 =>
        liftKernel D
          ((env.lookup .here).storage.valueRecord r1)
          ((env.lookup (.there .here)).storage.valueRecord r2))
      rfl rfl halign ?_h_records ?_h_records' hmono
      (Zip2ViewMetricMode.lcsZip rfl rfl
        (fun _ => trivial)
        (Nat.le_refl _))
    case _h_records =>
      dsimp [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [hv1, hv2, h_valueKernel_eq raw1 raw2]
      rw [h_records hraw1sh hraw2sh]
      have hrec1 :=
        PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
          (env.lookup .here)
      have hrec2 :=
        PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
          (env.lookup (.there .here))
      rw [hv1, hp1] at hrec1
      rw [hv2, hp2] at hrec2
      rw [hrec1, hrec2, List.zipWith_map]
    case _h_records' =>
      dsimp [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [hv1', hv2', h_valueKernel_eq raw1' raw2']
      rw [h_records hraw1sh' hraw2sh']
      have hrec1 :=
        PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
          (env'.lookup .here)
      have hrec2 :=
        PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
          (env'.lookup (.there .here))
      rw [hv1', hp1'] at hrec1
      rw [hv2', hp2'] at hrec2
      rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup .here))] at hrec1
      rw [← PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq (hctrl.lookup (.there .here)))] at hrec2
      rw [hrec1, hrec2, List.zipWith_map]

theorem subByRowsKeepdimsFloat_shapeValid_any {B B2 D : ℕ}
    {a rows : RawNDArray Float}
    (hash : a.shape = [B, D]) (_hrowsh : rows.shape = [B2, 1]) :
    shapeValid [.record, .fixed D]
      (RawNDArray.subByRowsKeepdimsFloat a rows).shape := by
  unfold RawNDArray.subByRowsKeepdimsFloat
  rw [show (a.shape[1]?).getD 0 = D from by rw [hash]; rfl]
  rw [RawNDArray.mapAxis0Binary_shape]
  exact ⟨rfl, trivial⟩

theorem divByRowsKeepdimsFloat_shapeValid_any {B B2 D : ℕ}
    {a rows : RawNDArray Float}
    (hash : a.shape = [B, D]) (_hrowsh : rows.shape = [B2, 1]) :
    shapeValid [.record, .fixed D]
      (RawNDArray.divByRowsKeepdimsFloat a rows).shape := by
  unfold RawNDArray.divByRowsKeepdimsFloat
  rw [show (a.shape[1]?).getD 0 = D from by rw [hash]; rfl]
  rw [RawNDArray.mapAxis0Binary_shape]
  exact ⟨rfl, trivial⟩

theorem subByRowsKeepdimsFloat_records_length_le_left {B B2 D : ℕ}
    {a rows : RawNDArray Float}
    (hash : a.shape = [B, D]) (hrowsh : rows.shape = [B2, 1]) :
    ((RawNDArrayValue.float64
        (RawNDArray.subByRowsKeepdimsFloat a rows)).recordsAlongBottom
          [.record, .fixed D]).length ≤
      ((RawNDArrayValue.float64 a).recordsAlongBottom
          [.record, .fixed D]).length := by
  simp only [RawNDArrayValue.recordsAlongBottom_float64, List.length_map]
  rw [
      RawNDArray.recordsAlongBottom_length _ _
        (subByRowsKeepdimsFloat_shapeValid_any hash hrowsh),
      RawNDArray.recordsAlongBottom_length _ _
        (by rw [hash]; exact ⟨rfl, trivial⟩)]
  unfold RawNDArray.subByRowsKeepdimsFloat
  rw [show (a.shape[1]?).getD 0 = D from by rw [hash]; rfl]
  rw [RawNDArray.mapAxis0Binary_shape]
  have hsplitA : a.splitAxis0.length = B := RawNDArray.splitAxis0_length hash
  have hsplitB : rows.splitAxis0.length = B2 := RawNDArray.splitAxis0_length hrowsh
  rw [List.length_zipWith, hsplitA, hsplitB]
  rw [hash]
  show min B B2 ≤ B
  exact Nat.min_le_left B B2

theorem divByRowsKeepdimsFloat_records_length_le_left {B B2 D : ℕ}
    {a rows : RawNDArray Float}
    (hash : a.shape = [B, D]) (hrowsh : rows.shape = [B2, 1]) :
    ((RawNDArrayValue.float64
        (RawNDArray.divByRowsKeepdimsFloat a rows)).recordsAlongBottom
          [.record, .fixed D]).length ≤
      ((RawNDArrayValue.float64 a).recordsAlongBottom
          [.record, .fixed D]).length := by
  simp only [RawNDArrayValue.recordsAlongBottom_float64, List.length_map]
  rw [
      RawNDArray.recordsAlongBottom_length _ _
        (divByRowsKeepdimsFloat_shapeValid_any hash hrowsh),
      RawNDArray.recordsAlongBottom_length _ _
        (by rw [hash]; exact ⟨rfl, trivial⟩)]
  unfold RawNDArray.divByRowsKeepdimsFloat
  rw [show (a.shape[1]?).getD 0 = D from by rw [hash]; rfl]
  rw [RawNDArray.mapAxis0Binary_shape]
  have hsplitA : a.splitAxis0.length = B := RawNDArray.splitAxis0_length hash
  have hsplitB : rows.splitAxis0.length = B2 := RawNDArray.splitAxis0_length hrowsh
  rw [List.length_zipWith, hsplitA, hsplitB]
  rw [hash]
  show min B B2 ≤ B
  exact Nat.min_le_left B B2

def subByRowsKeepdimsFloat64NDArrayRuleSound :
    RuleSoundness subByRowsKeepdimsFloat64NDArrayImpl :=
  rowBroadcastKeepdimsFloat64NDArraySoundness
    RawNDArrayValue.subByRowsKeepdimsFloat
    RawNDArray.subByRowsKeepdimsFloat
    liftSubKeepdimFloat64
    (fun _ _ => rfl)
    RawNDArray.subByRowsKeepdimsFloat_valid
    subByRowsKeepdimsFloat_shapeValid_any
    subByRowsKeepdimsFloat_records_length_le_left
    (fun h1 h2 =>
      recordsAlongBottom_subByRowsKeepdimsFloat_recordHead _ _ h1 h2)

def divByRowsKeepdimsFloat64NDArrayRuleSound :
    RuleSoundness divByRowsKeepdimsFloat64NDArrayImpl :=
  rowBroadcastKeepdimsFloat64NDArraySoundness
    RawNDArrayValue.divByRowsKeepdimsFloat
    RawNDArray.divByRowsKeepdimsFloat
    liftDivKeepdimFloat64
    (fun _ _ => rfl)
    RawNDArray.divByRowsKeepdimsFloat_valid
    divByRowsKeepdimsFloat_shapeValid_any
    divByRowsKeepdimsFloat_records_length_le_left
    (fun h1 h2 =>
      recordsAlongBottom_divByRowsKeepdimsFloat_recordHead _ _ h1 h2)

theorem normalizeFloatReady_eq_of_controlRel {v v' : PrivNDArray}
    (hc : ControlRel .privNDArray v v') :
    normalizeFloatReady v = normalizeFloatReady v' := by
  unfold normalizeFloatReady
  rw [hc.2.2.1]

structure NormalizeFloatOk (v : PrivNDArray) (out : PrivNDArray) : Type where
  rest : PrivShape
  finite : Bool
  linf : Option Float
  l1 : Option Float
  l2 : Option Float
  hready : normalizeFloatReady v = true
  hP : recordHeadParams? v = some rest
  hdom : v.domain = .float64 finite linf l1 l2
  hOut : out = { storage := .plain (v.value.normalizeFloat),
                 pshape := v.pshape,
                 align := v.align,
                 bound := v.bound,
                 domain := .float64 false (some (1.0 : Float)) none
                            (some (1.0 : Float)),
                 maxRecords := v.maxRecords }

def normalizeFloatNDArrayResult_ok_inv {v : PrivNDArray} {out : PrivNDArray}
    (h : normalizeFloatNDArrayResult v = .ok out) : NormalizeFloatOk v out := by
  unfold normalizeFloatNDArrayResult at h
  by_cases hready : normalizeFloatReady v
  · rw [if_pos hready] at h
    cases hP : recordHeadParams? v with
    | none => rw [hP] at h; cases h
    | some rest =>
        rw [hP] at h
        dsimp only at h
        cases hdom : v.domain with
        | int64 _ _ _ => rw [hdom] at h; cases h
        | uint64 _ => rw [hdom] at h; cases h
        | float64 finite linf l1 l2 =>
            rw [hdom] at h
            cases h
            exact ⟨rest, finite, linf, l1, l2, hready, hP, hdom, rfl⟩
  · rw [if_neg hready] at h; cases h

def normalizeL2Float64NDArrayRuleSound :
    RuleSoundness normalizeL2Float64NDArrayImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    have hc := hctrl_cs.lookup .here
    obtain ⟨hps, ha, hd, hb, hmr⟩ := hc
    have hReq := normalizeFloatReady_eq_of_controlRel (hctrl_cs.lookup .here)
    have hPeq := recordHeadParams?_eq_of_controlRel (hctrl_cs.lookup .here)
    have hdt : (env.lookup .here).value.dtype = (env'.lookup .here).value.dtype :=
      PrivNDArray.value_dtype_eq_of_domain_eq hd
        (ctx.valid.metadata .here) (ctx.valid'.metadata .here)
    show ResultControlRel _ (normalizeL2Float64NDArrayImpl env c).1
      (normalizeL2Float64NDArrayImpl env' c).1
    dsimp only [normalizeL2Float64NDArrayImpl, RuleImpl]
    unfold normalizeFloatNDArrayResult
    by_cases hready : normalizeFloatReady (env.lookup .here)
    · have hready' : normalizeFloatReady (env'.lookup .here) = true := by
        rw [← hReq]; exact hready
      rw [if_pos hready, if_pos hready']
      cases hP : recordHeadParams? (env.lookup .here) with
      | none =>
          have hP' : recordHeadParams? (env'.lookup .here) = none := hPeq ▸ hP
          rw [hP']
          exact (rfl : PrivJailError.shapeMismatch = PrivJailError.shapeMismatch)
      | some rest =>
          have hP' : recordHeadParams? (env'.lookup .here) = some rest := hPeq ▸ hP
          rw [hP']
          dsimp only
          cases hdom : (env.lookup .here).domain with
          | float64 finite linf l1 l2 =>
              have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
                rw [← hd]; exact hdom
              rw [hdom']
              exact ⟨hps, ha, rfl, hb, hmr.1, trivial⟩
          | int64 linf l1 l2 =>
              have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
                rw [← hd]; exact hdom
              rw [hdom']
              exact (rfl : PrivJailError.domainMismatch = PrivJailError.domainMismatch)
          | uint64 linf =>
              have hdom' : (env'.lookup .here).domain = .uint64 linf := by
                rw [← hd]; exact hdom
              rw [hdom']
              exact (rfl : PrivJailError.domainMismatch = PrivJailError.domainMismatch)
    · have hready' : ¬ (normalizeFloatReady (env'.lookup .here) = true) := by
        rw [← hReq]; exact hready
      rw [if_neg hready, if_neg hready']
      exact (rfl : PrivJailError.domainUnbounded = PrivJailError.domainUnbounded)
    )
  metadata_sound := by
    intro env w c c' envVal happly
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- shape
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      simp only [normalizeL2Float64NDArrayImpl, Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨rest, finite, linf, l1, l2, _, hP, hdom, hw⟩ :=
        normalizeFloatNDArrayResult_ok_inv hres
      let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
      have hv : (env.lookup .here).value = .float64 raw :=
        RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
          rw [hdtc, hdom]; rfl)
      rw [hv] at hvalid hsh
      have hvalidRaw : raw.Valid := by
        simpa using hvalid
      subst hw
      rw [hv]
      simp only [RawNDArrayValue.normalizeFloat]
      rw [RawNDArray.l2NormalizeRowsFloat_eq_mapRows hvalidRaw]
      refine ⟨?_, ?_, hone, rfl⟩
      · show (raw.mapRows RawNDArray.normalizeRowFloat).Valid
        exact RawNDArray.mapRows_valid hvalidRaw
          (fun s d => RawNDArray.normalizeRowFloat_data_length s d)
      · show shapeValid (env.lookup .here).pshape (raw.mapRows _).shape
        rw [RawNDArray.mapRows_shape]
        exact hsh
    · -- domain: claim-only output (finite = false, declared 1.0s)
      simp only [normalizeL2Float64NDArrayImpl, Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨rest, finite, linf, l1, l2, _, hP, hdom, hw⟩ :=
        normalizeFloatNDArrayResult_ok_inv hres
      subst hw
      intro rec hrec
      have hdt := RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec
      cases rec with
      | float64 _ =>
          intro hf
          cases hf
      | int64 _ =>
          rw [RawNDArrayValue.normalizeFloat_dtype] at hdt
          cases hdt
      | uint64 _ =>
          rw [RawNDArrayValue.normalizeFloat_dtype] at hdt
          cases hdt
    · -- size: l2NormalizeRowsFloat (mapRows) preserves shape
      have ⟨hvalid, hsh_in, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      simp only [normalizeL2Float64NDArrayImpl, Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨rest, finite, linf, l1, l2, _, hP, hdom, hw⟩ :=
        normalizeFloatNDArrayResult_ok_inv hres
      let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
      have hv : (env.lookup .here).value = .float64 raw :=
        RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
          rw [hdtc, hdom]; rfl)
      rw [hv] at hvalid hsh_in
      have hvalidRaw : raw.Valid := by
        simpa using hvalid
      change shapeValid (env.lookup .here).pshape raw.shape at hsh_in
      subst hw
      have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      unfold PrivNDArray.SizeValid at hsz ⊢
      show recordsCappedBy (env.lookup .here).maxRecords _
      apply recordsCappedBy_of_length_eq hsz
      change ((RawNDArrayValue.float64 raw.l2NormalizeRowsFloat).recordsAlongBottom
                (env.lookup .here).pshape).length = _
      rw [hv]
      simp only [RawNDArrayValue.recordsAlongBottom_float64, List.length_map]
      rw [RawNDArray.l2NormalizeRowsFloat_eq_mapRows hvalidRaw]
      have hsh_out : shapeValid (env.lookup .here).pshape
          (raw.mapRows RawNDArray.normalizeRowFloat).shape := by
        rw [RawNDArray.mapRows_shape]; exact hsh_in
      rw [RawNDArray.recordsAlongBottom_length _ _ hsh_out,
          RawNDArray.recordsAlongBottom_length _ _ hsh_in,
          RawNDArray.mapRows_shape]
    · -- provenance: float normalize does not establish lattice provenance.
      simp only [normalizeL2Float64NDArrayImpl, Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨rest, finite, linf, l1, l2, _, hP, hdom, hw⟩ :=
        normalizeFloatNDArrayResult_ok_inv hres
      subst hw
      simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have ⟨hvalueValid, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨hvalueValid', _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hinv.control.lookup .here
    simp only [normalizeL2Float64NDArrayImpl, Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := happly₁; obtain ⟨hres₂, _⟩ := happly₂
    obtain ⟨rest, finite, linf, l1, l2, _, hP, hdom, hw⟩ :=
      normalizeFloatNDArrayResult_ok_inv hres₁
    obtain ⟨rest', finite', linf', l1', l2', _, hP', hdom', hw'⟩ :=
      normalizeFloatNDArrayResult_ok_inv hres₂
    let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
    let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
    have hv2 : (env.lookup .here).value = .float64 raw :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc, hdom]; rfl)
    have hv2' : (env'.lookup .here).value = .float64 raw' :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc', hdom']; rfl)
    rw [hv2] at hvalueValid
    rw [hv2'] at hvalueValid'
    have hvalidRaw : raw.Valid := by
      simpa using hvalueValid
    have hvalidRaw' : raw'.Valid := by
      simpa using hvalueValid'
    have hps : (env.lookup .here).pshape = .record :: rest := recordHeadParams?_some hP
    have hps' : (env'.lookup .here).pshape = .record :: rest' := recordHeadParams?_some hP'
    have hPeq := recordHeadParams?_eq_of_controlRel hctrlH
    rw [hP, hP'] at hPeq
    have hrest_eq : rest = rest' := Option.some.inj hPeq
    subst hrest_eq
    subst hw; subst hw'
    obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
    have bridge_D := recordsAlongBottom_liftMapRowsFloat64_recordHead
      RawNDArray.normalizeRowFloat raw rest hvalidRaw
      (fun r => RawNDArray.normalizeRowFloat_shape r)
      (fun s d => RawNDArray.normalizeRowFloat_data_length s d)
    have bridge_D' := recordsAlongBottom_liftMapRowsFloat64_recordHead
      RawNDArray.normalizeRowFloat raw' rest hvalidRaw'
      (fun r => RawNDArray.normalizeRowFloat_shape r)
      (fun s d => RawNDArray.normalizeRowFloat_data_length s d)
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    have hval :
        RawNDArrayValue.recordsAlongBottom (.record :: rest) (.float64 raw) =
          (env.lookup .here).records.map
            (env.lookup .here).storage.valueRecord := by
      rw [← hps, ← hv2]
      exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env.lookup .here)
    have hvr :
        (env.lookup .here).storage.valueRecord =
          (env'.lookup .here).storage.valueRecord :=
      PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq hctrlH)
    have hval' :
        RawNDArrayValue.recordsAlongBottom (.record :: rest) (.float64 raw') =
          (env'.lookup .here).records.map
            (env.lookup .here).storage.valueRecord := by
      have hbase :=
        PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
          (env'.lookup .here)
      rw [hps', hv2'] at hbase
      rw [← hvr] at hbase
      exact hbase
    show lcsDist _ _ ≤ (env.lookup .here).bound
    simp only [PrivNDArray.records, PrivNDArrayStorage.records]
    rw [hv2, hv2']
    simp only [RawNDArrayValue.normalizeFloat]
    rw [RawNDArray.l2NormalizeRowsFloat_eq_mapRows hvalidRaw,
      RawNDArray.l2NormalizeRowsFloat_eq_mapRows hvalidRaw']
    rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hctrlH.1.symm,
        hps,
        bridge_D, bridge_D', hval, hval', List.map_map, List.map_map]
    exact (lcsDist_map_le _ _ _).trans hdist
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have ⟨hvalueValid, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨hvalueValid', _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    simp only [normalizeL2Float64NDArrayImpl, Prod.mk.injEq] at h₁ h₂
    obtain ⟨hres₁, hc₁⟩ := h₁; obtain ⟨hres₂, hc₂⟩ := h₂
    cases hc₁; cases hc₂
    obtain ⟨rest, finite, linf, l1, l2, _, hP, hdom, hw⟩ :=
      normalizeFloatNDArrayResult_ok_inv hres₁
    obtain ⟨rest', finite', linf', l1', l2', _, hP', hdom', hw'⟩ :=
      normalizeFloatNDArrayResult_ok_inv hres₂
    let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
    let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
    have hv2 : (env.lookup .here).value = .float64 raw :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc, hdom]; rfl)
    have hv2' : (env'.lookup .here).value = .float64 raw' :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc', hdom']; rfl)
    rw [hv2] at hvalueValid
    rw [hv2'] at hvalueValid'
    have hvalidRaw : raw.Valid := by
      simpa using hvalueValid
    have hvalidRaw' : raw'.Valid := by
      simpa using hvalueValid'
    have hps : (env.lookup .here).pshape = .record :: rest := recordHeadParams?_some hP
    have hps' : (env'.lookup .here).pshape = .record :: rest' := recordHeadParams?_some hP'
    subst hw; subst hw'
    refine alignPreserved hinv.sourceAlign .here
      .privNDArray .privNDArray
      (fun rec =>
        liftMapRowsFloat64 RawNDArray.normalizeRowFloat
          ((env.lookup .here).storage.valueRecord rec))
      rfl rfl ?_hcr ?_hcr'
      (Nat.le_refl _) rfl
      (fun xs ys => lcsDist_map_le _ _ _)
      (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
        simp [RecordMetricSpec.UserMapCoherentOn])
      (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
        simp [RecordMetricSpec.UserMetadataCoherent])
      hmono trivial
    case _hcr =>
      have hval :
          RawNDArrayValue.recordsAlongBottom (.record :: rest) (.float64 raw) =
            (env.lookup .here).records.map
              (env.lookup .here).storage.valueRecord := by
        have hbase :=
          PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
            (env.lookup .here)
        rw [hv2, hps] at hbase
        exact hbase
      rw [hv2]
      simp only [RawNDArrayValue.normalizeFloat]
      dsimp [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [RawNDArray.l2NormalizeRowsFloat_eq_mapRows hvalidRaw]
      rw [hps]
      rw [← RawNDArrayValue.recordsAlongBottom_float64]
      rw [recordsAlongBottom_liftMapRowsFloat64_recordHead
          RawNDArray.normalizeRowFloat raw rest hvalidRaw
          (fun r => RawNDArray.normalizeRowFloat_shape r)
          (fun s d => RawNDArray.normalizeRowFloat_data_length s d),
        hval, List.map_map]
      simp [
        PrivNDArray.records, PrivNDArrayStorage.records, hps, Function.comp_def]
    case _hcr' =>
      have hvr :
          (env.lookup .here).storage.valueRecord =
            (env'.lookup .here).storage.valueRecord :=
        PrivNDArrayStorage.valueRecord_eq_of_controlRel
          (PrivNDArray.ControlRel.storage_eq (hinv.control.lookup .here))
      have hval' :
          RawNDArrayValue.recordsAlongBottom (.record :: rest') (.float64 raw') =
            (env'.lookup .here).records.map
              (env.lookup .here).storage.valueRecord := by
        have hbase :=
          PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
            (env'.lookup .here)
        rw [hv2', hps'] at hbase
        rw [← hvr] at hbase
        exact hbase
      rw [hv2']
      simp only [RawNDArrayValue.normalizeFloat]
      dsimp [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [RawNDArray.l2NormalizeRowsFloat_eq_mapRows hvalidRaw']
      rw [hps']
      rw [← RawNDArrayValue.recordsAlongBottom_float64]
      rw [recordsAlongBottom_liftMapRowsFloat64_recordHead
          RawNDArray.normalizeRowFloat raw' rest' hvalidRaw'
          (fun r => RawNDArray.normalizeRowFloat_shape r)
          (fun s d => RawNDArray.normalizeRowFloat_data_length s d),
        hval', List.map_map]
      simp [
        PrivNDArray.records, PrivNDArrayStorage.records, hps', Function.comp_def])

theorem maxConstFloat_liftMap (a : Float) (x : RawNDArray Float) :
    RawNDArrayValue.float64 (RawNDArray.maxConstFloat a x)
      = liftMapFloat64 (fun v =>
          if v.isNaN then v
          else if a.isNaN then a
          else if v == 0 && a == 0 then v + a
          else if v < a then a else v) (.float64 x) := rfl

def maxConstFloat64NDArrayRuleSound :
    RuleSoundness maxConstFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [maxConstFloat64NDArrayImpl, hdom])
  control_sound := control_sound_same_counter (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [maxConstFloat64NDArrayImpl, hdom]) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    obtain ⟨hps, ha, hd, hb, hmr⟩ := hctrl_cs.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    show ResultControlRel _ (maxConstFloat64NDArrayImpl env c).1
      (maxConstFloat64NDArrayImpl env' c).1
    dsimp only [maxConstFloat64NDArrayImpl, RuleImpl]
    rw [← hA]
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        exact ⟨hps, ha, rfl, hb, hmr.1, trivial⟩
    | int64 linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    | uint64 linf =>
        have hdom' : (env'.lookup .here).domain = .uint64 linf := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    )
  metadata_sound := by
    intro env w c c' envVal happly
    refine { shape := ?_, domain := ?_, size := ?_, provenance := ?_ }
    · -- shape
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [maxConstFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          have hv : (env.lookup .here).value =
              .float64 (env.lookup .here).value.toFloat64 :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc, hdom]; rfl)
          rw [hv] at hvalid
          refine ⟨?_, ?_, hone, ?_⟩
          · rw [hv]
            exact RawNDArray.map_valid hvalid
          · rw [RawNDArrayValue.maxConstFloat_shape_of_dtype _ _ (by rw [hdtc, hdom]; rfl)]
            exact hsh
          · rw [RawNDArrayValue.maxConstFloat_dtype]
            rfl
      | int64 _ _ _ => simp [maxConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [maxConstFloat64NDArrayImpl, hdom] at happly
    · -- domain: claim-free output
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [maxConstFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          intro rec hrec
          exact NDArrayDomain.checkRawRecord_top_float64
            (RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec)
      | int64 _ _ _ => simp [maxConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [maxConstFloat64NDArrayImpl, hdom] at happly
    · -- size: maxConstFloat preserves shape
      have ⟨_, hsh, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [maxConstFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
          have hv : (env.lookup .here).value =
              .float64 (env.lookup .here).value.toFloat64 :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc, hdom]; rfl)
          unfold PrivNDArray.SizeValid at hsz ⊢
          exact recordsCappedBy_of_length_eq hsz (by
            rw [hv]
            change
              (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (RawNDArrayValue.float64
                  (RawNDArray.maxConstFloat (env.lookup (.there .here))
                    (env.lookup .here).value.toFloat64))).length =
              (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (RawNDArrayValue.float64 (env.lookup .here).value.toFloat64)).length
            rw [maxConstFloat_liftMap, liftMapFloat64_recordsAlongBottom]
            simp)
      | int64 _ _ _ => simp [maxConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [maxConstFloat64NDArrayImpl, hdom] at happly
    · -- provenance: max with arbitrary float constant is not lattice-preserving.
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [maxConstFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly
          cases hw
          simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
      | int64 _ _ _ => simp [maxConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [maxConstFloat64NDArrayImpl, hdom] at happly
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    obtain ⟨hps, _, hd, _, _⟩ := hctrl.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [maxConstFloat64NDArrayImpl, RuleImpl] at happly₁ happly₂
    rw [← hA] at happly₂
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hd]; exact hdom
        simp only [hdom, hdom', Prod.mk.injEq] at happly₁ happly₂
        obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
        cases hw; cases hw'
        obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
        refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
        let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
        let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
        have hv : (env.lookup .here).value = .float64 raw :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc, hdom]; rfl)
        have hv' : (env'.lookup .here).value = .float64 raw' :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc', hdom']; rfl)
        have hval :
            RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
              (.float64 raw) =
              (env.lookup .here).records.map
                (env.lookup .here).storage.valueRecord := by
          rw [← hv]
          exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
            (env.lookup .here)
        have hvr :
            (env.lookup .here).storage.valueRecord =
              (env'.lookup .here).storage.valueRecord :=
          PrivNDArrayStorage.valueRecord_eq_of_controlRel
            (PrivNDArray.ControlRel.storage_eq (hctrl.lookup .here))
        have hval' :
            RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
              (.float64 raw') =
              (env'.lookup .here).records.map
                (env.lookup .here).storage.valueRecord := by
          have hbase :=
            PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env'.lookup .here)
          rw [← hps, hv'] at hbase
          rw [← hvr] at hbase
          exact hbase
        show lcsDist _ _ ≤ (env.lookup .here).bound
        simp only [PrivNDArray.records, PrivNDArrayStorage.records]
        rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hps.symm,
            hv, hv']
        simp only [RawNDArrayValue.maxConstFloat]
        rw [maxConstFloat_liftMap, maxConstFloat_liftMap,
            liftMapFloat64_recordsAlongBottom,
            liftMapFloat64_recordsAlongBottom,
            hval, hval', List.map_map, List.map_map]
        exact (lcsDist_map_le _ _ _).trans hdist
    | int64 _ _ _ =>
        simp [hdom] at happly₁
    | uint64 _ =>
        simp [hdom] at happly₁
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hctrl.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [maxConstFloat64NDArrayImpl, RuleImpl] at h₁ h₂
    rw [← hA] at h₂
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hctrlH.2.2.1]; exact hdom
        simp only [hdom, hdom', Prod.mk.injEq] at h₁ h₂
        obtain ⟨hw, hc⟩ := h₁; obtain ⟨hw', hc'⟩ := h₂
        cases hw; cases hc; cases hw'; cases hc'
        let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
        let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
        have hv : (env.lookup .here).value = .float64 raw :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc, hdom]; rfl)
        have hv' : (env'.lookup .here).value = .float64 raw' :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc', hdom']; rfl)
        refine alignPreserved hinv.sourceAlign .here
          .privNDArray .privNDArray
          (fun rec =>
            liftMapFloat64 (fun v =>
              if v.isNaN then v
              else if (env.lookup (.there .here) : Float).isNaN then
                env.lookup (.there .here)
              else if v == 0 && (env.lookup (.there .here) : Float) == 0 then
                v + env.lookup (.there .here)
              else if v < env.lookup (.there .here) then
                env.lookup (.there .here)
              else v)
            ((env.lookup .here).storage.valueRecord rec))
          rfl rfl ?_hcr ?_hcr'
          (Nat.le_refl _) rfl
          (fun xs ys => lcsDist_map_le _ _ _)
          (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
            simp [RecordMetricSpec.UserMapCoherentOn])
          (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
            simp [RecordMetricSpec.UserMetadataCoherent])
          hmono trivial
        case _hcr =>
          have hval :
              RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (.float64 raw) =
                (env.lookup .here).records.map
                  (env.lookup .here).storage.valueRecord := by
            rw [← hv]
            exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env.lookup .here)
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [hv]
          simp only [RawNDArrayValue.maxConstFloat]
          rw [maxConstFloat_liftMap, liftMapFloat64_recordsAlongBottom,
              hval, List.map_map]
          simp [Function.comp_def]
        case _hcr' =>
          have hvr :
              (env.lookup .here).storage.valueRecord =
                (env'.lookup .here).storage.valueRecord :=
            PrivNDArrayStorage.valueRecord_eq_of_controlRel
              (PrivNDArray.ControlRel.storage_eq hctrlH)
          have hval' :
              RawNDArrayValue.recordsAlongBottom (env'.lookup .here).pshape
                (.float64 raw') =
                (env'.lookup .here).records.map
                  (env.lookup .here).storage.valueRecord := by
            have hbase :=
              PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                (env'.lookup .here)
            rw [hv'] at hbase
            rw [← hvr] at hbase
            exact hbase
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [hv']
          simp only [RawNDArrayValue.maxConstFloat]
          rw [maxConstFloat_liftMap, liftMapFloat64_recordsAlongBottom,
              hval', List.map_map]
          simp [Function.comp_def]
    | int64 _ _ _ =>
        simp [hdom] at h₁
    | uint64 _ =>
        simp [hdom] at h₁)

theorem gtConstFloat_liftMap (a : Float) (x : RawNDArray Float) :
    RawNDArrayValue.float64 (RawNDArray.gtConstFloat a x)
      = liftMapFloat64 (fun v => if a < v then (1.0 : Float) else 0.0) (.float64 x) := rfl

def gtConstFloat64NDArrayRuleSound :
    RuleSoundness gtConstFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [gtConstFloat64NDArrayImpl, hdom])
  control_sound := control_sound_same_counter (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [gtConstFloat64NDArrayImpl, hdom]) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    obtain ⟨hps, ha, hd, hb, hmr⟩ := hctrl_cs.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    show ResultControlRel _ (gtConstFloat64NDArrayImpl env c).1
      (gtConstFloat64NDArrayImpl env' c).1
    dsimp only [gtConstFloat64NDArrayImpl, RuleImpl]
    rw [← hA]
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        exact ⟨hps, ha, rfl, hb, hmr.1, trivial⟩
    | int64 linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    | uint64 linf =>
        have hdom' : (env'.lookup .here).domain = .uint64 linf := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    )
  metadata_sound := by
    intro env w c c' envVal happly
    refine { shape := ?_, domain := ?_, size := ?_, provenance := ?_ }
    · -- shape
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [gtConstFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          have hv : (env.lookup .here).value =
              .float64 (env.lookup .here).value.toFloat64 :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc, hdom]; rfl)
          rw [hv] at hvalid
          refine ⟨?_, ?_, hone, ?_⟩
          · rw [hv]
            exact RawNDArray.map_valid hvalid
          · rw [RawNDArrayValue.gtConstFloat_shape_of_dtype _ _ (by rw [hdtc, hdom]; rfl)]
            exact hsh
          · rw [RawNDArrayValue.gtConstFloat_dtype]
            rfl
      | int64 _ _ _ => simp [gtConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [gtConstFloat64NDArrayImpl, hdom] at happly
    · -- domain: claim-free output
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [gtConstFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          intro rec hrec
          exact NDArrayDomain.checkRawRecord_top_float64
            (RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec)
      | int64 _ _ _ => simp [gtConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [gtConstFloat64NDArrayImpl, hdom] at happly
    · -- size: gtConstFloat preserves shape
      have ⟨_, hsh, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [gtConstFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
          have hv : (env.lookup .here).value =
              .float64 (env.lookup .here).value.toFloat64 :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc, hdom]; rfl)
          unfold PrivNDArray.SizeValid at hsz ⊢
          exact recordsCappedBy_of_length_eq hsz (by
            rw [hv]
            change
              (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (RawNDArrayValue.float64
                  (RawNDArray.gtConstFloat (env.lookup (.there .here))
                    (env.lookup .here).value.toFloat64))).length =
              (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (RawNDArrayValue.float64 (env.lookup .here).value.toFloat64)).length
            rw [gtConstFloat_liftMap, liftMapFloat64_recordsAlongBottom]
            simp)
      | int64 _ _ _ => simp [gtConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [gtConstFloat64NDArrayImpl, hdom] at happly
    · -- provenance: comparison outputs are not float lattice values.
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [gtConstFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly
          cases hw
          simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
      | int64 _ _ _ => simp [gtConstFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [gtConstFloat64NDArrayImpl, hdom] at happly
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    obtain ⟨hps, _, hd, _, _⟩ := hctrl.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [gtConstFloat64NDArrayImpl, RuleImpl] at happly₁ happly₂
    rw [← hA] at happly₂
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hd]; exact hdom
        simp only [hdom, hdom', Prod.mk.injEq] at happly₁ happly₂
        obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
        cases hw; cases hw'
        obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
        refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
        let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
        let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
        have hv : (env.lookup .here).value = .float64 raw :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc, hdom]; rfl)
        have hv' : (env'.lookup .here).value = .float64 raw' :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc', hdom']; rfl)
        have hval :
            RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
              (.float64 raw) =
              (env.lookup .here).records.map
                (env.lookup .here).storage.valueRecord := by
          rw [← hv]
          exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
            (env.lookup .here)
        have hvr :
            (env.lookup .here).storage.valueRecord =
              (env'.lookup .here).storage.valueRecord :=
          PrivNDArrayStorage.valueRecord_eq_of_controlRel
            (PrivNDArray.ControlRel.storage_eq (hctrl.lookup .here))
        have hval' :
            RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
              (.float64 raw') =
              (env'.lookup .here).records.map
                (env.lookup .here).storage.valueRecord := by
          have hbase :=
            PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env'.lookup .here)
          rw [← hps, hv'] at hbase
          rw [← hvr] at hbase
          exact hbase
        show lcsDist _ _ ≤ (env.lookup .here).bound
        simp only [PrivNDArray.records, PrivNDArrayStorage.records]
        rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hps.symm,
            hv, hv']
        simp only [RawNDArrayValue.gtConstFloat]
        rw [gtConstFloat_liftMap, gtConstFloat_liftMap,
            liftMapFloat64_recordsAlongBottom,
            liftMapFloat64_recordsAlongBottom,
            hval, hval', List.map_map, List.map_map]
        exact (lcsDist_map_le _ _ _).trans hdist
    | int64 _ _ _ =>
        simp [hdom] at happly₁
    | uint64 _ =>
        simp [hdom] at happly₁
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hctrl.lookup .here
    have hA : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [gtConstFloat64NDArrayImpl, RuleImpl] at h₁ h₂
    rw [← hA] at h₂
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hctrlH.2.2.1]; exact hdom
        simp only [hdom, hdom', Prod.mk.injEq] at h₁ h₂
        obtain ⟨hw, hc⟩ := h₁; obtain ⟨hw', hc'⟩ := h₂
        cases hw; cases hc; cases hw'; cases hc'
        let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
        let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
        have hv : (env.lookup .here).value = .float64 raw :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc, hdom]; rfl)
        have hv' : (env'.lookup .here).value = .float64 raw' :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc', hdom']; rfl)
        refine alignPreserved hinv.sourceAlign .here
          .privNDArray .privNDArray
          (fun rec =>
            liftMapFloat64 (fun v =>
              if env.lookup (.there .here) < v
              then (1.0 : Float) else 0.0)
            ((env.lookup .here).storage.valueRecord rec))
          rfl rfl ?_hcr ?_hcr'
          (Nat.le_refl _) rfl
          (fun xs ys => lcsDist_map_le _ _ _)
          (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
            simp [RecordMetricSpec.UserMapCoherentOn])
          (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
            simp [RecordMetricSpec.UserMetadataCoherent])
          hmono trivial
        case _hcr =>
          have hval :
              RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (.float64 raw) =
                (env.lookup .here).records.map
                  (env.lookup .here).storage.valueRecord := by
            rw [← hv]
            exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env.lookup .here)
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [hv]
          simp only [RawNDArrayValue.gtConstFloat]
          rw [gtConstFloat_liftMap, liftMapFloat64_recordsAlongBottom,
              hval, List.map_map]
          rfl
        case _hcr' =>
          have hvr :
              (env.lookup .here).storage.valueRecord =
                (env'.lookup .here).storage.valueRecord :=
            PrivNDArrayStorage.valueRecord_eq_of_controlRel
              (PrivNDArray.ControlRel.storage_eq hctrlH)
          have hval' :
              RawNDArrayValue.recordsAlongBottom (env'.lookup .here).pshape
                (.float64 raw') =
                (env'.lookup .here).records.map
                  (env.lookup .here).storage.valueRecord := by
            have hbase :=
              PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                (env'.lookup .here)
            rw [hv'] at hbase
            rw [← hvr] at hbase
            exact hbase
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [hv']
          simp only [RawNDArrayValue.gtConstFloat]
          rw [gtConstFloat_liftMap, liftMapFloat64_recordsAlongBottom,
              hval', List.map_map]
          rfl
    | int64 _ _ _ =>
        simp [hdom] at h₁
    | uint64 _ =>
        simp [hdom] at h₁)

theorem expFloat_liftMap (x : RawNDArray Float) :
    RawNDArrayValue.float64 (RawNDArray.expFloat x)
      = liftMapFloat64 Float.exp (.float64 x) := rfl

def expFloat64NDArrayRuleSound :
    RuleSoundness expFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [expFloat64NDArrayImpl, hdom])
  control_sound := control_sound_same_counter (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [expFloat64NDArrayImpl, hdom]) (by
    intro env env' c ctx
    obtain ⟨hps, ha, hd, hb, hmr⟩ := ctx.control.lookup .here
    show ResultControlRel _ (expFloat64NDArrayImpl env c).1
      (expFloat64NDArrayImpl env' c).1
    dsimp only [expFloat64NDArrayImpl, RuleImpl]
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        exact ⟨hps, ha, rfl, hb, hmr.1, trivial⟩
    | int64 linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    | uint64 linf =>
        have hdom' : (env'.lookup .here).domain = .uint64 linf := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    )
  metadata_sound := by
    intro env w c c' envVal happly
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- shape
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [expFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          have hv : (env.lookup .here).value =
              .float64 (env.lookup .here).value.toFloat64 :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc, hdom]; rfl)
          rw [hv] at hvalid
          refine ⟨?_, ?_, hone, ?_⟩
          · rw [hv]
            exact RawNDArray.map_valid hvalid
          · rw [RawNDArrayValue.expFloat_shape_of_dtype _ (by rw [hdtc, hdom]; rfl)]
            exact hsh
          · rw [RawNDArrayValue.expFloat_dtype]
            rfl
      | int64 _ _ _ => simp [expFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [expFloat64NDArrayImpl, hdom] at happly
    · -- domain: claim-free output
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [expFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          intro rec hrec
          exact NDArrayDomain.checkRawRecord_top_float64
            (RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec)
      | int64 _ _ _ => simp [expFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [expFloat64NDArrayImpl, hdom] at happly
    · -- size: expFloat (per-cell map) preserves shape
      have ⟨_, hsh, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [expFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
          have hv : (env.lookup .here).value =
              .float64 (env.lookup .here).value.toFloat64 :=
            RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
              rw [hdtc, hdom]; rfl)
          unfold PrivNDArray.SizeValid at hsz ⊢
          exact recordsCappedBy_of_length_eq hsz (by
            rw [hv]
            change
              (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (RawNDArrayValue.float64
                  (RawNDArray.expFloat (env.lookup .here).value.toFloat64))).length =
              (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (RawNDArrayValue.float64 (env.lookup .here).value.toFloat64)).length
            rw [expFloat_liftMap, liftMapFloat64_recordsAlongBottom]
            simp)
      | int64 _ _ _ => simp [expFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [expFloat64NDArrayImpl, hdom] at happly
    · -- provenance: exp is a non-lattice float operation.
      cases hdom : (env.lookup .here).domain with
      | float64 finite linf l1 l2 =>
          simp only [expFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly
          cases hw
          simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
      | int64 _ _ _ => simp [expFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [expFloat64NDArrayImpl, hdom] at happly
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    obtain ⟨hps, _, hd, _, _⟩ := hctrl.lookup .here
    dsimp only [expFloat64NDArrayImpl, RuleImpl] at happly₁ happly₂
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hd]; exact hdom
        simp only [hdom, hdom', Prod.mk.injEq] at happly₁ happly₂
        obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
        cases hw; cases hw'
        obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
        refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
        let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
        let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
        have hv : (env.lookup .here).value = .float64 raw :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc, hdom]; rfl)
        have hv' : (env'.lookup .here).value = .float64 raw' :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc', hdom']; rfl)
        have hval :
            RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
              (.float64 raw) =
              (env.lookup .here).records.map
                (env.lookup .here).storage.valueRecord := by
          rw [← hv]
          exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
            (env.lookup .here)
        have hvr :
            (env.lookup .here).storage.valueRecord =
              (env'.lookup .here).storage.valueRecord :=
          PrivNDArrayStorage.valueRecord_eq_of_controlRel
            (PrivNDArray.ControlRel.storage_eq (hctrl.lookup .here))
        have hval' :
            RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
              (.float64 raw') =
              (env'.lookup .here).records.map
                (env.lookup .here).storage.valueRecord := by
          have hbase :=
            PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env'.lookup .here)
          rw [← hps, hv'] at hbase
          rw [← hvr] at hbase
          exact hbase
        show lcsDist _ _ ≤ (env.lookup .here).bound
        simp only [PrivNDArray.records, PrivNDArrayStorage.records]
        rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hps.symm,
            hv, hv']
        simp only [RawNDArrayValue.expFloat]
        rw [expFloat_liftMap, expFloat_liftMap,
            liftMapFloat64_recordsAlongBottom,
            liftMapFloat64_recordsAlongBottom,
            hval, hval', List.map_map, List.map_map]
        exact (lcsDist_map_le _ _ _).trans hdist
    | int64 _ _ _ =>
        simp [hdom] at happly₁
    | uint64 _ =>
        simp [hdom] at happly₁
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hinv.control.lookup .here
    dsimp only [expFloat64NDArrayImpl, RuleImpl] at h₁ h₂
    cases hdom : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hctrlH.2.2.1]; exact hdom
        simp only [hdom, hdom', Prod.mk.injEq] at h₁ h₂
        obtain ⟨hw, hc⟩ := h₁; obtain ⟨hw', hc'⟩ := h₂
        cases hw; cases hc; cases hw'; cases hc'
        let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
        let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
        have hv : (env.lookup .here).value = .float64 raw :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc, hdom]; rfl)
        have hv' : (env'.lookup .here).value = .float64 raw' :=
          RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
            rw [hdtc', hdom']; rfl)
        refine alignPreserved hinv.sourceAlign .here
          .privNDArray .privNDArray
          (fun rec =>
            liftMapFloat64 Float.exp
              ((env.lookup .here).storage.valueRecord rec))
          rfl rfl ?_hcr ?_hcr'
          (Nat.le_refl _) rfl
          (fun xs ys => lcsDist_map_le _ _ _)
          (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
            simp [RecordMetricSpec.UserMapCoherentOn])
          (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
            simp [RecordMetricSpec.UserMetadataCoherent])
          hmono trivial
        case _hcr =>
          have hval :
              RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (.float64 raw) =
                (env.lookup .here).records.map
                  (env.lookup .here).storage.valueRecord := by
            rw [← hv]
            exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env.lookup .here)
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [hv]
          simp only [RawNDArrayValue.expFloat]
          rw [expFloat_liftMap, liftMapFloat64_recordsAlongBottom,
              hval, List.map_map]
          rfl
        case _hcr' =>
          have hvr :
              (env.lookup .here).storage.valueRecord =
                (env'.lookup .here).storage.valueRecord :=
            PrivNDArrayStorage.valueRecord_eq_of_controlRel
              (PrivNDArray.ControlRel.storage_eq hctrlH)
          have hval' :
              RawNDArrayValue.recordsAlongBottom (env'.lookup .here).pshape
                (.float64 raw') =
                (env'.lookup .here).records.map
                  (env.lookup .here).storage.valueRecord := by
            have hbase :=
              PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                (env'.lookup .here)
            rw [hv'] at hbase
            rw [← hvr] at hbase
            exact hbase
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [hv']
          simp only [RawNDArrayValue.expFloat]
          rw [expFloat_liftMap, liftMapFloat64_recordsAlongBottom,
              hval', List.map_map]
          rfl
    | int64 _ _ _ =>
        simp [hdom] at h₁
    | uint64 _ =>
        simp [hdom] at h₁)

structure SoftmaxFloatOk (v : PrivNDArray) (out : PrivNDArray) : Type where
  rest : PrivShape
  finite : Bool
  linf : Option Float
  l1 : Option Float
  l2 : Option Float
  hP : recordHeadParams? v = some rest
  hdom : v.domain = .float64 finite linf l1 l2
  hOut : out = { storage := .plain (v.value.softmaxFloat),
                 pshape := v.pshape,
                 align := v.align,
                 bound := v.bound,
                 domain := .float64 false (some (1.0 : Float))
                            (some (1.0 : Float)) none,
                 maxRecords := v.maxRecords }

def softmaxFloatNDArrayResult_ok_inv {v : PrivNDArray} {out : PrivNDArray}
    (h : softmaxFloatNDArrayResult v = .ok out) : SoftmaxFloatOk v out := by
  unfold softmaxFloatNDArrayResult at h
  cases hP : recordHeadParams? v with
  | none => rw [hP] at h; cases h
  | some rest =>
      rw [hP] at h
      dsimp only at h
      cases hdom : v.domain with
      | int64 _ _ _ => rw [hdom] at h; cases h
      | uint64 _ => rw [hdom] at h; cases h
      | float64 finite linf l1 l2 =>
          rw [hdom] at h
          cases h
          exact ⟨rest, finite, linf, l1, l2, hP, hdom, rfl⟩

def softmaxFloat64NDArrayRuleSound :
    RuleSoundness softmaxFloat64NDArrayImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    have hc := hctrl_cs.lookup .here
    obtain ⟨hps, ha, hd, hb, hmr⟩ := hc
    have hPeq := recordHeadParams?_eq_of_controlRel (hctrl_cs.lookup .here)
    have hdt : (env.lookup .here).value.dtype = (env'.lookup .here).value.dtype :=
      PrivNDArray.value_dtype_eq_of_domain_eq hd
        (ctx.valid.metadata .here) (ctx.valid'.metadata .here)
    show ResultControlRel _ (softmaxFloat64NDArrayImpl env c).1
      (softmaxFloat64NDArrayImpl env' c).1
    dsimp only [softmaxFloat64NDArrayImpl, RuleImpl]
    unfold softmaxFloatNDArrayResult
    cases hP : recordHeadParams? (env.lookup .here) with
      | none =>
          have hP' : recordHeadParams? (env'.lookup .here) = none := hPeq ▸ hP
          rw [hP']
          exact (rfl : PrivJailError.shapeMismatch = PrivJailError.shapeMismatch)
      | some rest =>
          have hP' : recordHeadParams? (env'.lookup .here) = some rest := hPeq ▸ hP
          rw [hP']
          dsimp only
          cases hdom : (env.lookup .here).domain with
          | float64 finite linf l1 l2 =>
              have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
                rw [← hd]; exact hdom
              rw [hdom']
              exact ⟨hps, ha, rfl, hb, hmr.1, trivial⟩
          | int64 linf l1 l2 =>
              have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
                rw [← hd]; exact hdom
              rw [hdom']
              exact (rfl : PrivJailError.domainMismatch = PrivJailError.domainMismatch)
          | uint64 linf =>
              have hdom' : (env'.lookup .here).domain = .uint64 linf := by
                rw [← hd]; exact hdom
              rw [hdom']
              exact (rfl : PrivJailError.domainMismatch = PrivJailError.domainMismatch)
    )
  metadata_sound := by
    intro env w c c' envVal happly
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- shape
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      simp only [softmaxFloat64NDArrayImpl, Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨rest, finite, linf, l1, l2, hP, hdom, hw⟩ :=
        softmaxFloatNDArrayResult_ok_inv hres
      let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
      have hv : (env.lookup .here).value = .float64 raw :=
        RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
          rw [hdtc, hdom]; rfl)
      rw [hv] at hvalid hsh
      have hvalidRaw : raw.Valid := by
        simpa using hvalid
      have hps : (env.lookup .here).pshape = .record :: rest := recordHeadParams?_some hP
      have hshapeRaw : raw.shape ≠ [] := by
        apply shapeValid_record_nonempty (rest := rest)
        rw [← hps]
        exact hsh
      subst hw
      rw [hv]
      simp only [RawNDArrayValue.softmaxFloat]
      rw [RawNDArray.softmaxRowsFloat_eq_mapRows hvalidRaw hshapeRaw]
      refine ⟨?_, ?_, hone, rfl⟩
      · show (raw.mapRows RawNDArray.softmaxRowFloat).Valid
        exact RawNDArray.mapRows_valid hvalidRaw
          (fun s d => RawNDArray.softmaxRowFloat_data_length s d)
      · show shapeValid (env.lookup .here).pshape (raw.mapRows _).shape
        rw [RawNDArray.mapRows_shape]
        exact hsh
    · -- domain: claim-only output (finite = false, declared 1.0s)
      simp only [softmaxFloat64NDArrayImpl, Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨rest, finite, linf, l1, l2, hP, hdom, hw⟩ :=
        softmaxFloatNDArrayResult_ok_inv hres
      subst hw
      intro rec hrec
      have hdt := RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec
      cases rec with
      | float64 _ =>
          intro hf
          cases hf
      | int64 _ =>
          rw [RawNDArrayValue.softmaxFloat_dtype] at hdt
          cases hdt
      | uint64 _ =>
          rw [RawNDArrayValue.softmaxFloat_dtype] at hdt
          cases hdt
    · -- size: softmaxRowsFloat (mapRows) preserves shape
      have ⟨hvalid, hsh_in, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      simp only [softmaxFloat64NDArrayImpl, Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨rest, finite, linf, l1, l2, hP, hdom, hw⟩ :=
        softmaxFloatNDArrayResult_ok_inv hres
      let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
      have hv : (env.lookup .here).value = .float64 raw :=
        RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
          rw [hdtc, hdom]; rfl)
      rw [hv] at hvalid hsh_in
      have hvalidRaw : raw.Valid := by
        simpa using hvalid
      change shapeValid (env.lookup .here).pshape raw.shape at hsh_in
      have hps : (env.lookup .here).pshape = .record :: rest := recordHeadParams?_some hP
      have hshapeRaw : raw.shape ≠ [] := by
        apply shapeValid_record_nonempty (rest := rest)
        rw [← hps]
        exact hsh_in
      subst hw
      have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      unfold PrivNDArray.SizeValid at hsz ⊢
      show recordsCappedBy (env.lookup .here).maxRecords _
      apply recordsCappedBy_of_length_eq hsz
      change ((RawNDArrayValue.float64 raw.softmaxRowsFloat).recordsAlongBottom
                (env.lookup .here).pshape).length = _
      rw [hv]
      simp only [RawNDArrayValue.recordsAlongBottom_float64, List.length_map]
      rw [RawNDArray.softmaxRowsFloat_eq_mapRows hvalidRaw hshapeRaw]
      have hsh_out : shapeValid (env.lookup .here).pshape
          (raw.mapRows RawNDArray.softmaxRowFloat).shape := by
        rw [RawNDArray.mapRows_shape]; exact hsh_in
      rw [RawNDArray.recordsAlongBottom_length _ _ hsh_out,
          RawNDArray.recordsAlongBottom_length _ _ hsh_in,
          RawNDArray.mapRows_shape]
    · -- provenance: softmax is a non-lattice float operation.
      simp only [softmaxFloat64NDArrayImpl, Prod.mk.injEq] at happly
      obtain ⟨hres, _⟩ := happly
      obtain ⟨rest, finite, linf, l1, l2, hP, hdom, hw⟩ :=
        softmaxFloatNDArrayResult_ok_inv hres
      subst hw
      simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hvalid_env := hinv.valid
    have hvalid_env' := hinv.valid'
    have ⟨hvalueValid, _, _, hdtc⟩ := (hvalid_env.metadata (ty := .privNDArray) .here).shape
    have ⟨hvalueValid', _, _, hdtc'⟩ := (hvalid_env'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hinv.control.lookup .here
    simp only [softmaxFloat64NDArrayImpl, Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := happly₁; obtain ⟨hres₂, _⟩ := happly₂
    obtain ⟨rest, finite, linf, l1, l2, hP, hdom, hw⟩ :=
      softmaxFloatNDArrayResult_ok_inv hres₁
    obtain ⟨rest', finite', linf', l1', l2', hP', hdom', hw'⟩ :=
      softmaxFloatNDArrayResult_ok_inv hres₂
    let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
    let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
    have hv2 : (env.lookup .here).value = .float64 raw :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc, hdom]; rfl)
    have hv2' : (env'.lookup .here).value = .float64 raw' :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc', hdom']; rfl)
    rw [hv2] at hvalueValid
    rw [hv2'] at hvalueValid'
    have hvalidRaw : raw.Valid := by
      simpa using hvalueValid
    have hvalidRaw' : raw'.Valid := by
      simpa using hvalueValid'
    have hps : (env.lookup .here).pshape = .record :: rest := recordHeadParams?_some hP
    have hps' : (env'.lookup .here).pshape = .record :: rest' := recordHeadParams?_some hP'
    have hshapeRaw : raw.shape ≠ [] := by
      apply shapeValid_record_nonempty (rest := rest)
      rw [← hps]
      exact (by

        simpa [hv2] using (hvalid_env.metadata (ty := .privNDArray) .here).shape.2.1)
    have hshapeRaw' : raw'.shape ≠ [] := by
      apply shapeValid_record_nonempty (rest := rest')
      rw [← hps']
      exact (by

        simpa [hv2'] using (hvalid_env'.metadata (ty := .privNDArray) .here).shape.2.1)
    have hPeq := recordHeadParams?_eq_of_controlRel hctrlH
    rw [hP, hP'] at hPeq
    have hrest_eq : rest = rest' := Option.some.inj hPeq
    subst hrest_eq
    subst hw; subst hw'
    obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
    have bridge_D := recordsAlongBottom_liftMapRowsFloat64_recordHead
      RawNDArray.softmaxRowFloat raw rest hvalidRaw
      (fun r => RawNDArray.softmaxRowFloat_shape r)
      (fun s d => RawNDArray.softmaxRowFloat_data_length s d)
    have bridge_D' := recordsAlongBottom_liftMapRowsFloat64_recordHead
      RawNDArray.softmaxRowFloat raw' rest hvalidRaw'
      (fun r => RawNDArray.softmaxRowFloat_shape r)
      (fun s d => RawNDArray.softmaxRowFloat_data_length s d)
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    have hval :
        RawNDArrayValue.recordsAlongBottom (.record :: rest) (.float64 raw) =
          (env.lookup .here).records.map
            (env.lookup .here).storage.valueRecord := by
      rw [← hps, ← hv2]
      exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
        (env.lookup .here)
    have hvr :
        (env.lookup .here).storage.valueRecord =
          (env'.lookup .here).storage.valueRecord :=
      PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq hctrlH)
    have hval' :
        RawNDArrayValue.recordsAlongBottom (.record :: rest) (.float64 raw') =
          (env'.lookup .here).records.map
            (env.lookup .here).storage.valueRecord := by
      have hbase :=
        PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
          (env'.lookup .here)
      rw [hps', hv2'] at hbase
      rw [← hvr] at hbase
      exact hbase
    show lcsDist _ _ ≤ (env.lookup .here).bound
    simp only [PrivNDArray.records, PrivNDArrayStorage.records]
    rw [hv2, hv2']
    simp only [RawNDArrayValue.softmaxFloat]
    rw [RawNDArray.softmaxRowsFloat_eq_mapRows hvalidRaw hshapeRaw,
      RawNDArray.softmaxRowsFloat_eq_mapRows hvalidRaw' hshapeRaw']
    rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hctrlH.1.symm,
        hps,
        bridge_D, bridge_D', hval, hval', List.map_map, List.map_map]
    exact (lcsDist_map_le _ _ _).trans hdist
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hvalid_env := hinv.valid
    have hvalid_env' := hinv.valid'
    have ⟨hvalueValid, _, _, hdtc⟩ := (hvalid_env.metadata (ty := .privNDArray) .here).shape
    have ⟨hvalueValid', _, _, hdtc'⟩ := (hvalid_env'.metadata (ty := .privNDArray) .here).shape
    simp only [softmaxFloat64NDArrayImpl, Prod.mk.injEq] at h₁ h₂
    obtain ⟨hres₁, hc₁⟩ := h₁; obtain ⟨hres₂, hc₂⟩ := h₂
    cases hc₁; cases hc₂
    obtain ⟨rest, finite, linf, l1, l2, hP, hdom, hw⟩ :=
      softmaxFloatNDArrayResult_ok_inv hres₁
    obtain ⟨rest', finite', linf', l1', l2', hP', hdom', hw'⟩ :=
      softmaxFloatNDArrayResult_ok_inv hres₂
    let raw : RawNDArray Float := (env.lookup .here).value.toFloat64
    let raw' : RawNDArray Float := (env'.lookup .here).value.toFloat64
    have hv2 : (env.lookup .here).value = .float64 raw :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc, hdom]; rfl)
    have hv2' : (env'.lookup .here).value = .float64 raw' :=
      RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 (by
        rw [hdtc', hdom']; rfl)
    rw [hv2] at hvalueValid
    rw [hv2'] at hvalueValid'
    have hvalidRaw : raw.Valid := by
      simpa using hvalueValid
    have hvalidRaw' : raw'.Valid := by
      simpa using hvalueValid'
    have hps : (env.lookup .here).pshape = .record :: rest := recordHeadParams?_some hP
    have hps' : (env'.lookup .here).pshape = .record :: rest' := recordHeadParams?_some hP'
    have hshapeRaw : raw.shape ≠ [] := by
      apply shapeValid_record_nonempty (rest := rest)
      rw [← hps]
      exact (by

        simpa [hv2] using (hvalid_env.metadata (ty := .privNDArray) .here).shape.2.1)
    have hshapeRaw' : raw'.shape ≠ [] := by
      apply shapeValid_record_nonempty (rest := rest')
      rw [← hps']
      exact (by

        simpa [hv2'] using (hvalid_env'.metadata (ty := .privNDArray) .here).shape.2.1)
    subst hw; subst hw'
    refine alignPreserved hinv.sourceAlign .here
      .privNDArray .privNDArray
      (fun rec =>
        liftMapRowsFloat64 RawNDArray.softmaxRowFloat
          ((env.lookup .here).storage.valueRecord rec))
      rfl rfl ?_hcr ?_hcr'
      (Nat.le_refl _) rfl
      (fun xs ys => lcsDist_map_le _ _ _)
      (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
        simp [RecordMetricSpec.UserMapCoherentOn])
      (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
        simp [RecordMetricSpec.UserMetadataCoherent])
      hmono trivial
    case _hcr =>
      have hval :
          RawNDArrayValue.recordsAlongBottom (.record :: rest) (.float64 raw) =
            (env.lookup .here).records.map
              (env.lookup .here).storage.valueRecord := by
        rw [← hps, ← hv2]
        exact PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
          (env.lookup .here)
      rw [hv2]
      simp only [RawNDArrayValue.softmaxFloat]
      rw [RawNDArray.softmaxRowsFloat_eq_mapRows hvalidRaw hshapeRaw]
      simp only [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [hps,
          recordsAlongBottom_liftMapRowsFloat64_recordHead
            RawNDArray.softmaxRowFloat raw rest hvalidRaw
            (fun r => RawNDArray.softmaxRowFloat_shape r)
            (fun s d => RawNDArray.softmaxRowFloat_data_length s d),
          hval, List.map_map]
      simp only [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [hps]
      rfl
    case _hcr' =>
      have hvr :
          (env.lookup .here).storage.valueRecord =
            (env'.lookup .here).storage.valueRecord :=
        PrivNDArrayStorage.valueRecord_eq_of_controlRel
          (PrivNDArray.ControlRel.storage_eq (hinv.control.lookup .here))
      have hval' :
          RawNDArrayValue.recordsAlongBottom (.record :: rest') (.float64 raw') =
            (env'.lookup .here).records.map
              (env.lookup .here).storage.valueRecord := by
        have hbase :=
          PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
            (env'.lookup .here)
        rw [hps', hv2'] at hbase
        rw [← hvr] at hbase
        exact hbase
      rw [hv2']
      simp only [RawNDArrayValue.softmaxFloat]
      rw [RawNDArray.softmaxRowsFloat_eq_mapRows hvalidRaw' hshapeRaw']
      simp only [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [hps',
          recordsAlongBottom_liftMapRowsFloat64_recordHead
            RawNDArray.softmaxRowFloat raw' rest' hvalidRaw'
            (fun r => RawNDArray.softmaxRowFloat_shape r)
            (fun s d => RawNDArray.softmaxRowFloat_data_length s d),
          hval', List.map_map]
      simp only [PrivNDArray.records, PrivNDArrayStorage.records]
      rw [hps']
      rfl)

end PrivJail
