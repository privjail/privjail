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

import PrivJail.Rules.NDArray.Impls.Quantize
import PrivJail.Rules.NDArray.Proofs.Structural

noncomputable section

namespace PrivJail

/-! NDArray float-to-lattice quantization and public scale-selection proofs. -/

theorem quantizeNDArrayParams?_eq_of_controlRel {v v' : PrivNDArray}
    (hc : ControlRel .privNDArray v v') :
    quantizeNDArrayParams? v = quantizeNDArrayParams? v' := by
  unfold quantizeNDArrayParams?
  rw [hc.1, hc.2.2.1, hc.2.2.2.2.1]

/-- `params? = some` forces the domain dtype to float64 (with value
    coherence this rejects int64 buffers in the soundness proofs).
    The proof goes through the float-linf capability forwarder rather
    than duplicating the pshape × domain case tree. -/
theorem quantizeNDArrayParams?_dtype {v : PrivNDArray} {p : QuantizeNDArrayParams}
    (h : quantizeNDArrayParams? v = some p) :
    v.domain.dtype = .float64 := by
  -- Pshape-contradiction prelude (unchanged): only `[.record, .fixed D]`
  -- can yield `some`; all other pshapes simp-reduce `h` to `none = some`.
  cases hps : v.pshape with
  | nil => simp [quantizeNDArrayParams?, hps] at h
  | cons d rest =>
      cases d with
      | fixed _ => simp [quantizeNDArrayParams?, hps] at h
      | record =>
          cases rest with
          | nil => simp [quantizeNDArrayParams?, hps] at h
          | cons d2 rest2 =>
              cases d2 with
              | record => simp [quantizeNDArrayParams?, hps] at h
              | fixed D =>
                  cases rest2 with
                  | cons _ _ => simp [quantizeNDArrayParams?, hps] at h
                  | nil =>
                      -- Pshape is OK; extract floatRecordLinfBound? from h
                      -- via the new capability query.
                      cases hlinf : v.domain.floatRecordLinfBound? with
                      | none =>
                          simp [quantizeNDArrayParams?, hps, hlinf] at h
                      | some B =>
                          exact NDArrayDomain.dtype_eq_float64_of_floatRecordLinfBound?_some hlinf

theorem quantizeNDArrayParams?_pshape {v : PrivNDArray} {p : QuantizeNDArrayParams}
    (h : quantizeNDArrayParams? v = some p) :
    v.pshape = [.record, .fixed p.D] := by
  cases hps : v.pshape with
  | nil => simp [quantizeNDArrayParams?, hps] at h
  | cons d rest =>
      cases d with
      | fixed _ => simp [quantizeNDArrayParams?, hps] at h
      | record =>
          cases rest with
          | nil => simp [quantizeNDArrayParams?, hps] at h
          | cons d2 rest2 =>
              cases d2 with
              | record => simp [quantizeNDArrayParams?, hps] at h
              | fixed D =>
                  cases rest2 with
                  | cons _ _ => simp [quantizeNDArrayParams?, hps] at h
                  | nil =>
                      cases hlinf : v.domain.floatRecordLinfBound? with
                      | none => simp [quantizeNDArrayParams?, hps, hlinf] at h
                      | some B =>
                          cases hfin : v.domain.floatRecordsFinite
                          · simp [quantizeNDArrayParams?, hps, hlinf, hfin] at h
                          · cases hmr : v.maxRecords with
                            | none =>
                                simp [quantizeNDArrayParams?, hps, hlinf, hfin, hmr] at h
                            | some n =>
                                simp [quantizeNDArrayParams?, hps, hlinf, hfin, hmr] at h
                                cases h
                                rfl

/-- The per-cell quantize function (syntactically the RHS cell of
    `RawNDArray.quantizeChainInt64_eq_map`). -/
@[reducible] def quantizeCellFn (lo hi : Float) (k : ℕ) : Float → Int64 :=
  fun v =>
    let q := Float.toInt64 (v * ScalarPrim.natToFloat (2 ^ k))
    if q < quantizeBound k lo then quantizeBound k lo
    else if quantizeBound k hi < q then quantizeBound k hi else q

@[simp] theorem RawNDArrayValue.quantizeChainInt64_dtype
    (lo hi : Float) (k : ℕ) (v : RawNDArrayValue) :
    (v.quantizeChainInt64 lo hi k).dtype = .int64 := rfl

theorem RawNDArrayValue.quantizeChainInt64_shape_of_dtype
    {v : RawNDArrayValue} (h : v.dtype = .float64) (lo hi : Float) (k : ℕ) :
    (v.quantizeChainInt64 lo hi k).shape = v.shape := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.quantizeChainInt64,
    RawNDArrayValue.toFloat64, RawNDArray.clipInt64Cells_shape,
    RawNDArray.mulScalarFloatToInt64_shape] at h ⊢

@[simp] theorem RawNDArrayValue.quantizeChainInt64_shape_float64
    (lo hi : Float) (k : ℕ) (raw : RawNDArray Float) :
    ((RawNDArrayValue.float64 raw).quantizeChainInt64 lo hi k).shape = raw.shape := by
  rw [RawNDArrayValue.quantizeChainInt64_shape_of_dtype
    (v := RawNDArrayValue.float64 raw) (by rfl)]
  rfl

theorem RawNDArrayValue.quantizeChainInt64_valid
    {v : RawNDArrayValue} (hdt : v.dtype = .float64) (h : v.Valid)
    (lo hi : Float) (k : ℕ) :
    (v.quantizeChainInt64 lo hi k).Valid := by
  cases v <;> simp [RawNDArrayValue.dtype, RawNDArrayValue.Valid,
    RawNDArrayValue.quantizeChainInt64, RawNDArrayValue.toFloat64] at hdt h ⊢
  exact RawNDArray.clipInt64Cells_valid
    (RawNDArray.mulScalarFloatToInt64_valid h)

theorem RawNDArray.checkL1Le_of_linfLe_of_length_le
    {B n : ℕ} {r : RawNDArray Int64}
    (hlen : r.data.length ≤ n) (hlinf : RawNDArray.checkLinfLe B r) :
    RawNDArray.checkL1Le (n * B) r := by
  unfold RawNDArray.checkL1Le
  rw [RawNDArray.l1Norm_eq_sum_map_natAbs]
  simp only [RawNDArray.map, List.map_map]
  have hsum : (r.data.map (fun c => c.toInt.natAbs)).sum ≤
      r.data.length • B := by
    have hsum' := List.sum_le_card_nsmul
      (r.data.map (fun c => c.toInt.natAbs)) B (by
        intro x hx
        obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hx
        exact hlinf c hc)
    simpa [List.length_map] using hsum'
  exact hsum.trans (by
    simpa [nsmul_eq_mul] using Nat.mul_le_mul_right B hlen)

private theorem list_sum_sq_le_sum_sq (xs : List Nat) :
    (xs.map (fun x => x * x)).sum ≤ xs.sum * xs.sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
      simp only [List.map_cons, List.sum_cons]
      nlinarith [ih, Nat.zero_le x, Nat.zero_le xs.sum]

theorem RawNDArray.checkL2SqLe_of_checkL1Le
    {C : ℕ} {r : RawNDArray Int64}
    (h : RawNDArray.checkL1Le C r) :
    RawNDArray.checkL2SqLe C r := by
  unfold RawNDArray.checkL2SqLe
  rw [RawNDArray.l2NormSq_eq_sum]
  unfold RawNDArray.checkL1Le at h
  rw [RawNDArray.l1Norm_eq_sum_map_natAbs] at h
  simp only [RawNDArray.map, List.map_map] at h ⊢
  have hsq := list_sum_sq_le_sum_sq (r.data.map (fun c => c.toInt.natAbs))
  simpa [Function.comp_def] using hsq.trans (Nat.mul_le_mul h h)

/-- The rule body's composed chain as a `liftMapFloatToInt64` cell map
    (feeds the generic map-style soundness steps). -/
theorem quantizeNDArrayResult_value_eq (lo hi : Float) (k : ℕ)
    (raw : RawNDArray Float) :
    (RawNDArrayValue.float64 raw).quantizeChainInt64 lo hi k =
      liftMapFloatToInt64 (quantizeCellFn lo hi k) (.float64 raw) := by
  simp only [RawNDArrayValue.quantizeChainInt64]
  rw [RawNDArray.quantizeChainInt64_eq_map]

theorem RawNDArrayValue.quantizeChainInt64_recordsAlongBottom
    {v : RawNDArrayValue} (hdt : v.dtype = .float64)
    (lo hi : Float) (k : ℕ) (ps : PrivShape) :
    (v.quantizeChainInt64 lo hi k).recordsAlongBottom ps =
      ((v.toFloat64.map (quantizeCellFn lo hi k)).recordsAlongBottom ps).map
        RawNDArrayValue.int64 := by
  have hv := RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 hdt
  rw [hv, quantizeNDArrayResult_value_eq]
  rfl

theorem RawNDArrayValue.quantizeChainInt64_eq_liftMap
    {v : RawNDArrayValue} (hdt : v.dtype = .float64)
    (lo hi : Float) (k : ℕ) :
    v.quantizeChainInt64 lo hi k =
      liftMapFloatToInt64 (quantizeCellFn lo hi k) v := by
  have hv := RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 hdt
  rw [hv, quantizeNDArrayResult_value_eq]

theorem quantizeNDArrayOutput_records_eq_map_valueRecord
    (v : PrivNDArray) (lo hi : Float) (k D : ℕ) (l1? l2? : Option Float)
    (hdt : v.value.dtype = .float64) :
    (quantizeNDArrayOutput v lo hi k D l1? l2?).records =
      v.records.map (fun rec =>
        liftMapFloatToInt64 (quantizeCellFn lo hi k)
          (v.storage.valueRecord rec)) := by
  dsimp only [quantizeNDArrayOutput, PrivNDArray.records,
    PrivNDArrayStorage.records]
  rw [RawNDArrayValue.quantizeChainInt64_eq_liftMap hdt,
    liftMapFloatToInt64_recordsAlongBottom,
    PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord,
    List.map_map]
  rfl

structure QuantizeNDArrayOk (v : PrivNDArray) (out : PrivNDArray × ℕ) : Type where
  p : QuantizeNDArrayParams
  hP : quantizeNDArrayParams? v = some p
  hg : QuantizeFloatGuard (ScalarPrim.floatNeg p.B) p.B (quantizeAutoK p.B p.n p.D p.l1 p.l2) ∧
       QuantizeCastGuard (ScalarPrim.floatNeg p.B) p.B (quantizeAutoK p.B p.n p.D p.l1 p.l2)
  hOut : out = (quantizeNDArrayOutput v (ScalarPrim.floatNeg p.B) p.B
                  (quantizeAutoK p.B p.n p.D p.l1 p.l2) p.D p.l1 p.l2,
                quantizeAutoK p.B p.n p.D p.l1 p.l2)

def quantizeNDArrayResult_ok_inv {v : PrivNDArray} {out : PrivNDArray × ℕ}
    (h : quantizeNDArrayResult v = .ok out) : QuantizeNDArrayOk v out := by
  unfold quantizeNDArrayResult at h
  cases hP : quantizeNDArrayParams? v with
  | none => rw [hP] at h; cases h
  | some p =>
      rw [hP] at h
      dsimp only at h
      by_cases hg : QuantizeFloatGuard (ScalarPrim.floatNeg p.B) p.B
            (quantizeAutoK p.B p.n p.D p.l1 p.l2) ∧
          QuantizeCastGuard (ScalarPrim.floatNeg p.B) p.B
            (quantizeAutoK p.B p.n p.D p.l1 p.l2)
      · rw [if_pos hg] at h
        cases h
        exact ⟨p, hP, hg, rfl⟩
      · rw [if_neg hg] at h; cases h

def quantizeFloat64NDArrayRuleSound :
    RuleSoundness quantizeFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [quantizeFloat64NDArrayImpl, RuleImpl])
  control_sound := control_sound_same_counter (by
    intro env c
    dsimp only [quantizeFloat64NDArrayImpl, RuleImpl]) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    have hvalid_cs := ctx.valid
    have hc := hctrl_cs.lookup .here
    obtain ⟨hps, ha, hd, hb, hmr⟩ := hc
    have hPeq := quantizeNDArrayParams?_eq_of_controlRel (hctrl_cs.lookup .here)
    have hdt : (env.lookup .here).value.dtype = (env'.lookup .here).value.dtype :=
      PrivNDArray.value_dtype_eq_of_domain_eq hd
        (hvalid_cs.metadata .here) (ctx.valid'.metadata .here)
    show ResultControlRel _ (quantizeFloat64NDArrayImpl env c).1 (quantizeFloat64NDArrayImpl env' c).1
    dsimp only [quantizeFloat64NDArrayImpl, RuleImpl]
    unfold quantizeNDArrayResult
    cases hP : quantizeNDArrayParams? (env.lookup .here) with
    | none =>
        have hP' : quantizeNDArrayParams? (env'.lookup .here) = none := hPeq ▸ hP
        rw [hP']
        rfl
    | some p =>
        have hP' : quantizeNDArrayParams? (env'.lookup .here) = some p := hPeq ▸ hP
        rw [hP']
        dsimp only
        have hddt : (env.lookup .here).value.dtype = .float64 := by
          rw [PrivNDArray.value_dtype_eq_domain_dtype (hvalid_cs.metadata .here)]
          exact quantizeNDArrayParams?_dtype hP
        cases hv : (env.lookup .here).value with
        | int64 _ => rw [hv] at hddt; simp [RawNDArrayValue.dtype] at hddt
        | uint64 _ => rw [hv] at hddt; simp [RawNDArrayValue.dtype] at hddt
        | float64 raw =>
            cases hv' : (env'.lookup .here).value with
            | int64 _ =>
                rw [hv, hv'] at hdt
                simp [RawNDArrayValue.dtype] at hdt
            | uint64 _ =>
                rw [hv, hv'] at hdt
                simp [RawNDArrayValue.dtype] at hdt
            | float64 raw' =>
                split_ifs with hg
                · exact ⟨⟨hps, ha, rfl, hb, hmr.1, trivial⟩, rfl⟩
                · simp [ResultControlRel]
    )
  metadata_sound := by
    intro env w c c' envVal happly
    dsimp only [quantizeFloat64NDArrayImpl, RuleImpl] at happly
    simp only [Prod.mk.injEq] at happly
    obtain ⟨hres, _⟩ := happly
    obtain ⟨p, hP, hg, hw⟩ := quantizeNDArrayResult_ok_inv hres
    subst hw
    have ⟨hvalid₀, hsh₀, hone, _⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
    have hdt : (env.lookup .here).value.dtype = .float64 := by
      rw [PrivNDArray.value_dtype_eq_domain_dtype (envVal.metadata .here)]
      exact quantizeNDArrayParams?_dtype hP
    have hv := RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 hdt
    set raw := (env.lookup .here).value.toFloat64
    rw [hv] at hvalid₀ hsh₀
    refine ⟨⟨⟨?_, ?_, hone, rfl⟩, ?_, ?_, by simp_all [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]⟩, trivial⟩
    · -- value Valid
      exact RawNDArrayValue.quantizeChainInt64_valid hdt
        (by simpa [hv] using hvalid₀) (ScalarPrim.floatNeg p.B) p.B
        (quantizeAutoK p.B p.n p.D p.l1 p.l2)
    · -- shapeValid
      rw [RawNDArrayValue.quantizeChainInt64_shape_of_dtype hdt]
      simpa [hv] using hsh₀
    · -- domain: the proven linf fact from the ℤ-clamp
      intro rec hrec
      rw [RawNDArrayValue.quantizeChainInt64_recordsAlongBottom hdt] at hrec
      obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hrec
      have hlinfRecord : RawNDArray.checkLinfLe
          (max (quantizeBound (quantizeAutoK p.B p.n p.D p.l1 p.l2) (ScalarPrim.floatNeg p.B)).toInt.natAbs
             (quantizeBound (quantizeAutoK p.B p.n p.D p.l1 p.l2) p.B).toInt.natAbs) r := by
        intro cc hcc
        have hbuf := RawNDArray.recordsAlongBottom_cells_mem _ _ r hr cc hcc
        obtain ⟨vv, _, rfl⟩ := List.mem_map.mp hbuf
        exact SeriesPrim.clipInt64_cell_natAbs_le hg.1.2
      have hRecordL1 : RawNDArray.checkL1Le
          (p.D * max (quantizeBound (quantizeAutoK p.B p.n p.D p.l1 p.l2) (ScalarPrim.floatNeg p.B)).toInt.natAbs
             (quantizeBound (quantizeAutoK p.B p.n p.D p.l1 p.l2) p.B).toInt.natAbs) r := by
        have hlenEq := RawNDArray.recordsAlongBottom_record_data_length
          (env.lookup .here).pshape
          ((raw.map (quantizeCellFn (ScalarPrim.floatNeg p.B) p.B
            (quantizeAutoK p.B p.n p.D p.l1 p.l2))))
          (RawNDArray.map_valid hvalid₀) hsh₀ hone r hr
        have hps := quantizeNDArrayParams?_pshape hP
        have hlen : r.data.length ≤ p.D := by
          rw [hps] at hlenEq
          simpa [payloadShape, List.natProd] using Nat.le_of_eq hlenEq
        exact RawNDArray.checkL1Le_of_linfLe_of_length_le hlen hlinfRecord
      show NDArrayDomain.checkRawRecord
        (.int64 (some (max (quantizeBound (quantizeAutoK p.B p.n p.D p.l1 p.l2) (ScalarPrim.floatNeg p.B)).toInt.natAbs
                           (quantizeBound (quantizeAutoK p.B p.n p.D p.l1 p.l2) p.B).toInt.natAbs))
          (match p.l1 with
           | some _ => some (p.D *
               max (quantizeBound (quantizeAutoK p.B p.n p.D p.l1 p.l2) (ScalarPrim.floatNeg p.B)).toInt.natAbs
                   (quantizeBound (quantizeAutoK p.B p.n p.D p.l1 p.l2) p.B).toInt.natAbs)
           | none => none)
          (match p.l2 with
           | some _ => some (p.D *
               max (quantizeBound (quantizeAutoK p.B p.n p.D p.l1 p.l2) (ScalarPrim.floatNeg p.B)).toInt.natAbs
                   (quantizeBound (quantizeAutoK p.B p.n p.D p.l1 p.l2) p.B).toInt.natAbs)
           | none => none))
        (.int64 r)
      simp only [NDArrayDomain.checkRawRecord, Option.some.injEq]
      refine ⟨?_, ?_, ?_⟩
      · intro B hB
        subst hB
        exact hlinfRecord
      · intro C hC
        cases hl1 : p.l1 with
        | none =>
            simp [hl1] at hC
        | some l1 =>
            simp [hl1] at hC
            subst C
            simpa [hl1] using hRecordL1
      · intro C hC
        cases hl2 : p.l2 with
        | none =>
            simp [hl2] at hC
        | some l2 =>
            simp [hl2] at hC
            subst C
            exact RawNDArray.checkL2SqLe_of_checkL1Le (by
              simpa [hl2] using hRecordL1)
    · -- size: quantize is a per-cell chain (shape preserved definitionally)
      have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      unfold PrivNDArray.SizeValid at hsz ⊢
      rw [hv] at hsz
      show recordsCappedBy (quantizeNDArrayOutput _ _ _ _ _ _ _).maxRecords _
      change recordsCappedBy (env.lookup .here).maxRecords _
      apply recordsCappedBy_of_length_eq hsz
      rw [RawNDArrayValue.recordsAlongBottom_length_eq_shape_at_recordAxisIdx _ _
            (by
              rw [RawNDArrayValue.quantizeChainInt64_shape_of_dtype hdt]
              simpa [quantizeNDArrayOutput, hv] using hsh₀),
          RawNDArrayValue.recordsAlongBottom_length_eq_shape_at_recordAxisIdx _ _
            (by simpa [hv] using hsh₀)]
      simp [PrivNDArray.value, PrivNDArrayStorage.value, hv]
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have hctrlH := hctrl.lookup .here
    have hPeq := quantizeNDArrayParams?_eq_of_controlRel (hctrl.lookup .here)
    dsimp only [quantizeFloat64NDArrayImpl, RuleImpl] at happly₁ happly₂
    simp only [Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := happly₁
    obtain ⟨hres₂, _⟩ := happly₂
    obtain ⟨p, hP, hg, hw⟩ := quantizeNDArrayResult_ok_inv hres₁
    obtain ⟨p', hP', hg', hw'⟩ := quantizeNDArrayResult_ok_inv hres₂
    have hpp : p = p' := by
      have := hPeq ▸ hP
      rw [hP'] at this
      exact (Option.some.inj this).symm
    subst hpp
    subst hw; subst hw'
    have hdt₁ : (env.lookup .here).value.dtype = .float64 := by
      rw [PrivNDArray.value_dtype_eq_domain_dtype (hinv.valid.metadata .here)]
      exact quantizeNDArrayParams?_dtype hP
    have hdt₂ : (env'.lookup .here).value.dtype = .float64 := by
      rw [PrivNDArray.value_dtype_eq_domain_dtype (hinv.valid'.metadata .here)]
      exact quantizeNDArrayParams?_dtype hP'
    have hv := RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 hdt₁
    have hv' := RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 hdt₂
    obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
    have hvr :
        (env.lookup .here).storage.valueRecord =
          (env'.lookup .here).storage.valueRecord :=
      PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq hctrlH)
    refine ⟨⟨?_, ?_⟩, trivial⟩
    · -- bound field equality from output ControlRel
      exact PrivNDArray.ControlRel.bound_eq hctrl_out.1
    · show lcsDist _ _ ≤ (env.lookup .here).bound
      rw [quantizeNDArrayOutput_records_eq_map_valueRecord
            (env.lookup .here) (ScalarPrim.floatNeg p.B) p.B
            (quantizeAutoK p.B p.n p.D p.l1 p.l2) p.D p.l1 p.l2 hdt₁,
          quantizeNDArrayOutput_records_eq_map_valueRecord
            (env'.lookup .here) (ScalarPrim.floatNeg p.B) p.B
            (quantizeAutoK p.B p.n p.D p.l1 p.l2) p.D p.l1 p.l2 hdt₂,
          ← hvr]
      exact (lcsDist_map_le _ _ _).trans hdist
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ hctrl_out hmono
    have hctrl := hinv.control
    have hctrlH := hctrl.lookup .here
    have hPeq := quantizeNDArrayParams?_eq_of_controlRel (hctrl.lookup .here)
    dsimp only [quantizeFloat64NDArrayImpl, RuleImpl] at h₁ h₂
    simp only [Prod.mk.injEq] at h₁ h₂
    obtain ⟨hres₁, hc₁⟩ := h₁
    obtain ⟨hres₂, hc₂⟩ := h₂
    cases hc₁; cases hc₂
    obtain ⟨p, hP, hg, hw⟩ := quantizeNDArrayResult_ok_inv hres₁
    obtain ⟨p', hP', hg', hw'⟩ := quantizeNDArrayResult_ok_inv hres₂
    have hpp : p = p' := by
      have := hPeq ▸ hP
      rw [hP'] at this
      exact (Option.some.inj this).symm
    subst hpp
    subst hw; subst hw'
    have hdt₁ : (env.lookup .here).value.dtype = .float64 := by
      rw [PrivNDArray.value_dtype_eq_domain_dtype (hinv.valid.metadata .here)]
      exact quantizeNDArrayParams?_dtype hP
    have hdt₂ : (env'.lookup .here).value.dtype = .float64 := by
      rw [PrivNDArray.value_dtype_eq_domain_dtype (hinv.valid'.metadata .here)]
      exact quantizeNDArrayParams?_dtype hP'
    have hv := RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 hdt₁
    have hv' := RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 hdt₂
    -- ndarray-component BoundRel (same argument as bound_sound)
    have hbnd₁ : BoundRel .privNDArray
        (quantizeNDArrayOutput (env.lookup .here) (ScalarPrim.floatNeg p.B) p.B
          (quantizeAutoK p.B p.n p.D p.l1 p.l2) p.D p.l1 p.l2)
        (quantizeNDArrayOutput (env'.lookup .here) (ScalarPrim.floatNeg p.B) p.B
          (quantizeAutoK p.B p.n p.D p.l1 p.l2) p.D p.l1 p.l2) := by
      obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
      have hvr :
          (env.lookup .here).storage.valueRecord =
            (env'.lookup .here).storage.valueRecord :=
        PrivNDArrayStorage.valueRecord_eq_of_controlRel
          (PrivNDArray.ControlRel.storage_eq hctrlH)
      refine ⟨?_, ?_⟩
      · exact PrivNDArray.ControlRel.bound_eq hctrl_out.1
      · show lcsDist _ _ ≤ (env.lookup .here).bound
        rw [quantizeNDArrayOutput_records_eq_map_valueRecord
              (env.lookup .here) (ScalarPrim.floatNeg p.B) p.B
              (quantizeAutoK p.B p.n p.D p.l1 p.l2) p.D p.l1 p.l2 hdt₁,
            quantizeNDArrayOutput_records_eq_map_valueRecord
              (env'.lookup .here) (ScalarPrim.floatNeg p.B) p.B
              (quantizeAutoK p.B p.n p.D p.l1 p.l2) p.D p.l1 p.l2 hdt₂,
            ← hvr]
        exact (lcsDist_map_le _ _ _).trans hdist
    have hupdate : AlignmentEvidence env env' c c .privNDArray
        (quantizeNDArrayOutput (env.lookup .here) (ScalarPrim.floatNeg p.B) p.B
          (quantizeAutoK p.B p.n p.D p.l1 p.l2) p.D p.l1 p.l2)
        (quantizeNDArrayOutput (env'.lookup .here) (ScalarPrim.floatNeg p.B) p.B
          (quantizeAutoK p.B p.n p.D p.l1 p.l2) p.D p.l1 p.l2) := by
      refine alignPreserved hinv.sourceAlign .here
        .privNDArray .privNDArray
        (fun rec =>
          liftMapFloatToInt64 (quantizeCellFn (ScalarPrim.floatNeg p.B) p.B
            (quantizeAutoK p.B p.n p.D p.l1 p.l2))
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
        exact quantizeNDArrayOutput_records_eq_map_valueRecord
          (env.lookup .here) (ScalarPrim.floatNeg p.B) p.B
          (quantizeAutoK p.B p.n p.D p.l1 p.l2) p.D p.l1 p.l2 hdt₁
      case _hcr' =>
        have hvr :
            (env.lookup .here).storage.valueRecord =
              (env'.lookup .here).storage.valueRecord :=
          PrivNDArrayStorage.valueRecord_eq_of_controlRel
            (PrivNDArray.ControlRel.storage_eq hctrlH)
        have h :=
          quantizeNDArrayOutput_records_eq_map_valueRecord
            (env'.lookup .here) (ScalarPrim.floatNeg p.B) p.B
            (quantizeAutoK p.B p.n p.D p.l1 p.l2) p.D p.l1 p.l2 hdt₂
        rw [← hvr] at h
        exact h
    exact alignPairSeqCore hbnd₁ trivial hupdate
      (alignNonRecord (Nat.le_refl _))
    )

structure QuantizeNDArrayWithKOk (v : PrivNDArray) (k : ℕ)
    (out : PrivNDArray × ℕ) : Type where
  p : QuantizeNDArrayParams
  hP : quantizeNDArrayParams? v = some p
  hg : QuantizeFloatGuard (ScalarPrim.floatNeg p.B) p.B k ∧
       QuantizeCastGuard (ScalarPrim.floatNeg p.B) p.B k
  hOut : out = (quantizeNDArrayOutput v (ScalarPrim.floatNeg p.B) p.B
                  k p.D p.l1 p.l2,
                k)

def quantizeNDArrayWithKResult_ok_inv {v : PrivNDArray} {k : ℕ}
    {out : PrivNDArray × ℕ}
    (h : quantizeNDArrayWithKResult v k = .ok out) :
    QuantizeNDArrayWithKOk v k out := by
  unfold quantizeNDArrayWithKResult at h
  cases hP : quantizeNDArrayParams? v with
  | none => rw [hP] at h; cases h
  | some p =>
      rw [hP] at h
      dsimp only at h
      by_cases hg : QuantizeFloatGuard (ScalarPrim.floatNeg p.B) p.B k ∧
          QuantizeCastGuard (ScalarPrim.floatNeg p.B) p.B k
      · rw [if_pos hg] at h
        cases h
        exact ⟨p, hP, hg, rfl⟩
      · rw [if_neg hg] at h; cases h

def quantizeFloat64WithKNDArrayRuleSound :
    RuleSoundness quantizeFloat64WithKNDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [quantizeFloat64WithKNDArrayImpl, RuleImpl])
  control_sound := control_sound_same_counter (by
    intro env c
    dsimp only [quantizeFloat64WithKNDArrayImpl, RuleImpl]) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    have hvalid_cs := ctx.valid
    have hcv := hctrl_cs.lookup .here
    have hk : (env.lookup (.there .here) : ℕ) =
        env'.lookup (.there .here) := hctrl_cs.lookup (.there .here)
    have hPeq := quantizeNDArrayParams?_eq_of_controlRel hcv
    obtain ⟨hps, ha, hd, hb, hmr⟩ := hcv
    have hdt : (env.lookup .here).value.dtype = (env'.lookup .here).value.dtype :=
      PrivNDArray.value_dtype_eq_of_domain_eq hd
        (hvalid_cs.metadata .here) (ctx.valid'.metadata .here)
    show ResultControlRel _ (quantizeFloat64WithKNDArrayImpl env c).1
      (quantizeFloat64WithKNDArrayImpl env' c).1
    dsimp only [quantizeFloat64WithKNDArrayImpl, RuleImpl]
    unfold quantizeNDArrayWithKResult
    cases hP : quantizeNDArrayParams? (env.lookup .here) with
    | none =>
        have hP' : quantizeNDArrayParams? (env'.lookup .here) = none := hPeq ▸ hP
        rw [hP', hk]
        rfl
    | some p =>
        have hP' : quantizeNDArrayParams? (env'.lookup .here) = some p := hPeq ▸ hP
        rw [hP', hk]
        dsimp only
        have hddt : (env.lookup .here).value.dtype = .float64 := by
          rw [PrivNDArray.value_dtype_eq_domain_dtype (hvalid_cs.metadata .here)]
          exact quantizeNDArrayParams?_dtype hP
        cases hv : (env.lookup .here).value with
        | int64 _ => rw [hv] at hddt; simp [RawNDArrayValue.dtype] at hddt
        | uint64 _ => rw [hv] at hddt; simp [RawNDArrayValue.dtype] at hddt
        | float64 raw =>
            cases hv' : (env'.lookup .here).value with
            | int64 _ =>
                rw [hv, hv'] at hdt
                simp [RawNDArrayValue.dtype] at hdt
            | uint64 _ =>
                rw [hv, hv'] at hdt
                simp [RawNDArrayValue.dtype] at hdt
            | float64 raw' =>
                split_ifs with hg
                · exact ⟨⟨hps, ha, rfl, hb, hmr.1, trivial⟩, rfl⟩
                · simp [ResultControlRel]
    )
  metadata_sound := by
    intro env w c c' envVal happly
    dsimp only [quantizeFloat64WithKNDArrayImpl, RuleImpl] at happly
    simp only [Prod.mk.injEq] at happly
    obtain ⟨hres, _⟩ := happly
    obtain ⟨p, hP, hg, hw⟩ := quantizeNDArrayWithKResult_ok_inv hres
    subst hw
    have ⟨hvalid₀, hsh₀, hone, _⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
    have hdt : (env.lookup .here).value.dtype = .float64 := by
      rw [PrivNDArray.value_dtype_eq_domain_dtype (envVal.metadata .here)]
      exact quantizeNDArrayParams?_dtype hP
    have hv := RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 hdt
    set raw := (env.lookup .here).value.toFloat64
    rw [hv] at hvalid₀ hsh₀
    refine ⟨⟨⟨?_, ?_, hone, rfl⟩, ?_, ?_, by simp_all [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]⟩, trivial⟩
    · exact RawNDArrayValue.quantizeChainInt64_valid hdt
        (by simpa [hv] using hvalid₀) (ScalarPrim.floatNeg p.B) p.B
        (env.lookup (.there .here))
    · rw [RawNDArrayValue.quantizeChainInt64_shape_of_dtype hdt]
      simpa [hv] using hsh₀
    · intro rec hrec
      rw [RawNDArrayValue.quantizeChainInt64_recordsAlongBottom hdt] at hrec
      obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hrec
      have hlinfRecord : RawNDArray.checkLinfLe
          (max (quantizeBound (env.lookup (.there .here)) (ScalarPrim.floatNeg p.B)).toInt.natAbs
             (quantizeBound (env.lookup (.there .here)) p.B).toInt.natAbs) r := by
        intro cc hcc
        have hbuf := RawNDArray.recordsAlongBottom_cells_mem _ _ r hr cc hcc
        obtain ⟨vv, _, rfl⟩ := List.mem_map.mp hbuf
        exact SeriesPrim.clipInt64_cell_natAbs_le hg.1.2
      have hRecordL1 : RawNDArray.checkL1Le
          (p.D * max (quantizeBound (env.lookup (.there .here)) (ScalarPrim.floatNeg p.B)).toInt.natAbs
             (quantizeBound (env.lookup (.there .here)) p.B).toInt.natAbs) r := by
        have hlenEq := RawNDArray.recordsAlongBottom_record_data_length
          (env.lookup .here).pshape
          ((raw.map (quantizeCellFn (ScalarPrim.floatNeg p.B) p.B
            (env.lookup (.there .here)))))
          (RawNDArray.map_valid hvalid₀) hsh₀ hone r hr
        have hps := quantizeNDArrayParams?_pshape hP
        have hlen : r.data.length ≤ p.D := by
          rw [hps] at hlenEq
          simpa [payloadShape, List.natProd] using Nat.le_of_eq hlenEq
        exact RawNDArray.checkL1Le_of_linfLe_of_length_le hlen hlinfRecord
      show NDArrayDomain.checkRawRecord
        (.int64 (some (max (quantizeBound (env.lookup (.there .here)) (ScalarPrim.floatNeg p.B)).toInt.natAbs
                           (quantizeBound (env.lookup (.there .here)) p.B).toInt.natAbs))
          (match p.l1 with
           | some _ => some (p.D *
               max (quantizeBound (env.lookup (.there .here)) (ScalarPrim.floatNeg p.B)).toInt.natAbs
                   (quantizeBound (env.lookup (.there .here)) p.B).toInt.natAbs)
           | none => none)
          (match p.l2 with
           | some _ => some (p.D *
               max (quantizeBound (env.lookup (.there .here)) (ScalarPrim.floatNeg p.B)).toInt.natAbs
                   (quantizeBound (env.lookup (.there .here)) p.B).toInt.natAbs)
           | none => none))
        (.int64 r)
      simp only [NDArrayDomain.checkRawRecord, Option.some.injEq]
      refine ⟨?_, ?_, ?_⟩
      · intro B hB
        subst hB
        exact hlinfRecord
      · intro C hC
        cases hl1 : p.l1 with
        | none =>
            simp [hl1] at hC
        | some l1 =>
            simp [hl1] at hC
            subst C
            simpa [hl1] using hRecordL1
      · intro C hC
        cases hl2 : p.l2 with
        | none =>
            simp [hl2] at hC
        | some l2 =>
            simp [hl2] at hC
            subst C
            exact RawNDArray.checkL2SqLe_of_checkL1Le (by
              simpa [hl2] using hRecordL1)
    · have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
      unfold PrivNDArray.SizeValid at hsz ⊢
      rw [hv] at hsz
      show recordsCappedBy (quantizeNDArrayOutput _ _ _ _ _ _ _).maxRecords _
      change recordsCappedBy (env.lookup .here).maxRecords _
      apply recordsCappedBy_of_length_eq hsz
      rw [RawNDArrayValue.recordsAlongBottom_length_eq_shape_at_recordAxisIdx _ _
            (by
              rw [RawNDArrayValue.quantizeChainInt64_shape_of_dtype hdt]
              simpa [quantizeNDArrayOutput, hv] using hsh₀),
          RawNDArrayValue.recordsAlongBottom_length_eq_shape_at_recordAxisIdx _ _
            (by simpa [hv] using hsh₀)]
      simp [PrivNDArray.value, PrivNDArrayStorage.value, hv]
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have hctrlH := hctrl.lookup .here
    have hk : (env.lookup (.there .here) : ℕ) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have hPeq := quantizeNDArrayParams?_eq_of_controlRel (hctrl.lookup .here)
    dsimp only [quantizeFloat64WithKNDArrayImpl, RuleImpl] at happly₁ happly₂
    simp only [Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := happly₁
    obtain ⟨hres₂, _⟩ := happly₂
    obtain ⟨p, hP, hg, hw⟩ := quantizeNDArrayWithKResult_ok_inv hres₁
    obtain ⟨p', hP', hg', hw'⟩ := quantizeNDArrayWithKResult_ok_inv hres₂
    have hpp : p = p' := by
      have := hPeq ▸ hP
      rw [hP'] at this
      exact (Option.some.inj this).symm
    subst hpp
    subst hw; subst hw'
    have hdt₁ : (env.lookup .here).value.dtype = .float64 := by
      rw [PrivNDArray.value_dtype_eq_domain_dtype (hinv.valid.metadata .here)]
      exact quantizeNDArrayParams?_dtype hP
    have hdt₂ : (env'.lookup .here).value.dtype = .float64 := by
      rw [PrivNDArray.value_dtype_eq_domain_dtype (hinv.valid'.metadata .here)]
      exact quantizeNDArrayParams?_dtype hP'
    have hv := RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 hdt₁
    have hv' := RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 hdt₂
    obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
    have hvr :
        (env.lookup .here).storage.valueRecord =
          (env'.lookup .here).storage.valueRecord :=
      PrivNDArrayStorage.valueRecord_eq_of_controlRel
        (PrivNDArray.ControlRel.storage_eq hctrlH)
    refine ⟨⟨?_, ?_⟩, trivial⟩
    · exact PrivNDArray.ControlRel.bound_eq hctrl_out.1
    · show lcsDist _ _ ≤ (env.lookup .here).bound
      rw [quantizeNDArrayOutput_records_eq_map_valueRecord
            (env.lookup .here) (ScalarPrim.floatNeg p.B) p.B
            (env.lookup (.there .here)) p.D p.l1 p.l2 hdt₁,
          quantizeNDArrayOutput_records_eq_map_valueRecord
            (env'.lookup .here) (ScalarPrim.floatNeg p.B) p.B
            (env'.lookup (.there .here)) p.D p.l1 p.l2 hdt₂,
          ← hk, ← hvr]
      exact (lcsDist_map_le _ _ _).trans hdist
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ hctrl_out hmono
    have hctrl := hinv.control
    have hctrlH := hctrl.lookup .here
    have hk : (env.lookup (.there .here) : ℕ) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have hPeq := quantizeNDArrayParams?_eq_of_controlRel (hctrl.lookup .here)
    dsimp only [quantizeFloat64WithKNDArrayImpl, RuleImpl] at h₁ h₂
    simp only [Prod.mk.injEq] at h₁ h₂
    obtain ⟨hres₁, hc₁⟩ := h₁
    obtain ⟨hres₂, hc₂⟩ := h₂
    cases hc₁; cases hc₂
    obtain ⟨p, hP, hg, hw⟩ := quantizeNDArrayWithKResult_ok_inv hres₁
    obtain ⟨p', hP', hg', hw'⟩ := quantizeNDArrayWithKResult_ok_inv hres₂
    have hpp : p = p' := by
      have := hPeq ▸ hP
      rw [hP'] at this
      exact (Option.some.inj this).symm
    subst hpp
    subst hw; subst hw'
    have hdt₁ : (env.lookup .here).value.dtype = .float64 := by
      rw [PrivNDArray.value_dtype_eq_domain_dtype (hinv.valid.metadata .here)]
      exact quantizeNDArrayParams?_dtype hP
    have hdt₂ : (env'.lookup .here).value.dtype = .float64 := by
      rw [PrivNDArray.value_dtype_eq_domain_dtype (hinv.valid'.metadata .here)]
      exact quantizeNDArrayParams?_dtype hP'
    have hv := RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 hdt₁
    have hv' := RawNDArrayValue.eq_float64_toFloat64_of_dtype_float64 hdt₂
    have hbnd₁ : BoundRel .privNDArray
        (quantizeNDArrayOutput (env.lookup .here) (ScalarPrim.floatNeg p.B) p.B
          (env.lookup (.there .here)) p.D p.l1 p.l2)
        (quantizeNDArrayOutput (env'.lookup .here) (ScalarPrim.floatNeg p.B) p.B
          (env'.lookup (.there .here)) p.D p.l1 p.l2) := by
      obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
      have hvr :
          (env.lookup .here).storage.valueRecord =
            (env'.lookup .here).storage.valueRecord :=
        PrivNDArrayStorage.valueRecord_eq_of_controlRel
          (PrivNDArray.ControlRel.storage_eq hctrlH)
      refine ⟨?_, ?_⟩
      · exact PrivNDArray.ControlRel.bound_eq hctrl_out.1
      · show lcsDist _ _ ≤ (env.lookup .here).bound
        rw [quantizeNDArrayOutput_records_eq_map_valueRecord
              (env.lookup .here) (ScalarPrim.floatNeg p.B) p.B
              (env.lookup (.there .here)) p.D p.l1 p.l2 hdt₁,
            quantizeNDArrayOutput_records_eq_map_valueRecord
              (env'.lookup .here) (ScalarPrim.floatNeg p.B) p.B
              (env'.lookup (.there .here)) p.D p.l1 p.l2 hdt₂,
            ← hk, ← hvr]
        exact (lcsDist_map_le _ _ _).trans hdist
    have hupdate : AlignmentEvidence env env' c c .privNDArray
        (quantizeNDArrayOutput (env.lookup .here) (ScalarPrim.floatNeg p.B) p.B
          (env.lookup (.there .here)) p.D p.l1 p.l2)
        (quantizeNDArrayOutput (env'.lookup .here) (ScalarPrim.floatNeg p.B) p.B
          (env'.lookup (.there .here)) p.D p.l1 p.l2) := by
      refine alignPreserved hinv.sourceAlign .here
        .privNDArray .privNDArray
        (fun rec =>
          liftMapFloatToInt64 (quantizeCellFn (ScalarPrim.floatNeg p.B) p.B
            (env.lookup (.there .here)))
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
        exact quantizeNDArrayOutput_records_eq_map_valueRecord
          (env.lookup .here) (ScalarPrim.floatNeg p.B) p.B
          (env.lookup (.there .here)) p.D p.l1 p.l2 hdt₁
      case _hcr' =>
        have hvr :
            (env.lookup .here).storage.valueRecord =
              (env'.lookup .here).storage.valueRecord :=
          PrivNDArrayStorage.valueRecord_eq_of_controlRel
            (PrivNDArray.ControlRel.storage_eq hctrlH)
        have h :=
          quantizeNDArrayOutput_records_eq_map_valueRecord
            (env'.lookup .here) (ScalarPrim.floatNeg p.B) p.B
            (env'.lookup (.there .here)) p.D p.l1 p.l2 hdt₂
        rw [← hvr] at h
        convert h using 2
        ext rec
        rw [← hk]
    exact alignPairSeqCore hbnd₁ trivial hupdate
      (alignNonRecord (Nat.le_refl _))
    )

def quantizeL1ClipRadiusNDArrayRuleSound :
    RuleSoundness quantizeL1ClipRadiusNDArrayImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    have hk : (env.lookup .here : ℕ) = env'.lookup .here :=
      hctrl_cs.lookup .here
    have hD : (env.lookup (.there .here) : ℕ) =
        env'.lookup (.there .here) := hctrl_cs.lookup (.there .here)
    have hC : (env.lookup (.there (.there .here)) : Float) =
        env'.lookup (.there (.there .here)) :=
      hctrl_cs.lookup (.there (.there .here))
    simp [ResultControlRel, hk, hD, hC]
    )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intros
    trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def quantizeL2ClipRadiusNDArrayRuleSound :
    RuleSoundness quantizeL2ClipRadiusNDArrayImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    have hk : (env.lookup .here : ℕ) = env'.lookup .here :=
      hctrl_cs.lookup .here
    have hD : (env.lookup (.there .here) : ℕ) =
        env'.lookup (.there .here) := hctrl_cs.lookup (.there .here)
    have hC : (env.lookup (.there (.there .here)) : Float) =
        env'.lookup (.there (.there .here)) :=
      hctrl_cs.lookup (.there (.there .here))
    simp [ResultControlRel, hk, hD, hC]
    )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intros
    trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

theorem normalizeLatticeQuantizeKOption_eq_of_controlRel
    {v v' : PrivNDArray}
    (hc : ControlRel .privNDArray v v') :
    normalizeLatticeQuantizeKOption v = normalizeLatticeQuantizeKOption v' := by
  unfold normalizeLatticeQuantizeKOption
  rw [quantizeNDArrayParams?_eq_of_controlRel hc]

def normalizeL2Float64LatticeQuantizeKNDArrayRuleSound :
    RuleSoundness normalizeL2Float64LatticeQuantizeKNDArrayImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hK := normalizeLatticeQuantizeKOption_eq_of_controlRel
      (ctx.control.lookup .here)
    dsimp [normalizeL2Float64LatticeQuantizeKNDArrayImpl, RuleImpl, normalizeLatticeQuantizeKResult]
    rw [hK]
    cases normalizeLatticeQuantizeKOption (env'.lookup .here) <;>
      simp [ResultControlRel]
    )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intros
    trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

theorem normalizeL1LatticeQuantizeKOption_eq_of_controlRel
    {v v' : PrivNDArray}
    (hc : ControlRel .privNDArray v v') :
    normalizeL1LatticeQuantizeKOption v =
      normalizeL1LatticeQuantizeKOption v' := by
  unfold normalizeL1LatticeQuantizeKOption
  rw [quantizeNDArrayParams?_eq_of_controlRel hc]

def normalizeL1Float64LatticeQuantizeKNDArrayRuleSound :
    RuleSoundness normalizeL1Float64LatticeQuantizeKNDArrayImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hK := normalizeL1LatticeQuantizeKOption_eq_of_controlRel
      (ctx.control.lookup .here)
    dsimp [normalizeL1Float64LatticeQuantizeKNDArrayImpl, RuleImpl,
      normalizeL1LatticeQuantizeKResult]
    rw [hK]
    cases normalizeL1LatticeQuantizeKOption (env'.lookup .here) <;>
      simp [ResultControlRel]
    )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intros
    trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

theorem clipLatticeQuantizeKOption_eq_of_controlRel
    {v v' : PrivNDArray} {lo lo' hi hi' : Float}
    (hc : ControlRel .privNDArray v v')
    (hlo : lo = lo') (hhi : hi = hi') :
    clipLatticeQuantizeKOption v lo hi =
      clipLatticeQuantizeKOption v' lo' hi' := by
  subst hlo
  subst hhi
  unfold clipLatticeQuantizeKOption
  rw [quantizeNDArrayParams?_eq_of_controlRel hc]

def clipFloat64LatticeQuantizeKNDArrayRuleSound :
    RuleSoundness clipFloat64LatticeQuantizeKNDArrayImpl where
  counter_sound := counter_sound_same (fun _ _ => by
    simp)
  control_sound := control_sound_same_counter (fun _ _ => by
    simp) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    have hK := clipLatticeQuantizeKOption_eq_of_controlRel
      (hctrl_cs.lookup .here)
      (hctrl_cs.lookup (.there .here))
      (hctrl_cs.lookup (.there (.there .here)))
    have hlo : (env.lookup (.there .here) : Float) = env'.lookup (.there .here) :=
      hctrl_cs.lookup (.there .here)
    have hhi : (env.lookup (.there (.there .here)) : Float) =
        env'.lookup (.there (.there .here)) :=
      hctrl_cs.lookup (.there (.there .here))
    dsimp [clipFloat64LatticeQuantizeKNDArrayImpl, RuleImpl, clipLatticeQuantizeKResult]
    by_cases hg : ClipFloatNDGuard (env.lookup (.there .here) : Float)
        (env.lookup (.there (.there .here)) : Float)
    · rw [if_pos hg]
      rw [if_pos (by simpa [hlo, hhi] using hg)]
      rw [hK]
      cases clipLatticeQuantizeKOption (env'.lookup .here)
          (env'.lookup (.there .here))
          (env'.lookup (.there (.there .here))) <;>
        simp [ResultControlRel]
    · rw [if_neg hg]
      rw [if_neg (by simpa [hlo, hhi] using hg)]
      simp [ResultControlRel]
    )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intros
    trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def quantizePublicFloat64BoundNDArrayRuleSound :
    RuleSoundness quantizePublicFloat64BoundNDArrayImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    have hk : (env.lookup .here : ℕ) = env'.lookup .here :=
      hctrl_cs.lookup .here
    have hv : (env.lookup (.there .here) : Float) =
        env'.lookup (.there .here) := hctrl_cs.lookup (.there .here)
    simp [ResultControlRel, hk, hv]
    )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intros
    trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def publicNatToIntNDArrayRuleSound :
    RuleSoundness publicNatToIntNDArrayImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have h : (env.lookup .here : ℕ) = env'.lookup .here :=
      ctx.control.lookup .here
    simp [ResultControlRel, h]
    )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intros
    trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def pow2PublicNatToIntNDArrayRuleSound :
    RuleSoundness pow2PublicNatToIntNDArrayImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have h : (env.lookup .here : ℕ) = env'.lookup .here :=
      ctx.control.lookup .here
    simp [ResultControlRel, h]
    )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intros
    trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

end PrivJail
