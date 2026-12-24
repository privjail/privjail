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
import PrivJail.Rules.NDArray.Impls.Structural
import PrivJail.Rules.NDArray.Proofs.ValueOps

noncomputable section

namespace PrivJail

/-! NDArray shared metadata, parameter inversion, and storage-view proofs. -/

/-! ### Generic structural helpers for NDArray rules

The lemma below collapses the recurring boilerplate
```
have h_dt : v.value.dtype = v'.value.dtype := by
  have h1 := (hvalid.metadata ref).shape.2.2.2
  have h2 := (hvalid'.metadata ref).shape.2.2.2
  rw [h1, h2, h_dom_eq]
```
into a single call. The ShapeValid component 4 (`value.dtype =
domain.dtype`) combined with the ControlRel `domain_eq` is a
structural fact every rule's success path needs; making it a named
lemma avoids dtype-constructor matching in callers. -/

theorem PrivNDArray.value_dtype_eq_of_domain_eq
    {v v' : PrivNDArray}
    (h_dom : v.domain = v'.domain)
    (h_md : PrivNDArray.MetadataValid v)
    (h_md' : PrivNDArray.MetadataValid v') :
    v.value.dtype = v'.value.dtype := by
  rw [h_md.shape.2.2.2, h_md'.shape.2.2.2, h_dom]

/-- One PrivNDArray's value dtype equals its domain dtype, by
    ShapeValid component 4. This names a rewrite that otherwise appears
    repeatedly in rule soundness proofs. -/
theorem PrivNDArray.value_dtype_eq_domain_dtype
    {v : PrivNDArray} (h_md : PrivNDArray.MetadataValid v) :
    v.value.dtype = v.domain.dtype :=
  h_md.shape.2.2.2

/-- If a `PrivNDArray` domain exposes a signed integer record-L2 bound,
    every observed record can be unwrapped through `toInt64` and satisfies
    that bound. This hides the dependent dtype/domain case split from
    later rule proofs. -/
theorem PrivNDArray.record_toInt64_checkL2SqLe_of_signedRecordL2Bound
    {v : PrivNDArray} {rec : RawNDArrayValue} {C : Nat}
    (hvalid : PrivNDArray.MetadataValid v)
    (hdom : v.domain.signedRecordL2Bound? = some C)
    (hrec : rec ∈ v.value.recordsAlongBottom v.pshape) :
    RawNDArray.checkL2SqLe C rec.toInt64 := by
  have hcheck := hvalid.domain rec hrec
  have hparent_dtype : v.value.dtype = .int64 := by
    rw [PrivNDArray.value_dtype_eq_domain_dtype hvalid]
    exact NDArrayDomain.dtype_eq_int64_of_signedRecordL2Bound?_some hdom
  have hrec_dtype : rec.dtype = .int64 := by
    rw [RawNDArrayValue.recordsAlongBottom_dtype v.pshape v.value rec hrec,
      hparent_dtype]
  have hrec_eq := RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hrec_dtype
  rw [hrec_eq] at hcheck
  cases hd : v.domain with
  | int64 linf l1 l2 =>
      have hdom' := hdom
      rw [hd] at hdom'
      simp [NDArrayDomain.signedRecordL2Bound?,
        NDArrayDomain.recordL2Bound?] at hdom'
      have hcheck' := hcheck
      rw [hd] at hcheck'
      exact hcheck'.2.2 C hdom'
  | float64 finite linf l1 l2 =>
      have hdom' := hdom
      rw [hd] at hdom'
      simp [NDArrayDomain.signedRecordL2Bound?,
        NDArrayDomain.recordL2Bound?] at hdom'
  | uint64 linf =>
      have hdom' := hdom
      rw [hd] at hdom'
      simp [NDArrayDomain.signedRecordL2Bound?,
        NDArrayDomain.recordL2Bound?] at hdom'

/-- The L1 counterpart of
    `record_toInt64_checkL2SqLe_of_signedRecordL2Bound`. -/
theorem PrivNDArray.record_toInt64_checkL1Le_of_signedRecordL1Bound
    {v : PrivNDArray} {rec : RawNDArrayValue} {C : Nat}
    (hvalid : PrivNDArray.MetadataValid v)
    (hdom : v.domain.signedRecordL1Bound? = some C)
    (hrec : rec ∈ v.value.recordsAlongBottom v.pshape) :
    RawNDArray.checkL1Le C rec.toInt64 := by
  have hcheck := hvalid.domain rec hrec
  have hparent_dtype : v.value.dtype = .int64 := by
    rw [PrivNDArray.value_dtype_eq_domain_dtype hvalid]
    exact NDArrayDomain.dtype_eq_int64_of_signedRecordL1Bound?_some hdom
  have hrec_dtype : rec.dtype = .int64 := by
    rw [RawNDArrayValue.recordsAlongBottom_dtype v.pshape v.value rec hrec,
      hparent_dtype]
  have hrec_eq := RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hrec_dtype
  rw [hrec_eq] at hcheck
  cases hd : v.domain with
  | int64 linf l1 l2 =>
      have hdom' := hdom
      rw [hd] at hdom'
      simp [NDArrayDomain.signedRecordL1Bound?,
        NDArrayDomain.recordL1Bound?] at hdom'
      have hcheck' := hcheck
      rw [hd] at hcheck'
      exact hcheck'.2.1 C hdom'
  | float64 finite linf l1 l2 =>
      have hdom' := hdom
      rw [hd] at hdom'
      simp [NDArrayDomain.signedRecordL1Bound?,
        NDArrayDomain.recordL1Bound?] at hdom'
  | uint64 linf =>
      have hdom' := hdom
      rw [hd] at hdom'
      simp [NDArrayDomain.signedRecordL1Bound?,
        NDArrayDomain.recordL1Bound?] at hdom'

/-- Int64 storage makes record extraction commute with `toInt64`, independent
    of which norm capability established the dtype. -/
theorem PrivNDArray.recordsAlongBottom_toInt64_eq_map_toInt64_of_dtype_int64
    {v : PrivNDArray} (hparent_dtype : v.value.dtype = .int64) :
    v.value.toInt64.recordsAlongBottom v.pshape =
      (v.value.recordsAlongBottom v.pshape).map RawNDArrayValue.toInt64 := by
  cases hv : v.value with
  | int64 raw =>
      rw [RawNDArrayValue.toInt64_int64, RawNDArrayValue.recordsAlongBottom_int64]
      rw [List.map_map]
      change raw.recordsAlongBottom v.pshape =
        (raw.recordsAlongBottom v.pshape).map (fun x : RawNDArray Int64 => x)
      simp
  | float64 raw =>
      rw [hv] at hparent_dtype
      simp [RawNDArrayValue.dtype] at hparent_dtype
  | uint64 raw =>
      rw [hv] at hparent_dtype
      simp [RawNDArrayValue.dtype] at hparent_dtype

/-- Signed-int L2 capability also lets record lists commute with
    `RawNDArrayValue.toInt64`, because the parent value is int64. -/
theorem PrivNDArray.recordsAlongBottom_toInt64_eq_map_toInt64_of_signedRecordL2Bound
    {v : PrivNDArray} {C : Nat}
    (hvalid : PrivNDArray.MetadataValid v)
    (hdom : v.domain.signedRecordL2Bound? = some C) :
    v.value.toInt64.recordsAlongBottom v.pshape =
      (v.value.recordsAlongBottom v.pshape).map RawNDArrayValue.toInt64 := by
  have hparent_dtype : v.value.dtype = .int64 := by
    rw [PrivNDArray.value_dtype_eq_domain_dtype hvalid]
    exact NDArrayDomain.dtype_eq_int64_of_signedRecordL2Bound?_some hdom
  exact PrivNDArray.recordsAlongBottom_toInt64_eq_map_toInt64_of_dtype_int64
    hparent_dtype

/-- Signed-int L1 capability also lets record lists commute with `toInt64`. -/
theorem PrivNDArray.recordsAlongBottom_toInt64_eq_map_toInt64_of_signedRecordL1Bound
    {v : PrivNDArray} {C : Nat}
    (hvalid : PrivNDArray.MetadataValid v)
    (hdom : v.domain.signedRecordL1Bound? = some C) :
    v.value.toInt64.recordsAlongBottom v.pshape =
      (v.value.recordsAlongBottom v.pshape).map RawNDArrayValue.toInt64 := by
  have hparent_dtype : v.value.dtype = .int64 := by
    rw [PrivNDArray.value_dtype_eq_domain_dtype hvalid]
    exact NDArrayDomain.dtype_eq_int64_of_signedRecordL1Bound?_some hdom
  exact PrivNDArray.recordsAlongBottom_toInt64_eq_map_toInt64_of_dtype_int64
    hparent_dtype

/-- Bundle `value = wrapRaw κ raw` + `pshape = .record :: rest`
    substitutions with the
    structural `recordsAlongBottom_wrapRaw` + `recordsAlongBottom_record_head`
    composition. Useful in proofs that simultaneously rewrite pshape,
    value, records, and record-head. -/
theorem RawNDArrayValue.records_record_head_eq_via_wrapRaw_eq
    {κ : NDArrayDType} {v : RawNDArrayValue} {raw : RawNDArray κ.denote}
    {rest : PrivShape} {ps : PrivShape}
    (hv : v = RawNDArrayValue.wrapRaw κ raw)
    (hps : ps = .record :: rest) :
    v.recordsAlongBottom ps =
      raw.splitAxis0.map (RawNDArrayValue.wrapRaw κ) := by
  subst hps hv
  rw [RawNDArrayValue.recordsAlongBottom_wrapRaw,
      RawNDArray.recordsAlongBottom_record_head]

/-- Bundle `value = wrapRaw κ raw` substitution +
    `recordsAlongBottom_wrapRaw` + `List.length_map` into a single
    statement for record-count preservation proofs. -/
theorem RawNDArrayValue.records_length_eq_via_wrapRaw_eq
    {κ : NDArrayDType} {v : RawNDArrayValue} {raw : RawNDArray κ.denote}
    {ps_v ps_raw : PrivShape} {α : Type}
    {xs : List α} {f : α → RawNDArrayValue}
    (hv : v = RawNDArrayValue.wrapRaw κ raw)
    (h : v.recordsAlongBottom ps_v = xs.map f)
    (hps : ps_raw = ps_v) :
    (raw.recordsAlongBottom ps_raw).length = xs.length := by
  subst hps
  have hl := congrArg List.length h
  rw [hv, RawNDArrayValue.recordsAlongBottom_wrapRaw, List.length_map,
      List.length_map] at hl
  exact hl

/-- Storage-aware variant of `records_length_eq_via_wrapRaw_eq`.
    `PrivNDArray.records` is the privacy metric view; for lattice-backed
    float64 values, `value.recordsAlongBottom` is only its `valueRecord`
    image, so lengths bridge through `value_recordsAlongBottom...`. -/
theorem PrivNDArray.records_length_eq_via_value_wrapRaw_eq
    {κ : NDArrayDType} {v : PrivNDArray} {raw : RawNDArray κ.denote}
    {ps_raw : PrivShape} {α : Type}
    {xs : List α} {f : α → RawNDArrayValue}
    (hv : v.value = RawNDArrayValue.wrapRaw κ raw)
    (h : v.records = xs.map f)
    (hps : ps_raw = v.pshape) :
    (raw.recordsAlongBottom ps_raw).length = xs.length := by
  subst hps
  have hl := congrArg List.length
    (PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord v)
  rw [hv, RawNDArrayValue.recordsAlongBottom_wrapRaw, h,
      List.length_map, List.length_map] at hl
  simpa using hl

theorem recordHeadParams?_some {v : PrivNDArray} {rest : PrivShape}
    (h : recordHeadParams? v = some rest) :
    v.pshape = .record :: rest := by
  unfold recordHeadParams? at h
  cases hps : v.pshape with
  | nil => simp [hps] at h
  | cons head tail =>
      simp [hps] at h
      cases head with
      | record =>
          simp only [Option.some.injEq] at h
          subst h; rfl
      | fixed _ => simp at h

theorem shapeValid_record_nonempty {rest : PrivShape} {shape : List Nat}
    (h : shapeValid (.record :: rest) shape) : shape ≠ [] := by
  cases shape with
  | nil => simp [shapeValid] at h
  | cons _ _ => simp

/-- Under rank-2 `shapeValid [d₁, d₂] sh`, the runtime shape list is
    exactly `[N₁, N₂]` for some `N₁ N₂`. Returns `PSigma` (Type)
    rather than `Exists` (Prop) so it is usable in Type-valued
    `align_sound`. -/
def shapeValid_rank2_eq {sh : List Nat} {d₁ d₂ : PrivDim}
    (hsh : shapeValid [d₁, d₂] sh) :
    Σ' (s₁ : Nat) (s₂ : Nat), sh = [s₁, s₂] := by
  cases h : sh with
  | nil => rw [h] at hsh; cases d₁ <;> simp [shapeValid] at hsh
  | cons s₁ rest =>
      cases rest with
      | nil => rw [h] at hsh; cases d₁ <;> cases d₂ <;> simp [shapeValid] at hsh
      | cons s₂ rest' =>
          cases rest' with
          | nil => exact ⟨s₁, s₂, rfl⟩
          | cons _ _ => rw [h] at hsh; cases d₁ <;> cases d₂ <;> simp [shapeValid] at hsh

theorem recordHeadParams?_eq_of_controlRel
    {v v' : PrivNDArray}
    (hc : ControlRel .privNDArray v v') :
    recordHeadParams? v = recordHeadParams? v' := by
  unfold recordHeadParams?
  rw [hc.1]

private theorem mapNDArrayInt64_records_eq
    (proj : Int64 → Int64)
    {v : PrivNDArray} {raw : RawNDArray Int64}
    (hv : v.value = .int64 raw) :
    (liftMapInt64 proj (.int64 raw)).recordsAlongBottom v.pshape =
      (v.value.recordsAlongBottom v.pshape).map (liftMapInt64 proj) := by
  rw [hv]
  exact liftMapInt64_recordsAlongBottom proj _ _

private def alignNDArrayMapInt64
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    (coreInv : SourceAlignInv env env' c)
    (refIn : Ref Γ .privNDArray)
    (proj : Int64 → Int64)
    {raw raw' : RawNDArray Int64}
    (hv : (env.lookup refIn).value = .int64 raw)
    (hv' : (env'.lookup refIn).value = .int64 raw')
    {w w' : PrivNDArray}
    (h_align : w.align = (env.lookup refIn).align)
    (h_align' : w'.align = (env'.lookup refIn).align)
    (h_records_out :
      (RecordCap.privNDArray).impl.records w =
        (liftMapInt64 proj (.int64 raw)).recordsAlongBottom
          (env.lookup refIn).pshape)
    (h_records_out' :
      (RecordCap.privNDArray).impl.records w' =
        (liftMapInt64 proj (.int64 raw')).recordsAlongBottom
          (env'.lookup refIn).pshape)
    (h_bound : RecordCap.privNDArray.bound (env.lookup refIn) ≤
      RecordCap.privNDArray.bound w)
    (hmono : c ≤ c')
    (hfin : RecordCap.privNDArray.HasSourceBound (env.lookup refIn)) :
    AlignmentEvidence env env' c c' .privNDArray w w' :=
  alignPreserved coreInv refIn
    .privNDArray .privNDArray (liftMapInt64 proj)
    h_align h_align'
    (by
      have h := h_records_out.trans (mapNDArrayInt64_records_eq proj hv)
      have hrec :
          (env.lookup refIn).records =
            (env.lookup refIn).value.recordsAlongBottom
              (env.lookup refIn).pshape :=
        PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
          (env.lookup refIn) (by rw [hv]; rfl)
      simpa [hrec] using h)
    (by
      have h := h_records_out'.trans (mapNDArrayInt64_records_eq proj hv')
      have hrec :
          (env'.lookup refIn).records =
            (env'.lookup refIn).value.recordsAlongBottom
              (env'.lookup refIn).pshape :=
        PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
          (env'.lookup refIn) (by rw [hv']; rfl)
      simpa [hrec] using h)
    h_bound rfl
    (fun _ _ => lcsDist_map_le _ _ _)
    (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
      simp [RecordMetricSpec.UserMapCoherentOn])
    (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
      simp [RecordMetricSpec.UserMetadataCoherent])
    hmono hfin

def mapInt64NDArrayRuleSound (proj : Int64 → Int64) :
    RuleSoundness (mapInt64NDArrayImpl proj) where
  counter_sound := counter_sound_same (by
    intro env c
    cases hv : (env.lookup .here).value with
    | int64 _ => simp [mapInt64NDArrayImpl, hv]
    | float64 _ => simp [mapInt64NDArrayImpl, hv]
    | uint64 _ => simp [mapInt64NDArrayImpl, hv])
  control_sound := control_sound_same_counter (by
    intro env k
    cases hv : (env.lookup .here).value with
    | int64 _ => simp [mapInt64NDArrayImpl, hv]
    | float64 _ => simp [mapInt64NDArrayImpl, hv]
    | uint64 _ => simp [mapInt64NDArrayImpl, hv]) (by
    intro env env' k ctx
    obtain ⟨hps, ha, hd, hb, hmr⟩ := ctx.control.lookup .here
    have hdt : (env.lookup .here).value.dtype = (env'.lookup .here).value.dtype :=
      PrivNDArray.value_dtype_eq_of_domain_eq hd
        (ctx.valid.metadata .here) (ctx.valid'.metadata .here)
    cases hv : (env.lookup .here).value with
    | int64 raw =>
        cases hv' : (env'.lookup .here).value with
        | int64 raw' =>
            show ResultControlRel _ (mapInt64NDArrayImpl proj env k).1
                                     (mapInt64NDArrayImpl proj env' k).1
            simp only [mapInt64NDArrayImpl, hv, hv']
            exact ⟨hps, ha, rfl, hb, hmr.1, trivial⟩
        | float64 _ =>
            rw [hv, hv'] at hdt
            simp [RawNDArrayValue.dtype] at hdt
        | uint64 _ =>
            rw [hv, hv'] at hdt
            simp [RawNDArrayValue.dtype] at hdt
    | float64 raw =>
        cases hv' : (env'.lookup .here).value with
        | int64 _ =>
            rw [hv, hv'] at hdt
            simp [RawNDArrayValue.dtype] at hdt
        | float64 _ =>
            show ResultControlRel _ (mapInt64NDArrayImpl proj env k).1
                                     (mapInt64NDArrayImpl proj env' k).1
            simp [mapInt64NDArrayImpl, hv, hv', ResultControlRel]
        | uint64 _ =>
            rw [hv, hv'] at hdt
            simp [RawNDArrayValue.dtype] at hdt
    | uint64 raw =>
        cases hv' : (env'.lookup .here).value with
        | int64 _ =>
            rw [hv, hv'] at hdt
            simp [RawNDArrayValue.dtype] at hdt
        | float64 _ =>
            rw [hv, hv'] at hdt
            simp [RawNDArrayValue.dtype] at hdt
        | uint64 _ =>
            show ResultControlRel _ (mapInt64NDArrayImpl proj env k).1
                                     (mapInt64NDArrayImpl proj env' k).1
            simp [mapInt64NDArrayImpl, hv, hv', ResultControlRel])
  metadata_sound := by
    intro env w c c' envVal happly
    refine { shape := ?_, domain := ?_, size := ?_, provenance := ?_ }
    · -- shape
      have hshFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.ShapeValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).shape
      have ⟨hvalid, hsh, hone, _⟩ := hshFn .here
      cases hv : (env.lookup .here).value with
      | int64 raw =>
          rw [hv] at hvalid hsh
          simp only [mapInt64NDArrayImpl, hv, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          refine ⟨?_, ?_, hone, rfl⟩
          · show (raw.map proj).Valid; exact RawNDArray.map_valid hvalid
          · show shapeValid (env.lookup .here).pshape (raw.map proj).shape; exact hsh
      | float64 _ => simp [mapInt64NDArrayImpl, hv] at happly
      | uint64 _ => simp [mapInt64NDArrayImpl, hv] at happly
    · -- domain
      cases hv : (env.lookup .here).value with
      | int64 raw =>
          simp only [mapInt64NDArrayImpl, hv, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          intro rec hrec
          exact NDArrayDomain.checkRawRecord_top_int64
            (RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec)
      | float64 _ => simp [mapInt64NDArrayImpl, hv] at happly
      | uint64 _ => simp [mapInt64NDArrayImpl, hv] at happly
    · -- size: cellwise map preserves record count
      cases hv : (env.lookup .here).value with
      | int64 raw =>
          simp only [mapInt64NDArrayImpl, hv, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
          simp only [PrivNDArray.SizeValid, hv,
                     RawNDArrayValue.recordsAlongBottom_int64] at hsz
          show recordsCappedBy (env.lookup .here).maxRecords
            ((RawNDArrayValue.int64 (raw.map proj)).recordsAlongBottom
              (env.lookup .here).pshape)
          simp only [RawNDArrayValue.recordsAlongBottom_int64,
                     RawNDArray.recordsAlongBottom_map]
          exact recordsCappedBy_of_length_eq hsz (by simp)
      | float64 _ => simp [mapInt64NDArrayImpl, hv] at happly
      | uint64 _ => simp [mapInt64NDArrayImpl, hv] at happly
    · -- provenance
      cases hv : (env.lookup .here).value with
      | int64 raw =>
          simp only [mapInt64NDArrayImpl, hv, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
      | float64 _ => simp [mapInt64NDArrayImpl, hv] at happly
      | uint64 _ => simp [mapInt64NDArrayImpl, hv] at happly
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    obtain ⟨hps, _ha, _hd, _⟩ := hinv.control.lookup .here
    cases hv : (env.lookup .here).value with
    | int64 raw =>
        cases hv' : (env'.lookup .here).value with
        | int64 raw' =>
            simp only [mapInt64NDArrayImpl, hv, Prod.mk.injEq] at happly₁
            simp only [mapInt64NDArrayImpl, hv', Prod.mk.injEq] at happly₂
            obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
            cases hw; cases hw'
            obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
            refine ⟨PrivNDArray.ControlRel.bound_eq hout, ?_⟩
            have h₁ := liftMapInt64_recordsAlongBottom proj
              (env.lookup .here).pshape (.int64 raw)
            have h₂ := liftMapInt64_recordsAlongBottom proj
              (env.lookup .here).pshape (.int64 raw')
            have hrec :
                RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                  (.int64 raw) = (env.lookup .here).records := by
              rw [← hv]
              exact (PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
                (env.lookup .here) (by rw [hv]; rfl)).symm
            have hrec' :
                RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                  (.int64 raw') = (env'.lookup .here).records := by
              rw [hps, ← hv']
              exact (PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
                (env'.lookup .here) (by rw [hv']; rfl)).symm
            show lcsDist _ _ ≤ (env.lookup .here).bound
            simp only [PrivNDArray.records, PrivNDArrayStorage.records]
            rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hps.symm,
                show (RawNDArrayValue.int64 (raw.map proj))
                  = liftMapInt64 proj (.int64 raw) from rfl,
                show (RawNDArrayValue.int64 (raw'.map proj))
                  = liftMapInt64 proj (.int64 raw') from rfl,
                h₁, h₂, hrec, hrec']
            exact (lcsDist_map_le _ _ _).trans hdist
        | float64 _ =>
            simp [mapInt64NDArrayImpl, hv'] at happly₂
        | uint64 _ =>
            simp [mapInt64NDArrayImpl, hv'] at happly₂
    | float64 _ =>
        simp [mapInt64NDArrayImpl, hv] at happly₁
    | uint64 _ =>
        simp [mapInt64NDArrayImpl, hv] at happly₁
  align_sound := (by
    intro env env' w w' k k' hinv hrun hrun' _hout hmono
    have h₁ := hrun
    have h₂ := hrun'
    cases hv : (env.lookup .here).value with
    | int64 raw =>
        cases hv' : (env'.lookup .here).value with
        | int64 raw' =>
            simp only [mapInt64NDArrayImpl, hv, Prod.mk.injEq] at h₁
            simp only [mapInt64NDArrayImpl, hv', Prod.mk.injEq] at h₂
            obtain ⟨hw, hc⟩ := h₁; obtain ⟨hw', hc'⟩ := h₂
            cases hw; cases hc; cases hw'; cases hc'
            exact alignNDArrayMapInt64 hinv.sourceAlign .here proj hv hv'
              rfl rfl rfl rfl (Nat.le_refl _) hmono trivial
        | float64 _ =>
            simp [mapInt64NDArrayImpl, hv'] at h₂
        | uint64 _ =>
            simp [mapInt64NDArrayImpl, hv'] at h₂
    | float64 _ =>
        simp [mapInt64NDArrayImpl, hv] at h₁
    | uint64 _ =>
        simp [mapInt64NDArrayImpl, hv] at h₁)

def latticeProvenanceFloat64NDArrayRuleSound :
    RuleSoundness latticeProvenanceFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp [latticeProvenanceFloat64NDArrayImpl]
    cases (env.lookup .here).storage <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env k
    dsimp [latticeProvenanceFloat64NDArrayImpl]
    cases (env.lookup .here).storage <;> rfl) (by
    intro env env' k ctx
    have hstor := PrivNDArray.ControlRel.storage_eq (ctx.control.lookup .here)
    show ResultControlRel _ (latticeProvenanceFloat64NDArrayImpl env k).1
      (latticeProvenanceFloat64NDArrayImpl env' k).1
    dsimp [latticeProvenanceFloat64NDArrayImpl]
    cases hs : (env.lookup .here).storage with
    | plain raw =>
        cases hs' : (env'.lookup .here).storage with
        | plain raw' =>
            simp [ResultControlRel, ControlRel]
        | latticeFloat64 raw' p' =>
            simp [hs, hs', PrivNDArrayStorage.ControlRel] at hstor
    | latticeFloat64 raw p =>
        cases hs' : (env'.lookup .here).storage with
        | plain raw' =>
            simp [hs, hs', PrivNDArrayStorage.ControlRel] at hstor
        | latticeFloat64 raw' p' =>
            have hp : p = p' := by
              simpa [hs, hs', PrivNDArrayStorage.ControlRel] using hstor
            subst hp
            simp [ResultControlRel, ControlRel])
  metadata_sound := by
    intro _env _w _c _c' _envVal _happly
    exact ⟨trivial, trivial⟩
  bound_sound := by
    intros
    trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def latticeWitnessFloat64NDArrayRuleSound :
    RuleSoundness latticeWitnessFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp [latticeWitnessFloat64NDArrayImpl]
    cases (env.lookup .here).storage <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env k
    dsimp [latticeWitnessFloat64NDArrayImpl]
    cases (env.lookup .here).storage <;> rfl) (by
    intro env env' k ctx
    obtain ⟨hps, hal, _hdom, hb, hmr, hstor⟩ := ctx.control.lookup .here
    show ResultControlRel _ (latticeWitnessFloat64NDArrayImpl env k).1
      (latticeWitnessFloat64NDArrayImpl env' k).1
    dsimp [latticeWitnessFloat64NDArrayImpl]
    cases hs : (env.lookup .here).storage with
    | plain raw =>
        cases hs' : (env'.lookup .here).storage with
        | plain raw' =>
            simp [ResultControlRel]
        | latticeFloat64 raw' p' =>
            simp [hs, hs', PrivNDArrayStorage.ControlRel] at hstor
    | latticeFloat64 raw p =>
        cases hs' : (env'.lookup .here).storage with
        | plain raw' =>
            simp [hs, hs', PrivNDArrayStorage.ControlRel] at hstor
        | latticeFloat64 raw' p' =>
            have hp : p = p' := by
              simpa [hs, hs', PrivNDArrayStorage.ControlRel] using hstor
            subst hp
            simp [ResultControlRel,
              NDArrayFloat64LatticeProvenance.linfBound?,
              NDArrayFloat64LatticeProvenance.l1Bound?,
              NDArrayFloat64LatticeProvenance.l2Bound?]
            exact ⟨hps, hal, rfl, hb, hmr, trivial⟩)
  metadata_sound := by
    intro env w c c' envVal happly
    dsimp [latticeWitnessFloat64NDArrayImpl] at happly
    cases hs : (env.lookup .here).storage with
    | plain raw =>
        simp [hs] at happly
    | latticeFloat64 raw p =>
        simp only [hs, Prod.mk.injEq] at happly
        obtain ⟨hw, _hc⟩ := happly
        cases hw
        have ⟨hvalid, hshape, hone, _hdt⟩ :=
          (envVal.metadata (ty := .privNDArray) .here).shape
        have hvalValid :
            (RawNDArray.descaleInt64ToFloat64 raw p.k).Valid := by
          simpa [PrivNDArray.value, PrivNDArrayStorage.value, hs,
            RawNDArrayValue.Valid] using hvalid
        have hrawValid : raw.Valid :=
          RawNDArray.valid_of_descaleInt64ToFloat64_valid hvalValid
        have hrawShape : shapeValid (env.lookup .here).pshape raw.shape := by
          simpa [PrivNDArray.value, PrivNDArrayStorage.value, hs,
            RawNDArrayValue.shape_float64,
            RawNDArray.descaleInt64ToFloat64_shape] using hshape
        have hstorValid : (env.lookup .here).StorageValid :=
          (envVal.metadata (ty := .privNDArray) .here).provenance
        have hsize : (env.lookup .here).SizeValid :=
          (envVal.metadata (ty := .privNDArray) .here).size
        refine ⟨?shape, ?domain, ?size, ?prov⟩
        · exact ⟨hrawValid, hrawShape, hone, rfl⟩
        · simpa [PrivNDArray.DomainValid, PrivNDArray.StorageValid,
            PrivNDArrayStorage.records, hs,
            NDArrayFloat64LatticeProvenance.linfBound?,
            NDArrayFloat64LatticeProvenance.l1Bound?,
            NDArrayFloat64LatticeProvenance.l2Bound?]
            using hstorValid
        · unfold PrivNDArray.SizeValid at hsize ⊢
          rw [PrivNDArray.value, hs, PrivNDArrayStorage.value] at hsize
          exact recordsCappedBy_of_length_eq hsize (by
            rw [RawNDArrayValue.recordsAlongBottom_int64,
              RawNDArrayValue.recordsAlongBottom_float64]
            simp only [List.length_map]
            rw [RawNDArray.recordsAlongBottom_length _ _ hrawShape,
              RawNDArray.recordsAlongBottom_length _ _ (by
                simpa [RawNDArray.descaleInt64ToFloat64_shape] using hrawShape)]
            simp [RawNDArray.descaleInt64ToFloat64_shape])
        · simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    dsimp [latticeWitnessFloat64NDArrayImpl] at happly₁ happly₂
    cases hs : (env.lookup .here).storage with
    | plain raw =>
        simp [hs] at happly₁
    | latticeFloat64 raw p =>
        cases hs' : (env'.lookup .here).storage with
        | plain raw' =>
            simp [hs'] at happly₂
        | latticeFloat64 raw' p' =>
            simp only [hs, Prod.mk.injEq] at happly₁
            simp only [hs', Prod.mk.injEq] at happly₂
            obtain ⟨hw, _⟩ := happly₁
            obtain ⟨hw', _⟩ := happly₂
            cases hw; cases hw'
            obtain ⟨_hboundEq, hdist⟩ := hinv.bound.boundRel .here
            refine ⟨PrivNDArray.ControlRel.bound_eq hout, ?_⟩
            simpa [PrivNDArray.records, PrivNDArrayStorage.records, hs, hs']
              using hdist
  align_sound := by
    intro env env' w w' k k' hinv hrun hrun' _hout hmono
    have happly₁ := hrun
    have happly₂ := hrun'
    dsimp [latticeWitnessFloat64NDArrayImpl] at happly₁ happly₂
    cases hs : (env.lookup .here).storage with
    | plain raw =>
        simp [hs] at happly₁
    | latticeFloat64 raw p =>
        cases hs' : (env'.lookup .here).storage with
        | plain raw' =>
            simp [hs'] at happly₂
        | latticeFloat64 raw' p' =>
            simp only [hs, Prod.mk.injEq] at happly₁
            simp only [hs', Prod.mk.injEq] at happly₂
            obtain ⟨hw, hc⟩ := happly₁
            obtain ⟨hw', hc'⟩ := happly₂
            cases hw; cases hc; cases hw'; cases hc'
            refine alignPreserved hinv.sourceAlign .here
              .privNDArray .privNDArray id
              rfl rfl ?_ ?_
              (Nat.le_refl _) rfl
              (fun xs ys => by simp)
              (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
                simp [RecordMetricSpec.UserMapCoherentOn])
              (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
                simp [RecordMetricSpec.UserMetadataCoherent])
              hmono trivial
            · simp [PrivNDArray.records, PrivNDArrayStorage.records, hs]
            · simp [PrivNDArray.records, PrivNDArrayStorage.records, hs']

def latticeScaleKFloat64NDArrayRuleSound :
    RuleSoundness latticeScaleKFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp [latticeScaleKFloat64NDArrayImpl]
    cases (env.lookup .here).storage <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env k
    dsimp [latticeScaleKFloat64NDArrayImpl]
    cases (env.lookup .here).storage <;> rfl) (by
    intro env env' k ctx
    have hstor := PrivNDArray.ControlRel.storage_eq (ctx.control.lookup .here)
    show ResultControlRel _ (latticeScaleKFloat64NDArrayImpl env k).1
      (latticeScaleKFloat64NDArrayImpl env' k).1
    dsimp [latticeScaleKFloat64NDArrayImpl]
    cases hs : (env.lookup .here).storage with
    | plain raw =>
        cases hs' : (env'.lookup .here).storage with
        | plain raw' =>
            simp [ResultControlRel]
        | latticeFloat64 raw' p' =>
            simp [hs, hs', PrivNDArrayStorage.ControlRel] at hstor
    | latticeFloat64 raw p =>
        cases hs' : (env'.lookup .here).storage with
        | plain raw' =>
            simp [hs, hs', PrivNDArrayStorage.ControlRel] at hstor
        | latticeFloat64 raw' p' =>
            have hp : p = p' := by
              simpa [hs, hs', PrivNDArrayStorage.ControlRel] using hstor
            subst hp
            simp [ResultControlRel])
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intros
    trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def materializeFloat64NDArrayRuleSound :
    RuleSoundness materializeFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp [materializeFloat64NDArrayImpl]
    cases (env.lookup .here).domain <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env k
    dsimp [materializeFloat64NDArrayImpl]
    cases (env.lookup .here).domain <;> rfl) (by
    intro env env' k ctx
    obtain ⟨hps, hal, hdom, hb, hmr, _hstor⟩ := ctx.control.lookup .here
    show ResultControlRel _ (materializeFloat64NDArrayImpl env k).1
      (materializeFloat64NDArrayImpl env' k).1
    dsimp [materializeFloat64NDArrayImpl]
    cases hd : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hd' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hdom]; exact hd
        simp [hd', ResultControlRel]
        exact ⟨hps, hal, rfl, hb, hmr, trivial⟩
    | int64 linf l1 l2 =>
        have hd' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
          rw [← hdom]; exact hd
        simp [hd', ResultControlRel]
    | uint64 linf =>
        have hd' : (env'.lookup .here).domain = .uint64 linf := by
          rw [← hdom]; exact hd
        simp [hd', ResultControlRel])
  metadata_sound := by
    intro env w c c' envVal happly
    dsimp [materializeFloat64NDArrayImpl] at happly
    cases hd : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        simp only [hd, Prod.mk.injEq] at happly
        obtain ⟨hw, _⟩ := happly
        cases hw
        have hmeta := envVal.metadata (ty := .privNDArray) .here
        have htyped : (env.lookup .here).value.dtype = .float64 := by
          simpa [hd, NDArrayDomain.dtype] using hmeta.shape.2.2.2
        refine ⟨?shape, ?domain, ?size, ?prov⟩
        · exact ⟨hmeta.shape.1, hmeta.shape.2.1, hmeta.shape.2.2.1, by
            simpa [PrivNDArray.value, PrivNDArrayStorage.value] using htyped⟩
        · intro rec hrec
          have hrec' :
              rec ∈ (env.lookup .here).value.recordsAlongBottom
                (env.lookup .here).pshape := by
            simpa [PrivNDArray.value, PrivNDArrayStorage.value] using hrec
          have hrecDtype :
              rec.dtype = (env.lookup .here).value.dtype :=
            RawNDArrayValue.recordsAlongBottom_dtype
              (env.lookup .here).pshape (env.lookup .here).value rec hrec'
          exact NDArrayDomain.checkRawRecord_top_float64
            (by simpa [htyped] using hrecDtype)
        · exact hmeta.size
        · simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
    | int64 linf l1 l2 =>
        simp [hd] at happly
    | uint64 linf =>
        simp [hd] at happly
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    dsimp [materializeFloat64NDArrayImpl] at happly₁ happly₂
    obtain ⟨_hps, _hal, hdom, _hb, _hmr, hstorage⟩ := hinv.control.lookup .here
    cases hd : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hd' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hdom]; exact hd
        simp only [hd, hd', Prod.mk.injEq] at happly₁ happly₂
        obtain ⟨hw, _⟩ := happly₁
        obtain ⟨hw', _⟩ := happly₂
        cases hw; cases hw'
        obtain ⟨_hboundEq, hdist⟩ := hinv.bound.boundRel .here
        refine ⟨PrivNDArray.ControlRel.bound_eq hout, ?_⟩
        have hvalueRecord :
            (env.lookup .here).storage.valueRecord =
              (env'.lookup .here).storage.valueRecord :=
          PrivNDArrayStorage.valueRecord_eq_of_controlRel hstorage
        show lcsDist _ _ ≤ (env.lookup .here).bound
        simp only [PrivNDArray.records, PrivNDArrayStorage.records]
        rw [PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env.lookup .here),
            PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
              (env'.lookup .here)]
        rw [← hvalueRecord]
        exact (lcsDist_map_le _ _ _).trans hdist
    | int64 linf l1 l2 =>
        simp [hd] at happly₁
    | uint64 linf =>
        simp [hd] at happly₁
  align_sound := by
    intro env env' w w' k k' hinv hrun hrun' _hout hmono
    have happly₁ := hrun
    have happly₂ := hrun'
    dsimp [materializeFloat64NDArrayImpl] at happly₁ happly₂
    obtain ⟨_hps, _hal, hdom, _hb, _hmr, hstorage⟩ := hinv.control.lookup .here
    cases hd : (env.lookup .here).domain with
    | float64 finite linf l1 l2 =>
        have hd' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hdom]; exact hd
        simp only [hd, hd', Prod.mk.injEq] at happly₁ happly₂
        obtain ⟨hw, hc⟩ := happly₁
        obtain ⟨hw', hc'⟩ := happly₂
        cases hw; cases hc; cases hw'; cases hc'
        have hvalueRecord :
            (env.lookup .here).storage.valueRecord =
              (env'.lookup .here).storage.valueRecord :=
          PrivNDArrayStorage.valueRecord_eq_of_controlRel hstorage
        refine alignPreserved hinv.sourceAlign .here
          .privNDArray .privNDArray
          (env.lookup .here).storage.valueRecord
          rfl rfl ?_ ?_
          (Nat.le_refl _) rfl
          (fun xs ys => lcsDist_map_le _ _ _)
          (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
            simp [RecordMetricSpec.UserMapCoherentOn])
          (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
            simp [RecordMetricSpec.UserMetadataCoherent])
          hmono trivial
        · simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                (env.lookup .here)]
        · simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [PrivNDArray.value_recordsAlongBottom_eq_records_map_valueRecord
                (env'.lookup .here)]
          rw [← hvalueRecord]
    | int64 linf l1 l2 =>
        simp [hd] at happly₁
    | uint64 linf =>
        simp [hd] at happly₁

end PrivJail
