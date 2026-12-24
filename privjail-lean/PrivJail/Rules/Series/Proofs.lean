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
import PrivJail.Rules.Series.Impls
import PrivJail.Rules.Series.Proofs.ValueCounts

noncomputable section

namespace PrivJail

theorem normalizeMappedRawSeries_valid (source result : RawSeries)
    (hsource : RawSeries.Valid source) :
    RawSeries.Valid (RawSeries.normalizeMapped source result) := by
  unfold RawSeries.normalizeMapped RawSeries.Valid
  by_cases hlen : result.values.length = source.values.length
  · rw [if_pos hlen]
    unfold RawSeries.setAxisFrom
    simpa [hlen] using hsource
  · rw [if_neg hlen]
    exact Or.inl rfl

theorem normalizeZippedRawSeries_valid (left right result : RawSeries)
    (hleft : RawSeries.Valid left) :
    RawSeries.Valid (RawSeries.normalizeZipped left right result) := by
  unfold RawSeries.normalizeZipped
  unfold RawSeries.Valid
  by_cases hlen : result.values.length = min left.values.length right.values.length
  · rw [if_pos hlen]
    unfold RawSeries.setAxisFrom
    change (left.takeRows (min left.values.length right.values.length)).index = [] ∨
      (left.takeRows (min left.values.length right.values.length)).index.length =
        result.values.length
    rcases RawSeries.takeRows_valid _ left hleft with hindex | hindex
    · exact Or.inl hindex
    · right
      calc
        (left.takeRows (min left.values.length right.values.length)).index.length =
            (left.takeRows (min left.values.length right.values.length)).values.length := hindex
        _ = min left.values.length right.values.length := by
          simp [RawSeries.takeRows, RawSeries.takeValues_length]
        _ = result.values.length := hlen.symm
  · rw [if_neg hlen]
    exact Or.inl rfl

@[simp] theorem normalizeMappedRawSeries_values (source result : RawSeries) :
    (RawSeries.normalizeMapped source result).values = result.values := by
  by_cases hlen : result.values.length = source.values.length <;>
    simp [RawSeries.normalizeMapped,
      RawSeries.setAxisFrom, RawSeries.resetIndex, hlen]

@[simp] theorem normalizeMappedRawSeries_toRawValues (source result : RawSeries) :
    (RawSeries.normalizeMapped source result).toRawValues = result.toRawValues := by
  simp [RawSeries.toRawValues]

@[simp] theorem normalizeZippedRawSeries_values (left right result : RawSeries) :
    (RawSeries.normalizeZipped left right result).values = result.values := by
  by_cases hlen : result.values.length = min left.values.length right.values.length <;>
    simp [RawSeries.normalizeZipped,
      RawSeries.setAxisFrom, RawSeries.resetIndex, hlen]

@[simp] theorem normalizeZippedRawSeries_toRawValues (left right result : RawSeries) :
    (RawSeries.normalizeZipped left right result).toRawValues = result.toRawValues := by
  simp [RawSeries.toRawValues]

/-- Rule-local alignment evidence for a unary operation producing a Series view. -/
@[inline] def alignViewSidecarSeries
    {Γ : List CoreTy} {ty_i : CoreTy} {env env' : Env Γ} {c c' : ℕ}
    (_coreInv : SourceAlignInv env env' c)
    (refIn : Ref Γ ty_i)
    (capIn : RecordCap ty_i)
    (translator : capIn.impl.Row → (RecordCap.privSeries).impl.Row)
    {w w' : PrivSeries}
    (h_align : (RecordCap.privSeries).align w = capIn.align (env.lookup refIn))
    (h_align' : (RecordCap.privSeries).align w' = capIn.align (env'.lookup refIn))
    (h_records : (RecordCap.privSeries).impl.records w =
      (capIn.impl.records (env.lookup refIn)).map translator)
    (h_records' : (RecordCap.privSeries).impl.records w' =
      (capIn.impl.records (env'.lookup refIn)).map translator)
    (hle : c ≤ c')
    (mode : ViewMetricMode capIn (env.lookup refIn)
      RecordCap.privSeries translator w) :
    AlignmentEvidence env env' c c' .privSeries w w' :=
  AlignmentEvidence.fromOutputSourceUpdate <|
    .viewSidecar _ hle
      { leafTy := ty_i
        rrefIn := RecordRef.ofRef refIn
        capIn := capIn
        inLeaf := env.lookup refIn
        inLeaf' := env'.lookup refIn
        h_lookup := rfl
        h_lookup' := rfl
        capOut := RecordCap.privSeries
        translator := translator
        h_align := h_align
        h_align' := h_align'
        h_records := h_records
        h_records' := h_records' }
    mode

/-- Rule-local alignment evidence for a binary operation producing a Series view. -/
@[inline] def alignBinaryViewSidecarSeries
    {Γ : List CoreTy} {ty_i₁ ty_i₂ : CoreTy} {env env' : Env Γ} {c c' : ℕ}
    (_coreInv : SourceAlignInv env env' c)
    (refIn₁ : Ref Γ ty_i₁) (refIn₂ : Ref Γ ty_i₂)
    (capIn₁ : RecordCap ty_i₁) (capIn₂ : RecordCap ty_i₂)
    (translator : capIn₁.impl.Row → capIn₂.impl.Row →
      (RecordCap.privSeries).impl.Row)
    {w w' : PrivSeries}
    (h_align : (RecordCap.privSeries).align w = capIn₁.align (env.lookup refIn₁))
    (h_align' : (RecordCap.privSeries).align w' = capIn₁.align (env'.lookup refIn₁))
    (h_align_in_env : capIn₁.align (env.lookup refIn₁) =
      capIn₂.align (env.lookup refIn₂))
    (h_records : (RecordCap.privSeries).impl.records w =
      List.zipWith translator
        (capIn₁.impl.records (env.lookup refIn₁))
        (capIn₂.impl.records (env.lookup refIn₂)))
    (h_records' : (RecordCap.privSeries).impl.records w' =
      List.zipWith translator
        (capIn₁.impl.records (env'.lookup refIn₁))
        (capIn₂.impl.records (env'.lookup refIn₂)))
    (hle : c ≤ c')
    (mode : Zip2ViewMetricMode capIn₁ (env.lookup refIn₁)
      capIn₂ (env.lookup refIn₂) RecordCap.privSeries translator w) :
    AlignmentEvidence env env' c c' .privSeries w w' :=
  AlignmentEvidence.fromOutputSourceUpdate <|
    .binaryViewSidecar _ hle
      { ty_in₁ := ty_i₁
        ty_in₂ := ty_i₂
        refIn₁ := refIn₁
        refIn₂ := refIn₂
        capIn₁ := capIn₁
        capIn₂ := capIn₂
        capOut := RecordCap.privSeries
        translator := translator
        h_align := h_align
        h_align' := h_align'
        h_align_in_env := h_align_in_env
        h_records := h_records
        h_records' := h_records' }
    mode

theorem map_clamp_eq_self_of_contains (d : IntDomain) {lo hi : ℤ}
    (hlo : d.lo? = some lo) (hhi : d.hi? = some hi) :
    (l : List ℤ) → (∀ x ∈ l, d.contains x) → l.map (clampInt lo hi) = l
  | [], _ => rfl
  | x :: xs, hmem => by
      have hx := hmem x (by simp)
      have hxs : ∀ y ∈ xs, d.contains y := fun y hy => hmem y (by simp [hy])
      have hxClamp : clampInt lo hi x = x := by
        have hlo' := hx.1 lo hlo; have hhi' := hx.2 hi hhi; simp [clampInt]; omega
      simp [hxClamp, map_clamp_eq_self_of_contains d hlo hhi xs hxs]

theorem ValueDomainSpec.negateInt_check {s : ValueDomainSpec .int64} {x : Int64}
    (_hx : s.check x) : ValueDomainSpec.negateInt s |>.check (-x) :=
  trivial

/-- The canonical `Bool` categorical domain `{false, true}`. Used as
    the output domain for comparison / logical rules, so downstream
    `groupByColumnDataFrameRule` can partition by their result. Strictly tighter
    than `.bool .any`. -/
@[simp] theorem mem_boolCategoryDomain (b : Bool) :
    b ∈ boolCategoryDomain.categories := by cases b <;> decide

private theorem series_hasSourceBound_of_row_boundOpt
    (v : PrivSeries) {w : PrivSeries}
    (hunit : w.unit = .row)
    (hbound : w.bound = v.boundOpt)
    (h : (RecordCap.privSeries).HasSourceBound w) :
    (RecordCap.privSeries).HasSourceBound v := by
  cases hu : v.unit with
  | row =>
      change (match v.unit with
        | .row => v.boundOpt = some (v.bound.getD 0)
        | .user _ => v.bound = some (v.bound.getD 0))
      rw [hu]
      change (match w.unit with
        | .row => w.boundOpt = some (w.bound.getD 0)
        | .user _ => w.bound = some (w.bound.getD 0)) at h
      rw [hunit] at h
      cases hb : v.boundOpt with
      | none =>
          simp [ hbound, hunit, PrivSeries.boundOpt, hb] at h
      | some n =>
          have hvb : v.bound = some n := by
            simpa [PrivSeries.boundOpt, hu] using hb
          simp [   hvb]
  | user _ =>
      have hwbound : w.bound = none := by
        simp [hbound, PrivSeries.boundOpt, hu]
      exact (RecordCap.HasSourceBound.not_of_series_bound_none
        RecordCap.privSeries hwbound h).elim

def series_lcsMap_or_noSourceBound
    (v w : PrivSeries)
    {translator : (RecordCap.privSeries).impl.Row →
      (RecordCap.privSeries).impl.Row}
    (hunit : w.unit = .row)
    (hbound : w.bound = v.boundOpt) :
    ViewMetricMode RecordCap.privSeries v RecordCap.privSeries translator w := by
  cases hb : v.boundOpt with
  | none =>
      refine ViewMetricMode.noSourceBoundLcs
        (RecordCap.HasSourceBound.not_of_series_bound_none
          RecordCap.privSeries ?_)
        (RecordCap.recordMetricMode_privSeries_row w hunit)
      simp [hbound, hb]
  | some n =>
      have h_kind_in : (RecordCap.privSeries).recordMetricMode v = .lcs := by
        cases hu : v.unit with
        | row => exact RecordCap.recordMetricMode_privSeries_row v hu
        | user _ =>
            simp [PrivSeries.boundOpt, hu] at hb
      have h_kind_out : (RecordCap.privSeries).recordMetricMode w = .lcs :=
        RecordCap.recordMetricMode_privSeries_row w hunit
      refine .lcsMap h_kind_in h_kind_out
        (series_hasSourceBound_of_row_boundOpt v hunit hbound) ?_
      change v.bound.getD 0 ≤ w.bound.getD 0
      have hvb : v.bound = some n := by
        cases hu : v.unit with
        | row =>
            simpa [PrivSeries.boundOpt, hu] using hb
        | user _ =>
          simp [PrivSeries.boundOpt, hu] at hb
      simp [hbound, hb, hvb]

private def series_lcsZip_or_noSourceBound
    (v₁ v₂ w : PrivSeries)
    {translator : (RecordCap.privSeries).impl.Row →
      (RecordCap.privSeries).impl.Row → (RecordCap.privSeries).impl.Row}
    (hunit : w.unit = .row)
    (hbound : w.bound =
      (match v₁.unit, v₂.unit with
       | .row, .row => v₁.bound
       | _, _ => none)) :
    Zip2ViewMetricMode RecordCap.privSeries v₁
      RecordCap.privSeries v₂ RecordCap.privSeries translator w := by
  cases hu₁ : v₁.unit <;> cases hu₂ : v₂.unit
  · cases hb : v₁.bound with
    | none =>
        refine Zip2ViewMetricMode.noSourceBoundLcs
          (RecordCap.HasSourceBound.not_of_series_bound_none
            RecordCap.privSeries ?_)
          (RecordCap.recordMetricMode_privSeries_row w hunit)
        simp [hbound, hu₁, hu₂, hb]
    | some n =>
        have h_kind_in1 : (RecordCap.privSeries).recordMetricMode v₁ = .lcs :=
          RecordCap.recordMetricMode_privSeries_row v₁ hu₁
        have h_kind_out : (RecordCap.privSeries).recordMetricMode w = .lcs :=
          RecordCap.recordMetricMode_privSeries_row w hunit
        refine .lcsZip h_kind_in1 h_kind_out ?_ ?_
        · intro h
          exact series_hasSourceBound_of_row_boundOpt v₁ hunit
            (by simpa [PrivSeries.boundOpt, hu₁, hu₂] using hbound) h
        · change v₁.bound.getD 0 ≤ w.bound.getD 0
          simp [hbound, hu₁, hu₂, hb]
  · refine Zip2ViewMetricMode.noSourceBoundLcs
      (RecordCap.HasSourceBound.not_of_series_bound_none
        RecordCap.privSeries (by simp [hbound, hu₁, hu₂]))
      (RecordCap.recordMetricMode_privSeries_row w hunit)
  · refine Zip2ViewMetricMode.noSourceBoundLcs
      (RecordCap.HasSourceBound.not_of_series_bound_none
        RecordCap.privSeries (by simp [hbound, hu₁, hu₂]))
      (RecordCap.recordMetricMode_privSeries_row w hunit)
  · refine Zip2ViewMetricMode.noSourceBoundLcs
      (RecordCap.HasSourceBound.not_of_series_bound_none
        RecordCap.privSeries (by simp [hbound, hu₁, hu₂]))
      (RecordCap.recordMetricMode_privSeries_row w hunit)

def seriesDomainRuleSound :
    RuleSoundness seriesDomainImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    exact PrivSeries.ControlRel.domain_eq (ctx.control.lookup .here)
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def seriesAlignRuleSound :
    RuleSoundness seriesAlignImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    exact PrivSeries.ControlRel.align_eq (ctx.control.lookup .here)
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def seriesBoundRuleSound :
    RuleSoundness seriesBoundImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    exact PrivSeries.ControlRel.bound_eq (ctx.control.lookup .here)
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def seriesMaxRecordsRuleSound :
    RuleSoundness seriesMaxRecordsImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    exact PrivSeries.ControlRel.maxRecords_eq (ctx.control.lookup .here)
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by intros; trivial
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

def seriesSizeRuleSound :
    RuleSoundness seriesSizeImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hb := PrivSeries.ControlRel.boundOpt_eq (ctx.control.lookup .here)
    dsimp only [seriesSizeImpl, RuleImpl, PrivSeries.finiteBound]
    rw [hb]
    cases h : (env'.lookup .here).boundOpt <;>
      simp [   ResultControlRel]
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intro env env' w w' c c' ctx hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    dsimp only [seriesSizeImpl, RuleImpl, PrivSeries.finiteBound] at happly₁ happly₂
    cases hb : (env.lookup .here).boundOpt with
    | none =>
        simp [ requireBound, hb] at happly₁
    | some B =>
        simp [ requireBound, hb] at happly₁
        obtain ⟨hw, _hc⟩ := happly₁
        cases hw
        have hdist := PrivSeries.boundRel_lcs_dist_le_boundOpt
          (ctx.bound.boundRel .here)
        rw [hb] at hdist
        have hb' : (env'.lookup .here).boundOpt = some B := by
          have hbo := PrivSeries.ControlRel.boundOpt_eq
            (ctx.control.lookup .here)
          simpa [hb] using hbo.symm
        simp [ requireBound, hb'] at happly₂
        obtain ⟨hw', _hc'⟩ := happly₂
        cases hw'
        refine ⟨hout, ?_⟩
        show Metric.nat.dist (rawSeriesLength (env.lookup .here).value)
              (rawSeriesLength (env'.lookup .here).value) ≤ B
        unfold rawSeriesLength
        exact Nat.le_trans (length_dist_le_lcsDist _ _) hdist
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

theorem mapSeriesWithPubDefaultRawSeries_values
    (kIn kOut : ValueKind) (A : Type)
    (raw : A → List kIn.denote → List kOut.denote)
    (a : A)
    {d : ValueDomain} {sIn : ValueDomainSpec kIn} (s : RawSeries)
    (_h_dom : kIn.domainSpec d = some sIn)
    (_hcheck : ValueDomain.checkColumn d s.values) :
    (mapSeriesWithPubDefaultRawSeries kIn kOut A raw a s).values =
      kOut.mkColumn (raw a (kIn.payload s.values)) := rfl

theorem mapSeriesWithPubDefaultRawSeries_toRawValues
    (kIn kOut : ValueKind) (A : Type)
    (raw : A → List kIn.denote → List kOut.denote)
    (proj : A → kIn.denote → kOut.denote)
    (raw_eq_map : ∀ a xs, raw a xs = xs.map (proj a))
    (a : A)
    {d : ValueDomain} {sIn : ValueDomainSpec kIn} (s : RawSeries)
    (h_dom : kIn.domainSpec d = some sIn)
    (hcheck : ValueDomain.checkColumn d s.values) :
    (mapSeriesWithPubDefaultRawSeries kIn kOut A raw a s).toRawValues =
      s.toRawValues.map (ValueKind.liftProj kIn kOut (proj a)) := by
  rw [mapSeriesWithPubDefaultRawSeries, RawSeries.toRawValues_ofValuesWithIndex,
    ValueKind.toRawValues_mkColumn, raw_eq_map]
  simp only [RawSeries.toRawValues_eq]
  rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck,
    ValueKind.map_liftProj_mkValue]

def mapSeriesWithPubPrimSoundness
    (kIn kOut : ValueKind) (A : Type)
    (guard : A → Prop) [∀ a, Decidable (guard a)]
    (err : PrivJailError)
    (raw : A → List kIn.denote → List kOut.denote)
    (proj : A → kIn.denote → kOut.denote)
    (raw_eq_map : ∀ a xs, raw a xs = xs.map (proj a))
    (outDomain : (a : A) → guard a →
                 ValueDomainSpec kIn → ValueDomainSpec kOut)
    (hdom : ∀ (a : A) (h : guard a)
              (sIn : ValueDomainSpec kIn)
              (xs : List kIn.denote),
            (∀ x ∈ xs, sIn.check x) →
            ∀ y ∈ xs.map (proj a), (outDomain a h sIn).check y)
    -- Finite preservation: autoParam discharges non-float output
    -- kinds; float-producing rules supply a real proof.
    (hfin : ∀ (a : A), guard a → ∀ (x : kIn.denote),
        kIn.FiniteDenote x → kOut.FiniteDenote (proj a x) := by
      intro a _ x _; trivial)
    (rawSeries : A → RawSeries → RawSeries :=
      mapSeriesWithPubDefaultRawSeries kIn kOut A raw)
    (rawSeries_values :
        ∀ (a : A) {d : ValueDomain} {sIn : ValueDomainSpec kIn} (s : RawSeries),
          kIn.domainSpec d = some sIn →
          ValueDomain.checkColumn d s.values →
          (rawSeries a s).values = kOut.mkColumn (raw a (kIn.payload s.values)))
    (rawSeries_toRawValues :
        ∀ (a : A) {d : ValueDomain} {sIn : ValueDomainSpec kIn} (s : RawSeries),
          kIn.domainSpec d = some sIn →
          ValueDomain.checkColumn d s.values →
          (rawSeries a s).toRawValues =
            s.toRawValues.map (ValueKind.liftProj kIn kOut (proj a))) :
    RuleSoundness (mapSeriesWithPubPrimImpl kIn kOut A guard err raw outDomain rawSeries) where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨ha, hd, hb, hmax, hu⟩ := hctrl.lookup .here
    have hboundOpt := PrivSeries.ControlRel.boundOpt_eq (hctrl.lookup .here)
    have hpub : (env.lookup (.there .here) : A) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [mapSeriesWithPubPrimImpl, RuleImpl]
    cases h_dom : kIn.domainSpec (env.lookup .here).domain with
    | none =>
        have h_dom' : kIn.domainSpec (env'.lookup .here).domain = none := by
          rw [← hd]; exact h_dom
        simp [h_dom', ResultControlRel]
    | some sIn =>
        have h_dom' : kIn.domainSpec (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        by_cases hg : guard (env.lookup (.there .here) : A)
        · have hg' : guard (env'.lookup (.there .here) : A) := hpub ▸ hg
          simp [ h_dom',  hg', ResultControlRel, ControlRel,
            PrivSeries.ControlRel, ha,   hpub, hmax,  hboundOpt]
        · have hg' : ¬ guard (env'.lookup (.there .here) : A) := hpub ▸ hg
          simp [ h_dom',  hg', ResultControlRel, hpub]
  )
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine ⟨?_, ?_, ?_, ?_⟩
    · dsimp only [mapSeriesWithPubPrimImpl, RuleImpl] at h_apply
      cases h_dom : kIn.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply <;> cases h_apply
          exact normalizeMappedRawSeries_valid _ _ (envVal.metadata .here).shape
    · -- domain
      have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      dsimp only [mapSeriesWithPubPrimImpl, RuleImpl] at h_apply
      cases h_dom : kIn.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply
          · rename_i hguard
            simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            show ValueDomain.checkColumn _ _
            simp only [normalizeMappedRawSeries_values]
            rw [rawSeries_values (env.lookup (.there .here)) (env.lookup .here).value h_dom (hdomFn .here)]
            rw [ValueKind.checkColumn_directMkDomain_mkColumn, raw_eq_map]
            intro y hy
            exact hdom _ hguard _ _
              (ValueKind.check_payload_of_checkColumn h_dom _ (hdomFn .here)) y hy
          · simp at h_apply
    · -- size
      dsimp only [mapSeriesWithPubPrimImpl, RuleImpl] at h_apply
      cases h_dom : kIn.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply
          · rename_i hguard
            simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            have hsize : recordsCappedBy (env.lookup .here).maxRecords
                (env.lookup .here).value.toRawValues := (envVal.metadata .here).size
            have hcheck : ValueDomain.checkColumn (env.lookup .here).domain
                (env.lookup .here).value.values := (envVal.metadata .here).domain
            show recordsCappedBy (env.lookup .here).maxRecords _
            cases hmr : (env.lookup .here).maxRecords with
            | none => trivial
            | some N =>
                rw [hmr] at hsize
                simp only [recordsCappedBy] at hsize ⊢
                simp only [normalizeMappedRawSeries_toRawValues]
                rw [rawSeries_toRawValues (env.lookup (.there .here))
                  (env.lookup .here).value h_dom hcheck, List.length_map]
                exact hsize
          · simp at h_apply
    · -- finite
      have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      have hfinIn : RawSeriesValues.AllFinite (env.lookup .here).value.values :=
        (envVal.metadata .here).finite
      dsimp only [mapSeriesWithPubPrimImpl, RuleImpl] at h_apply
      cases h_dom : kIn.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply
          · rename_i hguard
            simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            show RawSeriesValues.AllFinite _
            simp only [normalizeMappedRawSeries_values]
            rw [rawSeries_values (env.lookup (.there .here)) (env.lookup .here).value h_dom (hdomFn .here)]
            rw [raw_eq_map]
            apply ValueKind.AllFinite_mkColumn
            intro y hy
            obtain ⟨x, hx, hyx⟩ := List.mem_map.mp hy
            subst hyx
            exact hfin _ hguard x (ValueKind.finiteDenote_payload hfinIn x hx)
          · simp at h_apply
  bound_sound := by
    intro env env' w w' c c' ctx hrun hrun' hout
    have hctrl := ctx.control
    have happly₁ := hrun
    have happly₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid'.metadata ref).domain
    obtain ⟨_ha, hd, _, _, _⟩ := hctrl.lookup .here
    have hpub : (env.lookup (.there .here) : A) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [mapSeriesWithPubPrimImpl, RuleImpl] at happly₁ happly₂
    cases h_dom : kIn.domainSpec (env.lookup .here).domain with
    | none => simp [h_dom] at happly₁
    | some sIn =>
        have h_dom' : kIn.domainSpec (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp only [h_dom] at happly₁
        simp only [h_dom'] at happly₂
        split at happly₁
        · rename_i hguard
          have hguard' : guard (env'.lookup (.there .here) : A) := by
            rw [← hpub]; exact hguard
          simp only [hguard', dite_true] at happly₂
          simp only [Prod.mk.injEq] at happly₁ happly₂
          obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
          cases hw; cases hw'
          have hdist := PrivSeries.boundRel_lcs_dist_le_boundOpt
            (ctx.bound.boundRel .here)
          refine ⟨PrivSeries.ControlRel.bound_eq hout, ?_⟩
          cases hb : (env.lookup .here).boundOpt with
          | none => simp only
          | some n =>
              rw [hb] at hdist
              simp only
              simp only [normalizeMappedRawSeries_toRawValues]
              rw [rawSeries_toRawValues (env.lookup (.there .here))
                    (env.lookup .here).value h_dom (hdomFn .here),
                  rawSeries_toRawValues (env'.lookup (.there .here))
                    (env'.lookup .here).value h_dom' (hdomFn' .here),
                  ← hpub]
              exact (lcsDist_map_le _ _ _).trans hdist
        · simp at happly₁
  align_sound := (by
    intro env env' w w' c c' ctx hrun hrun' _hout hmono
    have hctrl := ctx.control
    have h₁ := hrun
    have h₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid'.metadata ref).domain
    obtain ⟨_ha, hd, _hb, _, _⟩ := hctrl.lookup .here
    have hpub : (env.lookup (.there .here) : A) =
        env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [mapSeriesWithPubPrimImpl, RuleImpl] at h₁ h₂
    cases h_dom : kIn.domainSpec (env.lookup .here).domain with
    | none => simp [h_dom] at h₁
    | some sIn =>
        have h_dom' : kIn.domainSpec (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp only [h_dom] at h₁
        simp only [h_dom'] at h₂
        split at h₁
        · rename_i hguard
          have hguard' : guard (env'.lookup (.there .here) : A) := by
            rw [← hpub]; exact hguard
          simp only [hguard', dite_true] at h₂
          simp only [Prod.mk.injEq] at h₁ h₂
          obtain ⟨hw, hc1⟩ := h₁
          obtain ⟨hw', hc2⟩ := h₂
          cases hw; cases hc1; cases hw'; cases hc2
          have h_records :
              (rawSeries (env.lookup (.there .here)) (env.lookup .here).value).toRawValues =
              (env.lookup .here).value.toRawValues.map
                (ValueKind.liftProj kIn kOut (proj (env.lookup (.there .here)))) :=
            rawSeries_toRawValues (env.lookup (.there .here)) (env.lookup .here).value
              h_dom (hdomFn .here)
          have h_records' :
              (rawSeries (env'.lookup (.there .here)) (env'.lookup .here).value).toRawValues =
              (env'.lookup .here).value.toRawValues.map
                (ValueKind.liftProj kIn kOut (proj (env.lookup (.there .here)))) := by
            rw [rawSeries_toRawValues (env'.lookup (.there .here)) (env'.lookup .here).value
              h_dom' (hdomFn' .here)]
            rw [← hpub]
          exact alignViewSidecarSeries ctx.sourceAlign .here .privSeries
            (ValueKind.liftProj kIn kOut (proj (env.lookup (.there .here))))
            rfl rfl
            (by simpa only [normalizeMappedRawSeries_toRawValues] using h_records)
            (by simpa only [normalizeMappedRawSeries_toRawValues] using h_records') hmono
            (series_lcsMap_or_noSourceBound (env.lookup .here) _ rfl rfl)
        · simp at h₁)

private theorem mapSeriesWithPub2_records_eq
    {kIn kOut : ValueKind} {A B : Type}
    {raw : A → B → List kIn.denote → List kOut.denote}
    {proj : A → B → kIn.denote → kOut.denote}
    (raw_eq_map : ∀ a b xs, raw a b xs = xs.map (proj a b))
    {v : PrivSeries} {a : A} {b : B} {sIn : ValueDomainSpec kIn}
    (h_dom : kIn.domainSpec v.domain = some sIn)
    (h_valid : ValueDomain.checkColumn v.domain v.value.values) :
    (kOut.mkColumn (raw a b (kIn.payload v.value.values))).toRawValues =
      v.value.toRawValues.map (ValueKind.liftProj kIn kOut (proj a b)) := by
  rw [ValueKind.toRawValues_mkColumn, raw_eq_map]
  simp only [RawSeries.toRawValues_eq]
  rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom _ h_valid]
  rw [ValueKind.map_liftProj_mkValue]

private theorem mapSeriesWithPub2_records_eq_of_pub_eq
    {kIn kOut : ValueKind} {A B : Type}
    {raw : A → B → List kIn.denote → List kOut.denote}
    {proj : A → B → kIn.denote → kOut.denote}
    (raw_eq_map : ∀ a b xs, raw a b xs = xs.map (proj a b))
    {v : PrivSeries} {a a' : A} {b b' : B} {sIn : ValueDomainSpec kIn}
    (hpubA : a = a') (hpubB : b = b')
    (h_dom : kIn.domainSpec v.domain = some sIn)
    (h_valid : ValueDomain.checkColumn v.domain v.value.values) :
    (kOut.mkColumn (raw a' b' (kIn.payload v.value.values))).toRawValues =
      v.value.toRawValues.map (ValueKind.liftProj kIn kOut (proj a b)) := by
  rw [hpubA, hpubB]
  exact mapSeriesWithPub2_records_eq raw_eq_map h_dom h_valid

private def alignSeriesMapWithPub2
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    (coreInv : SourceAlignInv env env' c)
    (refIn : Ref Γ .privSeries)
    {kIn kOut : ValueKind} {A B : Type}
    {proj : A → B → kIn.denote → kOut.denote}
    {rawSeries : A → B → RawSeries → RawSeries}
    (rawSeries_toRawValues :
        ∀ (a : A) (b : B) {d : ValueDomain}
          {sIn : ValueDomainSpec kIn} (s : RawSeries),
          kIn.domainSpec d = some sIn →
          ValueDomain.checkColumn d s.values →
          (rawSeries a b s).toRawValues =
            s.toRawValues.map (ValueKind.liftProj kIn kOut (proj a b)))
    {a a' : A} {b b' : B}
    (hpubA : a = a') (hpubB : b = b')
    {sIn : ValueDomainSpec kIn}
    (h_dom : kIn.domainSpec (env.lookup refIn).domain = some sIn)
    (h_dom' : kIn.domainSpec (env'.lookup refIn).domain = some sIn)
    (h_valid : ValueDomain.checkColumn (env.lookup refIn).domain
      (env.lookup refIn).value.values)
    (h_valid' : ValueDomain.checkColumn (env'.lookup refIn).domain
      (env'.lookup refIn).value.values)
    {w w' : PrivSeries}
    (h_align : w.align = (env.lookup refIn).align)
    (h_align' : w'.align = (env'.lookup refIn).align)
    (h_records_out :
      (RecordCap.privSeries).impl.records w =
        (rawSeries a b (env.lookup refIn).value).toRawValues)
    (h_records_out' :
      (RecordCap.privSeries).impl.records w' =
        (rawSeries a' b' (env'.lookup refIn).value).toRawValues)
    (hmono : c ≤ c')
    (mode : ViewMetricMode RecordCap.privSeries (env.lookup refIn)
      RecordCap.privSeries (ValueKind.liftProj kIn kOut (proj a b)) w) :
    AlignmentEvidence env env' c c' .privSeries w w' :=
  alignViewSidecarSeries coreInv refIn .privSeries
    (ValueKind.liftProj kIn kOut (proj a b))
    h_align h_align'
    (h_records_out.trans (rawSeries_toRawValues a b (env.lookup refIn).value
      h_dom h_valid))
    (h_records_out'.trans (by
      rw [rawSeries_toRawValues a' b' (env'.lookup refIn).value h_dom' h_valid']
      rw [← hpubA, ← hpubB]))
    hmono mode

theorem mapSeriesWithPub2DefaultRawSeries_values
    (kIn kOut : ValueKind) (A B : Type)
    (raw : A → B → List kIn.denote → List kOut.denote)
    (a : A) (b : B)
    {d : ValueDomain} {sIn : ValueDomainSpec kIn} (s : RawSeries)
    (_h_dom : kIn.domainSpec d = some sIn)
    (_hcheck : ValueDomain.checkColumn d s.values) :
    (mapSeriesWithPub2DefaultRawSeries kIn kOut A B raw a b s).values =
      kOut.mkColumn (raw a b (kIn.payload s.values)) := rfl

theorem mapSeriesWithPub2DefaultRawSeries_toRawValues
    (kIn kOut : ValueKind) (A B : Type)
    (raw : A → B → List kIn.denote → List kOut.denote)
    (proj : A → B → kIn.denote → kOut.denote)
    (raw_eq_map : ∀ a b xs, raw a b xs = xs.map (proj a b))
    (a : A) (b : B)
    {d : ValueDomain} {sIn : ValueDomainSpec kIn} (s : RawSeries)
    (h_dom : kIn.domainSpec d = some sIn)
    (hcheck : ValueDomain.checkColumn d s.values) :
    (mapSeriesWithPub2DefaultRawSeries kIn kOut A B raw a b s).toRawValues =
      s.toRawValues.map (ValueKind.liftProj kIn kOut (proj a b)) := by
  rw [mapSeriesWithPub2DefaultRawSeries, RawSeries.toRawValues_ofValuesWithIndex,
    ValueKind.toRawValues_mkColumn, raw_eq_map]
  simp only [RawSeries.toRawValues_eq]
  rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck,
    ValueKind.map_liftProj_mkValue]

/-- 2-public-arg variant of `mapSeriesWithPubPrimSoundness`. Used by
    `clipInt64SeriesRule` (lo, hi), `betweenInt64SeriesRule`, etc. -/
def mapSeriesWithPub2PrimSoundness
    (kIn kOut : ValueKind) (A B : Type)
    (guard : A → B → Prop) [∀ a b, Decidable (guard a b)]
    (err : PrivJailError)
    (raw : A → B → List kIn.denote → List kOut.denote)
    (proj : A → B → kIn.denote → kOut.denote)
    (raw_eq_map : ∀ a b xs, raw a b xs = xs.map (proj a b))
    (outDomain : (a : A) → (b : B) → guard a b →
                 ValueDomainSpec kIn → ValueDomainSpec kOut)
    (hdom : ∀ (a : A) (b : B) (h : guard a b)
              (sIn : ValueDomainSpec kIn)
              (xs : List kIn.denote),
            (∀ x ∈ xs, sIn.check x) →
            (∀ x ∈ xs, kIn.FiniteDenote x) →
            ∀ y ∈ xs.map (proj a b), (outDomain a b h sIn).check y)
    (hfin : ∀ (a : A) (b : B), guard a b → ∀ (x : kIn.denote),
        kIn.FiniteDenote x → kOut.FiniteDenote (proj a b x) := by
      intro a b _ x _; trivial)
    (rawSeries : A → B → RawSeries → RawSeries :=
      mapSeriesWithPub2DefaultRawSeries kIn kOut A B raw)
    (rawSeries_values :
        ∀ (a : A) (b : B) {d : ValueDomain}
          {sIn : ValueDomainSpec kIn} (s : RawSeries),
          kIn.domainSpec d = some sIn →
          ValueDomain.checkColumn d s.values →
          (rawSeries a b s).values =
            kOut.mkColumn (raw a b (kIn.payload s.values)))
    (rawSeries_toRawValues :
        ∀ (a : A) (b : B) {d : ValueDomain}
          {sIn : ValueDomainSpec kIn} (s : RawSeries),
          kIn.domainSpec d = some sIn →
          ValueDomain.checkColumn d s.values →
          (rawSeries a b s).toRawValues =
            s.toRawValues.map (ValueKind.liftProj kIn kOut (proj a b))) :
    RuleSoundness (mapSeriesWithPub2PrimImpl kIn kOut A B guard err raw outDomain rawSeries) where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨ha, hd, hb, hmax, hu⟩ := hctrl.lookup .here
    have hboundOpt := PrivSeries.ControlRel.boundOpt_eq (hctrl.lookup .here)
    have hpubA : (env.lookup (.there .here) : A) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    have hpubB : (env.lookup (.there (.there .here)) : B) =
        env'.lookup (.there (.there .here)) := hctrl.lookup (.there (.there .here))
    dsimp only [mapSeriesWithPub2PrimImpl, RuleImpl]
    cases h_dom : kIn.domainSpec (env.lookup .here).domain with
    | none =>
        have h_dom' : kIn.domainSpec (env'.lookup .here).domain = none := by
          rw [← hd]; exact h_dom
        simp [h_dom', ResultControlRel]
    | some sIn =>
        have h_dom' : kIn.domainSpec (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        by_cases hg : guard (env.lookup (.there .here) : A)
            (env.lookup (.there (.there .here)) : B)
        · have hg' : guard (env'.lookup (.there .here) : A)
              (env'.lookup (.there (.there .here)) : B) := hpubA ▸ hpubB ▸ hg
          simp [ h_dom',  hg', ResultControlRel, ControlRel, PrivSeries.ControlRel,
                ha,   hpubA, hpubB, hmax,  hboundOpt]
        · have hg' : ¬ guard (env'.lookup (.there .here) : A)
              (env'.lookup (.there (.there .here)) : B) := hpubA ▸ hpubB ▸ hg
          simp [ h_dom',  hg', ResultControlRel, hpubA, hpubB]
  )
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine ⟨?_, ?_, ?_, ?_⟩
    · dsimp only [mapSeriesWithPub2PrimImpl, RuleImpl] at h_apply
      cases h_dom : kIn.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply <;> cases h_apply
          exact normalizeMappedRawSeries_valid _ _ (envVal.metadata .here).shape
    · -- domain
      have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      have hfinIn : RawSeriesValues.AllFinite (env.lookup .here).value.values :=
        (envVal.metadata .here).finite
      dsimp only [mapSeriesWithPub2PrimImpl, RuleImpl] at h_apply
      cases h_dom : kIn.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply
          · rename_i hguard
            simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            show ValueDomain.checkColumn _ _
            simp only [normalizeMappedRawSeries_values]
            rw [rawSeries_values (env.lookup (.there .here))
              (env.lookup (.there (.there .here))) (env.lookup .here).value
              h_dom (hdomFn .here)]
            rw [ValueKind.checkColumn_directMkDomain_mkColumn, raw_eq_map]
            intro y hy
            exact hdom _ _ hguard _ _
              (ValueKind.check_payload_of_checkColumn h_dom _ (hdomFn .here))
              (ValueKind.finiteDenote_payload hfinIn) y hy
          · simp at h_apply
    · -- size
      dsimp only [mapSeriesWithPub2PrimImpl, RuleImpl] at h_apply
      cases h_dom : kIn.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply
          · rename_i hguard
            simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            have hsize : recordsCappedBy (env.lookup .here).maxRecords
                (env.lookup .here).value.toRawValues := (envVal.metadata .here).size
            have hcheck : ValueDomain.checkColumn (env.lookup .here).domain
                (env.lookup .here).value.values := (envVal.metadata .here).domain
            show recordsCappedBy (env.lookup .here).maxRecords _
            cases hmr : (env.lookup .here).maxRecords with
            | none => trivial
            | some N =>
                rw [hmr] at hsize
                simp only [recordsCappedBy] at hsize ⊢
                simp only [normalizeMappedRawSeries_toRawValues]
                rw [rawSeries_toRawValues (env.lookup (.there .here))
                  (env.lookup (.there (.there .here))) (env.lookup .here).value
                  h_dom hcheck, List.length_map]
                exact hsize
          · simp at h_apply
    · -- finite
      have hfinIn : RawSeriesValues.AllFinite (env.lookup .here).value.values :=
        (envVal.metadata .here).finite
      dsimp only [mapSeriesWithPub2PrimImpl, RuleImpl] at h_apply
      cases h_dom : kIn.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply
          · rename_i hguard
            simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            show RawSeriesValues.AllFinite _
            simp only [normalizeMappedRawSeries_values]
            rw [rawSeries_values (env.lookup (.there .here))
              (env.lookup (.there (.there .here))) (env.lookup .here).value
              h_dom (envVal.metadata .here).domain]
            rw [raw_eq_map]
            apply ValueKind.AllFinite_mkColumn
            intro y hy
            obtain ⟨x, hx, hyx⟩ := List.mem_map.mp hy
            subst hyx
            exact hfin _ _ hguard x (ValueKind.finiteDenote_payload hfinIn x hx)
          · simp at h_apply
  bound_sound := by
    intro env env' w w' c c' ctx hrun hrun' hout
    have hctrl := ctx.control
    have happly₁ := hrun
    have happly₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid'.metadata ref).domain
    obtain ⟨_ha, hd, _, _, _⟩ := hctrl.lookup .here
    have hpubA : (env.lookup (.there .here) : A) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    have hpubB : (env.lookup (.there (.there .here)) : B) =
        env'.lookup (.there (.there .here)) := hctrl.lookup (.there (.there .here))
    dsimp only [mapSeriesWithPub2PrimImpl, RuleImpl] at happly₁ happly₂
    cases h_dom : kIn.domainSpec (env.lookup .here).domain with
    | none => simp [h_dom] at happly₁
    | some sIn =>
        have h_dom' : kIn.domainSpec (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp only [h_dom] at happly₁
        simp only [h_dom'] at happly₂
        split at happly₁
        · rename_i hguard
          have hguard' : guard (env'.lookup (.there .here) : A)
              (env'.lookup (.there (.there .here)) : B) := by
            rw [← hpubA, ← hpubB]; exact hguard
          simp only [hguard', dite_true] at happly₂
          simp only [Prod.mk.injEq] at happly₁ happly₂
          obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
          cases hw; cases hw'
          have hdist := PrivSeries.boundRel_lcs_dist_le_boundOpt
            (ctx.bound.boundRel .here)
          refine ⟨PrivSeries.ControlRel.bound_eq hout, ?_⟩
          cases hb : (env.lookup .here).boundOpt with
          | none => simp only
          | some n =>
              rw [hb] at hdist
              simp only
              simp only [normalizeMappedRawSeries_toRawValues]
              show Metric.lcs.dist
                  (rawSeries (env.lookup (.there .here))
                    (env.lookup (.there (.there .here))) (env.lookup .here).value).toRawValues
                  (rawSeries (env'.lookup (.there .here))
                    (env'.lookup (.there (.there .here))) (env'.lookup .here).value).toRawValues
                  ≤ n
              rw [rawSeries_toRawValues (env.lookup (.there .here))
                    (env.lookup (.there (.there .here))) (env.lookup .here).value
                    h_dom (hdomFn .here),
                  rawSeries_toRawValues (env'.lookup (.there .here))
                    (env'.lookup (.there (.there .here))) (env'.lookup .here).value
                    h_dom' (hdomFn' .here),
                  ← hpubA, ← hpubB]
              exact (lcsDist_map_le _ _ _).trans hdist
        · simp at happly₁
  align_sound := (by
    intro env env' w w' c c' ctx hrun hrun' _hout hmono
    have hctrl := ctx.control
    have h₁ := hrun
    have h₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid'.metadata ref).domain
    obtain ⟨_ha, hd, _hb, _, _⟩ := hctrl.lookup .here
    have hpubA : (env.lookup (.there .here) : A) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    have hpubB : (env.lookup (.there (.there .here)) : B) =
        env'.lookup (.there (.there .here)) := hctrl.lookup (.there (.there .here))
    dsimp only [mapSeriesWithPub2PrimImpl, RuleImpl] at h₁ h₂
    cases h_dom : kIn.domainSpec (env.lookup .here).domain with
    | none => simp [h_dom] at h₁
    | some sIn =>
        have h_dom' : kIn.domainSpec (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp only [h_dom] at h₁
        simp only [h_dom'] at h₂
        split at h₁
        · rename_i hguard
          have hguard' : guard (env'.lookup (.there .here) : A)
              (env'.lookup (.there (.there .here)) : B) := by
            rw [← hpubA, ← hpubB]; exact hguard
          simp only [hguard', dite_true] at h₂
          simp only [Prod.mk.injEq] at h₁ h₂
          obtain ⟨hw, hc1⟩ := h₁; obtain ⟨hw', hc2⟩ := h₂
          cases hw; cases hc1; cases hw'; cases hc2
          exact alignSeriesMapWithPub2 ctx.sourceAlign .here rawSeries_toRawValues
            hpubA hpubB h_dom h_dom' (hdomFn .here) (hdomFn' .here)
            rfl rfl
            (normalizeMappedRawSeries_toRawValues _ _)
            (normalizeMappedRawSeries_toRawValues _ _) hmono
            (series_lcsMap_or_noSourceBound (env.lookup .here) _ rfl rfl)
        · simp at h₁)

private def alignSeriesMapWithPub3
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    (coreInv : SourceAlignInv env env' c)
    (refIn : Ref Γ .privSeries)
    {kIn kOut : ValueKind} {A B C : Type}
    {proj : A → B → C → kIn.denote → kOut.denote}
    {rawSeries : A → B → C → RawSeries → RawSeries}
    (rawSeries_toRawValues :
        ∀ (a : A) (b : B) (cc : C) {d : ValueDomain}
          {sIn : ValueDomainSpec kIn} (s : RawSeries),
          kIn.domainSpec d = some sIn →
          ValueDomain.checkColumn d s.values →
          (rawSeries a b cc s).toRawValues =
            s.toRawValues.map (ValueKind.liftProj kIn kOut (proj a b cc)))
    {a a' : A} {b b' : B} {cc cc' : C}
    (hpubA : a = a') (hpubB : b = b') (hpubC : cc = cc')
    {sIn : ValueDomainSpec kIn}
    (h_dom : kIn.domainSpec (env.lookup refIn).domain = some sIn)
    (h_dom' : kIn.domainSpec (env'.lookup refIn).domain = some sIn)
    (h_valid : ValueDomain.checkColumn (env.lookup refIn).domain
      (env.lookup refIn).value.values)
    (h_valid' : ValueDomain.checkColumn (env'.lookup refIn).domain
      (env'.lookup refIn).value.values)
    {w w' : PrivSeries}
    (h_align : w.align = (env.lookup refIn).align)
    (h_align' : w'.align = (env'.lookup refIn).align)
    (h_records_out :
      (RecordCap.privSeries).impl.records w =
        (rawSeries a b cc (env.lookup refIn).value).toRawValues)
    (h_records_out' :
      (RecordCap.privSeries).impl.records w' =
        (rawSeries a' b' cc' (env'.lookup refIn).value).toRawValues)
    (hmono : c ≤ c')
    (mode : ViewMetricMode RecordCap.privSeries (env.lookup refIn)
      RecordCap.privSeries (ValueKind.liftProj kIn kOut (proj a b cc)) w) :
    AlignmentEvidence env env' c c' .privSeries w w' :=
  alignViewSidecarSeries coreInv refIn .privSeries
    (ValueKind.liftProj kIn kOut (proj a b cc))
    h_align h_align'
    (h_records_out.trans (rawSeries_toRawValues a b cc (env.lookup refIn).value
      h_dom h_valid))
    (h_records_out'.trans (by
      rw [rawSeries_toRawValues a' b' cc' (env'.lookup refIn).value h_dom' h_valid']
      rw [← hpubA, ← hpubB, ← hpubC]))
    hmono mode

theorem mapSeriesWithPub3DefaultRawSeries_values
    (kIn kOut : ValueKind) (A B C : Type)
    (raw : A → B → C → List kIn.denote → List kOut.denote)
    (a : A) (b : B) (cc : C)
    {d : ValueDomain} {sIn : ValueDomainSpec kIn} (s : RawSeries)
    (_h_dom : kIn.domainSpec d = some sIn)
    (_hcheck : ValueDomain.checkColumn d s.values) :
    (mapSeriesWithPub3DefaultRawSeries kIn kOut A B C raw a b cc s).values =
      kOut.mkColumn (raw a b cc (kIn.payload s.values)) := rfl

theorem mapSeriesWithPub3DefaultRawSeries_toRawValues
    (kIn kOut : ValueKind) (A B C : Type)
    (raw : A → B → C → List kIn.denote → List kOut.denote)
    (proj : A → B → C → kIn.denote → kOut.denote)
    (raw_eq_map : ∀ a b cc xs, raw a b cc xs = xs.map (proj a b cc))
    (a : A) (b : B) (cc : C)
    {d : ValueDomain} {sIn : ValueDomainSpec kIn} (s : RawSeries)
    (h_dom : kIn.domainSpec d = some sIn)
    (hcheck : ValueDomain.checkColumn d s.values) :
    (mapSeriesWithPub3DefaultRawSeries kIn kOut A B C raw a b cc s).toRawValues =
      s.toRawValues.map (ValueKind.liftProj kIn kOut (proj a b cc)) := by
  rw [mapSeriesWithPub3DefaultRawSeries, RawSeries.toRawValues_ofValuesWithIndex,
    ValueKind.toRawValues_mkColumn, raw_eq_map]
  simp only [RawSeries.toRawValues_eq]
  rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck,
    ValueKind.map_liftProj_mkValue]

/-- Three-public-argument variant of `mapSeriesWithPubPrimSoundness`. -/
def mapSeriesWithPub3PrimSoundness
    (kIn kOut : ValueKind) (A B C : Type)
    (guard : A → B → C → Prop) [∀ a b c, Decidable (guard a b c)]
    (err : PrivJailError)
    (raw : A → B → C → List kIn.denote → List kOut.denote)
    (proj : A → B → C → kIn.denote → kOut.denote)
    (raw_eq_map : ∀ a b c xs, raw a b c xs = xs.map (proj a b c))
    (outDomain : (a : A) → (b : B) → (c : C) → guard a b c →
                 ValueDomainSpec kIn → ValueDomainSpec kOut)
    (hdom : ∀ (a : A) (b : B) (c : C) (h : guard a b c)
              (sIn : ValueDomainSpec kIn)
              (xs : List kIn.denote),
            (∀ x ∈ xs, sIn.check x) →
            ∀ y ∈ xs.map (proj a b c), (outDomain a b c h sIn).check y)
    (hfin : ∀ (a : A) (b : B) (c : C), guard a b c → ∀ (x : kIn.denote),
        kIn.FiniteDenote x → kOut.FiniteDenote (proj a b c x) := by
      intro a b c _ x _; trivial)
    (rawSeries : A → B → C → RawSeries → RawSeries :=
      mapSeriesWithPub3DefaultRawSeries kIn kOut A B C raw)
    (rawSeries_values :
        ∀ (a : A) (b : B) (cc : C) {d : ValueDomain}
          {sIn : ValueDomainSpec kIn} (s : RawSeries),
          kIn.domainSpec d = some sIn →
          ValueDomain.checkColumn d s.values →
          (rawSeries a b cc s).values =
            kOut.mkColumn (raw a b cc (kIn.payload s.values)))
    (rawSeries_toRawValues :
        ∀ (a : A) (b : B) (cc : C) {d : ValueDomain}
          {sIn : ValueDomainSpec kIn} (s : RawSeries),
          kIn.domainSpec d = some sIn →
          ValueDomain.checkColumn d s.values →
          (rawSeries a b cc s).toRawValues =
            s.toRawValues.map (ValueKind.liftProj kIn kOut (proj a b cc))) :
    RuleSoundness (mapSeriesWithPub3PrimImpl kIn kOut A B C guard err raw outDomain rawSeries) where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨ha, hd, hb, hmax, hu⟩ := hctrl.lookup .here
    have hboundOpt := PrivSeries.ControlRel.boundOpt_eq (hctrl.lookup .here)
    have hpubA : (env.lookup (.there .here) : A) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    have hpubB : (env.lookup (.there (.there .here)) : B) =
        env'.lookup (.there (.there .here)) := hctrl.lookup (.there (.there .here))
    have hpubC : (env.lookup (.there (.there (.there .here))) : C) =
        env'.lookup (.there (.there (.there .here))) :=
      hctrl.lookup (.there (.there (.there .here)))
    dsimp only [mapSeriesWithPub3PrimImpl, RuleImpl]
    cases h_dom : kIn.domainSpec (env.lookup .here).domain with
    | none =>
        have h_dom' : kIn.domainSpec (env'.lookup .here).domain = none := by
          rw [← hd]; exact h_dom
        simp [h_dom', ResultControlRel]
    | some sIn =>
        have h_dom' : kIn.domainSpec (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        by_cases hg : guard (env.lookup (.there .here) : A)
            (env.lookup (.there (.there .here)) : B)
            (env.lookup (.there (.there (.there .here))) : C)
        · have hg' : guard (env'.lookup (.there .here) : A)
              (env'.lookup (.there (.there .here)) : B)
              (env'.lookup (.there (.there (.there .here))) : C) :=
            hpubA ▸ hpubB ▸ hpubC ▸ hg
          simp [h_dom', hg', ResultControlRel, ControlRel, PrivSeries.ControlRel,
                ha,  hpubA, hpubB, hpubC, hmax,  hboundOpt]
        · have hg' : ¬ guard (env'.lookup (.there .here) : A)
              (env'.lookup (.there (.there .here)) : B)
              (env'.lookup (.there (.there (.there .here))) : C) :=
            hpubA ▸ hpubB ▸ hpubC ▸ hg
          simp [h_dom', hg', ResultControlRel, hpubA, hpubB, hpubC]
  )
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine ⟨?_, ?_, ?_, ?_⟩
    · dsimp only [mapSeriesWithPub3PrimImpl, RuleImpl] at h_apply
      cases h_dom : kIn.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply <;> cases h_apply
          exact normalizeMappedRawSeries_valid _ _ (envVal.metadata .here).shape
    · -- domain
      have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      dsimp only [mapSeriesWithPub3PrimImpl, RuleImpl] at h_apply
      cases h_dom : kIn.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply
          · rename_i hguard
            simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            show ValueDomain.checkColumn _ _
            simp only [normalizeMappedRawSeries_values]
            rw [rawSeries_values (env.lookup (.there .here))
              (env.lookup (.there (.there .here)))
              (env.lookup (.there (.there (.there .here)))) (env.lookup .here).value
              h_dom (hdomFn .here)]
            rw [ValueKind.checkColumn_directMkDomain_mkColumn, raw_eq_map]
            intro y hy
            exact hdom _ _ _ hguard _ _
              (ValueKind.check_payload_of_checkColumn h_dom _ (hdomFn .here)) y hy
          · simp at h_apply
    · -- size
      dsimp only [mapSeriesWithPub3PrimImpl, RuleImpl] at h_apply
      cases h_dom : kIn.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply
          · rename_i hguard
            simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            have hsize : recordsCappedBy (env.lookup .here).maxRecords
                (env.lookup .here).value.toRawValues := (envVal.metadata .here).size
            have hcheck : ValueDomain.checkColumn (env.lookup .here).domain
                (env.lookup .here).value.values := (envVal.metadata .here).domain
            show recordsCappedBy (env.lookup .here).maxRecords _
            cases hmr : (env.lookup .here).maxRecords with
            | none => trivial
            | some N =>
                rw [hmr] at hsize
                simp only [recordsCappedBy] at hsize ⊢
                simp only [normalizeMappedRawSeries_toRawValues]
                rw [rawSeries_toRawValues (env.lookup (.there .here))
                  (env.lookup (.there (.there .here)))
                  (env.lookup (.there (.there (.there .here)))) (env.lookup .here).value
                  h_dom hcheck, List.length_map]
                exact hsize
          · simp at h_apply
    · -- finite
      have hfinIn : RawSeriesValues.AllFinite (env.lookup .here).value.values :=
        (envVal.metadata .here).finite
      dsimp only [mapSeriesWithPub3PrimImpl, RuleImpl] at h_apply
      cases h_dom : kIn.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply
          · rename_i hguard
            simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply; subst hw
            show RawSeriesValues.AllFinite _
            simp only [normalizeMappedRawSeries_values]
            rw [rawSeries_values (env.lookup (.there .here))
              (env.lookup (.there (.there .here)))
              (env.lookup (.there (.there (.there .here)))) (env.lookup .here).value
              h_dom (envVal.metadata .here).domain]
            rw [raw_eq_map]
            apply ValueKind.AllFinite_mkColumn
            intro y hy
            obtain ⟨x, hx, hyx⟩ := List.mem_map.mp hy
            subst hyx
            exact hfin _ _ _ hguard x (ValueKind.finiteDenote_payload hfinIn x hx)
          · simp at h_apply
  bound_sound := by
    intro env env' w w' c c' ctx hrun hrun' hout
    have hctrl := ctx.control
    have happly₁ := hrun
    have happly₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid'.metadata ref).domain
    obtain ⟨_ha, hd, _, _, _⟩ := hctrl.lookup .here
    have hpubA : (env.lookup (.there .here) : A) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    have hpubB : (env.lookup (.there (.there .here)) : B) =
        env'.lookup (.there (.there .here)) := hctrl.lookup (.there (.there .here))
    have hpubC : (env.lookup (.there (.there (.there .here))) : C) =
        env'.lookup (.there (.there (.there .here))) :=
      hctrl.lookup (.there (.there (.there .here)))
    dsimp only [mapSeriesWithPub3PrimImpl, RuleImpl] at happly₁ happly₂
    cases h_dom : kIn.domainSpec (env.lookup .here).domain with
    | none => simp [h_dom] at happly₁
    | some sIn =>
        have h_dom' : kIn.domainSpec (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp only [h_dom] at happly₁
        simp only [h_dom'] at happly₂
        split at happly₁
        · rename_i hguard
          have hguard' : guard (env'.lookup (.there .here) : A)
              (env'.lookup (.there (.there .here)) : B)
              (env'.lookup (.there (.there (.there .here))) : C) := by
            rw [← hpubA, ← hpubB, ← hpubC]; exact hguard
          simp only [hguard', dite_true] at happly₂
          simp only [Prod.mk.injEq] at happly₁ happly₂
          obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
          cases hw; cases hw'
          have hdist := PrivSeries.boundRel_lcs_dist_le_boundOpt
            (ctx.bound.boundRel .here)
          refine ⟨PrivSeries.ControlRel.bound_eq hout, ?_⟩
          cases hb : (env.lookup .here).boundOpt with
          | none => simp only
          | some n =>
              rw [hb] at hdist
              simp only
              simp only [normalizeMappedRawSeries_toRawValues]
              show Metric.lcs.dist
                  (rawSeries (env.lookup (.there .here))
                    (env.lookup (.there (.there .here)))
                    (env.lookup (.there (.there (.there .here)))) (env.lookup .here).value).toRawValues
                  (rawSeries (env'.lookup (.there .here))
                    (env'.lookup (.there (.there .here)))
                    (env'.lookup (.there (.there (.there .here)))) (env'.lookup .here).value).toRawValues
                  ≤ n
              rw [rawSeries_toRawValues (env.lookup (.there .here))
                    (env.lookup (.there (.there .here)))
                    (env.lookup (.there (.there (.there .here)))) (env.lookup .here).value
                    h_dom (hdomFn .here),
                  rawSeries_toRawValues (env'.lookup (.there .here))
                    (env'.lookup (.there (.there .here)))
                    (env'.lookup (.there (.there (.there .here)))) (env'.lookup .here).value
                    h_dom' (hdomFn' .here),
                  ← hpubA, ← hpubB, ← hpubC]
              exact (lcsDist_map_le _ _ _).trans hdist
        · simp at happly₁
  align_sound := (by
    intro env env' w w' c c' ctx hrun hrun' _hout hmono
    have hctrl := ctx.control
    have h₁ := hrun
    have h₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid'.metadata ref).domain
    obtain ⟨_ha, hd, _hb, _, _⟩ := hctrl.lookup .here
    have hpubA : (env.lookup (.there .here) : A) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    have hpubB : (env.lookup (.there (.there .here)) : B) =
        env'.lookup (.there (.there .here)) := hctrl.lookup (.there (.there .here))
    have hpubC : (env.lookup (.there (.there (.there .here))) : C) =
        env'.lookup (.there (.there (.there .here))) :=
      hctrl.lookup (.there (.there (.there .here)))
    dsimp only [mapSeriesWithPub3PrimImpl, RuleImpl] at h₁ h₂
    cases h_dom : kIn.domainSpec (env.lookup .here).domain with
    | none => simp [h_dom] at h₁
    | some sIn =>
        have h_dom' : kIn.domainSpec (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp only [h_dom] at h₁
        simp only [h_dom'] at h₂
        split at h₁
        · rename_i hguard
          have hguard' : guard (env'.lookup (.there .here) : A)
              (env'.lookup (.there (.there .here)) : B)
              (env'.lookup (.there (.there (.there .here))) : C) := by
            rw [← hpubA, ← hpubB, ← hpubC]; exact hguard
          simp only [hguard', dite_true] at h₂
          simp only [Prod.mk.injEq] at h₁ h₂
          obtain ⟨hw, hc1⟩ := h₁; obtain ⟨hw', hc2⟩ := h₂
          cases hw; cases hc1; cases hw'; cases hc2
          exact alignSeriesMapWithPub3 ctx.sourceAlign .here rawSeries_toRawValues
            hpubA hpubB hpubC h_dom h_dom' (hdomFn .here) (hdomFn' .here)
            rfl rfl
            (normalizeMappedRawSeries_toRawValues _ _)
            (normalizeMappedRawSeries_toRawValues _ _) hmono
            (series_lcsMap_or_noSourceBound (env.lookup .here) _ rfl rfl)
        · simp at h₁)

private theorem exists_of_mem_zipWith {α β γ : Type _} {f : α → β → γ} :
    ∀ {as : List α} {bs : List β} {x : γ},
      x ∈ List.zipWith f as bs → ∃ a ∈ as, ∃ b ∈ bs, f a b = x
  | [], _, _, h => by simp at h
  | _ :: _, [], _, h => by simp at h
  | a :: as, b :: bs, x, h => by
      rw [List.zipWith_cons_cons, List.mem_cons] at h
      rcases h with rfl | h
      · exact ⟨a, List.mem_cons_self .., b, List.mem_cons_self .., rfl⟩
      · obtain ⟨a', ha, b', hb, hx⟩ := exists_of_mem_zipWith h
        exact ⟨a', List.mem_cons_of_mem _ ha, b', List.mem_cons_of_mem _ hb, hx⟩

private theorem zipWithSeries_records_eq
    {kIn1 kIn2 kOut : ValueKind}
    {raw : List kIn1.denote → List kIn2.denote → List kOut.denote}
    {proj : kIn1.denote → kIn2.denote → kOut.denote}
    (raw_eq_zipWith : ∀ xs ys, raw xs ys = xs.zipWith proj ys)
    {v1 v2 : PrivSeries}
    {s1 : ValueDomainSpec kIn1} {s2 : ValueDomainSpec kIn2}
    (h_dom1 : kIn1.domainSpec v1.domain = some s1)
    (h_dom2 : kIn2.domainSpec v2.domain = some s2)
    (h_valid1 : ValueDomain.checkColumn v1.domain v1.value.values)
    (h_valid2 : ValueDomain.checkColumn v2.domain v2.value.values) :
    (kOut.mkColumn (raw (kIn1.payload v1.value.values)
      (kIn2.payload v2.value.values))).toRawValues =
      List.zipWith
        (fun rv1 rv2 => kOut.mkValue (proj (kIn1.fromValue rv1) (kIn2.fromValue rv2)))
        v1.value.toRawValues
        v2.value.toRawValues := by
  rw [ValueKind.toRawValues_mkColumn, raw_eq_zipWith]
  simp only [RawSeries.toRawValues_eq]
  rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom1 _ h_valid1]
  rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom2 _ h_valid2]
  rw [List.zipWith_map (g := kIn1.mkValue) (h := kIn2.mkValue)]
  rw [← List.map_zipWith]
  simp [ValueKind.fromValue_mkValue]

private def alignSeriesZip
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    (coreInv : SourceAlignInv env env' c)
    (refIn₁ refIn₂ : Ref Γ .privSeries)
    {kIn1 kIn2 kOut : ValueKind}
    {proj : kIn1.denote → kIn2.denote → kOut.denote}
    {rawSeries : RawSeries → RawSeries → RawSeries}
    (rawSeries_toRawValues :
        ∀ {d1 d2 : ValueDomain} {sIn1 : ValueDomainSpec kIn1}
          {sIn2 : ValueDomainSpec kIn2} (s1 s2 : RawSeries),
          kIn1.domainSpec d1 = some sIn1 →
          kIn2.domainSpec d2 = some sIn2 →
          ValueDomain.checkColumn d1 s1.values →
          ValueDomain.checkColumn d2 s2.values →
          (rawSeries s1 s2).toRawValues =
            List.zipWith
              (fun rv1 rv2 => kOut.mkValue (proj (kIn1.fromValue rv1) (kIn2.fromValue rv2)))
              s1.toRawValues
              s2.toRawValues)
    {s1 : ValueDomainSpec kIn1} {s2 : ValueDomainSpec kIn2}
    (h_dom1 : kIn1.domainSpec (env.lookup refIn₁).domain = some s1)
    (h_dom2 : kIn2.domainSpec (env.lookup refIn₂).domain = some s2)
    (h_dom1' : kIn1.domainSpec (env'.lookup refIn₁).domain = some s1)
    (h_dom2' : kIn2.domainSpec (env'.lookup refIn₂).domain = some s2)
    (h_valid1 : ValueDomain.checkColumn (env.lookup refIn₁).domain
      (env.lookup refIn₁).value.values)
    (h_valid2 : ValueDomain.checkColumn (env.lookup refIn₂).domain
      (env.lookup refIn₂).value.values)
    (h_valid1' : ValueDomain.checkColumn (env'.lookup refIn₁).domain
      (env'.lookup refIn₁).value.values)
    (h_valid2' : ValueDomain.checkColumn (env'.lookup refIn₂).domain
      (env'.lookup refIn₂).value.values)
    {w w' : PrivSeries}
    (h_align : w.align = (env.lookup refIn₁).align)
    (h_align' : w'.align = (env'.lookup refIn₁).align)
    (h_align_in_env : (env.lookup refIn₁).align = (env.lookup refIn₂).align)
    (h_records_out :
      (RecordCap.privSeries).impl.records w =
        (rawSeries (env.lookup refIn₁).value (env.lookup refIn₂).value).toRawValues)
    (h_records_out' :
      (RecordCap.privSeries).impl.records w' =
        (rawSeries (env'.lookup refIn₁).value (env'.lookup refIn₂).value).toRawValues)
    (hmono : c ≤ c')
    (mode : Zip2ViewMetricMode RecordCap.privSeries (env.lookup refIn₁)
      RecordCap.privSeries (env.lookup refIn₂) RecordCap.privSeries
      (fun rv1 rv2 => kOut.mkValue
        (proj (kIn1.fromValue rv1) (kIn2.fromValue rv2))) w) :
    AlignmentEvidence env env' c c' .privSeries w w' :=
  alignBinaryViewSidecarSeries coreInv refIn₁ refIn₂ .privSeries .privSeries
    (fun rv1 rv2 => kOut.mkValue (proj (kIn1.fromValue rv1) (kIn2.fromValue rv2)))
    h_align h_align' h_align_in_env
    (h_records_out.trans
      (rawSeries_toRawValues (env.lookup refIn₁).value (env.lookup refIn₂).value
        h_dom1 h_dom2 h_valid1 h_valid2))
    (h_records_out'.trans
      (rawSeries_toRawValues (env'.lookup refIn₁).value (env'.lookup refIn₂).value
        h_dom1' h_dom2' h_valid1' h_valid2'))
    hmono mode

theorem zipWithSeriesDefaultRawSeries_values (kIn1 kIn2 kOut : ValueKind)
    (raw : List kIn1.denote → List kIn2.denote → List kOut.denote)
    {d1 d2 : ValueDomain} {sIn1 : ValueDomainSpec kIn1}
    {sIn2 : ValueDomainSpec kIn2} (s1 s2 : RawSeries)
    (_h_dom1 : kIn1.domainSpec d1 = some sIn1)
    (_h_dom2 : kIn2.domainSpec d2 = some sIn2)
    (_hcheck1 : ValueDomain.checkColumn d1 s1.values)
    (_hcheck2 : ValueDomain.checkColumn d2 s2.values) :
    (zipWithSeriesDefaultRawSeries kIn1 kIn2 kOut raw s1 s2).values =
      kOut.mkColumn (raw (kIn1.payload s1.values) (kIn2.payload s2.values)) := rfl

theorem zipWithSeriesDefaultRawSeries_toRawValues (kIn1 kIn2 kOut : ValueKind)
    (raw : List kIn1.denote → List kIn2.denote → List kOut.denote)
    (proj : kIn1.denote → kIn2.denote → kOut.denote)
    (raw_eq_zipWith : ∀ xs ys, raw xs ys = xs.zipWith proj ys)
    {d1 d2 : ValueDomain} {sIn1 : ValueDomainSpec kIn1}
    {sIn2 : ValueDomainSpec kIn2} (s1 s2 : RawSeries)
    (h_dom1 : kIn1.domainSpec d1 = some sIn1)
    (h_dom2 : kIn2.domainSpec d2 = some sIn2)
    (hcheck1 : ValueDomain.checkColumn d1 s1.values)
    (hcheck2 : ValueDomain.checkColumn d2 s2.values) :
    (zipWithSeriesDefaultRawSeries kIn1 kIn2 kOut raw s1 s2).toRawValues =
      List.zipWith
        (fun rv1 rv2 => kOut.mkValue (proj (kIn1.fromValue rv1) (kIn2.fromValue rv2)))
        s1.toRawValues
        s2.toRawValues := by
  rw [zipWithSeriesDefaultRawSeries, RawSeries.toRawValues_ofValuesWithIndex,
    ValueKind.toRawValues_mkColumn, raw_eq_zipWith]
  simp only [RawSeries.toRawValues_eq]
  rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom1 s1.values hcheck1]
  rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom2 s2.values hcheck2]
  rw [List.zipWith_map (g := kIn1.mkValue) (h := kIn2.mkValue)]
  rw [← List.map_zipWith]
  simp [ValueKind.fromValue_mkValue]

theorem zipWithSeriesRawSeries_toRawValues_of_values (kIn1 kIn2 kOut : ValueKind)
    (raw : List kIn1.denote → List kIn2.denote → List kOut.denote)
    (proj : kIn1.denote → kIn2.denote → kOut.denote)
    (raw_eq_zipWith : ∀ xs ys, raw xs ys = xs.zipWith proj ys)
    (rawSeries : RawSeries → RawSeries → RawSeries)
    (rawSeries_values :
        ∀ {d1 d2 : ValueDomain} {sIn1 : ValueDomainSpec kIn1}
          {sIn2 : ValueDomainSpec kIn2} (s1 s2 : RawSeries),
          kIn1.domainSpec d1 = some sIn1 →
          kIn2.domainSpec d2 = some sIn2 →
          ValueDomain.checkColumn d1 s1.values →
          ValueDomain.checkColumn d2 s2.values →
          (rawSeries s1 s2).values =
            kOut.mkColumn (raw (kIn1.payload s1.values) (kIn2.payload s2.values)))
    {d1 d2 : ValueDomain} {sIn1 : ValueDomainSpec kIn1}
    {sIn2 : ValueDomainSpec kIn2} (s1 s2 : RawSeries)
    (h_dom1 : kIn1.domainSpec d1 = some sIn1)
    (h_dom2 : kIn2.domainSpec d2 = some sIn2)
    (hcheck1 : ValueDomain.checkColumn d1 s1.values)
    (hcheck2 : ValueDomain.checkColumn d2 s2.values) :
    (rawSeries s1 s2).toRawValues =
      List.zipWith
        (fun rv1 rv2 => kOut.mkValue (proj (kIn1.fromValue rv1) (kIn2.fromValue rv2)))
        s1.toRawValues
        s2.toRawValues := by
  rw [RawSeries.toRawValues_eq,
    rawSeries_values s1 s2 h_dom1 h_dom2 hcheck1 hcheck2,
    ValueKind.toRawValues_mkColumn, raw_eq_zipWith]
  simp only [RawSeries.toRawValues_eq]
  rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom1 s1.values hcheck1]
  rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom2 s2.values hcheck2]
  rw [List.zipWith_map (g := kIn1.mkValue) (h := kIn2.mkValue)]
  rw [← List.map_zipWith]
  simp [ValueKind.fromValue_mkValue]


/-- Binary `zipWith` helper for two privSeries inputs. Both inputs must
    share alignment id (else `.alignmentMismatch`); their domains must
    expose the expected `kIn1` / `kIn2` kinds (else `.domainMismatch`).
    Output preserves alignment via `.preserved2` evidence; output bound
    inherits from the *first* input's bound (under shared source, the
    same source bounds both, so taking `v1.bound` is sound). -/
def zipWithSeriesPrimSoundness (kIn1 kIn2 kOut : ValueKind)
    (raw : List kIn1.denote → List kIn2.denote → List kOut.denote)
    (proj : kIn1.denote → kIn2.denote → kOut.denote)
    (raw_eq_zipWith : ∀ xs ys, raw xs ys = xs.zipWith proj ys)
    (outDomain : ValueDomainSpec kIn1 → ValueDomainSpec kIn2 → ValueDomainSpec kOut)
    (hdom : ∀ (s1 : ValueDomainSpec kIn1) (s2 : ValueDomainSpec kIn2)
              (xs : List kIn1.denote) (ys : List kIn2.denote),
            (∀ x ∈ xs, s1.check x) → (∀ y ∈ ys, s2.check y) →
            ∀ z ∈ xs.zipWith proj ys, (outDomain s1 s2).check z)
    (hfin : ∀ (x : kIn1.denote) (y : kIn2.denote),
        kIn1.FiniteDenote x → kIn2.FiniteDenote y →
        kOut.FiniteDenote (proj x y) := by
      intro x y _ _; trivial)
    (rawSeries : RawSeries → RawSeries → RawSeries :=
      zipWithSeriesDefaultRawSeries kIn1 kIn2 kOut raw)
    (rawSeries_values :
        ∀ {d1 d2 : ValueDomain} {sIn1 : ValueDomainSpec kIn1}
          {sIn2 : ValueDomainSpec kIn2} (s1 s2 : RawSeries),
          kIn1.domainSpec d1 = some sIn1 →
          kIn2.domainSpec d2 = some sIn2 →
          ValueDomain.checkColumn d1 s1.values →
          ValueDomain.checkColumn d2 s2.values →
          (rawSeries s1 s2).values =
            kOut.mkColumn (raw (kIn1.payload s1.values) (kIn2.payload s2.values)))
    (rawSeries_toRawValues :
        ∀ {d1 d2 : ValueDomain} {sIn1 : ValueDomainSpec kIn1}
          {sIn2 : ValueDomainSpec kIn2} (s1 s2 : RawSeries),
          kIn1.domainSpec d1 = some sIn1 →
          kIn2.domainSpec d2 = some sIn2 →
          ValueDomain.checkColumn d1 s1.values →
          ValueDomain.checkColumn d2 s2.values →
          (rawSeries s1 s2).toRawValues =
            List.zipWith
              (fun rv1 rv2 => kOut.mkValue (proj (kIn1.fromValue rv1) (kIn2.fromValue rv2)))
              s1.toRawValues
              s2.toRawValues :=
      zipWithSeriesRawSeries_toRawValues_of_values kIn1 kIn2 kOut raw proj
        raw_eq_zipWith rawSeries rawSeries_values) :
    RuleSoundness (zipWithSeriesPrimImpl kIn1 kIn2 kOut raw outDomain rawSeries) where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨ha₁, hd₁, hb₁, hmax, hu₁⟩ := hctrl.lookup .here
    obtain ⟨ha₂, hd₂, hb₂, hmax₂, hu₂⟩ := hctrl.lookup (.there .here)
    have hboundOpt₁ := PrivSeries.ControlRel.boundOpt_eq (hctrl.lookup .here)
    have hboundOpt₂ := PrivSeries.ControlRel.boundOpt_eq (hctrl.lookup (.there .here))
    dsimp only [zipWithSeriesPrimImpl, RuleImpl]
    cases h_dom1 : kIn1.domainSpec (env.lookup .here).domain with
    | none =>
        have h_dom1' : kIn1.domainSpec (env'.lookup .here).domain = none := by
          rw [← hd₁]; exact h_dom1
        simp [ h_dom1', ResultControlRel]
    | some s1 =>
        have h_dom1' : kIn1.domainSpec (env'.lookup .here).domain = some s1 := by
          rw [← hd₁]; exact h_dom1
        cases h_dom2 : kIn2.domainSpec (env.lookup (.there .here)).domain with
        | none =>
            have h_dom2' : kIn2.domainSpec (env'.lookup (.there .here)).domain = none := by
              rw [← hd₂]; exact h_dom2
            simp [ h_dom1',  h_dom2', ResultControlRel]
        | some s2 =>
            have h_dom2' : kIn2.domainSpec (env'.lookup (.there .here)).domain = some s2 := by
              rw [← hd₂]; exact h_dom2
            by_cases halign : (env.lookup .here).align = (env.lookup (.there .here)).align
            · have halign' : (env'.lookup .here).align = (env'.lookup (.there .here)).align := by
                rw [← ha₁, ← ha₂]; exact halign
              simp [ h_dom1',  h_dom2', halign, halign',
                    ResultControlRel, ControlRel, PrivSeries.ControlRel,
                    zipWithSeriesBound,  ha₂,
                      hb₁,  hmax,  hu₁, hu₂,
                    ]
            · have halign' : ¬ ((env'.lookup .here).align = (env'.lookup (.there .here)).align) := by
                rw [← ha₁, ← ha₂]; exact halign
              simp [ h_dom1',  h_dom2', halign, halign', ResultControlRel]
  )
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine ⟨?_, ?_, ?_, ?_⟩
    · dsimp only [zipWithSeriesPrimImpl, RuleImpl] at h_apply
      cases h_dom1 : kIn1.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom1] at h_apply
      | some s1 =>
          cases h_dom2 : kIn2.domainSpec (env.lookup (.there .here)).domain with
          | none => simp [h_dom1, h_dom2] at h_apply
          | some s2 =>
              simp only [h_dom1, h_dom2] at h_apply
              split at h_apply <;> cases h_apply
              exact normalizeZippedRawSeries_valid _ _ _
                (envVal.metadata .here).shape
    · -- domain
      have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      dsimp only [zipWithSeriesPrimImpl, RuleImpl] at h_apply
      cases h_dom1 : kIn1.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom1] at h_apply
      | some s1 =>
          cases h_dom2 : kIn2.domainSpec (env.lookup (.there .here)).domain with
          | none => simp [h_dom1, h_dom2] at h_apply
          | some s2 =>
              simp only [h_dom1, h_dom2] at h_apply
              split at h_apply
              · rename_i _halign
                simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                show ValueDomain.checkColumn _ _
                simp only [normalizeZippedRawSeries_values]
                rw [rawSeries_values (env.lookup .here).value (env.lookup (.there .here)).value
                  h_dom1 h_dom2 (hdomFn .here) (hdomFn (.there .here))]
                rw [ValueKind.checkColumn_directMkDomain_mkColumn, raw_eq_zipWith]
                intro z hz
                exact hdom _ _ _ _
                  (ValueKind.check_payload_of_checkColumn h_dom1 _ (hdomFn .here))
                  (ValueKind.check_payload_of_checkColumn h_dom2 _ (hdomFn (.there .here)))
                  z hz
              · simp at h_apply
    · -- size
      dsimp only [zipWithSeriesPrimImpl, RuleImpl] at h_apply
      cases h_dom1 : kIn1.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom1] at h_apply
      | some sIn1 =>
          cases h_dom2 : kIn2.domainSpec (env.lookup (.there .here)).domain with
          | none => simp [h_dom1, h_dom2] at h_apply
          | some _ =>
              simp only [h_dom1, h_dom2] at h_apply
              split at h_apply
              · simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                have hsize : recordsCappedBy (env.lookup .here).maxRecords
                    (env.lookup .here).value.toRawValues := (envVal.metadata .here).size
                have hcheck : ValueDomain.checkColumn (env.lookup .here).domain
                    (env.lookup .here).value.values := (envVal.metadata .here).domain
                have hcheck2 : ValueDomain.checkColumn (env.lookup (.there .here)).domain
                    (env.lookup (.there .here)).value.values :=
                  (envVal.metadata (.there .here)).domain
                show recordsCappedBy (env.lookup .here).maxRecords _
                cases hmr : (env.lookup .here).maxRecords with
                | none => trivial
                | some N =>
                    rw [hmr] at hsize
                    simp only [recordsCappedBy] at hsize ⊢
                    simp only [normalizeZippedRawSeries_toRawValues]
                    rw [rawSeries_toRawValues (env.lookup .here).value
                      (env.lookup (.there .here)).value h_dom1 h_dom2 hcheck hcheck2,
                      List.length_zipWith]
                    exact le_trans (Nat.min_le_left _ _) hsize
              · simp at h_apply
    · -- finite
      have hfinIn1 : RawSeriesValues.AllFinite (env.lookup .here).value.values :=
        (envVal.metadata .here).finite
      have hfinIn2 : RawSeriesValues.AllFinite (env.lookup (.there .here)).value.values :=
        (envVal.metadata (.there .here)).finite
      dsimp only [zipWithSeriesPrimImpl, RuleImpl] at h_apply
      cases h_dom1 : kIn1.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom1] at h_apply
      | some s1 =>
          cases h_dom2 : kIn2.domainSpec (env.lookup (.there .here)).domain with
          | none => simp [h_dom1, h_dom2] at h_apply
          | some s2 =>
              simp only [h_dom1, h_dom2] at h_apply
              split at h_apply
              · simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
                obtain ⟨hw, _⟩ := h_apply; subst hw
                show RawSeriesValues.AllFinite _
                simp only [normalizeZippedRawSeries_values]
                rw [rawSeries_values (env.lookup .here).value (env.lookup (.there .here)).value
                  h_dom1 h_dom2 (envVal.metadata .here).domain
                  (envVal.metadata (.there .here)).domain]
                rw [raw_eq_zipWith]
                apply ValueKind.AllFinite_mkColumn
                intro z hz
                obtain ⟨x, hx, y, hy, hzx⟩ := exists_of_mem_zipWith hz
                subst hzx
                exact hfin x y (ValueKind.finiteDenote_payload hfinIn1 x hx)
                  (ValueKind.finiteDenote_payload hfinIn2 y hy)
              · simp at h_apply
  bound_sound := by
    intro env env' w w' c c' ctx hrun hrun' hout
    have hctrl := ctx.control
    have happly₁ := hrun
    have happly₂ := hrun'
    dsimp only [zipWithSeriesPrimImpl, RuleImpl] at happly₁ happly₂
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid'.metadata ref).domain
    obtain ⟨ha₁, hd₁, _, _, _⟩ := hctrl.lookup .here
    obtain ⟨ha₂, hd₂, _, _, _⟩ := hctrl.lookup (.there .here)
    cases h_dom1 : kIn1.domainSpec (env.lookup .here).domain with
    | none => simp [h_dom1] at happly₁
    | some s1 =>
        have h_dom1' : kIn1.domainSpec (env'.lookup .here).domain = some s1 := by
          rw [← hd₁]; exact h_dom1
        cases h_dom2 : kIn2.domainSpec (env.lookup (.there .here)).domain with
        | none => simp [h_dom1, h_dom2] at happly₁
        | some s2 =>
            have h_dom2' : kIn2.domainSpec (env'.lookup (.there .here)).domain = some s2 := by
              rw [← hd₂]; exact h_dom2
            simp only [h_dom1, h_dom2] at happly₁
            simp only [h_dom1', h_dom2'] at happly₂
            split at happly₁
            · rename_i halign
              have halign' : (env'.lookup .here).align = (env'.lookup (.there .here)).align := by
                rw [← ha₁, ← ha₂]; exact halign
              simp only [halign'] at happly₂
              simp only [Prod.mk.injEq] at happly₁ happly₂
              obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
              cases hw; cases hw'
              refine ⟨PrivSeries.ControlRel.bound_eq hout, ?_⟩
              cases hu₁ : (env.lookup .here).unit <;>
                cases hu₂ : (env.lookup (.there .here)).unit
              · cases hb : (env.lookup .here).bound with
                | none =>
                    simp [zipWithSeriesBound, hu₁, hu₂, hb]
                | some n =>
                  simp [zipWithSeriesBound, hu₁, hu₂, hb]
                  -- DB-free shared source from the context with explicit
                  -- Series finite witness in `HasSourceBound` form.
                  have hfin : RecordCap.privSeries.HasSourceBound (env.lookup .here) := by
                    change (match (env.lookup .here).unit with
                      | .row => (env.lookup .here).boundOpt =
                          some ((env.lookup .here).bound.getD 0)
                      | .user _ => (env.lookup .here).bound =
                          some ((env.lookup .here).bound.getD 0))
                    rw [hu₁]
                    have hfinite :
                        RecordCap.privSeries.HasFiniteBound (env.lookup .here) n :=
                      RecordCap.HasFiniteBound.ofBoundSome RecordCap.privSeries
                        (by simp [PrivSeries.boundOpt, hu₁, hb])
                    have hbound_eq :
                        RecordCap.privSeries.impl.bound (env.lookup .here) = n :=
                      RecordCap.HasFiniteBound.bound_eq RecordCap.privSeries hfinite
                    have hbound_eq' : (env.lookup .here).bound.getD 0 = n := by
                      simpa [seriesRecordSpec] using hbound_eq
                    change (env.lookup .here).boundOpt =
                      some ((env.lookup .here).bound.getD 0)
                    simp [PrivSeries.boundOpt, hu₁, hb]
                  have hkindSeries :
                      (RecordCap.privSeries).recordMetricMode (env.lookup .here) =
                        (RecordCap.privSeries).recordMetricMode
                          (env.lookup (.there .here)) := by
                    rw [RecordCap.recordMetricMode_privSeries_row _ hu₁,
                      RecordCap.recordMetricMode_privSeries_row _ hu₂]
                  obtain ⟨σ, kind, xs, ys, proj₁, proj₂,
                          h1, h1', h2, h2', hxsys, hkind, _hne₁, _hne₂⟩ :=
                    ctx.sourceAlign.sharedSources.sharedSourceOfRef
                      (.privSeries) (.privSeries) .here (.there .here)
                      hkindSeries
                      (RecordCap.recordMetricMode_privSeries_row _ hu₁)
                      halign hfin
                  -- Output records: zipWith proj on raw records.
                  show Metric.lcs.dist
                    (rawSeries (env.lookup .here).value
                      (env.lookup (.there .here)).value).toRawValues
                    (rawSeries (env'.lookup .here).value
                      (env'.lookup (.there .here)).value).toRawValues
                    ≤ n
                  rw [rawSeries_toRawValues (env.lookup .here).value
                      (env.lookup (.there .here)).value h_dom1 h_dom2
                      (hdomFn .here) (hdomFn (.there .here)),
                    rawSeries_toRawValues (env'.lookup .here).value
                      (env'.lookup (.there .here)).value h_dom1' h_dom2'
                      (hdomFn' .here) (hdomFn' (.there .here))]
                  have h1_D : (env.lookup .here).value.toRawValues = xs.map proj₁ := h1
                  have h2_D : (env.lookup (.there .here)).value.toRawValues = xs.map proj₂ := h2
                  have h1_D' : (env'.lookup .here).value.toRawValues = ys.map proj₁ := h1'
                  have h2_D' : (env'.lookup (.there .here)).value.toRawValues = ys.map proj₂ := h2'
                  rw [h1_D, h2_D, h1_D', h2_D',
                      List.zipWith_map (g := proj₁) (h := proj₂),
                      List.zipWith_map (g := proj₁) (h := proj₂),
                      List.zipWith_self, List.zipWith_self]
                  -- The shared source is Series-anchored, hence kinded by LCS;
                  -- recover its LCS bound from the metric descriptor.
                  have hxsys_lcs : lcsDist xs ys ≤ n := by
                    have hcap_lcs :
                        (RecordCap.privSeries).recordMetricMode
                            (env.lookup .here) = .lcs :=
                      RecordCap.recordMetricMode_privSeries_row _ hu₁
                    have h := kind.lcs_bound_of_mode (hkind.trans hcap_lcs) hxsys
                    have hfinite :
                        RecordCap.privSeries.HasFiniteBound (env.lookup .here) n :=
                      RecordCap.HasFiniteBound.ofBoundSome RecordCap.privSeries
                        (by simp [PrivSeries.boundOpt, hu₁, hb])
                    have hgetd : (env.lookup .here).bound.getD 0 = n :=
                      RecordCap.HasFiniteBound.bound_eq RecordCap.privSeries hfinite
                    change lcsDist xs ys ≤ (env.lookup .here).bound.getD 0 at h
                    rw [hgetd] at h
                    exact h
                  exact (lcsDist_map_le _ _ _).trans hxsys_lcs
              · simp [zipWithSeriesBound, hu₁, hu₂]
              · simp [zipWithSeriesBound, hu₁, hu₂]
              · simp [zipWithSeriesBound, hu₁, hu₂]
            · simp at happly₁
  align_sound := (by
    intro env env' w w' c c' ctx hrun hrun' _hout hmono
    have hctrl := ctx.control
    have h₁ := hrun
    have h₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid'.metadata ref).domain
    obtain ⟨ha₁, hd₁, _, _, _⟩ := hctrl.lookup .here
    obtain ⟨ha₂, hd₂, _, _, _⟩ := hctrl.lookup (.there .here)
    dsimp only [zipWithSeriesPrimImpl, RuleImpl] at h₁ h₂
    cases h_dom1 : kIn1.domainSpec (env.lookup .here).domain with
    | none => simp [h_dom1] at h₁
    | some s1 =>
        have h_dom1' : kIn1.domainSpec (env'.lookup .here).domain = some s1 := by
          rw [← hd₁]; exact h_dom1
        cases h_dom2 : kIn2.domainSpec (env.lookup (.there .here)).domain with
        | none => simp [h_dom1, h_dom2] at h₁
        | some s2 =>
            have h_dom2' : kIn2.domainSpec (env'.lookup (.there .here)).domain = some s2 := by
              rw [← hd₂]; exact h_dom2
            simp only [h_dom1, h_dom2] at h₁
            simp only [h_dom1', h_dom2'] at h₂
            split at h₁
            · rename_i halign
              have halign' : (env'.lookup .here).align = (env'.lookup (.there .here)).align := by
                rw [← ha₁, ← ha₂]; exact halign
              simp only [halign'] at h₂
              simp only [Prod.mk.injEq] at h₁ h₂
              obtain ⟨hw, hc1⟩ := h₁; obtain ⟨hw', hc2⟩ := h₂
              cases hw; cases hc1; cases hw'; cases hc2
              exact alignSeriesZip ctx.sourceAlign .here (.there .here) rawSeries_toRawValues
                h_dom1 h_dom2 h_dom1' h_dom2'
                (hdomFn .here) (hdomFn (.there .here))
                (hdomFn' .here) (hdomFn' (.there .here))
                rfl halign'.symm halign
                (normalizeZippedRawSeries_toRawValues _ _ _)
                (normalizeZippedRawSeries_toRawValues _ _ _) hmono
                (series_lcsZip_or_noSourceBound (env.lookup .here)
                  (env.lookup (.there .here)) _ rfl rfl)
            · simp at h₁)

/-- 0-public-arg variant: `Rule [.privSeries] .privSeries` without the
    dummy `.pub Unit` slot. Used by element transforms like `abs` /
    `neg` / kind casts. -/
theorem mapSeriesDefaultRawSeries_values (kIn kOut : ValueKind)
    (raw : List kIn.denote → List kOut.denote)
    {d : ValueDomain} {sIn : ValueDomainSpec kIn} (s : RawSeries)
    (_h_dom : kIn.domainSpec d = some sIn)
    (_hcheck : ValueDomain.checkColumn d s.values) :
    (mapSeriesDefaultRawSeries kIn kOut raw s).values =
      kOut.mkColumn (raw (kIn.payload s.values)) := rfl

theorem mapSeriesDefaultRawSeries_toRawValues (kIn kOut : ValueKind)
    (raw : List kIn.denote → List kOut.denote)
    (proj : kIn.denote → kOut.denote)
    (raw_eq_map : ∀ xs, raw xs = xs.map proj)
    {d : ValueDomain} {sIn : ValueDomainSpec kIn} (s : RawSeries)
    (h_dom : kIn.domainSpec d = some sIn)
    (hcheck : ValueDomain.checkColumn d s.values) :
    (mapSeriesDefaultRawSeries kIn kOut raw s).toRawValues =
      s.toRawValues.map (ValueKind.liftProj kIn kOut proj) := by
  rw [mapSeriesDefaultRawSeries, RawSeries.toRawValues_ofValuesWithIndex,
    ValueKind.toRawValues_mkColumn, raw_eq_map]
  simp only [RawSeries.toRawValues_eq]
  rw [ValueKind.value_toRawValues_eq_map_mkValue h_dom s.values hcheck,
    ValueKind.map_liftProj_mkValue]

def mapSeriesPrimSoundness (kIn kOut : ValueKind)
    (raw : List kIn.denote → List kOut.denote)
    (proj : kIn.denote → kOut.denote)
    (raw_eq_map : ∀ xs, raw xs = xs.map proj)
    (outDomain : ValueDomainSpec kIn → ValueDomainSpec kOut)
    (hdom : ∀ (sIn : ValueDomainSpec kIn) (xs : List kIn.denote),
            (∀ x ∈ xs, sIn.check x) →
            ∀ y ∈ xs.map proj, (outDomain sIn).check y)
    (hfin : ∀ (x : kIn.denote),
        kIn.FiniteDenote x → kOut.FiniteDenote (proj x) := by
      intro x _; trivial)
    (rawSeries : RawSeries → RawSeries :=
      mapSeriesDefaultRawSeries kIn kOut raw)
    (rawSeries_values :
        ∀ {d : ValueDomain} {sIn : ValueDomainSpec kIn} (s : RawSeries),
          kIn.domainSpec d = some sIn →
          ValueDomain.checkColumn d s.values →
          (rawSeries s).values = kOut.mkColumn (raw (kIn.payload s.values)))
    (rawSeries_toRawValues :
        ∀ {d : ValueDomain} {sIn : ValueDomainSpec kIn} (s : RawSeries),
          kIn.domainSpec d = some sIn →
          ValueDomain.checkColumn d s.values →
          (rawSeries s).toRawValues =
            s.toRawValues.map (ValueKind.liftProj kIn kOut proj)) :
    RuleSoundness (mapSeriesPrimImpl kIn kOut raw outDomain rawSeries) where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨ha, hd, hb, hmax, hu⟩ := hctrl.lookup .here
    have hboundOpt := PrivSeries.ControlRel.boundOpt_eq (hctrl.lookup .here)
    dsimp only [mapSeriesPrimImpl, RuleImpl]
    cases h_dom : kIn.domainSpec (env.lookup .here).domain with
    | none =>
        have h_dom' : kIn.domainSpec (env'.lookup .here).domain = none := by
          rw [← hd]; exact h_dom
        simp [ h_dom', ResultControlRel]
    | some sIn =>
        have h_dom' : kIn.domainSpec (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp [ h_dom', ResultControlRel, ControlRel, PrivSeries.ControlRel,
          ha,   hmax,  hboundOpt]
  )
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine ⟨?_, ?_, ?_, ?_⟩
    · dsimp only [mapSeriesPrimImpl, RuleImpl] at h_apply
      cases h_dom : kIn.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          cases h_apply
          exact normalizeMappedRawSeries_valid _ _ (envVal.metadata .here).shape
    · -- domain
      have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      dsimp only [mapSeriesPrimImpl, RuleImpl] at h_apply
      cases h_dom : kIn.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
          obtain ⟨hw, _⟩ := h_apply; subst hw
          show ValueDomain.checkColumn _ _
          simp only [normalizeMappedRawSeries_values]
          rw [rawSeries_values (env.lookup .here).value h_dom (hdomFn .here)]
          rw [ValueKind.checkColumn_directMkDomain_mkColumn, raw_eq_map]
          intro y hy
          exact hdom _ _
            (ValueKind.check_payload_of_checkColumn h_dom _ (hdomFn .here)) y hy
    · -- size
      dsimp only [mapSeriesPrimImpl, RuleImpl] at h_apply
      cases h_dom : kIn.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom, Prod.mk.injEq, Result.ok.injEq] at h_apply
          obtain ⟨hw, _⟩ := h_apply; subst hw
          have hsize : recordsCappedBy (env.lookup .here).maxRecords
              (env.lookup .here).value.toRawValues := (envVal.metadata .here).size
          have hcheck : ValueDomain.checkColumn (env.lookup .here).domain
              (env.lookup .here).value.values := (envVal.metadata .here).domain
          show recordsCappedBy (env.lookup .here).maxRecords _
          cases hmr : (env.lookup .here).maxRecords with
          | none => trivial
          | some N =>
              rw [hmr] at hsize
              simp only [recordsCappedBy] at hsize ⊢
              simp only [normalizeMappedRawSeries_toRawValues]
              rw [rawSeries_toRawValues (env.lookup .here).value h_dom hcheck,
                List.length_map]
              exact hsize
    · -- finite
      have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      have hfinIn : RawSeriesValues.AllFinite (env.lookup .here).value.values :=
        (envVal.metadata .here).finite
      dsimp only [mapSeriesPrimImpl, RuleImpl] at h_apply
      cases h_dom : kIn.domainSpec (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom, Prod.mk.injEq, Result.ok.injEq] at h_apply
          obtain ⟨hw, _⟩ := h_apply; subst hw
          show RawSeriesValues.AllFinite _
          simp only [normalizeMappedRawSeries_values]
          rw [rawSeries_values (env.lookup .here).value h_dom (hdomFn .here)]
          rw [raw_eq_map]
          apply ValueKind.AllFinite_mkColumn
          intro y hy
          obtain ⟨x, hx, hyx⟩ := List.mem_map.mp hy
          subst hyx
          exact hfin x (ValueKind.finiteDenote_payload hfinIn x hx)
  bound_sound := by
    intro env env' w w' c c' ctx hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid'.metadata ref).domain
    obtain ⟨_ha, hd, _, _, _⟩ := ctx.control.lookup .here
    dsimp only [mapSeriesPrimImpl, RuleImpl] at happly₁ happly₂
    cases h_dom : kIn.domainSpec (env.lookup .here).domain with
    | none => simp [h_dom] at happly₁
    | some sIn =>
        have h_dom' : kIn.domainSpec (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp only [h_dom] at happly₁
        simp only [h_dom'] at happly₂
        simp only [Prod.mk.injEq] at happly₁ happly₂
        obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
        cases hw; cases hw'
        have hdist := PrivSeries.boundRel_lcs_dist_le_boundOpt
          (ctx.bound.boundRel .here)
        refine ⟨PrivSeries.ControlRel.bound_eq hout, ?_⟩
        cases hb : (env.lookup .here).boundOpt with
        | none => simp only
        | some n =>
            rw [hb] at hdist
            simp only
            simp only [normalizeMappedRawSeries_toRawValues]
            rw [rawSeries_toRawValues (env.lookup .here).value h_dom (hdomFn .here),
              rawSeries_toRawValues (env'.lookup .here).value h_dom' (hdomFn' .here)]
            exact (lcsDist_map_le _ _ _).trans hdist
  align_sound := (by
    intro env env' w w' c c' ctx hrun hrun' _hout hmono
    have h₁ := hrun
    have h₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid'.metadata ref).domain
    obtain ⟨_ha, hd, _hb, _, _⟩ := ctx.control.lookup .here
    dsimp only [mapSeriesPrimImpl, RuleImpl] at h₁ h₂
    cases h_dom : kIn.domainSpec (env.lookup .here).domain with
    | none => simp [h_dom] at h₁
    | some sIn =>
        have h_dom' : kIn.domainSpec (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp only [h_dom] at h₁
        simp only [h_dom'] at h₂
        simp only [Prod.mk.injEq] at h₁ h₂
        obtain ⟨hw, hc1⟩ := h₁; obtain ⟨hw', hc2⟩ := h₂
        cases hw; cases hc1; cases hw'; cases hc2
        have h_records :
            (rawSeries (env.lookup .here).value).toRawValues =
            (env.lookup .here).value.toRawValues.map
              (ValueKind.liftProj kIn kOut proj) :=
          rawSeries_toRawValues (env.lookup .here).value h_dom (hdomFn .here)
        have h_records' :
            (rawSeries (env'.lookup .here).value).toRawValues =
            (env'.lookup .here).value.toRawValues.map
              (ValueKind.liftProj kIn kOut proj) :=
          rawSeries_toRawValues (env'.lookup .here).value h_dom' (hdomFn' .here)
        exact alignViewSidecarSeries ctx.sourceAlign .here .privSeries
          (ValueKind.liftProj kIn kOut proj)
          rfl rfl
          (by simpa only [normalizeMappedRawSeries_toRawValues] using h_records)
          (by simpa only [normalizeMappedRawSeries_toRawValues] using h_records') hmono
          (series_lcsMap_or_noSourceBound (env.lookup .here) _ rfl rfl))

/-! ### Series-level rules (kind-specific)

`privSeries` carries a runtime kind tag (`.int`/`.nat`/`.bool`). The
following rules dispatch on the input series's `domain` (which equals
the value kind under `MetadataComponent.DomainValid`) and either succeed on the expected
kind or return `.error .domainMismatch`. -/

/-- Element-wise `> a` comparison on a float-kind series (threshold is
    a `.pub Float`; cells are IEEE bit patterns, NaN excluded by the
    finite invariant). Output is a bool-kind series. -/
def mapInt64SeriesWithPubInt64DomainPrimSoundness
    (raw : ValueKind.denote .int64 → List (ValueKind.denote .int64) →
           List (ValueKind.denote .int64))
    (proj : ValueKind.denote .int64 → ValueKind.denote .int64 →
            ValueKind.denote .int64)
    (raw_eq_map : ∀ k xs, raw k xs = xs.map (proj k))
    (outSpec : ValueKind.denote .int64 → ValueDomainSpec .int64 →
               Result PrivJailError (ValueDomainSpec .int64))
    (hdom : ∀ (k : ValueKind.denote .int64) (sIn sOut : ValueDomainSpec .int64)
              (xs : List (ValueKind.denote .int64)),
            outSpec k sIn = .ok sOut →
            (∀ x ∈ xs, sIn.check x) →
            ∀ y ∈ xs.map (proj k), sOut.check y)
    (rawSeries : Int64 → RawSeries → RawSeries :=
      mapSeriesWithPubDefaultRawSeries .int64 .int64 Int64 raw)
    (rawSeries_values :
        ∀ (k : Int64) {d : ValueDomain} {sIn : ValueDomainSpec .int64} (s : RawSeries),
          ValueKind.domainSpec .int64 d = some sIn →
          ValueDomain.checkColumn d s.values →
          (rawSeries k s).values =
            ValueKind.mkColumn .int64 (raw k (ValueKind.payload .int64 s.values)))
    (rawSeries_toRawValues :
        ∀ (k : Int64) {d : ValueDomain} {sIn : ValueDomainSpec .int64} (s : RawSeries),
          ValueKind.domainSpec .int64 d = some sIn →
          ValueDomain.checkColumn d s.values →
          (rawSeries k s).toRawValues =
            s.toRawValues.map (ValueKind.liftProj .int64 .int64 (proj k))) :
    RuleSoundness (mapInt64SeriesWithPubInt64DomainPrimImpl raw outSpec rawSeries) where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨ha, hd, hb, hmax, hu⟩ := hctrl.lookup .here
    have hboundOpt := PrivSeries.ControlRel.boundOpt_eq (hctrl.lookup .here)
    have hpub : (env.lookup (.there .here) : Int64) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [mapInt64SeriesWithPubInt64DomainPrimImpl, RuleImpl]
    cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
    | none =>
        have h_dom' : ValueKind.domainSpec .int64 (env'.lookup .here).domain = none := by
          rw [← hd]; exact h_dom
        simp [ h_dom', ResultControlRel]
    | some sIn =>
        have h_dom' : ValueKind.domainSpec .int64 (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        cases h_spec : outSpec (env.lookup (.there .here) : Int64) sIn with
        | ok sOut =>
            have h_spec' : outSpec (env'.lookup (.there .here) : Int64) sIn = .ok sOut := by
              rw [← hpub]; exact h_spec
            simp [ h_dom',  h_spec', ResultControlRel, ControlRel,
              PrivSeries.ControlRel, ha,   hpub, hmax,  hboundOpt]
        | error e =>
            have h_spec' : outSpec (env'.lookup (.there .here) : Int64) sIn = .error e := by
              rw [← hpub]; exact h_spec
            simp [ h_dom',  h_spec', ResultControlRel, hpub]
  )
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine ⟨?_, ?_, ?_, ?_⟩
    · dsimp only [mapInt64SeriesWithPubInt64DomainPrimImpl, RuleImpl] at h_apply
      cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          cases h_spec : outSpec (env.lookup (.there .here) : Int64) sIn with
          | ok sOut =>
              simp only [h_spec, Prod.mk.injEq, Result.ok.injEq] at h_apply
              obtain ⟨hw, _⟩ := h_apply
              subst hw
              exact normalizeMappedRawSeries_valid _ _ (envVal.metadata .here |>.shape)
          | error e => simp [h_spec] at h_apply
    · -- domain
      have hdomFn : ∀ {ty : CoreTy} (ref : Ref _ ty), MetadataComponent.DomainValid ty (env.lookup ref) :=
        fun ref => (envVal.metadata ref).domain
      dsimp only [mapInt64SeriesWithPubInt64DomainPrimImpl, RuleImpl] at h_apply
      cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          cases h_spec : outSpec (env.lookup (.there .here) : Int64) sIn with
          | ok sOut =>
              simp only [h_spec, Prod.mk.injEq, Result.ok.injEq] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              show ValueDomain.checkColumn _ _
              simp only [normalizeMappedRawSeries_values]
              rw [rawSeries_values (env.lookup (.there .here)) (env.lookup .here).value
                h_dom (hdomFn .here)]
              change ValueDomain.checkColumn (.int64 sOut) (.int64 _)
              show ∀ y ∈ _, sOut.check y
              rw [raw_eq_map]
              intro y hy
              exact hdom _ _ _ _ h_spec
                (ValueKind.check_payload_of_checkColumn h_dom _ (hdomFn .here)) y hy
          | error e => simp [h_spec] at h_apply
    · -- size
      dsimp only [mapInt64SeriesWithPubInt64DomainPrimImpl, RuleImpl] at h_apply
      cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          cases h_spec : outSpec (env.lookup (.there .here) : Int64) sIn with
          | ok sOut =>
              simp only [h_spec, Prod.mk.injEq, Result.ok.injEq] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              have hsize : recordsCappedBy (env.lookup .here).maxRecords
                  (env.lookup .here).value.toRawValues := (envVal.metadata .here).size
              have hcheck : ValueDomain.checkColumn (env.lookup .here).domain
                  (env.lookup .here).value.values := (envVal.metadata .here).domain
              show recordsCappedBy (env.lookup .here).maxRecords _
              cases hmr : (env.lookup .here).maxRecords with
              | none => trivial
              | some N =>
                  rw [hmr] at hsize
                  simp only [recordsCappedBy] at hsize ⊢
                  simp only [normalizeMappedRawSeries_toRawValues]
                  rw [rawSeries_toRawValues (env.lookup (.there .here))
                    (env.lookup .here).value h_dom hcheck, List.length_map]
                  exact hsize
          | error e => simp [h_spec] at h_apply
    · -- finite (output kind is fixed `.int64`, so vacuous)
      dsimp only [mapInt64SeriesWithPubInt64DomainPrimImpl, RuleImpl] at h_apply
      cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          cases h_spec : outSpec (env.lookup (.there .here) : Int64) sIn with
          | ok sOut =>
              simp only [h_spec, Prod.mk.injEq, Result.ok.injEq] at h_apply
              obtain ⟨hw, _⟩ := h_apply; subst hw
              show RawSeriesValues.AllFinite
                (RawSeries.normalizeMapped (env.lookup .here).value
                  (rawSeries (env.lookup (.there .here))
                    (env.lookup .here).value)).values
              simp only [normalizeMappedRawSeries_values]
              rw [rawSeries_values (env.lookup (.there .here)) (env.lookup .here).value
                h_dom (envVal.metadata .here).domain]
              trivial
          | error e => simp [h_spec] at h_apply
  bound_sound := by
    intro env env' w w' c c' ctx hrun hrun' hout
    have hctrl := ctx.control
    have happly₁ := hrun
    have happly₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid'.metadata ref).domain
    obtain ⟨_ha, hd, _, _, _⟩ := hctrl.lookup .here
    have hpub : (env.lookup (.there .here) : Int64) = env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [mapInt64SeriesWithPubInt64DomainPrimImpl, RuleImpl] at happly₁ happly₂
    cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
    | none => simp [h_dom] at happly₁
    | some sIn =>
        have h_dom' : ValueKind.domainSpec .int64 (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp only [h_dom] at happly₁
        simp only [h_dom'] at happly₂
        cases h_spec : outSpec (env.lookup (.there .here) : Int64) sIn with
        | ok sOut =>
            have h_spec' : outSpec (env'.lookup (.there .here) : Int64) sIn = .ok sOut := by
              rw [← hpub]; exact h_spec
            simp only [h_spec] at happly₁
            simp only [h_spec'] at happly₂
            simp only [Prod.mk.injEq] at happly₁ happly₂
            obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
            cases hw; cases hw'
            have hdist := PrivSeries.boundRel_lcs_dist_le_boundOpt
              (ctx.bound.boundRel .here)
            refine ⟨PrivSeries.ControlRel.bound_eq hout, ?_⟩
            cases hb : (env.lookup .here).boundOpt with
            | none => simp only
            | some n =>
                rw [hb] at hdist
                simp only
                simp only [normalizeMappedRawSeries_toRawValues]
                show Metric.lcs.dist
                    (rawSeries (env.lookup (.there .here)) (env.lookup .here).value).toRawValues
                    (rawSeries (env'.lookup (.there .here)) (env'.lookup .here).value).toRawValues
                    ≤ n
                rw [rawSeries_toRawValues (env.lookup (.there .here))
                      (env.lookup .here).value h_dom (hdomFn .here),
                    rawSeries_toRawValues (env'.lookup (.there .here))
                      (env'.lookup .here).value h_dom' (hdomFn' .here),
                    ← hpub]
                exact (lcsDist_map_le _ _ _).trans hdist
        | error e => simp [h_spec] at happly₁
  align_sound := (by
    intro env env' w w' c c' ctx hrun hrun' _hout hmono
    have hctrl := ctx.control
    have h₁ := hrun
    have h₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid'.metadata ref).domain
    obtain ⟨_ha, hd, _hb, _, _⟩ := hctrl.lookup .here
    have hpub : (env.lookup (.there .here) : Int64) =
        env'.lookup (.there .here) :=
      hctrl.lookup (.there .here)
    dsimp only [mapInt64SeriesWithPubInt64DomainPrimImpl, RuleImpl] at h₁ h₂
    cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
    | none => simp [h_dom] at h₁
    | some sIn =>
        have h_dom' :
            ValueKind.domainSpec .int64 (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp only [h_dom] at h₁
        simp only [h_dom'] at h₂
        cases h_spec : outSpec (env.lookup (.there .here) : Int64) sIn with
        | ok sOut =>
            have h_spec' : outSpec (env'.lookup (.there .here) : Int64) sIn = .ok sOut := by
              rw [← hpub]; exact h_spec
            simp only [h_spec] at h₁
            simp only [h_spec'] at h₂
            simp only [Prod.mk.injEq] at h₁ h₂
            obtain ⟨hw, hc1⟩ := h₁
            obtain ⟨hw', hc2⟩ := h₂
            cases hw; cases hc1; cases hw'; cases hc2
            have h_records :
                (rawSeries (env.lookup (.there .here)) (env.lookup .here).value).toRawValues =
                (env.lookup .here).value.toRawValues.map
                  (ValueKind.liftProj .int64 .int64 (proj (env.lookup (.there .here)))) :=
              rawSeries_toRawValues (env.lookup (.there .here)) (env.lookup .here).value
                h_dom (hdomFn .here)
            have h_records' :
                (rawSeries (env'.lookup (.there .here)) (env'.lookup .here).value).toRawValues =
                (env'.lookup .here).value.toRawValues.map
                  (ValueKind.liftProj .int64 .int64 (proj (env.lookup (.there .here)))) := by
              rw [rawSeries_toRawValues (env'.lookup (.there .here)) (env'.lookup .here).value
                h_dom' (hdomFn' .here)]
              rw [← hpub]
            exact alignViewSidecarSeries ctx.sourceAlign .here .privSeries
              (ValueKind.liftProj .int64 .int64 (proj (env.lookup (.there .here))))
              rfl rfl
              (by simpa only [normalizeMappedRawSeries_toRawValues] using h_records)
              (by simpa only [normalizeMappedRawSeries_toRawValues] using h_records') hmono
              (series_lcsMap_or_noSourceBound (env.lookup .here) _ rfl rfl)
        | error e => simp [h_spec] at h₁)

/-! `addConst` / `subConst` use the narrow soundness helper above with an
    `outSpec` that dispatches on the input `ValueDomainSpec`. -/

/-- Soundness for `IntDomain.safeAddConst?`: if the shifted interval
    fits in the `Int64` range, then for every cell `x` satisfying the
    input interval, the shifted cell `x + k` (as `Int64`) lands in the
    output interval at the math level. -/
theorem IntDomain.safeAddConst?_sound {k : Int64} {d d' : IntDomain}
    (h : d.safeAddConst? k = some d') {x : Int64}
    (hx : d.contains x.toInt) : d'.contains (x + k).toInt := by
  by_cases hlo : d.lo?.isSome = true
  · by_cases hhi : d.hi?.isSome = true
    · by_cases hfit : Int64.minValue.toInt ≤ d.lo?.get hlo + k.toInt ∧
                       d.hi?.get hhi + k.toInt ≤ Int64.maxValue.toInt
      · -- All branches taken: extract d' = interval ...
        unfold IntDomain.safeAddConst? at h
        rw [dif_pos hlo, dif_pos hhi, if_pos hfit] at h
        obtain ⟨hfit1, hfit2⟩ := hfit
        have hlo_eq : d.lo? = some (d.lo?.get hlo) := (Option.some_get hlo).symm
        have hhi_eq : d.hi? = some (d.hi?.get hhi) := (Option.some_get hhi).symm
        have hlo_bound : d.lo?.get hlo ≤ x.toInt := hx.1 _ hlo_eq
        have hhi_bound : x.toInt ≤ d.hi?.get hhi := hx.2 _ hhi_eq
        have hin_lo : Int64.minValue.toInt ≤ x.toInt + k.toInt := by omega
        have hin_hi : x.toInt + k.toInt ≤ Int64.maxValue.toInt := by omega
        have hadd : (x + k).toInt = x.toInt + k.toInt :=
          Int64.toInt_add_of_in_range hin_lo hin_hi
        have hd' : d' = IntDomain.interval
            (d.lo?.get hlo + k.toInt) (d.hi?.get hhi + k.toInt)
            (by
              have := d.valid hlo_eq hhi_eq
              omega) :=
          (Option.some.inj h).symm
        rw [hd', hadd]
        refine (IntDomain.contains_interval (by
          have := d.valid hlo_eq hhi_eq
          omega)).mpr ?_
        exact ⟨by omega, by omega⟩
      · unfold IntDomain.safeAddConst? at h
        rw [dif_pos hlo, dif_pos hhi, if_neg hfit] at h
        cases h
    · unfold IntDomain.safeAddConst? at h
      rw [dif_pos hlo, dif_neg hhi] at h
      cases h
  · unfold IntDomain.safeAddConst? at h
    rw [dif_neg hlo] at h
    cases h

/-- Multiplication analogue of `IntDomain.safeAddConst?_sound`. Dispatches
    on the sign of `k.toInt`. -/
theorem IntDomain.safeMulConst?_sound {k : Int64} {d d' : IntDomain}
    (h : d.safeMulConst? k = some d') {x : Int64}
    (hx : d.contains x.toInt) : d'.contains (x * k).toInt := by
  by_cases hlo : d.lo?.isSome = true
  · by_cases hhi : d.hi?.isSome = true
    · unfold IntDomain.safeMulConst? at h
      rw [dif_pos hlo, dif_pos hhi] at h
      simp only at h
      -- Now h has the let-bindings unfolded; case on k.toInt sign
      have hlo_eq : d.lo? = some (d.lo?.get hlo) := (Option.some_get hlo).symm
      have hhi_eq : d.hi? = some (d.hi?.get hhi) := (Option.some_get hhi).symm
      have hlo_bound : d.lo?.get hlo ≤ x.toInt := hx.1 _ hlo_eq
      have hhi_bound : x.toInt ≤ d.hi?.get hhi := hx.2 _ hhi_eq
      set lo := d.lo?.get hlo
      set hi := d.hi?.get hhi
      by_cases hk0 : k.toInt = 0
      · rw [dif_pos hk0] at h
        have hd' : d' = IntDomain.interval 0 0 (le_refl _) :=
          (Option.some.inj h).symm
        rw [hd']
        have hxk : (x * k).toInt = 0 := by
          have hmul : x.toInt * k.toInt = 0 := by rw [hk0]; ring
          have hin_lo : Int64.minValue.toInt ≤ x.toInt * k.toInt := by
            rw [hmul]; decide
          have hin_hi : x.toInt * k.toInt ≤ Int64.maxValue.toInt := by
            rw [hmul]; decide
          rw [Int64.toInt_mul_of_in_range hin_lo hin_hi, hmul]
        rw [hxk]
        exact (IntDomain.contains_interval (le_refl _)).mpr ⟨le_refl _, le_refl _⟩
      · rw [dif_neg hk0] at h
        by_cases hkpos : 0 < k.toInt
        · rw [dif_pos hkpos] at h
          by_cases hfit : Int64.minValue.toInt ≤ lo * k.toInt ∧
                           hi * k.toInt ≤ Int64.maxValue.toInt
          · rw [if_pos hfit] at h
            obtain ⟨hfit_lo, hfit_hi⟩ := hfit
            have hlohi : lo ≤ hi := d.valid hlo_eq hhi_eq
            have hd' : d' = IntDomain.interval (lo * k.toInt) (hi * k.toInt) (by
              nlinarith) := (Option.some.inj h).symm
            have hin_lo : Int64.minValue.toInt ≤ x.toInt * k.toInt := by nlinarith
            have hin_hi : x.toInt * k.toInt ≤ Int64.maxValue.toInt := by nlinarith
            have hxk : (x * k).toInt = x.toInt * k.toInt :=
              Int64.toInt_mul_of_in_range hin_lo hin_hi
            rw [hd', hxk]
            refine (IntDomain.contains_interval (by nlinarith)).mpr ?_
            refine ⟨?_, ?_⟩ <;> nlinarith
          · rw [if_neg hfit] at h; cases h
        · rw [dif_neg hkpos] at h
          have hkneg : k.toInt < 0 := by omega
          by_cases hfit : Int64.minValue.toInt ≤ hi * k.toInt ∧
                           lo * k.toInt ≤ Int64.maxValue.toInt
          · rw [if_pos hfit] at h
            obtain ⟨hfit_lo, hfit_hi⟩ := hfit
            have hlohi : lo ≤ hi := d.valid hlo_eq hhi_eq
            have hd' : d' = IntDomain.interval (hi * k.toInt) (lo * k.toInt) (by
              nlinarith) := (Option.some.inj h).symm
            have hin_lo : Int64.minValue.toInt ≤ x.toInt * k.toInt := by nlinarith
            have hin_hi : x.toInt * k.toInt ≤ Int64.maxValue.toInt := by nlinarith
            have hxk : (x * k).toInt = x.toInt * k.toInt :=
              Int64.toInt_mul_of_in_range hin_lo hin_hi
            rw [hd', hxk]
            refine (IntDomain.contains_interval (by nlinarith)).mpr ?_
            refine ⟨?_, ?_⟩ <;> nlinarith
          · rw [if_neg hfit] at h; cases h
    · unfold IntDomain.safeMulConst? at h
      rw [dif_pos hlo, dif_neg hhi] at h
      cases h
  · unfold IntDomain.safeMulConst? at h
    rw [dif_neg hlo] at h
    cases h

/-- Subtraction analogue of `IntDomain.safeAddConst?_sound`. -/
theorem IntDomain.safeSubConst?_sound {k : Int64} {d d' : IntDomain}
    (h : d.safeSubConst? k = some d') {x : Int64}
    (hx : d.contains x.toInt) : d'.contains (x - k).toInt := by
  by_cases hlo : d.lo?.isSome = true
  · by_cases hhi : d.hi?.isSome = true
    · by_cases hfit : Int64.minValue.toInt ≤ d.lo?.get hlo - k.toInt ∧
                       d.hi?.get hhi - k.toInt ≤ Int64.maxValue.toInt
      · unfold IntDomain.safeSubConst? at h
        rw [dif_pos hlo, dif_pos hhi, if_pos hfit] at h
        obtain ⟨hfit1, hfit2⟩ := hfit
        have hlo_eq : d.lo? = some (d.lo?.get hlo) := (Option.some_get hlo).symm
        have hhi_eq : d.hi? = some (d.hi?.get hhi) := (Option.some_get hhi).symm
        have hlo_bound : d.lo?.get hlo ≤ x.toInt := hx.1 _ hlo_eq
        have hhi_bound : x.toInt ≤ d.hi?.get hhi := hx.2 _ hhi_eq
        have hin_lo : Int64.minValue.toInt ≤ x.toInt - k.toInt := by omega
        have hin_hi : x.toInt - k.toInt ≤ Int64.maxValue.toInt := by omega
        have hsub : (x - k).toInt = x.toInt - k.toInt :=
          Int64.toInt_sub_of_in_range hin_lo hin_hi
        have hd' : d' = IntDomain.interval
            (d.lo?.get hlo - k.toInt) (d.hi?.get hhi - k.toInt)
            (by
              have := d.valid hlo_eq hhi_eq
              omega) :=
          (Option.some.inj h).symm
        rw [hd', hsub]
        refine (IntDomain.contains_interval (by
          have := d.valid hlo_eq hhi_eq
          omega)).mpr ?_
        exact ⟨by omega, by omega⟩
      · unfold IntDomain.safeSubConst? at h
        rw [dif_pos hlo, dif_pos hhi, if_neg hfit] at h
        cases h
    · unfold IntDomain.safeSubConst? at h
      rw [dif_pos hlo, dif_neg hhi] at h
      cases h
  · unfold IntDomain.safeSubConst? at h
    rw [dif_neg hlo] at h
    cases h

theorem RawSeries.mapNullableUInt64ToFloatLabels_toRawValues_map (labels : List Float)
    {d : ValueDomain} {sIn : ValueDomainSpec .uint64} (s : RawSeries)
    (h_dom : ValueKind.nullableDomainSpec .uint64 d = some sIn)
    (hcheck : ValueDomain.checkColumn d s.values) :
    (s.mapNullableUInt64ToFloatLabels labels).toRawValues =
      s.toRawValues.map (mapNullableUInt64LabelsToFloat64RawValue labels) := by
  cases s with
  | mk vals idx name =>
  rw [RawSeries.mapNullableUInt64ToFloatLabels]
  cases d <;> simp [ValueKind.nullableDomainSpec] at h_dom
  case nullableUInt64 sSpec =>
    cases vals <;> simp [ValueDomain.checkColumn] at hcheck ⊢
    rename_i xs
    have hcell : ∀ x : Option UInt64,
        RawSeriesValues.nullableCell RawValue.float64
            (Option.map (SeriesPrim.labelFloatBits labels) x) =
          mapNullableUInt64LabelsToFloat64RawValue labels
            (RawSeriesValues.nullableCell RawValue.uint64 x) := by
      intro x
      cases x <;> rfl
    simp [RawSeriesValues.toRawValues,
      mapNullableUInt64LabelsToFloat64RawValue, List.map_map, Function.comp_def,
      hcell]

theorem mapNullableUInt64LabelsToFloat64_checkColumn (labels : List Float)
    (hlabels : FloatLabelsGuard labels) (xs : List (Option UInt64)) :
    ValueDomain.checkColumn
      (.nullableFloat64
        (.categorical { categories := labels.map floatBits,
                        nodup := hlabels.nodup }))
      (.nullableFloat64 (xs.map (fun x =>
        x.map (SeriesPrim.labelFloatBits labels)))) := by
  intro x hx y hy
  rcases List.mem_map.mp hx with ⟨x0, _hx0, rfl⟩
  cases x0 with
  | none => simp at hy
  | some z =>
      simp at hy
      subst y
      exact SeriesPrim.labelFloatBits_mem z hlabels.nonempty

theorem mapNullableUInt64LabelsToFloat64_allFinite (labels : List Float)
    (hlabels : FloatLabelsGuard labels) (xs : List (Option UInt64)) :
    RawSeriesValues.AllFinite
      (.nullableFloat64 (xs.map (fun x =>
        x.map (SeriesPrim.labelFloatBits labels)))) := by
  intro x hx y hy
  rcases List.mem_map.mp hx with ⟨x0, _hx0, rfl⟩
  cases x0 with
  | none => simp at hy
  | some z =>
      simp at hy
      subst y
      rcases List.mem_map.mp
          (SeriesPrim.labelFloatBits_mem z hlabels.nonempty) with
        ⟨f, hf, hfx⟩
      dsimp only [floatOfBits]
      rw [← hfx]
      exact hlabels.finite f hf

theorem mapNullableUInt64LabelsToFloat64OutDomain_eq {labels : List Float}
    (h₁ h₂ : FloatLabelsGuard labels) :
    mapNullableUInt64LabelsToFloat64OutDomain labels h₁ =
      mapNullableUInt64LabelsToFloat64OutDomain labels h₂ := by
  unfold mapNullableUInt64LabelsToFloat64OutDomain
  congr

theorem mapNullableUInt64LabelsToFloat64OutDomain_eq_of_labels_eq
    {labels labels' : List Float} (hlabels : labels = labels')
    (h₁ : FloatLabelsGuard labels) (h₂ : FloatLabelsGuard labels') :
    mapNullableUInt64LabelsToFloat64OutDomain labels h₁ =
      mapNullableUInt64LabelsToFloat64OutDomain labels' h₂ := by
  cases hlabels
  exact mapNullableUInt64LabelsToFloat64OutDomain_eq _ _

def mapNullableUInt64LabelsToFloat64SeriesRuleSound :
    RuleSoundness mapNullableUInt64LabelsToFloat64SeriesImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨ha, hd, hb, hmax, hu⟩ := hctrl.lookup .here
    have hpub : (env.lookup (.there .here) : List Float) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have hboundOpt := PrivSeries.ControlRel.boundOpt_eq (hctrl.lookup .here)
    dsimp only [mapNullableUInt64LabelsToFloat64SeriesImpl, RuleImpl]
    cases h_dom : ValueKind.nullableDomainSpec .uint64 (env.lookup .here).domain with
    | none =>
        have h_dom' :
            ValueKind.nullableDomainSpec .uint64 (env'.lookup .here).domain = none := by
          rw [← hd]; exact h_dom
        simp [h_dom', ResultControlRel]
    | some sIn =>
        have h_dom' :
            ValueKind.nullableDomainSpec .uint64 (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        by_cases hg : FloatLabelsGuard (env.lookup (.there .here) : List Float)
        · have hg' : FloatLabelsGuard (env'.lookup (.there .here) : List Float) := by
            rw [← hpub]
            exact hg
          simp only [ h_dom']
          rw [dif_pos hg, dif_pos hg']
          simp only [ResultControlRel, ControlRel, PrivSeries.ControlRel]
          refine ⟨ha, ?_, hboundOpt, hmax, trivial⟩
          exact mapNullableUInt64LabelsToFloat64OutDomain_eq_of_labels_eq hpub _ _
        · have hg' : ¬ FloatLabelsGuard (env'.lookup (.there .here) : List Float) := by
            rw [← hpub]
            exact hg
          simp [ h_dom',  hg', ResultControlRel, hpub]
  )
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine ⟨?_, ?_, ?_, ?_⟩
    · dsimp only [mapNullableUInt64LabelsToFloat64SeriesImpl, RuleImpl] at h_apply
      cases h_dom : ValueKind.nullableDomainSpec .uint64 (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply
          · rename_i hguard
            simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply
            subst hw
            exact normalizeMappedRawSeries_valid _ _ (envVal.metadata .here |>.shape)
          · simp at h_apply
    · dsimp only [mapNullableUInt64LabelsToFloat64SeriesImpl, RuleImpl] at h_apply
      cases h_dom : ValueKind.nullableDomainSpec .uint64 (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply
          · rename_i hguard
            simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply
            subst hw
            show ValueDomain.checkColumn _ _
            simp only [normalizeMappedRawSeries_values]
            rw [RawSeries.mapNullableUInt64ToFloatLabels]
            exact mapNullableUInt64LabelsToFloat64_checkColumn
              (env.lookup (.there .here)) hguard
              (env.lookup .here).value.values.toNullableUInt64List
          · simp at h_apply
    · dsimp only [mapNullableUInt64LabelsToFloat64SeriesImpl, RuleImpl] at h_apply
      cases h_dom : ValueKind.nullableDomainSpec .uint64 (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply
          · rename_i hguard
            simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply
            subst hw
            have hsize : recordsCappedBy (env.lookup .here).maxRecords
                (env.lookup .here).value.toRawValues := (envVal.metadata .here).size
            have hcheck : ValueDomain.checkColumn (env.lookup .here).domain
                (env.lookup .here).value.values := (envVal.metadata .here).domain
            show recordsCappedBy (env.lookup .here).maxRecords _
            cases hmr : (env.lookup .here).maxRecords with
            | none => trivial
            | some N =>
                rw [hmr] at hsize
                simp only [recordsCappedBy] at hsize ⊢
                simp only [normalizeMappedRawSeries_toRawValues]
                rw [RawSeries.mapNullableUInt64ToFloatLabels_toRawValues_map
                  (env.lookup (.there .here)) (env.lookup .here).value h_dom hcheck,
                  List.length_map]
                exact hsize
          · simp at h_apply
    · dsimp only [mapNullableUInt64LabelsToFloat64SeriesImpl, RuleImpl] at h_apply
      cases h_dom : ValueKind.nullableDomainSpec .uint64 (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply
          · rename_i hguard
            simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply
            subst hw
            show RawSeriesValues.AllFinite _
            simp only [normalizeMappedRawSeries_values]
            rw [RawSeries.mapNullableUInt64ToFloatLabels]
            exact mapNullableUInt64LabelsToFloat64_allFinite
              (env.lookup (.there .here)) hguard
              (env.lookup .here).value.values.toNullableUInt64List
          · simp at h_apply
  bound_sound := by
    intro env env' w w' c c' ctx hrun hrun' hout
    have hctrl := ctx.control
    have happly₁ := hrun
    have happly₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid'.metadata ref).domain
    obtain ⟨_ha, hd, _, _, _⟩ := hctrl.lookup .here
    have hpub : (env.lookup (.there .here) : List Float) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    dsimp only [mapNullableUInt64LabelsToFloat64SeriesImpl, RuleImpl] at happly₁ happly₂
    cases h_dom : ValueKind.nullableDomainSpec .uint64 (env.lookup .here).domain with
    | none => simp [h_dom] at happly₁
    | some sIn =>
        have h_dom' :
            ValueKind.nullableDomainSpec .uint64 (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp only [h_dom] at happly₁
        simp only [h_dom'] at happly₂
        split at happly₁
        · rename_i hguard
          have hguard' : FloatLabelsGuard (env'.lookup (.there .here) : List Float) := by
            rw [← hpub]
            exact hguard
          simp only [hguard', dite_true] at happly₂
          simp only [Prod.mk.injEq] at happly₁ happly₂
          obtain ⟨hw, _⟩ := happly₁
          obtain ⟨hw', _⟩ := happly₂
          cases hw
          cases hw'
          have hdist := PrivSeries.boundRel_lcs_dist_le_boundOpt
            (ctx.bound.boundRel .here)
          refine ⟨PrivSeries.ControlRel.bound_eq hout, ?_⟩
          cases hb : (env.lookup .here).boundOpt with
          | none => simp only
          | some n =>
              rw [hb] at hdist
              simp only
              simp only [normalizeMappedRawSeries_toRawValues]
              rw [RawSeries.mapNullableUInt64ToFloatLabels_toRawValues_map
                    (env.lookup (.there .here)) (env.lookup .here).value
                    h_dom (hdomFn .here),
                  RawSeries.mapNullableUInt64ToFloatLabels_toRawValues_map
                    (env'.lookup (.there .here)) (env'.lookup .here).value
                    h_dom' (hdomFn' .here)]
              rw [← hpub]
              exact (lcsDist_map_le _ _ _).trans hdist
        · simp at happly₁
  align_sound := by
    intro env env' w w' c c' ctx hrun hrun' _hout hmono
    have hctrl := ctx.control
    have h₁ := hrun
    have h₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid'.metadata ref).domain
    obtain ⟨_ha, hd, _hb, _, _⟩ := hctrl.lookup .here
    have hpub : (env.lookup (.there .here) : List Float) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    dsimp only [mapNullableUInt64LabelsToFloat64SeriesImpl, RuleImpl] at h₁ h₂
    cases h_dom : ValueKind.nullableDomainSpec .uint64 (env.lookup .here).domain with
    | none => simp [h_dom] at h₁
    | some sIn =>
        have h_dom' :
            ValueKind.nullableDomainSpec .uint64 (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp only [h_dom] at h₁
        simp only [h_dom'] at h₂
        split at h₁
        · rename_i hguard
          have hguard' : FloatLabelsGuard (env'.lookup (.there .here) : List Float) := by
            rw [← hpub]
            exact hguard
          simp only [hguard', dite_true] at h₂
          simp only [Prod.mk.injEq] at h₁ h₂
          obtain ⟨hw, hc1⟩ := h₁
          obtain ⟨hw', hc2⟩ := h₂
          cases hw
          cases hc1
          cases hw'
          cases hc2
          have h_records :
              ((env.lookup .here).value.mapNullableUInt64ToFloatLabels
                  (env.lookup (.there .here))).toRawValues =
                (env.lookup .here).value.toRawValues.map
                  (mapNullableUInt64LabelsToFloat64RawValue
                    (env.lookup (.there .here))) :=
            RawSeries.mapNullableUInt64ToFloatLabels_toRawValues_map
              (env.lookup (.there .here)) (env.lookup .here).value h_dom
              (hdomFn .here)
          have h_records' :
              ((env'.lookup .here).value.mapNullableUInt64ToFloatLabels
                  (env'.lookup (.there .here))).toRawValues =
                (env'.lookup .here).value.toRawValues.map
                  (mapNullableUInt64LabelsToFloat64RawValue
                    (env.lookup (.there .here))) := by
            rw [RawSeries.mapNullableUInt64ToFloatLabels_toRawValues_map
              (env'.lookup (.there .here)) (env'.lookup .here).value h_dom'
              (hdomFn' .here)]
            rw [← hpub]
          exact alignViewSidecarSeries ctx.sourceAlign .here .privSeries
            (mapNullableUInt64LabelsToFloat64RawValue (env.lookup (.there .here)))
            rfl rfl
            (by simpa only [normalizeMappedRawSeries_toRawValues] using h_records)
            (by simpa only [normalizeMappedRawSeries_toRawValues] using h_records') hmono
            (series_lcsMap_or_noSourceBound (env.lookup .here) _ rfl rfl)
        · simp at h₁

def sumInt64SeriesRuleSound : RuleSoundness sumInt64SeriesImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    have hctrl := ctx.control
    obtain ⟨_, hdom, hb, hmax, hu⟩ := hctrl.lookup .here
    have hM_eq := hmax
    have hC_eq := hdom
    have hB_eq := PrivSeries.ControlRel.boundOpt_eq (hctrl.lookup .here)
    dsimp only [sumInt64SeriesImpl, RuleImpl, PrivSeries.finiteBound]
    rw [hM_eq, hC_eq, hB_eq]
    -- Goal is now ResultControlRel on identical match expressions
    show ResultControlRel _ _ _
    cases hM : (env'.lookup .here).maxRecords with
    | none =>
      cases hC : (env'.lookup .here).domain.intMaxAbs? with
      | none =>
        cases hB : (env'.lookup .here).boundOpt with
        | none => simp [ResultControlRel]
        | some B => simp [ResultControlRel]
      | some C =>
        cases hB : (env'.lookup .here).boundOpt with
        | none => simp [ResultControlRel]
        | some B => simp [ResultControlRel]
    | some N =>
      cases hC : (env'.lookup .here).domain.intMaxAbs? with
      | none =>
        cases hB : (env'.lookup .here).boundOpt with
        | none => simp [ResultControlRel]
        | some B => simp [ResultControlRel]
      | some C =>
        cases hB : (env'.lookup .here).boundOpt with
        | none => simp [ResultControlRel]
        | some B =>
          simp only
          by_cases hfit : N * C ≤ Int64.maxValue.toNatClampNeg
          · simp [ResultControlRel, hfit, ControlRel]
          · simp [ResultControlRel, hfit]
  )
  metadata_sound := fun _ _ => trivial
  bound_sound := by
    intro env env' w w' c c' ctx hrun hrun' hout
    have hctrl := ctx.control
    have happly₁ := hrun
    have happly₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (ctx.valid'.metadata ref).domain
    obtain ⟨_ha, hdom_eq, hb_eq, hmax_eq, hu_eq⟩ := hctrl.lookup .here
    dsimp only [sumInt64SeriesImpl, RuleImpl] at happly₁ happly₂
    cases hM : (env.lookup .here).maxRecords with
    | none =>
      simp only [hM, PrivSeries.finiteBound] at happly₁
      cases hB : (env.lookup .here).boundOpt with
      | none => simp [requireBound, hB] at happly₁
      | some B => simp [requireBound, hB] at happly₁
    | some N =>
      have hM' : (env'.lookup .here).maxRecords = some N := by
        rw [← hmax_eq]; exact hM
      cases hC : (env.lookup .here).domain.intMaxAbs? with
      | none =>
        simp only [hM, hC, PrivSeries.finiteBound] at happly₁
        cases hB : (env.lookup .here).boundOpt with
        | none => simp [requireBound, hB] at happly₁
        | some B => simp [requireBound, hB] at happly₁
      | some C =>
        have hC' : (env'.lookup .here).domain.intMaxAbs? = some C := by
          rw [← hdom_eq]; exact hC
        cases hBopt : (env.lookup .here).boundOpt with
        | none =>
          simp [hM, hC, hBopt, PrivSeries.finiteBound, requireBound] at happly₁
        | some B =>
          have hBopt' : (env'.lookup .here).boundOpt = some B := by
            have hbo := PrivSeries.ControlRel.boundOpt_eq (hctrl.lookup .here)
            rw [← hbo]; exact hBopt
          by_cases hfit : N * C ≤ Int64.maxValue.toNatClampNeg
          case neg =>
            simp [hM, hC, hBopt, PrivSeries.finiteBound, requireBound, hfit] at happly₁
          case pos =>
          simp [hM, hC, hBopt, PrivSeries.finiteBound, requireBound, hfit] at happly₁
          simp [hM', hC', hBopt', PrivSeries.finiteBound, requireBound, hfit] at happly₂
          obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
          cases hw; cases hw'
          have hdist := PrivSeries.boundRel_lcs_dist_le_boundOpt
            (ctx.bound.boundRel .here)
          rw [hBopt] at hdist
          -- hdist : Metric.lcs.dist v.toRawValues v'.toRawValues ≤ B
          obtain ⟨d, hd_eq, hdC⟩ := ValueDomain.intMaxAbs?_eq_some hC
          have hd_eq' : (env'.lookup .here).domain = .int64 (.intRange d) := by
            rw [← hdom_eq]; exact hd_eq
          obtain ⟨lo, hi, hlo, hhi, hCeq⟩ : ∃ lo hi, d.lo? = some lo ∧ d.hi? = some hi ∧
              C = max lo.natAbs hi.natAbs := by
            unfold IntDomain.maxAbs? at hdC
            cases hlo : d.lo? with
            | none => simp [hlo] at hdC
            | some lo => cases hhi : d.hi? with
              | none => simp [hlo, hhi] at hdC
              | some hi => simp [hlo, hhi] at hdC; exact ⟨lo, hi, rfl, rfl, hdC.symm⟩
          have hle : lo ≤ hi := d.valid hlo hhi
          have hdv := hdomFn .here
          have hdv' := hdomFn' .here
          simp only [MetadataComponent.DomainValid, MetadataComponent.DomainValid, PrivSeries.DomainValid] at hdv hdv'
          rw [hd_eq] at hdv; rw [hd_eq'] at hdv'
          rcases hval : (env.lookup .here).value with xs | _ | _
          all_goals rcases hval' : (env'.lookup .here).value with xs' | _ | _
          all_goals first
            | (rw [hval] at hdv; exact hdv.elim)
            | (rw [hval'] at hdv'; exact hdv'.elim)
            | skip
          rw [hval] at hdv; rw [hval'] at hdv'
          refine ⟨hout, ?_⟩
          have htoR : (env.lookup .here).value.toRawValues = xs.map RawValue.int64 := by
            rw [hval]; rfl
          have htoR' : (env'.lookup .here).value.toRawValues = xs'.map RawValue.int64 := by
            rw [hval']; rfl
          have hdist_int : Metric.lcs.dist (xs.map Int64.toInt) (xs'.map Int64.toInt)
              ≤ B := by
            have h1 : xs.map Int64.toInt = (xs.map RawValue.int64).map RawValue.toInt := by
              rw [List.map_map]; rfl
            have h2 : xs'.map Int64.toInt = (xs'.map RawValue.int64).map RawValue.toInt := by
              rw [List.map_map]; rfl
            rw [h1, h2, ← htoR, ← htoR']
            exact (lcsDist_map_le _ _ _).trans hdist
          have hclamp_eq : (xs.map Int64.toInt).map (clampInt lo hi) = xs.map Int64.toInt :=
            map_clamp_eq_self_of_contains d hlo hhi (xs.map Int64.toInt)
              (fun y hy => by
                rcases List.mem_map.mp hy with ⟨x, hx, rfl⟩
                exact hdv x hx)
          have hclamp_eq' : (xs'.map Int64.toInt).map (clampInt lo hi) = xs'.map Int64.toInt :=
            map_clamp_eq_self_of_contains d hlo hhi (xs'.map Int64.toInt)
              (fun y hy => by
                rcases List.mem_map.mp hy with ⟨x, hx, rfl⟩
                exact hdv' x hx)
          have hclamp_dist :=
            clampSum_dist_le (xs.map Int64.toInt) (xs'.map Int64.toInt) lo hi hle
          rw [hclamp_eq, hclamp_eq'] at hclamp_dist
          simp only [ SeriesPrim.fastSumInt64, hCeq]
          exact hclamp_dist.trans (Nat.mul_le_mul_right _ hdist_int)
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono


end PrivJail
