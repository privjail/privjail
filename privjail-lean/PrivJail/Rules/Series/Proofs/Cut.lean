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

import PrivJail.Rules.Series.Proofs
import PrivJail.Rules.Series.Impls.Cut
import PrivJail.Raw.Pandas.Proofs.Model

noncomputable section

namespace PrivJail

theorem mem_uint64RangeCategoryDomain_of_lt {n : ℕ} {hn : n ≤ UInt64.size}
    {x : UInt64} (hx : x.toNat < n) :
    x ∈ (uint64RangeCategoryDomain n hn).categories := by
  unfold uint64RangeCategoryDomain
  change x ∈ (List.range n).map UInt64.ofNat
  rw [← UInt64.ofNat_toNat (x := x)]
  rw [List.mem_map]
  exact ⟨x.toNat, List.mem_range.mpr hx, rfl⟩

theorem mem_uint64RangeCategoryDomain_of_nat_lt {n m : ℕ} {hn : n ≤ UInt64.size}
    (hm : m < n) :
    UInt64.ofNat m ∈ (uint64RangeCategoryDomain n hn).categories := by
  unfold uint64RangeCategoryDomain
  rw [List.mem_map]
  exact ⟨m, List.mem_range.mpr hm, rfl⟩

theorem cutIntNullableLabel_mem {lo width : Int64} {nbins : Int}
    (hguard : CutNullableInt64Guard lo width nbins) (x : Int64) (y : UInt64)
    (hlabel : SeriesPrim.cutIntNullableLabel lo width nbins x = some y) :
    y ∈ (uint64RangeCategoryDomain nbins.toNat (by
      simpa [uint64SizeNat] using hguard.2.1)).categories := by
  have hlabel' :
      SeriesPrim.cutIntBinsLabel (SeriesPrim.equalWidthIntBins lo width nbins) x = some y := by
    simpa [SeriesPrim.cutIntNullableLabel] using hlabel
  have hbound := SeriesPrim.cutIntBinsLabel_bound
    (nbins := nbins.toNat)
    (bins := SeriesPrim.equalWidthIntBins lo width nbins)
    (by simp [SeriesPrim.equalWidthIntBins]) x y hlabel'
  rcases hbound with ⟨i, hy, hi⟩
  rw [hy]
  exact mem_uint64RangeCategoryDomain_of_nat_lt (hn := hguard.2.1) hi

theorem RawSeries.cutIntNullable_toRawValues_map (lo width : Int64) (nbins : Int)
    {d : ValueDomain} {sIn : ValueDomainSpec .int64} (s : RawSeries)
    (h_dom : ValueKind.domainSpec .int64 d = some sIn)
    (hcheck : ValueDomain.checkColumn d s.values) :
    (s.cutIntNullable lo width nbins).toRawValues =
      s.toRawValues.map (cutNullableInt64RawValue lo width nbins) := by
  cases s with
  | mk vals idx name =>
  rw [RawSeries.cutIntNullable_toRawValues]
  cases d <;> simp [ValueKind.domainSpec] at h_dom
  case int64 sSpec =>
    cases vals <;> simp [ValueDomain.checkColumn] at hcheck
    simp [RawSeriesValues.toRawValues, RawSeriesValues.toInt64List,
      cutNullableInt64RawValue, List.map_map, Function.comp_def]

/-- Soundness of nullable integer binning, including missing values for
    cells outside the public bin interval. -/
def cutNullableInt64SeriesRuleSound :
    RuleSoundness cutNullableInt64SeriesImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    have hctrl := ctx.control
    obtain ⟨ha, hd, hb, hmax, hu⟩ := hctrl.lookup .here
    have hlo : (env.lookup (.there .here) : Int64) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have hwidth : (env.lookup (.there (.there .here)) : Int64) =
        env'.lookup (.there (.there .here)) := hctrl.lookup (.there (.there .here))
    have hnbins : (env.lookup (.there (.there (.there .here))) : Int) =
        env'.lookup (.there (.there (.there .here))) :=
      hctrl.lookup (.there (.there (.there .here)))
    have hboundOpt := PrivSeries.ControlRel.boundOpt_eq (hctrl.lookup .here)
    dsimp only [cutNullableInt64SeriesImpl, RuleImpl]
    cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
    | none =>
        have h_dom' : ValueKind.domainSpec .int64 (env'.lookup .here).domain = none := by
          rw [← hd]; exact h_dom
        simp [h_dom', ResultControlRel]
    | some sIn =>
        have h_dom' :
            ValueKind.domainSpec .int64 (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        have hsafe_eq :
            cutNullableInt64InputFloat64Safe sIn
                (env.lookup (.there .here))
                (env.lookup (.there (.there .here)))
                (env.lookup (.there (.there (.there .here)))) =
              cutNullableInt64InputFloat64Safe sIn
                (env'.lookup (.there .here))
                (env'.lookup (.there (.there .here)))
                (env'.lookup (.there (.there (.there .here)))) := by
          rw [hlo, hwidth, hnbins]
        simp only [h_dom']
        by_cases hg : CutNullableInt64Guard
            (env.lookup (.there .here))
            (env.lookup (.there (.there .here)))
            (env.lookup (.there (.there (.there .here))))
        · have hg' : CutNullableInt64Guard
              (env'.lookup (.there .here))
              (env'.lookup (.there (.there .here)))
              (env'.lookup (.there (.there (.there .here)))) := by
            rw [← hlo, ← hwidth, ← hnbins]
            exact hg
          by_cases hsafe : cutNullableInt64InputFloat64Safe sIn
                (env.lookup (.there .here))
                (env.lookup (.there (.there .here)))
                (env.lookup (.there (.there (.there .here)))) = true
          · have hsafe' : cutNullableInt64InputFloat64Safe sIn
                  (env'.lookup (.there .here))
                  (env'.lookup (.there (.there .here)))
                  (env'.lookup (.there (.there (.there .here)))) = true := by
              rw [← hsafe_eq]
              exact hsafe
            simp only [dif_pos hsafe, dif_pos hsafe', dif_pos hg, dif_pos hg']
            simp only [ResultControlRel, ControlRel, PrivSeries.ControlRel]
            refine ⟨ha, ?_, hboundOpt, hmax, trivial⟩
            rw [hnbins]
          · have hsafe' : ¬ (cutNullableInt64InputFloat64Safe sIn
                  (env'.lookup (.there .here))
                  (env'.lookup (.there (.there .here)))
                  (env'.lookup (.there (.there (.there .here)))) = true) := by
              intro h
              apply hsafe
              rw [hsafe_eq]
              exact h
            simp only [dif_neg hsafe, dif_neg hsafe', ResultControlRel]
        · have hg' : ¬ CutNullableInt64Guard
              (env'.lookup (.there .here))
              (env'.lookup (.there (.there .here)))
              (env'.lookup (.there (.there (.there .here)))) := by
            rw [← hlo, ← hwidth, ← hnbins]
            exact hg
          by_cases hsafe : cutNullableInt64InputFloat64Safe sIn
                (env.lookup (.there .here))
                (env.lookup (.there (.there .here)))
                (env.lookup (.there (.there (.there .here)))) = true
          · have hsafe' : cutNullableInt64InputFloat64Safe sIn
                  (env'.lookup (.there .here))
                  (env'.lookup (.there (.there .here)))
                  (env'.lookup (.there (.there (.there .here)))) = true := by
              rw [← hsafe_eq]
              exact hsafe
            simp only [dif_pos hsafe, dif_pos hsafe', dif_neg hg, dif_neg hg',
              ResultControlRel]
          · have hsafe' : ¬ (cutNullableInt64InputFloat64Safe sIn
                  (env'.lookup (.there .here))
                  (env'.lookup (.there (.there .here)))
                  (env'.lookup (.there (.there (.there .here)))) = true) := by
              intro h
              apply hsafe
              rw [hsafe_eq]
              exact h
            simp only [dif_neg hsafe, dif_neg hsafe', ResultControlRel]
            )
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine ⟨?_, ?_, ?_, ?_⟩
    · dsimp only [cutNullableInt64SeriesImpl, RuleImpl] at h_apply
      cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply
          · rename_i _hsafe
            split at h_apply
            · rename_i _hguard
              simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
              obtain ⟨hw, _⟩ := h_apply
              subst hw
              change RawSeries.Valid _
              have hshape : RawSeries.Valid (env.lookup .here).value :=
                (envVal.metadata .here).shape
              have hdomain : (env.lookup .here).domain = .int64 sIn :=
                ValueKind.mkDomain_of_domainSpec h_dom
              have hcheck : ValueDomain.checkColumn
                  (env.lookup .here).domain (env.lookup .here).value.values :=
                (envVal.metadata .here).domain
              rw [hdomain] at hcheck
              have hvalues :
                  (env.lookup .here).value.values =
                    .int64 (env.lookup .here).value.values.toInt64List := by
                cases hv : (env.lookup .here).value.values <;>
                  simp [hv, ValueDomain.checkColumn] at hcheck ⊢
              have hvalidOut : RawSeries.Valid
                  (RawSeries.cutIntNullable
                    (env.lookup (.there .here))
                    (env.lookup (.there (.there .here)))
                    (env.lookup (.there (.there (.there .here))))
                    (env.lookup .here).value) := by
                unfold RawSeries.Valid
                dsimp [RawSeries.cutIntNullable, RawSeries.cutIntNullableBins]
                rcases hshape with hidx | hlen
                · left
                  exact hidx
                · right
                  rw [hlen, hvalues]
                  simp
              exact hvalidOut
            · simp at h_apply
          · simp at h_apply
    · dsimp only [cutNullableInt64SeriesImpl, RuleImpl] at h_apply
      cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          have hguard : CutNullableInt64Guard
              (env.lookup (.there .here))
              (env.lookup (.there (.there .here)))
              (env.lookup (.there (.there (.there .here)))) := by
            by_contra hbad
            simp [hbad] at h_apply
          simp at h_apply
          split at h_apply
          · rename_i _hsafe
            simp only [Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply
            subst hw
            show ValueDomain.checkColumn _ _
            rw [RawSeries.cutIntNullable_values]
            simp [ ValueDomain.checkColumn]
            intro x hx y hy
            have hmin :
                min (env.lookup (.there (.there (.there .here)))).toNat
                    uint64SizeNat =
                  (env.lookup (.there (.there (.there .here)))).toNat :=
              Nat.min_eq_left hguard.2.1
            simpa [hmin] using cutIntNullableLabel_mem hguard x y hy
          · simp at h_apply
    · dsimp only [cutNullableInt64SeriesImpl, RuleImpl] at h_apply
      cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          have hguard : CutNullableInt64Guard
              (env.lookup (.there .here))
              (env.lookup (.there (.there .here)))
              (env.lookup (.there (.there (.there .here)))) := by
            by_contra hbad
            simp [hbad] at h_apply
          simp at h_apply
          split at h_apply
          · rename_i _hsafe
            simp only [Result.ok.injEq] at h_apply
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
                rw [RawSeries.cutIntNullable_toRawValues_map
                  (env.lookup (.there .here))
                  (env.lookup (.there (.there .here)))
                  (env.lookup (.there (.there (.there .here))))
                  (env.lookup .here).value h_dom hcheck, List.length_map]
                exact hsize
          · simp at h_apply
    · dsimp only [cutNullableInt64SeriesImpl, RuleImpl] at h_apply
      cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          have hguard : CutNullableInt64Guard
              (env.lookup (.there .here))
              (env.lookup (.there (.there .here)))
              (env.lookup (.there (.there (.there .here)))) := by
            by_contra hbad
            simp [hbad] at h_apply
          simp at h_apply
          split at h_apply
          · rename_i _hsafe
            simp only [Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply
            subst hw
            show RawSeriesValues.AllFinite _
            rw [RawSeries.cutIntNullable_values]
            trivial
          · simp at h_apply
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have hctrl := hinv.control
    have happly₁ := hrun
    have happly₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (hinv.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (hinv.valid'.metadata ref).domain
    obtain ⟨_ha, hd, _, _, _⟩ := hctrl.lookup .here
    have hlo : (env.lookup (.there .here) : Int64) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have hwidth : (env.lookup (.there (.there .here)) : Int64) =
        env'.lookup (.there (.there .here)) := hctrl.lookup (.there (.there .here))
    have hnbins : (env.lookup (.there (.there (.there .here))) : Int) =
        env'.lookup (.there (.there (.there .here))) :=
      hctrl.lookup (.there (.there (.there .here)))
    dsimp only [cutNullableInt64SeriesImpl, RuleImpl] at happly₁ happly₂
    cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
    | none => simp [h_dom] at happly₁
    | some sIn =>
        have h_dom' :
            ValueKind.domainSpec .int64 (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp only [h_dom] at happly₁
        simp only [h_dom'] at happly₂
        split at happly₁
        · rename_i hsafe
          split at happly₁
          · rename_i hguard
            have hsafe' : cutNullableInt64InputFloat64Safe sIn
                  (env'.lookup (.there .here))
                  (env'.lookup (.there (.there .here)))
                  (env'.lookup (.there (.there (.there .here)))) = true := by
              have hsafe_eq :
                  cutNullableInt64InputFloat64Safe sIn
                      (env.lookup (.there .here))
                      (env.lookup (.there (.there .here)))
                      (env.lookup (.there (.there (.there .here)))) =
                    cutNullableInt64InputFloat64Safe sIn
                      (env'.lookup (.there .here))
                      (env'.lookup (.there (.there .here)))
                      (env'.lookup (.there (.there (.there .here)))) := by
                rw [hlo, hwidth, hnbins]
              rw [← hsafe_eq]
              exact hsafe
            have hguard' : CutNullableInt64Guard
                (env'.lookup (.there .here))
                (env'.lookup (.there (.there .here)))
                (env'.lookup (.there (.there (.there .here)))) := by
              rw [← hlo, ← hwidth, ← hnbins]
              exact hguard
            rw [dif_pos hsafe', dif_pos hguard'] at happly₂
            simp only [Prod.mk.injEq] at happly₁ happly₂
            obtain ⟨hw, _⟩ := happly₁
            obtain ⟨hw', _⟩ := happly₂
            cases hw
            cases hw'
            have hdist := PrivSeries.boundRel_lcs_dist_le_boundOpt
              (hinv.bound.boundRel .here)
            refine ⟨PrivSeries.ControlRel.bound_eq hout, ?_⟩
            cases hb : (env.lookup .here).boundOpt with
            | none => simp only
            | some n =>
                rw [hb] at hdist
                simp only
                rw [RawSeries.cutIntNullable_toRawValues_map
                      (env.lookup (.there .here))
                      (env.lookup (.there (.there .here)))
                      (env.lookup (.there (.there (.there .here))))
                      (env.lookup .here).value h_dom (hdomFn .here),
                    RawSeries.cutIntNullable_toRawValues_map
                      (env'.lookup (.there .here))
                      (env'.lookup (.there (.there .here)))
                      (env'.lookup (.there (.there (.there .here))))
                      (env'.lookup .here).value h_dom' (hdomFn' .here)]
                rw [← hlo, ← hwidth, ← hnbins]
                exact (lcsDist_map_le _ _ _).trans hdist
          · simp at happly₁
        · simp at happly₁
  align_sound := by
    intro env env' w w' k k' hinv hrun hrun' _hout hmono
    have hctrl := hinv.control
    have h₁ := hrun
    have h₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (hinv.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (hinv.valid'.metadata ref).domain
    obtain ⟨_ha, hd, _hb, _, _⟩ := hctrl.lookup .here
    have hlo : (env.lookup (.there .here) : Int64) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have hwidth : (env.lookup (.there (.there .here)) : Int64) =
        env'.lookup (.there (.there .here)) := hctrl.lookup (.there (.there .here))
    have hnbins : (env.lookup (.there (.there (.there .here))) : Int) =
        env'.lookup (.there (.there (.there .here))) :=
      hctrl.lookup (.there (.there (.there .here)))
    dsimp only [cutNullableInt64SeriesImpl, RuleImpl] at h₁ h₂
    cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
    | none => simp [h_dom] at h₁
    | some sIn =>
        have h_dom' :
            ValueKind.domainSpec .int64 (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp only [h_dom] at h₁
        simp only [h_dom'] at h₂
        split at h₁
        · rename_i hsafe
          split at h₁
          · rename_i hguard
            have hsafe' : cutNullableInt64InputFloat64Safe sIn
                  (env'.lookup (.there .here))
                  (env'.lookup (.there (.there .here)))
                  (env'.lookup (.there (.there (.there .here)))) = true := by
              have hsafe_eq :
                  cutNullableInt64InputFloat64Safe sIn
                      (env.lookup (.there .here))
                      (env.lookup (.there (.there .here)))
                      (env.lookup (.there (.there (.there .here)))) =
                    cutNullableInt64InputFloat64Safe sIn
                      (env'.lookup (.there .here))
                      (env'.lookup (.there (.there .here)))
                      (env'.lookup (.there (.there (.there .here)))) := by
                rw [hlo, hwidth, hnbins]
              rw [← hsafe_eq]
              exact hsafe
            have hguard' : CutNullableInt64Guard
              (env'.lookup (.there .here))
              (env'.lookup (.there (.there .here)))
              (env'.lookup (.there (.there (.there .here)))) := by
              rw [← hlo, ← hwidth, ← hnbins]
              exact hguard
            rw [dif_pos hsafe', dif_pos hguard'] at h₂
            simp only [Prod.mk.injEq] at h₁ h₂
            obtain ⟨hw, hc1⟩ := h₁
            obtain ⟨hw', hc2⟩ := h₂
            cases hw
            cases hc1
            cases hw'
            cases hc2
            have h_records :
              ((env.lookup .here).value.cutIntNullable
                  (env.lookup (.there .here))
                  (env.lookup (.there (.there .here)))
                  (env.lookup (.there (.there (.there .here))))).toRawValues =
                (env.lookup .here).value.toRawValues.map
                  (cutNullableInt64RawValue
                    (env.lookup (.there .here))
                    (env.lookup (.there (.there .here)))
                    (env.lookup (.there (.there (.there .here))))) :=
            RawSeries.cutIntNullable_toRawValues_map
              (env.lookup (.there .here))
              (env.lookup (.there (.there .here)))
              (env.lookup (.there (.there (.there .here))))
              (env.lookup .here).value h_dom (hdomFn .here)
            have h_records' :
                ((env'.lookup .here).value.cutIntNullable
                    (env'.lookup (.there .here))
                    (env'.lookup (.there (.there .here)))
                    (env'.lookup (.there (.there (.there .here))))).toRawValues =
                  (env'.lookup .here).value.toRawValues.map
                    (cutNullableInt64RawValue
                      (env.lookup (.there .here))
                      (env.lookup (.there (.there .here)))
                      (env.lookup (.there (.there (.there .here))))) := by
              rw [RawSeries.cutIntNullable_toRawValues_map
                (env'.lookup (.there .here))
                (env'.lookup (.there (.there .here)))
                (env'.lookup (.there (.there (.there .here))))
                (env'.lookup .here).value h_dom' (hdomFn' .here)]
              rw [← hlo, ← hwidth, ← hnbins]
            exact alignViewSidecarSeries hinv.sourceAlign .here .privSeries
              (cutNullableInt64RawValue
                (env.lookup (.there .here))
                (env.lookup (.there (.there .here)))
                (env.lookup (.there (.there (.there .here)))))
              rfl rfl h_records h_records' hmono
              (series_lcsMap_or_noSourceBound (env.lookup .here) _ rfl rfl)
          · simp at h₁
        · simp at h₁

theorem cutIntNullableFloatLabelsOutDomain_eq
    {lo width : Int64} {nbins : Int} {labels : List Float}
    (h₁ h₂ : CutNullableInt64WithFloat64LabelsGuard lo width nbins labels) :
    cutNullableInt64WithFloat64LabelsOutDomain labels h₁ =
      cutNullableInt64WithFloat64LabelsOutDomain labels h₂ := by
  unfold cutNullableInt64WithFloat64LabelsOutDomain
  congr

theorem cutIntNullableFloatLabelsOutDomain_eq_of_labels_eq
    {lo width lo' width' : Int64} {nbins nbins' : Int}
    {labels labels' : List Float} (hlabels : labels = labels')
    (h₁ : CutNullableInt64WithFloat64LabelsGuard lo width nbins labels)
    (h₂ : CutNullableInt64WithFloat64LabelsGuard lo' width' nbins' labels') :
    cutNullableInt64WithFloat64LabelsOutDomain labels h₁ =
      cutNullableInt64WithFloat64LabelsOutDomain labels' h₂ := by
  cases hlabels
  unfold cutNullableInt64WithFloat64LabelsOutDomain
  congr

theorem RawSeries.cutIntNullableFloatLabels_toRawValues_map
    (lo width : Int64) (nbins : Int) (labels : List Float)
    {d : ValueDomain} {sIn : ValueDomainSpec .int64} (s : RawSeries)
    (h_dom : ValueKind.domainSpec .int64 d = some sIn)
    (hcheck : ValueDomain.checkColumn d s.values) :
    (s.cutIntNullableFloatLabels lo width nbins labels).toRawValues =
      s.toRawValues.map (cutNullableInt64WithFloat64LabelsRawValue lo width nbins labels) := by
  cases s with
  | mk vals idx name =>
  rw [RawSeries.toRawValues_eq]
  cases d <;> simp [ValueKind.domainSpec] at h_dom
  case int64 sSpec =>
    cases vals <;> simp [ValueDomain.checkColumn] at hcheck
    simp [RawSeries.cutIntNullableFloatLabels, RawSeriesValues.toRawValues,
      RawSeriesValues.toInt64List, cutNullableInt64WithFloat64LabelsRawValue,
      SeriesPrim.cutIntNullableLabel, List.map_map, Function.comp_def]

theorem cutIntNullableFloatLabels_checkColumn
    (lo width : Int64) (nbins : Int) (labels : List Float)
    (hguard : CutNullableInt64WithFloat64LabelsGuard lo width nbins labels)
    (xs : List Int64) :
    ValueDomain.checkColumn
      (cutNullableInt64WithFloat64LabelsOutDomain labels hguard)
      (.nullableFloat64
        (xs.map (fun x =>
          (SeriesPrim.cutIntNullableLabel lo width nbins x).map
            (SeriesPrim.labelFloatBits labels)))) := by
  intro x hx y hy
  rcases List.mem_map.mp hx with ⟨x0, _hx0, rfl⟩
  cases hlabel : SeriesPrim.cutIntNullableLabel lo width nbins x0 with
  | none =>
      simp [hlabel] at hy
  | some z =>
      simp [hlabel] at hy
      subst y
      exact SeriesPrim.labelFloatBits_mem z hguard.2.1.nonempty

theorem cutIntNullableFloatLabels_allFinite
    (lo width : Int64) (nbins : Int) (labels : List Float)
    (hguard : CutNullableInt64WithFloat64LabelsGuard lo width nbins labels)
    (xs : List Int64) :
    RawSeriesValues.AllFinite
      (.nullableFloat64
        (xs.map (fun x =>
          (SeriesPrim.cutIntNullableLabel lo width nbins x).map
            (SeriesPrim.labelFloatBits labels)))) := by
  intro x hx y hy
  rcases List.mem_map.mp hx with ⟨x0, _hx0, rfl⟩
  cases hlabel : SeriesPrim.cutIntNullableLabel lo width nbins x0 with
  | none =>
      simp [hlabel] at hy
  | some z =>
      simp [hlabel] at hy
      subst y
      rcases List.mem_map.mp
          (SeriesPrim.labelFloatBits_mem z hguard.2.1.nonempty) with
        ⟨f, hf, hfx⟩
      dsimp only [floatOfBits]
      rw [← hfx]
      exact hguard.2.1.finite f hf

def cutNullableInt64WithFloat64LabelsSeriesRuleSound :
    RuleSoundness cutNullableInt64WithFloat64LabelsSeriesImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' k ctx
    have hctrl := ctx.control
    obtain ⟨ha, hd, hb, hmax, hu⟩ := hctrl.lookup .here
    have hlo : (env.lookup (.there .here) : Int64) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have hwidth : (env.lookup (.there (.there .here)) : Int64) =
        env'.lookup (.there (.there .here)) := hctrl.lookup (.there (.there .here))
    have hnbins : (env.lookup (.there (.there (.there .here))) : Int) =
        env'.lookup (.there (.there (.there .here))) :=
      hctrl.lookup (.there (.there (.there .here)))
    have hlabels : (env.lookup (.there (.there (.there (.there .here)))) : List Float) =
        env'.lookup (.there (.there (.there (.there .here)))) :=
      hctrl.lookup (.there (.there (.there (.there .here))))
    have hboundOpt := PrivSeries.ControlRel.boundOpt_eq (hctrl.lookup .here)
    dsimp only [cutNullableInt64WithFloat64LabelsSeriesImpl, RuleImpl]
    cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
    | none =>
        have h_dom' : ValueKind.domainSpec .int64 (env'.lookup .here).domain = none := by
          rw [← hd]; exact h_dom
        simp [h_dom', ResultControlRel]
    | some sIn =>
        have h_dom' :
            ValueKind.domainSpec .int64 (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        have hsafe_eq :
            cutNullableInt64InputFloat64Safe sIn
                (env.lookup (.there .here))
                (env.lookup (.there (.there .here)))
                (env.lookup (.there (.there (.there .here)))) =
              cutNullableInt64InputFloat64Safe sIn
                (env'.lookup (.there .here))
                (env'.lookup (.there (.there .here)))
                (env'.lookup (.there (.there (.there .here)))) := by
          rw [hlo, hwidth, hnbins]
        simp only [h_dom']
        by_cases hg : CutNullableInt64WithFloat64LabelsGuard
            (env.lookup (.there .here))
            (env.lookup (.there (.there .here)))
            (env.lookup (.there (.there (.there .here))))
            (env.lookup (.there (.there (.there (.there .here)))))
        · have hg' : CutNullableInt64WithFloat64LabelsGuard
              (env'.lookup (.there .here))
              (env'.lookup (.there (.there .here)))
              (env'.lookup (.there (.there (.there .here))))
              (env'.lookup (.there (.there (.there (.there .here))))) := by
            rw [← hlo, ← hwidth, ← hnbins, ← hlabels]
            exact hg
          by_cases hsafe : cutNullableInt64InputFloat64Safe sIn
                (env.lookup (.there .here))
                (env.lookup (.there (.there .here)))
                (env.lookup (.there (.there (.there .here)))) = true
          · have hsafe' : cutNullableInt64InputFloat64Safe sIn
                  (env'.lookup (.there .here))
                  (env'.lookup (.there (.there .here)))
                  (env'.lookup (.there (.there (.there .here)))) = true := by
              rw [← hsafe_eq]
              exact hsafe
            simp only [dif_pos hsafe, dif_pos hsafe', dif_pos hg, dif_pos hg']
            simp only [ResultControlRel, ControlRel, PrivSeries.ControlRel]
            refine ⟨ha, ?_, hboundOpt, hmax, trivial⟩
            exact cutIntNullableFloatLabelsOutDomain_eq_of_labels_eq hlabels _ _
          · have hsafe' : ¬ (cutNullableInt64InputFloat64Safe sIn
                  (env'.lookup (.there .here))
                  (env'.lookup (.there (.there .here)))
                  (env'.lookup (.there (.there (.there .here)))) = true) := by
              intro h
              apply hsafe
              rw [hsafe_eq]
              exact h
            simp only [dif_neg hsafe, dif_neg hsafe', ResultControlRel]
        · have hg' : ¬ CutNullableInt64WithFloat64LabelsGuard
              (env'.lookup (.there .here))
              (env'.lookup (.there (.there .here)))
              (env'.lookup (.there (.there (.there .here))))
              (env'.lookup (.there (.there (.there (.there .here))))) := by
            rw [← hlo, ← hwidth, ← hnbins, ← hlabels]
            exact hg
          by_cases hsafe : cutNullableInt64InputFloat64Safe sIn
                (env.lookup (.there .here))
                (env.lookup (.there (.there .here)))
                (env.lookup (.there (.there (.there .here)))) = true
          · have hsafe' : cutNullableInt64InputFloat64Safe sIn
                  (env'.lookup (.there .here))
                  (env'.lookup (.there (.there .here)))
                  (env'.lookup (.there (.there (.there .here)))) = true := by
              rw [← hsafe_eq]
              exact hsafe
            simp only [dif_pos hsafe, dif_pos hsafe', dif_neg hg, dif_neg hg',
              ResultControlRel]
          · have hsafe' : ¬ (cutNullableInt64InputFloat64Safe sIn
                  (env'.lookup (.there .here))
                  (env'.lookup (.there (.there .here)))
                  (env'.lookup (.there (.there (.there .here)))) = true) := by
              intro h
              apply hsafe
              rw [hsafe_eq]
              exact h
            simp only [dif_neg hsafe, dif_neg hsafe', ResultControlRel]
            )
  metadata_sound := by
    intro env w c c' envVal h_apply
    refine ⟨?_, ?_, ?_, ?_⟩
    · dsimp only [cutNullableInt64WithFloat64LabelsSeriesImpl, RuleImpl] at h_apply
      cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          split at h_apply
          · rename_i _hsafe
            split at h_apply
            · rename_i _hguard
              simp only [Prod.mk.injEq, Result.ok.injEq] at h_apply
              obtain ⟨hw, _⟩ := h_apply
              subst hw
              change RawSeries.Valid _
              have hshape : RawSeries.Valid (env.lookup .here).value :=
                (envVal.metadata .here).shape
              have hdomain : (env.lookup .here).domain = .int64 sIn :=
                ValueKind.mkDomain_of_domainSpec h_dom
              have hcheck : ValueDomain.checkColumn
                  (env.lookup .here).domain (env.lookup .here).value.values :=
                (envVal.metadata .here).domain
              rw [hdomain] at hcheck
              have hvalues :
                  (env.lookup .here).value.values =
                    .int64 (env.lookup .here).value.values.toInt64List := by
                cases hv : (env.lookup .here).value.values <;>
                  simp [hv, ValueDomain.checkColumn] at hcheck ⊢
              have hvalidOut : RawSeries.Valid
                  (RawSeries.cutIntNullableFloatLabels
                    (env.lookup (.there .here))
                    (env.lookup (.there (.there .here)))
                    (env.lookup (.there (.there (.there .here))))
                    (env.lookup (.there (.there (.there (.there .here)))))
                    (env.lookup .here).value) := by
                unfold RawSeries.Valid
                dsimp [RawSeries.cutIntNullableFloatLabels,
                  RawSeries.cutIntNullableFloatLabelsBins]
                rcases hshape with hidx | hlen
                · left
                  exact hidx
                · right
                  rw [hlen, hvalues]
                  simp
              exact hvalidOut
            · simp at h_apply
          · simp at h_apply
    · dsimp only [cutNullableInt64WithFloat64LabelsSeriesImpl, RuleImpl] at h_apply
      cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          have hguard : CutNullableInt64WithFloat64LabelsGuard
              (env.lookup (.there .here))
              (env.lookup (.there (.there .here)))
              (env.lookup (.there (.there (.there .here))))
              (env.lookup (.there (.there (.there (.there .here))))) := by
            by_contra hbad
            simp [hbad] at h_apply
          simp at h_apply
          split at h_apply
          · rename_i _hsafe
            simp only [Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply
            subst hw
            show ValueDomain.checkColumn _ _
            rw [RawSeries.cutIntNullableFloatLabels_values]
            exact cutIntNullableFloatLabels_checkColumn
              (env.lookup (.there .here))
              (env.lookup (.there (.there .here)))
              (env.lookup (.there (.there (.there .here))))
              (env.lookup (.there (.there (.there (.there .here)))))
              hguard
              (env.lookup .here).value.values.toInt64List
          · simp at h_apply
    · dsimp only [cutNullableInt64WithFloat64LabelsSeriesImpl, RuleImpl] at h_apply
      cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          have hguard : CutNullableInt64WithFloat64LabelsGuard
              (env.lookup (.there .here))
              (env.lookup (.there (.there .here)))
              (env.lookup (.there (.there (.there .here))))
              (env.lookup (.there (.there (.there (.there .here))))) := by
            by_contra hbad
            simp [hbad] at h_apply
          simp at h_apply
          split at h_apply
          · rename_i _hsafe
            simp only [Result.ok.injEq] at h_apply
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
                rw [RawSeries.cutIntNullableFloatLabels_toRawValues_map
                  (env.lookup (.there .here))
                  (env.lookup (.there (.there .here)))
                  (env.lookup (.there (.there (.there .here))))
                  (env.lookup (.there (.there (.there (.there .here)))))
                  (env.lookup .here).value h_dom hcheck, List.length_map]
                exact hsize
          · simp at h_apply
    · dsimp only [cutNullableInt64WithFloat64LabelsSeriesImpl, RuleImpl] at h_apply
      cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
      | none => simp [h_dom] at h_apply
      | some sIn =>
          simp only [h_dom] at h_apply
          have hguard : CutNullableInt64WithFloat64LabelsGuard
              (env.lookup (.there .here))
              (env.lookup (.there (.there .here)))
              (env.lookup (.there (.there (.there .here))))
              (env.lookup (.there (.there (.there (.there .here))))) := by
            by_contra hbad
            simp [hbad] at h_apply
          simp at h_apply
          split at h_apply
          · rename_i _hsafe
            simp only [Result.ok.injEq] at h_apply
            obtain ⟨hw, _⟩ := h_apply
            subst hw
            show RawSeriesValues.AllFinite _
            rw [RawSeries.cutIntNullableFloatLabels_values]
            exact cutIntNullableFloatLabels_allFinite
              (env.lookup (.there .here))
              (env.lookup (.there (.there .here)))
              (env.lookup (.there (.there (.there .here))))
              (env.lookup (.there (.there (.there (.there .here)))))
              hguard
              (env.lookup .here).value.values.toInt64List
          · simp at h_apply
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have hctrl := hinv.control
    have happly₁ := hrun
    have happly₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (hinv.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (hinv.valid'.metadata ref).domain
    obtain ⟨_ha, hd, _, _, _⟩ := hctrl.lookup .here
    have hlo : (env.lookup (.there .here) : Int64) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have hwidth : (env.lookup (.there (.there .here)) : Int64) =
        env'.lookup (.there (.there .here)) := hctrl.lookup (.there (.there .here))
    have hnbins : (env.lookup (.there (.there (.there .here))) : Int) =
        env'.lookup (.there (.there (.there .here))) :=
      hctrl.lookup (.there (.there (.there .here)))
    have hlabels : (env.lookup (.there (.there (.there (.there .here)))) : List Float) =
        env'.lookup (.there (.there (.there (.there .here)))) :=
      hctrl.lookup (.there (.there (.there (.there .here))))
    dsimp only [cutNullableInt64WithFloat64LabelsSeriesImpl, RuleImpl] at happly₁ happly₂
    cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
    | none => simp [h_dom] at happly₁
    | some sIn =>
        have h_dom' :
            ValueKind.domainSpec .int64 (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp only [h_dom] at happly₁
        simp only [h_dom'] at happly₂
        split at happly₁
        · rename_i hsafe
          split at happly₁
          · rename_i hguard
            have hsafe' : cutNullableInt64InputFloat64Safe sIn
                  (env'.lookup (.there .here))
                  (env'.lookup (.there (.there .here)))
                  (env'.lookup (.there (.there (.there .here)))) = true := by
              have hsafe_eq :
                  cutNullableInt64InputFloat64Safe sIn
                      (env.lookup (.there .here))
                      (env.lookup (.there (.there .here)))
                      (env.lookup (.there (.there (.there .here)))) =
                    cutNullableInt64InputFloat64Safe sIn
                      (env'.lookup (.there .here))
                      (env'.lookup (.there (.there .here)))
                      (env'.lookup (.there (.there (.there .here)))) := by
                rw [hlo, hwidth, hnbins]
              rw [← hsafe_eq]
              exact hsafe
            have hguard' : CutNullableInt64WithFloat64LabelsGuard
                (env'.lookup (.there .here))
                (env'.lookup (.there (.there .here)))
                (env'.lookup (.there (.there (.there .here))))
                (env'.lookup (.there (.there (.there (.there .here))))) := by
              rw [← hlo, ← hwidth, ← hnbins, ← hlabels]
              exact hguard
            rw [dif_pos hsafe', dif_pos hguard'] at happly₂
            simp only [Prod.mk.injEq] at happly₁ happly₂
            obtain ⟨hw, _⟩ := happly₁
            obtain ⟨hw', _⟩ := happly₂
            cases hw
            cases hw'
            have hdist := PrivSeries.boundRel_lcs_dist_le_boundOpt
              (hinv.bound.boundRel .here)
            refine ⟨PrivSeries.ControlRel.bound_eq hout, ?_⟩
            cases hb : (env.lookup .here).boundOpt with
            | none => simp only
            | some n =>
                rw [hb] at hdist
                simp only
                rw [RawSeries.cutIntNullableFloatLabels_toRawValues_map
                      (env.lookup (.there .here))
                      (env.lookup (.there (.there .here)))
                      (env.lookup (.there (.there (.there .here))))
                      (env.lookup (.there (.there (.there (.there .here)))))
                      (env.lookup .here).value h_dom (hdomFn .here),
                    RawSeries.cutIntNullableFloatLabels_toRawValues_map
                      (env'.lookup (.there .here))
                      (env'.lookup (.there (.there .here)))
                      (env'.lookup (.there (.there (.there .here))))
                      (env'.lookup (.there (.there (.there (.there .here)))))
                      (env'.lookup .here).value h_dom' (hdomFn' .here)]
                rw [← hlo, ← hwidth, ← hnbins, ← hlabels]
                exact (lcsDist_map_le _ _ _).trans hdist
          · simp at happly₁
        · simp at happly₁
  align_sound := by
    intro env env' w w' k k' hinv hrun hrun' _hout hmono
    have hctrl := hinv.control
    have h₁ := hrun
    have h₂ := hrun'
    have hdomFn := fun {ty : CoreTy} (ref : Ref _ ty) => (hinv.valid.metadata ref).domain
    have hdomFn' := fun {ty : CoreTy} (ref : Ref _ ty) => (hinv.valid'.metadata ref).domain
    obtain ⟨_ha, hd, _hb, _, _⟩ := hctrl.lookup .here
    have hlo : (env.lookup (.there .here) : Int64) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have hwidth : (env.lookup (.there (.there .here)) : Int64) =
        env'.lookup (.there (.there .here)) := hctrl.lookup (.there (.there .here))
    have hnbins : (env.lookup (.there (.there (.there .here))) : Int) =
        env'.lookup (.there (.there (.there .here))) :=
      hctrl.lookup (.there (.there (.there .here)))
    have hlabels : (env.lookup (.there (.there (.there (.there .here)))) : List Float) =
        env'.lookup (.there (.there (.there (.there .here)))) :=
      hctrl.lookup (.there (.there (.there (.there .here))))
    dsimp only [cutNullableInt64WithFloat64LabelsSeriesImpl, RuleImpl] at h₁ h₂
    cases h_dom : ValueKind.domainSpec .int64 (env.lookup .here).domain with
    | none => simp [h_dom] at h₁
    | some sIn =>
        have h_dom' :
            ValueKind.domainSpec .int64 (env'.lookup .here).domain = some sIn := by
          rw [← hd]; exact h_dom
        simp only [h_dom] at h₁
        simp only [h_dom'] at h₂
        split at h₁
        · rename_i hsafe
          split at h₁
          · rename_i hguard
            have hsafe' : cutNullableInt64InputFloat64Safe sIn
                  (env'.lookup (.there .here))
                  (env'.lookup (.there (.there .here)))
                  (env'.lookup (.there (.there (.there .here)))) = true := by
              have hsafe_eq :
                  cutNullableInt64InputFloat64Safe sIn
                      (env.lookup (.there .here))
                      (env.lookup (.there (.there .here)))
                      (env.lookup (.there (.there (.there .here)))) =
                    cutNullableInt64InputFloat64Safe sIn
                      (env'.lookup (.there .here))
                      (env'.lookup (.there (.there .here)))
                      (env'.lookup (.there (.there (.there .here)))) := by
                rw [hlo, hwidth, hnbins]
              rw [← hsafe_eq]
              exact hsafe
            have hguard' : CutNullableInt64WithFloat64LabelsGuard
                (env'.lookup (.there .here))
                (env'.lookup (.there (.there .here)))
                (env'.lookup (.there (.there (.there .here))))
                (env'.lookup (.there (.there (.there (.there .here))))) := by
              rw [← hlo, ← hwidth, ← hnbins, ← hlabels]
              exact hguard
            rw [dif_pos hsafe', dif_pos hguard'] at h₂
            simp only [Prod.mk.injEq] at h₁ h₂
            obtain ⟨hw, hc1⟩ := h₁
            obtain ⟨hw', hc2⟩ := h₂
            cases hw
            cases hc1
            cases hw'
            cases hc2
            have h_records :
                ((env.lookup .here).value.cutIntNullableFloatLabels
                    (env.lookup (.there .here))
                    (env.lookup (.there (.there .here)))
                    (env.lookup (.there (.there (.there .here))))
                    (env.lookup (.there (.there (.there (.there .here)))))).toRawValues =
                  (env.lookup .here).value.toRawValues.map
                    (cutNullableInt64WithFloat64LabelsRawValue
                      (env.lookup (.there .here))
                      (env.lookup (.there (.there .here)))
                      (env.lookup (.there (.there (.there .here))))
                      (env.lookup (.there (.there (.there (.there .here)))))) :=
              RawSeries.cutIntNullableFloatLabels_toRawValues_map
                (env.lookup (.there .here))
                (env.lookup (.there (.there .here)))
                (env.lookup (.there (.there (.there .here))))
                (env.lookup (.there (.there (.there (.there .here)))))
                (env.lookup .here).value h_dom (hdomFn .here)
            have h_records' :
                ((env'.lookup .here).value.cutIntNullableFloatLabels
                    (env'.lookup (.there .here))
                    (env'.lookup (.there (.there .here)))
                    (env'.lookup (.there (.there (.there .here))))
                    (env'.lookup (.there (.there (.there (.there .here)))))).toRawValues =
                  (env'.lookup .here).value.toRawValues.map
                    (cutNullableInt64WithFloat64LabelsRawValue
                      (env.lookup (.there .here))
                      (env.lookup (.there (.there .here)))
                      (env.lookup (.there (.there (.there .here))))
                      (env.lookup (.there (.there (.there (.there .here)))))) := by
              rw [RawSeries.cutIntNullableFloatLabels_toRawValues_map
                (env'.lookup (.there .here))
                (env'.lookup (.there (.there .here)))
                (env'.lookup (.there (.there (.there .here))))
                (env'.lookup (.there (.there (.there (.there .here)))))
                (env'.lookup .here).value h_dom' (hdomFn' .here)]
              rw [← hlo, ← hwidth, ← hnbins, ← hlabels]
            exact alignViewSidecarSeries hinv.sourceAlign .here .privSeries
              (cutNullableInt64WithFloat64LabelsRawValue
                (env.lookup (.there .here))
                (env.lookup (.there (.there .here)))
                (env.lookup (.there (.there (.there .here))))
                (env.lookup (.there (.there (.there (.there .here))))))
              rfl rfl h_records h_records' hmono
              (series_lcsMap_or_noSourceBound (env.lookup .here) _ rfl rfl)
          · simp at h₁
        · simp at h₁

end PrivJail
