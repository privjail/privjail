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
import PrivJail.RuleHelpers.Pandas.Proofs
import PrivJail.Rules.Series.Impls.ValueCounts

noncomputable section

namespace PrivJail
def valueCountsSeriesRuleSound : RuleSoundness valueCountsSeriesImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [valueCountsSeriesImpl, RuleImpl]
    split
    · rfl
    · split
      · split
        · rfl
        · split <;> rfl
      · rfl)
  control_sound := control_sound_same_counter (by
    intro env k
    dsimp only [valueCountsSeriesImpl, RuleImpl]
    split
    · rfl
    · split
      · split
        · rfl
        · split <;> rfl
      · rfl) (by
    intro env env' k ctx
    obtain ⟨_, hd, hb, hmr⟩ := ctx.control.lookup .here
    dsimp only [valueCountsSeriesImpl, RuleImpl]
    match hM : (env.lookup .here).maxRecords with
    | none =>
        have hM' : (env'.lookup .here).maxRecords = none := hmr.1 ▸ hM
        simp [ hM', ResultControlRel]
    | some N =>
        have hM' : (env'.lookup .here).maxRecords = some N := hmr.1 ▸ hM
        simp only [ hM']
        by_cases hN : N < 2^63
        · simp only [hN, dite_true]
          match ht : (env.lookup .here).domain.categoricalTargets with
          | none =>
              have ht' : (env'.lookup .here).domain.categoricalTargets = none := hd ▸ ht
              simp [ ht', ResultControlRel]
          | some t =>
              have ht' : (env'.lookup .here).domain.categoricalTargets = some t := hd ▸ ht
              simp only [ ht']
              -- Case on `s.finiteBound` (= requireBound s.bound).
              match hF : (env.lookup .here).finiteBound with
              | .ok B =>
                  have hBopt : (env.lookup .here).bound = some B :=
                    PrivSeries.bound_eq_some_of_finiteBound_ok hF
                  have hF' : (env'.lookup .here).finiteBound = .ok B := by
                    rw [PrivSeries.finiteBound_eq_of_bound_unit hb hmr.2, hF]
                  simp only [ hF', ResultControlRel]
                  show ControlRel .privAggSeries _ _
                  refine ⟨rfl, rfl, ?_, rfl, rfl⟩
                  show (_ : List AggBound) = _
                  rfl
              | .error e =>
                  have hF' : (env'.lookup .here).finiteBound = .error e := by
                    rw [PrivSeries.finiteBound_eq_of_bound_unit hb hmr.2, hF]
                  simp [ hF', ResultControlRel]
        · simp only [hN, dite_false, ResultControlRel])
  metadata_sound := by
    intro env w c c' hvalid happly
    refine ⟨?_, ?_, trivial⟩
    -- shape: layout = .flat with domain/bound singleton lists.
    · dsimp only [valueCountsSeriesImpl, RuleImpl] at happly
      cases hM : (env.lookup .here).maxRecords with
      | none => rw [hM] at happly; simp at happly
      | some N =>
          rw [hM] at happly
          by_cases hN : N < 2^63
          · simp only [hN, dite_true] at happly
            cases ht : (env.lookup .here).domain.categoricalTargets with
            | none => rw [ht] at happly; simp at happly
            | some targets =>
                rw [ht] at happly
                cases hF : (env.lookup .here).finiteBound with
                | error e => rw [hF] at happly; simp at happly
                | ok B =>
                    rw [hF] at happly
                    simp only [Prod.mk.injEq, Result.ok.injEq] at happly
                    obtain ⟨hw, _⟩ := happly; subst hw
                    exact ⟨rfl, rfl⟩
          · simp only [dite_false, hN] at happly; simp at happly
    -- domain: count vectors lie in `[0, maxRecords]`.
    · dsimp only [valueCountsSeriesImpl, RuleImpl] at happly
      cases hM : (env.lookup .here).maxRecords with
      | none => rw [hM] at happly; simp at happly
      | some N =>
          rw [hM] at happly
          by_cases hN : N < 2^63
          · simp only [hN, dite_true] at happly
            cases ht : (env.lookup .here).domain.categoricalTargets with
            | none => rw [ht] at happly; simp at happly
            | some targets =>
                rw [ht] at happly
                cases hF : (env.lookup .here).finiteBound with
                | error e => rw [hF] at happly; simp at happly
                | ok B =>
                    rw [hF] at happly
                    simp only [Prod.mk.injEq, Result.ok.injEq] at happly
                    obtain ⟨hw, _⟩ := happly; subst hw
                    intro x hx
                    have hxCat : x ∈ catHistInt64 targets
                        (env.lookup .here).value.toRawValues := by
                      have hxCounts : x ∈
                          ((env.lookup .here).value.valueCountsByTargets targets).toInt64List := by
                        simpa [RawSeries.valueCountsByTargets, RawSeries.valueCounts,
                          RawSeries.reindexByRawValues, RawSeries.astypeInt64FromInt64,
                          RawSeries.valueCounts, RawSeries.forgetCategories,
                          RawSeries.valueCountsObserved] using hx
                      rw [RawSeries.valueCountsByTargets_eq_catHistInt64_form] at hxCounts
                      exact hxCounts
                    have hSizeEnv : MetadataComponent.SizeValid .privSeries
                        (env.lookup .here) := (hvalid.metadata .here).size
                    change recordsCappedBy (env.lookup .here).maxRecords
                      (env.lookup .here).value.toRawValues at hSizeEnv
                    rw [hM] at hSizeEnv
                    exact catHistInt64_mem_countValueDomain
                      _ _ hSizeEnv hN hxCat
          · simp only [dite_false, hN] at happly; simp at happly
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    have hctrl_out := hout
    obtain ⟨_, hd, hb, hmr⟩ := hinv.control.lookup .here
    have hSizeEnv : MetadataComponent.SizeValid .privSeries (env.lookup .here) := (hinv.valid.metadata .here).size
    have hSizeEnv' : MetadataComponent.SizeValid .privSeries (env'.lookup .here) := (hinv.valid'.metadata .here).size
    dsimp only [valueCountsSeriesImpl, RuleImpl] at happly₁ happly₂
    cases hM : (env.lookup .here).maxRecords with
    | none => rw [hM] at happly₁; simp at happly₁
    | some N =>
        have hM' : (env'.lookup .here).maxRecords = some N := hmr.1 ▸ hM
        rw [hM] at happly₁
        rw [hM'] at happly₂
        by_cases hN : N < 2^63
        · simp only [hN, dite_true] at happly₁ happly₂
          cases ht : (env.lookup .here).domain.categoricalTargets with
          | none => rw [ht] at happly₁; simp at happly₁
          | some targets =>
              have ht' : (env'.lookup .here).domain.categoricalTargets = some targets :=
                hd ▸ ht
              rw [ht] at happly₁
              rw [ht'] at happly₂
              cases hF : (env.lookup .here).finiteBound with
              | error e => rw [hF] at happly₁; simp at happly₁
              | ok B =>
                  rw [hF] at happly₁
                  have hUnit : (env.lookup .here).unit = .row :=
                    PrivSeries.unit_eq_row_of_finiteBound_ok hF
                  have hBopt : (env.lookup .here).bound = some B :=
                    PrivSeries.bound_eq_some_of_finiteBound_ok hF
                  have hBopt' : (env'.lookup .here).bound = some B := by
                    rw [← hb]; exact hBopt
                  have hF' : (env'.lookup .here).finiteBound = .ok B := by
                    rw [PrivSeries.finiteBound_eq_of_bound_unit hb hmr.2, hF]
                  rw [hF'] at happly₂
                  simp only [Prod.mk.injEq, Result.ok.injEq] at happly₁ happly₂
                  obtain ⟨hw, _⟩ := happly₁; subst hw
                  obtain ⟨hw', _⟩ := happly₂; subst hw'
                  have hnodup : targets.Nodup := ValueDomain.categoricalTargets_nodup ht
                  have hLen : (env.lookup .here).value.toRawValues.length < 2^63 := by
                    change recordsCappedBy (env.lookup .here).maxRecords
                      (env.lookup .here).value.toRawValues at hSizeEnv
                    rw [hM] at hSizeEnv
                    exact Nat.lt_of_le_of_lt hSizeEnv hN
                  have hLen' : (env'.lookup .here).value.toRawValues.length < 2^63 := by
                    change recordsCappedBy (env'.lookup .here).maxRecords
                      (env'.lookup .here).value.toRawValues at hSizeEnv'
                    rw [hM'] at hSizeEnv'
                    exact Nat.lt_of_le_of_lt hSizeEnv' hN
                  refine ⟨rfl, ?_, ?_, ?_⟩
                  · exact PrivAggSeries.ControlRel.domain_eq hctrl_out
                  · exact PrivAggSeries.ControlRel.bound_eq hctrl_out
                  · rw [RawSeries.valueCountsByTargets_values,
                        RawSeries.valueCountsByTargets_values]
                    show Metric.l1Int64List.dist
                      (catHistInt64 targets (env.lookup .here).value.toRawValues)
                      (catHistInt64 targets (env'.lookup .here).value.toRawValues)
                      ≤ _
                    have ⟨_, hdist⟩ : PrivSeries.BoundRel
                        (env.lookup .here) (env'.lookup .here) := hinv.bound.boundRel .here
                    rw [hUnit, hBopt] at hdist
                    -- hdist : Metric.lcs.dist v.toRawValues v'.toRawValues ≤ B
                    have hcat : Metric.l1Int64List.dist
                        (catHistInt64 targets (env.lookup .here).value.toRawValues)
                        (catHistInt64 targets (env'.lookup .here).value.toRawValues)
                        ≤ Metric.lcs.dist (env.lookup .here).value.toRawValues
                          (env'.lookup .here).value.toRawValues := by
                      simpa [RawSeries.valueCountsByTargets_eq_catHistInt64_form] using
                        (RawSeries.valueCountsByTargets_l1_le_lcsDist
                          targets hnodup _ _ hLen hLen')
                    exact Nat.le_trans hcat hdist
        · simp only at happly₁
          rw [dif_neg hN] at happly₁
          simp at happly₁
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

end PrivJail
