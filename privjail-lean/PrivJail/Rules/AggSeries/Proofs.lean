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
import PrivJail.Rules.AggSeries.Impls

noncomputable section

namespace PrivJail
def maxAggSeriesRuleSound : RuleSoundness maxAggSeriesImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [maxAggSeriesImpl, RuleImpl]
    repeat (first | split | rfl))
  control_sound := control_sound_same_counter (by
    intro env k
    dsimp only [maxAggSeriesImpl, RuleImpl]
    repeat (first | split | rfl)) (by
    intro env env' k ctx
    have hctrl := ctx.control.lookup .here
    have hlayout := PrivAggSeries.ControlRel.layout_eq hctrl
    have hdomain := PrivAggSeries.ControlRel.domain_eq hctrl
    have hbound := PrivAggSeries.ControlRel.bound_eq hctrl
    dsimp only [maxAggSeriesImpl, RuleImpl]
    rw [← hlayout, ← hdomain, ← hbound]
    repeat (first | split | simp [ResultControlRel, ControlRel]))
  metadata_sound := by
    intro env w c c' _hvalid happly
    trivial
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    have hctrlAgg := hinv.control.lookup .here
    have hvalidAgg : PrivAggSeries.MetadataValid (env.lookup .here) :=
      hinv.valid.metadata .here
    have hvalidAgg' : PrivAggSeries.MetadataValid (env'.lookup .here) :=
      hinv.valid'.metadata .here
    dsimp only [maxAggSeriesImpl, RuleImpl] at happly₁ happly₂
    cases hlayout : (env.lookup .here).layout with
    | byValue =>
        rw [hlayout] at happly₁
        simp at happly₁
    | flat =>
        rw [hlayout] at happly₁
        have hlayout' : (env'.lookup .here).layout = .flat := by
          rw [← PrivAggSeries.ControlRel.layout_eq hctrlAgg]
          exact hlayout
        rw [hlayout'] at happly₂
        cases hdom : (env.lookup .here).domain with
        | nil =>
            rw [hdom] at happly₁
            simp at happly₁
        | cons d ds =>
            rw [hdom] at happly₁
            have hdom' : (env'.lookup .here).domain = d :: ds := by
              rw [← PrivAggSeries.ControlRel.domain_eq hctrlAgg]
              exact hdom
            rw [hdom'] at happly₂
            cases d with
            | nullableInt64 _ =>
                simp at happly₁
            | uint64 _ =>
                simp at happly₁
            | nullableUInt64 _ =>
                simp at happly₁
            | bool _ =>
                simp at happly₁
            | nullableBool _ =>
                simp at happly₁
            | string _ =>
                simp at happly₁
            | nullableString _ =>
                simp at happly₁
            | float64 _ =>
                simp at happly₁
            | nullableFloat64 _ =>
                simp at happly₁
            | int64 spec =>
                cases spec with
                | any =>
                    simp at happly₁
                | categorical _ =>
                    simp at happly₁
                | intRange d =>
                    cases hloOpt : d.lo? with
                    | none =>
                        simp [hloOpt] at happly₁
                    | some lo =>
                        by_cases hlo : 0 ≤ lo
                        · simp [hloOpt, hlo] at happly₁ happly₂
                          cases hbs : (env.lookup .here).bound with
                          | nil =>
                              rw [hbs] at happly₁
                              simp at happly₁
                          | cons b bs =>
                              rw [hbs] at happly₁
                              have hbs' : (env'.lookup .here).bound = b :: bs := by
                                rw [← PrivAggSeries.ControlRel.bound_eq hctrlAgg]
                                exact hbs
                              rw [hbs'] at happly₂
                              cases hl1 : b.l1 with
                              | none =>
                                  simp [hl1] at happly₁
                              | some l1 =>
                                  simp [hl1] at happly₁ happly₂
                                  cases l1 with
                                  | float64 _ =>
                                      simp at happly₁
                                  | dyadic _ _ =>
                                      simp at happly₁
                                  | nat n =>
                                      simp at happly₁
                                      simp at happly₂
                                      obtain ⟨hw, _⟩ := happly₁
                                      obtain ⟨hw', _⟩ := happly₂
                                      cases hw
                                      cases hw'
                                      refine ⟨?_, ?_⟩
                                      · exact hout
                                      · obtain ⟨hlayoutBR, hdomainBR, hboundBR, hbody⟩ :=
                                          hinv.bound.boundRel .here
                                        rw [hlayout, hbs] at hbody
                                        cases hv : (env.lookup .here).value.values with
                                        | nullableInt64 xs =>
                                            have hdomValid := hvalidAgg.domain
                                            rw [PrivAggSeries.DomainValid, hv, hlayout, hdom] at hdomValid
                                            exact False.elim hdomValid
                                        | uint64 xs =>
                                            have hdomValid := hvalidAgg.domain
                                            rw [PrivAggSeries.DomainValid, hv, hlayout, hdom] at hdomValid
                                            exact False.elim hdomValid
                                        | nullableUInt64 xs =>
                                            have hdomValid := hvalidAgg.domain
                                            rw [PrivAggSeries.DomainValid, hv, hlayout, hdom] at hdomValid
                                            exact False.elim hdomValid
                                        | bool xs =>
                                            have hdomValid := hvalidAgg.domain
                                            rw [PrivAggSeries.DomainValid, hv, hlayout, hdom] at hdomValid
                                            exact False.elim hdomValid
                                        | nullableBool xs =>
                                            have hdomValid := hvalidAgg.domain
                                            rw [PrivAggSeries.DomainValid, hv, hlayout, hdom] at hdomValid
                                            exact False.elim hdomValid
                                        | string xs =>
                                            have hdomValid := hvalidAgg.domain
                                            rw [PrivAggSeries.DomainValid, hv, hlayout, hdom] at hdomValid
                                            exact False.elim hdomValid
                                        | nullableString xs =>
                                            have hdomValid := hvalidAgg.domain
                                            rw [PrivAggSeries.DomainValid, hv, hlayout, hdom] at hdomValid
                                            exact False.elim hdomValid
                                        | float64 xs =>
                                            have hdomValid := hvalidAgg.domain
                                            rw [PrivAggSeries.DomainValid, hv, hlayout, hdom] at hdomValid
                                            exact False.elim hdomValid
                                        | nullableFloat64 xs =>
                                            have hdomValid := hvalidAgg.domain
                                            rw [PrivAggSeries.DomainValid, hv, hlayout, hdom] at hdomValid
                                            exact False.elim hdomValid
                                        | int64 xs =>
                                            cases hv' : (env'.lookup .here).value.values with
                                            | nullableInt64 xs' =>
                                                rw [hv, hv'] at hbody
                                                have hfalse : False := by
                                                  simp [PrivAggSeries.BoundRelBody] at hbody
                                                exact False.elim hfalse
                                            | uint64 xs' =>
                                                rw [hv, hv'] at hbody
                                                have hfalse : False := by
                                                  simp [PrivAggSeries.BoundRelBody] at hbody
                                                exact False.elim hfalse
                                            | nullableUInt64 xs' =>
                                                rw [hv, hv'] at hbody
                                                have hfalse : False := by
                                                  simp [PrivAggSeries.BoundRelBody] at hbody
                                                exact False.elim hfalse
                                            | bool xs' =>
                                                rw [hv, hv'] at hbody
                                                have hfalse : False := by
                                                  simp [PrivAggSeries.BoundRelBody] at hbody
                                                exact False.elim hfalse
                                            | nullableBool xs' =>
                                                rw [hv, hv'] at hbody
                                                have hfalse : False := by
                                                  simp [PrivAggSeries.BoundRelBody] at hbody
                                                exact False.elim hfalse
                                            | string xs' =>
                                                rw [hv, hv'] at hbody
                                                have hfalse : False := by
                                                  simp [PrivAggSeries.BoundRelBody] at hbody
                                                exact False.elim hfalse
                                            | nullableString xs' =>
                                                rw [hv, hv'] at hbody
                                                have hfalse : False := by
                                                  simp [PrivAggSeries.BoundRelBody] at hbody
                                                exact False.elim hfalse
                                            | float64 xs' =>
                                                rw [hv, hv'] at hbody
                                                have hfalse : False := by
                                                  simp [PrivAggSeries.BoundRelBody] at hbody
                                                exact False.elim hfalse
                                            | nullableFloat64 xs' =>
                                                rw [hv, hv'] at hbody
                                                have hfalse : False := by
                                                  simp [PrivAggSeries.BoundRelBody] at hbody
                                                exact False.elim hfalse
                                            | int64 xs' =>
                                                rw [hv, hv'] at hbody
                                                simp [PrivAggSeries.BoundRelBody, hl1] at hbody
                                                have hmax : Metric.int.dist
                                                    (ListIntL1.max0 (xs.map Int64.toInt))
                                                    (ListIntL1.max0 (xs'.map Int64.toInt))
                                                    ≤ Metric.l1Int64List.dist xs xs' := by
                                                  exact ListIntL1.max0_dist_le_l1 _ _
                                                simpa [RawSeries.maxInt64, SeriesPrim.fastMaxInt64, hv, hv']
                                                  using Nat.le_trans hmax hbody
                        · simp [hloOpt, hlo] at happly₁
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

end PrivJail
