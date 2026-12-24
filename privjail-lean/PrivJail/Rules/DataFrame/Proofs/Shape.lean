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
import PrivJail.Rules.DataFrame.Impls.Shape

noncomputable section

namespace PrivJail

/-- Compute `(nrows : PrivNat, ncols : Int)` for a row-level DataFrame.
    The column count is a Python-facing public value, exposed as a
    nonnegative `Int`. -/
def shapeRowDataFrameRuleSound : RuleSoundness shapeRowDataFrameImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp only [shapeRowDataFrameImpl, RuleImpl]
    cases (env.lookup .here).unit <;> rfl)
  control_sound := control_sound_same_counter (by
    intro env k
    dsimp only [shapeRowDataFrameImpl, RuleImpl]
    cases (env.lookup .here).unit <;> rfl) (by
    intro env env' k ctx
    obtain ⟨_, hdom, hb, _, hu, _⟩ := ctx.control.lookup .here
    dsimp only [shapeRowDataFrameImpl, RuleImpl]
    cases hu_v : (env.lookup .here).unit with
    | user k mf =>
        have hu_v' : (env'.lookup .here).unit = .user k mf := hu ▸ hu_v
        simp [ResultControlRel,  hu_v']
    | row =>
        have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
        simp only [ResultControlRel,  hu_v']
        refine ⟨?_, ?_⟩
        · show ControlRel _ _ _; exact hb
        · show ControlRel (.pub Int) _ _
          show Int.ofNat (env.lookup .here).domain.length
                = Int.ofNat (env'.lookup .here).domain.length
          rw [hdom])
  metadata_sound := fun _ _ => ⟨trivial, trivial⟩
  bound_sound := by
    intro env env' w w' c c' hinv hrun hrun' hout
    have happly₁ := hrun
    have happly₂ := hrun'
    obtain ⟨_, hdom, _, _, hu, _⟩ := hinv.control.lookup .here
    dsimp only [shapeRowDataFrameImpl, RuleImpl] at happly₁ happly₂
    cases hu_v : (env.lookup .here).unit with
    | user _ _ => simp [hu_v] at happly₁
    | row =>
        have hu_v' : (env'.lookup .here).unit = .row := hu ▸ hu_v
        simp [hu_v] at happly₁
        simp [hu_v'] at happly₂
        obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
        cases hw; cases hw'
        -- nrows component: PrivNat.BoundRel via length_dist_le_lcsDist
        obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
        rw [hu_v] at hdist
        refine ⟨?_, ?_⟩
        · -- PrivNat.BoundRel: bound equal + Metric.nat.dist length ≤ bound
          refine ⟨hout.1, ?_⟩
          show Metric.nat.dist (env.lookup .here).value.rows.length
                               (env'.lookup .here).value.rows.length
                ≤ (env.lookup .here).bound
          exact Nat.le_trans (length_dist_le_lcsDist _ _) hdist
        · -- ncols = Int.ofNat domain.length: BoundRel (.pub _) is True
          trivial
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

end PrivJail
