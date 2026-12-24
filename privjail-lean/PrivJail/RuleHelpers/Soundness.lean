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

import PrivJail.RuleInterface

noncomputable section

namespace PrivJail

/-- Build a `RuleSoundness` from a single combined bound+align proof:
    one success-branch case analysis yields both the output `BoundRel`
    and the local update description. Opt-in for rules whose two
    obligations share their analysis (typically record-typed outputs);
    rules with a trivial side keep the two-field layout. -/
def RuleSoundness.ofBoundLocalAlign
    {inTys : List CoreTy} {outTy : CoreTy} {impl : RuleImpl inTys outTy}
    (control_sound : ∀ {env env' : Env inTys} {k : ℕ},
      EnvControlInv env env' →
      EvalControlRel outTy (impl env k) (impl env' k))
    (counter_sound : ∀ (env : Env inTys) (k : ℕ), k ≤ (impl env k).2)
    (metadata_sound : ∀ {env : Env inTys} {w : CoreTy.denote outTy} {k k' : ℕ},
      EnvMetadataValid env →
      impl env k = (.ok w, k') →
      MetadataValid outTy w)
    (sound : ∀ {env env' : Env inTys} {w w' : CoreTy.denote outTy} {k k' : ℕ},
      EnvMetricInv env env' k →
      impl env k = (.ok w, k') →
      impl env' k = (.ok w', k') →
      ControlRel outTy w w' →
      PProd (BoundRel outTy w w')
        (k ≤ k' → AlignmentEvidence env env' k k' outTy w w')) :
    RuleSoundness impl where
  control_sound := control_sound
  counter_sound := counter_sound
  metadata_sound := metadata_sound
  bound_sound := fun hinv hrun hrun' hout =>
    (sound hinv hrun hrun' hout).fst
  align_sound := fun hinv hrun hrun' hout hmono =>
    (sound hinv hrun hrun' hout).snd hmono

/-- `counter_sound` for rules that do not change the counter. -/
theorem counter_sound_same
    {inTys : List CoreTy} {outTy : CoreTy} {impl : RuleImpl inTys outTy}
    (h : ∀ env k, (impl env k).2 = k) :
    ∀ (env : Env inTys) (k : ℕ), k ≤ (impl env k).2 := by
  intro env k
  rw [h env k]

/-- Lift result-control soundness to full evaluation-control soundness when
    the implementation leaves the counter unchanged. -/
theorem control_sound_same_counter
    {inTys : List CoreTy} {outTy : CoreTy} {impl : RuleImpl inTys outTy}
    (hcounter : ∀ env k, (impl env k).2 = k)
    (hcontrol : ∀ {env env' : Env inTys} {k : ℕ},
      EnvControlInv env env' →
      ResultControlRel outTy (impl env k).1 (impl env' k).1) :
    ∀ {env env' : Env inTys} {k : ℕ},
      EnvControlInv env env' →
      EvalControlRel outTy (impl env k) (impl env' k) := by
  intro env env' k hinv
  exact ⟨by rw [hcounter env k, hcounter env' k], hcontrol hinv⟩

end PrivJail
