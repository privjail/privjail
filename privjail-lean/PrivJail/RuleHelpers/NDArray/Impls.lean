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

namespace PrivJail

/-- Exact binary64 integer threshold `2^53`. -/
@[reducible, python_unfold]
def exactBinary64IntBound : Nat := 9007199254740992

/-- Largest dyadic scale accepted by exact binary64 descale paths. -/
@[reducible, python_unfold]
def descaleScaleMax : Nat := 52

/-- Ordered finite bounds for operations on raw Float NDArray cells. -/
@[python_unfold]
def ClipFloatNDGuard (lo hi : Float) : Prop :=
  lo ≤ hi ∧ Float.isFinite lo = true ∧
    Float.isFinite hi = true

instance : ∀ lo hi, Decidable (ClipFloatNDGuard lo hi) := fun lo hi => by
  unfold ClipFloatNDGuard; exact inferInstance

/-- Maximum endpoint magnitude of a public clipping interval. -/
@[python_unfold]
def floatMaxAbs (lo hi : Float) : Float :=
  if ScalarPrim.floatAbs lo ≤ ScalarPrim.floatAbs hi
  then ScalarPrim.floatAbs hi else ScalarPrim.floatAbs lo

end PrivJail
