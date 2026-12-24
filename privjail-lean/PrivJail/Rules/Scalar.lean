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

import PrivJail.Rules.Scalar.Proofs

namespace PrivJail

/-! Verified scalar-rule registry.

Executable definitions live in `Rules/Scalar/Impls.lean`; their
noncomputable soundness witnesses live in `Rules/Scalar/Proofs.lean`.
This file deliberately contains only the computable `Rule` bundles
that form the verified extraction and composition surface. -/

def natToIntRule : Rule [.privNat] .privInt where
  impl := natToIntImpl
  sound := ⟨natToIntRuleSound⟩

def addConstIntRule : Rule [.privInt, .pub ℤ] .privInt where
  impl := addConstIntImpl
  sound := ⟨addConstIntRuleSound⟩

def forgetDimIntRule : Rule [.privDimInt] .privInt where
  impl := forgetDimIntImpl
  sound := ⟨forgetDimIntRuleSound⟩

def mulConstDimIntRule : Rule [.privDimInt, .pub ℤ] .privDimInt where
  impl := mulConstDimIntImpl
  sound := ⟨mulConstDimIntRuleSound⟩

def negIntRule : Rule [.privInt] .privInt where
  impl := negIntImpl
  sound := ⟨negIntRuleSound⟩

def mulConstIntRule : Rule [.privInt, .pub ℤ] .privInt where
  impl := mulConstIntImpl
  sound := ⟨mulConstIntRuleSound⟩

def addIntRule : Rule [.privInt, .privInt] .privInt where
  impl := addIntImpl
  sound := ⟨addIntRuleSound⟩

def subIntRule : Rule [.privInt, .privInt] .privInt where
  impl := subIntImpl
  sound := ⟨subIntRuleSound⟩

def privFloatScaleKRule : Rule [.privFloat] (.pub ℕ) where
  impl := privFloatScaleKImpl
  sound := ⟨privFloatScaleKRuleSound⟩

def addConstScaledFloatRule : Rule [.privFloat, .pub ℤ] .privFloat where
  impl := addConstScaledFloatImpl
  sound := ⟨addConstScaledFloatRuleSound⟩

def subConstScaledFloatRule : Rule [.privFloat, .pub ℤ] .privFloat where
  impl := subConstScaledFloatImpl
  sound := ⟨subConstScaledFloatRuleSound⟩

def mulConstScaledFloatRule :
    Rule [.privFloat, .pub ℤ, .pub ℕ] .privFloat where
  impl := mulConstScaledFloatImpl
  sound := ⟨mulConstScaledFloatRuleSound⟩

end PrivJail
