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

/-! ### `natToIntRule`: cast `.privNat` → `.privInt` -/

@[reducible] def natToIntImpl : RuleImpl [.privNat] .privInt :=
  fun env c => (.ok ⟨((env.lookup .here).value : ℤ), (env.lookup .here).bound⟩, c)

/-! ### `addConstIntRule`: add a public ℤ constant to a private ℤ -/

@[reducible] def addConstIntImpl : RuleImpl [.privInt, .pub ℤ] .privInt :=
  fun env c =>
    let v : PrivInt := env.lookup .here
    let k : ℤ := env.lookup (.there .here)
    (.ok ⟨v.value + k, v.bound⟩, c)

/-! ### `forgetDimIntRule`: PrivDimInt → PrivInt (forget dim metadata)

Drops the `align` / `scale` fields and exposes the underlying
`PrivInt`. The Python extractor registers this rule as evidence for
the extraction-only subtype `.privDimInt <: .privInt`. -/

@[reducible] def forgetDimIntImpl : RuleImpl [.privDimInt] .privInt :=
  fun env c => (.ok (env.lookup .here).base, c)

/-! ### `mulConstDimIntRule`: PrivDimInt × pub non-negative int

Updates the scalar bound (`k.natAbs * v.base.bound`) and the split
factor (`k.natAbs * v.scale`) when multiplying a sensitive dimension by
a public non-negative integer. The `align` field is preserved (the dim
still ties to the same source array). Negative `k` is rejected at
runtime because non-negativity is the reshape rule's precondition. -/

@[reducible] def mulConstDimIntImpl :
    RuleImpl [.privDimInt, .pub ℤ] .privDimInt :=
  fun env c =>
    let v := env.lookup .here
    let k : ℤ := env.lookup (.there .here)
    if k < 0 then
      (.error .valueError, c)
    else
      (.ok ⟨⟨k * v.base.value, k.natAbs * v.base.bound⟩,
             v.align, k.natAbs * v.scale⟩, c)

/-! ### `negIntRule` -/

@[reducible] def negIntImpl : RuleImpl [.privInt] .privInt :=
  fun env c => (.ok ⟨-(env.lookup .here).value, (env.lookup .here).bound⟩, c)

/-! ### `mulConstIntRule`: multiply by a public ℤ constant -/

@[reducible] def mulConstIntImpl : RuleImpl [.privInt, .pub ℤ] .privInt :=
  fun env c =>
    let v := env.lookup .here
    let k : ℤ := env.lookup (.there .here)
    (.ok ⟨k * v.value, k.natAbs * v.bound⟩, c)

/-! ### `addIntRule` -/

@[reducible] def addIntImpl : RuleImpl [.privInt, .privInt] .privInt :=
  fun env c =>
    let v₁ := env.lookup .here
    let v₂ := env.lookup (.there .here)
    (.ok ⟨v₁.value + v₂.value, v₁.bound + v₂.bound⟩, c)

/-! ### `subIntRule` -/

@[reducible] def subIntImpl : RuleImpl [.privInt, .privInt] .privInt :=
  fun env c =>
    let v₁ := env.lookup .here
    let v₂ := env.lookup (.there .here)
    (.ok ⟨v₁.value - v₂.value, v₁.bound + v₂.bound⟩, c)

/-! ### `PrivFloat` public fixed-point scalar rules

These rules keep `PrivFloat` arithmetic in its integer witness space.
Python wrappers quantize public `float` constants to the indicated
dyadic scale before calling the generated methods.
-/

/-- Expose the public dyadic scale of a `PrivFloat`.

The scale is part of `ControlRel`, so it is safe to read on the client
side when preparing public fixed-point constants for remote scalar
methods. The integer witness and bound remain private runtime slots. -/
@[reducible] def privFloatScaleKImpl :
    RuleImpl [.privFloat] (.pub ℕ) :=
  fun env c => (.ok (env.lookup .here).k, c)

@[reducible] def addConstScaledFloatImpl :
    RuleImpl [.privFloat, .pub ℤ] .privFloat :=
  fun env c =>
    let v : PrivFloat := env.lookup .here
    let z : ℤ := env.lookup (.there .here)
    (.ok ⟨v.valueInt + z, v.k, v.boundInt⟩, c)

@[reducible] def subConstScaledFloatImpl :
    RuleImpl [.privFloat, .pub ℤ] .privFloat :=
  fun env c =>
    let v : PrivFloat := env.lookup .here
    let z : ℤ := env.lookup (.there .here)
    (.ok ⟨v.valueInt - z, v.k, v.boundInt⟩, c)

@[reducible] def mulConstScaledFloatImpl :
    RuleImpl [.privFloat, .pub ℤ, .pub ℕ] .privFloat :=
  fun env c =>
    let v : PrivFloat := env.lookup .here
    let z : ℤ := env.lookup (.there .here)
    let k : ℕ := env.lookup (.there (.there .here))
    (.ok ⟨z * v.valueInt, v.k + k, z.natAbs * v.boundInt⟩, c)

end PrivJail
