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

import PrivJail.Metric.List
import PrivJail.RuleHelpers

universe u
variable {DB : Type u}

namespace PrivJail

axiom PureDPGuarantee {α : Type*} (f : DB → α) (ε : ℕ) : Prop

namespace DPMechanism

axiom laplace_pure_dp {mDB : Metric DB} {f : DB → ℕ} {Δ : ℕ}
    (hf : IsBounded mDB Metric.nat f Δ) :
    ∀ ε : ℕ, 0 < ε → PureDPGuarantee f ε

/-- L1-Laplace pure-DP axiom for count-vector outputs. Given a
    `DB → List ℕ` (e.g. a histogram source) that is `L1`-bounded by `Δ`,
    Laplace noise of scale `Δ/ε` gives `ε`-DP. Used by mechanisms that
    consume `AggBound.requireL1`. -/
axiom laplace_l1_pure_dp {mDB : Metric DB} {f : DB → List ℕ} {Δ : ℕ}
    (hf : IsBounded mDB Metric.l1NatList f Δ) :
    ∀ ε : ℕ, 0 < ε → PureDPGuarantee f ε

end DPMechanism

theorem bounded_laplace_dp {mDB : Metric DB} {f : DB → ℕ} {d : ℕ}
    (hf : IsBounded mDB Metric.nat f d) (ε : ℕ) (hε : 0 < ε) :
    PureDPGuarantee f ε :=
  DPMechanism.laplace_pure_dp hf ε hε

/-! ### L1-Laplace bridge deferred

The bridge `bounded_laplace_l1_dp_from_aggBound` connected
`PrivAggSeries.BoundRel`'s universal `IsBounded l1NatList` witness
to `DPMechanism.laplace_l1_pure_dp`. After weakened
`PrivAggSeries.BoundRel` to an adjacency-guarded value-specific
form (to sidestep the universal-D Int64-overflow obligation), there
is no universal witness inside `BoundRel` to feed into the axiom.

The `laplace_l1_pure_dp` axiom remains valid for any callers that
*do* hold a universal-D witness (e.g. by manually constructing one
from a PrivSeries source with `maxRecords ≤ Int64.max` + the
catHist∘source lifting). Reinstating the bridge requires either:
(a) adding a per-cell domain (`AggSeriesDomain` with lo/hi) so the
count vector's range is universally bounded by `[0, N]`, then
re-deriving the universal IsBounded; or
(b) tightening `PrivAggSeries.BoundRel` to carry a universal witness
under the same domain assumption.

Both routes belong with the runtime-dtype + lo/hi-domain pass
foreshadowed in step 8. -/

end PrivJail
