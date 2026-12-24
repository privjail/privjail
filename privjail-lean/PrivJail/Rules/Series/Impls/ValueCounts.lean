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
import PrivJail.RuleHelpers.Pandas.Impls
import PrivJail.Raw.Pandas.Derived

namespace PrivJail
/-- `valueCountsSeriesImpl (cap : ℕ)`: the rule is parameterised by a public
    `cap` for the input series's `maxRecords`. The rule asserts at
    apply time that `input.maxRecords = some cap` and `cap < 2^63`
    (so cell counts fit in `Int64` without overflow); otherwise it
    errors. -/
@[reducible] def valueCountsSeriesImpl : RuleImpl [.privSeries] .privAggSeries :=
  fun env c =>
    let s := env.lookup .here
    match s.maxRecords with
    | none => (.error (.domainUnbounded
        (some "valueCountsSeriesRule requires input.maxRecords to be set")), c)
    | some N =>
        if _hN : N < 2^63 then
          match s.domain.categoricalTargets with
          | none => (.error (.domainMismatch
              (some "valueCountsSeriesRule requires a categorical domain")), c)
          | some targets =>
              -- Project through `finiteBound` so provenance-only Series
              -- (`bound = none`) are rejected with `.domainUnbounded`.
              match s.finiteBound with
              | .ok B =>
                    (.ok { value := s.value.valueCountsByTargets targets,
                           layout := .flat,
                           domain := [countValueDomain N],
                           bound := [{ l0 := none, l1 := some (.nat B), linf := none, l2 := none }] },
                   c)
              | .error e => (.error e, c)
        else (.error (.valueError
          (some "valueCountsSeriesRule requires maxRecords < 2^63 for Int64 fit")), c)

end PrivJail
