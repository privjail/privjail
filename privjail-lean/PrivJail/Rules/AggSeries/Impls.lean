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
/-! ### `maxAggSeriesRule`: flat aggregate Series max → PrivInt

Flat Int64 aggregate vectors whose first bound exposes an L1 natural
sensitivity. The raw max is total with empty input returning `0`; for
value-count outputs, cells are nonnegative so this coincides with
pandas `Series.max()`. -/

@[reducible] def maxAggSeriesImpl : RuleImpl [.privAggSeries] .privInt :=
  fun env c =>
    let s := env.lookup .here
    if _hflat : s.layout = .flat then
        match s.domain with
        | .int64 (.intRange d) :: _ =>
            match d.lo? with
            | some lo =>
                if _hlo : 0 ≤ lo then
                  match s.bound with
                  | b :: _ =>
                      match b.l1 with
                      | some (.nat n) => (.ok { value := s.value.maxInt64, bound := n }, c)
                      | some _ => (.error (.domainMismatch
                          (some "maxAggSeriesRule requires a natural L1 bound")), c)
                      | none => (.error (.domainUnbounded
                          (some "maxAggSeriesRule requires an L1 bound")), c)
                  | [] => (.error (.domainUnbounded
                      (some "maxAggSeriesRule requires an L1 bound")), c)
                else (.error (.domainMismatch
                  (some "maxAggSeriesRule requires a nonnegative int64 range")), c)
            | none => (.error (.domainMismatch
                (some "maxAggSeriesRule requires a nonnegative int64 range")), c)
        | .int64 _ :: _ =>
            (.error (.domainMismatch
              (some "maxAggSeriesRule requires a nonnegative int64 range")), c)
        | _ =>
            (.error (.domainMismatch
              (some "maxAggSeriesRule requires flat int64 aggregate Series")), c)
    else
        (.error (.domainMismatch
          (some "maxAggSeriesRule requires flat aggregate Series")), c)

end PrivJail
