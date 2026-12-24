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
import PrivJail.Raw.Pandas

namespace PrivJail

@[reducible] def crosstabSeriesImpl :
    RuleImpl [.privSeries, .privSeries] .privAggDataFrame :=
  fun env c =>
    let index := env.lookup .here
    let columns := env.lookup (.there .here)
    match index.maxRecords with
    | none =>
        (.error (.domainUnbounded
          (some "crosstabSeriesRule requires index.maxRecords to be set")), c)
    | some N =>
        if _hN : N < 2^63 then
          if _halign : index.align = columns.align then
            if _hColUnit : columns.unit = .row then
              match index.domain.categoricalTargets with
              | none =>
                  (.error (.domainMismatch
                    (some "crosstabSeriesRule requires categorical index Series")), c)
              | some rowTargets =>
                  match columns.domain.stringCategoricalTargets? with
                  | none =>
                      (.error (.domainMismatch
                        (some "crosstabSeriesRule requires string categorical columns Series")), c)
                  | some colTargets =>
                      match index.finiteBound with
                      | .ok B =>
                          (.ok { value := RawSeries.crosstabStringColumns
                                    rowTargets colTargets index.value columns.value,
                                 layout := .flat,
                                 domain := [ValueDomain.int64 .any],
                                 bound := [{ l0 := none, l1 := some (.nat B), linf := none, l2 := none }] },
                           c)
                      | .error e => (.error e, c)
            else
              (.error (.domainMismatch
                (some "crosstabSeriesRule requires row-level columns Series")), c)
          else
            (.error (.alignmentMismatch
              (some "crosstabSeriesRule requires aligned Series")), c)
        else
          (.error (.valueError
            (some "crosstabSeriesRule requires index.maxRecords < 2^63 for Int64 fit")), c)

end PrivJail
