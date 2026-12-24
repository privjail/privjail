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
import PrivJail.Extractor.Attributes

namespace PrivJail

@[python_unfold]
def ValueDomain.nonNullable : ValueDomain → ValueDomain
  | .nullableInt64 s => .int64 s
  | .nullableUInt64 s => .uint64 s
  | .nullableBool s => .bool s
  | .nullableString s => .string s
  | .nullableFloat64 s => .float64 s
  | d => d

@[python_unfold] def ProdDomain.dropnaDomain (pd : ProdDomain) : ProdDomain :=
  pd.map ValueDomain.nonNullable

@[reducible] def dropnaDataFrameImpl : RuleImpl [.privDataFrame] .privDataFrame :=
  fun env c =>
    let df := env.lookup .here
    match df.unit with
    | .user _ _ => (.error .domainMismatch, c)
    | .row =>
        (.ok { value := df.value.dropna,
               domain := df.domain.dropnaDomain,
               unit := df.unit,
               maxRecords := df.maxRecords,
               align := c,
               bound := df.bound }, c + 1)

end PrivJail
