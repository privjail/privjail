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

@[reducible, python_helper] def capDataFrameMaxRecords
    (maxRecords : Option ℕ) (k : ℕ) : Option ℕ :=
  match maxRecords with
  | none => some k
  | some N => some (if N ≤ k then N else k)

@[reducible] def headRowsDataFrameImpl :
    RuleImpl [.privDataFrame, .pub ℕ] .privDataFrame :=
  fun env c =>
    let df := env.lookup .here
    let k : ℕ := env.lookup (.there .here)
    match df.unit with
    | .user _ _ =>
        (.error (.domainMismatch
          (some "headRowsDataFrameRule requires row-level DataFrame; use userToRowDataFrameRule first")), c)
    | .row =>
        (.ok { value := df.value.headRows k,
               domain := df.domain,
               unit := df.unit,
               maxRecords := capDataFrameMaxRecords df.maxRecords k,
               align := c,
               bound := 2 * df.bound }, c + 1)

@[reducible] def tailRowsDataFrameImpl :
    RuleImpl [.privDataFrame, .pub ℕ] .privDataFrame :=
  fun env c =>
    let df := env.lookup .here
    let k : ℕ := env.lookup (.there .here)
    match df.unit with
    | .user _ _ =>
        (.error (.domainMismatch
          (some "tailRowsDataFrameRule requires row-level DataFrame; use userToRowDataFrameRule first")), c)
    | .row =>
        (.ok { value := df.value.tailRows k,
               domain := df.domain,
               unit := df.unit,
               maxRecords := capDataFrameMaxRecords df.maxRecords k,
               align := c,
               bound := 2 * df.bound }, c + 1)


end PrivJail
