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

import PrivJail.Rules.DataFrame.Impls.ColumnSelection

namespace PrivJail

/- `DataFrame.sort_values(by=name)` rejects an ambiguous label. Keep the
   raw boundary label-free by making the public name lookup unique first. -/
@[python_helper]
def uniqueColNameToIndex (columns : List String) (name : String) : Option ℕ :=
  if columns.count name = 1 then colNameToIndex columns name else none

/-- Public finite int64 targets for bucket-stable DataFrame sorting.
    The rule only accepts fully bounded int64 intervals. -/
@[python_unfold]
def int64SortTargets? (dom : ValueDomain) : Option (List ℤ) :=
  match dom with
  | .int64 (.intRange d) =>
      match d.lo?, d.hi? with
      | some lo, some hi =>
          if Int64.minValue.toInt ≤ lo ∧ lo ≤ hi ∧ hi ≤ Int64.maxValue.toInt then
            some (((List.range ((hi - lo).toNat + 1)).map
              (fun (off : ℕ) => lo + (off : ℤ))))
          else none
      | _, _ => none
  | _ => none

@[reducible] def sortValuesByNameDataFrameImpl :
    RuleImpl [.privDataFrame, .pub String] .privDataFrame :=
  fun env c =>
    let df := env.lookup .here
    let name : String := env.lookup (.there .here)
    match df.unit with
    | .user _ _ =>
        (.error (.domainMismatch
          (some "sortValuesByNameDataFrameRule requires row-level DataFrame; use userToRowDataFrameRule first")), c)
    | .row =>
        match uniqueColNameToIndex df.value.columns name with
        | none =>
            (.error (.indexError (some s!"column {name} not found")), c)
        | some i =>
            match df.domain[i]? with
            | none =>
                (.error (.indexError (some s!"column {i} has no domain")), c)
            | some dom =>
                match int64SortTargets? dom with
                | none =>
                    (.error (.domainMismatch
                      (some "sortValuesByNameDataFrameRule requires a finite int64 range key column")), c)
                | some targets =>
                    (.ok { value := df.value.sortValuesByInt64Targets targets name,
                           domain := df.domain,
                           unit := df.unit,
                           maxRecords := df.maxRecords,
                           align := c,
                           bound := df.bound }, c + 1)


end PrivJail
