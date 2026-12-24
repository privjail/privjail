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
def groupByDFPrivOutput (i : ℕ) (df : PrivDataFrame) (c : ℕ) (target : RawValue) :
    PrivDataFrame :=
  { value := df.value.groupbyGetGroupByCol i target,
    domain := df.domain,
    unit := df.unit,
    maxRecords := df.maxRecords,
    align := c,
    bound := df.bound }

/-- Recursive build of the per-category output list. -/
def groupByDFPrivOutputs (i : ℕ) (df : PrivDataFrame) :
    (c : ℕ) → (targets : List RawValue) → List PrivDataFrame
  | _, [] => []
  | c, t :: rest => groupByDFPrivOutput i df c t :: groupByDFPrivOutputs i df (c + 1) rest

/-- Output counter increments by 1 per category. -/
def groupByDFPrivCounter : (targets : List RawValue) → (c : ℕ) → ℕ
  | [], c => c
  | _ :: rest, c => groupByDFPrivCounter rest (c + 1)

/-- Executable group-by expression. Each target allocates one alignment
    identifier, so the output counter is `c + targets.length`. The
    `List.mapIdx` form is directly extractable as a Python comprehension;
    the proof layer relates it to the structurally recursive
    `groupByDFPrivOutputs` and `groupByDFPrivCounter` definitions. -/
@[reducible] def groupByColumnDataFrameImpl :
    RuleImpl [.privDataFrame, .pub ℕ] (.list .privDataFrame) :=
  fun env c =>
    let df := env.lookup .here
    let i : ℕ := env.lookup (.there .here)
    -- Group partitions use row-LCS semantics; user-level grouping has
    -- separate sensitivity rules.
    match df.unit with
    | .user _ _ => (.error .domainMismatch, c)
    | .row =>
        match df.domain.categoricalAt i with
        | some targets =>
            -- Both the output list and the counter delta are written in
            -- closed `List.mapIdx` / `c + targets.length` form so the
            -- Python extractor sees generic list combinators rather than
            -- the rule-layer recursive helpers (`groupByDFPrivOutputs` /
            -- `groupByDFPrivCounter`). Structural proofs rewrite through
            -- `groupByDFPrivOutputs_eq_mapIdx`; the counter side rewrites
            -- through `groupByDFPrivCounter_eq_add_length`.  No
            -- `@[python_prim*]` on rule-layer helpers — that attribute
            -- is reserved for raw pandas/numpy boundary ops.
            (.ok (targets.mapIdx (fun j t => groupByDFPrivOutput i df (c + j) t)),
             c + targets.length)
        | none => (.error .domainMismatch, c)

end PrivJail
