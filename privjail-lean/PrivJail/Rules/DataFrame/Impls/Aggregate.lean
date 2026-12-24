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
import PrivJail.RuleHelpers.Pandas.Impls

namespace PrivJail

@[reducible] def groupBySizeDataFrameImpl :
    RuleImpl [.privDataFrame, .pub ℕ] .privAggSeries :=
  fun env c =>
    let df := env.lookup .here
    let i : ℕ := env.lookup (.there .here)
    match df.unit with
    | .user _ _ =>
        (.error (.domainMismatch
          (some "groupBySizeDataFrameRule requires row-level DataFrame")), c)
    | .row =>
        match df.maxRecords with
        | none =>
            (.error (.domainUnbounded
              (some "groupBySizeDataFrameRule requires input.maxRecords to be set")), c)
        | some N =>
            if _hN : N < 2^63 then
              match df.domain.categoricalAt i with
              | none =>
                  (.error (.domainMismatch
                    (some "groupBySizeDataFrameRule requires a categorical groupby column")), c)
              | some targets =>
                  (.ok { value := df.value.groupbySizeByCol i targets,
                         layout := .flat,
                         domain := [ValueDomain.int64 .any],
                         bound := [{ l0 := none, l1 := some (.nat df.bound), linf := none, l2 := none }] },
                   c)
            else
              (.error (.valueError
                (some "groupBySizeDataFrameRule requires maxRecords < 2^63 for Int64 fit")), c)

@[reducible] def groupBySizeTwoColumnsDataFrameImpl :
    RuleImpl [.privDataFrame, .pub ℕ, .pub ℕ] .privAggSeries :=
  fun env c =>
    let df := env.lookup .here
    let i : ℕ := env.lookup (.there .here)
    let j : ℕ := env.lookup (.there (.there .here))
    match df.unit with
    | .user _ _ =>
        (.error (.domainMismatch
          (some "groupBySizeTwoColumnsDataFrameRule requires row-level DataFrame")), c)
    | .row =>
        match df.maxRecords with
        | none =>
            (.error (.domainUnbounded
              (some "groupBySizeTwoColumnsDataFrameRule requires input.maxRecords to be set")), c)
        | some N =>
            if _hN : N < 2^63 then
              match df.domain.categoricalAt i, df.domain.categoricalAt j with
              | some targets₁, some targets₂ =>
                  (.ok { value := df.value.groupbySizeByCols2 i j targets₁ targets₂,
                         layout := .flat,
                         domain := [countValueDomain N],
                         bound := [{ l0 := none, l1 := some (.nat df.bound), linf := none, l2 := none }] },
                   c)
              | _, _ =>
                  (.error (.domainMismatch
                    (some "groupBySizeTwoColumnsDataFrameRule requires two categorical groupby columns")), c)
            else
              (.error (.valueError
                (some "groupBySizeTwoColumnsDataFrameRule requires maxRecords < 2^63 for Int64 fit")), c)

@[python_unfold]
def nonKeyColumns (i n : ℕ) : List ℕ :=
  (List.range n).filter (fun j => j ≠ i)

/-- Collect bounded-integer metadata for every non-key column. `mapM`
    preserves failure when any selected column lacks such a bound. -/
@[python_helper]
def perColumnMaxAbs? (i : ℕ) (pd : ProdDomain) : Option (List ℕ) :=
  (nonKeyColumns i pd.length).mapM
    (fun j => (pd[j]?).bind ValueDomain.intMaxAbs?)

@[python_helper]
def perColumnMaxAbsAll? (pd : ProdDomain) : Option (List ℕ) :=
  (List.range pd.length).mapM
    (fun j => (pd[j]?).bind ValueDomain.intMaxAbs?)

/-- Output sum domains: column `j` has interval `[-N*Cj, N*Cj]`. -/
-- Auto-unfold list expands the `maxAbsList.map (fun C => ...)` body
-- through `List.map` + `IntDomain.interval` annotation.
@[python_unfold]
def outputDomainList (N : ℕ) (maxAbsList : List ℕ) : List ValueDomain :=
  maxAbsList.map (fun C =>
    .int64 (.intRange (IntDomain.interval
      (-(((N * C : ℕ) : ℤ)))
      (((N * C : ℕ) : ℤ))
      (by omega))))

/-- Output per-column L1 bounds: column `j` has sensitivity `B*Cj`. -/
-- Auto-unfold list expands through `List.map` + `AggBound.mk` ctor.
@[python_unfold]
def outputBoundList (B : ℕ) (maxAbsList : List ℕ) : List AggBound :=
  maxAbsList.map (fun C => { l0 := none, l1 := some (.nat (B * C)), linf := none, l2 := none })

/-- The fast-path guard for `groupBySum`-style aggregates: every
    per-column max-abs `C` fits within `Int64.maxValue.toNatClampNeg`
    when multiplied by the per-user record cap `N`. Defined via
    `List.all` so the extractor can render it as a Python comprehension. -/
-- Auto-unfold list (PrivJail/Extractor/Python.lean) expands the body
-- through `List.all` + `decide` lowering; no `@[python_prim]` needed.
@[python_unfold]
def maxAbsFits (N : ℕ) (Cs : List ℕ) : Bool :=
  Cs.all (fun C => decide (N * C ≤ Int64.maxValue.toInt.natAbs))

@[reducible] def groupBySumDataFrameImpl :
    RuleImpl [.privDataFrame, .pub ℕ] .privAggDataFrame :=
  fun env c =>
    let df := env.lookup .here
    let keyCol : ℕ := env.lookup (.there .here)
    match df.unit with
    | .user _ _ =>
        (.error (.domainMismatch
          (some "groupBySumDataFrameRule requires row-level DataFrame")), c)
    | .row =>
        match df.maxRecords with
        | none =>
            (.error (.domainUnbounded
              (some "groupBySumDataFrameRule requires input.maxRecords to be set")), c)
        | some N =>
            if _hcols : df.value.columns.length = df.domain.length then
              match df.domain.categoricalAt keyCol with
              | none =>
                  (.error (.domainMismatch
                    (some "groupBySumDataFrameRule requires a categorical groupby column")), c)
              | some targets =>
                  match perColumnMaxAbs? keyCol df.domain with
                  | none =>
                      (.error (.domainMismatch
                        (some "groupBySumDataFrameRule requires bounded int64 non-key columns")), c)
                  | some maxAbsList =>
                      if maxAbsFits N maxAbsList then
                        (.ok { value := df.value.groupbySumByCol keyCol targets,
                               layout := .byColumn,
                               domain := outputDomainList N maxAbsList,
                               bound := outputBoundList df.bound maxAbsList },
                         c)
                      else
                        (.error (.valueError
                          (some "groupBySumDataFrameRule requires N * maxAbs(col) to fit Int64")), c)
            else
              (.error (.domainMismatch
                (some "groupBySumDataFrameRule requires schema/columns length agreement")), c)

@[reducible] def sumDataFrameImpl : RuleImpl [.privDataFrame] .privAggSeries :=
  fun env c =>
    let df := env.lookup .here
    match df.unit with
    | .user _ _ =>
        (.error (.domainMismatch
          (some "sumDataFrameRule requires row-level DataFrame")), c)
    | .row =>
        match df.maxRecords with
        | none =>
            (.error (.domainUnbounded
              (some "sumDataFrameRule requires input.maxRecords to be set")), c)
        | some N =>
            if _hcols : df.value.columns.length = df.domain.length then
              match perColumnMaxAbsAll? df.domain with
              | none =>
                  (.error (.domainMismatch
                    (some "sumDataFrameRule requires bounded int64 columns")), c)
              | some maxAbsList =>
                  if maxAbsFits N maxAbsList then
                    let sums := df.value.sumInt64Series
                    (.ok { value := sums,
                           layout := .byValue,
                           domain := outputDomainList N maxAbsList,
                           bound := outputBoundList df.bound maxAbsList },
                     c)
                  else
                    (.error (.valueError
                      (some "sumDataFrameRule requires N * maxAbs(col) to fit Int64")), c)
            else
              (.error (.domainMismatch
                (some "sumDataFrameRule requires schema/columns length agreement")), c)

end PrivJail
