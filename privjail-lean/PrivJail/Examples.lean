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

import PrivJail.Program.Builder
import PrivJail.Program.Proof
import PrivJail.Raw.Numpy
import PrivJail.Rules.Scalar
import PrivJail.Rules.NDArray
import PrivJail.Rules.Series
import PrivJail.Rules.DataFrame
import PrivJail.Rules.AggNDArray

namespace PrivJail

open scoped Program.Builder.ProgramDo

/-! ### Input wrappers

`DBSpec.Input` is a proof-carrying Subtype, so example call sites must
wrap a raw `DBSpec.RawInput` value together with a `ValidInput` proof.
The helpers below state the unfolded
validity body in the parameter type, which lets `by decide` synthesise
the proof when `ValidInput` itself isn't transparent to instance
search (the dependent match prevents auto-unfolding). DataFrame inputs
take an explicit proof since `ProdDomain.checkDataFrame` carries an
unbounded `∀` and isn't decidable. -/

private def asNDArrayInput {κ : NDArrayDType} {ps : PrivShape} {mr : Option ℕ}
    (D : RawNDArray κ.denote)
    (h : D.Valid ∧ shapeValid ps D.shape ∧ hasOneRecordAxis ps ∧
         recordsCappedBy mr (D.recordsAlongBottom ps) := by decide) :
    (DBSpec.ndArray κ ps mr).Input := ⟨D, h⟩

private def asRowDataFrameInput {columns : List String} {schema : ProdDomain}
    {mr : Option ℕ} (D : RawDataFrame)
    (h : ProdDomain.checkDataFrame schema D ∧ schema.length = columns.length ∧
         D.columns = columns ∧ recordsCappedBy mr D.rows)
    (hfin : ∀ row ∈ D.rows, ∀ cell ∈ row, RawValue.FiniteCell cell := by
      exact finiteCells_of_no_float (by decide))
    (hidx : RawDataFrame.IndexValid D := by decide) :
    (DBSpec.dataFrame .row columns schema mr).Input :=
  ⟨D, h.1, h.2.1, h.2.2.1, h.2.2.2, trivial, hfin, hidx⟩

private def asUserDataFrameInput {key : ℕ} {columns : List String}
    {schema : ProdDomain} {mr : Option ℕ} (D : RawDataFrame)
    (h : ProdDomain.checkDataFrame schema D ∧ schema.length = columns.length ∧
         D.columns = columns ∧ recordsCappedBy mr D.rows)
    (hfin : ∀ row ∈ D.rows, ∀ cell ∈ row, RawValue.FiniteCell cell := by
      exact finiteCells_of_no_float (by decide))
    (hidx : RawDataFrame.IndexValid D := by decide) :
    (DBSpec.dataFrame (.user key none) columns schema mr).Input :=
  ⟨D, h.1, h.2.1, h.2.2.1, h.2.2.2, trivial, hfin, hidx⟩

/-! Basic examples demonstrating PrivJail programs. -/

/-! ## Pattern: verified `DBProgram`

Build a reference-normal `Program` with `program%`: initial inputs use
`arg n`, intermediate values are named by `let`, and verified operations use
`call rule with [...]`. Wrap that program in a `DBProgram`. The bundled
`sound` field is a proposition, so Lean erases the proof at runtime while
soundness is derived structurally from the referenced rules. -/

/-! Pandas-style examples on `DBSpec.dataFrame` are the canonical public
    examples. See the "DataFrame examples" section below for
    `dfSumSalary`, `dfFilteredSumSalary`, `dfDept1Sum`, `dfNumRows`,
    `dfNumCols`, and `dfAsNDArray`. -/

/-! ### Dynamic ndarray pipeline examples -/

/-! Dynamic DP-SGD: l1ClipRows → sumRows on dynamic ndarrays.

  Pipeline:
    1. init gradients (3×2 dynamic ndarray, pshape [record, fixed 2], bound=1)
    2. clipL1RowsInt64NDArrayRule C=3 → clipped (domain .recordL1Le 3)
    3. sumRowsL1NDArrayRule → aggregated gradient list, bound = 1 * 3 = 3
-/
def dpSgdExample :
    DBProgram (.ndArray .int64 [.record, .fixed 2] (some 3))
              .privAggNDArray where
  program := program% (input := arg 0) do
    let lo ← pub (-3 : Int64)
    let hi ← pub (3 : Int64)
    let clipped ← call clipInt64NDArrayRule with [input, lo, hi]
    let radius ← pub (3 : Int)
    let l1Clipped ← call clipL1RowsInt64NDArrayRule with [clipped, radius]
    return call sumRowsL1NDArrayRule with [l1Clipped]

-- Compile-time: bound.head.l1 = 1 * (2+1) = 3 (input bound 1, clip cap C+1=3)
example : (dpSgdExample.run (asNDArrayInput ⟨[3, 2], [1, 0, 0, 1, 1, 1]⟩)).map
    (fun w => w.bound.head?.bind AggBound.l1) = .ok (some (.nat 3)) := rfl

/-! Composed float `sum(axis=0)` end-to-end example.

  Pipeline extends `dpSgdExample` with `descaleInt64ToFloat64AggNDArrayRule`
  and mirrors the Python `_sum_record_axis` flow:

    quantized-int aggregate (sumRowsAgg)
      → descale by 2^(-k)
      → float aggregate (`PrivAggNDArray` with `.float64` value).

  The descale `k` is exposed as a public `Int` Program binding (in the
  runtime Python pipeline it is computed by `_quantize`; here we
  use a fixed `k = 3` so the test is self-contained).
-/
def dpSgdExampleFloat :
    DBProgram (.ndArray .int64 [.record, .fixed 2] (some 3))
              .privAggNDArray where
  program := program% (input := arg 0) do
    let lo ← pub (-3 : Int64)
    let hi ← pub (3 : Int64)
    let clipped ← call clipInt64NDArrayRule with [input, lo, hi]
    let radius ← pub (3 : Int)
    let l1Clipped ← call clipL1RowsInt64NDArrayRule with [clipped, radius]
    let summed ← call sumRowsL1NDArrayRule with [l1Clipped]
    let scale ← pub (3 : Int)
    return call descaleInt64ToFloat64AggNDArrayRule with [summed, scale]

example : (dpSgdExampleFloat.run (asNDArrayInput ⟨[3, 2], [1, 0, 0, 1, 1, 1]⟩)).map
    (fun w =>
      (match w.value with | .float64 _ => true | _ => false,
       w.shape,
       match w.domain.head? with
         | some (.float64 _ _ _ _) => true | _ => false,
       match w.bound.head? with
         | some { l1 := some (.dyadic 3 3), .. } => true | _ => false)) =
    .ok (true, [2], true, true) := by native_decide

/-! ### Public bound extraction

  Demonstrate `ndArrayBoundRule`: extract the tracked sensitivity bound as a
  public `Nat` whose value is verifiably DB-independent. -/

/-- Public verified program: extract the tracked bound. -/
def boundExtraction :
    DBProgram (.ndArray .int64 [.record, .fixed 2] none) (.pub Nat) where
  program := program% (input := arg 0) do
    let lo ← pub (-3 : Int64)
    let hi ← pub (3 : Int64)
    let clipped ← call clipInt64NDArrayRule with [input, lo, hi]
    let radius ← pub (3 : Int)
    let l1Clipped ← call clipL1RowsInt64NDArrayRule with [clipped, radius]
    return call ndArrayBoundRule with [l1Clipped]

example : boundExtraction.run (asNDArrayInput ⟨[3, 2], [1, 0, 0, 1, 1, 1]⟩) = .ok (1 : ℕ) := rfl

-- The same program returns the same public Nat on a different valid input.
example : boundExtraction.run (asNDArrayInput ⟨[2, 2], [10, 20, 30, 40]⟩) = .ok (1 : ℕ) := rfl

section ListGetProgramTests

/-! Dynamic list lookup remains here because it exercises public computed
indices and paired-run error stability, beyond the Builder's expansion tests. -/

private def dynamicListGet :
    Program [.pub Nat, .list (.pub Nat)] (.pub Nat) :=
  program% (index := arg 0, values := arg 1) do
    let value ← listGet values index
    return value

example : dynamicListGet.eval (.cons 1 (.cons [10, 20] .nil)) 7 =
    (.ok 20, 7) := rfl

example : dynamicListGet.eval (.cons 2 (.cons [10, 20] .nil)) 7 =
    (.error .indexError, 7) := rfl

private def publicIndexIdentityRule : Rule [.pub Nat] (.pub Nat) :=
  (program% (index := arg 0) do
    return index : Program [.pub Nat] (.pub Nat)).toRule

private def ruleIndexedListGet :
    Program [.list (.pub Nat), .pub Nat] (.pub Nat) :=
  program% (values := arg 0, index := arg 1) do
    let verifiedIndex ← call publicIndexIdentityRule with [index]
    let value ← listGet values verifiedIndex
    return value

example : ruleIndexedListGet.eval (.cons [10, 20] (.cons 1 .nil)) 7 =
    (.ok 20, 7) := rfl

example : ruleIndexedListGet.eval (.cons [10, 20] (.cons 2 .nil)) 7 =
    (.error .indexError, 7) := rfl

/-- Public-index equality and list control preserve list length, so paired
runs cannot disagree about whether the same concrete index is in bounds. -/
example {a : CoreTy} (j j' : Nat) (xs ys : List a.denote)
    (hindex : j = j') (hlists : List.Forall₂ (ControlRel a) xs ys) :
    let p : Program [.pub Nat, .list a] a :=
      program% (index := arg 0, values := arg 1) do
        let value ← listGet values index
        return value
    (p.eval (.cons j (.cons xs .nil)) 0).1 = .error .indexError ↔
      (p.eval (.cons j' (.cons ys .nil)) 0).1 = .error .indexError := by
  subst j'
  have hlen := hlists.length_eq
  simp only [Program.eval, Env.lookup]
  cases hx : xs[j]? <;> cases hy : ys[j]? <;> simp_all

end ListGetProgramTests

/-! `dfDept1Sum` demonstrates the `privDataFrame` group-by pipeline. -/

-- Rank-2 ndarray shape accessor: returns a pair (fixedDim : pub Nat,
-- recordCount : privNat). Requires pshape `[.fixed M, .record]`.
/-- Rank-2 ndarray shape: `(M, recordCount)` as a (pub Nat, privNat) pair.
    Built with the `Program` builders so soundness is automatic. -/
def shape2D :
    DBProgram (.ndArray .int64 [.fixed 2, .record] none)
              (.pair (.pub Nat) .privNat) where
  program := program% (input := arg 0) do
    return call shape2DFixedRecordNDArrayRule with [input]

example : (shape2D.run (asNDArrayInput ⟨[2, 3], [1, 0, 1, 0, 1, 1]⟩)).map
    (fun p => (p.1, p.2.value, p.2.bound)) = .ok ((2 : ℕ), 3, 1) := rfl

/-! ### Recursive output guarantees

  An `OutputRel` shape mirrors the output type: `.pub α`
  collapses to equality, private outputs give a distance bound under
  adjacency, and `.pair` outputs decompose component-wise.

  The user-facing way to obtain one is `DBProgram.output_guarantee`,
  which bundles the `ProgramSound` proof internally. -/

-- For `.pair (.pub Nat) .privNat`, the public component is equal across
-- runs (no adjacency needed) and the private component is distance-
-- bounded under adjacency. User-facing form via `DBProgram`.
example {D D' : (DBSpec.ndArray .int64 [.fixed 2, .record] none).Input}
    {p₁ : Nat × PrivNat}
    (h : shape2D.run D = .ok p₁)
    (hAdj : (DBSpec.metric (.ndArray .int64 [.fixed 2, .record] none)).dist D D' ≤ 1) :
    ∃ p₂, shape2D.run D' = .ok p₂ ∧
      p₁.1 = p₂.1 ∧
      Metric.nat.dist p₁.2.value p₂.2.value ≤ p₁.2.bound := by
  obtain ⟨p₂, hrun', hpub, hpriv⟩ := shape2D.output_guarantee h
  exact ⟨p₂, hrun', hpub, hpriv hAdj⟩

/-! ### DataFrame examples (DBSpec.dataFrame)

  Pandas-style programs whose input database is a `RawDataFrame`. The
  database type `.dataFrame schema` declares the column schema as a
  `ProdDomain`. `loadDB` produces a `privDataFrame` carrying that
  schema as its `domain`; `columnByIndexDataFrameRule i` reads the column kind from the
  schema and returns a `privSeries` of the appropriate kind. -/

/-- Column names for the `[age, salary]` schema. Public metadata. -/
def empColumns : List String := ["age", "salary"]

/-- Two-column int schema: `[age, salary]`. -/
def empSchema : ProdDomain := [ValueDomain.int64 .any, ValueDomain.int64 .any]

/-- Sum-of-salaries program operating on a `DBSpec.dataFrame` DB:
    `df['salary'].clip(0, 100).sum()`. -/
def dfSumSalary : DBProgram (.dataFrame .row empColumns empSchema (some 10)) .privInt where
  program := program% (df := arg 0) do
    let salaryIndex ← pub (1 : Nat)
    let salary ← call columnByIndexDataFrameRule with [df, salaryIndex]
    let lo ← pub (0 : Int64)
    let hi ← pub (100 : Int64)
    let clipped ← call clipInt64SeriesRule with [salary, lo, hi]
    return call sumInt64SeriesRule with [clipped]

/-- Sample `RawDataFrame`: 3 employees, columns `[age, salary]`. -/
def empDF : RawDataFrame := {
  columns := empColumns,
  rows := [
    [.int64 50, .int64 80],
    [.int64 30, .int64 60],
    [.int64 45, .int64 90]
  ]
}

/-- Generic checkDataFrame witness for `[int64 .any, int64 .any]`-schema
    DataFrames whose rows are all length-2 lists of `.int64` cells. Used
    by `empDFInput` and `deptDF`-without-categorical-witness paths;
    `deptDFInput`'s strictly stronger categorical witness is below. -/
private theorem checkDataFrame_int64Any2 (df : RawDataFrame)
    (hRows : ∀ row ∈ df.rows,
      ∃ a b : Int64, row = [.int64 a, .int64 b]) :
    ProdDomain.checkDataFrame
      [ValueDomain.int64 .any, ValueDomain.int64 .any] df := by
  refine ⟨?_, ?_⟩
  · intro row hrow
    obtain ⟨a, b, hab⟩ := hRows row hrow
    subst hab; rfl
  · intro i d hpd row hrow
    obtain ⟨a, b, hab⟩ := hRows row hrow
    subst hab
    match i, hpd with
    | 0, hpd0 =>
        simp at hpd0; subst hpd0; trivial
    | 1, hpd1 =>
        simp at hpd1; subst hpd1; trivial
    | _ + 2, hpdn => simp at hpdn

/-- `empDF` wrapped as a valid input for the `[age, salary]` DB type. -/
private def empDFInput : (DBSpec.dataFrame .row empColumns empSchema (some 10)).Input :=
  asRowDataFrameInput empDF
    ⟨checkDataFrame_int64Any2 empDF
       (by intro row hrow
           simp [empDF] at hrow
           rcases hrow with rfl | rfl | rfl
           · exact ⟨50, 80, rfl⟩
           · exact ⟨30, 60, rfl⟩
           · exact ⟨45, 90, rfl⟩),
     rfl, rfl, by decide⟩

section ProgramBuilderOrderTests

private def builderPairCounterOrder :
    Program [.privDataFrame] (.pair .privDataFrame .privDataFrame) :=
  program% (df := arg 0) do
    let count ← pub (1 : Nat)
    let left ← call headRowsDataFrameRule with [df, count]
    let right ← call tailRowsDataFrameRule with [df, count]
    return pair left right

private def builderPairCounterTrace :
    Result PrivJailError (Nat × Nat × Nat) :=
  let initial :=
    (DBSpec.initValue
      (.dataFrame .row empColumns empSchema (some 10)) empDFInput 0).1
  match builderPairCounterOrder.eval (.cons initial .nil) 7 with
  | (.ok (left, right), c) => .ok (left.align, right.align, c)
  | (.error e, _) => .error e

-- The left operation receives counter 7, then the right receives 8.
example : builderPairCounterTrace = .ok (7, 8, 9) := rfl

private def builderPairFirstError :
    Program [.list (.pub Nat), .privDataFrame]
      (.pair (.pub Nat) .privDataFrame) :=
  program% (values := arg 0, df := arg 1) do
    let index ← pub (1 : Nat)
    let first ← listGet values index
    let count ← pub (1 : Nat)
    let second ← call headRowsDataFrameRule with [df, count]
    return pair first second

-- The failing first operand prevents the counter-incrementing second call.
example :
    let initial :=
      (DBSpec.initValue
        (.dataFrame .row empColumns empSchema (some 10)) empDFInput 0).1
    builderPairFirstError.eval (.cons [] (.cons initial .nil)) 7 =
      (.error .indexError, 7) := rfl

private def failingListOperand :
    Program [.list (.list (.pub Nat)), .privDataFrame] (.list (.pub Nat)) :=
  program% (values := arg 0) do
    let index ← pub (1 : Nat)
    let result ← listGet values index
    return result

private def counterIndexOperand :
    Program [.list (.list (.pub Nat)), .privDataFrame] (.pub Nat) :=
  program% (df := arg 1) do
    let count ← pub (1 : Nat)
    let advanced ← call headRowsDataFrameRule with [df, count]
    let index ← pub (0 : Nat)
    return index

private def listOperandFirstError :
    Program [.list (.list (.pub Nat)), .privDataFrame] (.pub Nat) :=
  Program.Builder.listGet failingListOperand counterIndexOperand

-- `Builder.listGet` evaluates the list before its index; an error in the
-- list operand prevents the counter-incrementing index program from running.
example :
    let initial :=
      (DBSpec.initValue
        (.dataFrame .row empColumns empSchema (some 10)) empDFInput 0).1
    listOperandFirstError.eval (.cons [] (.cons initial .nil)) 7 =
      (.error .indexError, 7) := rfl

end ProgramBuilderOrderTests

example : (dfSumSalary.run empDFInput).map (fun n => (n.value, n.bound)) =
    .ok (230, 100) := rfl

/-- Filtered-sum program operating on a `DBSpec.dataFrame` DB:
    `df[df['age'] > 40]['salary'].clip(0, 100).sum()`.
    Uses `columnByIndexDataFrameRule` to pull the int-kind series, `gtConstInt64SeriesRule`
    to build a bool mask, `maskDataFrameRule` to filter rows,
    `clipInt64SeriesRule` and `sumInt64SeriesRule` to aggregate. -/
def dfFilteredSumSalary : DBProgram (.dataFrame .row empColumns empSchema (some 10)) .privInt where
  program := program% (df := arg 0) do
    let ageIndex ← pub (0 : Nat)
    let age ← call columnByIndexDataFrameRule with [df, ageIndex]
    let threshold ← pub (40 : Int64)
    let mask ← call gtConstInt64SeriesRule with [age, threshold]
    let filtered ← call maskDataFrameRule with [df, mask]
    let salaryIndex ← pub (1 : Nat)
    let salary ← call columnByIndexDataFrameRule with [filtered, salaryIndex]
    let lo ← pub (0 : Int64)
    let hi ← pub (100 : Int64)
    let clipped ← call clipInt64SeriesRule with [salary, lo, hi]
    return call sumInt64SeriesRule with [clipped]

example : (dfFilteredSumSalary.run empDFInput).map (fun n => (n.value, n.bound)) =
    .ok (170, 100) := rfl

/-! ### `groupByColumnDataFrameRule` example: per-department salary sum

Schema `[dept, salary]` where `dept` carries a categorical int domain.
`groupByColumnDataFrameRule 0` reads the categories from the domain and
partitions the DataFrame; we then pick the first partition (dept=1)
and sum its salaries. No `categories` argument is required — they are
derived from the column's `ValueDomain`. -/

/-- Two departments declared as a categorical int domain. -/
def deptCategories : CategoryDomain Int64 := ⟨[1, 2], by decide⟩

/-- Column names for the `[dept, salary]` schema. -/
def deptColumns : List String := ["dept", "salary"]

/-- Schema `[dept (int categorical {1,2}), salary (int range [-100,100])]`.
    The bounded salary domain supports both clipped and direct group sums. -/
def deptSchema : ProdDomain :=
  [ValueDomain.int64 (.categorical deptCategories),
   ValueDomain.int64 (.intRange (IntDomain.interval (-100) 100 (by decide)))]

/-- Sample DataFrame: 4 employees across two departments. -/
def deptDF : RawDataFrame := {
  columns := deptColumns,
  rows := [
    [.int64 1, .int64 80],
    [.int64 2, .int64 60],
    [.int64 1, .int64 90],
    [.int64 2, .int64 40]
  ]
}

private theorem deptSalaryInRange (s : Int64)
    (h : (-100 : ℤ) ≤ s.toInt ∧ s.toInt ≤ (100 : ℤ)) :
    (IntDomain.interval (-100) 100 (by decide)).contains s.toInt :=
  (IntDomain.contains_interval (lo := (-100 : ℤ)) (hi := 100) (x := s.toInt)
    (by decide)).mpr h

/-- Every fixture row satisfies the categorical department and bounded salary
    domains carried by `deptSchema`. -/
private theorem checkDataFrame_deptSchema (df : RawDataFrame)
    (hRows : ∀ row ∈ df.rows,
      ∃ d s : Int64,
        row = [.int64 d, .int64 s] ∧ d ∈ deptCategories.categories ∧
        (IntDomain.interval (-100) 100 (by decide)).contains s.toInt) :
    ProdDomain.checkDataFrame deptSchema df := by
  refine ⟨?_, ?_⟩
  · intro row hrow
    obtain ⟨d, s, hrowEq, _, _⟩ := hRows row hrow
    subst hrowEq; rfl
  · intro i d hpd row hrow
    obtain ⟨dv, s, hrowEq, hdv, hs⟩ := hRows row hrow
    subst hrowEq
    match i, hpd with
    | 0, hpd0 =>
        simp [deptSchema] at hpd0; subst hpd0; exact hdv
    | 1, hpd1 =>
        simp [deptSchema] at hpd1; subst hpd1; exact hs
    | _ + 2, hpdn => simp [deptSchema] at hpdn

private theorem deptDF_rows_witness :
    ∀ row ∈ deptDF.rows,
      ∃ d s : Int64,
        row = [.int64 d, .int64 s] ∧ d ∈ deptCategories.categories ∧
        (IntDomain.interval (-100) 100 (by decide)).contains s.toInt := by
  intro row hrow
  simp [deptDF] at hrow
  rcases hrow with rfl | rfl | rfl | rfl
  · exact ⟨1, 80, rfl, by decide, deptSalaryInRange 80 (by native_decide)⟩
  · exact ⟨2, 60, rfl, by decide, deptSalaryInRange 60 (by native_decide)⟩
  · exact ⟨1, 90, rfl, by decide, deptSalaryInRange 90 (by native_decide)⟩
  · exact ⟨2, 40, rfl, by decide, deptSalaryInRange 40 (by native_decide)⟩

/-- `deptDF` wrapped once for all department examples. The record cap supports
    `valueCountsSeriesRule`; the bounded salary domain supports `groupBySumDataFrameRule`. -/
private def deptDFInput : (DBSpec.dataFrame .row deptColumns deptSchema (some 10)).Input :=
  asRowDataFrameInput deptDF
    ⟨checkDataFrame_deptSchema deptDF deptDF_rows_witness, rfl, rfl, by decide⟩

/-- Sum-of-salaries for the first department (`dept = 1`). Pipeline:
    `df.groupby('dept')[0]['salary'].clip(0, 100).sum()`. -/
def dfDept1Sum : DBProgram (.dataFrame .row deptColumns deptSchema (some 10)) .privInt where
  program := program% (df := arg 0) do
    let deptIndex ← pub (0 : Nat)
    let groups ← call groupByColumnDataFrameRule with [df, deptIndex]
    let groupIndex ← pub (0 : Nat)
    let firstGroup ← listGet groups groupIndex
    let salaryIndex ← pub (1 : Nat)
    let salary ← call columnByIndexDataFrameRule with [firstGroup, salaryIndex]
    let lo ← pub (0 : Int64)
    let hi ← pub (100 : Int64)
    let clipped ← call clipInt64SeriesRule with [salary, lo, hi]
    return call sumInt64SeriesRule with [clipped]

example : (dfDept1Sum.run deptDFInput).map (fun n => (n.value, n.bound)) =
    .ok (170, 100) := rfl

/-! ### `groupBySumDataFrameRule` example

`df.groupby('dept').sum()` produces one aggregate row per declared
department and sums every non-key bounded-int64 column. The key column is
dropped, so the output columns are `["salary"]`; the output bound is
per-column because `PrivAggDataFrame.layout = .byColumn`. -/

def dfDeptSalarySum :
    DBProgram (.dataFrame .row deptColumns deptSchema (some 10)) .privAggDataFrame where
  program := program% (df := arg 0) do
    let deptIndex ← pub (0 : Nat)
    return call groupBySumDataFrameRule with [df, deptIndex]

example : (dfDeptSalarySum.run deptDFInput).map (fun v =>
    (v.value.rows.map (RawRow.colInt 0), v.bound.head?.bind (·.l1))) =
    .ok ([170, 100], some (.nat 100)) := rfl

/-! ### `valueCountsSeriesRule` example

`df['dept'].value_counts()` produces a count vector with one cell per
category of the input series's categorical domain. The output type is
`.privAggSeries` whose `value : List Int64` matches pandas's int64
return type, and whose `AggBound.l1` is set to the input series's
record-axis bound (the L1 sensitivity of `value_counts` under one
record edit on the input).

`valueCountsSeriesRule` requires the input series to carry a public
`maxRecords = some N` with `N < 2^63` so the per-bin counts fit in
`Int64` without overflow. We load `deptDF` (4 rows) with
`maxRecords := some 10` and propagate the bound through `columnByIndexDataFrameRule`. -/

/-- DataFrame DB with declared `maxRecords = 10`. -/
def dfDeptValueCounts :
    DBProgram (.dataFrame .row deptColumns deptSchema (some 10)) .privAggSeries where
  program := program% (df := arg 0) do
    let deptIndex ← pub (0 : Nat)
    let dept ← call columnByIndexDataFrameRule with [df, deptIndex]
    return call valueCountsSeriesRule with [dept]

example : (dfDeptValueCounts.run deptDFInput).map (fun v =>
    (v.value.values, v.bound.head?.bind (·.l1), v.bound.head?.bind (·.l0))) =
    .ok (.int64 [2, 2], some (.nat 1), none) := rfl

/-! ### Shape queries on a `privDataFrame`

`shapeDataFrameRule` returns `(nrows, ncols)` as a `.pair .privNat (.pub ℕ)`.
The `fst` and `snd` Program DSL forms extract the components. -/

/-- `df.shape[0]`: row count as a privacy-tracked `privNat`. -/
def dfNumRows : DBProgram (.dataFrame .row empColumns empSchema (some 10)) .privNat where
  program := program% (df := arg 0) do
    let shape ← call shapeDataFrameRule with [df]
    return fst shape

/-- `df.shape[1]`: column count as `pub Int`. Python-facing public
    values are `Int`, with `Int.ofNat` widening the
    underlying schema length). -/
def dfNumCols : DBProgram (.dataFrame .row empColumns empSchema (some 10)) (.pub Int) where
  program := program% (df := arg 0) do
    let shape ← call shapeDataFrameRule with [df]
    return snd shape

example : (dfNumRows.run empDFInput).map (fun n => (n.value, n.bound)) =
    .ok (3, 1) := rfl
example : dfNumCols.run empDFInput = .ok (2 : Int) := rfl

/-! ### DataFrame → NDArray conversion (all-int columns) -/

/-- Convert `empDF` (schema `[age, salary]`, both int) to a 2D NDArray. -/
def dfAsNDArray : DBProgram (.dataFrame .row empColumns empSchema (some 10)) .privNDArray where
  program := program% (df := arg 0) do
    return call dataFrameToInt64NDArrayRule with [df]

example : (dfAsNDArray.run empDFInput).map (fun v => v.value.shape) = .ok [3, 2] := rfl


/-! ### `headByUserDataFrameRule`: user-level head-k

A user-level DataFrame with user-id column `user_id` (nat) at index 0
and `salary` column at index 1. `headByUserDataFrameRule (df, 0, 2)` keeps the
first 2 rows of each user, establishing `userBoundedBatch 0 2` on the
output (declared via `.user 0 (some 2)`).

User 1 has three rows; only the first two survive. Users 2 and 3 have
one row each and are unaffected. -/

def userColumns : List String := ["user_id", "salary"]

def userSchema : ProdDomain :=
  [ValueDomain.uint64 .any, ValueDomain.int64 .any]

/-- 5 rows across 3 users. User 1 appears 3 times. -/
def userDF : RawDataFrame := {
  columns := userColumns,
  rows := [
    [.uint64 1, .int64 100],
    [.uint64 2, .int64 200],
    [.uint64 1, .int64 150],
    [.uint64 3, .int64 50],
    [.uint64 1, .int64 120]
  ]
}

/-- `checkDataFrame` for the user schema (`[uint64 .any, int64 .any]`):
    each row is a length-2 list with `.uint64` user_id and `.int64`
    salary. -/
private theorem checkDataFrame_userSchema (df : RawDataFrame)
    (hRows : ∀ row ∈ df.rows,
      ∃ (u : UInt64) (s : Int64), row = [.uint64 u, .int64 s]) :
    ProdDomain.checkDataFrame userSchema df := by
  refine ⟨?_, ?_⟩
  · intro row hrow
    obtain ⟨u, s, hrowEq⟩ := hRows row hrow
    subst hrowEq; rfl
  · intro i d hpd row hrow
    obtain ⟨u, s, hrowEq⟩ := hRows row hrow
    subst hrowEq
    match i, hpd with
    | 0, hpd0 =>
        simp [userSchema] at hpd0; subst hpd0; trivial
    | 1, hpd1 =>
        simp [userSchema] at hpd1; subst hpd1; trivial
    | _ + 2, hpdn => simp [userSchema] at hpdn

/-- `userDF` wrapped for the user-level DB type. -/
private def userDFInput :
    (DBSpec.dataFrame (.user 0 none) userColumns userSchema none).Input :=
  asUserDataFrameInput userDF
    ⟨checkDataFrame_userSchema userDF (by
      intro row hrow
      simp [userDF] at hrow
      rcases hrow with rfl | rfl | rfl | rfl | rfl
      · exact ⟨1, 100, rfl⟩
      · exact ⟨2, 200, rfl⟩
      · exact ⟨1, 150, rfl⟩
      · exact ⟨3, 50, rfl⟩
      · exact ⟨1, 120, rfl⟩),
     rfl, rfl, trivial⟩

/-- `headByUserDataFrameRule` applied with key = 0 (user_id column), k = 2.
    Output unit is `.user 0 (some 2)` declaring max-frequency 2. -/
def userDFHead2 :
    DBProgram (.dataFrame (.user 0 none) userColumns userSchema none) .privDataFrame where
  program := program% (df := arg 0) do
    let key ← pub (0 : Nat)
    let count ← pub (2 : Int)
    return call headByUserDataFrameRule with [df, key, count]

example : (userDFHead2.run userDFInput).map (fun df =>
    (df.value.rows.map (RawRow.colNat 0), df.bound, df.unit)) =
    .ok ([1, 2, 1, 3], 1, DFPrivacyUnit.user 0 (some 2)) := by
  native_decide

/-! ### `columnByIndexUserDataFrameRule`: user-level column projection

`user_df["salary"]` without converting to row-level. The output Series
has `bound = none` (a user's row count is uncapped) and inherits the
DataFrame's align id. -/

/-- `user_df["salary"]` via the composed name-based rule. -/
def userDFSalary :
    DBProgram (.dataFrame (.user 0 none) userColumns userSchema none)
      .privSeries where
  program := program% (df := arg 0) do
    let name ← pub ("salary" : String)
    return call columnByNameUserDataFrameRule with [df, name]

example : (userDFSalary.run userDFInput).map (fun s =>
    (s.value.toRawValues, s.bound)) =
    .ok ([.int64 100, .int64 200, .int64 150, .int64 50, .int64 120], none) := by
  native_decide

/-! ### Comparison on a user-level column

`user_df["salary"] > 110` produces a Bool Series with `bound = none`
that still aligns with the source DataFrame (same record list). -/

/-- `(user_df, user_df["salary"] > 110)` — DataFrame plus mask, to
    compare align ids and check the mask contents. -/
def userDFSalaryGt110Pair :
    DBProgram (.dataFrame (.user 0 none) userColumns userSchema none)
      (.pair .privDataFrame .privSeries) where
  program := program% (df := arg 0) do
    let name ← pub ("salary" : String)
    let salary ← call columnByNameUserDataFrameRule with [df, name]
    let threshold ← pub (110 : Int64)
    let mask ← call gtConstInt64SeriesRule with [salary, threshold]
    return pair df mask

example : (userDFSalaryGt110Pair.run userDFInput).map (fun p =>
    (p.2.value.values.toBoolList, p.2.bound, p.1.align == p.2.align)) =
    .ok ([false, true, true, false, true], none, true) := by
  native_decide

/-! ### User-level filter pipeline

`user_df[user_df["salary"] > 110]` — the full user-level filter chain:
column projection (bound = none) → comparison (bound = none) →
`maskUserDataFrameRule`. The filtered output keeps the user-level unit
and the user-batch bound; the mask's missing LCS bound is never
consulted. -/

def userDFFilteredGt110 :
    DBProgram (.dataFrame (.user 0 none) userColumns userSchema none)
      .privDataFrame where
  program := program% (df := arg 0) do
    let name ← pub ("salary" : String)
    let salary ← call columnByNameUserDataFrameRule with [df, name]
    let threshold ← pub (110 : Int64)
    let mask ← call gtConstInt64SeriesRule with [salary, threshold]
    return call maskUserDataFrameRule with [df, mask]

example : (userDFFilteredGt110.run userDFInput).map (fun df =>
    (df.value.rows.map (RawRow.colNat 0), df.unit, df.bound)) =
    .ok ([2, 1, 1], DFPrivacyUnit.user 0 none, 1) := by
  native_decide

/-! ### Finite consumers reject `bound = none`

`user_df["salary"].sum()` must fail clearly: the projected Series has
no finite standalone bound, and `sumInt64SeriesRule` requires one via
`requireBound`. -/

def userDFSalarySum :
    DBProgram (.dataFrame (.user 0 none) userColumns userSchema none)
      .privInt where
  program := program% (df := arg 0) do
    let name ← pub ("salary" : String)
    let salary ← call columnByNameUserDataFrameRule with [df, name]
    return call sumInt64SeriesRule with [salary]

example : (userDFSalarySum.run userDFInput).map (fun v => v.2) =
    .error (.domainUnbounded
      (some "operation requires a finite standalone sensitivity bound")) := by
  native_decide

/-! ### Direct user-level shape

`shape` on a user-level DataFrame must not materialize a row-level
view: `shapeUserDataFrameRule` reads `nrows` directly with the `k * bound`
bridge, leaving the counter and align registry untouched. -/

/-- `df.groupby("user_id").head(2).shape` — head-by-user establishes
    `maxFreq = 2`, then the direct user-level shape branch applies. -/
def userDFShapeAfterHead :
    DBProgram (.dataFrame (.user 0 none) userColumns userSchema none)
      (.pair .privNat (.pub Int)) where
  program := program% (df := arg 0) do
    let key ← pub (0 : Nat)
    let count ← pub (2 : Int)
    let head ← call headByUserDataFrameRule with [df, key, count]
    return call shapeDataFrameRule with [head]

example : (userDFShapeAfterHead.run userDFInput).map
    (fun p => (p.1.value, p.1.bound, p.2)) = .ok (4, 2, 2) := by
  native_decide

-- The counter bumps are the DB init plus headByUserDataFrameRule's fresh align;
-- `shape` itself adds none, so it equals the counter of the head-only
-- prefix program.
example : (userDFShapeAfterHead.program.evalDB userDFInput).2
    = (userDFHead2.program.evalDB userDFInput).2 := by native_decide

/-! ### `userToRowDataFrameRule`: user-level → row-level via bridge theorem

The paper-aligned user-level DP pipeline composes:

  user-level DB (`.user 0 none`, bound = 1)
    → `headByUserDataFrameRule (0, k=2)`     -- establish maxFreq, bound still = 1
    → `userToRowDataFrameRule`         -- back to .row, bound = k * 1 = 2

The output is a `.row` DataFrame at the row-LCS metric, with bound `k`
that absorbs the user-batch → row-LCS scaling factor (bridge theorem
`userBatchDist_lcs_bridge`). Downstream row-level rules (numerical
aggregates, mechanisms) can be applied normally. -/

/-- Head-by-user followed by flatten back to row-level. -/
def userDFHead2ToRow :
    DBProgram (.dataFrame (.user 0 none) userColumns userSchema none) .privDataFrame where
  program := program% (df := arg 0) do
    let key ← pub (0 : Nat)
    let count ← pub (2 : Int)
    let head ← call headByUserDataFrameRule with [df, key, count]
    return call userToRowDataFrameRule with [head]

example : (userDFHead2ToRow.run userDFInput).map (fun df =>
    (df.value.rows.map (RawRow.colNat 0), df.unit, df.bound)) =
    .ok ([1, 2, 1, 3], DFPrivacyUnit.row, 2) := by
  native_decide

/-! ### DB output guarantee

The verified `DBProgram` bundle exposes `output_guarantee` without requiring
callers to supply its internal `ProgramSound` proof. -/

-- User-facing theorem: no `ProgramSound` argument is required;
-- `boundExtraction.output_guarantee` bundles it internally.
example {D D' : (DBSpec.ndArray .int64 [.record, .fixed 2] none).Input}
    {n : ℕ} (h : boundExtraction.run D = .ok n) :
    boundExtraction.run D' = .ok n := by
  obtain ⟨n', hrun', heq⟩ := boundExtraction.output_guarantee h
  subst heq
  exact hrun'

end PrivJail
