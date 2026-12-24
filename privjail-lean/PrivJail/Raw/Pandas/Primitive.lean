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

import PrivJail.Raw.Pandas.Model
import PrivJail.Raw.Numpy.Basic
import PrivJail.Extractor.Attributes

/-!
  Raw DataFrame primitive layer: pandas / NumPy raw API boundaries.
  This file contains `@[python_prim*]`, `@[python_prim_method]`,
  and `@[python_prim_infix]` declarations that normally map Lean defs
  to one pandas/NumPy API operation. Documented
  fused exceptions cover terminal consumers whose intermediate pandas object
  is not a stable Lean value, and immutable wrappers around pandas mutation.

  Higher-level composed pipelines (groupby materialization, quantize
  chains, etc.) live in
  `PrivJail/Raw/Pandas/Derived.lean`. Structural facts needed by
  those compositions live in `PrivJail/Raw/Pandas/Proofs/PrimitiveFacts.lean`; all other
  primitive theorems live in `Proofs/Primitive.lean`.

  This module contains executable raw-boundary definitions and their
  extraction attributes. Aggregate output fixed-dtype casts stay as
  primitive boundaries because `astype('int64')` is the pandas API that
  materializes fixed-width aggregate buffers.
-/

/-! ### Raw pandas representation registrations -/

register_python_prim_inline PrivJail.floatBits "{0}"
register_python_prim_inline PrivJail.floatOfBits "{0}"
register_python_prim_inline PrivJail.RawValue.missing "pd.NA"

register_python_prim_inline PrivJail.RawSeriesValues.toInt64List "{0}"
register_python_prim_inline PrivJail.RawSeriesValues.toUInt64List "{0}"
register_python_prim_inline PrivJail.RawSeriesValues.toBoolList "{0}"
register_python_prim_inline PrivJail.RawSeriesValues.toStringList "{0}"
register_python_prim_inline PrivJail.RawSeriesValues.toFloat64List "{0}"
register_python_prim_inline PrivJail.RawSeriesValues.length "{0}.shape[0]"

register_python_prim_inline PrivJail.RawSeries.toRawValues
  "list({0}.to_numpy(dtype=object, copy=False))"

register_python_ctor PrivJail.RawSeriesValues.int64 "int64" "payload"
register_python_ctor PrivJail.RawSeriesValues.nullableInt64 "nullableInt64" "payload"
register_python_ctor PrivJail.RawSeriesValues.uint64 "uint64" "payload"
register_python_ctor PrivJail.RawSeriesValues.nullableUInt64 "nullableUInt64" "payload"
register_python_ctor PrivJail.RawSeriesValues.bool "bool" "payload"
register_python_ctor PrivJail.RawSeriesValues.nullableBool "nullableBool" "payload"
register_python_ctor PrivJail.RawSeriesValues.string "string" "payload"
register_python_ctor PrivJail.RawSeriesValues.nullableString "nullableString" "payload"
register_python_ctor PrivJail.RawSeriesValues.float64 "float64" "payload"
register_python_ctor PrivJail.RawSeriesValues.nullableFloat64 "nullableFloat64" "payload"

namespace PrivJail

/-! ### Representation and positional materialization boundaries -/

namespace RawSeries

@[python_prim_inline "np.asarray({0})"]
def toPositionalValues (s : RawSeries) : List RawValue := s.toRawValues

end RawSeries

namespace RawIndex

@[python_prim_inline
  "pd.MultiIndex.from_product([{0}, {1}], names=[{2}, {3}])"]
def multiIndexFromProduct (targets₁ targets₂ : List RawValue)
    (_name₁ _name₂ : String) : RawIndex :=
  (RawDataFrame.groupbyPairTargets targets₁ targets₂).map (fun p =>
    RawIndexValue.tuple [p.1, p.2])

end RawIndex

@[python_prim_inline "list({0}.columns)"]
def rawDataFrameColumnNames (df : RawDataFrame) : List String :=
  df.columns

namespace SeriesPrim

@[python_prim_inline "{0}.astype('float64')"]
def toFloatView (xs : List UInt64) : List Float := xs.map floatOfBits

@[python_prim_method "clip"]
def clipFloatView (lo hi : Float) (xs : List Float) : List Float :=
  xs.map (SeriesPrim.clipFloatCell lo hi)

@[python_prim_inline "({1} * {0})"]
def mulConstFloatView (a : Float) (xs : List Float) : List Float :=
  xs.map (fun x => x * a)

@[python_prim_inline "{0}.astype('int64')"]
def floatViewToInt64 (xs : List Float) : List Int64 :=
  xs.map Float.toInt64

end SeriesPrim

namespace RawSeries

@[python_prim_inline "pd.Series({1}, index={0}.index, name={0}.name, dtype='int64')"]
def withInt64Values (s : RawSeries) (xs : List Int64) : RawSeries :=
  { s with values := .int64 xs }

@[python_prim_inline "pd.Series({1}, index={0}.index, name={0}.name, dtype='bool')"]
def withBoolValues (s : RawSeries) (xs : List Bool) : RawSeries :=
  { s with values := .bool xs }

@[python_prim_inline
  "(np.asarray({0}.array, dtype='int64') + np.asarray({1}.array, dtype='int64')).tolist()"]
def addIntSeriesArray (s1 s2 : RawSeries) : List Int64 :=
  s1.values.toInt64List.zipWith (fun x y => x + y) s2.values.toInt64List

@[python_prim_inline
  "(np.asarray({0}.array, dtype='int64') - np.asarray({1}.array, dtype='int64')).tolist()"]
def subIntSeriesArray (s1 s2 : RawSeries) : List Int64 :=
  s1.values.toInt64List.zipWith (fun x y => x - y) s2.values.toInt64List

@[python_prim_inline
  "(np.asarray({0}.array, dtype='int64') * np.asarray({1}.array, dtype='int64')).tolist()"]
def mulIntSeriesArray (s1 s2 : RawSeries) : List Int64 :=
  s1.values.toInt64List.zipWith (fun x y => x * y) s2.values.toInt64List

@[python_eval_context "np.errstate(divide='ignore', invalid='ignore', over='ignore')",
  python_prim_inline
    "np.floor_divide(np.asarray({0}.array, dtype='int64'), np.asarray({1}.array, dtype='int64')).tolist()"]
def floorDivIntSeriesArray (s1 s2 : RawSeries)
    (_hden : ∀ d ∈ s2.values.toInt64List, d ≠ 0) : List Int64 :=
  s1.values.toInt64List.zipWith
    (fun x y => Int64.ofInt (Int.fdiv x.toInt y.toInt)) s2.values.toInt64List

@[python_prim_inline
  "np.less(np.asarray({0}.array, dtype='int64'), np.asarray({1}.array, dtype='int64')).tolist()"]
def ltIntSeriesArray (s1 s2 : RawSeries) : List Bool :=
  s1.values.toInt64List.zipWith (fun x y => decide (x < y)) s2.values.toInt64List

@[python_prim_inline
  "np.less_equal(np.asarray({0}.array, dtype='int64'), np.asarray({1}.array, dtype='int64')).tolist()"]
def leIntSeriesArray (s1 s2 : RawSeries) : List Bool :=
  s1.values.toInt64List.zipWith (fun x y => decide (x ≤ y)) s2.values.toInt64List

@[python_prim_inline
  "np.greater(np.asarray({0}.array, dtype='int64'), np.asarray({1}.array, dtype='int64')).tolist()"]
def gtIntSeriesArray (s1 s2 : RawSeries) : List Bool :=
  s1.values.toInt64List.zipWith (fun x y => decide (x > y)) s2.values.toInt64List

@[python_prim_inline
  "np.greater_equal(np.asarray({0}.array, dtype='int64'), np.asarray({1}.array, dtype='int64')).tolist()"]
def geIntSeriesArray (s1 s2 : RawSeries) : List Bool :=
  s1.values.toInt64List.zipWith (fun x y => decide (x ≥ y)) s2.values.toInt64List

@[python_prim_inline
  "np.equal(np.asarray({0}.array, dtype='int64'), np.asarray({1}.array, dtype='int64')).tolist()"]
def eqIntSeriesArray (s1 s2 : RawSeries) : List Bool :=
  s1.values.toInt64List.zipWith (fun x y => decide (x = y)) s2.values.toInt64List

@[python_prim_inline
  "np.not_equal(np.asarray({0}.array, dtype='int64'), np.asarray({1}.array, dtype='int64')).tolist()"]
def neIntSeriesArray (s1 s2 : RawSeries) : List Bool :=
  s1.values.toInt64List.zipWith (fun x y => decide (x ≠ y)) s2.values.toInt64List

@[python_prim_inline
  "np.logical_and(np.asarray({0}.array, dtype=bool), np.asarray({1}.array, dtype=bool)).tolist()"]
def andBoolSeriesArray (s1 s2 : RawSeries) : List Bool :=
  s1.values.toBoolList.zipWith (fun x y => x && y) s2.values.toBoolList

@[python_prim_inline
  "np.logical_or(np.asarray({0}.array, dtype=bool), np.asarray({1}.array, dtype=bool)).tolist()"]
def orBoolSeriesArray (s1 s2 : RawSeries) : List Bool :=
  s1.values.toBoolList.zipWith (fun x y => x || y) s2.values.toBoolList

@[reducible, python_prim_inline "int({0}.sum())"]
def sumInt64 (s : RawSeries) : ℤ :=
  SeriesPrim.fastSumInt64 s.toInt64List

@[reducible, python_prim_inline "(0 if len({0}) == 0 else int(max(0, {0}.max())))"]
def maxInt64 (s : RawSeries) : ℤ :=
  SeriesPrim.fastMaxInt64 s.toInt64List

end RawSeries

/-! ### DataFrame-to-NumPy boundaries -/

@[python_prim_inline "{0}.iloc[:, :{1}].to_numpy(dtype='int64', copy=True)"]
def RawDataFrame.toInt64NDArray (df : RawDataFrame) (ncols : ℕ) :
    RawNDArray Int64 :=
  ⟨[df.rows.length, ncols], (df.rows.map (RawRow.toInt64List ncols)).flatten⟩

@[python_prim_inline "{0}.iloc[:, :{1}].to_numpy(dtype='float64', copy=True)"]
def RawDataFrame.toFloat64NDArray (df : RawDataFrame) (ncols : ℕ) :
    RawNDArray Float :=
  ⟨[df.rows.length, ncols], (df.rows.map (RawRow.toFloat64List ncols)).flatten⟩

namespace RawSeries

/- Take is positional and preserves the existing Series labels/name. An empty
   stored index remains the implicit RangeIndex representation. -/
@[python_prim_inline "{1}.iloc[:{0}]"]
def takeRows (k : ℕ) (s : RawSeries) : RawSeries :=
  takeRowsModel k s

/-! ### Pandas-shaped `value_counts` pipeline ops

`valueCounts` / `reindexByRawValues` / `astypeInt64` / `rename`
model the four pandas steps that `valueCountsSeriesRule` ultimately
extracts to. They are raw primitives here; the composition theorems
live next to `valueCountsByTargets` in `Raw/Pandas/Derived.lean`; its
operation-neutral bridge proofs live in `Raw/Pandas/Proofs.lean`. -/

/-- pandas `Series.value_counts(sort=False, dropna=False)`. Output index
    lists each distinct input value (including `NA`, in first-occurrence
    order), values are the corresponding `Int64` counts. -/
@[python_prim_inline "{0}.astype('object')"]
def forgetCategories (s : RawSeries) : RawSeries := s

@[python_prim_inline "{0}.value_counts(sort=False, dropna=False)"]
def valueCountsObserved (s : RawSeries) : RawSeries :=
  valueCountsObservedModel s

/-- pandas `Series.reindex(targets, fill_value=fill)`, specialised to
    int64-valued series (the only use-site is post `valueCounts`). For
    each target, look up its position in `s.index` and emit the
    corresponding `s.values` cell; missing targets get `fill`. -/
@[python_prim_inline "{2}.reindex({0}, fill_value={1})"]
def reindexByRawValues (targets : List RawValue) (fill : Int64)
    (s : RawSeries) (_hunique : RawSeries.IndexUnique s) : RawSeries :=
  reindexByRawValuesModel targets fill s

/- Reindex against a representation-level pandas index. The erased source
   uniqueness premise is the pandas duplicate-axis precondition; the target
   may contain repeated labels and is represented by the explicit target
   index bridge at extraction time. -/
@[python_prim_inline "{2}.reindex({0}, fill_value={1})"]
def reindexByRawIndex (target : RawIndex) (fill : Int64)
    (s : RawSeries) (_hunique : RawSeries.IndexUnique s) : RawSeries :=
  reindexByRawIndexModel target fill s
/-! The production rules use these typed boundaries. Each wrong-tag arm is an
    explicit failure rather than a pass-through, so a caller cannot silently
    claim a pandas `astype` contract for a different raw dtype. -/

@[python_prim_inline "{0}.astype('int64')"]
def astypeInt64FromInt64 (s : RawSeries) : RawSeries :=
  astypeInt64FromInt64Model s

@[python_prim_inline "{0}.astype('int64')"]
def astypeInt64FromUInt64 (s : RawSeries) : RawSeries :=
  astypeInt64FromUInt64Model s

@[python_prim_inline "{0}.astype('int64')"]
def astypeInt64FromBool (s : RawSeries) : RawSeries :=
  astypeInt64FromBoolModel s

/-- pandas `Series.rename(name)`. -/
@[python_prim_inline "{1}.rename({0})"]
def rename (name : String) (s : RawSeries) : RawSeries :=
  { s with name := some name }

/-- pandas `Series.set_axis(source.index)`. This atomic metadata operation
    preserves the result's values, dtype, and Series name. Derived callers
    establish the equal-length precondition before selecting this branch. -/
@[reducible, python_prim_inline "{0}.set_axis({1}.index)"]
def setAxisFrom (result source : RawSeries) : RawSeries :=
  { result with index := source.index }

/-- pandas `Series.reset_index(drop=True)`, used when a callback result cannot
    soundly reuse a source axis. The result values and dtype are preserved. -/
@[reducible, python_prim_inline "{0}.reset_index(drop=True)"]
def resetIndex (s : RawSeries) : RawSeries :=
  { s with index := [] }

/-! ### Pandas-shaped scalar Series ops

These operations are raw Series boundaries for rules whose generic
Series-map helper can preserve pandas metadata (index/name) instead
of rebuilding a Series from a bare `RawSeriesValues` payload. -/

/-- pandas `~Series` for bool-valued series. Preserves pandas index/name. -/
@[python_prim_inline "(~{0})"]
def notBool (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toBoolList.map (fun x => !x)) }

/-- pandas `abs(Series)` for int64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "{0}.abs()"]
def absInt (s : RawSeries) : RawSeries :=
  { s with values := .int64 (s.values.toInt64List.map (fun x => if x < 0 then -x else x)) }

/-- pandas `-Series` for int64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "(-{0})"]
def negInt (s : RawSeries) : RawSeries :=
  { s with values := .int64 (s.values.toInt64List.map (fun x => -x)) }

/-- pandas `Series > k` for int64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} > {0})"]
def gtConstInt (k : Int64) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toInt64List.map (fun x => decide (x > k))) }

/-- pandas `Series < k` for int64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} < {0})"]
def ltConstInt (k : Int64) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toInt64List.map (fun x => decide (x < k))) }

/-- pandas `Series >= k` for int64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} >= {0})"]
def geConstInt (k : Int64) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toInt64List.map (fun x => decide (x ≥ k))) }

/-- pandas `Series <= k` for int64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} <= {0})"]
def leConstInt (k : Int64) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toInt64List.map (fun x => decide (x ≤ k))) }

/-- pandas `Series == k` for int64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} == {0})"]
def eqConstInt (k : Int64) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toInt64List.map (fun x => decide (x = k))) }

/-- pandas `Series != k` for int64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} != {0})"]
def neConstInt (k : Int64) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toInt64List.map (fun x => decide (x ≠ k))) }

/-- Materialize categorical float storage as a dense float64 pandas Series.
    This is a physical identity at the Lean RawSeries level. -/
@[python_prim_inline "{0}.astype('float64')"]
def materializeFloat64 (s : RawSeries) : RawSeries := s

/- Materialize categorical physical storage before a typed pandas operation.
   The Lean representation carries the logical payload but not pandas' dtype
   metadata, so these are representation-preserving raw boundaries. -/
@[reducible, python_prim_inline "{0}.astype('int64')"]
def materializeInt64 (s : RawSeries) : RawSeries := s

@[reducible, python_prim_inline "{0}.astype('uint64')"]
def materializeUInt64 (s : RawSeries) : RawSeries := s

@[reducible, python_prim_inline "{0}.astype('bool')"]
def materializeBool (s : RawSeries) : RawSeries := s

/-- pandas `Series > k` for float64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} > {0})"]
def gtConstFloat (k : Float) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toFloat64List.map (fun b => decide (floatOfBits b > k))) }

/-- pandas `Series < k` for float64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} < {0})"]
def ltConstFloat (k : Float) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toFloat64List.map (fun b => decide (floatOfBits b < k))) }

/-- pandas `Series >= k` for float64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} >= {0})"]
def geConstFloat (k : Float) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toFloat64List.map (fun b => decide (floatOfBits b ≥ k))) }

/-- pandas `Series <= k` for float64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} <= {0})"]
def leConstFloat (k : Float) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toFloat64List.map (fun b => decide (floatOfBits b ≤ k))) }

/-- pandas `Series > k` for uint64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} > {0})"]
def gtConstUInt64 (k : UInt64) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toUInt64List.map (fun x => decide (x > k))) }

/-- pandas `Series < k` for uint64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} < {0})"]
def ltConstUInt64 (k : UInt64) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toUInt64List.map (fun x => decide (x < k))) }

/-- pandas `Series >= k` for uint64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} >= {0})"]
def geConstUInt64 (k : UInt64) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toUInt64List.map (fun x => decide (x ≥ k))) }

/-- pandas `Series <= k` for uint64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} <= {0})"]
def leConstUInt64 (k : UInt64) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toUInt64List.map (fun x => decide (x ≤ k))) }

/-- pandas `Series == k` for uint64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} == {0})"]
def eqConstUInt64 (k : UInt64) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toUInt64List.map (fun x => decide (x = k))) }

/-- pandas `Series != k` for uint64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} != {0})"]
def neConstUInt64 (k : UInt64) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toUInt64List.map (fun x => decide (x ≠ k))) }

/-- pandas `Series == k` for bool-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} == {0})"]
def eqConstBool (k : Bool) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toBoolList.map (fun x => decide (x = k))) }

/-- pandas `Series != k` for bool-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} != {0})"]
def neConstBool (k : Bool) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toBoolList.map (fun x => decide (x ≠ k))) }

/-- pandas `Series == k` for string-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} == {0})"]
def eqConstString (k : String) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toStringList.map (fun x => decide (x = k))) }

/-- pandas `Series != k` for string-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} != {0})"]
def neConstString (k : String) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toStringList.map (fun x => decide (x ≠ k))) }

/-- pandas `Series & k` for bool-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} & {0})"]
def andConstBool (k : Bool) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toBoolList.map (fun x => x && k)) }

/-- pandas `Series | k` for bool-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} | {0})"]
def orConstBool (k : Bool) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toBoolList.map (fun x => x || k)) }

/-- pandas `Series + k` for int64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} + {0})"]
def addConstInt (k : Int64) (s : RawSeries) : RawSeries :=
  { s with values := .int64 (s.values.toInt64List.map (fun x => x + k)) }

/-- pandas `Series - k` for int64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} - {0})"]
def subConstInt (k : Int64) (s : RawSeries) : RawSeries :=
  { s with values := .int64 (s.values.toInt64List.map (fun x => x - k)) }

/-- pandas `Series * k` for int64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} * {0})"]
def mulConstInt (k : Int64) (s : RawSeries) : RawSeries :=
  { s with values := .int64 (s.values.toInt64List.map (fun x => x * k)) }

/-- pandas `Series * k` for float64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} * {0})"]
def mulConstFloat (k : Float) (s : RawSeries) : RawSeries :=
  { s with values :=
      (RawSeriesValues.float64
        (s.values.toFloat64List.map (fun b => floatBits (floatOfBits b * k)))) }

/-- pandas `Series + k` for float64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "({1} + {0})"]
def addConstFloat (k : Float) (s : RawSeries) : RawSeries :=
  { s with values :=
      (RawSeriesValues.float64
        (s.values.toFloat64List.map (fun b => floatBits (floatOfBits b + k)))) }

/-- `np.floor(Series)` for float64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "np.floor({0})"]
def floorFloat (s : RawSeries) : RawSeries :=
  { s with values :=
      (RawSeriesValues.float64
        (s.values.toFloat64List.map (fun b => floatBits (Float.floor (floatOfBits b))))) }

/-- pandas `Series.where(cond, other)` for int64-valued series. The
    condition is a bool-valued Series on the same record axis; callers
    build it with a separate comparison primitive when needed. -/
@[python_prim_inline "{2}.where({0}, {1})"]
def whereConstInt (cond : RawSeries) (other : Int64) (s : RawSeries) : RawSeries :=
  whereConstIntModel cond other s

/-! The public equal-width cut wrappers live in `Derived.lean`. These raw
    boundaries receive their already-computed edge list explicitly. -/
@[python_prim_inline
  "pd.cut({1}, bins={0}, right=False, labels=False).astype('UInt64')"]
def cutIntNullableBins (bins : List Int64) (s : RawSeries) : RawSeries :=
  cutIntNullableBinsModel bins s



/-- pandas `Series.clip(lo, hi)` for float64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "{2}.clip({0}, {1})"]
def clipFloat (lo hi : Float) (s : RawSeries) : RawSeries :=
  { s with values := .float64 (s.values.toFloat64List.map (fun b =>
      SeriesPrim.clipFloatBitsCell lo hi b)) }

/-- pandas `Series.clip(lo, hi)` for int64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "{2}.clip({0}, {1})"]
def clipInt (lo hi : Int64) (s : RawSeries) : RawSeries :=
  { s with values := .int64 (s.values.toInt64List.map
      (fun n => if n < lo then lo else if hi < n then hi else n)) }

/-- pandas `Series.between(lo, hi)` for int64-valued series. Preserves pandas index/name. -/
@[python_prim_inline "{2}.between({0}, {1})"]
def betweenInt (lo hi : Int64) (s : RawSeries) : RawSeries :=
  { s with values := .bool (s.values.toInt64List.map
      (fun n => decide (lo ≤ n) && decide (n ≤ hi))) }








































































































end RawSeries

/-! ### `RawSeries`: list-level pandas-style primitives (`SeriesPrim`)

These functions act on raw fixed-width `List Int64` / `List UInt64` /
`List Bool` payloads (what a rule sees after
`RawSeriesValues.toInt64List` / `toUInt64List` / `toBoolList`). Each
is a named, extractable raw operation used by the generic Series map
expressions and their corresponding soundness constructors.

**Arithmetic semantics**: operations like `+`, `-`, `*` use `Int64.+`
/ `UInt64.+` etc. and follow pandas/numpy two's-complement wraparound
on overflow. Rules whose output domain claims a precise range must
clip first (`clipInt`) or fall back to output domain `.any`.

**Mathematical aggregates** (e.g. `fastSumInt64`) bridge via
`Int64.toInt` and return mathematical `ℤ`, never raw `Int64`.

Derived helpers that compose primitives live in `Derived.lean`;
domain / sensitivity proof material lives in `Proofs.lean`. -/

namespace SeriesPrim

/-! Float comparisons and clip: cells are IEEE bit patterns
    (`ValueKind.denote .float64 = UInt64`); semantics go through the
    identity bridge `floatOfBits`. NaN cells are excluded by the
    finite-validity invariant, so comparisons behave classically. -/

end SeriesPrim

namespace RawSeries

/-- pandas-compatible nullable integer cut with public float labels.

    Python lowers this to one `pd.cut(..., labels=labels, right=False)`
    boundary. Pandas keeps the resulting categorical storage; Lean models
    the same half-open equal-width bins as `cutIntNullable`, but stores
    present cells as the selected label's float bit pattern. -/
@[python_prim_inline
  "pd.cut({2}, bins={0}, right=False, labels={1})"]
def cutIntNullableFloatLabelsBins
    (bins : List Int64) (labels : List Float) (s : RawSeries) : RawSeries :=
  cutIntNullableFloatLabelsBinsModel bins labels s


/-- pandas `pd.crosstab(index, columns)` specialised to two raw Series.

    This primitive is intentionally only the observed pandas crosstab
    operation. Public target reindexing and fixed-width casting are
    composed in `Raw/Pandas/Derived.lean`, so extraction exposes the
    same pandas API steps that the proof expression uses. Positional
    truncation is performed by the Derived wrapper before this equal-length
    boundary, and pandas' `dropna=True` removes pairs with a missing key. -/
@[python_prim_inline "pd.crosstab({0}, {1}, values=None, rownames=None, colnames=None, aggfunc=None, margins=False, margins_name='All', dropna=True, normalize=False)"]
def crosstabObservedStringColumnsCore
    (index columns : List RawValue)
    (_hlen : index.length = columns.length) : RawDataFrame :=
  crosstabObservedStringColumnsCoreModel index columns

end RawSeries

namespace RawDataFrame

/-- Number of rows. The pandas boundary reads row-axis metadata through
    `shape[0]`; proofs may unfold `nrows` to `rows.length` via `rfl`. -/
@[python_prim_inline "{0}.shape[0]"]
def nrows (df : RawDataFrame) : ℕ := df.rows.length

/-! ### Pandas-shaped int64 DataFrame arithmetic -/

/-- pandas `DataFrame * DataFrame` specialized to squaring one all-int64
    frame. Using one frame avoids pandas label-alignment behavior between
    distinct operands; the proof excludes nonnumeric cell behavior. Proof
    arguments are erased by extraction. -/
@[python_prim_inline "({0} * {0})"]
def squareInt (df : RawDataFrame)
    (_hcells : ∀ row, row ∈ df.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n) : RawDataFrame :=
  squareIntModel df





/-- pandas `DataFrame.sum(axis=1)` on a nonempty-column int64 frame. The
    proof excludes pandas' empty-column case, whose result has float64 dtype.
    Proof arguments are erased by extraction. -/
@[python_prim_inline "{0}.sum(axis=1)"]
def sumRowsInt64 (df : RawDataFrame) (_hcolumns : df.columns ≠ [])
    (_hcells : ∀ row, row ∈ df.rows →
      ∀ cell, cell ∈ row → ∃ n, cell = RawValue.int64 n) : RawSeries :=
  sumRowsInt64Model df




/-- pandas positional boolean indexing: `df.iloc[mask.values]`.

    This is the raw API boundary used by verified DataFrame mask rules.
    The mathematical body delegates to `maskRows` with the Series'
    boolean payload, but extraction should see this as one pandas
    operation instead of lowering through the representation bridge
    `RawSeriesValues.toBoolList`. Positional truncation and bool dtype
    materialization are performed by the Derived wrapper; this terminal
    boundary performs only the DataFrame `iloc` selection. -/
@[reducible, python_prim_inline "{0}.iloc[{1}.values]"]
def maskRowsBySeriesCore (df : RawDataFrame) (mask : RawSeries)
    (_hlen : df.rows.length = mask.values.length) : RawDataFrame :=
  maskRowsBySeriesCoreModel df mask



/-! ### NA filtering -/

/-- pandas `DataFrame.dropna()`, scoped to row-level all-column NA removal.

    The Lean model drops any row containing `RawValue.missing` and preserves
    surviving index labels, matching pandas' default row-wise `dropna` on the
    verified input domain. `PrivDataFrame.FiniteValid` excludes float NaNs, so
    pandas cannot observe an additional float-NaN missing case. The raw index
    model deliberately quotients an implicit `RangeIndex` and an equal
    zero-based materialized index because verified APIs do not expose the
    physical pandas index class. -/
@[python_prim_inline "{0}.dropna()"]
def dropna (df : RawDataFrame) : RawDataFrame :=
  dropnaModel df



/-- pandas `df.iloc[:, i] = series`, returning a shallow structural copy.

    This raw boundary is intentionally index-based. Public wrappers may
    resolve a column name first, but the trusted pandas operation updates
    the resolved column position so duplicate labels cannot make Lean and
    pandas disagree about which column changed.

    The Lean model zips rows with the Series payload, matching the aligned
    private-use case. Existing verified mask primitives use the same
    aligned-input convention: callers must prove the DataFrame and Series
    share a source before exposing this operation as a rule. The shallow
    copy creates a new DataFrame manager for whole-column `isetitem`; verified
    APIs never mutate cells in shared existing blocks. -/
@[python_prim_inline "{1}.copy(deep=False).pipe(lambda _df: (_df.isetitem({0}, {2}.array), _df)[1])"]
def setColumnByIndexCore (i : ℕ) (df : RawDataFrame) (s : RawSeries) : RawDataFrame :=
  setColumnByIndexCoreModel i df s



/-! ### Column append -/

/-- Append a column by position.

    This is the new-column counterpart of `setColumnByIndex`: rows are
    paired positionally with the Series payload and surviving index labels
    are truncated to the same zipped length. The shallow copy creates a new
    DataFrame manager for whole-column `insert`; verified APIs never mutate
    cells in shared existing blocks. -/
@[python_prim_inline "{1}.copy(deep=False).pipe(lambda _df: (_df.insert(_df.shape[1], {0}, {2}.array, allow_duplicates=True), _df)[1])"]
def appendColumnByNameCore (name : String) (df : RawDataFrame) (s : RawSeries) :
    RawDataFrame :=
  appendColumnByNameCoreModel name df s



/-! ### Pandas-shaped DataFrame column projection

These RawSeries-valued boundaries model `df.iloc[:, i]` directly for
row-level column projection rules, preserving the DataFrame index and
column name instead of rebuilding a Series from a bare values payload
in extracted Python. -/

@[python_prim_inline "{1}.iloc[:, {0}]"]
def colInt64Series (i : ℕ) (df : RawDataFrame) : RawSeries :=
  { values := .int64 (df.colInt64 i), index := df.index, name := df.columns[i]? }

@[python_prim_inline "{1}.iloc[:, {0}]"]
def colNullableInt64Series (i : ℕ) (df : RawDataFrame) : RawSeries :=
  { values := .nullableInt64 (df.colNullableInt64 i), index := df.index, name := df.columns[i]? }

@[python_prim_inline "{1}.iloc[:, {0}]"]
def colUInt64Series (i : ℕ) (df : RawDataFrame) : RawSeries :=
  { values := .uint64 (df.colUInt64 i), index := df.index, name := df.columns[i]? }

@[python_prim_inline "{1}.iloc[:, {0}]"]
def colNullableUInt64Series (i : ℕ) (df : RawDataFrame) : RawSeries :=
  { values := .nullableUInt64 (df.colNullableUInt64 i), index := df.index, name := df.columns[i]? }

@[python_prim_inline "{1}.iloc[:, {0}]"]
def colBoolSeries (i : ℕ) (df : RawDataFrame) : RawSeries :=
  { values := .bool (df.colBool i), index := df.index, name := df.columns[i]? }

@[python_prim_inline "{1}.iloc[:, {0}]"]
def colNullableBoolSeries (i : ℕ) (df : RawDataFrame) : RawSeries :=
  { values := .nullableBool (df.colNullableBool i), index := df.index, name := df.columns[i]? }

@[python_prim_inline "{1}.iloc[:, {0}]"]
def colStringSeries (i : ℕ) (df : RawDataFrame) : RawSeries :=
  { values := .string (df.colString i), index := df.index, name := df.columns[i]? }

@[python_prim_inline "{1}.iloc[:, {0}]"]
def colNullableStringSeries (i : ℕ) (df : RawDataFrame) : RawSeries :=
  { values := .nullableString (df.colNullableString i), index := df.index, name := df.columns[i]? }

@[python_prim_inline "{1}.iloc[:, {0}]"]
def colFloat64Series (i : ℕ) (df : RawDataFrame) : RawSeries :=
  { values := .float64 (df.colFloat64 i), index := df.index, name := df.columns[i]? }

@[python_prim_inline "{1}.iloc[:, {0}]"]
def colNullableFloat64Series (i : ℕ) (df : RawDataFrame) : RawSeries :=
  { values := .nullableFloat64 (df.colNullableFloat64 i), index := df.index, name := df.columns[i]? }









































/-! ### Stable bucket sort by a bounded int64 column

The Lean model sorts by publicly supplied target keys and preserves the
original row order within each key bucket.  The pandas boundary uses stable
`sort_values`; the rule layer supplies complete interval targets for the
guarded int64 key column. -/

/-- pandas `df.sort_values(by=col, kind='stable')`, restricted by the rule
    layer to int64 key columns with public finite interval targets. -/
@[python_prim_inline "{2}.sort_values(by={1}, kind='stable')"]
def sortValuesByInt64Targets
    (targets : List ℤ) (col : String) (df : RawDataFrame) : RawDataFrame :=
  sortValuesByInt64TargetsModel targets col df

/-- pandas `df.groupby(df.iloc[:, key]).head(k)`: keep the first `k`
    rows of each group of column `key`, in original order, with the
    surviving rows' original index labels. The trusted raw-boundary
    unit is the whole `groupby(key).head(k)` idiom (per-group
    selection); `reset_index` is peeled into its own primitive and
    composed in `headByUser`. Grouping is positional (`df.iloc[:, key]`)
    so duplicate column labels can't diverge from the Lean model. -/
@[python_prim_inline "{2}.groupby({2}.iloc[:, {0}], dropna=False).head({1})"]
def groupbyHeadK (key k : ℕ) (df : RawDataFrame) : RawDataFrame :=
  groupbyHeadKModel key k df

/-- pandas `df.reset_index(drop=True)`. -/
@[python_prim_inline "{0}.reset_index(drop=True)"]
def resetIndex (df : RawDataFrame) : RawDataFrame :=
  { df with index := [] }

/-- pandas `df.head(k)`: keep the first `k` rows. -/
@[python_prim_inline "{1}.head({0})"]
def headRows (k : ℕ) (df : RawDataFrame) : RawDataFrame :=
  headRowsModel k df



/-- pandas `df.tail(k)`: keep the last `k` rows. -/
@[python_prim_inline "{1}.tail({0})"]
def tailRows (k : ℕ) (df : RawDataFrame) : RawDataFrame :=
  tailRowsModel k df



/-! ### Column-equality groupby boundary

The pure `rowEqValueAt` / `filterRows` / `filterByValue` reference helpers
live in `Basic.lean`. The primitive below is the pandas selection boundary;
derived group consumers remain in `Derived.lean`. -/

/-- pandas `df[df.iloc[:, i] == target]`: the rows whose `i`-th column
    equals `target`, in original order, keeping the surviving rows' original
    index labels. Unlike pandas `.groupby(...).get_group(target)`, this is
    total for unobserved categorical targets. `reset_index` is peeled into
    `resetIndex` and composed in `groupbyGetGroupByCol`. Selection is
    positional (`df.iloc[:, i]`) so duplicate column labels can't diverge
    from the Lean model. -/
@[python_prim_inline "{2}[{2}.iloc[:, {0}] == {1}]"]
def groupbyGetGroup (i : ℕ) (target : RawValue) (df : RawDataFrame) :
    RawDataFrame :=
  groupbyGetGroupModel i target df

-- `groupbyGetGroupByCol` / `groupbyGroupsByCol` (`@[python_unfold]`
-- composed groupbyGetGroup ∘ resetIndex; list-view) + their 4 simp
-- lemmas live in `PrivJail/Raw/Pandas/Derived.lean`.

/-- pandas `df.groupby(df.iloc[:, i], observed=True, sort=False).size()`:
    sizes of the observed groups of column `i`, indexed by the observed
    distinct keys (first-occurrence order, matching `sort=False`),
    unnamed (matching `.size()`). The trusted raw-boundary unit is the
    whole `groupby(key).size()` idiom (SQL `GROUP BY` + count);
    post-processing (`reindex` / `astype` / `rename`) is composed
    per-API on top in `groupbySizeByCol`. Grouping is positional
    (`df.iloc[:, i]`) so duplicate column labels can't diverge from the
    Lean positional model. -/
@[python_prim_inline "{1}.groupby({1}.iloc[:, {0}], observed=True, sort=False).size()"]
def groupbySizeObserved (i : ℕ) (df : RawDataFrame) : RawSeries :=
  groupbySizeObservedModel i df

/-- pandas two-key groupby terminal. The public target grid, MultiIndex
    construction, zero-fill reindex, and result rename are composed in
    Derived. `observed=True` keeps the raw operation independent of pandas
    categorical domains; Derived supplies the public category product. -/
@[python_prim_inline "{2}.groupby([{2}.iloc[:, {0}], {2}.iloc[:, {1}]], observed=True, sort=False).size()"]
def groupbySizeByCols2Terminal (i j : ℕ) (df : RawDataFrame) : RawSeries :=
  groupbySizeByCols2TerminalModel i j df


/-- pandas `df.sum()`: column-wise Int64 sums as a Series. The rule guard is
    responsible for proving every column sum is in signed-64-bit range before
    this raw pandas boundary executes; pandas keeps the int64 result for empty
    all-int64 frames as well. -/
@[python_prim_inline "{0}.sum()"]
def sumInt64Series (df : RawDataFrame) : RawSeries :=
  sumInt64SeriesModel df




/-- Positional pandas groupby sum. The boundary keeps projection and
    `groupby(...).sum()` together because pandas has no stable, typed raw
    representation for a heterogeneous key column or a GroupBy object in the
    Lean model. Keeping both views on the same source frame also preserves
    row-index alignment and duplicate non-key labels: label-based `drop`
    would remove every duplicate of the key name. The result is indexed by the observed
    distinct keys (first-occurrence order). Missing keys are dropped by the
    pandas default and by the Lean model; verified finite metadata excludes a
    separate float-NaN key case. Post-processing
    (`reindex` / `astype`) is composed per-API on top in
    `groupbySumByCol`. -/
@[python_prim_inline "{1}.iloc[:, np.arange({1}.shape[1]) != {0}].groupby({1}.iloc[:, {0}], observed=True, sort=False).sum()"]
def groupbySumObserved (i : ℕ) (df : RawDataFrame) : RawDataFrame :=
  groupbySumObservedModel i df

/-- pandas `df.reindex(targets, fill_value=fill)` (row reindex): row for
    target `t` is the row labelled `t.toRawIndex`, else an all-`fill`
    row of the frame's width. -/
@[python_prim_inline "{2}.reindex({0}, fill_value={1})"]
def reindexRowsByRawValues (targets : List RawValue) (fill : Int64)
    (df : RawDataFrame) (_hunique : RawDataFrame.IndexUnique df) : RawDataFrame :=
  reindexRowsByRawValuesModel targets fill df



/-- pandas `df.reindex(targets, axis="columns", fill_value=fill)`.
    Missing columns are filled with the public `fill` value and existing
    columns are selected by string label. -/
@[python_prim_inline "{2}.reindex({0}, axis='columns', fill_value={1})"]
def reindexColumnsByStrings (targets : List String) (fill : Int64)
    (df : RawDataFrame) (_hunique : RawDataFrame.ColumnsUnique df) : RawDataFrame :=
  reindexColumnsByStringsModel targets fill df



/-- pandas `df.astype('int64')`: per-cell int64 cast. -/
@[python_prim_inline "{0}.astype('int64')"]
def astypeInt64 (df : RawDataFrame) : RawDataFrame :=
  { df with rows := df.rows.map (fun r => r.map RawValue.astypeInt64Cell) }



/-! ### Column selection (composable pre-step for groupby)

`selectColumns cols df` projects the DataFrame onto exactly the
columns listed in `cols`, preserving the requested order. Cells at
out-of-range positions collapse to a typed zero (`.int64 0`) so the
resulting rows stay rectangular; well-typed Python callers guard
against this by validating `cols` against `df.columns.length` first.

This is the pandas-faithful composable building block for queries
like `df[selected_cols].groupby(key).sum()`: select first, then group.
`groupBySumDataFrameRule` itself does NOT take a value-column list — instead
it aggregates all non-key columns of its input, and a separate
column-selection rule handles projection. -/

/-- Pandas: `df.iloc[:, cols]`. Output keeps the row order and the
    explicit selection order in `cols`. Index labels survive unchanged.

    Out-of-range guard: pandas `df.iloc[:, [j]]` raises `IndexError`
    when `j ≥ df.shape[1]`, while this Lean primitive silently falls
    back to `RawValue.int64 0` / empty column name. A privacy rule
    wrapping this primitive (`selectColumnsDataFrameRule`) must enforce
    `∀ j ∈ cols, j < df.columns.length` to keep the Lean / pandas
    semantics aligned; raw callers should validate the same. -/
@[python_prim_inline "{1}.iloc[:, {0}]"]
def selectColumns (cols : List ℕ) (df : RawDataFrame) : RawDataFrame :=
  selectColumnsModel cols df




end RawDataFrame

end PrivJail
