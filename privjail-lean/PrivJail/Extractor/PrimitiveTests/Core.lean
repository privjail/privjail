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

import PrivJail.Raw.Pandas.Derived
import PrivJail.Raw.Numpy.Derived
import PrivJail.Extractor.Python.Numeric
import PrivJail.Extractor.Python.Runtime
import PrivJail.Rules.DataFrame.Impls.Sort
import PrivJail.Rules.NDArray.Impls.AggregateConversions
import PrivJail.Rules.NDArray.Impls.FloatOps
import PrivJail.Rules.Series.Impls.Cut

/-!
# Shared primitive correspondence fixture support

This module contains only the JSON codecs and reusable constructors shared by
the domain profile modules. It is test infrastructure, not extractor lowering.
Concrete inputs and expected values stay beside their audited declarations in
`Profiles`.
-/

open Lean

namespace PrivJail.Extractor.PrimitiveTests.Core

def obj (fields : List (String × Json)) : Json :=
  Json.mkObj fields

def ok (result : Json) : Json :=
  obj [("status", "ok"), ("result", result)]

def expectedError (errorType : String) : Json :=
  obj [("status", "error"), ("error_type", errorType)]

def literal (value : Json) : Json :=
  obj [("kind", "literal"), ("value", value)]

def int64Array (values : List Int) (shape : List Nat) : Json :=
  obj [
    ("kind", "ndarray"),
    ("values", toJson values),
    ("dtype", "int64"),
    ("shape", toJson shape)
  ]

def uint64Array (values : List Nat) (shape : List Nat) : Json :=
  obj [
    ("kind", "ndarray"),
    ("values", toJson values),
    ("dtype", "uint64"),
    ("shape", toJson shape)
  ]

def boolArray (values : List Bool) (shape : List Nat) : Json :=
  obj [
    ("kind", "ndarray"),
    ("values", toJson values),
    ("dtype", "bool"),
    ("shape", toJson shape)
  ]

def float64BitsArray (bits : List Nat) (shape : List Nat) : Json :=
  obj [
    ("kind", "ndarray"),
    ("value_bits", toJson bits),
    ("dtype", "float64"),
    ("shape", toJson shape)
  ]

def float64BitsScalar (bits : Nat) : Json :=
  obj [
    ("kind", "float64_scalar_bits"),
    ("bits", toJson bits)
  ]

def latticeProvenanceArg
    (p : NDArrayFloat64LatticeProvenance) : Json :=
  obj [
    ("kind", "ndarray_lattice_provenance"),
    ("k", toJson p.k),
    ("linf", toJson p.linf?),
    ("l1", toJson p.l1?),
    ("l2", toJson p.l2?)
  ]

def runtimeNatOptionResult : Option Nat → Json
  | some value => obj [
      ("kind", "option"),
      ("tag", "some"),
      ("value", toJson value)
    ]
  | none => obj [("kind", "option"), ("tag", "none")]

def latticeProvenanceResult
    (p : NDArrayFloat64LatticeProvenance) : Json :=
  obj [
    ("kind", "ndarray_lattice_provenance"),
    ("k", toJson p.k),
    ("linf", runtimeNatOptionResult p.linf?),
    ("l1", runtimeNatOptionResult p.l1?),
    ("l2", runtimeNatOptionResult p.l2?)
  ]

def float64ScalarResult (value : Float) : Json :=
  if value.isNaN then
    obj [("kind", "float64_scalar"), ("is_nan", true)]
  else
    obj [("kind", "float64_scalar"), ("bits", toJson value.toBits.toNat)]

def inputRef (index : Nat) : Json :=
  obj [("input", toJson index)]

def bindingRef (name : String) : Json :=
  obj [("binding", name)]

def step (declaration : String) (args : List Json)
    (bind : Option String := none) : Json :=
  obj (([
    ("declaration", toJson declaration),
    ("args", toJson args)
  ] : List (String × Json)) ++
    match bind with | some name => [("bind", toJson name)] | none => [])

def intCell (value : Int) : RawValue :=
  .int64 (Int64.ofInt value)

def intRows (rows : List RawRow) : List (List Int) :=
  rows.map fun row => row.map fun
    | .int64 value => value.toInt
    | _ => 0

def rawValueJson : RawValue → Json
  | .int64 value => toJson value.toInt
  | .uint64 value => toJson value.toNat
  | .bool value => toJson value
  | .string value => toJson value
  | .float64 value => toJson value
  | .missing => Json.null

def rowsJson (rows : List RawRow) : Json :=
  .arr (rows.map fun row => .arr (row.map rawValueJson).toArray).toArray

def indexValueJson : RawIndexValue → Json
  | .int64 value => toJson value.toInt
  | .uint64 value => toJson value.toNat
  | .bool value => toJson value
  | .string value => toJson value
  | .float64 value => toJson value
  | .missing => Json.null
  | .tuple values => .arr (values.map rawValueJson).toArray

def indexJson (index : RawIndex) : Json :=
  .arr (index.map indexValueJson).toArray

def indexTupleLevelJson (level : Nat) (index : RawIndex) : Json :=
  .arr (index.map (fun
    | .tuple values =>
        match values[level]? with
        | some value => rawValueJson value
        | none => Json.null
    | _ => Json.null)).toArray

def parityCase (id declaration : String) (args : List Json)
    (result : Json) : Json :=
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", declaration),
    ("args", toJson args),
    ("expected", ok result)
  ]

def scalarResult (value : Json) (pythonType : String) : Json :=
  obj [
    ("kind", "scalar"),
    ("value", value),
    ("python_type", pythonType)
  ]

def listResult (value : Json) : Json :=
  scalarResult value "list"

def int64NDArrayArg (x : RawNDArray Int64) : Json :=
  int64Array (x.data.map Int64.toInt) x.shape

def nativeIntNDArrayArg (x : RawNDArray Int) : Json :=
  int64Array x.data x.shape

def uint64NDArrayArg (x : RawNDArray UInt64) : Json :=
  uint64Array (x.data.map UInt64.toNat) x.shape

def boolNDArrayArg (x : RawNDArray Bool) : Json :=
  boolArray x.data x.shape

def float64NDArrayArg (x : RawNDArray Float) : Json :=
  float64BitsArray (x.data.map fun value => value.toBits.toNat) x.shape

def boolNDArrayResult (result : RawNDArray Bool) : Json :=
  obj [
    ("kind", "ndarray"),
    ("values", toJson result.data),
    ("dtype", "bool"),
    ("shape", toJson result.shape)
  ]

def seriesArg (values : Json) (dtype : String) (index : RawIndex)
    (name : Option String) : Json :=
  obj [
    ("kind", "series"),
    ("values", values),
    ("dtype", dtype),
    ("index", indexJson index),
    ("index_dtype", "object"),
    ("index_name", "row"),
    ("name", toJson name)
  ]

def boolSeriesArg (values : List Bool) (index : RawIndex)
    (name : Option String) : Json :=
  seriesArg (toJson values) "bool" index name

def stringSeriesArg (values : List String) (index : RawIndex)
    (name : Option String) : Json :=
  seriesArg (toJson values) "object" index name

def uintSeriesArg (values : List UInt64) (index : RawIndex)
    (name : Option String) : Json :=
  seriesArg (toJson (values.map UInt64.toNat)) "uint64" index name

def finiteFloatSeriesResult (series : RawSeries) : Json :=
  let bits := series.values.toFloat64List
  obj [
    ("kind", "series"),
    ("values", toJson (bits.map fun value => Float.ofBits value)),
    ("value_bits", toJson (bits.map UInt64.toNat)),
    ("dtype", "float64"),
    ("shape", toJson [bits.length]),
    ("index", indexJson series.index),
    ("index_dtype", "object"),
    ("index_name", "row"),
    ("name", toJson series.name),
    ("nullable", false)
  ]

def nullableValueObservations {α : Type}
    (values : List (Option α)) (encode : α → Json) : Json :=
  .arr (values.map (fun
    | some value => encode value
    | none => obj [("kind", "pd_na")])).toArray

def strictSeriesResult (series : RawSeries) (values : Json)
    (dtype : String) (nullable : Bool)
    (valueBits : Option (List Nat) := none)
    (valueObservations : Option Json := none)
    (indexName : Json := "row") : Json :=
  obj (([
    ("kind", "series"),
    ("values", values),
    ("dtype", toJson dtype),
    ("shape", toJson [series.values.length]),
    ("index", indexJson series.index),
    ("index_dtype", "object"),
    ("index_type", "Index"),
    ("index_name", indexName),
    ("name", toJson series.name),
    ("nullable", toJson nullable)
  ] : List (String × Json)) ++
    (match valueBits with
    | some bits => [("value_bits", toJson bits)]
    | none => []) ++
    (match valueObservations with
    | some observations => [("value_observations", observations)]
    | none => []))

def strictIntSeriesResult (series : RawSeries) : Json :=
  strictSeriesResult series
    (toJson (series.values.toInt64List.map Int64.toInt)) "int64" false

def strictNullableIntSeriesResult (series : RawSeries) : Json :=
  let values := series.values.toNullableInt64List
  strictSeriesResult series (toJson (values.map (Option.map Int64.toInt)))
    "Int64" (values.any Option.isNone) none
    (some (nullableValueObservations values (fun value => toJson value.toInt)))

def strictUIntSeriesResult (series : RawSeries) : Json :=
  strictSeriesResult series
    (toJson (series.values.toUInt64List.map UInt64.toNat)) "uint64" false

def strictNullableUIntSeriesResult (series : RawSeries) : Json :=
  let values := series.values.toNullableUInt64List
  strictSeriesResult series (toJson (values.map (Option.map UInt64.toNat)))
    "UInt64" (values.any Option.isNone) none
    (some (nullableValueObservations values (fun value => toJson value.toNat)))

def strictBoolSeriesResult (series : RawSeries) : Json :=
  strictSeriesResult series (toJson series.values.toBoolList) "bool" false

def strictNullableBoolSeriesResult (series : RawSeries) : Json :=
  let values := series.values.toNullableBoolList
  strictSeriesResult series (toJson values) "boolean"
    (values.any Option.isNone) none
    (some (nullableValueObservations values toJson))

def strictStringSeriesResult (series : RawSeries) : Json :=
  strictSeriesResult series (toJson series.values.toStringList) "object" false

def strictNullableStringSeriesResult (series : RawSeries)
    (dtype : String := "string") : Json :=
  let values := series.values.toNullableStringList
  strictSeriesResult series (toJson values) dtype (values.any Option.isNone) none
    (some (nullableValueObservations values toJson))

def strictFloatSeriesResult (series : RawSeries) : Json :=
  let bits := series.values.toFloat64List
  strictSeriesResult series
    (toJson (bits.map fun value => Float.ofBits value)) "float64" false
    (some (bits.map UInt64.toNat))

def strictNullableFloatSeriesResult (series : RawSeries) : Json :=
  let values := series.values.toNullableFloat64List
  strictSeriesResult series
    (toJson (values.map (Option.map Float.ofBits))) "Float64"
    (values.any Option.isNone) none
    (some (nullableValueObservations values (fun bits => obj [
      ("kind", "float64"), ("bits", toJson bits.toNat)
    ])))

def strictIntMultiIndexSeriesResult (series : RawSeries)
    (indexNames : List String) : Json :=
  let values := series.values.toInt64List.map Int64.toInt
  let levels := (List.range indexNames.length).map fun level => obj [
    ("type", "Index"),
    ("dtype", "object"),
    ("name", toJson (indexNames[level]?.getD "")),
    ("values", indexTupleLevelJson level series.index)
  ]
  obj [
    ("kind", "series"),
    ("values", toJson values),
    ("dtype", "int64"),
    ("shape", toJson [values.length]),
    ("index", indexJson series.index),
    ("index_dtype", "object"),
    ("index_type", "MultiIndex"),
    ("index_names", toJson indexNames),
    ("index_levels", .arr levels.toArray),
    ("name", toJson series.name),
    ("nullable", false)
  ]

def rawValuesNDArrayResult (values : List RawValue)
    (dtype : String) : Json :=
  obj [
    ("kind", "ndarray"),
    ("values", .arr (values.map rawValueJson).toArray),
    ("dtype", toJson dtype),
    ("shape", toJson [values.length])
  ]

def runtimeValueJson : RawValue → Json
  | .float64 bits => toJson (floatOfBits bits)
  | value => rawValueJson value

def runtimeRowsJson (rows : List RawRow) : Json :=
  .arr (rows.map fun row =>
    .arr (row.map runtimeValueJson).toArray).toArray

def runtimeDataFrameArg (frame : RawDataFrame) (dtypes : List String) : Json :=
  obj [
    ("kind", "dataframe"),
    ("values", runtimeRowsJson frame.rows),
    ("columns", toJson frame.columns),
    ("dtypes", toJson dtypes),
    ("index", indexJson frame.index),
    ("index_dtype", "object"),
    ("index_name", "row")
  ]

def int64NDArrayResult (result : RawNDArray Int64) : Json :=
  obj [
    ("kind", "ndarray"),
    ("values", toJson (result.data.map Int64.toInt)),
    ("dtype", "int64"),
    ("shape", toJson result.shape)
  ]

def nativeIntNDArrayResult (result : RawNDArray Int) : Json :=
  obj [
    ("kind", "ndarray"),
    ("values", toJson result.data),
    ("dtype", "int64"),
    ("shape", toJson result.shape)
  ]

def uint64NDArrayResult (result : RawNDArray UInt64) : Json :=
  obj [
    ("kind", "ndarray"),
    ("values", toJson (result.data.map UInt64.toNat)),
    ("dtype", "uint64"),
    ("shape", toJson result.shape)
  ]

def float64BitsNDArrayResult (result : RawNDArray Float) : Json :=
  obj [
    ("kind", "ndarray"),
    ("value_bits", toJson (result.data.map fun value => value.toBits.toNat)),
    ("dtype", "float64"),
    ("shape", toJson result.shape)
  ]

def float64BitsNDArrayExpected
    (bits : List Nat) (shape : List Nat) : Json :=
  obj [
    ("kind", "ndarray"),
    ("value_bits", toJson bits),
    ("dtype", "float64"),
    ("shape", toJson shape)
  ]



end PrivJail.Extractor.PrimitiveTests.Core
