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

import PrivJail.Extractor.PrimitiveTests.Core

open Lean

namespace PrivJail.Extractor.PrimitiveTests.Profiles.NDArray

open PrivJail.Extractor.PrimitiveTests.Core

/-! NDArray boundary cases, including shape and numerical edge coverage. -/

def ndarrayShapeCase : Json :=
  let source : RawNDArray Int64 :=
    { shape := [2, 2], data := [1, 2, 3, 4] }
  let result := source.shape
  obj [
    ("id", "ndarray_shape"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArray.shape"),
    ("args", toJson [
      int64Array (source.data.map Int64.toInt) source.shape
    ]),
    ("expected", ok (obj [
      ("kind", "scalar"),
      ("value", toJson result),
      ("python_type", "list")
    ]))
  ]

def exactL1Int64Case (id : String) (source : RawNDArray Int64) : Json :=
  let result := NDArrayScalarPrim.l1NormInt64Exact source
  obj [
    ("id", toJson id),
    ("admitted", toJson true),
    ("declaration", "PrivJail.NDArrayScalarPrim.l1NormInt64Exact"),
    ("args", toJson [
      int64Array (source.data.map Int64.toInt) source.shape
    ]),
    ("expected", ok (obj [
      ("kind", "scalar"),
      ("value", toJson result),
      ("python_type", "int")
    ]))
  ]

def sumIntCellsCase (id : String) (source : RawNDArray Int64) : Json :=
  let result := source.sumIntCells
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArray.sumIntCells"),
    ("args", toJson [
      int64Array (source.data.map Int64.toInt) source.shape
    ]),
    ("expected", ok (obj [
      ("kind", "scalar"),
      ("value", toJson result),
      ("python_type", "int")
    ]))
  ]

def sumFloatCellsCase (id : String) (bits : List Nat) : Json :=
  let source : RawNDArray Float := {
    shape := [bits.length]
    data := bits.map (fun value => Float.ofBits (UInt64.ofNat value))
  }
  let result := source.sumFloatCells
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArray.sumFloatCells"),
    ("args", toJson [float64BitsArray bits source.shape]),
    ("expected", ok (float64ScalarResult result))
  ]

def allRowsBoolCase (id : String) (source : RawNDArray Bool) : Json :=
  let result := source.allRowsBool
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArray.allRowsBool"),
    ("args", toJson [boolArray source.data source.shape]),
    ("expected", ok (obj [
      ("kind", "scalar"),
      ("value", toJson result),
      ("python_type", "bool")
    ]))
  ]

def latticeBoundProjectionCase (id declaration : String)
    (project : NDArrayFloat64LatticeProvenance → Option Nat) : Json :=
  let source : NDArrayFloat64LatticeProvenance := {
    k := 3
    linf? := some 9
    l1? := some 17
    l2? := some 25
  }
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", declaration),
    ("args", toJson [latticeProvenanceArg source]),
    ("expected", ok (runtimeNatOptionResult (project source)))
  ]

def ndarrayValidBoolCase : Json :=
  let source : RawNDArray Int64 := {
    shape := [2, 2]
    data := [1, 2, 3, 4]
  }
  obj [
    ("id", "raw_ndarray_runtime_validity"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArray.validBool"),
    ("args", toJson [int64Array (source.data.map Int64.toInt) source.shape]),
    ("expected", ok (obj [
      ("kind", "scalar"),
      ("value", toJson source.validBool),
      ("python_type", "bool")
    ]))
  ]

def ndarrayValueShapeAtCase : Json :=
  let source : RawNDArray Int64 := {
    shape := [2, 3, 4]
    data := List.replicate 24 0
  }
  let value := RawNDArrayValue.int64 source
  let index := 1
  obj [
    ("id", "ndarray_value_shape_getd"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArrayValue.shapeAtGetD"),
    ("args", toJson [
      int64Array (source.data.map Int64.toInt) source.shape,
      literal (toJson index)
    ]),
    ("expected", ok (obj [
      ("kind", "scalar"),
      ("value", toJson (value.shapeAtGetD index)),
      ("python_type", "int")
    ]))
  ]

def ndarrayValueShapeTailCase : Json :=
  let source : RawNDArray Int64 := {
    shape := [2, 3, 4]
    data := List.replicate 24 0
  }
  let value := RawNDArrayValue.int64 source
  obj [
    ("id", "ndarray_value_shape_tail_product"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArrayValue.shapeTailNatProd"),
    ("args", toJson [int64Array (source.data.map Int64.toInt) source.shape]),
    ("expected", ok (obj [
      ("kind", "scalar"),
      ("value", toJson value.shapeTailNatProd),
      ("python_type", "int")
    ]))
  ]

def ndarrayValueReshapeCase (valueFirst : Bool) : Json :=
  let source : RawNDArray Int64 := {
    shape := [2, 2]
    data := [1, 2, 3, 4]
  }
  let value := RawNDArrayValue.int64 source
  let newShape := [4]
  let result := if valueFirst then value.reshapeTo newShape else value.reshape newShape
  obj [
    ("id", if valueFirst then "ndarray_value_reshape_to" else "ndarray_value_reshape"),
    ("admitted", toJson true),
    ("declaration", if valueFirst then
      "PrivJail.RawNDArrayValue.reshapeTo" else "PrivJail.RawNDArrayValue.reshape"),
    ("args", toJson (if valueFirst then [
      int64Array (source.data.map Int64.toInt) source.shape,
      literal (toJson newShape)
    ] else [
      literal (toJson newShape),
      int64Array (source.data.map Int64.toInt) source.shape
    ])),
    ("expected", ok (int64NDArrayResult result.toInt64))
  ]

def ndarrayTypedViewCase (id declaration : String)
    (arg expected : Json) : Json :=
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", declaration),
    ("args", toJson [arg]),
    ("expected", ok expected)
  ]

def ndarrayStorageValueCase : Json :=
  let raw : RawNDArray Int64 := { shape := [2], data := [2, -4] }
  let provenance : NDArrayFloat64LatticeProvenance := {
    k := 1
    linf? := some 4
    l1? := some 6
    l2? := none
  }
  let storage := PrivNDArrayStorage.latticeFloat64 raw provenance
  let result := storage.value.toFloat64
  obj [
    ("id", "private_ndarray_storage_value"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.PrivNDArrayStorage.value"),
    ("args", toJson [obj [
      ("kind", "ndarray_storage_lattice_float64"),
      ("raw", int64Array (raw.data.map Int64.toInt) raw.shape),
      ("provenance", latticeProvenanceArg provenance)
    ]]),
    ("expected", ok (float64BitsNDArrayResult result))
  ]

def ndarrayStorageReshapeCase : Json :=
  let raw : RawNDArray Int64 := { shape := [2, 2], data := [1, 2, 3, 4] }
  let storage := PrivNDArrayStorage.plain (.int64 raw)
  let newShape := [4]
  let result := storage.reshape newShape
  obj [
    ("id", "private_ndarray_storage_reshape"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.PrivNDArrayStorage.reshape"),
    ("args", toJson [
      obj [
        ("kind", "ndarray_storage_plain"),
        ("value", int64Array (raw.data.map Int64.toInt) raw.shape)
      ],
      literal (toJson newShape)
    ]),
    ("expected", ok (obj [
      ("kind", "ndarray_storage"),
      ("variant", "plain"),
      ("value", int64NDArrayResult result.value.toInt64)
    ]))
  ]

def ndarrayStorageSwapAxes01Case : Json :=
  let raw : RawNDArray Int64 := {
    shape := [2, 3]
    data := [1, 2, 3, 4, 5, 6]
  }
  let provenance : NDArrayFloat64LatticeProvenance := {
    k := 3
    linf? := some 6
    l1? := some 21
    l2? := none
  }
  let storage := PrivNDArrayStorage.latticeFloat64 raw provenance
  let result := storage.swapAxes01
  let expected :=
    match result with
    | .latticeFloat64 resultRaw resultProvenance => obj [
        ("kind", "ndarray_storage"),
        ("variant", "lattice_float64"),
        ("raw", int64NDArrayResult resultRaw),
        ("provenance", latticeProvenanceResult resultProvenance)
      ]
    | .plain _ => obj [("kind", "unexpected_plain_storage")]
  obj [
    ("id", "private_ndarray_storage_swap_axes_01"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.PrivNDArrayStorage.swapAxes01"),
    ("args", toJson [obj [
      ("kind", "ndarray_storage_lattice_float64"),
      ("raw", int64Array (raw.data.map Int64.toInt) raw.shape),
      ("provenance", latticeProvenanceArg provenance)
    ]]),
    ("expected", ok expected)
  ]

def ndarrayValueRankAtLeast2Case : Json :=
  let raw : RawNDArray Int64 := {
    shape := [2, 0, 3]
    data := []
  }
  let value := RawNDArrayValue.int64 raw
  obj [
    ("id", "ndarray_value_rank_at_least_two"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArrayValue.rankAtLeast2"),
    ("args", toJson [int64Array (raw.data.map Int64.toInt) raw.shape]),
    ("expected", ok (obj [
      ("kind", "scalar"),
      ("value", toJson value.rankAtLeast2),
      ("python_type", "bool")
    ]))
  ]

def floorDivCase (id : String) (denominator : Int) : Json :=
  let source : RawNDArray Int64 := {
    shape := [3]
    data := [Int64.minValue, (-3 : Int64), (3 : Int64)]
  }
  let result := source.floorDivScalarIntInt64 denominator
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArray.floorDivScalarIntInt64"),
    ("args", toJson [
      int64Array (source.data.map Int64.toInt) source.shape,
      literal (toJson denominator)
    ]),
    ("expected", ok (int64NDArrayResult result))
  ]

def flattenCase (id : String) (source : RawNDArray Int64) : Json :=
  let newShape := match source.shape with
    | n :: inner => [n, inner.natProd]
    | [] => []
  let result := source.reshape newShape
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArray.reshape"),
    ("args", toJson [
      int64Array (source.data.map Int64.toInt) source.shape,
      literal (toJson newShape)
    ]),
    ("expected", ok (obj [
      ("kind", "ndarray"),
      ("values", toJson (result.data.map Int64.toInt)),
      ("dtype", "int64"),
      ("shape", toJson result.shape)
    ]))
  ]

def maxFloatCase (id : String) (bits : List Nat) : Json :=
  let source : RawNDArray Float := {
    shape := [bits.length]
    data := bits.map (fun value => Float.ofBits (UInt64.ofNat value))
  }
  let result := source.maxFloatCells
  let expectedResult :=
    if result.isNaN then
      obj [("kind", "float64_scalar"), ("is_nan", true)]
    else
      obj [("kind", "float64_scalar"), ("bits", toJson result.toBits.toNat)]
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArray.maxFloatCells"),
    ("args", toJson [float64BitsArray bits source.shape]),
    ("expected", ok expectedResult)
  ]

def maxConstFloatCase
    (id : String) (sourceBits : List Nat) (scalarBits : Nat) : Json :=
  let source : RawNDArray Float := {
    shape := [sourceBits.length]
    data := sourceBits.map (fun value => Float.ofBits (UInt64.ofNat value))
  }
  let scalar := Float.ofBits (UInt64.ofNat scalarBits)
  let result := source.maxConstFloat scalar
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArray.maxConstFloat"),
    ("args", toJson [
      float64BitsScalar scalarBits,
      float64BitsArray sourceBits source.shape
    ]),
    ("expected", ok (float64BitsNDArrayResult result))
  ]

def uint64BoundedClipCase (id : String) (upper : Nat)
    (hupper : upper < UInt64.size) : Json :=
  let source : RawNDArray UInt64 := {
    shape := [3]
    data := [0, 7, UInt64.ofNat (UInt64.size - 1)]
  }
  let result := source.clipUInt64UpperBounded upper hupper
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArray.clipUInt64UpperBounded"),
    ("args", toJson [
      uint64Array (source.data.map UInt64.toNat) source.shape,
      literal (toJson upper)
    ]),
    ("expected", ok (uint64NDArrayResult result))
  ]

def uint64UpperOutOfRangeRejectedCase : Json :=
  let source : RawNDArray UInt64 := {
    shape := [1]
    data := [UInt64.ofNat (UInt64.size - 1)]
  }
  let upper := UInt64.size
  let admitted := decide (upper < UInt64.size)
  obj [
    ("id", "uint64_upper_max_plus_one_rejected_before_boundary"),
    ("mode", "contract_rejection"),
    ("admitted", toJson admitted),
    ("declaration", "PrivJail.RawNDArray.clipUInt64UpperBounded"),
    ("args", toJson [
      uint64Array (source.data.map UInt64.toNat) source.shape,
      literal (toJson upper)
    ])
  ]

def constLikeRowsIntCase (id : String) (source : RawNDArray Int)
    (scalar : Int) : Json :=
  let result := source.constLikeRowsInt scalar
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArray.constLikeRowsInt"),
    ("args", toJson [
      int64Array source.data source.shape,
      literal (toJson scalar)
    ]),
    ("expected", ok (nativeIntNDArrayResult result))
  ]

def histogramDDCase : Json :=
  let source : RawNDArray Int64 := {
    shape := [6, 2]
    data := [0, 0, 1, 4, 2, 5, 3, 9, -1, 2, 4, 2]
  }
  let edges : List (List Int) := [[0, 2, 4], [0, 5, 10]]
  let result := source.histogramDDInt64 edges
  let maxRecords := exactBinary64IntBound
  obj [
    ("id", "histogramdd_int64_execution"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArray.histogramDDInt64"),
    ("args", toJson [
      int64Array (source.data.map Int64.toInt) source.shape,
      literal (toJson edges)
    ]),
    ("contract_max_records", toJson maxRecords),
    ("contract_max_records_admitted", toJson (decide (maxRecords ≤ exactBinary64IntBound))),
    ("contract_max_records_plus_one_admitted",
      toJson (decide (maxRecords + 1 ≤ exactBinary64IntBound))),
    ("expected", ok (int64NDArrayResult result))
  ]

def histogramDDEmptyCase : Json :=
  let source : RawNDArray Int64 := {
    shape := [0, 2]
    data := []
  }
  let edges : List (List Int) := [[0, 2, 4], [0, 5, 10]]
  let result := source.histogramDDInt64 edges
  obj [
    ("id", "histogramdd_int64_empty_preserves_bin_shape"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArray.histogramDDInt64"),
    ("args", toJson [
      int64Array (source.data.map Int64.toInt) source.shape,
      literal (toJson edges)
    ]),
    ("expected", ok (int64NDArrayResult result))
  ]

def histogramDDFinalEdgesAndShapeCase : Json :=
  let source : RawNDArray Int64 := {
    shape := [4, 3]
    data := [0, 0, 0, 10, 2, 3, 5, 1, 2, 11, 1, 1]
  }
  let edges : List (List Int) := [[0, 10], [0, 1, 2], [0, 1, 2, 3]]
  let result := source.histogramDDInt64 edges
  obj [
    ("id", "histogramdd_int64_final_edges_and_rectangular_shape"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArray.histogramDDInt64"),
    ("args", toJson [
      int64Array (source.data.map Int64.toInt) source.shape,
      literal (toJson edges)
    ]),
    ("expected", ok (int64NDArrayResult result))
  ]

def matMulInt64LatticeCase : Json :=
  let left : RawNDArray Int64 := {
    shape := [2, 3]
    data := [1, 2, 3, 4, 5, 6]
  }
  let right : RawNDArray Int64 := {
    shape := [3, 2]
    data := [7, 8, 9, 10, 11, 12]
  }
  let result := RawNDArray.matMulInt64Lattice 2 2 left right
  obj [
    ("id", "matmul_int64_lattice_execution"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArray.matMulInt64Lattice"),
    ("args", toJson [
      literal (toJson (2 : Nat)),
      literal (toJson (2 : Nat)),
      int64Array (left.data.map Int64.toInt) left.shape,
      int64Array (right.data.map Int64.toInt) right.shape
    ]),
    ("expected", ok (int64NDArrayResult result))
  ]

def subScaledInt64PublicCase : Json :=
  let source : RawNDArray Int64 := {
    shape := [2, 2]
    data := [1, -2, 3, 4]
  }
  let k : Nat := 2
  let estimate : List Int := [1, -2, 5, 16]
  let scale : Int := (2 : Int) ^ k
  let result := source.subScaledInt64Public k estimate
  obj [
    ("id", "sub_scaled_int64_public_execution"),
    ("admitted", toJson true),
    ("inputs", toJson [
      int64Array (source.data.map Int64.toInt) source.shape,
      literal (toJson estimate)
    ]),
    ("steps", toJson [
      step "PrivJail.RawNDArray.mulScalarIntInt64"
        [literal (toJson scale), inputRef 0] (some "scaled"),
      step "PrivJail.NDArrayListPrim.int64FromIntList"
        [inputRef 1] (some "estimateVector"),
      step "PrivJail.RawNDArray.reshape"
        [bindingRef "estimateVector", literal (toJson source.shape)]
        (some "estimateArray"),
      step "PrivJail.RawNDArray.subElementwiseInt64"
        [bindingRef "scaled", bindingRef "estimateArray"]
    ]),
    ("expected", ok (int64NDArrayResult result))
  ]

def floorDivBroadcastWhereElseCase : Json :=
  let cond : RawNDArray Bool := {
    shape := [3, 1]
    data := [true, false, true]
  }
  let source : RawNDArray Int64 := {
    shape := [3, 2]
    data := [-3, 5, 100, 101, 8, -8]
  }
  let denominator : RawNDArray Int := {
    shape := [3, 1]
    data := [2, 0, 3]
  }
  let fallback : RawNDArray Int64 := {
    shape := [3, 2]
    data := [900, 901, 902, 903, 904, 905]
  }
  let result := RawNDArray.floorDivBroadcastPositiveFloorWhereElseInt64
    cond source denominator fallback
  obj [
    ("id", "floor_div_broadcast_where_else_mixed_rows"),
    ("admitted", toJson true),
    ("declaration",
      "PrivJail.RawNDArray.floorDivBroadcastPositiveFloorWhereElseInt64"),
    ("args", toJson [
      boolArray cond.data cond.shape,
      int64Array (source.data.map Int64.toInt) source.shape,
      int64Array denominator.data denominator.shape,
      int64Array (fallback.data.map Int64.toInt) fallback.shape
    ]),
    ("expected", ok (int64NDArrayResult result))
  ]

def ndarrayBroadcastShapeRejectedCase : Json :=
  let leftRaw : RawNDArray Float := {
    shape := [2, 2]
    data := [1.0, 2.0, 3.0, 4.0]
  }
  let rowsRaw : RawNDArray Float := {
    shape := [2, 2]
    data := [1.0, 1.0, 2.0, 2.0]
  }
  let left : PrivNDArray := {
    storage := .plain (.float64 leftRaw)
    pshape := [.record, .fixed 2]
    align := 7
    bound := 0
    domain := .float64 false none none none
    maxRecords := some 2
  }
  let rows : PrivNDArray := {
    storage := .plain (.float64 rowsRaw)
    pshape := [.record, .fixed 2]
    align := 7
    bound := 0
    domain := .float64 false none none none
    maxRecords := some 2
  }
  let admitted := (rowBroadcastKeepdimsFloatParams? left rows).isSome
  obj [
    ("id", "ndarray_row_broadcast_shape_rejected"),
    ("mode", "contract_rejection"),
    ("admitted", toJson admitted),
    ("declaration", "PrivJail.RawNDArray.subByRowsKeepdimsFloat"),
    ("args", toJson [
      float64BitsArray (leftRaw.data.map fun value => value.toBits.toNat) leftRaw.shape,
      float64BitsArray (rowsRaw.data.map fun value => value.toBits.toNat) rowsRaw.shape
    ])
  ]




def clipCases : List Json := [
  let bits : List Nat := [
    0x7ff8000000000000,
    0x8000000000000000,
    0x0000000000000000,
    0xc000000000000000,
    0x4000000000000000
  ]
  let source : RawNDArray Float := {
    shape := [bits.length]
    data := bits.map (fun value => Float.ofBits (UInt64.ofNat value))
  }
  let lo : Float := -1.0
  let hi : Float := 1.0
  let result := source.clipFloat lo hi
  obj [
    ("id", "float_clip_nan_signed_zero_bits"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.RawNDArray.clipFloat"),
    ("args", toJson [
      literal (toJson lo),
      literal (toJson hi),
      float64BitsArray bits source.shape
    ]),
    ("expected", ok (float64BitsNDArrayResult result))
  ]
]

/- These slices preserve the historical fixture order while keeping concrete
NDArray cases in this module. -/
def initialCases : List Json := [
  ndarrayShapeCase,
  ndarrayValidBoolCase,
  latticeBoundProjectionCase "ndarray_lattice_linf_projection"
    "PrivJail.NDArrayFloat64LatticeProvenance.linfBound?"
    NDArrayFloat64LatticeProvenance.linfBound?,
  latticeBoundProjectionCase "ndarray_lattice_l1_projection"
    "PrivJail.NDArrayFloat64LatticeProvenance.l1Bound?"
    NDArrayFloat64LatticeProvenance.l1Bound?,
  latticeBoundProjectionCase "ndarray_lattice_l2_projection"
    "PrivJail.NDArrayFloat64LatticeProvenance.l2Bound?"
    NDArrayFloat64LatticeProvenance.l2Bound?,
  ndarrayValueShapeAtCase,
  ndarrayValueShapeTailCase,
  ndarrayValueReshapeCase false,
  ndarrayValueReshapeCase true,
  ndarrayTypedViewCase "ndarray_value_int64_view"
    "PrivJail.RawNDArrayValue.toInt64"
    (int64Array [-3, 7] [2])
    (int64NDArrayResult { shape := [2], data := [-3, 7] }),
  ndarrayTypedViewCase "ndarray_value_float64_view"
    "PrivJail.RawNDArrayValue.toFloat64"
    (float64BitsArray [0x3ff0000000000000, 0xc000000000000000] [2])
    (float64BitsNDArrayExpected [0x3ff0000000000000, 0xc000000000000000] [2]),
  ndarrayTypedViewCase "ndarray_value_uint64_view"
    "PrivJail.RawNDArrayValue.toUInt64"
    (uint64Array [0, 18446744073709551615] [2])
    (uint64NDArrayResult {
      shape := [2]
      data := [0, UInt64.ofNat (UInt64.size - 1)]
    }),
  ndarrayStorageValueCase,
  ndarrayStorageReshapeCase,
  ndarrayStorageSwapAxes01Case,
  ndarrayValueRankAtLeast2Case,
  exactL1Int64Case "exact_l1_int64_empty" { shape := [0], data := [] },
  exactL1Int64Case "exact_l1_int64_min" { shape := [1], data := [Int64.minValue] },
  exactL1Int64Case "exact_l1_int64_sum_above_int64"
    { shape := [2], data := [Int64.minValue, Int64.maxValue] },
  sumIntCellsCase "sum_int_cells_fit" { shape := [2, 2], data := [-3, 7, 2, -1] },
  sumFloatCellsCase "sum_float_cells_exact_dyadic"
    [0x3ff0000000000000, 0x4000000000000000, 0xbfe0000000000000],
  sumFloatCellsCase "sum_float_cells_nan"
    [0x3ff0000000000000, 0x7ff8000000000042],
  allRowsBoolCase "all_rows_bool_empty" { shape := [0], data := [] },
  allRowsBoolCase "all_rows_bool_false_cell"
    { shape := [2, 2], data := [true, true, false, true] },
  floorDivCase "floor_div_signed_negative_one" (-1),
  floorDivCase "floor_div_signed_negative_two" (-2),
  floorDivCase "floor_div_signed_positive_two" 2,
  floorDivCase "floor_div_zero_totalized" 0,
  flattenCase "flatten_scalar" { shape := [], data := [7] },
  flattenCase "flatten_zero_leading_axis" { shape := [0, 3], data := [] },
  flattenCase "flatten_zero_inner_axis" { shape := [2, 0, 4], data := [] },
  maxFloatCase "max_empty" [],
  maxFloatCase "max_negative_then_positive_zero"
    [0x8000000000000000, 0x0000000000000000],
  maxFloatCase "max_positive_then_negative_zero"
    [0x0000000000000000, 0x8000000000000000],
  maxFloatCase "max_negative_zero_only"
    [0x8000000000000000, 0x8000000000000000],
  maxFloatCase "max_nan_payload"
    [0x3ff0000000000000, 0x7ff8000000000042],
  maxConstFloatCase "maximum_source_nan"
    [0x7ff8000000000000] 0x3ff0000000000000,
  maxConstFloatCase "maximum_scalar_nan"
    [0x3ff0000000000000] 0x7ff8000000000000,
  maxConstFloatCase "maximum_zero_pairs_positive_scalar"
    [0x8000000000000000, 0x0000000000000000] 0x0000000000000000,
  maxConstFloatCase "maximum_zero_pairs_negative_scalar"
    [0x8000000000000000, 0x0000000000000000] 0x8000000000000000,
]

def numericCases : List Json := [
  uint64BoundedClipCase "uint64_upper_zero" 0 (by native_decide),
  uint64BoundedClipCase "uint64_upper_max" (UInt64.size - 1) (by native_decide),
  uint64UpperOutOfRangeRejectedCase,
  constLikeRowsIntCase "const_like_rows_int_empty_shape"
    { shape := [0, 3], data := [] } 0,
  constLikeRowsIntCase "const_like_rows_int_scalar_max"
    { shape := [2, 2], data := [-3, 0, 7, 11] } Int64.maxValue.toInt,
  histogramDDCase,
  histogramDDEmptyCase,
  histogramDDFinalEdgesAndShapeCase,
  matMulInt64LatticeCase,
  subScaledInt64PublicCase,
  floorDivBroadcastWhereElseCase
]

def trailingCases : List Json := [
  ndarrayBroadcastShapeRejectedCase
]

def coverageCases : List Json :=
  let ints : RawNDArray Int64 := {
    shape := [2, 2]
    data := [-3, 4, 5, -6]
  }
  let intsOther : RawNDArray Int64 := {
    shape := [2, 2]
    data := [2, -1, 3, 2]
  }
  let nonnegativeInts : RawNDArray Int64 := {
    shape := [2, 2]
    data := [0, 4, 5, 9]
  }
  let nativeRows : RawNDArray Int := {
    shape := [2, 2]
    data := [-3, 4, 5, 2]
  }
  let nativeOther : RawNDArray Int := {
    shape := [2, 2]
    data := [1, 2, -2, 3]
  }
  let floats : RawNDArray Float := {
    shape := [2, 2]
    data := [1.0, -2.0, 0.5, 4.0]
  }
  let floatsOther : RawNDArray Float := {
    shape := [2, 2]
    data := [2.0, 0.5, -1.0, 2.0]
  }
  let rowScalars : RawNDArray Float := {
    shape := [2, 1]
    data := [2.0, 4.0]
  }
  let rowCondition : RawNDArray Bool := {
    shape := [2, 1]
    data := [true, false]
  }
  let cellCondition : RawNDArray Bool := {
    shape := [2, 2]
    data := [true, false, false, true]
  }
  let finiteSource : RawNDArray Float := {
    shape := [3]
    data := [0.0, Float.ofBits 0x7ff0000000000000,
      Float.ofBits 0x7ff8000000000042]
  }
  let floorSource : RawNDArray Float := {
    shape := [2, 2]
    data := [-1.5, 2.75, 0.0, -0.0]
  }
  let sqrtSource : RawNDArray Float := {
    shape := [2, 2]
    data := [0.0, 1.0, 4.0, 9.0]
  }
  let integralFloats : RawNDArray Float := {
    shape := [2, 2]
    data := [-3.0, 4.0, 5.0, 2.0]
  }
  let weightedFloats : RawNDArray Float := {
    shape := [2, 2]
    data := [1.5, -2.0, 3.25, 0.0]
  }
  let weights : RawNDArray Float := {
    shape := [2, 1]
    data := [1.0, 2.0]
  }
  let broadcastLeft : RawNDArray Float := {
    shape := [2, 2, 1]
    data := [1.0, 2.0, 3.0, 4.0]
  }
  let broadcastRight : RawNDArray Float := {
    shape := [2, 1, 2]
    data := [5.0, 6.0, 7.0, 8.0]
  }
  let concatLeft : RawNDArray Float := {
    shape := [2, 1]
    data := [1.0, 2.0]
  }
  let concatRight : RawNDArray Float := {
    shape := [2, 2]
    data := [3.0, 4.0, 5.0, 6.0]
  }
  let denominators : RawNDArray Int := {
    shape := [2, 1]
    data := [2, -2]
  }
  let labels : RawNDArray UInt64 := {
    shape := [2]
    data := [2, 0]
  }
  let table : RawNDArray Float := {
    shape := [3, 2]
    data := [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  }
  let columnSums := ints.sumColumnsInt64
  let concatenated := RawNDArray.concatAxis1Float concatLeft concatRight
  let constFloorDiv := nativeRows.floorDivConstRowsInt 2
  let absoluteFloat := floats.absFloat
  let dividedByRows := floats.divByRowsKeepdimsFloat rowScalars
  let subtractedByRows := floats.subByRowsKeepdimsFloat rowScalars
  let exponential := (⟨[1], [0.0]⟩ : RawNDArray Float).expFloat
  let finiteMask := finiteSource.isFiniteFloat
  let floored := floorSource.floorFloat
  let matrixProduct := RawNDArray.matMulRowsFloat weights floats
  let multipliedToInt := weightedFloats.mulScalarFloatToInt64 2.0
  let broadcastDivided := floats.divBroadcastPositiveFloat rowScalars
  let rank3Product := RawNDArray.broadcastMulRank3 broadcastLeft broadcastRight
  let broadcastSubtracted := floats.subBroadcastFloat rowScalars
  let broadcastSelected := RawNDArray.whereBroadcastFloat
    rowCondition floats floatsOther
  let keepdimSums := floats.rowSumsKeepdimsFloat
  let rowMaximums := floats.maxRowsFloat
  let keepdimMaximums := floats.rowMaxsKeepdimsFloat
  let squareRoots := sqrtSource.sqrtRowsFloat
  let rowsAsInt := integralFloats.castRowsFloatToInt
  let multipliedFloat := floats.mulFloat floatsOther
  let subtractedFloat := floats.subFloat floatsOther
  let addedScalar := floats.addConstFloat 0.5
  let multipliedScalar := floats.mulConstFloat 2.0
  let subtractedScalar := floats.subConstFloat 0.5
  let dividedScalar := floats.divScalarFloat 2.0
  let multipliedScalarDirect := floats.mulScalarFloat 2.0
  let squaredFloat := floats.squareFloat
  let thresholded := floats.gtConstFloat 0.0
  let selectedFloat := RawNDArray.whereFloatConstElse cellCondition floats (-1.0)
  let gathered := RawNDArray.gatherRows table 2 labels
  let broadcastFloorDiv := ints.floorDivBroadcastInt64 denominators
  let broadcastWhereInt := RawNDArray.whereBroadcastInt64
    rowCondition ints intsOther
  let clippedInt := ints.clipInt64Cells (-2) 3
  let positiveFloorDiv := ints.floorDivScalarPositiveFloorInt64 2
  let intsAsFloat := ints.castInt64ToFloat64
  let intsAsUInt := nonnegativeInts.castInt64ToUInt64
  let absoluteInt := ints.absInt64
  let nativeAsFloat := nativeRows.castRowsIntToFloat
  let nativeAdded := nativeRows.addRowsInt nativeOther
  let floatRowSums := floats.sumRowsFloat
  let intRowSums := ints.sumRowsInt64
  let intProducts := ints.mulElementwiseInt64 intsOther
  let swapped := ints.swapAxes01
  let positiveNativeRows : RawNDArray Int := {
    shape := [2, 2]
    data := [1, 2, 2, 3]
  }
  let positiveRowDenominators : RawNDArray Int := {
    shape := [2, 1]
    data := [2, 3]
  }
  let boolOther : RawNDArray Bool := {
    shape := [2, 2]
    data := [false, true, false, true]
  }
  let signedInt64 := ints.signInt64
  let squaredInt64 := ints.squareInt64
  let scalarMultipliedInt64 := RawNDArray.mulScalarIntInt64 3 ints
  let rowSelfDots := ints.rowSelfDotInt64
  let nativeMultiplied := RawNDArray.mulRowsInt nativeRows positiveNativeRows
  let nativeFloorDivided := RawNDArray.floorDivRowsInt nativeRows positiveNativeRows
  let nativeLess := RawNDArray.ltRowsInt nativeRows positiveNativeRows
  let nativeLessEqual := RawNDArray.leRowsInt nativeRows positiveNativeRows
  let nativeGreaterConst := RawNDArray.gtConstRowsInt nativeRows 2
  let boolConjunction := RawNDArray.andRowsBool cellCondition boolOther
  let boolDisjunction := RawNDArray.orRowsBool cellCondition boolOther
  let boolAsNativeInt := RawNDArray.boolToIntRows cellCondition
  let nativeAddedConst := RawNDArray.addConstRowsInt nativeRows 3
  let nativeSubtractedConst := RawNDArray.subConstRowsInt nativeRows 2
  let nativeSelected := RawNDArray.whereRowsInt
    cellCondition nativeRows nativeOther
  let nativeMaximumConst := RawNDArray.maxConstRowsInt nativeRows 0
  let broadcastPositiveFloorDivided :=
    RawNDArray.floorDivBroadcastPositiveInt64 ints positiveRowDenominators
  let broadcastPositiveWhereFloorDivided :=
    RawNDArray.floorDivBroadcastPositiveFloorWhereInt64
      rowCondition ints positiveRowDenominators
  let rowsMultipliedInt64 := RawNDArray.mulElementwiseRowsInt64 ints intsOther
  let nativeLessEqualConst := RawNDArray.leConstRowsInt nativeRows 2
  let floatGreaterConst := RawNDArray.gtConstRowsFloat floats 0.5
  [
    parityCase "coverage_ndarray_sum_columns_int64"
      "PrivJail.RawNDArray.sumColumnsInt64"
      [int64NDArrayArg ints] (int64NDArrayResult columnSums),
    parityCase "coverage_ndarray_concat_axis1"
      "PrivJail.RawNDArray.concatAxis1Float"
      [float64NDArrayArg concatLeft, float64NDArrayArg concatRight]
      (float64BitsNDArrayResult concatenated),
    parityCase "coverage_ndarray_floor_div_const_rows"
      "PrivJail.RawNDArray.floorDivConstRowsInt"
      [nativeIntNDArrayArg nativeRows, literal (toJson (2 : Int))]
      (nativeIntNDArrayResult constFloorDiv),
    parityCase "coverage_ndarray_abs_float"
      "PrivJail.RawNDArray.absFloat"
      [float64NDArrayArg floats] (float64BitsNDArrayResult absoluteFloat),
    parityCase "coverage_ndarray_div_by_rows_keepdims"
      "PrivJail.RawNDArray.divByRowsKeepdimsFloat"
      [float64NDArrayArg floats, float64NDArrayArg rowScalars]
      (float64BitsNDArrayResult dividedByRows),
    parityCase "coverage_ndarray_sub_by_rows_keepdims"
      "PrivJail.RawNDArray.subByRowsKeepdimsFloat"
      [float64NDArrayArg floats, float64NDArrayArg rowScalars]
      (float64BitsNDArrayResult subtractedByRows),
    parityCase "coverage_ndarray_exp_float"
      "PrivJail.RawNDArray.expFloat"
      [float64BitsArray [0] [1]] (float64BitsNDArrayResult exponential),
    parityCase "coverage_ndarray_is_finite_float"
      "PrivJail.RawNDArray.isFiniteFloat"
      [float64NDArrayArg finiteSource] (boolNDArrayResult finiteMask),
    parityCase "coverage_ndarray_floor_float"
      "PrivJail.RawNDArray.floorFloat"
      [float64NDArrayArg floorSource] (float64BitsNDArrayResult floored),
    parityCase "coverage_ndarray_matmul_rows_float"
      "PrivJail.RawNDArray.matMulRowsFloat"
      [float64NDArrayArg weights, float64NDArrayArg floats]
      (float64BitsNDArrayResult matrixProduct),
    parityCase "coverage_ndarray_mul_float_to_int64"
      "PrivJail.RawNDArray.mulScalarFloatToInt64"
      [float64NDArrayArg weightedFloats, float64BitsScalar (2.0).toBits.toNat]
      (int64NDArrayResult multipliedToInt),
    parityCase "coverage_ndarray_div_broadcast_positive_float"
      "PrivJail.RawNDArray.divBroadcastPositiveFloat"
      [float64NDArrayArg floats, float64NDArrayArg rowScalars]
      (float64BitsNDArrayResult broadcastDivided),
    parityCase "coverage_ndarray_broadcast_mul_rank3"
      "PrivJail.RawNDArray.broadcastMulRank3"
      [float64NDArrayArg broadcastLeft, float64NDArrayArg broadcastRight]
      (float64BitsNDArrayResult rank3Product),
    parityCase "coverage_ndarray_sub_broadcast_float"
      "PrivJail.RawNDArray.subBroadcastFloat"
      [float64NDArrayArg floats, float64NDArrayArg rowScalars]
      (float64BitsNDArrayResult broadcastSubtracted),
    parityCase "coverage_ndarray_where_broadcast_float"
      "PrivJail.RawNDArray.whereBroadcastFloat"
      [boolNDArrayArg rowCondition, float64NDArrayArg floats,
        float64NDArrayArg floatsOther]
      (float64BitsNDArrayResult broadcastSelected),
    parityCase "coverage_ndarray_row_sums_keepdims_float"
      "PrivJail.RawNDArray.rowSumsKeepdimsFloat"
      [float64NDArrayArg floats] (float64BitsNDArrayResult keepdimSums),
    parityCase "coverage_ndarray_max_rows_float"
      "PrivJail.RawNDArray.maxRowsFloat"
      [float64NDArrayArg floats] (float64BitsNDArrayResult rowMaximums),
    parityCase "coverage_ndarray_row_maxs_keepdims_float"
      "PrivJail.RawNDArray.rowMaxsKeepdimsFloat"
      [float64NDArrayArg floats] (float64BitsNDArrayResult keepdimMaximums),
    parityCase "coverage_ndarray_sqrt_rows_float"
      "PrivJail.RawNDArray.sqrtRowsFloat"
      [float64NDArrayArg sqrtSource] (float64BitsNDArrayResult squareRoots),
    parityCase "coverage_ndarray_cast_rows_float_to_int"
      "PrivJail.RawNDArray.castRowsFloatToInt"
      [float64NDArrayArg integralFloats] (nativeIntNDArrayResult rowsAsInt),
    parityCase "coverage_ndarray_mul_float"
      "PrivJail.RawNDArray.mulFloat"
      [float64NDArrayArg floats, float64NDArrayArg floatsOther]
      (float64BitsNDArrayResult multipliedFloat),
    parityCase "coverage_ndarray_sub_float"
      "PrivJail.RawNDArray.subFloat"
      [float64NDArrayArg floats, float64NDArrayArg floatsOther]
      (float64BitsNDArrayResult subtractedFloat),
    parityCase "coverage_ndarray_add_const_float"
      "PrivJail.RawNDArray.addConstFloat"
      [float64BitsScalar (0.5).toBits.toNat, float64NDArrayArg floats]
      (float64BitsNDArrayResult addedScalar),
    parityCase "coverage_ndarray_mul_const_float"
      "PrivJail.RawNDArray.mulConstFloat"
      [float64BitsScalar (2.0).toBits.toNat, float64NDArrayArg floats]
      (float64BitsNDArrayResult multipliedScalar),
    parityCase "coverage_ndarray_sub_const_float"
      "PrivJail.RawNDArray.subConstFloat"
      [float64NDArrayArg floats, float64BitsScalar (0.5).toBits.toNat]
      (float64BitsNDArrayResult subtractedScalar),
    parityCase "coverage_ndarray_div_scalar_float"
      "PrivJail.RawNDArray.divScalarFloat"
      [float64NDArrayArg floats, float64BitsScalar (2.0).toBits.toNat]
      (float64BitsNDArrayResult dividedScalar),
    parityCase "coverage_ndarray_mul_scalar_float"
      "PrivJail.RawNDArray.mulScalarFloat"
      [float64NDArrayArg floats, float64BitsScalar (2.0).toBits.toNat]
      (float64BitsNDArrayResult multipliedScalarDirect),
    parityCase "coverage_ndarray_square_float"
      "PrivJail.RawNDArray.squareFloat"
      [float64NDArrayArg floats] (float64BitsNDArrayResult squaredFloat),
    parityCase "coverage_ndarray_gt_const_float"
      "PrivJail.RawNDArray.gtConstFloat"
      [float64BitsScalar (0.0).toBits.toNat, float64NDArrayArg floats]
      (float64BitsNDArrayResult thresholded),
    parityCase "coverage_ndarray_where_float_const_else"
      "PrivJail.RawNDArray.whereFloatConstElse"
      [boolNDArrayArg cellCondition, float64NDArrayArg floats,
        float64BitsScalar (-1.0).toBits.toNat]
      (float64BitsNDArrayResult selectedFloat),
    parityCase "coverage_ndarray_gather_rows"
      "PrivJail.RawNDArray.gatherRows"
      [float64NDArrayArg table, literal (toJson (2 : Nat)), uint64NDArrayArg labels]
      (float64BitsNDArrayResult gathered),
    parityCase "coverage_ndarray_floor_div_broadcast_int64"
      "PrivJail.RawNDArray.floorDivBroadcastInt64"
      [int64NDArrayArg ints, nativeIntNDArrayArg denominators]
      (int64NDArrayResult broadcastFloorDiv),
    parityCase "coverage_ndarray_where_broadcast_int64"
      "PrivJail.RawNDArray.whereBroadcastInt64"
      [boolNDArrayArg rowCondition, int64NDArrayArg ints, int64NDArrayArg intsOther]
      (int64NDArrayResult broadcastWhereInt),
    parityCase "coverage_ndarray_clip_int64"
      "PrivJail.RawNDArray.clipInt64Cells"
      [literal (toJson (-2 : Int)), literal (toJson (3 : Int)), int64NDArrayArg ints]
      (int64NDArrayResult clippedInt),
    parityCase "coverage_ndarray_floor_div_positive_int64"
      "PrivJail.RawNDArray.floorDivScalarPositiveFloorInt64"
      [int64NDArrayArg ints, literal (toJson (2 : Nat))]
      (int64NDArrayResult positiveFloorDiv),
    parityCase "coverage_ndarray_cast_int64_to_float64"
      "PrivJail.RawNDArray.castInt64ToFloat64"
      [int64NDArrayArg ints] (float64BitsNDArrayResult intsAsFloat),
    parityCase "coverage_ndarray_cast_int64_to_uint64"
      "PrivJail.RawNDArray.castInt64ToUInt64"
      [int64NDArrayArg nonnegativeInts] (uint64NDArrayResult intsAsUInt),
    parityCase "coverage_ndarray_abs_int64"
      "PrivJail.RawNDArray.absInt64"
      [int64NDArrayArg ints] (int64NDArrayResult absoluteInt),
    parityCase "coverage_ndarray_cast_rows_int_to_float"
      "PrivJail.RawNDArray.castRowsIntToFloat"
      [nativeIntNDArrayArg nativeRows] (float64BitsNDArrayResult nativeAsFloat),
    parityCase "coverage_ndarray_native_add_rows"
      "PrivJail.RawNDArray.addRowsInt"
      [nativeIntNDArrayArg nativeRows, nativeIntNDArrayArg nativeOther]
      (nativeIntNDArrayResult nativeAdded),
    parityCase "coverage_ndarray_sum_rows_float"
      "PrivJail.RawNDArray.sumRowsFloat"
      [float64NDArrayArg floats] (float64BitsNDArrayResult floatRowSums),
    parityCase "coverage_ndarray_sum_rows_int64"
      "PrivJail.RawNDArray.sumRowsInt64"
      [int64NDArrayArg ints] (nativeIntNDArrayResult intRowSums),
    parityCase "coverage_ndarray_mul_elementwise_int64"
      "PrivJail.RawNDArray.mulElementwiseInt64"
      [int64NDArrayArg ints, int64NDArrayArg intsOther]
      (int64NDArrayResult intProducts),
    parityCase "coverage_ndarray_swap_axes_01"
      "PrivJail.RawNDArray.swapAxes01"
      [int64NDArrayArg ints] (int64NDArrayResult swapped),
    parityCase "coverage_ndarray_sign_int64"
      "PrivJail.RawNDArray.signInt64"
      [int64NDArrayArg ints] (int64NDArrayResult signedInt64),
    parityCase "coverage_ndarray_square_int64"
      "PrivJail.RawNDArray.squareInt64"
      [int64NDArrayArg ints] (int64NDArrayResult squaredInt64),
    parityCase "coverage_ndarray_mul_scalar_int_int64"
      "PrivJail.RawNDArray.mulScalarIntInt64"
      [literal (toJson (3 : Int)), int64NDArrayArg ints]
      (int64NDArrayResult scalarMultipliedInt64),
    parityCase "coverage_ndarray_row_self_dot_int64"
      "PrivJail.RawNDArray.rowSelfDotInt64"
      [int64NDArrayArg ints] (nativeIntNDArrayResult rowSelfDots),
    parityCase "coverage_ndarray_native_mul_rows"
      "PrivJail.RawNDArray.mulRowsInt"
      [nativeIntNDArrayArg nativeRows, nativeIntNDArrayArg positiveNativeRows]
      (nativeIntNDArrayResult nativeMultiplied),
    parityCase "coverage_ndarray_native_floor_div_rows"
      "PrivJail.RawNDArray.floorDivRowsInt"
      [nativeIntNDArrayArg nativeRows, nativeIntNDArrayArg positiveNativeRows]
      (nativeIntNDArrayResult nativeFloorDivided),
    parityCase "coverage_ndarray_native_lt_rows"
      "PrivJail.RawNDArray.ltRowsInt"
      [nativeIntNDArrayArg nativeRows, nativeIntNDArrayArg positiveNativeRows]
      (boolNDArrayResult nativeLess),
    parityCase "coverage_ndarray_native_le_rows"
      "PrivJail.RawNDArray.leRowsInt"
      [nativeIntNDArrayArg nativeRows, nativeIntNDArrayArg positiveNativeRows]
      (boolNDArrayResult nativeLessEqual),
    parityCase "coverage_ndarray_native_gt_const_rows"
      "PrivJail.RawNDArray.gtConstRowsInt"
      [nativeIntNDArrayArg nativeRows, literal (toJson (2 : Int))]
      (boolNDArrayResult nativeGreaterConst),
    parityCase "coverage_ndarray_native_and_rows"
      "PrivJail.RawNDArray.andRowsBool"
      [boolNDArrayArg cellCondition, boolNDArrayArg boolOther]
      (boolNDArrayResult boolConjunction),
    parityCase "coverage_ndarray_native_or_rows"
      "PrivJail.RawNDArray.orRowsBool"
      [boolNDArrayArg cellCondition, boolNDArrayArg boolOther]
      (boolNDArrayResult boolDisjunction),
    parityCase "coverage_ndarray_bool_to_native_int_rows"
      "PrivJail.RawNDArray.boolToIntRows"
      [boolNDArrayArg cellCondition] (nativeIntNDArrayResult boolAsNativeInt),
    parityCase "coverage_ndarray_native_add_const_rows"
      "PrivJail.RawNDArray.addConstRowsInt"
      [nativeIntNDArrayArg nativeRows, literal (toJson (3 : Int))]
      (nativeIntNDArrayResult nativeAddedConst),
    parityCase "coverage_ndarray_native_sub_const_rows"
      "PrivJail.RawNDArray.subConstRowsInt"
      [nativeIntNDArrayArg nativeRows, literal (toJson (2 : Int))]
      (nativeIntNDArrayResult nativeSubtractedConst),
    parityCase "coverage_ndarray_native_where_rows"
      "PrivJail.RawNDArray.whereRowsInt"
      [boolNDArrayArg cellCondition, nativeIntNDArrayArg nativeRows,
        nativeIntNDArrayArg nativeOther]
      (nativeIntNDArrayResult nativeSelected),
    parityCase "coverage_ndarray_native_max_const_rows"
      "PrivJail.RawNDArray.maxConstRowsInt"
      [nativeIntNDArrayArg nativeRows, literal (toJson (0 : Int))]
      (nativeIntNDArrayResult nativeMaximumConst),
    parityCase "coverage_ndarray_floor_div_broadcast_positive"
      "PrivJail.RawNDArray.floorDivBroadcastPositiveInt64"
      [int64NDArrayArg ints, nativeIntNDArrayArg positiveRowDenominators]
      (int64NDArrayResult broadcastPositiveFloorDivided),
    parityCase "coverage_ndarray_floor_div_broadcast_positive_where"
      "PrivJail.RawNDArray.floorDivBroadcastPositiveFloorWhereInt64"
      [boolNDArrayArg rowCondition, int64NDArrayArg ints,
        nativeIntNDArrayArg positiveRowDenominators]
      (int64NDArrayResult broadcastPositiveWhereFloorDivided),
    parityCase "coverage_ndarray_mul_elementwise_rows_int64"
      "PrivJail.RawNDArray.mulElementwiseRowsInt64"
      [int64NDArrayArg ints, int64NDArrayArg intsOther]
      (int64NDArrayResult rowsMultipliedInt64),
    parityCase "coverage_ndarray_native_le_const_rows"
      "PrivJail.RawNDArray.leConstRowsInt"
      [nativeIntNDArrayArg nativeRows, literal (toJson (2 : Int))]
      (boolNDArrayResult nativeLessEqualConst),
    parityCase "coverage_ndarray_float_gt_const_rows"
      "PrivJail.RawNDArray.gtConstRowsFloat"
      [float64NDArrayArg floats, float64BitsScalar (0.5).toBits.toNat]
      (boolNDArrayResult floatGreaterConst)
  ]

/-! Explicit Python-list to NumPy representation materialization. -/
def representationCoverageSuffixCases : List Json :=
  let exactIntList : List Int := [-3, 0, 7]
  let exactIntArray := NDArrayListPrim.int64FromIntList exactIntList
  [
    parityCase "coverage_int_list_to_int64_ndarray"
      "PrivJail.NDArrayListPrim.int64FromIntList"
      [literal (toJson exactIntList)] (int64NDArrayResult exactIntArray)
  ]

end PrivJail.Extractor.PrimitiveTests.Profiles.NDArray
