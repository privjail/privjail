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

namespace PrivJail.Extractor.PrimitiveTests.Profiles.Scalar

open PrivJail.Extractor.PrimitiveTests.Core

/-! Scalar-domain parity cases and their ordered coverage slice. -/

def intDomainLoCase : Json :=
  let source : IntDomain := {
    lo? := some (-3)
    hi? := none
    valid := by intro _ _ _ hhi; cases hhi
  }
  obj [
    ("id", "runtime_int_domain_lo_projection"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.IntDomain.lo?"),
    ("args", toJson [obj [
      ("kind", "runtime_int_domain"),
      ("lo", toJson (-3 : Int)),
      ("hi", Json.null)
    ]]),
    ("expected", ok (obj [
      ("kind", "option"),
      ("tag", "some"),
      ("value", toJson (-3 : Int))
    ]))
  ]

def intDomainHiCase : Json :=
  let source : IntDomain := {
    lo? := some (-3)
    hi? := none
    valid := by intro _ _ _ hhi; cases hhi
  }
  obj [
    ("id", "runtime_int_domain_hi_projection"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.IntDomain.hi?"),
    ("args", toJson [obj [
      ("kind", "runtime_int_domain"),
      ("lo", toJson (-3 : Int)),
      ("hi", Json.null)
    ]]),
    ("expected", ok (obj [("kind", "option"), ("tag", "none")]))
  ]

def intDomainIntervalCase : Json :=
  let lo : Int := -3
  let hi : Int := 7
  let result := IntDomain.interval lo hi (by decide)
  obj [
    ("id", "runtime_int_domain_interval"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.IntDomain.interval"),
    ("args", toJson [literal (toJson lo), literal (toJson hi)]),
    ("expected", ok (obj [
      ("kind", "runtime_int_domain"),
      ("lo", toJson result.lo?),
      ("hi", toJson result.hi?)
    ]))
  ]

def floatDomainIntervalCase : Json :=
  let lo : Float := 1.5
  let hi : Float := 2.5
  let result := FloatDomain.interval lo hi
  obj [
    ("id", "runtime_float_domain_interval"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.FloatDomain.interval"),
    ("args", toJson [literal (toJson lo), literal (toJson hi)]),
    ("expected", ok (obj [
      ("kind", "runtime_float_domain"),
      ("lo", toJson result.lo),
      ("hi", toJson result.hi)
    ]))
  ]

def directMkDomainCase : Json :=
  obj [
    ("id", "runtime_value_kind_domain_dispatch"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.ValueKind.directMkDomain"),
    ("args", toJson [
      obj [("kind", "runtime_value_domain_ctor"), ("name", "int64")],
      obj [("kind", "runtime_int_any")]
    ]),
    ("expected", ok (obj [
      ("kind", "runtime_value_domain"),
      ("class", "int64"),
      ("spec", obj [("kind", "runtime_int_any")])
    ]))
  ]


def natProdCase : Json :=
  let input := [2, 3, 4]
  obj [
    ("id", "nat_prod"),
    ("admitted", toJson true),
    ("declaration", "List.natProd"),
    ("args", toJson [literal (toJson input)]),
    ("expected", ok (obj [
      ("kind", "scalar"),
      ("value", toJson input.natProd),
      ("python_type", "int")
    ]))
  ]

def scalarNatToFloatCase : Json :=
  let input : Nat := 9007199254740993
  let result := ScalarPrim.natToFloat input
  obj [
    ("id", "scalar_nat_to_float_rounding"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.ScalarPrim.natToFloat"),
    ("args", toJson [literal (toJson input)]),
    ("expected", ok (float64ScalarResult result))
  ]

def scalarPow2NegNatCase (id : String) (k : Nat) : Json :=
  let result := ScalarPrim.pow2NegNat k
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", "PrivJail.ScalarPrim.pow2NegNat"),
    ("args", toJson [literal (toJson k)]),
    ("expected", ok (float64ScalarResult result))
  ]

def scalarNatIsqrtCase : Json :=
  let input : Nat := 18446744073709551615
  let result := ScalarPrim.natIsqrt input
  obj [
    ("id", "scalar_nat_isqrt_large"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.ScalarPrim.natIsqrt"),
    ("args", toJson [literal (toJson input)]),
    ("expected", ok (obj [
      ("kind", "scalar"),
      ("value", toJson result),
      ("python_type", "int")
    ]))
  ]

def scalarSqrtFloatCase : Json :=
  let inputBits : Nat := 0x4010000000000000
  let input := Float.ofBits (UInt64.ofNat inputBits)
  let result := ScalarPrim.sqrtFloat input
  obj [
    ("id", "scalar_sqrt_nonnegative"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.ScalarPrim.sqrtFloat"),
    ("args", toJson [float64BitsScalar inputBits]),
    ("expected", ok (float64ScalarResult result))
  ]

def scalarIsFiniteCase (id : String) (inputBits : Nat) : Json :=
  let input := Float.ofBits (UInt64.ofNat inputBits)
  let result := Float.isFinite input
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", "Float.isFinite"),
    ("args", toJson [float64BitsScalar inputBits]),
    ("expected", ok (obj [
      ("kind", "scalar"),
      ("value", toJson result),
      ("python_type", "bool")
    ]))
  ]

def scalarFloatBitsExactCase (id : String) (inputBits : Nat) : Json :=
  let input := Float.ofBits (UInt64.ofNat inputBits)
  let result := ScalarPrim.floatBitsExact input
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", "PrivJail.ScalarPrim.floatBitsExact"),
    ("args", toJson [float64BitsScalar input.toBits.toNat]),
    ("expected", ok (obj [
      ("kind", "scalar"),
      ("value", toJson result.toNat),
      ("python_type", "int")
    ]))
  ]

def scalarFloatUnaryCase (id declaration : String)
    (operation : Float → Float) (inputBits : Nat) : Json :=
  let input := Float.ofBits (UInt64.ofNat inputBits)
  let result := operation input
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", declaration),
    ("args", toJson [float64BitsScalar inputBits]),
    ("expected", ok (float64ScalarResult result))
  ]

def scalarFloatToInt64Case : Json :=
  let inputBits : Nat := 0xc00e000000000000
  let input := Float.ofBits (UInt64.ofNat inputBits)
  let result := ScalarPrim.floatToInt64 input
  obj [
    ("id", "scalar_float_to_int64_guarded_negative"),
    ("admitted", toJson true),
    ("declaration", "PrivJail.ScalarPrim.floatToInt64"),
    ("args", toJson [float64BitsScalar inputBits]),
    ("expected", ok (obj [
      ("kind", "scalar"),
      ("value", toJson result.toInt),
      ("python_type", "int")
    ]))
  ]

def scalarNatBitLengthCase (id : String) (input : Nat) : Json :=
  let result := ScalarPrim.natBitLength input
  obj [
    ("id", id),
    ("admitted", toJson true),
    ("declaration", "PrivJail.ScalarPrim.natBitLength"),
    ("args", toJson [literal (toJson input)]),
    ("expected", ok (obj [
      ("kind", "scalar"),
      ("value", toJson result),
      ("python_type", "int")
    ]))
  ]



def cases : List Json := [
  natProdCase,
  scalarNatToFloatCase,
  scalarPow2NegNatCase "scalar_pow2_min_subnormal" 1074,
  scalarPow2NegNatCase "scalar_pow2_underflow_zero" 1075,
  scalarNatIsqrtCase,
  scalarSqrtFloatCase,
  scalarIsFiniteCase "scalar_is_finite_zero" 0x8000000000000000,
  scalarIsFiniteCase "scalar_is_finite_infinity" 0x7ff0000000000000,
  scalarIsFiniteCase "scalar_is_finite_nan" 0x7ff8000000000042,
  scalarFloatBitsExactCase "scalar_float_bits_negative_zero" 0x8000000000000000,
  scalarFloatBitsExactCase "scalar_float_bits_canonical_nan" 0x7ff8000000000042,
  scalarFloatUnaryCase "scalar_float_ceil_negative_fraction"
    "PrivJail.ScalarPrim.floatCeil" ScalarPrim.floatCeil 0xbff4000000000000,
  scalarFloatUnaryCase "scalar_float_abs_negative_zero"
    "PrivJail.ScalarPrim.floatAbs" ScalarPrim.floatAbs 0x8000000000000000,
  scalarFloatUnaryCase "scalar_float_neg_positive_zero"
    "PrivJail.ScalarPrim.floatNeg" ScalarPrim.floatNeg 0x0000000000000000,
  scalarFloatToInt64Case,
  scalarNatBitLengthCase "scalar_nat_bit_length_zero" 0,
  scalarNatBitLengthCase "scalar_nat_bit_length_wide" (2 ^ 130 + 7),
  intDomainLoCase,
  intDomainHiCase,
  intDomainIntervalCase,
  floatDomainIntervalCase,
  directMkDomainCase
]

/-! Python stdlib and scalar representation registrations. These cases retain
their historical position in `FixtureAll.allCases`. -/
def representationCoveragePrefixCases : List Json :=
  let takeInput : List Int := [4, 1, 4, 2]
  let takeResult := takeInput.take 3
  let countResult := takeInput.count 4
  let finiteInput := Float.ofBits 0x7fe0000000000000
  let finiteResult := Float.isFinite finiteInput
  [
    parityCase "coverage_list_take"
      "List.take"
      [literal (toJson (3 : Nat)), literal (toJson takeInput)]
      (listResult (toJson takeResult)),
    parityCase "coverage_list_count"
      "List.count"
      [literal (toJson (4 : Int)), literal (toJson takeInput)]
      (scalarResult (toJson countResult) "int"),
    parityCase "coverage_series_float_is_finite"
      "Float.isFinite"
      [float64BitsScalar finiteInput.toBits.toNat]
      (scalarResult (toJson finiteResult) "bool")
  ]

end PrivJail.Extractor.PrimitiveTests.Profiles.Scalar
