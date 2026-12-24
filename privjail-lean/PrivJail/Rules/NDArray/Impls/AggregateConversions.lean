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

import PrivJail.Rules.NDArray.Impls.Quantize

namespace PrivJail

/-! Executable dtype conversion, histogram, lattice matmul, and descale implementations. -/

@[reducible] def castInt64ToFloat64NDArrayImpl :
    RuleImpl [.privNDArray] .privNDArray := fun env c =>
  let arr : PrivNDArray := env.lookup .here
  match arr.domain with
  | .int64 _ _ _ =>
      (.ok {
        storage := .plain (arr.value.castInt64ToFloat64)
        pshape := arr.pshape
        align := arr.align
        bound := arr.bound
        domain := .float64 false none none none
        maxRecords := arr.maxRecords },
       c)
  | .float64 _ _ _ _ => (.error .domainMismatch, c)
  | .uint64 _ => (.error .domainMismatch, c)

@[python_unfold]
def castInt64ToUInt64NDArrayImpl :
    RuleImpl [.privNDArray] .privNDArray := fun env c =>
  let arr : PrivNDArray := env.lookup .here
  match arr.domain with
  | .int64 _ _ _ =>
    (.ok {
      storage := .plain (arr.value.castInt64ToUInt64)
      pshape := arr.pshape
      align := arr.align
      bound := arr.bound
      domain := .uint64 none
      maxRecords := arr.maxRecords },
     c)
  | .float64 _ _ _ _ => (.error .domainMismatch, c)
  | .uint64 _ => (.error .domainMismatch, c)

/-! ### `histogramdd` over int64 NDArray records

This is the verified core for `privjail.numpy.histogramdd(x, bins)`.
The public Python wrapper normalizes the NumPy-compatible `bins` spelling
to explicit edge lists; this rule consumes only those explicit edges.
-/

@[reducible, python_unfold]
def strictIncreasingIntList (xs : List Int) : Bool :=
  (List.range (xs.length - 1)).all (fun i =>
    (xs[i]?).getD 0 < (xs[i + 1]?).getD 0)

@[reducible, python_unfold]
def histogramDDIntExactBinary64 (x : Int) : Bool :=
  x.natAbs ≤ exactBinary64IntBound

@[python_unfold]
def histogramDDEdgesValid (D : Nat) (edges : List (List Int)) : Bool :=
  (edges.length == D) &&
  edges.all (fun e =>
    (1 < e.length) && e.all histogramDDIntExactBinary64 &&
      strictIncreasingIntList e)

@[reducible, python_unfold]
def histogramDDBinsShape (edges : List (List Int)) : List Nat :=
  edges.map (fun e => e.length - 1)

/-- Proof-erased admission envelope for NumPy's binary64-backed
`histogramdd`. The enclosing implementation branch additionally fixes the
public shape to `[record, fixed D]` and the domain to `int64 (some B)`;
`MetadataValid` connects those public facts to the private sample matrix. -/
@[reducible] def HistogramDDInt64NativeFit
    (N B D : Nat) (edges : List (List Int)) : Prop :=
  N ≤ exactBinary64IntBound ∧
    B ≤ exactBinary64IntBound ∧
    histogramDDEdgesValid D edges = true

/-- The only verified entry to the raw `np.histogramdd` primitive. Its proof
argument is erased by extraction after the public guard has established exact
binary64 samples, edges, and output counts. -/
@[reducible, python_unfold]
def RawNDArray.histogramDDInt64Admitted
    (x : RawNDArray Int64) (edges : List (List Int))
    {N B D : Nat} (_hfit : HistogramDDInt64NativeFit N B D edges) :
    RawNDArray Int64 :=
  RawNDArray.histogramDDInt64 x edges

@[reducible, python_unfold]
def histogramDDInt64NDArrayImpl :
    RuleImpl [.privNDArray, .pub (List (List Int))] .privAggNDArray := fun env c =>
  let v : PrivNDArray := env.lookup .here
  let edges : List (List Int) := env.lookup (.there .here)
  match v.maxRecords with
  | none =>
      (.error (.domainUnbounded
        (some "histogramdd requires input.maxRecords to be set")), c)
  | some N =>
      if _hN : N ≤ exactBinary64IntBound then
        match v.pshape with
        | [.record, .fixed D] =>
            if hEdges : histogramDDEdgesValid D edges then
              match v.domain with
              | .int64 (some B) _ _ =>
                  if hB : B ≤ exactBinary64IntBound then
                    (.ok {
                      value := .int64
                        (RawNDArray.histogramDDInt64Admitted
                          v.value.toInt64 edges ⟨_hN, hB, hEdges⟩),
                      shape := histogramDDBinsShape edges,
                      layout := .flat,
                      domain := [.int64 (some N) none none],
                      bound := [{
                        l0 := none,
                        l1 := some (.nat v.bound),
                        linf := none,
                        l2 := none
                      }] }, c)
                  else
                    (.error (.valueError
                      (some "histogramdd requires input |values| <= 2^53")), c)
              | .int64 none _ _ =>
                  (.error (.domainUnbounded
                    (some "histogramdd requires a finite input linf bound")), c)
              | _ =>
                  (.error (.domainMismatch
                    (some "histogramdd requires an int64 NDArray")), c)
            else
              (.error (.shapeMismatch
                (some "histogramdd bins must match the record width, be strictly increasing, and stay within +/-2^53")), c)
        | _ =>
            (.error (.domainMismatch
              (some "histogramdd requires pshape [record, fixed D]")), c)
      else
        (.error (.valueError
          (some "histogramdd requires maxRecords <= 2^53 for exact counts")), c)

/-! ### Int64 lattice private-private matmul aggregate rule

This is the fixed-point waist for `PrivNDArray @ PrivNDArray`.
The executable raw value is `RawNDArray.matMulInt64Lattice D M left right`:
runtime lowering remains a single numpy `@`, while the raw Lean body is
total and always metadata-valid with public output shape `[D, M]`.
-/

@[python_fields "Cx" "Cy" "useL2", python_internal_struct]
structure MatMulInt64LatticeCommonNorm where
  Cx : Nat
  Cy : Nat
  /-- `true` selects the L2 facts. `false` selects the L1 facts. -/
  useL2 : Bool
deriving Repr, DecidableEq

/-- Select the strongest common supported norm deterministically. Both L2
    facts win; otherwise both L1 facts are required. Mixed norms are not
    converted. -/
@[python_helper]
def matMulInt64LatticeCommonNorm?
    (left right : NDArrayDomain) : Option MatMulInt64LatticeCommonNorm :=
  match left, right with
  | .int64 _ _ (some Cx), .int64 _ _ (some Cy) => some ⟨Cx, Cy, true⟩
  | .int64 _ (some Cx) _, .int64 _ (some Cy) _ => some ⟨Cx, Cy, false⟩
  | _, _ => none

@[python_fields "D" "M" "Cx" "Cy" "N" "useL2", python_internal_struct]
structure MatMulInt64LatticeAggParams where
  D : Nat
  M : Nat
  Cx : Nat
  Cy : Nat
  N : Nat
  useL2 : Bool
deriving Repr, DecidableEq

@[python_helper]
def matMulInt64LatticeAggParams? (left right : PrivNDArray) :
    Option MatMulInt64LatticeAggParams :=
  match left.pshape, right.pshape, left.maxRecords, right.maxRecords with
  | [.fixed D, .record], [.record, .fixed M], some Nl, some Nr =>
      match matMulInt64LatticeCommonNorm? left.domain right.domain with
      | some norm =>
          let N := min Nl Nr
          let cell := norm.Cx * norm.Cy
          if N * cell ≤ Int64.maxValue.toInt.natAbs then
            if N * cell ≤ exactBinary64IntBound then
              if left.align = right.align then
                some ⟨D, M, norm.Cx, norm.Cy, N, norm.useL2⟩
              else none
            else none
          else none
      | none => none
  | _, _, _, _ => none

@[python_helper]
def matMulInt64LatticeAggErrorKind (left right : PrivNDArray) :
    PrivJailError :=
  match left.pshape, right.pshape with
  | [.fixed _, .record], [.record, .fixed _] =>
      match left.maxRecords, right.maxRecords with
      | some Nl, some Nr =>
          match matMulInt64LatticeCommonNorm? left.domain right.domain with
          | some norm =>
              let N := min Nl Nr
              let cell := norm.Cx * norm.Cy
              if N * cell ≤ Int64.maxValue.toInt.natAbs then
                if N * cell ≤ exactBinary64IntBound then
                  -- If alignment also matches, `matMulInt64LatticeAggParams?`
                  -- succeeds and this error branch is unreachable. Keep a
                  -- defensive fallback for direct helper calls.
                  if left.align = right.align then .domainMismatch else .alignmentMismatch
                else .domainUnbounded
              else .domainUnbounded
          | none => .domainUnbounded
      | _, _ => .domainUnbounded
  | _, _ => .shapeMismatch

@[python_unfold]
def matMulInt64LatticeAggResult (left right : PrivNDArray) :
    Result PrivJailError PrivAggNDArray :=
  match matMulInt64LatticeAggParams? left right with
  | some p =>
      let rawLeft := left.value.toInt64
      let rawRight := right.value.toInt64
      .ok {
        value := .int64 (RawNDArray.matMulInt64Lattice p.D p.M rawLeft rawRight),
        shape := [p.D, p.M],
        layout := .flat,
        domain := [NDArrayDomain.int64 (some (p.N * (p.Cx * p.Cy))) none none],
        bound := [if p.useL2 then
          AggBound.l2Nat (left.bound * (p.Cx * p.Cy))
        else AggBound.l1Nat (left.bound * (p.Cx * p.Cy))] }
  | none => .error (matMulInt64LatticeAggErrorKind left right)

@[reducible] def matMulInt64LatticeNDArrayImpl :
    RuleImpl [.privNDArray, .privNDArray] .privAggNDArray :=
  fun env c =>
    (matMulInt64LatticeAggResult (env.lookup .here) (env.lookup (.there .here)), c)

@[reducible, python_unfold]
def descaleNDArrayDomainLinfOk (domain : NDArrayDomain) : Option Nat :=
  match domain with
  | NDArrayDomain.int64 (some linfC) _ _ =>
      if linfC ≤ exactBinary64IntBound then some linfC else none
  | _ => none

@[reducible, python_unfold]
def descaleNDArrayDomainBound? (k : Nat) : Option Nat → Option Float
  | none => none
  | some n => some (descaleNatBound n k)

@[reducible, python_helper]
def descaleNDArrayFloat64Domain (k : Nat)
    (linf l1 l2 : Option Nat) : NDArrayDomain :=
  .float64 false
    (descaleNDArrayDomainBound? k linf)
    (descaleNDArrayDomainBound? k l1)
    (descaleNDArrayDomainBound? k l2)

@[reducible] def descaleInt64ToFloat64NDArrayImpl :
    RuleImpl [.privNDArray, .pub Int] .privNDArray := fun env c =>
  let arr : PrivNDArray := env.lookup .here
  let kI : Int := env.lookup (.there .here)
  if 0 ≤ kI then
    let k : ℕ := kI.toNat
    match arr.domain with
    | .int64 linf l1 l2 =>
      match descaleNDArrayDomainLinfOk arr.domain with
      | some _ =>
        if k ≤ descaleScaleMax then
          (.ok {
            storage := .latticeFloat64 arr.value.toInt64
              { k := k, linf? := linf, l1? := l1, l2? := l2 }
            pshape := arr.pshape
            align := arr.align
            bound := arr.bound
            domain := descaleNDArrayFloat64Domain k linf l1 l2
            maxRecords := arr.maxRecords },
           c)
        else
          (.error (.domainUnbounded
            (some "ndarray descale: scale k > 52 exceeds binary64 exact-scaling budget")), c)
      | none =>
          (.error (.domainUnbounded
            (some "ndarray descale: domain lacks .int64 Linf bound ≤ 2^53")), c)
    | .float64 _ _ _ _ => (.error .domainMismatch, c)
    | .uint64 _ => (.error .domainMismatch, c)
  else
    (.error (.domainUnbounded
      (some "ndarray descale: scale k must be non-negative")), c)


end PrivJail
