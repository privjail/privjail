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

import PrivJail.Raw.Numpy.Basic
import PrivJail.Raw.Numpy.Primitive
import PrivJail.Numeric
import PrivJail.Extractor.Attributes

/-!
  Raw NDArray derived layer: composed raw algorithms that compose
  multiple `Primitive.lean` operations or non-primitive helpers.
  Most definitions here should use `@[python_unfold]`: they are
  derived helpers for inline expansion at extraction, not new trusted
  primitive boundaries.

  This file contains:
  - Row-wise normalize composed pipelines (`normalizeRowFloat`,
    `l2NormalizeRowsFloat`, …)
  - Quantize chain composition (`quantizeChainInt64` + bridges)
  - Softmax row kernel composition
  - sum-columns / descale composition helpers
  - Broadcast composition wrappers

  Heavy proofs should live in `Proofs.lean`; reviewed executable NumPy
  boundaries should live in `Primitive.lean`.
-/

namespace PrivJail

/-! ### Leading-axis flattening

`flattenRows` is a derived shape calculation followed by the atomic
`RawNDArray.reshape` boundary. Keeping the list match and `natProd` visible to
the extractor avoids treating conditional shape inspection plus reshape as one
trusted primitive. The scalar case is an identity and all rank-positive cases
preserve the leading axis. -/

@[python_unfold]
def RawNDArray.flattenRows (x : RawNDArray α) : RawNDArray α :=
  match x.shape with
  | n :: inner => RawNDArray.reshape x [n, inner.natProd]
  | [] => x

/-! ### Native int64 execution envelopes

These proof-only contracts record the public arithmetic budgets required by
the native int64 normalize pipelines. `MetadataValid` separately connects the
declared `B`/`D` to every private cell and the runtime rank-2 shape. Keeping
that split lets extraction erase the witnesses without scanning or converting
large private arrays.

The row sums, square sums, and integer square-root vectors are physically
numpy int64 even though their proof-facing type is `RawNDArray Int`. Thus these
contracts are also the admission boundary for the explicit native math view in
`Primitive.lean`; no verified rule may invoke that internal family without one
of these witnesses. Unbounded mathematical integer endpoints use an explicit
ndarray-to-scalar interop boundary outside the raw layer. -/

/-- L1 row reduction, numerator multiplication, and native output-cell fit. -/
@[reducible] def RawNDArray.NativeL1RowsFit (B D C : Nat) : Prop :=
  D * B ≤ Int64.maxValue.toInt.natAbs ∧
    B * C ≤ Int64.maxValue.toInt.natAbs ∧
    C ≤ Int64.maxValue.toInt.natAbs

/-- L2 square/self-dot reduction, numerator multiplication, and cell fit. -/
@[reducible] def RawNDArray.NativeL2RowsFit (B D C : Nat) : Prop :=
  D * B * B ≤ Int64.maxValue.toInt.natAbs ∧
    B * C ≤ Int64.maxValue.toInt.natAbs ∧
    C ≤ Int64.maxValue.toInt.natAbs ∧
    C * C ≤ Int64.maxValue.toInt.natAbs

/-- L2 normalize additionally re-reduces radius-`C` rows during clipping. -/
@[reducible] def RawNDArray.NativeL2NormalizeRowsFit (B D C : Nat) : Prop :=
  RawNDArray.NativeL2RowsFit B D C ∧
    D * C * C ≤ Int64.maxValue.toInt.natAbs

/-! ### Aggregate fixed-point residual composition -/

/-- Fixed-point residual `2^k * x - estimate` built entirely from native
    int64 boundaries. The public rule admits this composition only when the
    scale scalar, scaled cells, estimate cells, and residual cells all fit
    signed int64 and the estimate length equals the source size. -/
@[python_unfold]
def RawNDArray.subScaledInt64Public
    (x : RawNDArray Int64) (k : Nat) (estimate : List Int) : RawNDArray Int64 :=
  let scaled := RawNDArray.mulScalarIntInt64 (Int.ofNat (2 ^ k)) x
  let estimateVector := NDArrayListPrim.int64FromIntList estimate
  let estimateArray := RawNDArray.reshape estimateVector x.shape
  RawNDArray.subElementwiseInt64 scaled estimateArray

/-! ### Float sanitize composition

`sanitizeFloat` is the deterministic NaN/inf repair used by quantize
chains and the public `nan_to_num` wrapper. It is derived from one-op
primitive boundaries: `np.isfinite` and `np.where(mask, x, scalar)`. -/

@[python_unfold]
def RawNDArray.sanitizeFloat (lo : Float) (x : RawNDArray Float) :
    RawNDArray Float :=
  RawNDArray.whereFloatConstElse (RawNDArray.isFiniteFloat x) x lo

/-! ### Descale composition

`descaleInt64ToFloat64` is a derived helper: cast int64 to float64,
then apply one scalar multiply. This keeps each primitive boundary to a
single numpy operation while preserving the public helper name used by
rules and proofs. -/

@[python_unfold]
def RawNDArray.descaleInt64ToFloat64 (x : RawNDArray Int64) (k : Nat) :
  RawNDArray Float :=
  RawNDArray.mulConstFloat
    (ScalarPrim.pow2NegNat k)
    (RawNDArray.castInt64ToFloat64 x)

/-! ### UInt64 clip composition

`clipUInt64 x K` uses `K - 1` as its inclusive upper bound, with upper
bound zero when `K = 0`. The raw numpy boundary is the one-op
`np.clip(x, 0, upper)` primitive; converting `K` to `upper` is a derived
helper so Python does not compute `{K} - 1` as `-1` for the zero case. -/

/-- Total public upper clip. Bounds above `UInt64.max` are exact no-ops;
    the in-range branch delegates to the one-op bounded NumPy primitive. -/
@[python_unfold]
def RawNDArray.clipUInt64Upper (x : RawNDArray UInt64) (upper : ℕ) :
    RawNDArray UInt64 :=
  if hupper : upper < (18446744073709551616 : Nat) then
    RawNDArray.clipUInt64UpperBounded x upper (by simpa using hupper)
  else
    x

@[python_unfold]
def RawNDArray.clipUInt64 (x : RawNDArray UInt64) (K : ℕ) :
    RawNDArray UInt64 :=
  RawNDArray.clipUInt64Upper x (if K = 0 then 0 else K - 1)

/-! ### Row reductions

These helpers intentionally unfold to small raw numpy primitives:
reshape, elementwise abs/square, axis-1 sum, and rowwise sqrt. They
preserve exact row-wise semantics while avoiding compound
`python_prim_inline` row-reduction kernels. -/

@[python_unfold]
def RawNDArray.rowL1NormsInt64 (x : RawNDArray Int64) : RawNDArray Int :=
  let rows := RawNDArray.flattenRows x
  let absRows := RawNDArray.absInt64 rows
  RawNDArray.sumRowsInt64 absRows

@[python_unfold]
def RawNDArray.rowL2SqSumsInt64 (x : RawNDArray Int64) : RawNDArray Int :=
  let rows := RawNDArray.flattenRows x
  RawNDArray.rowSelfDotInt64 rows

@[python_unfold]
def RawNDArray.rowL1NormsFloat (x : RawNDArray Float) : RawNDArray Float :=
  let rows := RawNDArray.flattenRows x
  let absRows := RawNDArray.absFloat rows
  RawNDArray.sumRowsFloat absRows

@[python_unfold]
def RawNDArray.rowL2NormsFloat (x : RawNDArray Float) : RawNDArray Float :=
  let rows := RawNDArray.flattenRows x
  let squared := RawNDArray.squareFloat rows
  let sums := RawNDArray.sumRowsFloat squared
  RawNDArray.sqrtRowsFloat sums

/-! ### Row-wise application helpers

These public raw helper names are intentionally derived compositions. Their
components are ordinary one-operation boundaries such as row maximum, generic
reshape, broadcast floor-divide/multiply, row comparison, and elementwise
`np.where`; they are not additional fused boundaries. -/

@[python_unfold]
def RawNDArray.reshapeRowsLikeInt64
    (rows : RawNDArray Int) (x : RawNDArray Int64) : RawNDArray Int :=
  RawNDArray.reshape rows
    ((x.shape.head?).getD 0 :: x.shape.tail.map (fun _ => 1))

@[python_unfold]
def RawNDArray.reshapeRowsLikeFloat
    (rows : RawNDArray Float) (x : RawNDArray Float) : RawNDArray Float :=
  RawNDArray.reshape rows
    ((x.shape.head?).getD 0 :: x.shape.tail.map (fun _ => 1))

@[python_unfold]
def RawNDArray.reshapeBoolRowsLikeInt64
    (rows : RawNDArray Bool) (x : RawNDArray Int64) : RawNDArray Bool :=
  RawNDArray.reshape rows
    ((x.shape.head?).getD 0 :: x.shape.tail.map (fun _ => 1))

@[python_unfold]
def RawNDArray.reshapeBoolRowsLikeFloat
    (rows : RawNDArray Bool) (x : RawNDArray Float) : RawNDArray Bool :=
  RawNDArray.reshape rows
    ((x.shape.head?).getD 0 :: x.shape.tail.map (fun _ => 1))

@[python_unfold]
def RawNDArray.floorDivByRowsInt64
    (x : RawNDArray Int64) (rows : RawNDArray Int) :
    RawNDArray Int64 :=
  let safeRows := RawNDArray.maxConstRowsInt rows 1
  let denom := RawNDArray.reshapeRowsLikeInt64 safeRows x
  RawNDArray.floorDivBroadcastPositiveInt64 x denom

@[python_unfold]
def RawNDArray.floorDivByRowsPositiveFloorWhereInt64
    (cond : RawNDArray Bool) (x : RawNDArray Int64) (rows : RawNDArray Int) :
    RawNDArray Int64 :=
  let denom := RawNDArray.reshapeRowsLikeInt64 rows x
  RawNDArray.floorDivBroadcastPositiveFloorWhereInt64 cond x denom

@[python_unfold]
def RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64
    (cond : RawNDArray Bool) (x : RawNDArray Int64) (rows : RawNDArray Int)
    (elseX : RawNDArray Int64) : RawNDArray Int64 :=
  let denom := RawNDArray.reshapeRowsLikeInt64 rows x
  RawNDArray.floorDivBroadcastPositiveFloorWhereElseInt64 cond x denom elseX

@[python_unfold]
def RawNDArray.divByPositiveRowsFloat (x : RawNDArray Float) (rows : RawNDArray Float) :
    RawNDArray Float :=
  let denom := RawNDArray.reshapeRowsLikeFloat rows x
  RawNDArray.divBroadcastPositiveFloat x denom

@[python_unfold]
def RawNDArray.whereRowsLeConstInt64
    (rows : RawNDArray Int) (C : Int)
    (thenX elseX : RawNDArray Int64) : RawNDArray Int64 :=
  let rowCond := RawNDArray.leConstRowsInt rows C
  let cond := RawNDArray.reshapeBoolRowsLikeInt64 rowCond thenX
  RawNDArray.whereBroadcastInt64 cond thenX elseX

@[python_unfold]
def RawNDArray.whereRowsGtConstFloat
    (rows : RawNDArray Float) (C : Float)
    (thenX elseX : RawNDArray Float) : RawNDArray Float :=
  let rowCond := RawNDArray.gtConstRowsFloat rows C
  let cond := RawNDArray.reshapeBoolRowsLikeFloat rowCond thenX
  RawNDArray.whereBroadcastFloat cond thenX elseX

@[python_unfold]
def RawNDArray.rowMaxsFloat (x : RawNDArray Float) : RawNDArray Float :=
  let rows := RawNDArray.flattenRows x
  RawNDArray.maxRowsFloat rows

@[python_unfold]
def RawNDArray.rowSumsFloat (x : RawNDArray Float) : RawNDArray Float :=
  let rows := RawNDArray.flattenRows x
  RawNDArray.sumRowsFloat rows

@[python_unfold]
def RawNDArray.subByRowsFloat (x : RawNDArray Float) (rows : RawNDArray Float) :
    RawNDArray Float :=
  let offsets := RawNDArray.reshapeRowsLikeFloat rows x
  RawNDArray.subBroadcastFloat x offsets

/-- Fast floor-sqrt seed. This is a performance hint only; the executable
`rowFloorSqrtIntExec` verifies nearby integer candidates and falls back to
the proven binary-search loop if verification fails. -/
@[python_unfold]
def RawNDArray.rowFloorSqrtIntSeed (rows : RawNDArray Int) : RawNDArray Int :=
  let nonneg := RawNDArray.maxConstRowsInt rows 0
  let asFloat := RawNDArray.castRowsIntToFloat nonneg
  RawNDArray.castRowsFloatToInt (RawNDArray.floorFloat (RawNDArray.sqrtRowsFloat asFloat))

@[python_helper]
def RawNDArray.rowFloorSqrtIntCandidateOk
    (rows cand : RawNDArray Int) : RawNDArray Bool :=
  let zero := RawNDArray.constLikeRowsInt cand 0
  let nonneg := RawNDArray.leRowsInt zero cand
  let denom := RawNDArray.maxConstRowsInt cand 1
  let lower := RawNDArray.leRowsInt cand (RawNDArray.floorDivRowsInt rows denom)
  let next := RawNDArray.addConstRowsInt cand 1
  let upper := RawNDArray.ltRowsInt (RawNDArray.floorDivRowsInt rows next) next
  RawNDArray.andRowsBool nonneg (RawNDArray.andRowsBool lower upper)

@[python_helper]
def RawNDArray.rowFloorSqrtIntExecTry
    (rows cand fallback : RawNDArray Int) : RawNDArray Int :=
  RawNDArray.whereRowsInt (RawNDArray.rowFloorSqrtIntCandidateOk rows cand) cand fallback

@[python_unfold]
def RawNDArray.rowFloorSqrtIntExecStepMid
    (lo hi : RawNDArray Int) : RawNDArray Int :=
  RawNDArray.floorDivConstRowsInt
    (RawNDArray.addConstRowsInt (RawNDArray.addRowsInt lo hi) 1) 2

@[python_unfold]
def RawNDArray.rowFloorSqrtIntExecStepOk
    (rows mid : RawNDArray Int) : RawNDArray Bool :=
  RawNDArray.leRowsInt mid (RawNDArray.floorDivRowsInt rows mid)

@[python_helper]
def RawNDArray.rowFloorSqrtIntExecStepLo
    (rows lo hi : RawNDArray Int) : RawNDArray Int :=
  let mid := RawNDArray.rowFloorSqrtIntExecStepMid lo hi
  let ok := RawNDArray.rowFloorSqrtIntExecStepOk rows mid
  RawNDArray.whereRowsInt ok mid lo

@[python_helper]
def RawNDArray.rowFloorSqrtIntExecStepHi
    (rows lo hi : RawNDArray Int) : RawNDArray Int :=
  let mid := RawNDArray.rowFloorSqrtIntExecStepMid lo hi
  let ok := RawNDArray.rowFloorSqrtIntExecStepOk rows mid
  RawNDArray.whereRowsInt ok hi (RawNDArray.subConstRowsInt mid 1)

@[python_helper]
def RawNDArray.rowFloorSqrtIntExecFallback (rows : RawNDArray Int) : RawNDArray Int :=
  let lo0 := RawNDArray.constLikeRowsInt rows 0
  let hi0 := RawNDArray.constLikeRowsInt rows (4294967295 : Int)
  let lo1 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo0 hi0
  let hi1 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo0 hi0
  let lo2 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo1 hi1
  let hi2 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo1 hi1
  let lo3 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo2 hi2
  let hi3 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo2 hi2
  let lo4 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo3 hi3
  let hi4 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo3 hi3
  let lo5 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo4 hi4
  let hi5 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo4 hi4
  let lo6 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo5 hi5
  let hi6 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo5 hi5
  let lo7 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo6 hi6
  let hi7 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo6 hi6
  let lo8 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo7 hi7
  let hi8 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo7 hi7
  let lo9 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo8 hi8
  let hi9 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo8 hi8
  let lo10 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo9 hi9
  let hi10 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo9 hi9
  let lo11 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo10 hi10
  let hi11 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo10 hi10
  let lo12 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo11 hi11
  let hi12 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo11 hi11
  let lo13 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo12 hi12
  let hi13 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo12 hi12
  let lo14 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo13 hi13
  let hi14 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo13 hi13
  let lo15 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo14 hi14
  let hi15 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo14 hi14
  let lo16 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo15 hi15
  let hi16 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo15 hi15
  let lo17 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo16 hi16
  let hi17 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo16 hi16
  let lo18 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo17 hi17
  let hi18 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo17 hi17
  let lo19 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo18 hi18
  let hi19 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo18 hi18
  let lo20 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo19 hi19
  let hi20 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo19 hi19
  let lo21 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo20 hi20
  let hi21 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo20 hi20
  let lo22 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo21 hi21
  let hi22 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo21 hi21
  let lo23 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo22 hi22
  let hi23 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo22 hi22
  let lo24 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo23 hi23
  let hi24 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo23 hi23
  let lo25 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo24 hi24
  let hi25 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo24 hi24
  let lo26 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo25 hi25
  let hi26 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo25 hi25
  let lo27 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo26 hi26
  let hi27 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo26 hi26
  let lo28 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo27 hi27
  let hi28 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo27 hi27
  let lo29 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo28 hi28
  let hi29 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo28 hi28
  let lo30 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo29 hi29
  let hi30 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo29 hi29
  let lo31 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo30 hi30
  let hi31 := RawNDArray.rowFloorSqrtIntExecStepHi rows lo30 hi30
  let lo32 := RawNDArray.rowFloorSqrtIntExecStepLo rows lo31 hi31
  lo32

@[python_helper]
def RawNDArray.rowFloorSqrtIntExec (rows : RawNDArray Int) : RawNDArray Int :=
  let seed := RawNDArray.rowFloorSqrtIntSeed rows
  let base := RawNDArray.maxConstRowsInt (RawNDArray.subConstRowsInt seed 1) 0
  let cand0 := base
  let cand1 := RawNDArray.addConstRowsInt base 1
  let cand2 := RawNDArray.addConstRowsInt base 2
  let ok0 := RawNDArray.rowFloorSqrtIntCandidateOk rows cand0
  let ok1 := RawNDArray.rowFloorSqrtIntCandidateOk rows cand1
  let ok2 := RawNDArray.rowFloorSqrtIntCandidateOk rows cand2
  let okAny := RawNDArray.orRowsBool ok0 (RawNDArray.orRowsBool ok1 ok2)
  if RawNDArray.allRowsBool okAny then
    RawNDArray.whereRowsInt ok0 cand0 (RawNDArray.whereRowsInt ok1 cand1 cand2)
  else
    RawNDArray.whereRowsInt ok0 cand0
      (RawNDArray.whereRowsInt ok1 cand1
        (RawNDArray.whereRowsInt ok2 cand2
          (RawNDArray.rowFloorSqrtIntExecFallback rows)))

def RawNDArray.rowFloorSqrtInt (rows : RawNDArray Int) :
    RawNDArray Int :=
  rows.map (fun v => (ScalarPrim.natIsqrt v.toNat : Int))

@[python_unfold]
def RawNDArray.rowCeilSqrtInt (rows : RawNDArray Int) : RawNDArray Int :=
  let roots := RawNDArray.rowFloorSqrtInt rows
  let rootsSq := RawNDArray.mulRowsInt roots roots
  let needs := RawNDArray.ltRowsInt rootsSq rows
  let bumps := RawNDArray.boolToIntRows needs
  RawNDArray.addRowsInt roots bumps

@[python_unfold]
def RawNDArray.rowCeilSqrtIntExec (rows : RawNDArray Int) : RawNDArray Int :=
  let roots := RawNDArray.rowFloorSqrtIntExec rows
  let rootsSq := RawNDArray.mulRowsInt roots roots
  let needs := RawNDArray.ltRowsInt rootsSq rows
  let bumps := RawNDArray.boolToIntRows needs
  RawNDArray.addRowsInt roots bumps

/-! ### Row-wise L2 normalization

`y_i = x_i / ‖x_i‖₂` per row; zero-norm rows pass through
unchanged (deterministic policy). Same weakened value contract as
the matmul kernel: the runtime norm is a numpy reduction whose float
accumulation order differs from the Lean reference fold — cell
values are utility-only, and the rule's *declared* output facts
(`l2 = 1`, `linf = 1` — the operation's defining property in exact
arithmetic) drive the verified integer waist.

The row body composes the ndarray primitives `squareFloat`, `sumFloatCells`,
and `divScalarFloat` from `Primitive.lean` with the stdlib scalar boundary
`ScalarPrim.sqrtFloat`. This keeps each executable boundary independently
reviewable while the normalization algorithm remains visible in Lean. -/

@[python_unfold]
def RawNDArray.normalizeRowFloat (r : RawNDArray Float) : RawNDArray Float :=
  let n := ScalarPrim.sqrtFloat (RawNDArray.sumFloatCells (RawNDArray.squareFloat r))
  if 0 < n then RawNDArray.divScalarFloat r n else r

@[python_unfold]
def RawNDArray.l2NormalizeRowsFloat (x : RawNDArray Float) : RawNDArray Float :=
  let norms := RawNDArray.rowL2NormsFloat x
  let scaled := RawNDArray.divByPositiveRowsFloat x norms
  RawNDArray.whereRowsGtConstFloat norms 0 scaled x

/-! ### Int math reference: L1 norm and L1 clip

Pure-math reference implementations on `RawNDArray Int`. These are
the specs that `l1ClipInt64` / Int64-native kernels are equivalent to
on the math view (`Int64.toInt`). Not `@[python_prim*]` — they are
derived helpers, not raw numpy boundaries. -/

/-- L1 norm of a flat integer array: sum of absolute values. Math `ℕ`
    output is arbitrary-precision. Extraction lives on the Int64-typed
    `RawNDArray.l1NormInt64`; this Int version is the math spec. -/
def RawNDArray.l1Norm (x : RawNDArray Int) : Nat :=
  x.data.foldl (fun acc v => acc + v.natAbs) 0

/-- L1-bound check on fixed-width-cell ndarrays. The fixed-width
    pandas/numpy `int64` cells are bridged to the mathematical view via
    `Int64.toInt` so the bound (`ℕ`, arbitrary precision) measures the
    math L1 norm — no fixed-width overflow can poison the check.
    Int64-only: this check is consumed by the privjail-aware
    `NDArrayDomain.recordL1Le` domain (defined elsewhere in the
    privjail layer); from the raw side, this is just an L1 bound on a
    `RawNDArray Int64`. -/
def RawNDArray.checkL1Le (C : Nat) (r : RawNDArray Int64) : Prop :=
  (r.map Int64.toInt).l1Norm ≤ C

/-- L∞-bound check on fixed-width-cell ndarrays: every cell's
    magnitude is at most `B` (equivalently `‖x‖∞ ≤ B`), bridged to math
    ints like `checkL1Le`. -/
def RawNDArray.checkLinfLe (B : Nat) (r : RawNDArray Int64) : Prop :=
  ∀ c ∈ r.data, c.toInt.natAbs ≤ B

/-- L1 clip: if `‖x‖₁ > C`, scale each element by `C / ‖x‖₁`.
    Otherwise return unchanged. This is per-sample gradient clipping.
    Mathematical spec; extraction lives on `RawNDArray.l1ClipInt64`. -/
def RawNDArray.l1Clip (C : Nat) (x : RawNDArray Int) : RawNDArray Int :=
  if x.l1Norm ≤ C then x
  else ⟨x.shape, x.data.map (fun v => Int.tdiv (v * (C : Int)) (x.l1Norm : Int))⟩

/-! ### Int math reference: L2 norm-square and L2 clip

Squared-norm machinery in exact ℤ/ℕ: comparisons happen on `‖x‖₂²`
vs `C²` (no real square root anywhere), and the clip scale divisor is
the *ceiling* integer square root `⌈√normSq⌉` — ceiling (not floor)
is what makes the scaled squared norm provably land under `C²`. -/

/-- Squared L2 norm of a flat integer array (math `ℕ` spec). -/
def RawNDArray.l2NormSq (x : RawNDArray Int) : Nat :=
  x.data.foldl (fun acc v => acc + v.natAbs * v.natAbs) 0

/-- Squared-L2 bound check on fixed-width-cell ndarrays (bridged to
    the math view via `Int64.toInt`, mirror of `checkL1Le`). -/
def RawNDArray.checkL2SqLe (C : Nat) (r : RawNDArray Int64) : Prop :=
  (r.map Int64.toInt).l2NormSq ≤ C * C

/-- Ceiling integer square root: least `n` with `m ≤ n * n`.

The executable body is written through `ScalarPrim.natIsqrt`, which already has
the scalar Python lowering to `math.isqrt`. Keeping this as an unfolded
composition avoids adding a raw ndarray primitive for a public scalar helper. -/
@[python_unfold]
def ceilSqrt (m : Nat) : Nat :=
  let r := ScalarPrim.natIsqrt m
  if r * r = m then r else r + 1

/-! ### Vectorized integer row clipping and normalization -/

/-- Exact row-wise L1 clip: apply `l1ClipInt64 C` to each axis-0 slice
    of a 2D+ ndarray. This truncating `abs`/`sign` path supports exact
    `mapRows` lemmas; the public value-level L1 row clip uses
    `l1ClipRowsInt64FloorSlack`. -/
@[python_unfold]
def RawNDArray.l1ClipRowsInt64 (C : Nat) (x : RawNDArray Int64) : RawNDArray Int64 :=
  let norms := RawNDArray.rowL1NormsInt64 x
  let numerator := RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x)
  let quot := RawNDArray.floorDivByRowsInt64 numerator norms
  let scaled := RawNDArray.mulElementwiseRowsInt64 (RawNDArray.signInt64 x) quot
  RawNDArray.whereRowsLeConstInt64 norms (C : Int) x scaled

/-- Row-wise integer scale toward lattice radius `C`.

    The divisor construction is norm-specific, while this shared core
    carries the common truncating `abs`/`sign` decomposition. -/
@[python_unfold]
def RawNDArray.scaleRowsToRadiusWithDivisorsInt64
    (C : Nat) (x : RawNDArray Int64) (divisors : RawNDArray Int) :
    RawNDArray Int64 :=
  let numerator := RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x)
  let quot := RawNDArray.floorDivByRowsInt64 numerator divisors
  RawNDArray.mulElementwiseRowsInt64 (RawNDArray.signInt64 x) quot

/-- Row-wise integer scale toward lattice radius `C` using L1 row norms. -/
@[python_unfold]
def RawNDArray.l1ScaleRowsToRadiusInt64 (C : Nat) (x : RawNDArray Int64) :
    RawNDArray Int64 :=
  let norms := RawNDArray.rowL1NormsInt64 x
  RawNDArray.scaleRowsToRadiusWithDivisorsInt64 C x norms

/-- Row-wise integer scale toward lattice radius `C` using the ceiling-L2
    denominator. The final normalize bound is established by composing this
    scaler with the floor-plus-slack row clip. -/
@[python_unfold]
def RawNDArray.l2ScaleRowsToRadiusInt64 (C : Nat) (x : RawNDArray Int64) :
    RawNDArray Int64 :=
  let sqSums := RawNDArray.rowL2SqSumsInt64 x
  let roots := RawNDArray.rowFloorSqrtIntExec sqSums
  let rootsSq := RawNDArray.mulRowsInt roots roots
  let needs := RawNDArray.ltRowsInt rootsSq sqSums
  let bumps := RawNDArray.boolToIntRows needs
  let divisors := RawNDArray.addRowsInt roots bumps
  RawNDArray.scaleRowsToRadiusWithDivisorsInt64 C x divisors

/-- Exact row-wise L2 clip over axis-0 slices. This truncating
    `abs`/`sign` implementation supports exact
    `mapRows (l2ClipInt64 C)` lemmas. Public clipping and normalization
    use the floor-plus-slack implementation below. -/
@[python_unfold]
def RawNDArray.l2ClipRowsInt64 (C : Nat) (x : RawNDArray Int64) : RawNDArray Int64 :=
  let sqSums := RawNDArray.rowL2SqSumsInt64 x
  let roots := RawNDArray.rowFloorSqrtIntExec sqSums
  let rootsSq := RawNDArray.mulRowsInt roots roots
  let needs := RawNDArray.ltRowsInt rootsSq sqSums
  let bumps := RawNDArray.boolToIntRows needs
  let divisors := RawNDArray.addRowsInt roots bumps
  let numerator := RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x)
  let quot := RawNDArray.floorDivByRowsInt64 numerator divisors
  let scaled := RawNDArray.mulElementwiseRowsInt64 (RawNDArray.signInt64 x) quot
  RawNDArray.whereRowsLeConstInt64 sqSums ((C : Int) * (C : Int)) x scaled

/-- Floor-division row L1 clip. The scaled branch shrinks the internal
    radius by the public row width, so floor rounding still yields the
    public certified L1 radius `C`. Only rows whose norm exceeds `C`
    are overwritten, and their divisors are positive. -/
@[python_unfold]
def RawNDArray.l1ClipRowsInt64FloorSlack (C : Nat) (x : RawNDArray Int64) :
    RawNDArray Int64 :=
  let norms := RawNDArray.rowL1NormsInt64 x
  let rowWidth := x.shape.tail.natProd
  let internalC := C - rowWidth
  let numerator := RawNDArray.mulScalarIntInt64 (internalC : Int) x
  let activeRows := RawNDArray.gtConstRowsInt norms (C : Int)
  let active := RawNDArray.reshapeBoolRowsLikeInt64 activeRows numerator
  RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64 active numerator norms x

/-- Floor-division row L2 clip. The scaled branch shrinks the internal
    radius by `ceilSqrt(D)`, where `D` is the public row width, so floor
    rounding still yields the public certified L2 radius `C`. Only rows
    whose norm exceeds `C` are overwritten, and their divisors are
    positive. -/
@[python_unfold]
def RawNDArray.l2ClipRowsInt64FloorSlack (C : Nat) (x : RawNDArray Int64) :
    RawNDArray Int64 :=
  let sqSums := RawNDArray.rowL2SqSumsInt64 x
  let roots := RawNDArray.rowFloorSqrtIntExec sqSums
  let rootsSq := RawNDArray.mulRowsInt roots roots
  let needs := RawNDArray.ltRowsInt rootsSq sqSums
  let bumps := RawNDArray.boolToIntRows needs
  let divisors := RawNDArray.addRowsInt roots bumps
  let rowWidth := x.shape.tail.natProd
  let slack := ceilSqrt rowWidth
  let internalC := C - slack
  let numerator := RawNDArray.mulScalarIntInt64 (internalC : Int) x
  let activeRows := RawNDArray.gtConstRowsInt sqSums ((C : Int) * (C : Int))
  let active := RawNDArray.reshapeBoolRowsLikeInt64 activeRows numerator
  RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64 active numerator divisors x

/-- Integer-lattice row normalization followed by the certified L2
    floor-plus-slack clip. -/
@[python_unfold]
def RawNDArray.l2NormalizeRowsInt64 (C : Nat) (x : RawNDArray Int64) :
    RawNDArray Int64 :=
  let preclip := RawNDArray.l2ScaleRowsToRadiusInt64 C x
  RawNDArray.l2ClipRowsInt64FloorSlack C preclip

/-- L2 clip: if `‖x‖₂² > C²`, scale each cell by `C / ⌈√‖x‖₂²⌉`
    (T-division). Mathematical spec; the Int64-native extraction
    kernel lands with the rule wiring. -/
def RawNDArray.l2Clip (C : Nat) (x : RawNDArray Int) : RawNDArray Int :=
  if x.l2NormSq ≤ C * C then x
  else ⟨x.shape,
    x.data.map (fun v => Int.tdiv (v * (C : Int)) ((ceilSqrt x.l2NormSq : Nat) : Int))⟩

/-! ### Integer outer-product proof helper -/

/-- Flattened row-major outer product of two Int64 vectors, viewed as
exact integers. This is proof-only material for private-private matmul
aggregate soundness and intentionally has no Python annotation. -/
def RawNDArray.outerProductInt64AsInt
    (D M : Nat) (x y : RawNDArray Int64) : RawNDArray Int :=
  ⟨[D, M],
    x.data.flatMap fun xv =>
      y.data.map fun yv => xv.toInt * yv.toInt⟩

/-! ### Shape-checked public axis-swap wrapper -/

/-- Total dtype-preserving swap of the first two ndarray axes. -/
@[python_unfold]
def RawNDArrayValue.swapAxes01 : RawNDArrayValue → RawNDArrayValue
  | .int64 r => .int64 r.swapAxes01
  | .float64 r => .float64 r.swapAxes01
  | .uint64 r => .uint64 r.swapAxes01

/-- Shape-checked public axis swap: callers get an explicit `none` for
    rank-<2 inputs while the Python-facing raw primitive remains the
    default-free `RawNDArray.swapAxes01`. -/
@[python_unfold]
def RawNDArray.swapAxes01? (x : RawNDArray α) [Inhabited α] :
    Option (RawNDArray α) :=
  if 2 ≤ x.shape.length then some x.swapAxes01 else none

/-! ### Dtype-specialized axis-swap rank guards (Int64 / Float64)

These dtype-specialized helpers preserve older call sites that need an
`Option`-returning rank guard while still lowering through the single
dtype-polymorphic `RawNDArray.swapAxes01` primitive. -/

/-- Int64 specialization of `swapAxes01?` (default = `(0 : Int64)`).
    Extraction unfolds the rank guard around the single `np.swapaxes`
    raw unit — the Option wrapping / rank test is derived from this
    body, not hand-written in the template. -/
@[python_unfold]
def RawNDArray.swapAxes01Int64? (x : RawNDArray Int64) : Option (RawNDArray Int64) :=
  if 2 ≤ x.shape.length then some x.swapAxes01 else none

/-- Float64 specialization of `swapAxes01?` (default = `0.0`). -/
@[python_unfold]
def RawNDArray.swapAxes01Float64? (x : RawNDArray Float) : Option (RawNDArray Float) :=
  if 2 ≤ x.shape.length then some x.swapAxes01 else none

/-! ### Row-wise softmax (float)

Shift-by-max softmax. Degenerate rows (`Σe ≤ 0`, full underflow) return
the unnormalized exponentials — deterministic policy. The row body
composes the independently reviewed `maxFloatCells`, `subConstFloat`,
`expFloat`, `sumFloatCells`, and `divScalarFloat` boundaries. -/

/-- Reference row softmax (shifted by the row max; weakened value
    contract). -/
@[python_unfold]
def RawNDArray.softmaxRowFloat (r : RawNDArray Float) : RawNDArray Float :=
  let m := RawNDArray.maxFloatCells r
  let e := RawNDArray.expFloat (RawNDArray.subConstFloat r m)
  let s := RawNDArray.sumFloatCells e
  if 0 < s then RawNDArray.divScalarFloat e s else e

@[python_unfold]
def RawNDArray.softmaxRowsFloat (x : RawNDArray Float) : RawNDArray Float :=
  let maxes := RawNDArray.rowMaxsFloat x
  let shifted := RawNDArray.subByRowsFloat x maxes
  let exps := RawNDArray.expFloat shifted
  let sums := RawNDArray.rowSumsFloat exps
  let normalized := RawNDArray.divByPositiveRowsFloat exps sums
  RawNDArray.whereRowsGtConstFloat sums 0 normalized exps

/-! ### Int64 L1 norm + compositional L1 clip

`l1NormInt64` is the math-view L1 norm; `l1ClipInt64` is the
extractor-targeting composition over `absInt64` / `sumIntCells` /
`signInt64` / `mulElementwiseInt64` / `floorDivScalarIntInt64` /
`mulScalarIntInt64` from `Primitive.lean`. `l1ClipInt64Native` is the
same operation under the name used by native-view proofs. -/

/-- L1 norm of an `Int64`-cell array, via the math view. This is a
    proof-only quantity: rules consume `l1NormInt64_l1ClipInt64_le`
    after they have already invoked the `l1ClipInt64` runtime kernel.
    No `python_prim_inline` boundary is needed; the runtime path is
    expressed via `absInt64` / `sumIntCells` composition where
    runtime extraction is required. -/
def RawNDArray.l1NormInt64 (x : RawNDArray Int64) : Nat := x.intView.l1Norm

/-- Compositional L1 clip on a fixed-width int array, built from the
    one-op raw primitives in `Primitive.lean`. The extractor inlines
    the per-cell raw primitives directly. Equivalent to the math-view
    `intView.l1Clip` under the overflow guards (`B·C ≤ Int64.max`,
    `C ≤ Int64.maxValue.toInt.natAbs`); see `l1ClipInt64Native_intView_eq`. -/
@[python_unfold]
def RawNDArray.l1ClipInt64 (C : Nat) (x : RawNDArray Int64) : RawNDArray Int64 :=
  let absX := RawNDArray.absInt64 x
  let norm := RawNDArray.sumIntCells absX
  if norm ≤ (C : Int) then x
  else
    RawNDArray.mulElementwiseInt64
      (RawNDArray.signInt64 x)
      (RawNDArray.floorDivScalarIntInt64
        (RawNDArray.mulScalarIntInt64 (C : Int) absX)
        norm)

/-- Native-view name for the compositional `l1ClipInt64` operation.
    It is reducible so native-view structural theorems unfold to the
    same primitive composition. -/
@[reducible] def RawNDArray.l1ClipInt64Native (C : Nat) (x : RawNDArray Int64) :
    RawNDArray Int64 :=
  let absX := RawNDArray.absInt64 x
  let norm := RawNDArray.sumIntCells absX
  if norm ≤ (C : Int) then x
  else
    RawNDArray.mulElementwiseInt64
      (RawNDArray.signInt64 x)
      (RawNDArray.floorDivScalarIntInt64
        (RawNDArray.mulScalarIntInt64 (C : Int) absX)
        norm)

/-! ### Int64 L2 norm-square + compositional L2 clip

Token-for-token mirror of the L1 family above, with the L2 norm
(`squareInt64` / `sumIntCells`) and the ceiling integer square root
(`natIsqrt` + ceiling fixup) replacing L1's `absInt64` / `sumIntCells`. -/

/-- Squared L2 norm of an `Int64`-cell array, via the math view.
    Proof-only quantity, like `l1NormInt64`. No `python_prim_inline`
    boundary; the runtime path goes through `squareInt64` /
    `sumIntCells` composition. -/
def RawNDArray.l2NormSqInt64 (x : RawNDArray Int64) : Nat := x.intView.l2NormSq

/-- Compositional L2 clip on a fixed-width int array, mirror of
    `l1ClipInt64`. Built from `absInt64` / `squareInt64` /
    `sumIntCells` / `natIsqrt` / `mulScalarIntInt64` /
    `floorDivScalarIntInt64` / `signInt64` / `mulElementwiseInt64`.
    Equivalent to the math-view `intView.l2Clip` under the overflow
    guards (`B² ≤ Int64.max`, `B·C ≤ Int64.max`,
    `C ≤ Int64.maxValue.toInt.natAbs`); see `l2ClipInt64Native_intView_eq`. -/
@[python_unfold]
def RawNDArray.l2ClipInt64 (C : Nat) (x : RawNDArray Int64) : RawNDArray Int64 :=
  let absX := RawNDArray.absInt64 x
  let sqSum := RawNDArray.sumIntCells (RawNDArray.squareInt64 x)
  if sqSum ≤ ((C : Int) * (C : Int)) then x
  else
    let sqSumNat := sqSum.toNat
    let nFloor := ScalarPrim.natIsqrt sqSumNat
    let n : Nat := if nFloor * nFloor < sqSumNat then nFloor + 1 else nFloor
    RawNDArray.mulElementwiseInt64
      (RawNDArray.signInt64 x)
      (RawNDArray.floorDivScalarIntInt64
        (RawNDArray.mulScalarIntInt64 (C : Int) absX)
        (n : Int))

/-- Native-view name for `l2ClipInt64`. It is reducible so structural
    theorems unfold to the same primitive composition. -/
@[reducible] def RawNDArray.l2ClipInt64Native (C : Nat) (x : RawNDArray Int64) :
    RawNDArray Int64 :=
  let absX := RawNDArray.absInt64 x
  let sqSum := RawNDArray.sumIntCells (RawNDArray.squareInt64 x)
  if sqSum ≤ ((C : Int) * (C : Int)) then x
  else
    let sqSumNat := sqSum.toNat
    let nFloor := ScalarPrim.natIsqrt sqSumNat
    let n : Nat := if nFloor * nFloor < sqSumNat then nFloor + 1 else nFloor
    RawNDArray.mulElementwiseInt64
      (RawNDArray.signInt64 x)
      (RawNDArray.floorDivScalarIntInt64
        (RawNDArray.mulScalarIntInt64 (C : Int) absX)
        (n : Int))

/-! ### Math-spec column-wise sum (`sumList`) -/

def RawNDArray.sumList (xs : List (RawNDArray Int)) (shape : List Nat) : RawNDArray Int :=
  ⟨shape, xs.foldl (fun acc x =>
    acc.zipWith (· + ·) x.data) (List.replicate shape.natProd 0)⟩


end PrivJail
