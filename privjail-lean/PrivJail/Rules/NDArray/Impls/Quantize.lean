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
import PrivJail.Raw.Numpy
import PrivJail.RuleHelpers.NDArray.Impls
import PrivJail.RuleHelpers.Quantize.Impls
import PrivJail.Rules.NDArray.Impls.ValueOps

namespace PrivJail

/-! Executable quantization implementations and guards for private NDArrays. -/

/-! ### NDArray quantize: float64 cells → int64 lattice `2^-k·ℤ`

Internal plumbing, not a public API. The clip magnitude `B`
comes from the input's declared float `linf` fact, the record cap `N`
from `maxRecords`, and the scale
`k = quantizeAutoK B N` is chosen inside the rule and returned
through the `.pair … (.pub ℕ)` output (the `colByName`
internal-boundary pattern — the scale never reaches the public
surface). The params gate also requires the explicit float finiteness
claim: non-finite repair must happen through a visible operation, not
inside a pure-looking aggregate.

The raw quantize chain assumes the finite claim carried by the input
domain and does not perform hidden NaN/inf repair or float-side clipping.
The verified output fact is the proven int64 `linf` bound
`max |qlo| |qhi|` from the final clamp; never from float reasoning.
Guard failure is deterministic on public metadata only; remediation:
reduce the declared clip bound or `maxRecords`, or use a scaled-integer
ingress path. -/

@[python_fields "B" "n" "D" "l1" "l2", python_internal_struct]
structure QuantizeNDArrayParams where
  B : Float
  n : ℕ
  /-- Public per-record width (the fixed dim of a rank-2
      `[.record, .fixed D]` pshape) — feeds the native norm budgets. -/
  D : ℕ
  l1 : Option Float
  l2 : Option Float

@[python_helper]
def quantizeNDArrayParams? (v : PrivNDArray) : Option QuantizeNDArrayParams :=
  -- Rank-2 record-major only (the DP-SGD layout): the public width `D`
  -- enters the declared-norm auto-`k` budgets. The clip
  -- magnitude is the declared `linf` — which the norm-declaration
  -- rules (`l1_clip`/`l2_clip`, i.e. `clip_norm`) fill with `B = C`
  -- when the user has not supplied a tighter clamp: `‖x‖ ≤ C` implies
  -- every cell `|xᵢ| ≤ C`, so the declaration's necessary per-cell
  -- consequence becomes the quantize clamp. A user-supplied tighter
  -- `clip(lo, hi)` beforehand is kept (better auto-`k`), never
  -- required.
  -- Query through float-record capabilities rather than direct
  -- `.float64` constructor matching.
  match v.pshape with
  | [.record, .fixed D] =>
      match v.domain.floatRecordLinfBound? with
      | some B =>
          if v.domain.floatRecordsFinite then
            match v.maxRecords with
            | some n => some ⟨B, n, D,
                v.domain.floatRecordL1Bound?,
                v.domain.floatRecordL2Bound?⟩
            | none => none
          else none
      | none => none
  | _ => none

/-- Value-level quantize helper. Extraction sees the raw numpy array payload,
    runs the derived primitive chain, and erases the `.int64` constructor. -/
@[python_unfold]
def RawNDArrayValue.quantizeChainInt64
    (lo hi : Float) (k : ℕ) (v : RawNDArrayValue) : RawNDArrayValue :=
  .int64 (RawNDArray.clipInt64Cells
     (quantizeBound k lo) (quantizeBound k hi)
     (RawNDArray.mulScalarFloatToInt64 v.toFloat64
       (ScalarPrim.natToFloat (2 ^ k))))

/-- Materialized success output (array component). -/
@[python_helper]
def quantizedDeclaredNormBound (D cellBound : ℕ) : Option Float → Option ℕ
  | some _ => some (D * cellBound)
  | none => none

@[reducible, python_helper] def quantizeNDArrayOutput (v : PrivNDArray) (lo hi : Float)
    (k D : ℕ) (l1? l2? : Option Float) : PrivNDArray :=
  let cellBound := max (quantizeBound k lo).toInt.natAbs
    (quantizeBound k hi).toInt.natAbs
  { storage := .plain (v.value.quantizeChainInt64 lo hi k)
    pshape := v.pshape
    align := v.align
    bound := v.bound
    domain := .int64 (some cellBound)
      (quantizedDeclaredNormBound D cellBound l1?)
      (quantizedDeclaredNormBound D cellBound l2?)
    maxRecords := v.maxRecords }

@[python_unfold]
def quantizeNDArrayResult (v : PrivNDArray) :
    Result PrivJailError (PrivNDArray × ℕ) :=
  match quantizeNDArrayParams? v with
  | none => .error .domainUnbounded
  | some p =>
      -- Bind `quantizeAutoK p.B p.n p.D p.l1 p.l2` once so the
      -- extracted Python computes it a single time rather than
      -- inlining the same public-metadata helper repeatedly.
      let k := quantizeAutoK p.B p.n p.D p.l1 p.l2
      if QuantizeFloatGuard (ScalarPrim.floatNeg p.B) p.B k ∧
        QuantizeCastGuard (ScalarPrim.floatNeg p.B) p.B k then
        .ok (quantizeNDArrayOutput v (ScalarPrim.floatNeg p.B) p.B
               k p.D p.l1 p.l2,
             k)
      else .error .valueError

@[reducible] def quantizeFloat64NDArrayImpl :
    RuleImpl [.privNDArray] (.pair .privNDArray (.pub ℕ)) :=
  fun env c => (quantizeNDArrayResult (env.lookup .here), c)

/-- Public-k variant of the internal float64→int64 lattice quantize rule.

    This is used by the Python-demo priv@priv matmul composition: the wrapper
    chooses a public scale small enough for the later lattice matmul exactness
    guard, while the quantize body and metadata proof stay identical to
    `quantizeFloat64NDArrayRule`. -/
@[python_unfold]
def quantizeNDArrayWithKResult (v : PrivNDArray) (k : ℕ) :
    Result PrivJailError (PrivNDArray × ℕ) :=
  match quantizeNDArrayParams? v with
  | none => .error .domainUnbounded
  | some p =>
      if QuantizeFloatGuard (ScalarPrim.floatNeg p.B) p.B k ∧
        QuantizeCastGuard (ScalarPrim.floatNeg p.B) p.B k then
        .ok (quantizeNDArrayOutput v (ScalarPrim.floatNeg p.B) p.B
               k p.D p.l1 p.l2,
             k)
      else .error .valueError

@[reducible] def quantizeFloat64WithKNDArrayImpl :
    RuleImpl [.privNDArray, .pub ℕ] (.pair .privNDArray (.pub ℕ)) :=
  fun env c =>
    (quantizeNDArrayWithKResult (env.lookup .here)
      (env.lookup (.there .here)), c)

/-- `ceil(|C| * 2^k)` as a public Nat helper. Unlike `quantizeBound`, this
    is a magnitude bound rather than the rounded endpoint image. -/
@[python_helper]
def ceilScaledMagNat (k : ℕ) (C : Float) : ℕ :=
  (ScalarPrim.floatToInt64 (ScalarPrim.floatCeil
    (ScalarPrim.floatAbs C * ScalarPrim.natToFloat (2 ^ k)))).toInt.toNat

/-- Pure Nat ceiling square-root. -/
@[python_helper]
def natCeilSqrt (D : ℕ) : ℕ :=
  let r := ScalarPrim.natIsqrt D
  if r * r = D then r else r + 1

/-- Public truncation slack for the L2 norm of a length-`D` row after
    componentwise scale-to-int64 quantization. Truncation has per-cell
    error `< 1` lattice unit, so we use `ceilSqrt(D)` as the row-L2 slack. -/
@[python_helper]
def quantizeL2TruncSlack (D : ℕ) : ℕ :=
  natCeilSqrt D

/-- Public truncation slack for the L1 norm of a length-`D` row after
    componentwise scale-to-int64 quantization: at most `D` lattice units. -/
@[python_helper]
def quantizeL1TruncSlack (D : ℕ) : ℕ :=
  D

@[python_helper]
def quantizeL1ClipRadius (k D : ℕ) (C : Float) : ℕ :=
  ceilScaledMagNat k C + quantizeL1TruncSlack D

/-- Int64 row-L2 radius for the quantized lattice image of a float row with
    declared L2 bound `C` and public width `D`.

    The runtime float aggregate hourglass uses this public helper between
    `quantizeFloat64NDArrayRule` and `sumRowsL2NDArrayRule`: quantize first, then
    explicitly establish the int64 L2 row bound by the existing verified
    int64 `l2_clip` rule before summing. -/
@[python_helper]
def quantizeL2ClipRadius (k D : ℕ) (C : Float) : ℕ :=
  ceilScaledMagNat k C + quantizeL2TruncSlack D

@[reducible] def quantizeL1ClipRadiusNDArrayImpl :
    RuleImpl [.pub ℕ, .pub ℕ, .pub Float] (.pub ℕ) :=
  fun env c =>
    (.ok (quantizeL1ClipRadius (env.lookup .here)
      (env.lookup (.there .here))
      (env.lookup (.there (.there .here)))), c)

@[reducible] def quantizeL2ClipRadiusNDArrayImpl :
    RuleImpl [.pub ℕ, .pub ℕ, .pub Float] (.pub ℕ) :=
  fun env c =>
    (.ok (quantizeL2ClipRadius (env.lookup .here)
      (env.lookup (.there .here))
      (env.lookup (.there (.there .here)))), c)

@[python_helper]
def matMulLatticeQuantizeKOption
    (Bx : Float) (nx Dx : ℕ) (l1x l2x : Option Float)
    (By : Float) (ny Dy : ℕ) (l1y l2y : Option Float)
    (Cx Cy : Float) : Option ℕ :=
  let kx := quantizeAutoK Bx nx Dx l1x l2x
  let ky := quantizeAutoK By ny Dy l1y l2y
  let k0 := min (min kx ky) 26
  let candidates := ((List.range (k0 + 1)).map (fun i => k0 - i)).filter (fun k =>
    (min nx ny) * (quantizeL2ClipRadius k Dx Cx *
      quantizeL2ClipRadius k Dy Cy) ≤ exactBinary64IntBound)
  candidates.head?

@[python_helper]
def quantizeRangeGuardOk (lo hi : Float) (k : ℕ) : Bool :=
  if QuantizeFloatGuard lo hi k ∧ QuantizeCastGuard lo hi k then
    true
  else
    false

@[python_helper]
def int64NatGuardOk (n : ℕ) : Bool :=
  if n ≤ Int64.maxValue.toInt.natAbs then true else false

@[python_helper]
def exactBinary64NatGuardOk (n : ℕ) : Bool :=
  if n ≤ exactBinary64IntBound then true else false

@[python_helper]
def l1ClipLatticeQuantizeKCandidateOk
    (B C : Float) (D k : ℕ) : Bool :=
  let cellBound := max (quantizeBound k (ScalarPrim.floatNeg B)).toInt.natAbs
    (quantizeBound k B).toInt.natAbs
  let radius := quantizeL1ClipRadius k D C
  quantizeRangeGuardOk (ScalarPrim.floatNeg B) B k &&
    int64NatGuardOk radius &&
    int64NatGuardOk (D * cellBound) &&
    int64NatGuardOk (cellBound * radius)

@[python_helper]
def l2ClipLatticeQuantizeKCandidateOk
    (B C : Float) (D k : ℕ) : Bool :=
  let cellBound := max (quantizeBound k (ScalarPrim.floatNeg B)).toInt.natAbs
    (quantizeBound k B).toInt.natAbs
  let radius := quantizeL2ClipRadius k D C
  quantizeRangeGuardOk (ScalarPrim.floatNeg B) B k &&
    int64NatGuardOk radius &&
    int64NatGuardOk (radius * radius) &&
    int64NatGuardOk (D * cellBound * cellBound) &&
    int64NatGuardOk (cellBound * radius)

@[python_helper]
def l1ClipLatticeQuantizeKOption (v : PrivNDArray) (C : Float) : Option ℕ :=
  match quantizeNDArrayParams? v with
  | none => none
  | some p =>
      let k0 := min (quantizeAutoK p.B p.n p.D p.l1 p.l2) descaleScaleMax
      let candidates := ((List.range (k0 + 1)).map (fun i => k0 - i)).filter (fun k =>
        l1ClipLatticeQuantizeKCandidateOk p.B C p.D k)
      candidates.head?

@[python_helper]
def l2ClipLatticeQuantizeKOption (v : PrivNDArray) (C : Float) : Option ℕ :=
  match quantizeNDArrayParams? v with
  | none => none
  | some p =>
      let k0 := min (quantizeAutoK p.B p.n p.D p.l1 p.l2) descaleScaleMax
      let candidates := ((List.range (k0 + 1)).map (fun i => k0 - i)).filter (fun k =>
        l2ClipLatticeQuantizeKCandidateOk p.B C p.D k)
      candidates.head?

@[python_helper]
def normalizeLatticeQuantizeKCandidateOk
    (B : Float) (D k : ℕ) : Bool :=
  let cellBound := max (quantizeBound k (ScalarPrim.floatNeg B)).toInt.natAbs
    (quantizeBound k B).toInt.natAbs
  let radius := 2 ^ k
  quantizeRangeGuardOk (ScalarPrim.floatNeg B) B k &&
    int64NatGuardOk (D * cellBound * cellBound) &&
    int64NatGuardOk (cellBound * radius) &&
    int64NatGuardOk (radius * radius) &&
    int64NatGuardOk (D * radius * radius) &&
    int64NatGuardOk radius

@[python_helper]
def normalizeLatticeQuantizeKOption (v : PrivNDArray) : Option ℕ :=
  match quantizeNDArrayParams? v with
  | none => none
  | some p =>
      let k0 := min (quantizeAutoK p.B p.n p.D p.l1 p.l2) descaleScaleMax
      let candidates := ((List.range (k0 + 1)).map (fun i => k0 - i)).filter (fun k =>
        normalizeLatticeQuantizeKCandidateOk p.B p.D k)
      candidates.head?

@[python_unfold]
def normalizeLatticeQuantizeKResult (v : PrivNDArray) :
    Result PrivJailError ℕ :=
  match normalizeLatticeQuantizeKOption v with
  | some k => .ok k
  | none => .error .domainUnbounded

@[reducible] def normalizeL2Float64LatticeQuantizeKNDArrayImpl :
    RuleImpl [.privNDArray] (.pub ℕ) :=
  fun env c => (normalizeLatticeQuantizeKResult (env.lookup .here), c)

/-- Candidate guard for L1 normalization through the int64 lattice.

    The integer budgets cover the quantized row sum and the exact-L1 scale
    numerator; that scale directly establishes the output norm bound. -/
@[python_helper]
def normalizeL1LatticeQuantizeKCandidateOk
    (B : Float) (D k : ℕ) : Bool :=
  let cellBound := max (quantizeBound k (ScalarPrim.floatNeg B)).toInt.natAbs
    (quantizeBound k B).toInt.natAbs
  let radius := 2 ^ k
  quantizeRangeGuardOk (ScalarPrim.floatNeg B) B k &&
    int64NatGuardOk (D * cellBound) &&
    int64NatGuardOk (cellBound * radius) &&
    int64NatGuardOk radius

@[python_helper]
def normalizeL1LatticeQuantizeKOption (v : PrivNDArray) : Option ℕ :=
  match quantizeNDArrayParams? v with
  | none => none
  | some p =>
      let k0 := min (quantizeAutoK p.B p.n p.D p.l1 p.l2) descaleScaleMax
      let candidates := ((List.range (k0 + 1)).map (fun i => k0 - i)).filter (fun k =>
        normalizeL1LatticeQuantizeKCandidateOk p.B p.D k)
      candidates.head?

@[python_unfold]
def normalizeL1LatticeQuantizeKResult (v : PrivNDArray) :
    Result PrivJailError ℕ :=
  match normalizeL1LatticeQuantizeKOption v with
  | some k => .ok k
  | none => .error .domainUnbounded

@[reducible] def normalizeL1Float64LatticeQuantizeKNDArrayImpl :
    RuleImpl [.privNDArray] (.pub ℕ) :=
  fun env c => (normalizeL1LatticeQuantizeKResult (env.lookup .here), c)

@[python_helper]
def clipLatticeQuantizeKCandidateOk
    (B lo hi : Float) (k : ℕ) : Bool :=
  let qlo := quantizeBound k lo
  let qhi := quantizeBound k hi
  quantizeRangeGuardOk (ScalarPrim.floatNeg B) B k &&
    quantizeRangeGuardOk lo hi k &&
    exactBinary64NatGuardOk (max qlo.toInt.natAbs qhi.toInt.natAbs)

@[python_helper]
def clipLatticeQuantizeKOption (v : PrivNDArray) (lo hi : Float) : Option ℕ :=
  match quantizeNDArrayParams? v with
  | none => none
  | some p =>
      let k0 := min (quantizeAutoK p.B p.n p.D p.l1 p.l2) descaleScaleMax
      let candidates := ((List.range (k0 + 1)).map (fun i => k0 - i)).filter (fun k =>
        clipLatticeQuantizeKCandidateOk p.B lo hi k)
      candidates.head?

@[python_unfold]
def clipLatticeQuantizeKResult (v : PrivNDArray) (lo hi : Float) :
    Result PrivJailError ℕ :=
  if ClipFloatNDGuard lo hi then
    match clipLatticeQuantizeKOption v lo hi with
    | some k => .ok k
    | none => .error .domainUnbounded
  else
    .error .valueError

@[reducible] def clipFloat64LatticeQuantizeKNDArrayImpl :
    RuleImpl [.privNDArray, .pub Float, .pub Float] (.pub ℕ) :=
  fun env c =>
    (clipLatticeQuantizeKResult (env.lookup .here)
      (env.lookup (.there .here))
      (env.lookup (.there (.there .here))), c)

@[reducible] def quantizePublicFloat64BoundNDArrayImpl :
    RuleImpl [.pub ℕ, .pub Float] (.pub Int64) :=
  fun env c => (.ok (quantizeBound (env.lookup .here)
    (env.lookup (.there .here))), c)

@[reducible] def publicNatToIntNDArrayImpl :
    RuleImpl [.pub ℕ] (.pub Int) :=
  fun env c => (.ok ((env.lookup .here : ℕ) : Int), c)

@[reducible] def pow2PublicNatToIntNDArrayImpl :
    RuleImpl [.pub ℕ] (.pub Int) :=
  fun env c => (.ok (((2 : Nat) ^ (env.lookup .here : ℕ) : Nat) : Int), c)


end PrivJail
