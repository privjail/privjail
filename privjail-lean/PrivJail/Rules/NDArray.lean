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
import PrivJail.Rules.NDArray.Proofs
import PrivJail.Raw.Numpy.Primitive

namespace PrivJail

open scoped Program.Builder.ProgramDo

/-! Verified private-NDArray rule registry.

Executable definitions live in `Rules/NDArray/Impls.lean`; soundness
witnesses live in `Rules/NDArray/Proofs.lean`. This file contains only
public `Rule` bundles and the minimal `Program` compositions needed to
construct composed rules. -/

/-! Rules for dynamic-shape ndarrays (`CoreTy.privNDArray`).
    These operate on `PrivNDArray` backed by flat-buffer
    `RawNDArray κ.denote`, indexed by `κ : NDArrayDType`. -/

/-! ### Identity

Small integration rule for the PrivJail generated-method path. It is a
verified `Program.var` wrapper, so the extractor can exercise
private-value-returning `@privjail` method generation and post-rule hooks
without introducing any raw pandas/numpy primitive decisions. -/

def identityNDArrayProgram : Program [.privNDArray] .privNDArray :=
  .var .here

def identityNDArrayRule : Rule [.privNDArray] .privNDArray :=
  identityNDArrayProgram.toRule

def mapInt64NDArrayRule (proj : Int64 → Int64) :
    Rule [.privNDArray] .privNDArray where
  impl := mapInt64NDArrayImpl proj
  sound := ⟨mapInt64NDArrayRuleSound proj⟩

def latticeProvenanceFloat64NDArrayRule :
    Rule [.privNDArray]
      (.pair (.pub Bool) (.pub NDArrayFloat64LatticeProvenance)) where
  impl := latticeProvenanceFloat64NDArrayImpl
  sound := ⟨latticeProvenanceFloat64NDArrayRuleSound⟩

def latticeWitnessFloat64NDArrayRule :
    Rule [.privNDArray] .privNDArray where
  impl := latticeWitnessFloat64NDArrayImpl
  sound := ⟨latticeWitnessFloat64NDArrayRuleSound⟩

def latticeScaleKFloat64NDArrayRule :
    Rule [.privNDArray] (.pub Int) where
  impl := latticeScaleKFloat64NDArrayImpl
  sound := ⟨latticeScaleKFloat64NDArrayRuleSound⟩

def materializeFloat64NDArrayRule :
    Rule [.privNDArray] .privNDArray where
  impl := materializeFloat64NDArrayImpl
  sound := ⟨materializeFloat64NDArrayRuleSound⟩

def quantizeFloat64NDArrayRule :
    Rule [.privNDArray] (.pair .privNDArray (.pub ℕ)) where
  impl := quantizeFloat64NDArrayImpl
  sound := ⟨quantizeFloat64NDArrayRuleSound⟩

def quantizeFloat64WithKNDArrayRule :
    Rule [.privNDArray, .pub ℕ] (.pair .privNDArray (.pub ℕ)) where
  impl := quantizeFloat64WithKNDArrayImpl
  sound := ⟨quantizeFloat64WithKNDArrayRuleSound⟩

def quantizeL1ClipRadiusNDArrayRule :
    Rule [.pub ℕ, .pub ℕ, .pub Float] (.pub ℕ) where
  impl := quantizeL1ClipRadiusNDArrayImpl
  sound := ⟨quantizeL1ClipRadiusNDArrayRuleSound⟩

def quantizeL2ClipRadiusNDArrayRule :
    Rule [.pub ℕ, .pub ℕ, .pub Float] (.pub ℕ) where
  impl := quantizeL2ClipRadiusNDArrayImpl
  sound := ⟨quantizeL2ClipRadiusNDArrayRuleSound⟩

def normalizeL2Float64LatticeQuantizeKNDArrayRule :
    Rule [.privNDArray] (.pub ℕ) where
  impl := normalizeL2Float64LatticeQuantizeKNDArrayImpl
  sound := ⟨normalizeL2Float64LatticeQuantizeKNDArrayRuleSound⟩

def normalizeL1Float64LatticeQuantizeKNDArrayRule :
    Rule [.privNDArray] (.pub ℕ) where
  impl := normalizeL1Float64LatticeQuantizeKNDArrayImpl
  sound := ⟨normalizeL1Float64LatticeQuantizeKNDArrayRuleSound⟩

def clipFloat64LatticeQuantizeKNDArrayRule :
    Rule [.privNDArray, .pub Float, .pub Float] (.pub ℕ) where
  impl := clipFloat64LatticeQuantizeKNDArrayImpl
  sound := ⟨clipFloat64LatticeQuantizeKNDArrayRuleSound⟩

def quantizePublicFloat64BoundNDArrayRule : Rule [.pub ℕ, .pub Float] (.pub Int64) where
  impl := quantizePublicFloat64BoundNDArrayImpl
  sound := ⟨quantizePublicFloat64BoundNDArrayRuleSound⟩

def publicNatToIntNDArrayRule : Rule [.pub ℕ] (.pub Int) where
  impl := publicNatToIntNDArrayImpl
  sound := ⟨publicNatToIntNDArrayRuleSound⟩

def pow2PublicNatToIntNDArrayRule : Rule [.pub ℕ] (.pub Int) where
  impl := pow2PublicNatToIntNDArrayImpl
  sound := ⟨pow2PublicNatToIntNDArrayRuleSound⟩

def clipFloat64NDArrayRule :
    Rule [.privNDArray, .pub Float, .pub Float] .privNDArray where
  impl := clipFloat64NDArrayImpl
  sound := ⟨clipFloat64NDArrayRuleSound⟩

def clipInt64NDArrayRule :
    Rule [.privNDArray, .pub Int64, .pub Int64] .privNDArray where
  impl := clipInt64NDArrayImpl
  sound := ⟨clipInt64NDArrayRuleSound⟩

def clipValueInt64NDArrayRule :
    Rule [.privNDArray, .pub Int64, .pub Int64] .privNDArray where
  impl := clipValueInt64NDArrayImpl
  sound := ⟨clipValueInt64NDArrayRuleSound⟩

def mulConstFloat64NDArrayRule :
    Rule [.privNDArray, .pub Float] .privNDArray where
  impl := mulConstFloat64NDArrayImpl
  sound := ⟨mulConstFloat64NDArrayRuleSound⟩

def sanitizeFloat64NDArrayRule :
    Rule [.privNDArray, .pub Float] .privNDArray where
  impl := sanitizeFloat64NDArrayImpl
  sound := ⟨sanitizeFloat64NDArrayRuleSound⟩

def addConstFloat64NDArrayRule :
    Rule [.privNDArray, .pub Float] .privNDArray where
  impl := addConstFloat64NDArrayImpl
  sound := ⟨addConstFloat64NDArrayRuleSound⟩

def divConstFloat64NDArrayRule :
    Rule [.privNDArray, .pub Float] .privNDArray where
  impl := divConstFloat64NDArrayImpl
  sound := ⟨divConstFloat64NDArrayRuleSound⟩

/-- DP-SGD backward: `delta2 - y_onehot` (where `y_onehot` is the
    gather output from `pnp.eye(K)[labels]`). -/
def subFloat64NDArrayRule : Rule [.privNDArray, .privNDArray] .privNDArray where
  impl := subFloat64NDArrayImpl
  sound := ⟨subFloat64NDArrayRuleSound⟩

/-- DP-SGD backward: `delta1 * (z1 > 0)` (mask gating). -/
def mulFloat64NDArrayRule : Rule [.privNDArray, .privNDArray] .privNDArray where
  impl := mulFloat64NDArrayImpl
  sound := ⟨mulFloat64NDArrayRuleSound⟩

def broadcastMulRank3Float64NDArrayRule :
    Rule [.privNDArray, .privNDArray] .privNDArray where
  impl := broadcastMulRank3Float64NDArrayImpl
  sound := ⟨broadcastMulRank3Float64NDArrayRuleSound⟩

def concatAxis1Float64NDArrayRule :
    Rule [.privNDArray, .privNDArray] .privNDArray where
  impl := concatAxis1Float64NDArrayImpl
  sound := ⟨concatAxis1Float64NDArrayRuleSound⟩

def clipL1RowsInt64NDArrayRule :
    Rule [.privNDArray, .pub ℤ] .privNDArray where
  impl := clipL1RowsInt64NDArrayImpl
  sound := ⟨clipL1RowsInt64NDArrayRuleSound⟩

def scaleL1RowsInt64NDArrayRule :
    Rule [.privNDArray, .pub ℤ] .privNDArray where
  impl := scaleL1RowsInt64NDArrayImpl
  sound := ⟨scaleL1RowsInt64NDArrayRuleSound⟩

def clipL2RowsInt64NDArrayRule :
    Rule [.privNDArray, .pub ℤ] .privNDArray where
  impl := clipL2RowsInt64NDArrayImpl
  sound := ⟨clipL2RowsInt64NDArrayRuleSound⟩

def normalizeL2RowsInt64NDArrayRule :
    Rule [.privNDArray, .pub ℤ] .privNDArray where
  impl := normalizeL2RowsInt64NDArrayImpl
  sound := ⟨normalizeL2RowsInt64NDArrayRuleSound⟩

def normalizeL2Int64LatticeScaleKNDArrayRule :
    Rule [.privNDArray] (.pub ℕ) where
  impl := normalizeL2Int64LatticeScaleKNDArrayImpl
  sound := ⟨normalizeL2Int64LatticeScaleKNDArrayRuleSound⟩

def normalizeL1Int64LatticeScaleKNDArrayRule :
    Rule [.privNDArray] (.pub ℕ) where
  impl := normalizeL1Int64LatticeScaleKNDArrayImpl
  sound := ⟨normalizeL1Int64LatticeScaleKNDArrayRuleSound⟩

def sumRowsL1NDArrayRule :
    Rule [.privNDArray] .privAggNDArray where
  impl := sumRowsL1NDArrayImpl
  sound := ⟨sumRowsL1NDArrayRuleSound⟩

def sumRowsL2NDArrayRule :
    Rule [.privNDArray] .privAggNDArray where
  impl := sumRowsL2NDArrayImpl
  sound := ⟨sumRowsL2NDArrayRuleSound⟩

def transposeNDArrayRule :
    Rule [.privNDArray] .privNDArray where
  impl := transposeNDArrayImpl
  sound := ⟨transposeNDArrayRuleSound⟩

def matMulFloat64NDArrayRule :
    Rule [.privNDArray, .pub (RawNDArray Float)] .privNDArray where
  impl := matMulFloat64NDArrayImpl
  sound := ⟨matMulFloat64NDArrayRuleSound⟩

def maxRowsKeepdimsFloat64NDArrayRule :
    Rule [.privNDArray] .privNDArray where
  impl := maxRowsKeepdimsFloat64NDArrayImpl
  sound := ⟨maxRowsKeepdimsFloat64NDArrayRuleSound⟩

def sumRowsKeepdimsFloat64NDArrayRule :
    Rule [.privNDArray] .privNDArray where
  impl := sumRowsKeepdimsFloat64NDArrayImpl
  sound := ⟨sumRowsKeepdimsFloat64NDArrayRuleSound⟩

def subByRowsKeepdimsFloat64NDArrayRule :
    Rule [.privNDArray, .privNDArray] .privNDArray where
  impl := subByRowsKeepdimsFloat64NDArrayImpl
  sound := ⟨subByRowsKeepdimsFloat64NDArrayRuleSound⟩

def divByRowsKeepdimsFloat64NDArrayRule :
    Rule [.privNDArray, .privNDArray] .privNDArray where
  impl := divByRowsKeepdimsFloat64NDArrayImpl
  sound := ⟨divByRowsKeepdimsFloat64NDArrayRuleSound⟩

def normalizeL2Float64NDArrayRule :
    Rule [.privNDArray] .privNDArray where
  impl := normalizeL2Float64NDArrayImpl
  sound := ⟨normalizeL2Float64NDArrayRuleSound⟩

def maxConstFloat64NDArrayRule :
    Rule [.privNDArray, .pub Float] .privNDArray where
  impl := maxConstFloat64NDArrayImpl
  sound := ⟨maxConstFloat64NDArrayRuleSound⟩

def gtConstFloat64NDArrayRule :
    Rule [.privNDArray, .pub Float] .privNDArray where
  impl := gtConstFloat64NDArrayImpl
  sound := ⟨gtConstFloat64NDArrayRuleSound⟩

def expFloat64NDArrayRule :
    Rule [.privNDArray] .privNDArray where
  impl := expFloat64NDArrayImpl
  sound := ⟨expFloat64NDArrayRuleSound⟩

def softmaxFloat64NDArrayRule :
    Rule [.privNDArray] .privNDArray where
  impl := softmaxFloat64NDArrayImpl
  sound := ⟨softmaxFloat64NDArrayRuleSound⟩

def shape2DFixedRecordNDArrayRule :
    Rule [.privNDArray] (.pair (.pub Nat) .privNat) where
  impl := shape2DFixedRecordNDArrayImpl
  sound := ⟨shape2DFixedRecordNDArrayRuleSound⟩

def ndArrayBoundRule :
    Rule [.privNDArray] (.pub Nat) where
  impl := ndArrayBoundImpl
  sound := ⟨ndArrayBoundRuleSound⟩

def ndArrayPShapeRule :
    Rule [.privNDArray] (.pub PrivShape) where
  impl := ndArrayPShapeImpl
  sound := ⟨ndArrayPShapeRuleSound⟩

def ndArrayAlignRule :
    Rule [.privNDArray] (.pub AlignTag) where
  impl := ndArrayAlignImpl
  sound := ⟨ndArrayAlignRuleSound⟩

def ndArrayDomainRule :
    Rule [.privNDArray] (.pub NDArrayDomain) where
  impl := ndArrayDomainImpl
  sound := ⟨ndArrayDomainRuleSound⟩

def ndArrayMaxRecordsRule :
    Rule [.privNDArray] (.pub (Option Nat)) where
  impl := ndArrayMaxRecordsImpl
  sound := ⟨ndArrayMaxRecordsRuleSound⟩

def ndArrayPublicShapeRule :
    Rule [.privNDArray] (.pub (List (Option Int))) where
  impl := ndArrayPublicShapeImpl
  sound := ⟨ndArrayPublicShapeRuleSound⟩

def ndArrayRecordAxisSizeRule :
    Rule [.privNDArray] .privDimInt where
  impl := ndArrayRecordAxisSizeImpl
  sound := ⟨ndArrayRecordAxisSizeRuleSound⟩

def reshapeNDArrayRule :
    Rule [.privNDArray, .privDimInt, .list (.pub ℤ)] .privNDArray where
  impl := reshapeNDArrayImpl
  sound := ⟨reshapeNDArrayRuleSound⟩

def castInt64ToFloat64NDArrayRule :
    Rule [.privNDArray] .privNDArray where
  impl := castInt64ToFloat64NDArrayImpl
  sound := ⟨castInt64ToFloat64NDArrayRuleSound⟩

def castInt64ToUInt64NDArrayRule :
    Rule [.privNDArray] .privNDArray where
  impl := castInt64ToUInt64NDArrayImpl
  sound := ⟨castInt64ToUInt64NDArrayRuleSound⟩

def histogramDDInt64NDArrayRule :
    Rule [.privNDArray, .pub (List (List Int))] .privAggNDArray where
  impl := histogramDDInt64NDArrayImpl
  sound := ⟨histogramDDInt64NDArrayRuleSound⟩

def matMulInt64LatticeNDArrayRule :
    Rule [.privNDArray, .privNDArray] .privAggNDArray where
  impl := matMulInt64LatticeNDArrayImpl
  sound := ⟨matMulInt64LatticeNDArrayRuleSound⟩

def descaleInt64ToFloat64NDArrayRule :
    Rule [.privNDArray, .pub Int] .privNDArray where
  impl := descaleInt64ToFloat64NDArrayImpl
  sound := ⟨descaleInt64ToFloat64NDArrayRuleSound⟩

/-! ### Public int64 normalize via the integer-lattice waist

For integer ingress data such as MNIST pixels, normalization should
stay in the integer lattice instead of first producing an unproven
float64 declaration. The public scale `k` is chosen from proven int64
metadata, rows are normalized to radius `2^k`, and the result is
descaled to a lattice-backed float64 array. -/
def normalizeL2Int64LatticeNDArrayProgram :
    Program [.privNDArray] .privNDArray :=
  program% (input := arg 0) do
    let k ← call normalizeL2Int64LatticeScaleKNDArrayRule with [input]
    let radius ← call pow2PublicNatToIntNDArrayRule with [k]
    let scale ← call publicNatToIntNDArrayRule with [k]
    let normalized ← call normalizeL2RowsInt64NDArrayRule with [input, radius]
    return call descaleInt64ToFloat64NDArrayRule with [normalized, scale]

def normalizeL2Int64LatticeNDArrayRule :
    Rule [.privNDArray] .privNDArray :=
  normalizeL2Int64LatticeNDArrayProgram.toRule

/-- L1 normalization uses exact row L1 sums as scale divisors, so the scale
    stage itself establishes the requested radius without a second clip. -/
def normalizeL1Int64LatticeNDArrayProgram :
    Program [.privNDArray] .privNDArray :=
  program% (input := arg 0) do
    let k ← call normalizeL1Int64LatticeScaleKNDArrayRule with [input]
    let radius ← call pow2PublicNatToIntNDArrayRule with [k]
    let scale ← call publicNatToIntNDArrayRule with [k]
    let normalized ← call scaleL1RowsInt64NDArrayRule with [input, radius]
    return call descaleInt64ToFloat64NDArrayRule with [normalized, scale]

def normalizeL1Int64LatticeNDArrayRule :
    Rule [.privNDArray] .privNDArray :=
  normalizeL1Int64LatticeNDArrayProgram.toRule

/-! ### Public float normalize via the integer-lattice waist

The user-facing `PrivNDArray.normalize` should not route through the
claim-style float row normalize. Instead it composes the verified lattice
pipeline:

1. choose a public quantization scale `k` from metadata,
2. quantize float64 rows with that `k`,
3. normalize the int64 rows to radius `2^k`,
4. descale back to exact dyadic float64, attaching lattice provenance.

Every helper in this program is either public-only or a verified NDArray
rule; `Program.toRule` supplies the composed soundness proof. -/
def normalizeL2Float64LatticeNDArrayProgram :
    Program [.privNDArray] .privNDArray :=
  program% (input := arg 0) do
    let k ← call normalizeL2Float64LatticeQuantizeKNDArrayRule with [input]
    let radius ← call pow2PublicNatToIntNDArrayRule with [k]
    let scale ← call publicNatToIntNDArrayRule with [k]
    let quantizedPair ← call quantizeFloat64WithKNDArrayRule with [input, k]
    let quantized ← fst quantizedPair
    let normalized ← call normalizeL2RowsInt64NDArrayRule with [quantized, radius]
    return call descaleInt64ToFloat64NDArrayRule with [normalized, scale]

def normalizeL2Float64LatticeNDArrayRule :
    Rule [.privNDArray] .privNDArray :=
  normalizeL2Float64LatticeNDArrayProgram.toRule

/-- Float L1 normalization quantizes once, then applies exact-L1 row scaling
    before descaling the verified lattice result. -/
def normalizeL1Float64LatticeNDArrayProgram :
    Program [.privNDArray] .privNDArray :=
  program% (input := arg 0) do
    let k ← call normalizeL1Float64LatticeQuantizeKNDArrayRule with [input]
    let radius ← call pow2PublicNatToIntNDArrayRule with [k]
    let scale ← call publicNatToIntNDArrayRule with [k]
    let quantizedPair ← call quantizeFloat64WithKNDArrayRule with [input, k]
    let quantized ← fst quantizedPair
    let normalized ← call scaleL1RowsInt64NDArrayRule with [quantized, radius]
    return call descaleInt64ToFloat64NDArrayRule with [normalized, scale]

def normalizeL1Float64LatticeNDArrayRule :
    Rule [.privNDArray] .privNDArray :=
  normalizeL1Float64LatticeNDArrayProgram.toRule

/-! ### Public float clip via the integer-lattice waist

For metadata-supported record-major cases, `PrivNDArray.clip` can be
implemented as a visible integer lattice operation:

1. choose a public quantization scale `k` from metadata and public bounds,
2. quantize float64 rows with that `k`,
3. quantize the public clip bounds with the same `k`,
4. clip the int64 cells,
5. descale back to exact dyadic float64, attaching lattice provenance.

The Python wrapper may fall back to `clipFloat64NDArrayRule` for unsupported
cases; this rule itself is the provenance-producing path. -/
def clipFloat64LatticeNDArrayProgram :
    Program [.privNDArray, .pub Float, .pub Float] .privNDArray :=
  program% (input := arg 0, lo := arg 1, hi := arg 2) do
    let k ← call clipFloat64LatticeQuantizeKNDArrayRule with [input, lo, hi]
    let loQ ← call quantizePublicFloat64BoundNDArrayRule with [k, lo]
    let hiQ ← call quantizePublicFloat64BoundNDArrayRule with [k, hi]
    let scale ← call publicNatToIntNDArrayRule with [k]
    let quantizedPair ← call quantizeFloat64WithKNDArrayRule with [input, k]
    let quantized ← fst quantizedPair
    let clipped ← call clipValueInt64NDArrayRule with [quantized, loQ, hiQ]
    return call descaleInt64ToFloat64NDArrayRule with [clipped, scale]

def clipFloat64LatticeNDArrayRule :
    Rule [.privNDArray, .pub Float, .pub Float] .privNDArray :=
  clipFloat64LatticeNDArrayProgram.toRule

def clipUInt64NDArrayRule :
    Rule [.privNDArray, .pub ℕ] .privNDArray where
  impl := clipUInt64NDArrayImpl
  sound := ⟨clipUInt64NDArrayRuleSound⟩

/-- Python-facing `PrivNDArray.clip(lo, hi)` for uint64 labels. Signed
    `Int` boundary; checks `lo = 0 ∧ hi ≥ 0` in Lean, computes
    `K = hi + 1`, and performs the same `RawNDArray.clipUInt64` operation
    as the internal Nat-indexed `clipUInt64NDArrayRule`. -/
def clipUInt64WithIntBoundsNDArrayRule :
    Rule [.privNDArray, .pub ℤ, .pub ℤ] .privNDArray where
  impl := clipUInt64WithIntBoundsNDArrayImpl
  sound := ⟨clipUInt64WithIntBoundsNDArrayRuleSound⟩

def gatherPublicFloat64NDArrayRule :
    Rule [.pub (RawNDArray Float), .privNDArray] .privNDArray where
  impl := gatherPublicFloat64NDArrayImpl
  sound := ⟨gatherPublicFloat64NDArrayRuleSound⟩

end PrivJail
