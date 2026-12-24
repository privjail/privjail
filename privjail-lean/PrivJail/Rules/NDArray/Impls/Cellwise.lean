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
import PrivJail.Rules.NDArray.Impls.ValueOps

namespace PrivJail

/-! Executable cellwise, broadcast, and concatenation implementations for private NDArrays. -/

/-! ### Float NDArray per-cell clip

`arr.clip(lo, hi)` on a float64 ndarray: runtime per-cell clip
(utility) plus the *declared* `linf = max |lo| |hi|` domain fact that
drives the internal quantize. The `finite` claim is preserved
(clipped cells are `lo`, `hi`, or an already-finite input cell; the
guard pins `lo`/`hi` finite); input `l1`/`l2` declarations are not
preserved (a per-cell clip with `lo > 0` can *raise* small cells,
so they would no longer be honest declarations). NaN cells pass
through unchanged (identical in numpy and Lean — both compare false);
the downstream quantize applies its own NaN policy. -/

/-- Output domain: keep the finite claim, declare the new `linf`. -/
@[reducible, python_helper]
def clipFloatOutDomain (d : NDArrayDomain) (b : Float) : NDArrayDomain :=
  match d with
  | .float64 fin _ _ _ => .float64 fin (some b) none none
  | .int64 _ _ _ => .float64 false (some b) none none
  | .uint64 _ => .float64 false (some b) none none

@[reducible] def clipFloat64NDArrayImpl :
    RuleImpl [.privNDArray, .pub Float, .pub Float] .privNDArray :=
  fun env c =>
    let v := env.lookup .here
    let lo := env.lookup (.there .here)
    let hi := env.lookup (.there (.there .here))
    match v.domain with
    | .float64 _ _ _ _ =>
        if ClipFloatNDGuard lo hi then
          (.ok { storage := .plain (v.value.clipFloat lo hi),
                 pshape := v.pshape,
                 align := v.align,
                 bound := v.bound,
                 domain := clipFloatOutDomain v.domain (floatMaxAbs lo hi),
                 maxRecords := v.maxRecords }, c)
        else (.error .valueError, c)
    | .int64 _ _ _ => (.error .domainMismatch, c)
    | .uint64 _ => (.error .domainMismatch, c)

/-! ### Int64 NDArray per-cell clip (proven `linf` entry point)

`arr.clip(lo, hi)` on an int64 ndarray: per-cell clamp establishing
the *proven* `linf = max |lo| |hi|` fact (the int-side analog of the
quantize clamp; gives raw integer arrays an honest entry into the
native norm clips). -/

@[reducible] def clipInt64NDArrayImpl :
    RuleImpl [.privNDArray, .pub Int64, .pub Int64] .privNDArray :=
  fun env c =>
    let v := env.lookup .here
    let lo := env.lookup (.there .here)
    let hi := env.lookup (.there (.there .here))
    match v.value with
    | .int64 raw =>
        if lo ≤ hi then
          (.ok { storage := .plain (.int64 (RawNDArray.clipInt64Cells lo hi raw)),
                 pshape := v.pshape,
                 align := v.align,
                 bound := v.bound,
                 domain := .int64 (some (max lo.toInt.natAbs hi.toInt.natAbs))
                            none none,
                 maxRecords := v.maxRecords }, c)
        else (.error .valueError, c)
    | .float64 _ => (.error .domainMismatch, c)
    | .uint64 _ => (.error .domainMismatch, c)

/-! `clipInt64NDArrayRule` is kept in its original value-pattern form for its
existing proof. The lattice float clip composition needs generated Python that
treats `PrivNDArray.value` as the raw ndarray payload, so this internal variant
branches on public domain metadata and calls the value-level helper instead.
Under `MetadataValid`, dtype coherence makes it extensionally equal to
`clipInt64NDArrayImpl`, so soundness delegates to the original rule. -/
@[reducible] def clipValueInt64NDArrayImpl :
    RuleImpl [.privNDArray, .pub Int64, .pub Int64] .privNDArray :=
  fun env c =>
    let v := env.lookup .here
    let lo := env.lookup (.there .here)
    let hi := env.lookup (.there (.there .here))
    match v.domain with
    | .int64 _ _ _ =>
        if lo ≤ hi then
          (.ok { storage := .plain (v.value.clipInt64 lo hi),
                 pshape := v.pshape,
                 align := v.align,
                 bound := v.bound,
                 domain := .int64 (some (max lo.toInt.natAbs hi.toInt.natAbs))
                            none none,
                 maxRecords := v.maxRecords }, c)
        else (.error .valueError, c)
    | .float64 _ _ _ _ => (.error .domainMismatch, c)
    | .uint64 _ => (.error .domainMismatch, c)

/-! ### Float NDArray const arithmetic

`arr * a` / `arr + a` on float64 arrays: per-cell maps with **no
guard** — float arithmetic can overflow to Inf, so the output simply
carries no claims (`finite = false`, no declared bounds). Downstream
aggregates re-establish private norm facts at the integer waist. -/

@[reducible] def mulConstFloat64NDArrayImpl :
    RuleImpl [.privNDArray, .pub Float] .privNDArray :=
  fun env c =>
    let v := env.lookup .here
    let a := env.lookup (.there .here)
    match v.domain with
    | .float64 _ _ _ _ =>
        (.ok { storage := .plain (v.value.mulConstFloat a),
               pshape := v.pshape,
               align := v.align,
               bound := v.bound,
               domain := .float64 false none none none,
               maxRecords := v.maxRecords }, c)
    | .int64 _ _ _ => (.error .domainMismatch, c)
    | .uint64 _ => (.error .domainMismatch, c)

/-! ### Visible float finite repair

`np.nan_to_num`-style repair for private float64 ndarrays. This is a
visible value-changing operation that establishes the finite flag before
float aggregate ingress. The aggregate rule itself still rejects
`finite = false` inputs; quantize-side sanitization remains only
defense-in-depth. -/

@[reducible] def sanitizeFloat64NDArrayImpl :
    RuleImpl [.privNDArray, .pub Float] .privNDArray :=
  fun env c =>
    let v := env.lookup .here
    let a := env.lookup (.there .here)
    match v.domain with
    | .float64 _ linf l1 l2 =>
        if Float.isFinite a then
          (.ok { storage := .plain (v.value.sanitizeFloat a),
                 pshape := v.pshape,
                 align := v.align,
                 bound := v.bound,
                 domain := .float64 true linf l1 l2,
                 maxRecords := v.maxRecords }, c)
        else (.error .valueError, c)
    | .int64 _ _ _ => (.error .domainMismatch, c)
    | .uint64 _ => (.error .domainMismatch, c)

/-- `arr + a` mirror of the mul rule. -/
@[reducible] def addConstFloat64NDArrayImpl :
    RuleImpl [.privNDArray, .pub Float] .privNDArray :=
  fun env c =>
    let v := env.lookup .here
    let a := env.lookup (.there .here)
    match v.domain with
    | .float64 _ _ _ _ =>
        (.ok { storage := .plain (v.value.addConstFloat a),
               pshape := v.pshape,
               align := v.align,
               bound := v.bound,
               domain := .float64 false none none none,
               maxRecords := v.maxRecords }, c)
    | .int64 _ _ _ => (.error .domainMismatch, c)
    | .uint64 _ => (.error .domainMismatch, c)

/-- Public scalar denominator guard for `arr / a`.

The forbidden case is decided entirely from the public scalar.  Rejecting
`0` before touching the private array avoids numpy's private-data-dependent
`divide by zero` / `invalid` warnings.  NaN is also rejected because both
comparisons are false. -/
@[python_unfold] def DivConstFloatGuard (a : Float) : Bool :=
  (a < 0.0) || (0.0 < a)

/-- `arr / a` mirror of the scalar float rules. -/
@[reducible] def divConstFloat64NDArrayImpl :
    RuleImpl [.privNDArray, .pub Float] .privNDArray :=
  fun env c =>
    let v := env.lookup .here
    let a := env.lookup (.there .here)
    match v.domain with
    | .float64 _ _ _ _ =>
        if DivConstFloatGuard a then
          (.ok { storage := .plain (v.value.divConstFloat a),
                 pshape := v.pshape,
                 align := v.align,
                 bound := v.bound,
                 domain := .float64 false none none none,
                 maxRecords := v.maxRecords }, c)
        else
          (.error .valueError, c)
    | .int64 _ _ _ => (.error .domainMismatch, c)
    | .uint64 _ => (.error .domainMismatch, c)

/-! ### Float NDArray same-shape elementwise binary

The parametric expression supports the sub/mul instances and additional
same-shape kernels over `(proj, kernel, h_kernel_*)`.

Runtime guard is the minimum decidable from public control metadata:
both values `.float64`, `v1.pshape = v2.pshape`, `v1.align = v2.align`.
Raw shape equality is NOT a runtime check — it is derived inside
bound_sound / align_sound from `SourceAlignInv` (same source ⟹ same
record count) combined with `shapeValid_unique_record_axis_eq` (same
pshape + same record count + hasOneRecordAxis ⟹ same shape).

Kernels are total by-left (`zipWithByLeft`) so metadata_sound's Valid
obligation is unconditional. Under aligned inputs (shapes match), the
kernel agrees with `a.zipWith proj b` (`zipWithByLeft_eq_zipWith`),
making the records bridge applicable.

Output is claim-free float (`.float64 false none none none`); output
bound = v1.bound (Option A: same-source via
`hsources.sharedSources.sharedSourceOfRef`). -/

/-- Parametric expression. `kernel` is the total buffer-level binary
    float kernel (e.g. `RawNDArray.subFloat`). -/
@[reducible] def binaryCellwiseFloat64NDArrayImpl
    (valueKernel : RawNDArrayValue → RawNDArrayValue → RawNDArrayValue)
    (_kernel : RawNDArray Float → RawNDArray Float → RawNDArray Float) :
    RuleImpl [.privNDArray, .privNDArray] .privNDArray :=
  fun env c =>
    let v1 := env.lookup .here
    let v2 := env.lookup (.there .here)
    ((match v1.domain, v2.domain with
      | .float64 _ _ _ _, .float64 _ _ _ _ =>
          if _h : v1.pshape = v2.pshape ∧ v1.align = v2.align then
            Result.ok {
              storage := .plain (valueKernel v1.value v2.value),
              pshape := v1.pshape,
              align := v1.align,
              bound := v1.bound,
              domain := .float64 false none none none,
              maxRecords := v1.maxRecords }
          else Result.error .alignmentMismatch
      | _, _ => Result.error .domainMismatch), c)

@[reducible] def subFloat64NDArrayImpl :
    RuleImpl [.privNDArray, .privNDArray] .privNDArray :=
  binaryCellwiseFloat64NDArrayImpl RawNDArrayValue.subFloat RawNDArray.subFloat

@[reducible] def mulFloat64NDArrayImpl :
    RuleImpl [.privNDArray, .privNDArray] .privNDArray :=
  binaryCellwiseFloat64NDArrayImpl RawNDArrayValue.mulFloat RawNDArray.mulFloat

/-- Extract `(D, M)` from two rank-2 record-head pshapes
    `[.record, .fixed D]` / `[.record, .fixed M]`. Used by operations
    that combine two aligned record-major matrices while tracking both
    fixed widths. -/
@[reducible, python_unfold]
def shape2DRecordOuterParams? (v1 v2 : PrivNDArray) :
    Option (Nat × Nat) :=
  match v1.pshape, v2.pshape with
  | [.record, .fixed D], [.record, .fixed M] => some (D, M)
  | _, _ => none

/-! ### Rank-3 broadcast multiply

For rank-3 inputs `[record, D, 1]` × `[record, 1, M]` (complementary
singleton inner axes, same source), produces a rank-3 output
`[record, D, M]` with row-major data layout `out[b, i, j] = a[b, i] *
b[b, j]`. The follow-up `.reshape(B, -1)` does the rank-3 → rank-2
flatten via the existing reshape rule. -/

/-- Extract `(D, M)` when both inputs have rank-3 record-head
    pshapes `[.record, .fixed D, .fixed 1]` and
    `[.record, .fixed 1, .fixed M]` (complementary singleton inner
    axes). The literal-1 axes are bound as vars + guarded via `if`
    so the extractor renders the pattern correctly (literal-natural
    patterns inside `.fixed` are not supported by the renderer). -/
@[reducible, python_unfold]
def shape3DBroadcastMulParams? (v1 v2 : PrivNDArray) :
    Option (Nat × Nat) :=
  match v1.pshape, v2.pshape with
  | [.record, .fixed D, .fixed e1], [.record, .fixed e2, .fixed M] =>
      if e1 = 1 ∧ e2 = 1 then some (D, M) else none
  | _, _ => none

/-- Named result helper for the rank-3 broadcast-mul rule. Lifts the dtype/shape/alignment
    dispatch out of the inline `RuleImpl`; downstream proofs reason
    from the success context, not by recursively case-splitting on
    `value`/`pshape`/`align`. -/
@[reducible, python_unfold] def broadcastMulRank3NDArrayResult
    (v1 v2 : PrivNDArray) : Result PrivJailError PrivNDArray :=
  match v1.domain, v2.domain with
  | .float64 _ _ _ _, .float64 _ _ _ _ =>
      match shape3DBroadcastMulParams? v1 v2 with
      | some (D, M) =>
          if _h : v1.align = v2.align then
            Result.ok {
              storage := .plain (v1.value.broadcastMulRank3 v2.value),
              pshape := [.record, .fixed D, .fixed M],
              align := v1.align,
              bound := v1.bound,
              domain := .float64 false none none none,
              maxRecords := v1.maxRecords }
          else Result.error .alignmentMismatch
      | none => Result.error .domainMismatch
  | _, _ => Result.error .domainMismatch

@[reducible] def broadcastMulRank3Float64NDArrayImpl :
    RuleImpl [.privNDArray, .privNDArray] .privNDArray :=
  fun env c =>
    (broadcastMulRank3NDArrayResult (env.lookup .here)
      (env.lookup (.there .here)), c)

/-- Named result helper for `concatAxis1Float64NDArrayRule`. Lifts the
    dtype/shape/align dispatch
    out of the inline `RuleImpl` match; downstream proofs reason from
    the success context, not by re-case-splitting on
    `value`/`pshape`/`align`. -/
@[reducible, python_unfold]
def concatAxis1FloatNDArrayResult (v1 v2 : PrivNDArray) :
    Result PrivJailError PrivNDArray :=
  match v1.domain, v2.domain with
  | .float64 _ _ _ _, .float64 _ _ _ _ =>
      match shape2DRecordOuterParams? v1 v2 with
      | some (D, M) =>
          if _h : v1.align = v2.align then
            Result.ok {
              storage := .plain (v1.value.concatAxis1Float v2.value),
              pshape := [.record, .fixed (D + M)],
              align := v1.align,
              bound := v1.bound,
              domain := .float64 false none none none,
              maxRecords := v1.maxRecords }
          else Result.error .alignmentMismatch
      | none => Result.error .domainMismatch
  | _, _ => Result.error .domainMismatch  -- covers int64/uint64 mixes

@[reducible] def concatAxis1Float64NDArrayImpl :
    RuleImpl [.privNDArray, .privNDArray] .privNDArray :=
  fun env c =>
    (concatAxis1FloatNDArrayResult (env.lookup .here)
      (env.lookup (.there .here)), c)



end PrivJail
