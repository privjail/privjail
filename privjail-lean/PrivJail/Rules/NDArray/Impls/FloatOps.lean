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

import PrivJail.Rules.NDArray.Impls.Structural

namespace PrivJail

/-! Executable float matrix, rowwise, and nonlinear implementations for private NDArrays. -/

/-! ### Row-wise priv@pub float matmul

`y = x @ W` with public `W : (D, M)` over a rank-2 record-major
float64 array: a per-record map (`y_i = x_i @ W`), so the alignment
machinery applies unchanged; the output is claim-free
(`finite = false`, no declared bounds — a linear map destroys them).
See `RawNDArray.matMulRowsFloat` for the BLAS
trusted-contract caveat: cell values are utility-only, every
verified fact downstream is re-established at the integer waist. -/

@[python_fields "D" "M", python_internal_struct]
structure MatMulFloatParams where
  D : ℕ
  M : ℕ

@[python_helper]
def matMulFloatParams? (v : PrivNDArray) (w : RawNDArray Float) :
    Option MatMulFloatParams :=
  match v.pshape with
  | [.record, .fixed D] =>
      match w.shape with
      | [d0, M] => if d0 = D then some ⟨D, M⟩ else none
      | _ => none
  | _ => none

@[python_unfold]
def matMulFloatNDArrayResult (v : PrivNDArray) (w : RawNDArray Float) :
    Result PrivJailError PrivNDArray :=
  match matMulFloatParams? v w with
  | none => .error .shapeMismatch
  | some p =>
      match v.domain with
      | .float64 _ _ _ _ =>
          .ok { storage := .plain (v.value.matMulRowsFloat w),
                pshape := [.record, .fixed p.M],
                align := v.align,
                bound := v.bound,
                domain := .float64 false none none none,
                maxRecords := v.maxRecords }
      | .int64 _ _ _ => .error .domainMismatch
      | .uint64 _ => .error .domainMismatch

@[reducible] def matMulFloat64NDArrayImpl :
    RuleImpl [.privNDArray, .pub (RawNDArray Float)] .privNDArray :=
  fun env c =>
    (matMulFloatNDArrayResult (env.lookup .here) (env.lookup (.there .here)), c)

/-! ### Row-wise keepdims reductions for numpy-shaped softmax

`max(axis=1, keepdims=True)` and `sum(axis=1, keepdims=True)` expose
ordinary numpy row reductions on record-head rank-2 float arrays. They
are verified as per-record maps from `[D]` to `[1]`; no extractor
special case or Python helper kernel is involved. -/

@[reducible, python_unfold]
def rowKeepdimsFloatParams? (allowEmpty : Bool) (v : PrivNDArray) : Option Nat :=
  match v.pshape with
  | [.record, .fixed D] =>
      if _h : D = 0 then
        if allowEmpty then some D else none
      else some D
  | _ => none

@[reducible, python_unfold]
def rowKeepdimsFloatNDArrayResult
    (allowEmpty : Bool)
    (valueKernel : RawNDArrayValue → RawNDArrayValue)
    (v : PrivNDArray) : Result PrivJailError PrivNDArray :=
  match rowKeepdimsFloatParams? allowEmpty v with
  | some _ =>
      match v.domain with
      | .float64 _ _ _ _ =>
          .ok { storage := .plain (valueKernel v.value),
                pshape := [.record, .fixed 1],
                align := v.align,
                bound := v.bound,
                domain := .float64 false none none none,
                maxRecords := v.maxRecords }
      | .int64 _ _ _ => .error .domainMismatch
      | .uint64 _ => .error .domainMismatch
  | none => .error .shapeMismatch

@[reducible] def rowKeepdimsFloat64NDArrayImpl
    (allowEmpty : Bool)
    (valueKernel : RawNDArrayValue → RawNDArrayValue) :
    RuleImpl [.privNDArray] .privNDArray :=
  fun env c =>
    (rowKeepdimsFloatNDArrayResult allowEmpty valueKernel (env.lookup .here), c)

@[reducible] def maxRowsKeepdimsFloat64NDArrayImpl :
    RuleImpl [.privNDArray] .privNDArray :=
  rowKeepdimsFloat64NDArrayImpl false RawNDArrayValue.rowMaxsKeepdimsFloat

@[reducible] def sumRowsKeepdimsFloat64NDArrayImpl :
    RuleImpl [.privNDArray] .privNDArray :=
  rowKeepdimsFloat64NDArrayImpl true RawNDArrayValue.rowSumsKeepdimsFloat

/-! ### Row-broadcast binary ops for numpy-shaped softmax

`[record, D] - [record, 1]` and `[record, D] / [record, 1]` are
deterministic per-record operations. They preserve the left layout and
use the right term only as the row-wise sidecar. -/

@[reducible, python_unfold]
def rowBroadcastKeepdimsFloatParams? (v rows : PrivNDArray) :
    Option Nat :=
  match v.pshape with
  | [.record, .fixed D] =>
      if rows.pshape = [.record, .fixed 1] then some D else none
  | _ => none

@[reducible, python_unfold]
def rowBroadcastKeepdimsFloatNDArrayResult
    (valueKernel : RawNDArrayValue → RawNDArrayValue → RawNDArrayValue)
    (v rows : PrivNDArray) : Result PrivJailError PrivNDArray :=
  match v.domain, rows.domain with
  | .float64 _ _ _ _, .float64 _ _ _ _ =>
      match rowBroadcastKeepdimsFloatParams? v rows with
      | some D =>
          if _h : v.align = rows.align then
            .ok { storage := .plain (valueKernel v.value rows.value),
                  pshape := [.record, .fixed D],
                  align := v.align,
                  bound := v.bound,
                  domain := .float64 false none none none,
                  maxRecords := v.maxRecords }
          else .error .alignmentMismatch
      | none => .error .shapeMismatch
  | _, _ => .error .domainMismatch

@[reducible] def rowBroadcastKeepdimsFloat64NDArrayImpl
    (valueKernel : RawNDArrayValue → RawNDArrayValue → RawNDArrayValue) :
    RuleImpl [.privNDArray, .privNDArray] .privNDArray :=
  fun env c =>
    (rowBroadcastKeepdimsFloatNDArrayResult valueKernel
      (env.lookup .here) (env.lookup (.there .here)), c)

@[reducible] def subByRowsKeepdimsFloat64NDArrayImpl :
    RuleImpl [.privNDArray, .privNDArray] .privNDArray :=
  rowBroadcastKeepdimsFloat64NDArrayImpl RawNDArrayValue.subByRowsKeepdimsFloat

@[reducible] def divByRowsKeepdimsFloat64NDArrayImpl :
    RuleImpl [.privNDArray, .privNDArray] .privNDArray :=
  rowBroadcastKeepdimsFloat64NDArrayImpl RawNDArrayValue.divByRowsKeepdimsFloat

/-! ### Row-wise L2 normalization (DP-PCA entry; original `pj.normalize`)

Per-record `y_i = x_i / ‖x_i‖₂` on a record-head float64 array.
**Prior per-cell clip required** (declared `linf` — the user's chosen
bound): normalize runs on genuinely bounded cells. The output
*declares* `l2 = 1` and `linf = 1` — the operation's defining
property in exact arithmetic (float rounding overshoot of an ulp is
absorbed by the quantize clamp). Zero-norm rows pass through
unchanged; cell values are utility-only (numpy reduction order; see
`RawNDArray.l2NormalizeRowsFloat`). -/

/-- Prior-clip precondition: the input must carry a declared per-cell
    bound. Routed through the `floatRecordLinfBound?` capability query
    so the rule premise reads "input has a declared float L∞ bound",
    not "domain is
    `.float64 _ (some _) _ _`". -/
@[python_helper]
def normalizeFloatReady (v : PrivNDArray) : Bool :=
  v.domain.floatRecordLinfBound?.isSome

@[python_unfold]
def normalizeFloatNDArrayResult (v : PrivNDArray) :
    Result PrivJailError PrivNDArray :=
  if normalizeFloatReady v then
    match recordHeadParams? v with
    | none => .error .shapeMismatch
    | some _ =>
        match v.domain with
        | .float64 _ _ _ _ =>
            .ok { storage := .plain (v.value.normalizeFloat),
                  pshape := v.pshape,
                  align := v.align,
                  bound := v.bound,
                  domain := .float64 false (some (1.0 : Float)) none
                             (some (1.0 : Float)),
                  maxRecords := v.maxRecords }
        | .int64 _ _ _ => .error .domainMismatch
        | .uint64 _ => .error .domainMismatch
  else .error .domainUnbounded

@[reducible] def normalizeL2Float64NDArrayImpl :
    RuleImpl [.privNDArray] .privNDArray :=
  fun env c => (normalizeFloatNDArrayResult (env.lookup .here), c)

/-- `np.maximum(arr, a)` (relu via `a = 0`): per-cell, bit-identical
    (NaN compares false on both sides), claim-free output. -/
@[reducible] def maxConstFloat64NDArrayImpl :
    RuleImpl [.privNDArray, .pub Float] .privNDArray :=
  fun env c =>
    let v := env.lookup .here
    let a := env.lookup (.there .here)
    match v.domain with
    | .float64 _ _ _ _ =>
        (.ok { storage := .plain (v.value.maxConstFloat a),
               pshape := v.pshape,
               align := v.align,
               bound := v.bound,
               domain := .float64 false none none none,
               maxRecords := v.maxRecords }, c)
    | .int64 _ _ _ => (.error .domainMismatch, c)
    | .uint64 _ => (.error .domainMismatch, c)

/-- `arr > a` mask rule: per-cell `1.0` where `arr[i] > a`, `0.0`
    otherwise. NaN comparison is `false` on both sides (Lean / numpy);
    claim-free output (downstream `mul` propagates the mask). -/
@[reducible] def gtConstFloat64NDArrayImpl :
    RuleImpl [.privNDArray, .pub Float] .privNDArray :=
  fun env c =>
    let v := env.lookup .here
    let a := env.lookup (.there .here)
    match v.domain with
    | .float64 _ _ _ _ =>
        (.ok { storage := .plain (v.value.gtConstFloat a),
               pshape := v.pshape,
               align := v.align,
               bound := v.bound,
               domain := .float64 false none none none,
               maxRecords := v.maxRecords }, c)
    | .int64 _ _ _ => (.error .domainMismatch, c)
    | .uint64 _ => (.error .domainMismatch, c)



/-- `np.exp(arr)`: claim-free per-cell map; transcendental values are
    utility-only (libm vs Lean rounding may differ by ulps). -/
@[reducible] def expFloat64NDArrayImpl :
    RuleImpl [.privNDArray] .privNDArray :=
  fun env c =>
    let v := env.lookup .here
    match v.domain with
    | .float64 _ _ _ _ =>
        (.ok { storage := .plain (v.value.expFloat),
               pshape := v.pshape,
               align := v.align,
               bound := v.bound,
               domain := .float64 false none none none,
               maxRecords := v.maxRecords }, c)
    | .int64 _ _ _ => (.error .domainMismatch, c)
    | .uint64 _ => (.error .domainMismatch, c)

/-! ### Row softmax (forward-pass surface)

Per-record softmax; the output *declares* `l1 = 1.0` and `linf = 1.0`
(a probability vector's defining property — `Σ yᵢ = 1`, `yᵢ ∈ [0,1]`).
Self-normalizing (`exp(v − max) ≤ 1`), so no prior clip is required;
degeneratefull-underflow rows keep the unnormalized exponentials. -/
@[python_unfold]
def softmaxFloatNDArrayResult (v : PrivNDArray) :
    Result PrivJailError PrivNDArray :=
  match recordHeadParams? v with
  | none => .error .shapeMismatch
  | some _ =>
      match v.domain with
      | .float64 _ _ _ _ =>
          .ok { storage := .plain (v.value.softmaxFloat),
                  pshape := v.pshape,
                  align := v.align,
                  bound := v.bound,
                  domain := .float64 false (some (1.0 : Float))
                             (some (1.0 : Float)) none,
                  maxRecords := v.maxRecords }
      | .int64 _ _ _ => .error .domainMismatch
      | .uint64 _ => .error .domainMismatch

@[reducible] def softmaxFloat64NDArrayImpl :
    RuleImpl [.privNDArray] .privNDArray :=
  fun env c => (softmaxFloatNDArrayResult (env.lookup .here), c)


end PrivJail
