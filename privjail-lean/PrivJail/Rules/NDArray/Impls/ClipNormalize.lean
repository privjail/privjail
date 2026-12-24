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

/-! Executable integer row clipping and lattice-normalization implementations. -/

/-! Per-row L1 clipping for DP-SGD gradient aggregation on dynamic ndarrays.
    Clips each axis-0 record to L1 norm ≤ C. The
    kernel computes norms/scaling in plain numpy int64 under the
    rule-level no-overflow guards `D·B ≤ Int64.max` (row norm) and
    `B·C ≤ Int64.max` (scale intermediate), where `B` is the input's
    *proven* `linf` fact and `D` the public rank-2 row width — no
    object-dtype accumulator remains. The executable clip uses floor
    division with one lattice unit of row-width slack; output facts are
    `linf = C` and `l1 = C` by the floor-slack check lemmas. Guard
    failure remediation: reduce `C` or the upstream declared bounds
    (auto-`k` already accounts for these budgets on the quantize path). -/

/-- Shared params for the native norm clips: the proven per-cell
    bound `B` and the public rank-2 row width `D`. -/
@[python_fields "B" "D", python_internal_struct]
structure NormClipNativeParams where
  B : Nat
  D : ℕ

@[python_helper]
def normClipNativeParams? (v : PrivNDArray) : Option NormClipNativeParams :=
  match v.pshape with
  | [.record, .fixed D] =>
      match v.domain with
      | .int64 (some B) _ _ => some ⟨B, D⟩
      | _ => none
  | _ => none

@[python_unfold]
def l1ClipRowsResult (v : PrivNDArray) (C : Nat) :
    Result PrivJailError PrivNDArray :=
  if hC : C ≤ Int64.maxValue.toInt.natAbs then
    match normClipNativeParams? v with
    | none => .error .domainUnbounded
    | some p =>
        if hfit : p.D * p.B ≤ Int64.maxValue.toInt.natAbs ∧
           p.B * C ≤ Int64.maxValue.toInt.natAbs then
          .ok { storage := .plain (v.value.l1ClipRowsInt64Admitted C
                  ⟨hfit.1, hfit.2, hC⟩),
                pshape := v.pshape, align := v.align, bound := v.bound,
                domain := .int64 (some C) (some C) none,
                maxRecords := v.maxRecords }
        else .error .valueError
  else .error .valueError

@[reducible, python_unfold] def clipL1RowsInt64NDArrayImpl :
    RuleImpl [.privNDArray, .pub ℤ] .privNDArray :=
  fun env c =>
    -- Expose `C` as signed `.pub ℤ` at the API boundary and reject
    -- negative bounds before converting to the verified Nat-facing body.
    let C_int : ℤ := env.lookup (.there .here)
    if 0 ≤ C_int then
      (l1ClipRowsResult (env.lookup .here) C_int.toNat, c)
    else
      (.error .valueError, c)

/-- L1 scale-to-radius stage used by the verified normalize composition.
    The row-sum and numerator guards cover its two fixed-width operations;
    exact row-norm division directly establishes both L∞ and L1 radius `C`. -/
@[python_unfold]
def l1ScaleRowsResult (v : PrivNDArray) (C : Nat) :
    Result PrivJailError PrivNDArray :=
  if hC : C ≤ Int64.maxValue.toInt.natAbs then
    match normClipNativeParams? v with
    | none => .error .domainUnbounded
    | some p =>
        if hfit : p.D * p.B ≤ Int64.maxValue.toInt.natAbs ∧
           p.B * C ≤ Int64.maxValue.toInt.natAbs then
          .ok { storage := .plain (v.value.l1ScaleRowsToRadiusInt64Admitted C
                  ⟨hfit.1, hfit.2, hC⟩),
                pshape := v.pshape, align := v.align, bound := v.bound,
                domain := .int64 (some C) (some C) none,
                maxRecords := v.maxRecords }
        else .error .valueError
  else .error .valueError

@[reducible, python_unfold] def scaleL1RowsInt64NDArrayImpl :
    RuleImpl [.privNDArray, .pub ℤ] .privNDArray :=
  fun env c =>
    let C_int : ℤ := env.lookup (.there .here)
    if 0 ≤ C_int then
      (l1ScaleRowsResult (env.lookup .here) C_int.toNat, c)
    else
      (.error .valueError, c)

/-! Per-row L2 clipping on dynamic ndarrays.
    Clips each axis-0 record to L2 norm ≤ C (tracked as ‖·‖₂² ≤ C²). The
    kernel computes norms/scaling in plain numpy int64 under the
    rule-level no-overflow guards `D·B² ≤ Int64.max` (squared row norm) and
    `B·C ≤ Int64.max` (scale intermediate), where `B` is the input's
    *proven* `linf` fact and `D` the public rank-2 row width — no
    object-dtype accumulator remains. The executable clip uses floor
    division with sqrt(row-width) lattice slack; output facts are
    `linf = C` and `l2 = C` by the floor-slack check lemmas. Guard
    failure remediation: reduce `C` or the upstream declared bounds
    (auto-`k` already accounts for these budgets on the quantize path). -/

@[python_unfold]
def l2ClipRowsResult (v : PrivNDArray) (C : Nat) :
    Result PrivJailError PrivNDArray :=
  if hC : C ≤ Int64.maxValue.toInt.natAbs then
    match normClipNativeParams? v with
    | none => .error .domainUnbounded
    | some p =>
        if hfit : p.D * p.B * p.B ≤ Int64.maxValue.toInt.natAbs ∧
           p.B * C ≤ Int64.maxValue.toInt.natAbs ∧
           C * C ≤ Int64.maxValue.toInt.natAbs then
          .ok { storage := .plain (v.value.l2ClipRowsInt64Admitted C
                  ⟨hfit.1, hfit.2.1, hC, hfit.2.2⟩),
                pshape := v.pshape, align := v.align, bound := v.bound,
                domain := .int64 (some C) none (some C),
                maxRecords := v.maxRecords }
        else .error .valueError
  else .error .valueError

@[reducible, python_unfold] def clipL2RowsInt64NDArrayImpl :
    RuleImpl [.privNDArray, .pub ℤ] .privNDArray :=
  fun env c =>
    -- Expose `C` as signed `.pub ℤ`; the result helper remains
    -- Nat-facing after the public nonnegative guard.
    let C_int : ℤ := env.lookup (.there .here)
    if 0 ≤ C_int then
      (l2ClipRowsResult (env.lookup .here) C_int.toNat, c)
    else
      (.error .valueError, c)

@[python_unfold]
def l2NormalizeRowsInt64Result (v : PrivNDArray) (C : Nat) :
    Result PrivJailError PrivNDArray :=
  if hC : C ≤ Int64.maxValue.toInt.natAbs then
    match normClipNativeParams? v with
    | none => .error .domainUnbounded
    | some p =>
        if hfit : p.D * p.B * p.B ≤ Int64.maxValue.toInt.natAbs ∧
           p.B * C ≤ Int64.maxValue.toInt.natAbs ∧
           C * C ≤ Int64.maxValue.toInt.natAbs ∧
           p.D * C * C ≤ Int64.maxValue.toInt.natAbs then
          .ok { storage := .plain (v.value.l2NormalizeRowsInt64Admitted C
                  ⟨⟨hfit.1, hfit.2.1, hC, hfit.2.2.1⟩, hfit.2.2.2⟩),
                pshape := v.pshape, align := v.align, bound := v.bound,
                domain := .int64 (some C) none (some C),
                maxRecords := v.maxRecords }
        else .error .valueError
  else .error .valueError

@[reducible, python_unfold] def normalizeL2RowsInt64NDArrayImpl :
    RuleImpl [.privNDArray, .pub ℤ] .privNDArray :=
  fun env c =>
    let C_int : ℤ := env.lookup (.there .here)
    if 0 ≤ C_int then
      (l2NormalizeRowsInt64Result (env.lookup .here) C_int.toNat, c)
    else
      (.error .valueError, c)

@[python_helper]
def normalizeInt64LatticeScaleKCandidateOk
    (B D : ℕ) (N? : Option ℕ) (k : ℕ) : Bool :=
  let radius := 2 ^ k
  int64NatGuardOk (D * B * B) &&
    int64NatGuardOk (B * radius) &&
    int64NatGuardOk (radius * radius) &&
    int64NatGuardOk (D * radius * radius) &&
    int64NatGuardOk radius &&
    exactBinary64NatGuardOk radius &&
    match N? with
    | some N => exactBinary64NatGuardOk (N * radius * radius)
    | none => true

@[python_helper]
def normalizeInt64LatticeScaleKOption (v : PrivNDArray) : Option ℕ :=
  match normClipNativeParams? v with
  | none => none
  | some p =>
      let candidates := ((List.range (descaleScaleMax + 1)).map
        (fun i => descaleScaleMax - i)).filter (fun k =>
          normalizeInt64LatticeScaleKCandidateOk p.B p.D v.maxRecords k)
      candidates.head?

@[python_unfold]
def normalizeInt64LatticeScaleKResult (v : PrivNDArray) :
    Result PrivJailError ℕ :=
  match normalizeInt64LatticeScaleKOption v with
  | some k => .ok k
  | none => .error .domainUnbounded

@[reducible] def normalizeL2Int64LatticeScaleKNDArrayImpl :
    RuleImpl [.privNDArray] (.pub ℕ) :=
  fun env c => (normalizeInt64LatticeScaleKResult (env.lookup .here), c)

/-- Candidate guard for integer-ingress L1 normalization. The row sum and
    scale numerator retain separate fixed-width budgets; the final public
    bound is exact as binary64 after descaling. -/
@[python_helper]
def normalizeInt64L1LatticeScaleKCandidateOk
    (B D : ℕ) (N? : Option ℕ) (k : ℕ) : Bool :=
  let radius := 2 ^ k
  int64NatGuardOk (D * B) &&
    int64NatGuardOk (B * radius) &&
    int64NatGuardOk radius &&
    exactBinary64NatGuardOk radius &&
    match N? with
    | some N => exactBinary64NatGuardOk (N * radius)
    | none => true

@[python_helper]
def normalizeInt64L1LatticeScaleKOption (v : PrivNDArray) : Option ℕ :=
  match normClipNativeParams? v with
  | none => none
  | some p =>
      let candidates := ((List.range (descaleScaleMax + 1)).map
        (fun i => descaleScaleMax - i)).filter (fun k =>
          normalizeInt64L1LatticeScaleKCandidateOk p.B p.D v.maxRecords k)
      candidates.head?

@[python_unfold]
def normalizeInt64L1LatticeScaleKResult (v : PrivNDArray) :
    Result PrivJailError ℕ :=
  match normalizeInt64L1LatticeScaleKOption v with
  | some k => .ok k
  | none => .error .domainUnbounded

@[reducible] def normalizeL1Int64LatticeScaleKNDArrayImpl :
    RuleImpl [.privNDArray] (.pub ℕ) :=
  fun env c => (normalizeInt64L1LatticeScaleKResult (env.lookup .here), c)




end PrivJail
