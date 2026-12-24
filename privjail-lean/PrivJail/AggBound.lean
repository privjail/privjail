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

import Mathlib.Data.Nat.Order.Lemmas
import PrivJail.Result
import PrivJail.Extractor.Attributes
import PrivJail.Numeric

namespace PrivJail

/-- Forward-derived Float bound: `n.toFloat * 2^(-k)`. Used by the
    descale rule to compute the output `AggBoundScalar.float64` bound
    from the input's Nat-bounded int aggregate. Exact in binary64
    when `n.toFloat` is exact (`|n| ≤ 2^53`) and `k ≤ 1023`. -/
@[reducible, python_unfold]
def descaleNatBound (n k : Nat) : Float :=
  ScalarPrim.natToFloat n * ScalarPrim.pow2NegNat k

end PrivJail

-- (Continuation: the `AggBoundScalar.descaleNatToFloat64` /
-- `AggBound.descaleToFloat64` definitions + their inversion lemmas
-- appear after the `AggBound` structure declaration further below.)

/-! ### `AggBound` — aggregate-output sensitivity metadata

Aggregate bound components are **typed scalars**:
`AggBoundScalar.nat n` for count/int64 aggregate bounds,
`AggBoundScalar.float64 b` for float aggregate bounds in output units,
and `AggBoundScalar.dyadic n k` for lattice-backed float bounds. The
split keeps count/Laplace mechanisms ergonomic on Nat while letting
float pipelines expose bounds in the same units as their output values.

Components are `Option AggBoundScalar`:
- `some s` — the corresponding norm distance between paired outputs
  is proved to be at most `s` (in output units);
- `none` — this norm is not tracked for this value.

`requireL*` helpers split by required form. Mechanisms must ask for
the variant they accept — no silent coercion between `Nat` and
`Float`. -/

namespace PrivJail

/-- Aggregate bound scalar: count (`nat n`) or float-output (`float64 b`).
    Count case is the int64/histogram path (`nat n` ≡ distance bound `n`
    in the integer lattice). Float case is the float aggregate path
    (`float64 b` ≡ distance bound `b` in float output units). -/
inductive AggBoundScalar : Type where
  | nat (n : Nat)
  | float64 (b : Float)
  | dyadic (n k : Nat)
  deriving Repr

namespace AggBoundScalar

attribute [python_ctor "aggScalarNat"     "n"] AggBoundScalar.nat
attribute [python_ctor "aggScalarFloat64" "b"] AggBoundScalar.float64
attribute [python_ctor "aggScalarDyadic"  "n" "k"] AggBoundScalar.dyadic

/-- `Float` is opaque (`@[extern]`) and has no in-core injectivity
    proof for `toBits`, so equality on `AggBoundScalar.float64` cannot
    be derived from the Float side. We use `Classical.dec` (noncomputable)
    for proof-side equality only; runtime checks in template code use
    `BEq.beq` if needed (which is IEEE `==` semantics, distinct from
    `=`). Mark `noncomputable` so the instance is acceptable. -/
noncomputable instance : DecidableEq AggBoundScalar :=
  fun _ _ => Classical.propDecidable _

/-- Finite + non-negative validity predicate for a Float bound. Used
    by float aggregate rules to reject NaN/Inf/negative bounds.
    Note: IEEE comparisons treat NaN as `not >= 0.0`, so the
    `0.0 ≤ b` check rejects NaN automatically. -/
@[reducible, python_unfold]
def isValidFloatBound (b : Float) : Bool :=
  Float.isFinite b && 0.0 ≤ b

/-- Predicate: bound scalar represents zero. `.nat 0` or `.float64 0.0`. -/
@[reducible, python_unfold] def isZero : AggBoundScalar → Bool
  | .nat n => n == 0
  | .float64 b => b == 0.0
  | .dyadic n _ => n == 0

end AggBoundScalar

/-- BEq for `AggBoundScalar`. Float case uses IEEE `==`. -/
instance : BEq AggBoundScalar where
  beq
    | .nat n, .nat m => n == m
    | .float64 a, .float64 b => a == b
    | .dyadic n k, .dyadic n' k' => n == n' && k == k'
    | _, _ => false

/-- Aggregate-output sensitivity metadata: per-norm optional typed
    bound. Each component is `Option AggBoundScalar`.

    `DecidableEq` is provided noncomputably (via `Classical.propDecidable`)
    because Lean `Float` lacks an in-core decidable-equality instance.
    Equality use is proof-facing only; runtime fingerprint comparisons
    in template code use `BEq.beq` and component-wise checks. -/
@[python_fields "l0" "l1" "linf" "l2"]
structure AggBound where
  l0   : Option AggBoundScalar
  l1   : Option AggBoundScalar
  linf : Option AggBoundScalar
  l2   : Option AggBoundScalar

noncomputable instance : DecidableEq AggBound :=
  fun _ _ => Classical.propDecidable _

namespace AggBound

/-- `AggBound` with no tracked components. -/
def empty : AggBound := { l0 := none, l1 := none, linf := none, l2 := none }

/-- Fill all four components with the same Nat bound (count / int64
    path). Used by count-vector rules (`value_counts`/histogram). -/
@[python_unfold]
def uniformNat (B : Nat) : AggBound :=
  { l0 := some (.nat B), l1 := some (.nat B), linf := some (.nat B), l2 := some (.nat B) }

/-- Back-compat alias: `AggBound.uniform B = uniformNat B`. -/
@[reducible, python_unfold] def uniform (B : Nat) : AggBound := uniformNat B

/-- Fill all four components with the same Float bound (float aggregate
    zero-equivalent or uniform-noise case). -/
@[python_unfold]
def uniformFloat64 (B : Float) : AggBound :=
  { l0 := some (.float64 B), l1 := some (.float64 B),
    linf := some (.float64 B), l2 := some (.float64 B) }

/-! ### Single-component constructors. -/

@[python_unfold]
def l1Nat (n : Nat) : AggBound :=
  { l0 := none, l1 := some (.nat n), linf := none, l2 := none }

@[python_unfold]
def l2Nat (n : Nat) : AggBound :=
  { l0 := none, l1 := none, linf := none, l2 := some (.nat n) }

def l1Float64 (b : Float) : AggBound :=
  { l0 := none, l1 := some (.float64 b), linf := none, l2 := none }

def l2Float64 (b : Float) : AggBound :=
  { l0 := none, l1 := none, linf := none, l2 := some (.float64 b) }

/-! ### Require helpers — split by required numeric form. -/

def requireL0Nat (b : AggBound) : Result PrivJailError ℕ :=
  match b.l0 with
  | some (.nat n) => .ok n
  | _ => .error (.domainUnbounded (some "AggBound: L0-Nat component not tracked"))

def requireL1Nat (b : AggBound) : Result PrivJailError ℕ :=
  match b.l1 with
  | some (.nat n) => .ok n
  | _ => .error (.domainUnbounded (some "AggBound: L1-Nat component not tracked"))

def requireLInfNat (b : AggBound) : Result PrivJailError ℕ :=
  match b.linf with
  | some (.nat n) => .ok n
  | _ => .error (.domainUnbounded (some "AggBound: L∞-Nat component not tracked"))

def requireL2Nat (b : AggBound) : Result PrivJailError ℕ :=
  match b.l2 with
  | some (.nat n) => .ok n
  | _ => .error (.domainUnbounded (some "AggBound: L2-Nat component not tracked"))

def requireL1Float64 (b : AggBound) : Result PrivJailError Float :=
  match b.l1 with
  | some (.float64 f) => .ok f
  | some (.dyadic n k) => .ok (descaleNatBound n k)
  | _ => .error (.domainUnbounded (some "AggBound: L1-Float64 component not tracked"))

def requireL2Float64 (b : AggBound) : Result PrivJailError Float :=
  match b.l2 with
  | some (.float64 f) => .ok f
  | some (.dyadic n k) => .ok (descaleNatBound n k)
  | _ => .error (.domainUnbounded (some "AggBound: L2-Float64 component not tracked"))

/-! ### Back-compat require* aliases (Nat-only paths). -/

@[reducible] def requireL0 (b : AggBound) : Result PrivJailError ℕ := requireL0Nat b
@[reducible] def requireL1 (b : AggBound) : Result PrivJailError ℕ := requireL1Nat b
@[reducible] def requireLInf (b : AggBound) : Result PrivJailError ℕ := requireLInfNat b
@[reducible] def requireL2 (b : AggBound) : Result PrivJailError ℕ := requireL2Nat b

end AggBound

/-! ### Int64→Float64 descale helpers

The bound-mapping definitions live here rather than in
`Rules/NDArray.lean` because they are aggregate-bound semantics, not
NDArray rule-local machinery. -/

/-- Descale a Nat-bound component to its dyadic Float-bound equivalent.
    Runtime metadata keeps `(n, k)` so reveal can operate on the integer
    lattice before public descale. The derived Float bound
    `descaleNatBound n k` is validated for accounting interfaces that
    consume a Float sensitivity. -/
@[python_unfold]
def AggBoundScalar.descaleNatToFloat64
    (s : Option AggBoundScalar) (k : ℕ) :
    Result PrivJailError (Option AggBoundScalar) :=
  match s with
  | none => .ok none
  | some (.nat n) =>
      let B := descaleNatBound n k
      if AggBoundScalar.isValidFloatBound B then
        .ok (some (.dyadic n k))
      else
        .error (.domainUnbounded
          (some "descale: result Float bound not finite + nonneg"))
  | some (.float64 _) =>
      .error (.domainUnbounded
        (some "descale: float bound on int64 input not supported"))
  | some (.dyadic _ _) =>
      .error (.domainUnbounded
        (some "descale: dyadic bound on int64 input not supported"))

@[python_unfold]
def AggBound.descaleToFloat64 (b : AggBound) (k : ℕ) :
    Result PrivJailError AggBound :=
  match AggBoundScalar.descaleNatToFloat64 b.l1 k with
  | .error e => .error e
  | .ok l1' =>
    match AggBoundScalar.descaleNatToFloat64 b.l2 k with
    | .error e => .error e
    | .ok l2' =>
      .ok { l0 := none, l1 := l1', linf := none, l2 := l2' }

theorem AggBound.descaleToFloat64_l0_none {b : AggBound} {k : ℕ}
    {bDescaled : AggBound}
    (h : AggBound.descaleToFloat64 b k = .ok bDescaled) :
    bDescaled.l0 = none := by
  unfold AggBound.descaleToFloat64 at h
  cases hl1 : AggBoundScalar.descaleNatToFloat64 b.l1 k with
  | error _ => rw [hl1] at h; cases h
  | ok l1' =>
    rw [hl1] at h
    cases hl2 : AggBoundScalar.descaleNatToFloat64 b.l2 k with
    | error _ => rw [hl2] at h; cases h
    | ok l2' =>
      rw [hl2] at h; injection h with hb; rw [← hb]

/-- The descaled bound's L1 component matches `descaleNatToFloat64` of
    the input's L1. Used by the descale rule's `bound_sound` to
    discharge the witness. -/
theorem AggBound.descaleToFloat64_l1_match {b : AggBound} {k : ℕ}
    {bDescaled : AggBound}
    (h : AggBound.descaleToFloat64 b k = .ok bDescaled) :
    AggBoundScalar.descaleNatToFloat64 b.l1 k = .ok bDescaled.l1 := by
  unfold AggBound.descaleToFloat64 at h
  cases hl1 : AggBoundScalar.descaleNatToFloat64 b.l1 k with
  | error _ => rw [hl1] at h; cases h
  | ok l1' =>
    rw [hl1] at h
    cases hl2 : AggBoundScalar.descaleNatToFloat64 b.l2 k with
    | error _ => rw [hl2] at h; cases h
    | ok l2' =>
      rw [hl2] at h; injection h with hb
      rw [← hb]

/-- The descaled bound's L2 component matches `descaleNatToFloat64` of
    the input's L2. -/
theorem AggBound.descaleToFloat64_l2_match {b : AggBound} {k : ℕ}
    {bDescaled : AggBound}
    (h : AggBound.descaleToFloat64 b k = .ok bDescaled) :
    AggBoundScalar.descaleNatToFloat64 b.l2 k = .ok bDescaled.l2 := by
  unfold AggBound.descaleToFloat64 at h
  cases hl1 : AggBoundScalar.descaleNatToFloat64 b.l1 k with
  | error _ => rw [hl1] at h; cases h
  | ok l1' =>
    rw [hl1] at h
    cases hl2 : AggBoundScalar.descaleNatToFloat64 b.l2 k with
    | error _ => rw [hl2] at h; cases h
    | ok l2' =>
      rw [hl2] at h; injection h with hb
      rw [← hb]

end PrivJail
