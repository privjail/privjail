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

import PrivJail.Extractor.Attributes

/-!
  Typed error result for rule application and program evaluation.

  User-facing `apply` / `eval` returns `Result PrivJailError α` rather than
  `Option α`. Error kinds are part of the rule semantics and are lowered
  to Python exceptions by the extractor.

  Internal helpers (e.g., `recordHeadParams? : Option ...`) keep their
  `Option` return type — they are metadata probes, not user-facing results.
-/

namespace PrivJail

/-- User-observable error kinds. Names mirror Python's standard exceptions
    where there is a direct analog; PrivJail-specific concepts keep their
    own names.

    Each constructor carries an optional `msg : Option String` defaulted to
    `none`, so `.error .indexError` keeps the no-message shorthand and
    `.error (.indexError (some "column 3 out of bounds"))` adds a hint.

    Soundness constraint: `EvalControlRel` requires error values to be
    equal across paired evaluations (D vs D'). Messages may therefore
    reference only `ControlRel`-shared metadata (pshape / domain / align /
    public args), never row-level data. -/
inductive PrivJailError where
  /-- Runtime shape (rank/buffer length/pshape) is incompatible with the
      rule. PrivJail-specific; NumPy raises a generic `ValueError` for this. -/
  | shapeMismatch (msg : Option String := none)
  /-- Tracked domain kind / structure is incompatible with the rule (e.g.,
      int-domain rule on a bool-kind column, or non-categorical column passed
      to groupBy). PrivJail-specific. -/
  | domainMismatch (msg : Option String := none)
  /-- Tracked domain lacks a bound the rule requires (e.g., `sumInt64SeriesRule`
      on a domain with no max-abs). Distinct from `domainMismatch`, which is
      kind/structure incompatibility. PrivJail-specific. -/
  | domainUnbounded (msg : Option String := none)
  /-- Two inputs have different alignment ids (binary rule on misaligned
      records). PrivJail-specific. -/
  | alignmentMismatch (msg : Option String := none)
  /-- List/array index is out of bounds. Maps to Python's `IndexError`. -/
  | indexError (msg : Option String := none)
  /-- A public argument fails a runtime precondition (e.g., `lo > hi` for
      clip, `nbins ≤ 0` for cut). Maps to Python's `ValueError`. -/
  | valueError (msg : Option String := none)
  /-- Operation is not supported on the given metadata shape (e.g., matMul
      on a non-rank-2 array). Maps to Python's `NotImplementedError`. -/
  | notImplementedError (msg : Option String := none)
  deriving Repr, DecidableEq

attribute [python_exception "ShapeMismatchError"] PrivJailError.shapeMismatch
attribute [python_exception "DomainMismatchError"] PrivJailError.domainMismatch
attribute [python_exception "DomainUnboundedError"] PrivJailError.domainUnbounded
attribute [python_exception "AlignmentMismatchError"] PrivJailError.alignmentMismatch
attribute [python_exception "IndexError"] PrivJailError.indexError
attribute [python_exception "ValueError"] PrivJailError.valueError
attribute [python_exception "NotImplementedError"] PrivJailError.notImplementedError

/-- A computation that either produced `α` or failed with an error `ε`. -/
inductive Result (ε α : Type) where
  | ok : α → Result ε α
  | error : ε → Result ε α
  deriving Repr, DecidableEq

attribute [python_ctor "ok"    "payload"] Result.ok
attribute [python_ctor "error" "payload"] Result.error

-- Stdlib `Option` ctors. `attribute [python_ctor …]` doesn't work
-- on imported decls (Lean error: `Cannot add attribute … to
-- declaration … because it is in an imported module`). The
-- `register_python_ctor` command bypasses that restriction by
-- writing to the `pythonCtorExt` `SimplePersistentEnvExtension`
-- directly. These registrations mirror the extractor's runtime
-- `some(payload)` / `none()` representations.
register_python_ctor Option.some "some" "payload"
register_python_ctor Option.none "none"

-- Stdlib `Int*.toNatClampNeg` is an `@[inline]` def whose body is
-- `i.toInt.toNat`. The recursive `Int.toNat` renders elsewhere as
-- `max(int(x), 0)`, so unfolding here matches the Lean semantics on
-- negative inputs. `attribute [python_unfold]` doesn't work on
-- imported decls; use the command form.
register_python_unfold Int8.toNatClampNeg
register_python_unfold Int16.toNatClampNeg
register_python_unfold Int32.toNatClampNeg
register_python_unfold Int64.toNatClampNeg
register_python_unfold ISize.toNatClampNeg


/-- Rule and program evaluation result: a typed `Result` plus the updated
    alignment counter. -/
abbrev RuleResult (α : Type) := Result PrivJailError α × Nat

/-- Project to an `Option`, discarding the error kind. -/
def Result.toOption {ε α : Type} : Result ε α → Option α
  | .ok x => some x
  | .error _ => none

/-- Functor map on the success branch. -/
def Result.map {ε α β : Type} (f : α → β) : Result ε α → Result ε β
  | .ok x => .ok (f x)
  | .error e => .error e

/-- Monadic bind on the success branch. -/
def Result.bind {ε α β : Type} : Result ε α → (α → Result ε β) → Result ε β
  | .ok x, f => f x
  | .error e, _ => .error e

/-! ### Optional standalone-bound helpers

`Option ℕ` is the representation for "standalone sensitivity bound,
when one exists".  `some n` is a finite LCS-style bound; `none` is a
provenance-only intermediate that downstream rules requiring a finite
bound must reject.  These three helpers make the distinction
explicit at every callsite:

- `requireBound` converts to a `Result` (used by finite-sensitivity
  consumers like `sum`, `value_counts`, Laplace release);
- `mapBound?` scales an optional bound through a value-level
  transformation (unary maps);
- `combineBound?` composes two optional bounds; `none` propagates so
  a single unbounded input poisons the binary output.
-/

/-- Project an optional standalone bound into a `Result`.  Returns
    `.error .domainUnbounded` when no finite bound is established;
    consumers that require a finite sensitivity bound should call
    this before reading the numeric value. -/
@[reducible, python_unfold] def requireBound : Option ℕ → Result PrivJailError ℕ
  | some n => .ok n
  | none   => .error (.domainUnbounded
      (some "operation requires a finite standalone sensitivity bound"))

/-- Propagate an optional bound through a unary value-level
    transformation.  `none` stays `none`; `some n` becomes `some (f n)`. -/
@[reducible] def mapBound? (f : ℕ → ℕ) : Option ℕ → Option ℕ
  | some n => some (f n)
  | none   => none

/-- Combine two optional bounds.  `none` propagates: if either input
    has no finite bound, the output has no finite bound.  `some` only
    when both inputs are `some`. -/
@[reducible] def combineBound? (f : ℕ → ℕ → ℕ) :
    Option ℕ → Option ℕ → Option ℕ
  | some a, some b => some (f a b)
  | _,      _      => none

end PrivJail
