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

import PrivJail.Metric
import PrivJail.Extractor.Attributes
import Mathlib.Tactic.Linarith

/-! ### Shared metadata vocabulary for privacy-tracked term families

This module holds the metadata that more than one term family in
`PrivTerm/*.lean` shares. Term-family-specific predicates, validity
relations, and structures live in their own files. -/

namespace PrivJail

/-- Alignment tag / source-registry id.

    Every privacy-tracked record sequence (`PrivNDArray`,
    `PrivDataFrame`, `PrivSeries`) carries one of these so that the
    DB-free env-level source registry (`RecordSourceInv`, with its
    `SourceAlignInv.sharedSources` queries) can correlate leaves that
    share a common upstream record source. The id itself has no privacy
    semantics — it is interpreted only by the `SourceAlignRegistry`
    cluster table, never by `BoundRel` / `ControlRel`. -/
abbrev AlignTag := ℕ

/-! ### `IntDomain`

Closed interval (with optional unbounded endpoints) on `ℤ`. Used by
`ValueDomainSpec.intRange` for int-kind cell domains in both Series
(`PrivSeries.value : RawSeriesValues`, `.int64` arm) and DataFrame
(`PrivDataFrame.domain : ProdDomain`, `.int64` entries). -/

/-- Domain for integer columns. `none` means an infinite bound. -/
structure IntDomain where
  lo? : Option ℤ
  hi? : Option ℤ
  valid : ∀ {lo hi : ℤ}, lo? = some lo → hi? = some hi → lo ≤ hi

/- Python stores optional interval endpoints as `int | None`, while Lean
   exposes them as `Option ℤ`. The explicit runtime representation bridge is
   registered by `PrivJail.Extractor.Python.Runtime`. -/

namespace IntDomain

def unbounded : IntDomain where
  lo? := none
  hi? := none
  valid := by intro lo hi hlo; cases hlo

def interval (lo hi : ℤ) (h : lo ≤ hi) : IntDomain where
  lo? := some lo
  hi? := some hi
  valid := by
    intro lo' hi' hlo hhi
    cases hlo
    cases hhi
    exact h


def contains (d : IntDomain) (x : ℤ) : Prop :=
  (∀ lo, d.lo? = some lo → lo ≤ x) ∧
  (∀ hi, d.hi? = some hi → x ≤ hi)

@[python_helper]
def maxAbs? (d : IntDomain) : Option ℕ :=
  match d.lo?, d.hi? with
  | some lo, some hi => some (max lo.natAbs hi.natAbs)
  | _, _ => none

theorem contains_unbounded (x : ℤ) : unbounded.contains x := by
  constructor <;> intro z h <;> cases h

theorem contains_interval {lo hi x : ℤ} (h : lo ≤ hi) :
    (interval lo hi h).contains x ↔ lo ≤ x ∧ x ≤ hi := by
  constructor
  · intro hx
    exact ⟨hx.1 lo rfl, hx.2 hi rfl⟩
  · intro hx
    constructor
    · intro lo' hlo
      cases hlo
      exact hx.1
    · intro hi' hhi
      cases hhi
      exact hx.2

theorem contains_natAbs_le {d : IntDomain} {x : ℤ} {C : ℕ}
    (hC : d.maxAbs? = some C) (hx : d.contains x) :
    x.natAbs ≤ C := by
  unfold maxAbs? at hC
  cases hlo : d.lo? with
  | none => simp [hlo] at hC
  | some lo =>
      cases hhi : d.hi? with
      | none => simp [hlo, hhi] at hC
      | some hi =>
          simp [hlo, hhi] at hC
          cases hC
          have hlo' : lo ≤ x := hx.1 lo hlo
          have hhi' : x ≤ hi := hx.2 hi hhi
          omega


def check (α : Type) (d : IntDomain) (x : α) : Prop :=
  ∀ h : α = ℤ, d.contains (h ▸ x)

theorem check_unbounded {α : Type} (x : α) : check α unbounded x := by
  intro h
  cases h
  exact contains_unbounded x

theorem check_of_contains {d : IntDomain} {x : ℤ} (hx : d.contains x) :
    check ℤ d x := by
  intro h
  cases h
  exact hx

theorem contains_of_check {d : IntDomain} {x : ℤ} :
    check ℤ d x → d.contains x := by
  intro h
  exact h rfl

end IntDomain

/-! ### `CategoryDomain`

A categorical constraint: the value must be drawn from an
explicit finite set with no duplicates. Used by
`ValueDomainSpec.categorical` for kind-tagged categorical domains. -/

@[python_passthrough "categories"]
structure CategoryDomain (α : Type) where
  categories : List α
  nodup : categories.Nodup

/-! ### `ValueKind` / `ValueDomainSpec` / `ValueDomain`

Cell-level kind tag and the corresponding spec union. Shared between
`PrivSeries` (single column) and `PrivDataFrame` (column list, via
`ProdDomain = List ValueDomain` defined in `PrivTerm/DataFrame.lean`). -/

/-- Raw cell kinds for DataFrame/Series payloads. These match
    pandas/numpy fixed-width semantics: `.int64` = signed 64-bit,
    `.uint64` = unsigned 64-bit, `.bool` = Bool. Mathematical
    `ℤ`/`ℕ` values live separately in `privInt`/`privNat`. -/
inductive ValueKind where
  | int64
  | uint64
  | bool
  | string
  | float64
  deriving DecidableEq

-- NB: Lean's `ParametricAttribute` (under `@[python_ctor]`) cannot
-- attach to stdlib decls like `Option.some` / `Option.none`. To
-- enable generic `Option`/`Result` value-position match lowering for
-- stdlib ctors, switch the `python_ctor` storage to a
-- `SimplePersistentEnvExtension` keyed by `Name` so any decl —
-- including stdlib — can be registered. Tracked as next-step work
-- alongside kind-indexed `ValueDomainSpec.categorical` annotation.

attribute [python_class_ref "int64"]   ValueKind.int64
attribute [python_class_ref "uint64"]  ValueKind.uint64
attribute [python_class_ref "bool"]    ValueKind.bool
attribute [python_class_ref "string"]  ValueKind.string
attribute [python_class_ref "float64"] ValueKind.float64

/-- `.float64` denotes the `UInt64` **IEEE 754 bit pattern** of the
    runtime binary64 cell, not Lean `Float` itself: `Float` has no
    `DecidableEq` and no `ofBits/toBits` round-trip lemmas, so the
    bits view is the only representation that keeps the kind-generic
    machinery (`mkValue`/`fromValue` round-trips, `RawValue`'s derived
    equality) proof-clean. Float *semantics* enter pointwise via the
    identity representation bridges `floatOfBits` / `floatBits`
    (the Python runtime value is the plain float throughout). -/
def ValueKind.denote : ValueKind → Type
  | .int64 => Int64
  | .uint64 => UInt64
  | .bool => Bool
  | .string => String
  | .float64 => UInt64

instance : DecidableEq (ValueKind.denote .float64) := inferInstanceAs (DecidableEq UInt64)

instance : DecidableEq (ValueKind.denote .int64) := inferInstanceAs (DecidableEq Int64)
instance : DecidableEq (ValueKind.denote .uint64) := inferInstanceAs (DecidableEq UInt64)
instance : DecidableEq (ValueKind.denote .bool) := inferInstanceAs (DecidableEq Bool)
instance : DecidableEq (ValueKind.denote .string) := inferInstanceAs (DecidableEq String)

/-- Domain for float64 columns: a closed `[lo, hi]` interval. Verified
    bounding operations establish this metadata so downstream aggregates
    can derive sensitivity from the bounded value. Validity (finite
    endpoints, `lo ≤ hi`) is enforced by rule guards at construction sites
    rather than as a struct invariant, allowing the representation to be
    defined before `SeriesPrim` / `floatOfBits`. -/
structure FloatDomain where
  lo : Float
  hi : Float

namespace FloatDomain

def interval (lo hi : Float) : FloatDomain where
  lo := lo
  hi := hi

/-- Cell membership: `d.contains b` iff the IEEE-bits cell `b` decodes
    to a `Float` in `[d.lo, d.hi]`. The nested comparisons are intentionally
    written in the same order as the finite clip model: Lean's core `Float`
    has decidable comparisons but no LinearOrder lemmas, while this form is
    propositionally proof-friendly and has the same IEEE result. NaN still
    fails the first comparison. -/
def contains (d : FloatDomain) (b : UInt64) : Prop :=
  if d.lo ≤ Float.ofBits b then
    if Float.ofBits b ≤ d.hi then True else False
  else
    False

end FloatDomain

inductive ValueDomainSpec : ValueKind → Type where
  | any : {k : ValueKind} → ValueDomainSpec k
  | intRange : IntDomain → ValueDomainSpec .int64
  | categorical : {k : ValueKind} → CategoryDomain k.denote → ValueDomainSpec k
  /-- Float-kind bounded domain: cells lie in `[lo, hi]`. -/
  | floatRange : FloatDomain → ValueDomainSpec .float64

-- Python class mappings for `lowerMatcherExprIR?`. Two are
-- kind-clean and registrable as-is:
--   `.any` — Python uses a single `IntAny` class for every kind
--     (template `def any() -> IntAny`), so kind-agnostic mapping is
--     correct.
--   `.intRange` — only valid for `.int64` (Lean type discipline).
-- `.categorical` is kind-dependent (`IntCategorical` for int64/uint64
-- via `intCategorical`/`uintCategorical` template helpers,
-- `BoolCategorical` for bool, `StringCategorical` for string); generic
-- lowering therefore needs a kind-aware constructor table. Value-position
-- `ValueDomainSpec` matches that include the `.categorical` arm use the
-- registered per-kind constructors below or fall through to explicit
-- primitive helpers.
attribute [python_ctor "IntAny"]                ValueDomainSpec.any
attribute [python_ctor "IntRange" "interval"]   ValueDomainSpec.intRange
attribute [python_ctor "FloatRange" "interval"] ValueDomainSpec.floatRange

-- Kind-dependent `.categorical` rendering. The Python runtime has two
-- categorical classes (`IntCategorical` covers both int64 and uint64
-- per the `intCategorical` / `uintCategorical` template helpers,
-- `BoolCategorical` covers bool, `StringCategorical` covers string,
-- `FloatCategorical` covers float64), so `register_python_ctor_at`
-- supplies one entry per `ValueKind` value. `lowerMatcherExprIR?`
-- consults the discriminant's first type argument's head Name when
-- picking the spec.
register_python_ctor_at ValueKind.int64
  PrivJail.ValueDomainSpec.categorical "IntCategorical" "cats"
register_python_ctor_at ValueKind.uint64
  PrivJail.ValueDomainSpec.categorical "IntCategorical" "cats"
register_python_ctor_at ValueKind.bool
  PrivJail.ValueDomainSpec.categorical "BoolCategorical" "cats"
register_python_ctor_at ValueKind.string
  PrivJail.ValueDomainSpec.categorical "StringCategorical" "cats"
register_python_ctor_at ValueKind.float64
  PrivJail.ValueDomainSpec.categorical "FloatCategorical" "cats"

namespace ValueDomainSpec

/-- Per-cell value check, dispatched on the kind. For `.int64`, the cell
    is bridged to its mathematical `ℤ` value via `Int64.toInt` so the
    `IntDomain` predicate (defined over `ℤ`) applies directly. -/
def check : {k : ValueKind} → ValueDomainSpec k → k.denote → Prop
  | _, .any, _ => True
  | _, .intRange d, x => d.contains x.toInt
  | _, .categorical c, x => x ∈ c.categories
  | _, .floatRange d, x => d.contains x


end ValueDomainSpec

/-- Flat tagged union of per-component domain entries. One constructor
    per supported `ValueKind` carries its kind-specific specification,
    so dispatch exposes that specification without dependent casts. -/
inductive ValueDomain where
  | int64   (s : ValueDomainSpec .int64)   : ValueDomain
  | nullableInt64   (s : ValueDomainSpec .int64)   : ValueDomain
  | uint64  (s : ValueDomainSpec .uint64)  : ValueDomain
  | nullableUInt64  (s : ValueDomainSpec .uint64)  : ValueDomain
  | bool    (s : ValueDomainSpec .bool)    : ValueDomain
  | nullableBool    (s : ValueDomainSpec .bool)    : ValueDomain
  | string  (s : ValueDomainSpec .string)  : ValueDomain
  | nullableString  (s : ValueDomainSpec .string)  : ValueDomain
  | float64 (s : ValueDomainSpec .float64) : ValueDomain
  | nullableFloat64 (s : ValueDomainSpec .float64) : ValueDomain

attribute [python_ctor "int64"   "spec"] ValueDomain.int64
attribute [python_ctor "nullableInt64"   "spec"] ValueDomain.nullableInt64
attribute [python_ctor "uint64"  "spec"] ValueDomain.uint64
attribute [python_ctor "nullableUInt64"  "spec"] ValueDomain.nullableUInt64
attribute [python_ctor "bool"    "spec"] ValueDomain.bool
attribute [python_ctor "nullableBool"    "spec"] ValueDomain.nullableBool
attribute [python_ctor "string"  "spec"] ValueDomain.string
attribute [python_ctor "nullableString"  "spec"] ValueDomain.nullableString
attribute [python_ctor "float64" "spec"] ValueDomain.float64
attribute [python_ctor "nullableFloat64" "spec"] ValueDomain.nullableFloat64

namespace ValueDomain

/-- The `ValueKind` tag of an entry. -/
@[reducible] def kind : ValueDomain → ValueKind
  | .int64 _ => .int64
  | .nullableInt64 _ => .int64
  | .uint64 _ => .uint64
  | .nullableUInt64 _ => .uint64
  | .bool _ => .bool
  | .nullableBool _ => .bool
  | .string _ => .string
  | .nullableString _ => .string
  | .float64 _ => .float64
  | .nullableFloat64 _ => .float64

/-- Per-entry value check, dispatched on the kind. -/
def check : (d : ValueDomain) → d.kind.denote → Prop
  | .int64 s, n => s.check n
  | .nullableInt64 s, n => s.check n
  | .uint64 s, n => s.check n
  | .nullableUInt64 s, n => s.check n
  | .bool s, b => s.check b
  | .nullableBool s, b => s.check b
  | .string s, x => s.check x
  | .nullableString s, x => s.check x
  | .float64 s, f => s.check f
  | .nullableFloat64 s, f => s.check f

/-- `Some C` if the domain is a bounded int range with `maxAbs? = some C`.
    `None` for unbounded / categorical / non-int kinds. Used by sum-style
    rules to derive a per-element abs-bound for the privacy bound. -/
@[python_helper]
def intMaxAbs? : ValueDomain → Option ℕ
  | .int64 (.intRange d) => d.maxAbs?
  | _ => none

theorem intMaxAbs?_eq_some {dom : ValueDomain} {C : ℕ}
    (h : dom.intMaxAbs? = some C) :
    ∃ d : IntDomain, dom = .int64 (.intRange d) ∧ d.maxAbs? = some C := by
  cases dom with
  | int64 s =>
      cases s with
      | any => simp [ValueDomain.intMaxAbs?] at h
      | intRange d => exact ⟨d, rfl, h⟩
      | categorical _ => simp [ValueDomain.intMaxAbs?] at h
  | nullableInt64 _ => simp [ValueDomain.intMaxAbs?] at h
  | uint64 _ => simp [ValueDomain.intMaxAbs?] at h
  | nullableUInt64 _ => simp [ValueDomain.intMaxAbs?] at h
  | bool _ => simp [ValueDomain.intMaxAbs?] at h
  | nullableBool _ => simp [ValueDomain.intMaxAbs?] at h
  | string _ => simp [ValueDomain.intMaxAbs?] at h
  | nullableString _ => simp [ValueDomain.intMaxAbs?] at h
  | float64 _ => simp [ValueDomain.intMaxAbs?] at h
  | nullableFloat64 _ => simp [ValueDomain.intMaxAbs?] at h

end ValueDomain

/-- Shared "record count is bounded by `maxRecords`" predicate. Used by
    `PrivDataFrame.SizeValid` (rows), `PrivSeries.SizeValid` (raw
    values), `PrivNDArray.SizeValid` (records along bottom axis),
    and `DBSpec.ValidInput` (DataFrame input-side declaration).
    Polymorphic in the record element type so each term family can
    share the same match shape. -/
@[reducible] def recordsCappedBy {α : Type} : Option ℕ → List α → Prop
  | none, _ => True
  | some N, xs => xs.length ≤ N

/-- Transport `recordsCappedBy` under a length-`≤` proof. The common
    case for record-preserving / record-restricting rules' size
    proofs: input has `recordsCappedBy M xs`, output records are a
    subset (length ≤ xs.length), so output has `recordsCappedBy M ys`. -/
theorem recordsCappedBy_of_length_le {α β : Type} {M : Option ℕ}
    {xs : List α} {ys : List β}
    (h : recordsCappedBy M xs) (hlen : ys.length ≤ xs.length) :
    recordsCappedBy M ys := by
  cases M with
  | none => trivial
  | some N =>
    change ys.length ≤ N
    change xs.length ≤ N at h
    omega

/-- Specialisation for record-count-preserving rules: when output
    records have the same length as input records, transport
    `recordsCappedBy` directly. -/
theorem recordsCappedBy_of_length_eq {α β : Type} {M : Option ℕ}
    {xs : List α} {ys : List β}
    (h : recordsCappedBy M xs) (hlen : ys.length = xs.length) :
    recordsCappedBy M ys :=
  recordsCappedBy_of_length_le h (le_of_eq hlen)

/-- Iff form of `recordsCappedBy_of_length_eq` — used in rule
    `metadata_sound.size` proofs where the goal is the output's cap
    and the hypothesis is the input's cap. -/
theorem recordsCappedBy_iff_length_eq {α β : Type} {M : Option ℕ}
    {xs : List α} {ys : List β}
    (hlen : ys.length = xs.length) :
    recordsCappedBy M ys ↔ recordsCappedBy M xs := by
  cases M with
  | none => simp [recordsCappedBy]
  | some N =>
    change ys.length ≤ N ↔ xs.length ≤ N
    rw [hlen]

end PrivJail
