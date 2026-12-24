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
import PrivJail.Metric.List
import PrivJail.Raw.Pandas
import PrivJail.Result
import PrivJail.PrivTerm.Common
import PrivJail.PrivTerm.DataFrame

/-! ### `PrivSeries` — privacy-tracked single column

Mirrors Pandas's runtime-`dtype` Series: the column kind lives in
`RawSeriesValues` (a tagged union); the per-element domain lives in a flat
`ValueDomain`. This module also hosts:

- `ValueDomain.checkColumn` — privacy-side per-column domain check.
- `ValueDomain.int?` — projector for arithmetic rules that need
  `IntDomain` access without re-pattern-matching.
- `ValueKind` bridge helpers (`mkColumn` / `payload` / `mkDomain` /
  `domainSpec` / `mkValue` / `fromValue` / `liftProj`) used by generic
  rule helpers to wrap/unwrap kind-indexed payloads. -/

namespace PrivJail

/-- Privacy granularity for a Series.

    - `.row` — adjacency is ordinary LCS over the value stream.
    - `.user maxFreq` — the values are user identifiers themselves, so
      adjacency is a user-batch edit over equal values. A Series has no
      key-column index; the value is the key. -/
inductive SeriesPrivacyUnit where
  | row
  | user (maxFreq : Option ℕ)
  deriving DecidableEq, Repr

attribute [python_ctor "row"] SeriesPrivacyUnit.row
attribute [python_ctor "series_user" "maxFreqOption"] SeriesPrivacyUnit.user
attribute [python_structural_eq] SeriesPrivacyUnit

/-- Privacy-tracked Series (single column). The value is a pandas-shaped
    `RawSeries` (a `RawSeriesValues` payload plus `index` row labels and an
    optional `name`); the per-element domain is a flat `ValueDomain` —
    mirrors Pandas's runtime-`dtype` Series so column projection can
    be a single kind-unaware rule.

    `value` is a full `RawSeries`, **not** the bare `RawSeriesValues`
    payload. The pandas `index` and `name` carried by the inner
    `RawSeries` are **runtime metadata only**. The
    privacy-layer relations (`ControlRel`, `BoundRel`, `OutputBounded`,
    `MetadataComponent.DomainValid`, `MetadataComponent.SizeValid`, `RecordCap.records`) deliberately
    ignore them — a rule that tries to project `value.index` as a
    `.pub` output cannot prove `control_sound` because
    `PrivSeries.ControlRel` does not compare index/name.

    `bound` is an optional standalone sensitivity bound under `unit`;
    `none` retains source provenance without asserting a standalone bound.
    `maxRecords` is an optional public upper bound on the value count. -/
@[python_private_fields "value" "domain" "align" "bound" "unit" "maxRecords"]
structure PrivSeries where
  value : RawSeries
  domain : ValueDomain
  align : AlignTag
  bound : Option ℕ
  unit : SeriesPrivacyUnit := .row
  maxRecords : Option ℕ

/-! ### `PrivSeries.bound` semantics: Optional standalone bound

The two helpers below project `PrivSeries.bound : Option ℕ` for
consumers that need a finite numeric bound:

- `PrivSeries.boundOpt` — row-LCS-only view.  Equal to
  `v.bound` for row-level Series and `none` for user-level Series, whose
  bound is measured by the user-value metric rather than row LCS.
- `PrivSeries.finiteBound` — `requireBound`-style projection into a
  `Result`.  Returns `.ok n` when `v.boundOpt = some n`, or
  `.error .domainUnbounded` when `v.boundOpt = none`.  Finite-sensitivity
  rules (`sumInt64SeriesRule`, `valueCountsSeriesRule`, …) match on the
  `Result` so that provenance-only Series are rejected at apply time
  with a clear error. -/

/-- Row-LCS view of a Series bound.  User-level Series keep
    `bound` as their user-value metric bound, but finite row-LCS
    consumers must reject them until an explicit bridge converts the
    metric. -/
@[reducible, python_helper] def PrivSeries.boundOpt (v : PrivSeries) :
    Option ℕ :=
  match v.unit with
  | .row => v.bound
  | .user _ => none

/-- `requireBound`-style projection of `PrivSeries.bound` into a
    `Result`.  Returns `.error .domainUnbounded` when `v.boundOpt = none`
    (including user-level Series, whose `bound` is not a row-LCS bound);
    finite-sensitivity rules consume
    `.ok n` only via `match v.finiteBound with | .ok n => ... | .error e => ...`. -/
@[reducible, python_helper] def PrivSeries.finiteBound (v : PrivSeries) :
    Result PrivJailError ℕ :=
  requireBound v.boundOpt

/-! ### Domain ↔ raw bridges (Series side)

These predicates connect the `Domain`-side `ValueDomain` with the
`RawSeriesValues` payload. They live in `PrivTerm/Series.lean` (not in
`RawDataFrame.lean`) because they are privacy-side notions — the raw
files only contain pandas/numpy-style ADTs and pure operations. -/

/-- Per-value domain check for a `Series`: the column kind must match
    the domain kind, and every element must satisfy the spec. Kind
    mismatch yields `False`. Used by `MetadataComponent.DomainValid` for `privSeries`. -/
def ValueDomain.checkColumn (domain : ValueDomain) (value : RawSeriesValues) : Prop :=
  match domain, value with
  | .int64 s, .int64 xs => ∀ x ∈ xs, s.check x
  | .nullableInt64 s, .nullableInt64 xs => ∀ x ∈ xs, ∀ y, x = some y → s.check y
  | .uint64 s, .uint64 xs => ∀ x ∈ xs, s.check x
  | .nullableUInt64 s, .nullableUInt64 xs => ∀ x ∈ xs, ∀ y, x = some y → s.check y
  | .bool s, .bool xs => ∀ x ∈ xs, s.check x
  | .nullableBool s, .nullableBool xs => ∀ x ∈ xs, ∀ y, x = some y → s.check y
  | .string s, .string xs => ∀ x ∈ xs, s.check x
  | .nullableString s, .nullableString xs => ∀ x ∈ xs, ∀ y, x = some y → s.check y
  | .float64 s, .float64 xs => ∀ x ∈ xs, s.check x
  | .nullableFloat64 s, .nullableFloat64 xs => ∀ x ∈ xs, ∀ y, x = some y → s.check y
  | _, _ => False

namespace ValueDomain

/-- Extract the int-specific spec if this entry is `.int64`. -/
def int? : ValueDomain → Option (ValueDomainSpec .int64)
  | .int64 s => some s
  | _ => none

def nullableInt? : ValueDomain → Option (ValueDomainSpec .int64)
  | .nullableInt64 s => some s
  | _ => none

end ValueDomain

/-! ### `PrivSeries` metadata semantics

`RawSeries.Valid` is the raw correspondence invariant: an empty stored index
denotes pandas' implicit `RangeIndex`, while an explicit index labels every
stored value. The privacy-side shape component carries that same invariant;
the remaining metadata components track value domains and record bounds. -/

@[reducible] def PrivSeries.ShapeValid (v : PrivSeries) : Prop :=
  RawSeries.Valid v.value

@[reducible] def PrivSeries.DomainValid (v : PrivSeries) : Prop :=
  ValueDomain.checkColumn v.domain v.value.values

/-- public record-count upper bound for the series.
    Mirrors `PrivDataFrame.SizeValid`. -/
@[reducible] def PrivSeries.SizeValid (v : PrivSeries) : Prop :=
  recordsCappedBy v.maxRecords v.value.toRawValues

/-- Finiteness of float cells (vacuous for non-float kinds): the
    validity-tracked float cells must be finite. Established at
    `loadDB` / array creation and preserved by every float rule; NaN/Inf
    never enter a validity-tracked float column. -/
def RawSeriesValues.AllFinite : RawSeriesValues → Prop
  | .float64 xs => ∀ b ∈ xs, (floatOfBits b).isFinite = true
  | .nullableFloat64 xs => ∀ b ∈ xs, ∀ y, b = some y → (floatOfBits y).isFinite = true
  | _ => True

def PrivSeries.FiniteValid (v : PrivSeries) : Prop :=
  RawSeriesValues.AllFinite v.value.values

/-- Per-kind finiteness of a single cell value (real only for
    `.float64`, where the denote is the IEEE bit pattern). -/
@[reducible] def ValueKind.FiniteDenote : (k : ValueKind) → k.denote → Prop
  | .float64, b => (floatOfBits b).isFinite = true
  | .int64, _ => True
  | .uint64, _ => True
  | .bool, _ => True
  | .string, _ => True

/-- Bundled one-run metadata validity for `PrivSeries`.
    It combines the series' shape, domain, size, and float-finiteness
    invariants so rule authors can write a single `metadata_sound` proof.

    Per-component meaning:
    - `shape`: `RawSeries.Valid v.value`; an empty stored index denotes
      pandas' implicit `RangeIndex`, otherwise index and values lengths agree.
    - `domain`: `ValueDomain.checkColumn v.domain v.value.values` — every
      cell in the column lies in the declared `ValueDomain`.
    - `size`: `recordsCappedBy v.maxRecords v.value.toRawValues` — when
      `maxRecords` is set, it upper-bounds the number of cells.
    - `finite`: every stored float cell is finite; it is vacuous for other
      value kinds. -/
structure PrivSeries.MetadataValid (v : PrivSeries) : Prop where
  shape  : PrivSeries.ShapeValid v
  domain : PrivSeries.DomainValid v
  size   : PrivSeries.SizeValid v
  finite : PrivSeries.FiniteValid v

@[reducible] def PrivSeries.ControlRel (v v' : PrivSeries) : Prop :=
  v.align = v'.align ∧ v.domain = v'.domain ∧ v.bound = v'.bound ∧
  v.maxRecords = v'.maxRecords ∧ v.unit = v'.unit

namespace PrivSeries.ControlRel

/-- `ControlRel` says the two `align` ids agree. -/
theorem align_eq {v v' : PrivSeries} (h : PrivSeries.ControlRel v v') :
    v.align = v'.align := h.1

/-- `ControlRel` says the two `domain` fields agree. -/
theorem domain_eq {v v' : PrivSeries} (h : PrivSeries.ControlRel v v') :
    v.domain = v'.domain := h.2.1

/-- `ControlRel` says the two `bound` fields agree. -/
theorem bound_eq {v v' : PrivSeries} (h : PrivSeries.ControlRel v v') :
    v.bound = v'.bound := h.2.2.1

/-- `ControlRel` says the two `maxRecords` fields agree. -/
theorem maxRecords_eq {v v' : PrivSeries} (h : PrivSeries.ControlRel v v') :
    v.maxRecords = v'.maxRecords := h.2.2.2.1

/-- `ControlRel` says the two `unit` fields agree. -/
theorem unit_eq {v v' : PrivSeries} (h : PrivSeries.ControlRel v v') :
    v.unit = v'.unit := h.2.2.2.2

/-- `ControlRel` preserves the row-LCS-bound view consumed by
    row-level finite-sensitivity rules. -/
theorem boundOpt_eq {v v' : PrivSeries} (h : PrivSeries.ControlRel v v') :
    v.boundOpt = v'.boundOpt := by
  unfold PrivSeries.boundOpt
  rw [bound_eq h, unit_eq h]

end PrivSeries.ControlRel

theorem PrivSeries.finiteBound_eq_of_bound_unit {s s' : PrivSeries}
    (hb : s.bound = s'.bound) (hu : s.unit = s'.unit) :
    s'.finiteBound = s.finiteBound := by
  simp [PrivSeries.finiteBound, PrivSeries.boundOpt, ← hb, ← hu]

theorem PrivSeries.unit_eq_row_of_finiteBound_ok {s : PrivSeries} {B : ℕ}
    (h : s.finiteBound = .ok B) :
    s.unit = .row := by
  cases hu : s.unit with
  | row => rfl
  | user maxFreq =>
      simp [PrivSeries.finiteBound, PrivSeries.boundOpt, hu, requireBound] at h

theorem PrivSeries.bound_eq_some_of_finiteBound_ok {s : PrivSeries} {B : ℕ}
    (h : s.finiteBound = .ok B) :
    s.bound = some B := by
  have hu := PrivSeries.unit_eq_row_of_finiteBound_ok h
  cases hb : s.bound with
  | none =>
      simp [PrivSeries.finiteBound, PrivSeries.boundOpt, hu, hb, requireBound] at h
  | some n =>
      have hn : n = B := by
        simpa [PrivSeries.finiteBound, PrivSeries.boundOpt, hu, hb, requireBound] using h
      simp [hn]

/-- Encode a Series value stream as singleton rows so the existing
    user-batch row metric can be reused for "the value is the user id". -/
@[reducible] def RawValues.singletonRows (xs : List RawValue) : List RawRow :=
  xs.map (fun v => [v])

@[simp] theorem RawValues.singletonRows_filterMap_userKey_zero
    (xs : List RawValue) :
    (RawValues.singletonRows xs).filterMap (RawRow.userKey 0) = xs := by
  induction xs with
  | nil => rfl
  | cons value xs ih =>
      simp [RawRow.userKey]

/-- The singleton-row presentation and the generic user-id path metric are
isometric. The forward map wraps each value in a
singleton row; `filterMap userKey` is a path-nonexpansive retraction. -/
theorem Metric.userBatchRows_singletonRows_eq_userBatchBy_values
    (xs ys : List RawValue) :
    (Metric.userBatchRows 0).dist
        (RawValues.singletonRows xs) (RawValues.singletonRows ys) =
      (Metric.userBatchBy (fun value : RawValue => some value)).dist xs ys := by
  apply Nat.le_antisymm
  · simpa [Metric.userBatchRows, RawValues.singletonRows, RawRow.userKey] using
      (Metric.userBatchBy_map_le
        (fun value : RawValue => some value) (RawRow.userKey 0)
        (fun value : RawValue => [value])
        (by intro value; rfl) xs ys)
  · have h := Metric.userBatchBy_filterMap_userId_le (RawRow.userKey 0)
      (RawValues.singletonRows xs) (RawValues.singletonRows ys)
    rw [RawValues.singletonRows_filterMap_userKey_zero,
      RawValues.singletonRows_filterMap_userKey_zero] at h
    simpa [Metric.userBatchRows] using h

/-- Total row representation of a possibly-missing user key.

    A present key becomes a singleton row; an absent key becomes the empty
    row.  Consequently column `0` of the result is definitionally the same
    `Option RawValue` as column `key` of the input.  This total map is used
    only by the metric proof.  Extracted typed column accessors still require
    `KeyValueValid` on the concrete endpoint rows before their result can be
    identified with this map. -/
@[reducible] def RawRow.userKeySingleton (key : ℕ) (row : RawRow) : RawRow :=
  match RawRow.userKey key row with
  | some value => [value]
  | none => []

@[simp] theorem RawRow.userKey_zero_userKeySingleton (key : ℕ)
    (row : RawRow) :
    RawRow.userKey 0 (RawRow.userKeySingleton key row) =
      RawRow.userKey key row := by
  cases h : row[key]? <;>
    simp [RawRow.userKeySingleton, RawRow.userKey, h]

/-- Endpoint validity needed to identify a typed column accessor with the
    DataFrame's raw user-key cell.  It deliberately quantifies over one
    concrete row rather than asserting correctness of a defaulting accessor
    on every `RawRow`. -/
@[reducible] def RawRow.KeyValueValid (key : ℕ)
    (project : RawRow → RawValue) (row : RawRow) : Prop :=
  RawRow.userKey key row = some (project row)

theorem RawValues.singletonRows_map_eq_userKeySingletons
    (key : ℕ) (project : RawRow → RawValue) (rows : List RawRow)
    (hvalid : ∀ row ∈ rows, RawRow.KeyValueValid key project row) :
    RawValues.singletonRows (rows.map project) =
      rows.map (RawRow.userKeySingleton key) := by
  induction rows with
  | nil => rfl
  | cons row rows ih =>
      have hrow := hvalid row (by simp)
      have htail : ∀ r ∈ rows, RawRow.KeyValueValid key project r := by
        intro r hr
        exact hvalid r (by simp [hr])
      have iht := ih htail
      unfold RawValues.singletonRows at iht ⊢
      simp only [List.map_cons]
      rw [iht]
      change row[key]? = some (project row) at hrow
      simp [RawRow.userKeySingleton, RawRow.userKey, hrow]

/-- User-batch metric over a Series value stream. Values themselves are
user identifiers, so this is the generic user-id path metric specialized to
`some`. `userBatchRows_singletonRows_eq_userBatchBy_values` proves equality
with the original singleton-row presentation. -/
noncomputable def Metric.userBatchValues : Metric (List RawValue) :=
  Metric.userBatchBy (fun value : RawValue => some value)

/-- Projecting a well-formed user-key column to a user-id value stream is
    1-Lipschitz from row user-batch adjacency to value user-batch adjacency.

    The only accessor premise is endpoint-local `KeyValueValid`.  The metric
    step itself uses the total `userKeySingleton` map, whose key correspondence
    holds for every raw row, including malformed/missing rows. -/
theorem Metric.userBatchValues_map_le_userBatchRows_of_keyValueValid
    (key : ℕ) (project : RawRow → RawValue)
    (rows rows' : List RawRow)
    (hvalid : ∀ row ∈ rows, RawRow.KeyValueValid key project row)
    (hvalid' : ∀ row ∈ rows', RawRow.KeyValueValid key project row) :
    Metric.userBatchValues.dist (rows.map project) (rows'.map project) ≤
      (Metric.userBatchRows key).dist rows rows' := by
  change (Metric.userBatchBy (fun value : RawValue => some value)).dist
      (rows.map project) (rows'.map project) ≤
    (Metric.userBatchRows key).dist rows rows'
  rw [← Metric.userBatchRows_singletonRows_eq_userBatchBy_values]
  rw [RawValues.singletonRows_map_eq_userKeySingletons key project rows hvalid,
    RawValues.singletonRows_map_eq_userKeySingletons key project rows' hvalid']
  exact userBatchRows_map_srcKey_le key 0
    (RawRow.userKeySingleton key)
    (RawRow.userKey_zero_userKeySingleton key) rows rows'

@[reducible] def RawValues.singletonRowPred
    (p : RawValue → Bool) : RawRow → Bool
  | [v] => p v
  | _ => false

theorem RawValues.singletonRows_filter (p : RawValue → Bool)
    (xs : List RawValue) :
    RawValues.singletonRows (xs.filter p) =
      (RawValues.singletonRows xs).filter (RawValues.singletonRowPred p) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      by_cases hp : p x = true
      · simp [RawValues.singletonRows, RawValues.singletonRowPred, hp, ih]
      · have hpFalse : p x = false := Bool.eq_false_of_not_eq_true hp
        simp [RawValues.singletonRows, RawValues.singletonRowPred, hpFalse, ih]

theorem Metric.userBatchValues_filter_nonexp :
    Metric.FilterNonexp Metric.userBatchValues := by
  intro p xs ys
  change (Metric.userBatchBy (fun value : RawValue => some value)).dist
      (xs.filter p) (ys.filter p) ≤
    (Metric.userBatchBy (fun value : RawValue => some value)).dist xs ys
  rw [← Metric.userBatchRows_singletonRows_eq_userBatchBy_values,
    ← Metric.userBatchRows_singletonRows_eq_userBatchBy_values]
  rw [RawValues.singletonRows_filter p xs,
    RawValues.singletonRows_filter p ys]
  exact userBatchRows_filter_le 0 (RawValues.singletonRowPred p)
    (RawValues.singletonRows xs) (RawValues.singletonRows ys)

/-- DB-free observed bound relation for `PrivSeries`. The LCS distance
    on the unwrapped raw values is at most `v.bound`, and the tracked
    bounds agree. Source/alignment provenance lives at the env level
    in `RecordSourceInv` (with `PairwiseRecordSourceInv` as the derived
    pairwise view consumed by rule `bound_sound` proofs). -/
@[reducible] def PrivSeries.BoundRel (v v' : PrivSeries) : Prop :=
  v.bound = v'.bound ∧
  match v.unit, v.bound with
  | .row, some n => Metric.lcs.dist v.value.toRawValues v'.value.toRawValues ≤ n
  | .row, none => True
  | .user _, some n =>
      Metric.userBatchValues.dist v.value.toRawValues v'.value.toRawValues ≤ n
  | .user _, none => True

@[reducible] def PrivSeries.OutputBounded (v v' : PrivSeries) : Prop :=
  match v.unit, v.bound with
  | .row, some n => Metric.lcs.dist v.value.toRawValues v'.value.toRawValues ≤ n
  | .row, none => True
  | .user _, some n =>
      Metric.userBatchValues.dist v.value.toRawValues v'.value.toRawValues ≤ n
  | .user _, none => True

/-- Extract the row-LCS part of `BoundRel` in the exact form expected by
    rules that consume `PrivSeries.boundOpt`. User-level Series have
    `boundOpt = none`, so no row-LCS fact is exposed for them. -/
theorem PrivSeries.boundRel_lcs_dist_le_boundOpt {v v' : PrivSeries}
    (h : PrivSeries.BoundRel v v') :
    match v.boundOpt with
    | some n => Metric.lcs.dist v.value.toRawValues v'.value.toRawValues ≤ n
    | none => True := by
  cases hunit : v.unit <;> cases hb : v.bound <;>
    simp [PrivSeries.BoundRel, PrivSeries.boundOpt, hunit, hb] at h ⊢
  exact h.2

/-! ### Kind-indexed bridge functions on `ValueKind`

`PrivSeries.value : RawSeriesValues` and `PrivSeries.domain : ValueDomain` are
runtime tagged unions over the three supported element kinds
(`.int` / `.nat` / `.bool`). For generic rule helpers we need to
wrap/unwrap a `List k.denote` into/from a `RawSeriesValues` and the
corresponding `ValueDomainSpec k` into/from a `ValueDomain`, indexed
by the kind tag `k`.

A typeclass over the element type α was the first attempt; it fell
to the difficulty that `α` and `k.denote` need to unify inside the
class body. Since every supported kind has exactly one valid bridge
anyway, plain functions parameterised by `k : ValueKind` are
simpler and more direct. -/

namespace ValueKind

/-- Wrap a list of `k.denote` into a `RawSeriesValues`. -/
def mkColumn : (k : ValueKind) → List k.denote → RawSeriesValues
  | .int64, xs => .int64 xs
  | .uint64, xs => .uint64 xs
  | .bool, xs => .bool xs
  | .string, xs => .string xs
  | .float64, xs => .float64 xs

/-- Wrap a kind-specific spec into a `ValueDomain`. -/
def mkDomain : (k : ValueKind) → ValueDomainSpec k → ValueDomain
  | .int64, s => .int64 s
  | .uint64, s => .uint64 s
  | .bool, s => .bool s
  | .string, s => .string s
  | .float64, s => .float64 s

/-- Wrap a kind-specific spec into a nullable `ValueDomain`. Non-null rules
    intentionally do not consume this through
    `domainSpec`; nullable-aware rules must ask for it explicitly. -/
def mkNullableDomain : (k : ValueKind) → ValueDomainSpec k → ValueDomain
  | .int64, s => .nullableInt64 s
  | .uint64, s => .nullableUInt64 s
  | .bool, s => .nullableBool s
  | .string, s => .nullableString s
  | .float64, s => .nullableFloat64 s

/-- Python-facing generic domain constructor for executable Series helpers.
    Extraction selects the ordinary Python domain constructor from the
    explicit `ValueKind` argument. -/
def directMkDomain : (k : ValueKind) → ValueDomainSpec k → ValueDomain
  | .int64, s => .int64 s
  | .uint64, s => .uint64 s
  | .bool, s => .bool s
  | .string, s => .string s
  | .float64, s => .float64 s

@[simp] theorem directMkDomain_eq_mkDomain
    (k : ValueKind) (s : ValueDomainSpec k) :
    directMkDomain k s = k.mkDomain s := by
  cases k <;> rfl

/-- Extract the payload list from a `RawSeriesValues`. Returns `[]` if the
    column's kind doesn't match `k` (unreachable under `MetadataComponent.DomainValid`). -/
def payload : (k : ValueKind) → RawSeriesValues → List k.denote
  | .int64, .int64 xs => xs
  | .int64, _ => []
  | .uint64, .uint64 xs => xs
  | .uint64, _ => []
  | .bool, .bool xs => xs
  | .bool, _ => []
  | .string, .string xs => xs
  | .string, _ => []
  | .float64, .float64 xs => xs
  | .float64, _ => []

def nullablePayload : (k : ValueKind) → RawSeriesValues → List (Option k.denote)
  | .int64, .nullableInt64 xs => xs
  | .int64, .int64 xs => xs.map some
  | .int64, _ => []
  | .uint64, .nullableUInt64 xs => xs
  | .uint64, .uint64 xs => xs.map some
  | .uint64, _ => []
  | .bool, .nullableBool xs => xs
  | .bool, .bool xs => xs.map some
  | .bool, _ => []
  | .string, .nullableString xs => xs
  | .string, .string xs => xs.map some
  | .string, _ => []
  | .float64, .nullableFloat64 xs => xs
  | .float64, .float64 xs => xs.map some
  | .float64, _ => []

/-- Project the kind-specific spec out of a `ValueDomain`. Returns `none`
    if the domain's kind doesn't match `k`.

    Rendered in Python via the generic auto-unfold + multi-discriminand
    NestedPat recovery + bind-and-guard lowering: each alt's pure-enum
    `ValueKind.<k>` ctor in the pattern position becomes a `_pe{N}`
    binder paired with a `if _pe{N} is <k>` guard, so the kind-tag
    class identity is tested via Python's `case` guard syntax. The
    6-arm match thus emits a runnable structured `match` block instead
    of needing a template helper. -/
@[python_unfold]
def domainSpec : (k : ValueKind) → ValueDomain → Option (ValueDomainSpec k)
  | .int64, .int64 s => some s
  | .int64, _ => none
  | .uint64, .uint64 s => some s
  | .uint64, _ => none
  | .bool, .bool s => some s
  | .bool, _ => none
  | .string, .string s => some s
  | .string, _ => none
  | .float64, .float64 s => some s
  | .float64, _ => none

@[python_unfold]
def nullableDomainSpec : (k : ValueKind) → ValueDomain → Option (ValueDomainSpec k)
  | .int64, .nullableInt64 s => some s
  | .int64, _ => none
  | .uint64, .nullableUInt64 s => some s
  | .uint64, _ => none
  | .bool, .nullableBool s => some s
  | .bool, _ => none
  | .string, .nullableString s => some s
  | .string, _ => none
  | .float64, .nullableFloat64 s => some s
  | .float64, _ => none

@[simp] theorem payload_mkColumn (k : ValueKind) (xs : List k.denote) :
    k.payload (k.mkColumn xs) = xs := by
  cases k <;> rfl

/-- `AllFinite` of a built column follows from per-element finiteness. -/
theorem AllFinite_mkColumn {k : ValueKind} {xs : List k.denote}
    (h : ∀ x ∈ xs, k.FiniteDenote x) :
    RawSeriesValues.AllFinite (k.mkColumn xs) := by
  cases k <;> first
    | trivial

/-- Per-element finiteness of a column's payload follows from
    `AllFinite` (payload of a kind-mismatched column is `[]`, so the
    statement is vacuous there). -/
theorem finiteDenote_payload {k : ValueKind} {v : RawSeriesValues}
    (h : RawSeriesValues.AllFinite v) :
    ∀ x ∈ k.payload v, k.FiniteDenote x := by
  cases k <;> cases v <;> intro x hx <;> first
    | trivial
    | exact h x hx


@[simp] theorem domainSpec_mkDomain (k : ValueKind) (s : ValueDomainSpec k) :
    k.domainSpec (k.mkDomain s) = some s := by
  cases k <;> rfl

@[simp] theorem mkColumn_payload {k : ValueKind} {value : RawSeriesValues}
    (h : ∃ xs, value = k.mkColumn xs) :
    k.mkColumn (k.payload value) = value := by
  obtain ⟨xs, hxs⟩ := h
  subst hxs
  rw [payload_mkColumn]

/-- Round-trip on the spec side: `domainSpec d = some s` implies
    `d = mkDomain s`. -/
theorem mkDomain_of_domainSpec {k : ValueKind} {d : ValueDomain}
    {s : ValueDomainSpec k} (h : k.domainSpec d = some s) :
    d = k.mkDomain s := by
  cases k <;> cases d <;> simp [domainSpec] at h <;>
    (try subst h) <;> rfl

/-- `checkColumn (mkDomain s) (mkColumn xs)` reduces to a per-element
    spec check. -/
@[simp] theorem checkColumn_mk (k : ValueKind) (s : ValueDomainSpec k)
    (xs : List k.denote) :
    ValueDomain.checkColumn (k.mkDomain s) (k.mkColumn xs) ↔
      ∀ x ∈ xs, s.check x := by
  cases k <;> exact Iff.rfl

theorem checkColumn_directMkDomain_mkColumn
    (k : ValueKind) (s : ValueDomainSpec k) (xs : List k.denote) :
    ValueDomain.checkColumn (k.directMkDomain s) (k.mkColumn xs) ↔
      ∀ x ∈ xs, s.check x := by
  rw [directMkDomain_eq_mkDomain, checkColumn_mk]

/-- When the domain has kind `k` and the value is a `mkColumn xs`,
    `checkColumn` decomposes element-wise on `xs`. -/
theorem checkColumn_mkColumn_of_domainSpec {k : ValueKind} {d : ValueDomain}
    {s : ValueDomainSpec k} (hd : k.domainSpec d = some s) (xs : List k.denote) :
    ValueDomain.checkColumn d (k.mkColumn xs) ↔ ∀ x ∈ xs, s.check x := by
  rw [mkDomain_of_domainSpec hd, checkColumn_mk]

/-- From `checkColumn d value` and `domainSpec d = some s`, extract the
    per-element check on the payload. -/
theorem check_payload_of_checkColumn {k : ValueKind} {d : ValueDomain}
    {s : ValueDomainSpec k} (hd : k.domainSpec d = some s) (value : RawSeriesValues)
    (hc : ValueDomain.checkColumn d value) :
    ∀ x ∈ k.payload value, s.check x := by
  rw [mkDomain_of_domainSpec hd] at hc
  cases k <;> cases value <;>
    first
      | (intro x hx; exact hc x hx)
      | exact (False.elim hc)

/-- Lift a single `k.denote` value into a `RawValue`. -/
def mkValue : (k : ValueKind) → k.denote → RawValue
  | .int64, n => .int64 n
  | .uint64, n => .uint64 n
  | .bool, b => .bool b
  | .string, s => .string s
  | .float64, b => .float64 b

@[simp] theorem mkValue_int64 (n : Int64) : ValueKind.mkValue .int64 n = RawValue.int64 n := rfl
@[simp] theorem mkValue_uint64 (n : UInt64) : ValueKind.mkValue .uint64 n = RawValue.uint64 n := rfl
@[simp] theorem mkValue_bool (b : Bool) : ValueKind.mkValue .bool b = RawValue.bool b := rfl
@[simp] theorem mkValue_string (s : String) : ValueKind.mkValue .string s = RawValue.string s := rfl

/-- Extract a `k.denote` value out of a `RawValue`. Returns a default if
    the tag doesn't match `k` (unreachable under `MetadataComponent.DomainValid` when the
    `RawValue` came from a `k`-kind series via `toRawValues`). -/
def fromValue : (k : ValueKind) → RawValue → k.denote
  | .int64, .int64 n => n
  | .int64, _ => (0 : Int64)
  | .uint64, .uint64 n => n
  | .uint64, _ => (0 : UInt64)
  | .bool, .bool b => b
  | .bool, _ => false
  | .string, .string s => s
  | .string, _ => ""
  | .float64, .float64 b => b
  | .float64, _ => (0 : UInt64)

@[simp] theorem fromValue_mkValue (k : ValueKind) (x : k.denote) :
    k.fromValue (k.mkValue x) = x := by cases k <;> rfl

/-- Convenience: when a list of `RawValue`s is the image of `mkValue` on
    some `kIn.denote` list, applying `fromValue` recovers that list.
    Used to bridge shared-source projections back to payloads in the
    generic binary `zipWithSeriesPrimSoundness` proof. -/
theorem map_fromValue_of_map_mkValue {DB σ : Type} (kIn : ValueKind)
    {src : DB → List σ} {proj : σ → RawValue} {D₀ : DB}
    {xs : List kIn.denote}
    (h : (src D₀).map proj = xs.map kIn.mkValue) :
    (src D₀).map (fun z => kIn.fromValue (proj z)) = xs := by
  have h2 : ((src D₀).map proj).map kIn.fromValue =
            (xs.map kIn.mkValue).map kIn.fromValue := by rw [h]
  rw [List.map_map, List.map_map] at h2
  have hid : (kIn.fromValue ∘ kIn.mkValue) = id := by
    funext x; exact kIn.fromValue_mkValue x
  rw [hid, List.map_id] at h2
  exact h2

end ValueKind

namespace List

/-- `zipWith` on the same list collapses to `map` on the diagonal. Used
    in the binary Series helper to combine shared-source projections
    into a single map. -/
theorem zipWith_self {α β : Type _} (f : α → α → β) (xs : List α) :
    xs.zipWith f xs = xs.map (fun z => f z z) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [List.zipWith, List.map]

end List

namespace ValueKind

/-- Under matching kind, `value.toRawValues` decomposes via `payload` and
    `mkValue`. The hypothesis is `value`'s kind matches `k` (via
    `domainSpec d = some s` plus the `checkColumn` linking d and value). -/
theorem value_toRawValues_eq_map_mkValue {k : ValueKind} {d : ValueDomain}
    {s : ValueDomainSpec k} (hd : k.domainSpec d = some s) (value : RawSeriesValues)
    (hc : ValueDomain.checkColumn d value) :
    value.toRawValues = (k.payload value).map k.mkValue := by
  rw [mkDomain_of_domainSpec hd] at hc
  cases k <;> cases value <;>
    first
      | rfl
      | exact (False.elim hc)

/-- `(k.mkColumn xs).toRawValues = xs.map k.mkValue`. -/
@[simp] theorem toRawValues_mkColumn (k : ValueKind) (xs : List k.denote) :
    (k.mkColumn xs).toRawValues = xs.map k.mkValue := by
  cases k <;> rfl

/-- Lift an element function `kIn.denote → kOut.denote` into a
    `RawValue → RawValue` that acts on matching-kind tags and is the
    identity elsewhere. -/
def liftProj : (kIn kOut : ValueKind) → (kIn.denote → kOut.denote) → RawValue → RawValue
  | .int64, kOut, f, .int64 n => kOut.mkValue (f n)
  | .uint64, kOut, f, .uint64 n => kOut.mkValue (f n)
  | .bool, kOut, f, .bool b => kOut.mkValue (f b)
  | .string, kOut, f, .string s => kOut.mkValue (f s)
  | .float64, kOut, f, .float64 b => kOut.mkValue (f b)
  | _, _, _, rv => rv

/-- The `mkValue` of a transformed element equals applying the lifted
    `liftProj` to the original `mkValue`. -/
@[simp] theorem liftProj_mkValue (kIn kOut : ValueKind)
    (f : kIn.denote → kOut.denote) (x : kIn.denote) :
    liftProj kIn kOut f (kIn.mkValue x) = kOut.mkValue (f x) := by
  cases kIn <;> rfl

/-- Map commutation: applying the lifted `liftProj` after the input
    `mkValue` lift equals mapping the input list by the element function
    and then `mkValue`-lifting the result. -/
theorem map_liftProj_mkValue (kIn kOut : ValueKind)
    (f : kIn.denote → kOut.denote) (xs : List kIn.denote) :
    (xs.map kIn.mkValue).map (liftProj kIn kOut f) =
      (xs.map f).map kOut.mkValue := by
  rw [List.map_map, List.map_map]
  apply List.map_congr_left
  intro x _; exact liftProj_mkValue kIn kOut f x

end ValueKind

end PrivJail
