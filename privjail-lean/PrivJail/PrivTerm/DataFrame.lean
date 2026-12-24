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
import PrivJail.Metric.UserBatch
import PrivJail.Raw.Pandas
import PrivJail.PrivTerm.Common

/-! ### `PrivDataFrame` — privacy-tracked DataFrame

This module covers:

- `HasCol` / `HasValueKind` typeclasses — row-shaped column accessors
  used by `ProdDomain.checkAt` (and `nthColRule` style rules).
- `ProdDomain = List ValueDomain` and `ProdDomain.check` — abstract
  per-row, per-component domain check.
- `DFPrivacyUnit` — privacy granularity tag (`.row` or `.user`).
- `PrivDataFrame` — privacy-tracked DataFrame struct.
- `ProdDomain.checkDataFrame` — privacy-side per-row check on the
  concrete `RawDataFrame`.
- `ValueDomain.categoricalTargets` / `ProdDomain.categoricalAt` —
  categorical-domain accessors used by group-by style rules.
- The four `PrivDataFrame` component-model predicates
  (`MetadataComponent.ShapeValid` / `MetadataComponent.DomainValid` / `ControlRel` / `BoundRel`). -/

namespace PrivJail

/-! ### `ProdDomain`, `DFPrivacyUnit`, and `PrivDataFrame` -/

/-- Ordered list of per-component domain entries. `pd[i]?` describes
    the `i`th component of a `Prod`-shaped row. Length less than the
    row arity is allowed. -/
abbrev ProdDomain := List ValueDomain

/-- Privacy granularity for a DataFrame.

    - `.row` — adjacency is a single-row LCS edit. The classical
      one-record-per-row interpretation, used by every existing rule.
    - `.user keyCol maxFreq` — adjacency is "all rows of one user"
      (a user-edit step on the ordered row list, not LCS over grouped
      blocks). `keyCol` identifies the column carrying the user id;
      `maxFreq = some k` caps each user's row count at `k`, paid as
      `bound *= k` at flatten time. `maxFreq = none` means no cap
      and prevents conversion to row-level. -/
inductive DFPrivacyUnit where
  | row
  | user (keyCol : ℕ) (maxFreq : Option ℕ)
  deriving DecidableEq, Repr

attribute [python_ctor "row"] DFPrivacyUnit.row
attribute [python_ctor "user" "keyCol" "maxFreqOption"] DFPrivacyUnit.user

/-- Privacy-tracked DataFrame: a row-major `RawDataFrame` carrying a
    per-column schema (`ProdDomain`), bound, alignment, privacy unit,
    and an optional public upper bound on the number of records
    (`maxRecords`).

    `columns` now lives inside `value : RawDataFrame`
    (`value.columns : List String`) — pandas-level column names belong
    to the raw DataFrame object. `ControlRel` compares
    `value.columns = value'.columns` (public proof-facing metadata
    still); rules that resolve column references by name read
    `v.value.columns`.

    `unit` and `maxRecords` are *public* metadata: two related runs
    must carry the same unit / record cap. `unit` selects between
    row-level and user-level adjacency for the underlying database
    metric; `maxRecords = some N` declares the publicly-known bound
    `rows.length ≤ N` used for sizing histogram / count outputs.
    `maxRecords = none` means no finite public upper bound is asserted. -/
@[python_private_fields "value" "domain" "align" "bound" "unit" "maxRecords"]
structure PrivDataFrame where
  value : RawDataFrame
  domain : ProdDomain
  align : AlignTag
  bound : ℕ
  unit : DFPrivacyUnit
  maxRecords : Option ℕ

/-! ### Column accessor typeclasses

`HasCol row i out` describes "the `i`th column of a row type `row` has
value type `out`". Used by both projection rules (e.g. `nthColRule`)
and by `ValueDomain.checkAt` to relate runtime column metadata to
concrete row types. -/

class HasCol (row : Type) (i : Nat) (out : outParam Type) where
  get : row → out

instance (priority := 1000) {α rest : Type} : HasCol (α × rest) 0 α where
  get := Prod.fst
instance {α rest out : Type} {i : Nat} [h : HasCol rest i out] :
    HasCol (α × rest) (Nat.succ i) out where
  get row := h.get row.2
instance (priority := 10) {α : Type} : HasCol α 0 α where
  get x := x

/-- Casting a `HasCol` accessor along a type equality commutes with
    applying its `.get`. Used to bridge `ProdDomain.check`'s ∀-witness
    to the specific `HasCol` instance a rule uses. -/
theorem HasCol.get_cast {row : Type} {i : Nat} {α β : Type} (h : α = β)
    (hc : HasCol row i α) (y : row) :
    (h ▸ hc).get y = h ▸ hc.get y := by
  cases h; rfl

/-! ### `ValueDomain.checkAt` and `ProdDomain`

Per-column abstract check (typeclass-driven) and the ordered list of
domain entries that drives multi-column row checks. -/

namespace ValueDomain

/-- The `i`th component of a row `x` satisfies a `ValueDomain` `d` if:
    (1) the row exposes a column at index `i` of type `d.kind.denote`
    (`Nonempty` over `HasCol`), and (2) **every** such accessor maps `x`
    to a value satisfying `d.check` (universal over `HasCol` instances).

    The `∀ h` form is stronger than `∃ h`, but it lets any consumer
    rule plug in its own `[hc : HasCol …]` instance directly — closing
    the soundness gap that the `∃` form had with non-unique typeclass
    instances. The `Nonempty` clause prevents vacuous truth when the
    typeclass is uninhabited (no column of that type at that index). -/
def checkAt {row : Type} (i : Nat) (d : ValueDomain) (x : row) : Prop :=
  Nonempty (HasCol row i d.kind.denote) ∧
  ∀ h : HasCol row i d.kind.denote, d.check (h.get x)

end ValueDomain

namespace ProdDomain

def check {row : Type} (pd : ProdDomain) (x : row) : Prop :=
  ∀ i d, pd[i]? = some d → ValueDomain.checkAt i d x

end ProdDomain

/-- Maps a concrete row-value type back to its `ValueKind` tag. Used
    by `nthColRule` to compare an inferred output type against a
    `ProdDomain` entry's `kind`. -/
class HasValueKind (α : Type) where
  kind : ValueKind
  kind_denote_eq : kind.denote = α

instance : HasValueKind Int64 where
  kind := .int64
  kind_denote_eq := rfl
instance : HasValueKind UInt64 where
  kind := .uint64
  kind_denote_eq := rfl
instance : HasValueKind Bool where
  kind := .bool
  kind_denote_eq := rfl
instance : HasValueKind String where
  kind := .string
  kind_denote_eq := rfl

/-! ### Domain ↔ raw bridges (DataFrame side)

These predicates connect the `Domain`-side `ValueDomain` / `ProdDomain`
with the `RawDataFrame` payload. -/

/-- Row-wise `ProdDomain` check for `RawDataFrame`. Two conjuncts:

    1. **Width strictness**: every row has the same length as the
       schema (`pd.length`). Pandas DataFrames are rectangular —
       extra cells or short rows are not allowed.
    2. **Per-cell spec**: for each schema entry `pd[i] = d`, every
       row's `i`th cell has matching kind and satisfies `d`'s spec.

    Used by `MetadataComponent.DomainValid` for `privDataFrame`. -/
def ProdDomain.checkDataFrame (pd : ProdDomain) (df : RawDataFrame) : Prop :=
  (∀ row ∈ df.rows, row.length = pd.length) ∧
  ∀ (i : ℕ) (d : ValueDomain), pd[i]? = some d → ∀ row ∈ df.rows,
    match d, row[i]? with
    | .int64 s, some (RawValue.int64 n) => s.check n
    | .nullableInt64 s, some (RawValue.int64 n) => s.check n
    | .nullableInt64 _, some RawValue.missing => True
    | .uint64 s, some (RawValue.uint64 n) => s.check n
    | .nullableUInt64 s, some (RawValue.uint64 n) => s.check n
    | .nullableUInt64 _, some RawValue.missing => True
    | .bool s, some (RawValue.bool b) => s.check b
    | .nullableBool s, some (RawValue.bool b) => s.check b
    | .nullableBool _, some RawValue.missing => True
    | .string s, some (RawValue.string x) => s.check x
    | .nullableString s, some (RawValue.string x) => s.check x
    | .nullableString _, some RawValue.missing => True
    | .float64 s, some (RawValue.float64 b) => s.check b
    | .nullableFloat64 s, some (RawValue.float64 b) => s.check b
    | .nullableFloat64 _, some RawValue.missing => True
    | _, _ => False

/-- Categorical targets from a `ValueDomain`: a categorical domain
    declares a finite set of allowed values; `categoricalTargets`
    lifts those values into kind-tagged `RawValue`s so groupBy-style
    rules can match rows against them uniformly. -/
@[python_unfold]
def ValueDomain.categoricalTargets : ValueDomain → Option (List RawValue)
  | .int64 (.categorical cd) => some (cd.categories.map RawValue.int64)
  | .nullableInt64 (.categorical cd) => some (cd.categories.map RawValue.int64)
  | .uint64 (.categorical cd) => some (cd.categories.map RawValue.uint64)
  | .nullableUInt64 (.categorical cd) => some (cd.categories.map RawValue.uint64)
  | .bool (.categorical cd) => some (cd.categories.map RawValue.bool)
  | .nullableBool (.categorical cd) => some (cd.categories.map RawValue.bool)
  | .string (.categorical cd) => some (cd.categories.map RawValue.string)
  | .nullableString (.categorical cd) => some (cd.categories.map RawValue.string)
  | .float64 (.categorical cd) => some (cd.categories.map RawValue.float64)
  | .nullableFloat64 (.categorical cd) => some (cd.categories.map RawValue.float64)
  | _ => none

/-- `ValueDomain.categoricalTargets` produces a list of `RawValue`
    wrappers over a `CategoryDomain.categories` field. Since that field
    is `Nodup` and each value-kind wrapper (`.int64` / `.uint64` /
    `.bool` / `.string` / `.float64`) is constructor-injective, the
    resulting list is `Nodup`. -/
theorem ValueDomain.categoricalTargets_nodup :
    ∀ {d : ValueDomain} {t : List RawValue},
    d.categoricalTargets = some t → t.Nodup
  | .int64 (.categorical cd), t, h => by
      simp [ValueDomain.categoricalTargets] at h; subst h
      exact List.Nodup.map (fun _ _ heq => by injection heq) cd.nodup
  | .nullableInt64 s, t, h => by
      cases s with
      | categorical cd =>
          simp [ValueDomain.categoricalTargets] at h; subst h
          exact List.Nodup.map (fun _ _ heq => by injection heq) cd.nodup
      | any => simp [ValueDomain.categoricalTargets] at h
      | intRange _ => simp [ValueDomain.categoricalTargets] at h
  | .uint64 (.categorical cd), t, h => by
      simp [ValueDomain.categoricalTargets] at h; subst h
      exact List.Nodup.map (fun _ _ heq => by injection heq) cd.nodup
  | .nullableUInt64 s, t, h => by
      cases s with
      | categorical cd =>
          simp [ValueDomain.categoricalTargets] at h; subst h
          exact List.Nodup.map (fun _ _ heq => by injection heq) cd.nodup
      | any => simp [ValueDomain.categoricalTargets] at h
  | .bool (.categorical cd), t, h => by
      simp [ValueDomain.categoricalTargets] at h; subst h
      exact List.Nodup.map (fun _ _ heq => by injection heq) cd.nodup
  | .nullableBool s, t, h => by
      cases s with
      | categorical cd =>
          simp [ValueDomain.categoricalTargets] at h; subst h
          exact List.Nodup.map (fun _ _ heq => by injection heq) cd.nodup
      | any => simp [ValueDomain.categoricalTargets] at h
  | .string (.categorical cd), t, h => by
      simp [ValueDomain.categoricalTargets] at h; subst h
      exact List.Nodup.map (fun _ _ heq => by injection heq) cd.nodup
  | .nullableString s, t, h => by
      cases s with
      | categorical cd =>
          simp [ValueDomain.categoricalTargets] at h; subst h
          exact List.Nodup.map (fun _ _ heq => by injection heq) cd.nodup
      | any => simp [ValueDomain.categoricalTargets] at h
  | .float64 (.categorical cd), t, h => by
      simp [ValueDomain.categoricalTargets] at h; subst h
      exact List.Nodup.map (fun _ _ heq => by injection heq) cd.nodup
  | .nullableFloat64 s, t, h => by
      cases s with
      | categorical cd =>
          simp [ValueDomain.categoricalTargets] at h; subst h
          exact List.Nodup.map (fun _ _ heq => by injection heq) cd.nodup
      | any => simp [ValueDomain.categoricalTargets] at h
      | floatRange _ => simp [ValueDomain.categoricalTargets] at h

@[python_unfold] def ValueDomain.stringCategoricalTargets? :
    ValueDomain → Option (List String)
  | .string (.categorical cd) => some cd.categories
  | _ => none

theorem ValueDomain.stringCategoricalTargets?_nodup
    {d : ValueDomain} {targets : List String}
    (h : d.stringCategoricalTargets? = some targets) : targets.Nodup := by
  cases d with
  | string s =>
      cases s with
      | categorical cd =>
          simp [ValueDomain.stringCategoricalTargets?] at h
          subst h
          exact cd.nodup
      | any => simp [ValueDomain.stringCategoricalTargets?] at h
  | int64 _ => simp [ValueDomain.stringCategoricalTargets?] at h
  | nullableInt64 _ => simp [ValueDomain.stringCategoricalTargets?] at h
  | uint64 _ => simp [ValueDomain.stringCategoricalTargets?] at h
  | nullableUInt64 _ => simp [ValueDomain.stringCategoricalTargets?] at h
  | bool _ => simp [ValueDomain.stringCategoricalTargets?] at h
  | nullableBool _ => simp [ValueDomain.stringCategoricalTargets?] at h
  | nullableString _ => simp [ValueDomain.stringCategoricalTargets?] at h
  | float64 _ => simp [ValueDomain.stringCategoricalTargets?] at h
  | nullableFloat64 _ => simp [ValueDomain.stringCategoricalTargets?] at h

/-- `Some targets` if column `i` has a categorical domain entry. -/
@[python_unfold]
def ProdDomain.categoricalAt (pd : ProdDomain) (i : ℕ) : Option (List RawValue) :=
  match pd[i]? with
  | some d => d.categoricalTargets
  | none => none

/-- `categoricalAt` returns a `Nodup` list by lifting the corresponding
    property of the selected `ValueDomain`. -/
theorem ProdDomain.categoricalAt_nodup
    {pd : ProdDomain} {i : ℕ} {targets : List RawValue}
    (h : pd.categoricalAt i = some targets) : targets.Nodup := by
  unfold ProdDomain.categoricalAt at h
  cases hd : pd[i]? with
  | none => rw [hd] at h; simp at h
  | some d =>
      rw [hd] at h
      exact ValueDomain.categoricalTargets_nodup h

/-! ### `PrivDataFrame` metadata semantics

Mirrors `PrivNDArray`'s component-model predicates. The row-level
`BoundRel` is an LCS-bounded distance on the observed rows; the
user-level case (under a `.user` adjacency) switches to the user-batch
metric. The per-user max-frequency cap is a one-run invariant carried
by `MetadataComponent.SizeValid` (not `BoundRel`). `align` is not interpreted here — it
is an env-level source-registry key consumed by `RecordSourceInv`
(and its pairwise projection). -/

/-- Public record-count upper bound plus, for user-level
    DataFrames, per-user batch frequency cap (/ Q1).
    `maxRecords = some N` asserts that the runtime DataFrame holds at
    most `N` rows; `none` is vacuous. When `unit = .user key (some k)`,
    we additionally require `userBoundedBatch key k rows`: every user
    appears at most `k` times in the row list. This is a one-run
    metadata predicate distinct from `MetadataComponent.ShapeValid` / `MetadataComponent.DomainValid`; rule
    authors discharge it as the `size` component of `metadata_sound`
    (typically by preserving the input bound, plus
    `headByUserDataFrameRule`-style proofs for the user cap). -/
@[reducible] def PrivDataFrame.SizeValid (v : PrivDataFrame) : Prop :=
  recordsCappedBy v.maxRecords v.value.rows ∧
  (match v.unit with
   | .user key (some k) => userBoundedBatch key k v.value.rows
   | _ => True)

@[reducible] def PrivDataFrame.ShapeValid (v : PrivDataFrame) : Prop :=
  RawDataFrame.IndexValid v.value

@[reducible] def PrivDataFrame.DomainValid (v : PrivDataFrame) : Prop :=
  ProdDomain.checkDataFrame v.domain v.value

/-- Per-cell finiteness at the row level. The predicate is vacuous for
    non-float cells. -/
def RawValue.FiniteCell : RawValue → Prop
  | .float64 b => (floatOfBits b).isFinite = true
  | _ => True

def PrivDataFrame.FiniteValid (v : PrivDataFrame) : Prop :=
  ∀ row ∈ v.value.rows, ∀ cell ∈ row, RawValue.FiniteCell cell

/-- Executable float-cell detector (for `decide`-based discharge of
    `FiniteCell` obligations on concrete float-free frames). -/
def RawValue.isFloat : RawValue → Bool
  | .float64 _ => true
  | _ => false

theorem RawValue.finiteCell_of_isFloat_false {cell : RawValue}
    (h : cell.isFloat = false) : RawValue.FiniteCell cell := by
  cases cell <;> trivial

/-- Concrete float-free frames are vacuously finite; the premise is a
    decidable `Bool` so example inputs discharge it with `decide`. -/
theorem finiteCells_of_no_float {rows : List RawRow}
    (h : rows.all (fun r => r.all (fun c => !c.isFloat)) = true) :
    ∀ row ∈ rows, ∀ cell ∈ row, RawValue.FiniteCell cell := by
  intro row hrow cell hcell
  rw [List.all_eq_true] at h
  have hr := h row hrow
  rw [List.all_eq_true] at hr
  have hc := hr cell hcell
  simp only [Bool.not_eq_true'] at hc
  exact RawValue.finiteCell_of_isFloat_false hc

/-- Bundled one-run metadata validity for `PrivDataFrame`.
    Equivalent to the corresponding `MetadataComponent.ShapeValid ∧ MetadataComponent.DomainValid ∧
    MetadataComponent.SizeValid` conjunction; presented as a structure so rule authors
    can write a single `metadata_sound` proof.

    Per-component meaning:
    - `shape`: row widths match the declared `domain` arity.
    - `domain`: each row's column values lie in the declared
      per-column domains (via `ProdDomain.checkDataFrame`).
    - `size`: `recordsCappedBy v.maxRecords v.value.rows` and, when
      `unit = .user key (some k)`, additionally
      `userBoundedBatch key k v.value.rows`.
    - `finite`: every float cell is finite; vacuous for non-float
      cells. -/
structure PrivDataFrame.MetadataValid (v : PrivDataFrame) : Prop where
  shape  : PrivDataFrame.ShapeValid v
  domain : PrivDataFrame.DomainValid v
  size   : PrivDataFrame.SizeValid v
  finite : PrivDataFrame.FiniteValid v

@[reducible] def PrivDataFrame.ControlRel (v v' : PrivDataFrame) : Prop :=
  v.align = v'.align ∧ v.domain = v'.domain ∧ v.bound = v'.bound ∧
  v.value.columns = v'.value.columns ∧ v.unit = v'.unit ∧ v.maxRecords = v'.maxRecords

namespace PrivDataFrame.ControlRel

/-- `ControlRel` says the two `unit` fields agree. -/
theorem unit_eq {v v' : PrivDataFrame} (h : PrivDataFrame.ControlRel v v') :
    v.unit = v'.unit :=
  h.2.2.2.2.1

/-- `ControlRel` says the two `align` ids agree. -/
theorem align_eq {v v' : PrivDataFrame} (h : PrivDataFrame.ControlRel v v') :
    v.align = v'.align :=
  h.1

/-- `ControlRel` says the two `domain` columns agree. -/
theorem domain_eq {v v' : PrivDataFrame} (h : PrivDataFrame.ControlRel v v') :
    v.domain = v'.domain :=
  h.2.1

/-- `ControlRel` says the two `bound` fields agree. -/
theorem bound_eq {v v' : PrivDataFrame} (h : PrivDataFrame.ControlRel v v') :
    v.bound = v'.bound :=
  h.2.2.1

/-- `ControlRel` says the two `value.columns` lists agree (column names). -/
theorem columns_eq {v v' : PrivDataFrame} (h : PrivDataFrame.ControlRel v v') :
    v.value.columns = v'.value.columns :=
  h.2.2.2.1

/-- `ControlRel` says the two `maxRecords` fields agree. -/
theorem maxRecords_eq {v v' : PrivDataFrame} (h : PrivDataFrame.ControlRel v v') :
    v.maxRecords = v'.maxRecords :=
  h.2.2.2.2.2

/-- Transport a `.row` unit through `ControlRel`. Common idiom: after
    `cases hu : v.unit with | row => ...`, derive `v'.unit = .row`. -/
theorem row_of_left {v v' : PrivDataFrame}
    (h : PrivDataFrame.ControlRel v v') (hu : v.unit = .row) :
    v'.unit = .row :=
  (unit_eq h) ▸ hu

/-- Transport a `.user key mf` unit through `ControlRel`. -/
theorem user_of_left {v v' : PrivDataFrame} {key : ℕ} {mf : Option ℕ}
    (h : PrivDataFrame.ControlRel v v') (hu : v.unit = .user key mf) :
    v'.unit = .user key mf :=
  (unit_eq h) ▸ hu

end PrivDataFrame.ControlRel

/-- DB-free observed bound relation for `PrivDataFrame`. Row-level uses
    LCS on rows; user-level uses the user-batch metric keyed by the
    unit's `key` column. The per-user max-frequency cap
    (`userBoundedBatch`) lives in `MetadataComponent.SizeValid` (one-run metadata, not a
    two-run relational property). Shared-source provenance is tracked
    at the env level by `RecordSourceInv` (DB-free; `PairwiseRecordSourceInv`
    is its derived pairwise view). -/
@[reducible] def PrivDataFrame.BoundRel (v v' : PrivDataFrame) : Prop :=
  v.bound = v'.bound ∧
  (match v.unit with
   | .row => Metric.lcs.dist v.value.rows v'.value.rows ≤ v.bound
   | .user key _ =>
       (Metric.userBatchRows key).dist v.value.rows v'.value.rows ≤ v.bound)

/-- DB-independent leaf-level output bound for `PrivDataFrame`.
    Row-level uses LCS on rows; user-level uses the user-batch metric.
    The `userBoundedBatch` universal invariant of `BoundRel` is not
    surfaced here — it lives at the env-level invariant, not in the
    user-observable output guarantee. -/
@[reducible] def PrivDataFrame.OutputBounded (v v' : PrivDataFrame) : Prop :=
  match v.unit with
  | .row => Metric.lcs.dist v.value.rows v'.value.rows ≤ v.bound
  | .user key _ =>
      (Metric.userBatchRows key).dist v.value.rows v'.value.rows ≤ v.bound

end PrivJail
