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

import Mathlib.Data.Int.Notation
import Mathlib.Data.Nat.Notation
import Mathlib.Data.List.Basic
import Mathlib.Data.List.Dedup
import PrivJail.Extractor.Attributes

/-!
  Raw DataFrame foundation: tagged column / row / index values. This
  module keeps the raw data model separate from pandas raw primitives,
  derived pipelines, and proofs.

  This module is the only place where `RawSeriesValues`, `RawValue`,
  `RawIndexValue`, `RawRow`, and `RawIndex` live. Pure accessors and
  per-cell operations on these types live here as well — they're the
  in-Lean data-model surface.

  Representation-only `python_prim*` registrations for imported raw
  model declarations live in `Raw/Pandas/Primitive/Representation.lean`.
  This keeps the model free of backend ownership while the posthoc
  registration command records the same erased runtime representation.
  Constructor/unwrap attributes remain here because they are tied to the
  inductive representation and are outside that registration move.

  The ten `RawSeriesValues` constructor attributes use `@[python_ctor]`; their
  pandas representation registrations live in
  `Raw/Pandas/Primitive/Representation.lean`. -/

namespace PrivJail

/-! ### Stable observed-value order -/

/-- Remove duplicate values while retaining their first occurrence.

    `List.dedup` retains the last occurrence, whereas pandas operations
    configured with `sort=False` expose observed values in first-occurrence
    order. Reversing around `dedup` gives the required stable order while
    retaining its established membership and `Nodup` proof API. -/
def firstOccurrences {α : Type _} [DecidableEq α] (xs : List α) : List α :=
  xs.reverse.dedup.reverse

@[simp] theorem mem_firstOccurrences {α : Type _} [DecidableEq α]
    {x : α} {xs : List α} : x ∈ firstOccurrences xs ↔ x ∈ xs := by
  simp [firstOccurrences]

@[simp] theorem firstOccurrences_eq_nil {α : Type _} [DecidableEq α]
    {xs : List α} : firstOccurrences xs = [] ↔ xs = [] := by
  simp [firstOccurrences]

theorem firstOccurrences_nodup {α : Type _} [DecidableEq α]
    (xs : List α) : (firstOccurrences xs).Nodup := by
  exact List.nodup_reverse.mpr (List.nodup_dedup xs.reverse)

/-! ### Tagged column / row / index values -/

/-- Raw dataframe column: a kind-tagged list of fixed-width values
    matching pandas/numpy scalar semantics. Mathematical reasoning over
    integer cells goes through `Int64.toInt` / `UInt64.toNat` bridges. -/
inductive RawSeriesValues where
  | int64   : List Int64  → RawSeriesValues
  | nullableInt64   : List (Option Int64)  → RawSeriesValues
  | uint64  : List UInt64 → RawSeriesValues
  | nullableUInt64  : List (Option UInt64) → RawSeriesValues
  | bool    : List Bool   → RawSeriesValues
  | nullableBool    : List (Option Bool)   → RawSeriesValues
  | string  : List String → RawSeriesValues
  | nullableString  : List (Option String) → RawSeriesValues
  /-- Float column, carried as IEEE 754 bit patterns (see
      `ValueKind.denote`); the runtime payload is the numpy float64
      array itself. -/
  | float64 : List UInt64 → RawSeriesValues
  | nullableFloat64 : List (Option UInt64) → RawSeriesValues
  deriving Repr

-- Runtime constructor mappings for `RawSeriesValues` are owned by
-- `Raw/Pandas/Primitive/Representation.lean`.

/-- Identity representation bridges for float cells: Lean models
    float values in decidability-demanding positions (`RawValue`,
    `RawIndexValue`) by their IEEE 754 bit pattern (`Float` has no
    `DecidableEq`); the Python runtime value is the plain float in
    both views, so the bit/float conversions erase at the boundary. -/
def floatBits (f : Float) : UInt64 := f.toBits

def floatOfBits (b : UInt64) : Float := Float.ofBits b

/-- Tagged scalar value, used to assemble heterogeneous rows.
    `.float64` carries the IEEE bit pattern (see `floatBits`) so the
    derived `DecidableEq` stays available; note bit equality is finer
    than IEEE `==` (distinct NaN payloads, `+0.0` vs `-0.0`), which is
    reconciled at equality-keyed pandas boundaries by requiring finite,
    pandas-key-unique categorical metadata. In particular, a category
    list cannot contain both signed-zero representations. -/
inductive RawValue where
  | int64   : Int64  → RawValue
  | uint64  : UInt64 → RawValue
  | bool    : Bool   → RawValue
  | string  : String → RawValue
  | float64 : UInt64 → RawValue
  | missing : RawValue
  deriving DecidableEq, Repr

-- Per-cell kind tags only exist in Lean's type system; pandas rows
-- carry plain numeric values typed per column. `@[python_unwrap]`
-- erases the ctor at the Python boundary: `RawValue.int64 x` lowers
-- to `x` directly, so downstream `groupby_sum_int64` / `series_value_*`
-- helpers see plain int payloads rather than `_Tagged` instances.
attribute [python_unwrap] RawValue.int64
attribute [python_unwrap] RawValue.uint64
attribute [python_unwrap] RawValue.bool
attribute [python_unwrap] RawValue.string
attribute [python_unwrap] RawValue.float64

/-- A row of a DataFrame: a tag-bearing list of values, one per column. -/
abbrev RawRow := List RawValue

/-- Mathematical Int view of an int64 cell. Non-int64 or missing cells
    contribute zero; callers that need a typed column prove the matching
    domain condition separately. -/
def RawRow.cellInt (j : ℕ) (row : RawRow) : ℤ :=
  match row[j]? with
  | some (RawValue.int64 n) => n.toInt
  | _ => 0

/-! ### `RawIndex` — pandas-style row/Series label

Pandas Series and DataFrames carry an `index` (row labels) and Series
also carry an optional `name`. We model this at the raw layer so that
private layer relations (`ControlRel`, `BoundRel`, `OutputBounded`)
can explicitly choose whether to expose them. -/

inductive RawIndexValue where
  | int64   : Int64 → RawIndexValue
  | uint64  : UInt64 → RawIndexValue
  | bool    : Bool → RawIndexValue
  | string  : String → RawIndexValue
  /-- Float label, carried as the IEEE bit pattern (see `floatBits`). -/
  | float64 : UInt64 → RawIndexValue
  | missing : RawIndexValue
  /-- Pandas `MultiIndex` row label, used by multi-key groupby results. -/
  | tuple   : List RawValue → RawIndexValue
  deriving DecidableEq, Repr

abbrev RawIndex := List RawIndexValue

/-- Total `RawValue → RawIndexValue` conversion. The two enums carry the
    same numeric/boolean payloads, so this is just a tag relabel. Used
    e.g. by `valueCountsSeriesRule` to lift its public categorical targets
    into a `RawIndex` for the aggregate output. -/
def RawValue.toRawIndex : RawValue → RawIndexValue
  | .int64 n => .int64 n
  | .uint64 n => .uint64 n
  | .bool b => .bool b
  | .string s => .string s
  | .float64 b => .float64 b
  | .missing => .missing

theorem RawValue.toRawIndex_injective :
    Function.Injective RawValue.toRawIndex := by
  intro a b h
  cases a <;> cases b <;> simp [RawValue.toRawIndex] at h ⊢ <;> assumption

theorem RawValue.nodup_toRawIndex_map {xs : List RawValue}
    (hxs : xs.Nodup) : (xs.map RawValue.toRawIndex).Nodup := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
      simp only [List.map_cons, List.nodup_cons] at hxs ⊢
      refine ⟨?_, ih hxs.2⟩
      intro hmem
      rcases List.mem_map.mp hmem with ⟨y, hy, hxy⟩
      exact hxs.1 ((RawValue.toRawIndex_injective hxy).symm ▸ hy)

/-! ### `RawValue` per-cell operations -/

namespace RawValue

/-- Element-wise `> k` comparison on int values, wrapped back into a
    `RawValue.bool`. Non-int inputs pass through unchanged (unreachable
    under `MetadataComponent.DomainValid` when the column is declared int64-kind). -/
def gtConst (k : Int64) : RawValue → RawValue
  | .int64 n => .bool (decide (n > k))
  | rv => rv

@[simp] theorem gtConst_int64 (k n : Int64) :
    RawValue.gtConst k (.int64 n) = .bool (decide (n > k)) := rfl

/-- Element-wise clamp on int values to `[lo, hi]`. Non-int inputs
    pass through unchanged. Pandas-faithful: overflow in the input
    cell is bridged to its mathematical interpretation only at the
    soundness layer, not here. -/
def clamp (lo hi : Int64) : RawValue → RawValue
  | .int64 n => .int64 (max lo (min hi n))
  | rv => rv

@[simp] theorem clamp_int64 (lo hi n : Int64) :
    RawValue.clamp lo hi (.int64 n) = .int64 (max lo (min hi n)) := rfl

/-- Per-cell `int64` cast (pandas `astype('int64')` cell semantics).
    Mirrors the supported typed `RawSeries` astype conversions. -/
def astypeInt64Cell : RawValue → RawValue
  | .int64 n => .int64 n
  | .uint64 u => .int64 (Int64.ofNat u.toNat)
  | .bool b => .int64 (if b then 1 else 0)
  | .string s => .string s
  -- float cells pass through (float→int conversion is the quantize
  -- rule's job, not a cell cast; this arm is unreachable through the
  -- int-only pipelines that use `astypeInt64Cell`)
  | .float64 b => .float64 b
  | .missing => .missing

@[simp] theorem astypeInt64Cell_int64 (n : Int64) :
    RawValue.astypeInt64Cell (.int64 n) = .int64 n := rfl

/-- Bridge: extract the mathematical `ℤ` value of an int64 cell,
    defaulting to `0` for non-int constructors. The bridge applies
    `Int64.toInt` so callers can reason about the cell as a
    mathematical integer (e.g. for `IntDomain` checks). -/
def toInt : RawValue → ℤ
  | .int64 n => n.toInt
  | _ => 0

@[simp] theorem toInt_int64 (n : Int64) : RawValue.toInt (.int64 n) = n.toInt := rfl

/-- Bridge: extract the mathematical `ℕ` value of a uint64 cell. -/
def toNat : RawValue → ℕ
  | .uint64 n => n.toNat
  | _ => 0

@[simp] theorem toNat_uint64 (n : UInt64) : RawValue.toNat (.uint64 n) = n.toNat := rfl

/-- Extract the bool payload of a `RawValue`, defaulting to `false` for
    non-bool constructors. -/
def toBool : RawValue → Bool
  | .bool b => b
  | _ => false

@[simp] theorem toBool_bool (b : Bool) : RawValue.toBool (.bool b) = b := rfl

end RawValue

/-! ### `RawSeriesValues` accessors -/

namespace RawSeriesValues

@[python_unfold] def nullableCell (wrap : α → RawValue) : Option α → RawValue
  | some x => wrap x
  | none => RawValue.missing

def length : RawSeriesValues → ℕ
  | .int64 xs => xs.length
  | .nullableInt64 xs => xs.length
  | .uint64 xs => xs.length
  | .nullableUInt64 xs => xs.length
  | .bool xs => xs.length
  | .nullableBool xs => xs.length
  | .string xs => xs.length
  | .nullableString xs => xs.length
  | .float64 xs => xs.length
  | .nullableFloat64 xs => xs.length

@[simp] theorem length_int64 (xs : List Int64) :
    (RawSeriesValues.int64 xs).length = xs.length := rfl
@[simp] theorem length_nullableInt64 (xs : List (Option Int64)) :
    (RawSeriesValues.nullableInt64 xs).length = xs.length := rfl
@[simp] theorem length_uint64 (xs : List UInt64) :
    (RawSeriesValues.uint64 xs).length = xs.length := rfl
@[simp] theorem length_nullableUInt64 (xs : List (Option UInt64)) :
    (RawSeriesValues.nullableUInt64 xs).length = xs.length := rfl
@[simp] theorem length_bool (xs : List Bool) :
    (RawSeriesValues.bool xs).length = xs.length := rfl
@[simp] theorem length_nullableBool (xs : List (Option Bool)) :
    (RawSeriesValues.nullableBool xs).length = xs.length := rfl
@[simp] theorem length_string (xs : List String) :
    (RawSeriesValues.string xs).length = xs.length := rfl
@[simp] theorem length_nullableString (xs : List (Option String)) :
    (RawSeriesValues.nullableString xs).length = xs.length := rfl
@[simp] theorem length_float64 (xs : List UInt64) :
    (RawSeriesValues.float64 xs).length = xs.length := rfl
@[simp] theorem length_nullableFloat64 (xs : List (Option UInt64)) :
    (RawSeriesValues.nullableFloat64 xs).length = xs.length := rfl

/-- Extract the fixed-width int payload of a column, defaulting to `[]`
    when the kind is not `.int64`. Rules dispatch on `domain.kind` and
    then call this to get the raw `List Int64` payload. -/
def toInt64List : RawSeriesValues → List Int64
  | .int64 xs => xs
  | _ => []

@[simp] theorem toInt64List_int64 (xs : List Int64) :
    (RawSeriesValues.int64 xs).toInt64List = xs := rfl

def toNullableInt64List : RawSeriesValues → List (Option Int64)
  | .nullableInt64 xs => xs
  | .int64 xs => xs.map some
  | _ => []

@[simp] theorem toNullableInt64List_nullableInt64 (xs : List (Option Int64)) :
    (RawSeriesValues.nullableInt64 xs).toNullableInt64List = xs := rfl

/-- Bridge: project the int64 payload to its mathematical `List ℤ`
    interpretation via `Int64.toInt`. Used by aggregate rules whose
    spec is mathematical (e.g. `sumInt64SeriesRule`). -/
def toIntList (c : RawSeriesValues) : List ℤ := c.toInt64List.map Int64.toInt

@[simp] theorem toIntList_int64 (xs : List Int64) :
    (RawSeriesValues.int64 xs).toIntList = xs.map Int64.toInt := rfl

/-- Extract the fixed-width uint payload of a column, defaulting to `[]`. -/
def toUInt64List : RawSeriesValues → List UInt64
  | .uint64 xs => xs
  | _ => []

@[simp] theorem toUInt64List_uint64 (xs : List UInt64) :
    (RawSeriesValues.uint64 xs).toUInt64List = xs := rfl

def toNullableUInt64List : RawSeriesValues → List (Option UInt64)
  | .nullableUInt64 xs => xs
  | .uint64 xs => xs.map some
  | _ => []

@[simp] theorem toNullableUInt64List_nullableUInt64 (xs : List (Option UInt64)) :
    (RawSeriesValues.nullableUInt64 xs).toNullableUInt64List = xs := rfl

/-- Bridge: project the uint64 payload to its mathematical `List ℕ`. -/
def toNatList (c : RawSeriesValues) : List ℕ := c.toUInt64List.map UInt64.toNat

@[simp] theorem toNatList_uint64 (xs : List UInt64) :
    (RawSeriesValues.uint64 xs).toNatList = xs.map UInt64.toNat := rfl

/-- Extract the bool payload of a column, defaulting to `[]`. -/
def toBoolList : RawSeriesValues → List Bool
  | .bool xs => xs
  | _ => []

@[simp] theorem toBoolList_bool (xs : List Bool) : (RawSeriesValues.bool xs).toBoolList = xs := rfl

def toNullableBoolList : RawSeriesValues → List (Option Bool)
  | .nullableBool xs => xs
  | .bool xs => xs.map some
  | _ => []

@[simp] theorem toNullableBoolList_nullableBool (xs : List (Option Bool)) :
    (RawSeriesValues.nullableBool xs).toNullableBoolList = xs := rfl

/-- Extract the string payload of a column, defaulting to `[]`. -/
def toStringList : RawSeriesValues → List String
  | .string xs => xs
  | _ => []

@[simp] theorem toStringList_string (xs : List String) :
    (RawSeriesValues.string xs).toStringList = xs := rfl

def toNullableStringList : RawSeriesValues → List (Option String)
  | .nullableString xs => xs
  | .string xs => xs.map some
  | _ => []

@[simp] theorem toNullableStringList_nullableString (xs : List (Option String)) :
    (RawSeriesValues.nullableString xs).toNullableStringList = xs := rfl

/-- Extract the float payload of a column as IEEE bit patterns,
    defaulting to `[]`. The math `List Float` view is
    `(·.toFloat64List.map floatOfBits)`. -/
def toFloat64List : RawSeriesValues → List UInt64
  | .float64 xs => xs
  | _ => []

@[simp] theorem toFloat64List_float64 (xs : List UInt64) :
    (RawSeriesValues.float64 xs).toFloat64List = xs := rfl

def toNullableFloat64List : RawSeriesValues → List (Option UInt64)
  | .nullableFloat64 xs => xs
  | .float64 xs => xs.map some
  | _ => []

@[simp] theorem toNullableFloat64List_nullableFloat64 (xs : List (Option UInt64)) :
    (RawSeriesValues.nullableFloat64 xs).toNullableFloat64List = xs := rfl

/-- Project the `r`th element of a column as a tagged `RawValue`. Returns
    `none` for out-of-bounds access. -/
def valueAt? (r : ℕ) : RawSeriesValues → Option RawValue
  | .int64 xs => (xs[r]?).map RawValue.int64
  | .nullableInt64 xs => (xs[r]?).map (nullableCell RawValue.int64)
  | .uint64 xs => (xs[r]?).map RawValue.uint64
  | .nullableUInt64 xs => (xs[r]?).map (nullableCell RawValue.uint64)
  | .bool xs => (xs[r]?).map RawValue.bool
  | .nullableBool xs => (xs[r]?).map (nullableCell RawValue.bool)
  | .string xs => (xs[r]?).map RawValue.string
  | .nullableString xs => (xs[r]?).map (nullableCell RawValue.string)
  | .float64 xs => (xs[r]?).map RawValue.float64
  | .nullableFloat64 xs => (xs[r]?).map (nullableCell RawValue.float64)

/-- Materialise the column as a list of tagged values. The canonical
    record view of a `Series` for sensitivity tracking. -/
@[python_unfold] def toRawValues : RawSeriesValues → List RawValue
  | .int64 xs => xs.map RawValue.int64
  | .nullableInt64 xs => xs.map (nullableCell RawValue.int64)
  | .uint64 xs => xs.map RawValue.uint64
  | .nullableUInt64 xs => xs.map (nullableCell RawValue.uint64)
  | .bool xs => xs.map RawValue.bool
  | .nullableBool xs => xs.map (nullableCell RawValue.bool)
  | .string xs => xs.map RawValue.string
  | .nullableString xs => xs.map (nullableCell RawValue.string)
  | .float64 xs => xs.map RawValue.float64
  | .nullableFloat64 xs => xs.map (nullableCell RawValue.float64)

end RawSeriesValues

/-! ### `RawSeries` — pandas-shaped Series record

Carries a values payload plus pandas-style `index` (row labels) and
`name`. `PrivSeries` and `PrivAggSeries` will both store a `RawSeries`
differ in whether the privacy-layer relations expose `index`/`name`. -/

@[python_fields "values" "index" "name"]
structure RawSeries where
  values : RawSeriesValues
  index  : RawIndex
  name   : Option String
  deriving Repr

instance : Inhabited RawSeries where
  default := { values := .int64 [], index := [], name := none }

-- `RawSeries.mk` is the model constructor for a pandas-shaped Series. Its
-- runtime representation preserves the tagged payload, maps an empty stored
-- index to pandas' implicit RangeIndex, and maps the optional name to the
-- corresponding pandas value. The runtime registration is owned by
-- `Raw/Pandas/Primitive/Representation.lean`.

namespace RawSeries

/-- Raw validity: an empty stored index denotes pandas' implicit
    `RangeIndex`; otherwise explicit labels and values have the same length.
    Privacy-side `MetadataComponent.ShapeValid` predicates will include this. -/
@[reducible] def Valid (s : RawSeries) : Prop :=
  s.index = [] ∨ s.index.length = s.values.length

def effectiveIndex (s : RawSeries) : RawIndex :=
  if s.index.isEmpty then
    (List.range s.values.length).map (fun i => RawIndexValue.int64 (Int64.ofNat i))
  else s.index

@[reducible] def IndexUnique (s : RawSeries) : Prop :=
  s.index = [] ∨ s.index.Nodup

/-! Delegating accessors expose the underlying `RawSeriesValues`
    projections directly on `RawSeries`. -/

@[reducible] def length (s : RawSeries) : ℕ := s.values.length
@[reducible, python_unfold]
def toInt64List (s : RawSeries) : List Int64 := s.values.toInt64List
@[reducible, python_unfold]
def toIntList (s : RawSeries) : List ℤ := s.values.toIntList
@[reducible, python_unfold]
def toUInt64List (s : RawSeries) : List UInt64 := s.values.toUInt64List
@[reducible, python_unfold]
def toBoolList (s : RawSeries) : List Bool := s.values.toBoolList
@[reducible, python_unfold]
def toStringList (s : RawSeries) : List String := s.values.toStringList
@[reducible]
def toRawValues (s : RawSeries) : List RawValue := s.values.toRawValues
@[reducible] def toValues (s : RawSeries) : RawSeriesValues := s.values

/-- Build a `RawSeries` from a `RawSeriesValues` payload plus pandas
    `index` / `name` metadata. Used by `PrivSeries` rule constructors
    that already produce a `RawSeriesValues` (e.g. via `kOut.mkColumn`) but
    must wrap it into the new pandas-shaped record. -/
def ofValuesWithIndex (c : RawSeriesValues) (idx : RawIndex) (name : Option String) : RawSeries :=
  { values := c, index := idx, name := name }

/-- Build a `RawSeries` from a `RawSeriesValues` payload with an empty
    index and no name. Use this constructor only when default Series
    metadata is part of the operation's contract. -/
@[reducible, python_unfold]
def ofValues (c : RawSeriesValues) : RawSeries :=
  { values := c, index := [], name := none }

/-! ### RawSeries accessor normalization lemmas

These lemmas let `rw` / `simp` reduce `RawSeries.{toRawValues,
toInt64List, toUInt64List, toBoolList}` to the corresponding
`RawSeriesValues` accessor on `.values`; `rw` does not use reducibility
alone to perform this normalization. -/

@[simp] theorem toRawValues_eq (s : RawSeries) :
    s.toRawValues = s.values.toRawValues := rfl

@[simp] theorem toInt64List_eq (s : RawSeries) :
    s.toInt64List = s.values.toInt64List := rfl

@[simp] theorem toIntList_eq (s : RawSeries) :
    s.toIntList = s.values.toIntList := rfl

@[simp] theorem toUInt64List_eq (s : RawSeries) :
    s.toUInt64List = s.values.toUInt64List := rfl

@[simp] theorem toBoolList_eq (s : RawSeries) :
    s.toBoolList = s.values.toBoolList := rfl

@[simp] theorem toStringList_eq (s : RawSeries) :
    s.toStringList = s.values.toStringList := rfl

@[simp] theorem toValues_eq (s : RawSeries) :
    s.toValues = s.values := rfl

@[simp] theorem length_eq (s : RawSeries) :
    s.length = s.values.length := rfl

/-! ### `ofValues` simp lemmas

`(RawSeries.ofValues c).values = c`, plus the chained accessor forms
through the delegating helpers. -/

@[simp] theorem values_ofValues (c : RawSeriesValues) :
    (RawSeries.ofValues c).values = c := rfl

@[simp] theorem toRawValues_ofValues (c : RawSeriesValues) :
    (RawSeries.ofValues c).toRawValues = c.toRawValues := rfl

@[simp] theorem toInt64List_ofValues (c : RawSeriesValues) :
    (RawSeries.ofValues c).toInt64List = c.toInt64List := rfl

@[simp] theorem toUInt64List_ofValues (c : RawSeriesValues) :
    (RawSeries.ofValues c).toUInt64List = c.toUInt64List := rfl

@[simp] theorem toBoolList_ofValues (c : RawSeriesValues) :
    (RawSeries.ofValues c).toBoolList = c.toBoolList := rfl

@[simp] theorem toStringList_ofValues (c : RawSeriesValues) :
    (RawSeries.ofValues c).toStringList = c.toStringList := rfl

@[simp] theorem toValues_ofValues (c : RawSeriesValues) :
    (RawSeries.ofValues c).toValues = c := rfl

/-! ### `ofValuesWithIndex` simp lemmas (with explicit index/name) -/

@[simp] theorem values_ofValuesWithIndex (c : RawSeriesValues) (idx : RawIndex)
    (name : Option String) :
    (RawSeries.ofValuesWithIndex c idx name).values = c := rfl

@[simp] theorem toRawValues_ofValuesWithIndex (c : RawSeriesValues) (idx : RawIndex)
    (name : Option String) :
    (RawSeries.ofValuesWithIndex c idx name).toRawValues = c.toRawValues := rfl

@[simp] theorem toInt64List_ofValuesWithIndex (c : RawSeriesValues) (idx : RawIndex)
    (name : Option String) :
    (RawSeries.ofValuesWithIndex c idx name).toInt64List = c.toInt64List := rfl

@[simp] theorem toUInt64List_ofValuesWithIndex (c : RawSeriesValues) (idx : RawIndex)
    (name : Option String) :
    (RawSeries.ofValuesWithIndex c idx name).toUInt64List = c.toUInt64List := rfl

@[simp] theorem toBoolList_ofValuesWithIndex (c : RawSeriesValues) (idx : RawIndex)
    (name : Option String) :
    (RawSeries.ofValuesWithIndex c idx name).toBoolList = c.toBoolList := rfl

@[simp] theorem toStringList_ofValuesWithIndex (c : RawSeriesValues) (idx : RawIndex)
    (name : Option String) :
    (RawSeries.ofValuesWithIndex c idx name).toStringList = c.toStringList := rfl

@[simp] theorem toValues_ofValuesWithIndex (c : RawSeriesValues) (idx : RawIndex)
    (name : Option String) :
    (RawSeries.ofValuesWithIndex c idx name).toValues = c := rfl

end RawSeries

/-! ### `RawDataFrame` structure

A list of `RawRow`s plus pandas-style column names and row labels.
The row view is the canonical record view used for sensitivity (LCS
distance over rows). Pandas primitives operating on this structure
live in `Primitive.lean`. -/

@[python_fields "rows" "columns" "index"]
structure RawDataFrame where
  rows : List RawRow
  /-- Pandas-style column names. column names moved
      into the raw DataFrame so `RawDataFrame` owns all pandas-level
      metadata. `PrivDataFrame.ControlRel` compares `value.columns`
      (public proof-facing metadata). -/
  columns : List String := []
  index : RawIndex := []

namespace RawDataFrame

/-- Labels for pandas' default `RangeIndex(n)` in the raw model. -/
def rangeIndex (n : ℕ) : RawIndex :=
  (List.range n).map (fun i => RawIndexValue.int64 (Int64.ofNat i))

/-- Materialized labels for a frame. An empty stored index denotes the
    canonical zero-based RangeIndex over the current row count. -/
def effectiveIndex (df : RawDataFrame) : RawIndex :=
  if df.index.isEmpty then rangeIndex df.rows.length else df.index

/-- Preserve an implicit index only when the selected rows still have the
    canonical zero-based RangeIndex. Subsets such as `[0, 2]` retain their
    materialized original labels. -/
def subsetIndex (df : RawDataFrame) (labels : RawIndex) : RawIndex :=
  if df.index = [] ∧ labels = rangeIndex labels.length then [] else labels

/-- Raw-side index validity: either the index is the implicit default
    `RangeIndex`, or it labels rows one-to-one. This is the DataFrame shape
    invariant used by the privacy-side metadata relation. -/
@[reducible] def IndexValid (df : RawDataFrame) : Prop :=
  df.index = [] ∨ df.index.length = df.rows.length

@[reducible] def IndexUnique (df : RawDataFrame) : Prop :=
  df.index = [] ∨ df.index.Nodup

@[reducible] def ColumnsUnique (df : RawDataFrame) : Prop :=
  df.columns.Nodup

end RawDataFrame

register_python_forbidden_extraction RawDataFrame.rows
  "the Python runtime dataframe has no row-list projection; use a named raw dataframe operation"
register_python_forbidden_extraction RawDataFrame.mk
  "the Python runtime dataframe must be produced by a named raw dataframe operation"

/-! ### `RawRow` per-column accessors -/

namespace RawRow

/-- Row-wise raw int64 extraction with default 0. -/
def colInt64 (i : ℕ) (row : RawRow) : Int64 :=
  match row[i]? with
  | some (RawValue.int64 n) => n
  | _ => 0

def colNullableInt64 (i : ℕ) (row : RawRow) : Option Int64 :=
  match row[i]? with
  | some (RawValue.int64 n) => some n
  | some RawValue.missing => none
  | _ => none

/-- Row-wise mathematical `ℤ` extraction via `Int64.toInt`. Bridge for
    rules that produce mathematical aggregates (e.g. `dataFrameToInt64NDArrayRule`). -/
def colInt (i : ℕ) (row : RawRow) : ℤ := (colInt64 i row).toInt

/-- Row-wise raw uint64 extraction with default 0. -/
def colUInt64 (i : ℕ) (row : RawRow) : UInt64 :=
  match row[i]? with
  | some (RawValue.uint64 n) => n
  | _ => 0

def colNullableUInt64 (i : ℕ) (row : RawRow) : Option UInt64 :=
  match row[i]? with
  | some (RawValue.uint64 n) => some n
  | some RawValue.missing => none
  | _ => none

/-- Row-wise mathematical `ℕ` extraction via `UInt64.toNat`. -/
def colNat (i : ℕ) (row : RawRow) : ℕ := (colUInt64 i row).toNat

/-- Row-wise bool extraction with default false. -/
def colBool (i : ℕ) (row : RawRow) : Bool :=
  match row[i]? with
  | some (RawValue.bool b) => b
  | _ => false

def colNullableBool (i : ℕ) (row : RawRow) : Option Bool :=
  match row[i]? with
  | some (RawValue.bool b) => some b
  | some RawValue.missing => none
  | _ => none

/-- Row-wise string extraction with default empty string. -/
def colString (i : ℕ) (row : RawRow) : String :=
  match row[i]? with
  | some (RawValue.string s) => s
  | _ => ""

def colNullableString (i : ℕ) (row : RawRow) : Option String :=
  match row[i]? with
  | some (RawValue.string s) => some s
  | some RawValue.missing => none
  | _ => none

/-- Row-wise float extraction (IEEE bit pattern) with default `0`
    (= `+0.0`). -/
def colFloat64 (i : ℕ) (row : RawRow) : UInt64 :=
  match row[i]? with
  | some (RawValue.float64 b) => b
  | _ => 0

def colNullableFloat64 (i : ℕ) (row : RawRow) : Option UInt64 :=
  match row[i]? with
  | some (RawValue.float64 b) => some b
  | some RawValue.missing => none
  | _ => none

/-! ### Fixed-length row projections for DataFrame → NDArray bridges -/

/-- Convert a row to a fixed-length `List Int64`: each of the first
    `ncols` entries is the int64 value at that position, defaulting to
    `0` if missing or non-int64. Always has length `ncols`. -/
def toInt64List (ncols : ℕ) (row : RawRow) : List Int64 :=
  (List.range ncols).map (fun i =>
    match row[i]? with
    | some (RawValue.int64 n) => n
    | _ => 0)

theorem toInt64List_length (ncols : ℕ) (row : RawRow) :
    (RawRow.toInt64List ncols row).length = ncols := by
  unfold RawRow.toInt64List
  rw [List.length_map, List.length_range]

/-- Convert a row to a fixed-length `List Float`: each of the first
    `ncols` entries is the float64 value at that position, defaulting
    to `0` if missing or non-float64. Always has length `ncols`. -/
def toFloat64List (ncols : ℕ) (row : RawRow) : List Float :=
  (List.range ncols).map (fun i =>
    match row[i]? with
    | some (RawValue.float64 b) => Float.ofBits b
    | _ => 0)

theorem toFloat64List_length (ncols : ℕ) (row : RawRow) :
    (RawRow.toFloat64List ncols row).length = ncols := by
  unfold RawRow.toFloat64List
  rw [List.length_map, List.length_range]

/-! ### User-id column accessors

`userKey` returns the row's value at column `key` as `Option RawValue`
(`none` when the column index is out of bounds). `hasUserKey key u row`
tests whether `row` belongs to user `u`. Used by the user-level batch
metric (`Metric.userBatch`) and by `headByUser` / `eraseUserKey`. -/

/-- User identifier of a row at column `key`. `none` indicates the
    row lacks a `key` column (out-of-bounds index). -/
def userKey (key : ℕ) (row : RawRow) : Option RawValue := row[key]?

/-- Whether `row`'s key column equals user identifier `u`
    (Option-valued so the `none` case naturally covers missing
    `key` columns). -/
def hasUserKey (key : ℕ) (u : Option RawValue) (row : RawRow) : Bool :=
  decide (RawRow.userKey key row = u)

@[simp] theorem hasUserKey_self (key : ℕ) (row : RawRow) :
    RawRow.hasUserKey key (RawRow.userKey key row) row = true := by
  unfold RawRow.hasUserKey; simp

end RawRow

/-! ### Pure `RawDataFrame` reference helpers

These helpers define row predicates and filtering used by annotated pandas
boundaries. They have no extraction boundary of their own, so they remain in
the in-Lean data-model layer. -/

namespace RawDataFrame

/-- True iff a raw row contains a pandas-style missing cell. -/
@[reducible] def rowHasMissing (row : RawRow) : Bool :=
  row.any (fun cell => decide (cell = RawValue.missing))

/-- Predicate selecting rows whose `i`-th column value equals `target`. -/
@[reducible] def rowEqValueAt (i : ℕ) (target : RawValue) (row : RawRow) : Bool :=
  match row[i]? with
  | some v => decide (v = target)
  | none => false

/-- Filter a `RawDataFrame` by a row predicate (row-major). Index labels
    survive iff their row passes `pred`; output column schema is preserved. -/
@[reducible] def filterRows (df : RawDataFrame) (pred : RawRow → Bool) : RawDataFrame :=
  let rows := df.rows.filter pred
  let labels := (df.effectiveIndex.zip (df.rows.map pred)).filterMap
                (fun (i, k) => if k then some i else none)
  { rows := rows,
    columns := df.columns,
    index := df.subsetIndex labels }

/-- Filter to rows whose `i`-th column value equals `target`. -/
@[reducible] def filterByValue (i : ℕ) (target : RawValue) (df : RawDataFrame) : RawDataFrame :=
  df.filterRows (rowEqValueAt i target)

@[reducible] def groupbyPairTargets (targets₁ targets₂ : List RawValue) :
    List (RawValue × RawValue) :=
  targets₁.flatMap (fun a => targets₂.map (fun b => (a, b)))

@[reducible] def rowPairAt? (i j : ℕ) (row : RawRow) :
    Option (RawValue × RawValue) :=
  match row[i]?, row[j]? with
  | some a, some b => some (a, b)
  | _, _ => none

end RawDataFrame

/-! ### `RawRows` row-level helpers

`eraseUserKey` / `headKPerUser*` are pure row-list helpers used by the
user-batch metric and by the pandas `groupby(...).head(k)` raw boundary.
They have no `@[python_prim*]` boundary of their own, so they live in the
foundation layer with `RawRow.userKey` / `RawRow.hasUserKey`. -/

namespace RawRows

/-- Remove every row whose key column equals `u`. -/
def eraseUserKey (key : ℕ) (u : Option RawValue) (l : List RawRow) :
    List RawRow :=
  l.filter (fun row => !RawRow.hasUserKey key u row)

/-! ### `headKPerUser`: keep the first `k` rows of each user

The operation that establishes the per-user max-frequency invariant
`userBoundedBatch key k`. Walks left-to-right with a "seen prefix"
accumulator: a row is kept iff fewer than `k` rows with the same
user-id appear in the seen prefix. The accumulator grows by every
processed row (not only kept ones), so the kept-indicator depends only
on input prefix structure — this is what makes `headKPerUser` commute
with `eraseUserKey`, the key ingredient for 1-Lipschitzness on the
user-batch metric (see `Metric/UserBatch.lean`). -/

/-- Internal recursive helper. Exposed (not `private`) so the
    metric-side proofs in `PrivJail/Metric/UserBatch.lean` can reason
    structurally about `headKPerUser`. -/
def headKPerUserAux (key k : ℕ) (seen : List RawRow) :
    List RawRow → List RawRow
  | [] => []
  | a :: rest =>
      let u := RawRow.userKey key a
      let cnt := (seen.filter (RawRow.hasUserKey key u)).length
      if cnt < k
        then a :: headKPerUserAux key k (seen ++ [a]) rest
        else headKPerUserAux key k (seen ++ [a]) rest

/-- Keep the first `k` rows of each user (Option-RawValue user keyed at
    column `key`). The result satisfies `userBoundedBatch key k`. -/
def headKPerUser (key k : ℕ) (xs : List RawRow) : List RawRow :=
  headKPerUserAux key k [] xs

@[simp] theorem headKPerUserAux_nil (key k : ℕ) (seen : List RawRow) :
    headKPerUserAux key k seen [] = [] := rfl

theorem headKPerUserAux_cons (key k : ℕ) (seen : List RawRow)
    (a : RawRow) (rest : List RawRow) :
    headKPerUserAux key k seen (a :: rest) =
      let u := RawRow.userKey key a
      let cnt := (seen.filter (RawRow.hasUserKey key u)).length
      if cnt < k
        then a :: headKPerUserAux key k (seen ++ [a]) rest
        else headKPerUserAux key k (seen ++ [a]) rest := rfl

/-- Label companion of `headKPerUserAux`: walks `(label, row)` pairs
    with the same seen-prefix keep rule and returns the kept rows'
    labels. Models pandas `groupby(...).head(k)` keeping the original
    index labels of the surviving rows. -/
def headKPerUserLabelsAux (key k : ℕ) (seen : List RawRow) :
    List (RawIndexValue × RawRow) → List RawIndexValue
  | [] => []
  | a :: rest =>
      let u := RawRow.userKey key a.2
      let cnt := (seen.filter (RawRow.hasUserKey key u)).length
      if cnt < k
        then a.1 :: headKPerUserLabelsAux key k (seen ++ [a.2]) rest
        else headKPerUserLabelsAux key k (seen ++ [a.2]) rest

end RawRows

end PrivJail
