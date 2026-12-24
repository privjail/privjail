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
import PrivJail.Raw.Numpy
import PrivJail.NDArrayRecordView
import PrivJail.PrivTerm.Common

/-! ### NDArray dtype + domain + privacy-tracked value

This module covers the entire ndarray story:

- `NDArrayDType` / `NDArrayDomain` — runtime dtype tag and per-record
  domain constraint (ndarray-specific, not used by Series/DataFrame).
- `RawNDArrayValue` — dtype-tagged ndarray runtime value (tagged
  union over `RawNDArray κ.denote`).
- `PrivNDArray` — privacy-tracked ndarray struct + its four
  component-model predicates (`MetadataComponent.ShapeValid` / `MetadataComponent.DomainValid` /
  `ControlRel` / `BoundRel`). -/

namespace PrivJail

/-! ### NDArray carrier types

`NDArrayDomain` is the per-record domain constraint, carrying its own
runtime dtype tag (like `ValueDomain` for Series). Adding a new dtype
only requires adding constructors here and to `RawNDArrayValue`. -/

/-- Domain constraint for ndarray records, carrying its own runtime
    dtype tag. `any` is allowed at every dtype; dtype-specific
    constructors like `recordL1LeInt64` are tied to the relevant
    dtype semantics (L1 bound only makes sense for fixed-width
    signed integers, etc.). -/
inductive NDArrayDomain : Type where
  /-- Proven per-record norm facts on an int64 array:
      `linf? = some B` ⇒ `‖record‖∞ ≤ B` (every cell `|·| ≤ B`),
      `l1? = some C` ⇒ `‖record‖₁ ≤ C`, `l2? = some C` ⇒
      `‖record‖₂² ≤ C²`. `none` fields claim nothing. -/
  | int64 (linf? : Option Nat) (l1? : Option Nat) (l2? : Option Nat)
  /-- Float64 facts: `finite` is a provable all-cells-finite claim;
      the norm fields are declared clip parameters whose
      `checkRawRecord` content is `True` — the quantizing aggregate
      re-establishes them provably on the integer side. -/
  | float64 (finite : Bool)
      (linf? : Option Float) (l1? : Option Float) (l2? : Option Float)
  /-- UInt64 label facts: `linf? = some B` ⇒ every cell
      `y[i] ≤ B`. Sufficient for the verified `eye(K)[y]` gather range
      check (`y[i] < K`). No l1/l2 — labels are nonneg so those bounds
      add nothing over linf. -/
  | uint64 (linf? : Option Nat)
  deriving Repr

attribute [python_ctor "ndDomainInt64" "linf" "l1" "l2"] NDArrayDomain.int64
attribute [python_ctor "ndDomainFloat64" "finite" "linf" "l1" "l2"]
  NDArrayDomain.float64
attribute [python_ctor "ndDomainUInt64" "linf"] NDArrayDomain.uint64

/-- Public metadata for exact dyadic float64 lattice storage.

`PrivNDArrayStorage.latticeFloat64 rawI p` stores the int64 witness
`rawI`; this structure carries the public scale `k` and the
integer-side row bounds attached to that witness. The public float64
view is definitionally `RawNDArray.descaleInt64ToFloat64 rawI k`, so
there is no second independent float value to keep in sync. -/
@[python_fields "k" "linf" "l1" "l2"]
structure NDArrayFloat64LatticeProvenance where
  k : Nat
  linf? : Option Nat
  l1? : Option Nat
  l2? : Option Nat
  deriving Repr, DecidableEq

/-- Storage representation for privacy-tracked NDArrays.

The raw numpy layer stays as plain `RawNDArrayValue`. Privacy-tracked
storage lives here: `.plain` stores an existing raw value, while
`.latticeFloat64` stores an int64 witness plus dyadic provenance and exposes
the corresponding float64 view through `PrivNDArrayStorage.value`. -/
inductive PrivNDArrayStorage where
  | plain : RawNDArrayValue → PrivNDArrayStorage
  | latticeFloat64 :
      RawNDArray Int64 → NDArrayFloat64LatticeProvenance → PrivNDArrayStorage

attribute [python_ctor "privNDArrayStoragePlain" "value"] PrivNDArrayStorage.plain
attribute [python_ctor "privNDArrayStorageLatticeFloat64" "raw" "provenance"]
  PrivNDArrayStorage.latticeFloat64
attribute [python_unwrap] PrivNDArrayStorage.plain

/-- Privacy-tracked ndarray: storage plus tracked `PrivShape`, alignment,
    bound, per-record `NDArrayDomain`, and an optional public upper bound
    on the number of records along the record axis. Storage may be plain raw
    data or lattice-backed float64 data whose public value is derived from an
    int64 witness. The public `maxRecords` bound enables aggregate-output rules
    to size their Int64 outputs without overflow. -/
@[python_private_fields "storage" "pshape" "align" "bound" "domain" "maxRecords"]
structure PrivNDArray where
  storage : PrivNDArrayStorage
  pshape : PrivShape
  align : AlignTag
  bound : ℕ
  domain : NDArrayDomain
  maxRecords : Option ℕ

/-! ### NDArray dtype and domain operations -/

def NDArrayFloat64LatticeProvenance.linfBound?
    (p : NDArrayFloat64LatticeProvenance) : Option Nat :=
  p.linf?

def NDArrayFloat64LatticeProvenance.l1Bound?
    (p : NDArrayFloat64LatticeProvenance) : Option Nat :=
  p.l1?

def NDArrayFloat64LatticeProvenance.l2Bound?
    (p : NDArrayFloat64LatticeProvenance) : Option Nat :=
  p.l2?

/-- The "no facts" domain at a given dtype (loadDB initial value). -/
@[reducible] def NDArrayDomain.top : NDArrayDType → NDArrayDomain
  | .int64 => .int64 none none none
  | .float64 => .float64 false none none none
  | .uint64 => .uint64 none

/-- Runtime dtype tag of a domain entry. -/
def NDArrayDomain.dtype : NDArrayDomain → NDArrayDType
  | .int64 _ _ _ => .int64
  | .float64 _ _ _ _ => .float64
  | .uint64 _ => .uint64

@[simp] theorem NDArrayDomain.dtype_top (κ : NDArrayDType) :
    (NDArrayDomain.top κ).dtype = κ := by cases κ <;> rfl

/-- Extract the proven L∞ bound, if present (int64 / uint64). For
    float64, declared linf is a Float and not exposed here. -/
def NDArrayDomain.recordLinfBound? : NDArrayDomain → Option Nat
  | .int64 linf? _ _ => linf?
  | .float64 _ _ _ _ => none
  | .uint64 linf? => linf?

/-- Extract the proven L1 bound, if present (int64 only). -/
def NDArrayDomain.recordL1Bound? : NDArrayDomain → Option Nat
  | .int64 _ l1? _ => l1?
  | .float64 _ _ _ _ => none
  | .uint64 _ => none

/-- Extract the proven L2 bound (`‖record‖₂ ≤ C`, tracked as
    `‖·‖₂² ≤ C²`), if present (int64 only). -/
def NDArrayDomain.recordL2Bound? : NDArrayDomain → Option Nat
  | .int64 _ _ l2? => l2?
  | .float64 _ _ _ _ => none
  | .uint64 _ => none

/-! ### Capability queries

The queries below let rule proofs ask "does this domain carry the
fact I need?" rather than matching on the inductive's dtype
constructor directly. The intent is to make rules portable across
dtype families when the rule's actual concern is a structural or
domain-level capability, not a specific dtype.

The first capability is **unsigned index upper bound**: consumers can
use it whenever they require `cell.toNat < K`. Additional unsigned
integer domain constructors can expose the same fact through this query. -/

/-- Unsigned index upper bound. If `d.unsignedIndexUpperBound?`
    returns `some B`, every record of an NDArrayValue with this domain
    has cells whose `.toNat` is `≤ B`. The `.uint64 (some B)` domain
    provides this fact; the signed and floating constructors do not. -/
def NDArrayDomain.unsignedIndexUpperBound? : NDArrayDomain → Option Nat
  | .uint64 linf? => linf?
  | .int64 _ _ _ => none
  | .float64 _ _ _ _ => none

@[simp] theorem NDArrayDomain.unsignedIndexUpperBound?_uint64_some
    (B : Nat) :
    NDArrayDomain.unsignedIndexUpperBound? (.uint64 (some B)) = some B := rfl

@[simp] theorem NDArrayDomain.unsignedIndexUpperBound?_uint64_none :
    NDArrayDomain.unsignedIndexUpperBound? (.uint64 none) = none := rfl

/-! ### Signed-integer norm bound capabilities

These capability-style queries express the requirement for a proven
signed-integer L1 or L2 record norm bound. They are aliases over
`recordL1Bound?` and `recordL2Bound?`; the `.int64` constructor is the
domain representation that supplies these facts. -/

/-- Capability: signed-integer L1 record norm bound. -/
@[reducible] def NDArrayDomain.signedRecordL1Bound? (d : NDArrayDomain) : Option Nat :=
  d.recordL1Bound?

/-- Capability: signed-integer L2 record norm bound (tracked as
    `‖·‖₂² ≤ C²`). -/
@[reducible] def NDArrayDomain.signedRecordL2Bound? (d : NDArrayDomain) : Option Nat :=
  d.recordL2Bound?

/-! ### Float record capability queries

Float64 records have declared norm clip parameters (`linf?` / `l1?` /
`l2?`) and a separate "all cells finite" claim (`finite`).  These
queries expose those facts in capability-style names so float
rules don't have to spell out `.float64 _ (some B) _ _` at every
premise. New float families (e.g. `float32`) plug into the same
queries. -/

/-- Capability: float record declared L∞ clip bound. -/
@[python_helper]
def NDArrayDomain.floatRecordLinfBound? : NDArrayDomain → Option Float
  | .float64 _ linf? _ _ => linf?
  | .int64 _ _ _ => none
  | .uint64 _ => none

/-- Capability: float record declared L1 clip bound. -/
@[python_helper]
def NDArrayDomain.floatRecordL1Bound? : NDArrayDomain → Option Float
  | .float64 _ _ l1? _ => l1?
  | .int64 _ _ _ => none
  | .uint64 _ => none

/-- Capability: float record declared L2 clip bound. -/
@[python_helper]
def NDArrayDomain.floatRecordL2Bound? : NDArrayDomain → Option Float
  | .float64 _ _ _ l2? => l2?
  | .int64 _ _ _ => none
  | .uint64 _ => none

/-- Capability: float records are claimed all-cells-finite. -/
@[python_helper]
def NDArrayDomain.floatRecordsFinite : NDArrayDomain → Bool
  | .float64 fin _ _ _ => fin
  | .int64 _ _ _ => false
  | .uint64 _ => false

@[simp] theorem NDArrayDomain.floatRecordLinfBound?_float64
    (fin : Bool) (linf l1 l2 : Option Float) :
    NDArrayDomain.floatRecordLinfBound? (.float64 fin linf l1 l2) = linf := rfl

@[simp] theorem NDArrayDomain.floatRecordL1Bound?_float64
    (fin : Bool) (linf l1 l2 : Option Float) :
    NDArrayDomain.floatRecordL1Bound? (.float64 fin linf l1 l2) = l1 := rfl

@[simp] theorem NDArrayDomain.floatRecordL2Bound?_float64
    (fin : Bool) (linf l1 l2 : Option Float) :
    NDArrayDomain.floatRecordL2Bound? (.float64 fin linf l1 l2) = l2 := rfl

@[simp] theorem NDArrayDomain.floatRecordsFinite_float64
    (fin : Bool) (linf l1 l2 : Option Float) :
    NDArrayDomain.floatRecordsFinite (.float64 fin linf l1 l2) = fin := rfl

/-- Capability-style alias: if a domain carries the float L∞ clip
    bound capability, its dtype is `.float64`. -/
theorem NDArrayDomain.dtype_eq_float64_of_floatRecordLinfBound?_some
    {d : NDArrayDomain} {B : Float} (h : d.floatRecordLinfBound? = some B) :
    d.dtype = .float64 := by
  cases d with
  | int64 _ _ _ => simp [NDArrayDomain.floatRecordLinfBound?] at h
  | float64 _ _ _ _ => rfl
  | uint64 _ => simp [NDArrayDomain.floatRecordLinfBound?] at h

/-- Capability-style alias: if a domain carries the float L1 clip
    bound capability, its dtype is `.float64`. -/
theorem NDArrayDomain.dtype_eq_float64_of_floatRecordL1Bound?_some
    {d : NDArrayDomain} {C : Float} (h : d.floatRecordL1Bound? = some C) :
    d.dtype = .float64 := by
  cases d with
  | int64 _ _ _ => simp [NDArrayDomain.floatRecordL1Bound?] at h
  | float64 _ _ _ _ => rfl
  | uint64 _ => simp [NDArrayDomain.floatRecordL1Bound?] at h

/-- Capability-style alias: if a domain carries the float L2 clip
    bound capability, its dtype is `.float64`. -/
theorem NDArrayDomain.dtype_eq_float64_of_floatRecordL2Bound?_some
    {d : NDArrayDomain} {C : Float} (h : d.floatRecordL2Bound? = some C) :
    d.dtype = .float64 := by
  cases d with
  | int64 _ _ _ => simp [NDArrayDomain.floatRecordL2Bound?] at h
  | float64 _ _ _ _ => rfl
  | uint64 _ => simp [NDArrayDomain.floatRecordL2Bound?] at h

/-- Capability-style alias: if a domain carries the all-cells-finite
    float capability, its dtype is `.float64`. -/
theorem NDArrayDomain.dtype_eq_float64_of_floatRecordsFinite_true
    {d : NDArrayDomain} (h : d.floatRecordsFinite = true) :
    d.dtype = .float64 := by
  cases d with
  | int64 _ _ _ => simp [NDArrayDomain.floatRecordsFinite] at h
  | float64 _ _ _ _ => rfl
  | uint64 _ => simp [NDArrayDomain.floatRecordsFinite] at h

/-! ### Record-aware `RawNDArrayValue` operations and laws -/

/-- Records along the bottom (record) axis. Each record keeps the
    parent's dtype tag. -/
def RawNDArrayValue.recordsAlongBottom (ps : PrivShape) :
    RawNDArrayValue → List RawNDArrayValue
  | .int64 x => (x.recordsAlongBottom ps).map .int64
  | .float64 x => (x.recordsAlongBottom ps).map .float64
  | .uint64 x => (x.recordsAlongBottom ps).map .uint64

/-- Dtype-generic records bridge. It collapses the per-dtype
    `recordsAlongBottom_int64` / `_float64` / `_uint64` triples at
    structural proof sites. -/
@[simp] theorem RawNDArrayValue.recordsAlongBottom_wrapRaw
    (κ : NDArrayDType) (ps : PrivShape) (x : RawNDArray κ.denote) :
    (RawNDArrayValue.wrapRaw κ x).recordsAlongBottom ps =
      (x.recordsAlongBottom ps).map (RawNDArrayValue.wrapRaw κ) := by
  cases κ <;> rfl

/-- Every record produced by `recordsAlongBottom` has the same dtype
    tag as the parent value. -/
theorem RawNDArrayValue.recordsAlongBottom_dtype (ps : PrivShape) (v : RawNDArrayValue) :
    ∀ rec ∈ v.recordsAlongBottom ps, rec.dtype = v.dtype := by
  obtain ⟨κ, raw, rfl⟩ := v.exists_wrapRaw
  intro rec hrec
  simp only [RawNDArrayValue.recordsAlongBottom_wrapRaw, List.mem_map] at hrec
  obtain ⟨_, _, rfl⟩ := hrec
  simp [RawNDArrayValue.wrapRaw_dtype]

/-- Specialization of `recordsAlongBottom` to the `.int64` arm. -/
@[simp] theorem RawNDArrayValue.recordsAlongBottom_int64 (ps : PrivShape) (x : RawNDArray Int64) :
    (RawNDArrayValue.int64 x).recordsAlongBottom ps =
      (x.recordsAlongBottom ps).map RawNDArrayValue.int64 := rfl

@[simp] theorem RawNDArrayValue.recordsAlongBottom_float64 (ps : PrivShape) (x : RawNDArray Float) :
    (RawNDArrayValue.float64 x).recordsAlongBottom ps =
      (x.recordsAlongBottom ps).map RawNDArrayValue.float64 := rfl

/-- Specialization of `recordsAlongBottom` to the `.uint64` arm. -/
@[simp] theorem RawNDArrayValue.recordsAlongBottom_uint64 (ps : PrivShape) (x : RawNDArray UInt64) :
    (RawNDArrayValue.uint64 x).recordsAlongBottom ps =
      (x.recordsAlongBottom ps).map RawNDArrayValue.uint64 := rfl

/-- General-shape lemma: the per-record split's length equals the
    runtime shape's element at the record-axis index. Proved by
    induction on `ps`; uses only `recordAxisIdx` structure (no
    `hasOneRecordAxis` requirement, the equality holds structurally). -/
theorem RawNDArray.recordCount_eq_shape_at_recordAxisIdx
    (ps : PrivShape) (shape : List Nat) :
    recordCount ps shape =
      ((recordAxisIdx ps).bind (fun i => shape[i]?)).getD 0 := by
  induction ps generalizing shape with
  | nil => simp [recordCount, recordAxisIdx]
  | cons d rest ih =>
    cases d with
    | record =>
      cases shape with
      | nil => simp [recordCount, recordAxisIdx]
      | cons s rest' => simp [recordCount, recordAxisIdx]
    | fixed _ =>
      cases shape with
      | nil =>
        simp only [recordCount, recordAxisIdx]
        cases hRecIdx : recordAxisIdx rest with
        | none => simp
        | some i => simp
      | cons s rest' =>
        simp only [recordCount, recordAxisIdx]
        rw [ih rest']
        cases hRecIdx : recordAxisIdx rest with
        | none => simp
        | some i =>
          simp only [Option.map_some, Option.bind_some,
                     List.getElem?_cons_succ]

/-- Lifted to `RawNDArrayValue` by reducing the dtype cases through
    `exists_wrapRaw`. -/
theorem RawNDArrayValue.recordsAlongBottom_length_eq_shape_at_recordAxisIdx
    (ps : PrivShape) (v : RawNDArrayValue) (h : shapeValid ps v.shape) :
    (v.recordsAlongBottom ps).length =
      ((recordAxisIdx ps).bind (fun i => v.shape[i]?)).getD 0 := by
  obtain ⟨κ, raw, rfl⟩ := v.exists_wrapRaw
  simp only [RawNDArrayValue.recordsAlongBottom_wrapRaw,
             RawNDArrayValue.wrapRaw_shape, List.length_map]
  have hsh : shapeValid ps raw.shape := by
    simpa [RawNDArrayValue.wrapRaw_shape] using h
  rw [RawNDArray.recordsAlongBottom_length ps raw hsh]
  exact RawNDArray.recordCount_eq_shape_at_recordAxisIdx ps raw.shape

/-- For `pshape = [.fixed M, .record]` the per-record split has length
    equal to the runtime shape's second component (or `0` if the
    buffer's runtime shape is shorter than 2). Used by
    `shape2DFixedRecordNDArrayRule` so the extracted Python code can read
    the record count from the numpy ndarray's `.shape[1]` instead of
    going through the recursive `recordsAlongBottom` decomposition.
    The dtype cases collapse through `exists_wrapRaw`. -/
theorem RawNDArrayValue.recordsAlongBottom_length_fixed_record
    (M : Nat) (v : RawNDArrayValue) :
    (v.recordsAlongBottom [.fixed M, .record]).length =
      (v.shape[1]?).getD 0 := by
  obtain ⟨κ, raw, rfl⟩ := v.exists_wrapRaw
  simp only [RawNDArrayValue.recordsAlongBottom_wrapRaw,
             RawNDArrayValue.wrapRaw_shape, List.length_map]
  unfold RawNDArray.recordsAlongBottom RawNDArray.recordsAlongBottom.go
  cases hshape : raw.shape with
  | nil => simp
  | cons s0 rest =>
    cases rest with
    | nil =>
      simp only [RawNDArray.recordsAlongBottom.go, List.length_nil,
                 List.getElem?_cons_succ, List.getElem?_nil,
                 Option.getD_none]
    | cons s1 _ =>
      simp only [RawNDArray.recordsAlongBottom.go, List.length_ofFn,
                 List.getElem?_cons_succ, List.getElem?_cons_zero,
                 Option.getD_some]

/-- Buffer-level float64 lift for row-wise maps, including shape-changing
    maps. Non-float arms are identity branches. -/
@[reducible] def liftFloat64Buf (g : RawNDArray Float → RawNDArray Float) :
    RawNDArrayValue → RawNDArrayValue
  | .float64 x => .float64 (g x)
  | .int64 x => .int64 x
  | .uint64 x => .uint64 x

/-- Records bridge for `mapAxis0` under record-head pshapes: output records
    along `[.record, .fixed M]` are the per-row images of input records
    along `[.record, .fixed D]`. -/
theorem recordsAlongBottom_mapAxis0_float64_recordHead
    (M : ℕ) (D : PrivShape) (f : RawNDArray Float → RawNDArray Float)
    {x : RawNDArray Float} {N rest} (hsh : x.shape = N :: rest)
    (hlen : ∀ r, (f r).data.length = M)
    (hfsh : ∀ r, (f r).shape = [M]) :
    (RawNDArrayValue.float64 (x.mapAxis0 M f)).recordsAlongBottom
        (.record :: [.fixed M]) =
      ((RawNDArrayValue.float64 x).recordsAlongBottom (.record :: D)).map
        (liftFloat64Buf f) := by
  rw [RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.mapAxis0_splitAxis0 M f hsh hlen hfsh,
      RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArray.recordsAlongBottom_record_head,
      List.map_map, List.map_map]
  rfl

/-- Apply a per-row `RawNDArray Int64` function through the dtype union.
    Non-int64 arms are unchanged. -/
def RawNDArrayValue.mapRowsInt64 (g : RawNDArray Int64 → RawNDArray Int64) :
    RawNDArrayValue → RawNDArrayValue
  | .int64 x => .int64 (x.mapRows g)
  | .float64 x => .float64 x
  | .uint64 x => .uint64 x

/-! ### Cell-wise / row-wise lift of Int64 functions through `RawNDArrayValue`

`liftMapInt64` and `liftMapRowsInt64` lift cell- or row-level functions on
`RawNDArray Int64` to the runtime dtype union. Their record bridge lemmas
relate the transformed buffer to the corresponding per-record map. -/

/-- Lifted per-cell map: turn `.int64 raw` into `.int64 (raw.map proj)`;
    non-int64 arms are unchanged. -/
@[reducible] def liftMapInt64 (proj : Int64 → Int64) :
    RawNDArrayValue → RawNDArrayValue
  | .int64 x => .int64 (x.map proj)
  | .float64 x => .float64 x
  | .uint64 x => .uint64 x

theorem liftMapInt64_recordsAlongBottom (proj : Int64 → Int64) (ps : PrivShape) :
    ∀ (v : RawNDArrayValue),
    (liftMapInt64 proj v).recordsAlongBottom ps =
      (v.recordsAlongBottom ps).map (liftMapInt64 proj)
  | .int64 x => by
      show ((x.map proj).recordsAlongBottom ps).map RawNDArrayValue.int64 =
           ((x.recordsAlongBottom ps).map RawNDArrayValue.int64).map (liftMapInt64 proj)
      rw [List.map_map, RawNDArray.recordsAlongBottom_map, List.map_map]
      rfl
  | .float64 x => by
      show (x.recordsAlongBottom ps).map RawNDArrayValue.float64 =
           ((x.recordsAlongBottom ps).map RawNDArrayValue.float64).map (liftMapInt64 proj)
      rw [List.map_map]
      rfl
  | .uint64 x => by
      show (x.recordsAlongBottom ps).map RawNDArrayValue.uint64 =
           ((x.recordsAlongBottom ps).map RawNDArrayValue.uint64).map (liftMapInt64 proj)
      rw [List.map_map]
      rfl

/-- Cross-dtype cell-map lift: `.int64 x` maps to
    `.float64 (x.map proj)`. Non-int64 arms are identity junk arms used
    only to make record bridges unconditional. -/
@[reducible] def liftMapInt64ToFloat64 (proj : Int64 → Float) :
    RawNDArrayValue → RawNDArrayValue
  | .int64 x => .float64 (x.map proj)
  | .float64 x => .float64 x
  | .uint64 x => .uint64 x

theorem liftMapInt64ToFloat64_recordsAlongBottom
    (proj : Int64 → Float) (ps : PrivShape) :
    ∀ (v : RawNDArrayValue),
    (liftMapInt64ToFloat64 proj v).recordsAlongBottom ps =
      (v.recordsAlongBottom ps).map (liftMapInt64ToFloat64 proj)
  | .int64 x => by
      show ((x.map proj).recordsAlongBottom ps).map RawNDArrayValue.float64 =
           ((x.recordsAlongBottom ps).map RawNDArrayValue.int64).map
             (liftMapInt64ToFloat64 proj)
      rw [List.map_map, RawNDArray.recordsAlongBottom_map, List.map_map]
      rfl
  | .float64 x => by
      show (x.recordsAlongBottom ps).map RawNDArrayValue.float64 =
           ((x.recordsAlongBottom ps).map RawNDArrayValue.float64).map
             (liftMapInt64ToFloat64 proj)
      rw [List.map_map]
      rfl
  | .uint64 x => by
      show (x.recordsAlongBottom ps).map RawNDArrayValue.uint64 =
           ((x.recordsAlongBottom ps).map RawNDArrayValue.uint64).map
             (liftMapInt64ToFloat64 proj)
      rw [List.map_map]
      rfl

/-- Cross-dtype cell-map lift from float64 to int64. Other dtype arms are
    unchanged so the records bridge is unconditional. -/
@[reducible] def liftMapFloatToInt64 (proj : Float → Int64) :
    RawNDArrayValue → RawNDArrayValue
  | .float64 x => .int64 (x.map proj)
  | .int64 x => .int64 x
  | .uint64 x => .uint64 x

theorem liftMapFloatToInt64_recordsAlongBottom (proj : Float → Int64) (ps : PrivShape) :
    ∀ (v : RawNDArrayValue),
    (liftMapFloatToInt64 proj v).recordsAlongBottom ps =
      (v.recordsAlongBottom ps).map (liftMapFloatToInt64 proj)
  | .float64 x => by
      show ((x.map proj).recordsAlongBottom ps).map RawNDArrayValue.int64 =
           ((x.recordsAlongBottom ps).map RawNDArrayValue.float64).map
             (liftMapFloatToInt64 proj)
      rw [List.map_map, RawNDArray.recordsAlongBottom_map, List.map_map]
      rfl
  | .int64 x => by
      show (x.recordsAlongBottom ps).map RawNDArrayValue.int64 =
           ((x.recordsAlongBottom ps).map RawNDArrayValue.int64).map
             (liftMapFloatToInt64 proj)
      rw [List.map_map]
      rfl
  | .uint64 x => by
      show (x.recordsAlongBottom ps).map RawNDArrayValue.uint64 =
           ((x.recordsAlongBottom ps).map RawNDArrayValue.uint64).map
             (liftMapFloatToInt64 proj)
      rw [List.map_map]
      rfl

/-- Float-endomorphic cell-map lift. Other dtype arms are unchanged so the
    records bridge is unconditional. -/
@[reducible] def liftMapFloat64 (proj : Float → Float) :
    RawNDArrayValue → RawNDArrayValue
  | .float64 x => .float64 (x.map proj)
  | .int64 x => .int64 x
  | .uint64 x => .uint64 x

theorem liftMapFloat64_recordsAlongBottom (proj : Float → Float) (ps : PrivShape) :
    ∀ (v : RawNDArrayValue),
    (liftMapFloat64 proj v).recordsAlongBottom ps =
      (v.recordsAlongBottom ps).map (liftMapFloat64 proj)
  | .float64 x => by
      show ((x.map proj).recordsAlongBottom ps).map RawNDArrayValue.float64 =
           ((x.recordsAlongBottom ps).map RawNDArrayValue.float64).map
             (liftMapFloat64 proj)
      rw [List.map_map, RawNDArray.recordsAlongBottom_map, List.map_map]
      rfl
  | .int64 x => by
      show (x.recordsAlongBottom ps).map RawNDArrayValue.int64 =
           ((x.recordsAlongBottom ps).map RawNDArrayValue.int64).map
             (liftMapFloat64 proj)
      rw [List.map_map]
      rfl
  | .uint64 x => by
      show (x.recordsAlongBottom ps).map RawNDArrayValue.uint64 =
           ((x.recordsAlongBottom ps).map RawNDArrayValue.uint64).map
             (liftMapFloat64 proj)
      rw [List.map_map]
      rfl

/-- Lift a row-wise int64 buffer transform through `RawNDArrayValue`.
    Non-int64 arms are unchanged. -/
@[reducible] def liftMapRowsInt64 (f : RawNDArray Int64 → RawNDArray Int64) :
    RawNDArrayValue → RawNDArrayValue
  | .int64 x => .int64 (f x)
  | .float64 x => .float64 x
  | .uint64 x => .uint64 x

/-- Records bridge for record-head shapes: applying `RawNDArray.mapRows f`
    to the int64 buffer corresponds to mapping `liftMapRowsInt64 f` over
    the axis-0 records. -/
theorem recordsAlongBottom_liftMapRowsInt64_recordHead
    (f : RawNDArray Int64 → RawNDArray Int64)
    (raw : RawNDArray Int64) (rest : PrivShape)
    (hvalid : raw.Valid)
    (hfshape : ∀ r, (f r).shape = r.shape)
    (hflen : ∀ shape data, (f ⟨shape, data⟩).data.length = data.length) :
    (RawNDArrayValue.int64 (raw.mapRows f)).recordsAlongBottom (.record :: rest)
      = ((RawNDArrayValue.int64 raw).recordsAlongBottom (.record :: rest)).map
          (liftMapRowsInt64 f) := by
  rw [RawNDArrayValue.recordsAlongBottom_int64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArrayValue.recordsAlongBottom_int64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.splitAxis0_mapRows_eq f raw hvalid hfshape hflen,
      List.map_map, List.map_map]
  rfl

/-- Float mirror of `liftMapRowsInt64` (shape-preserving row maps). -/
@[reducible] def liftMapRowsFloat64 (f : RawNDArray Float → RawNDArray Float) :
    RawNDArrayValue → RawNDArrayValue
  | .float64 x => .float64 (f x)
  | .int64 x => .int64 x
  | .uint64 x => .uint64 x

/-- Binary float64 cellwise lift:
    `.float64 a, .float64 b ↦ .float64 (a.zipWith proj b)`. All
    non-float dtype combinations fall through to the first input
    (junk arm); consumers exclude these via float-domain checks on
    both inputs. -/
@[reducible] def liftZipFloat64 (proj : Float → Float → Float) :
    RawNDArrayValue → RawNDArrayValue → RawNDArrayValue
  | .float64 a, .float64 b => .float64 (a.zipWith proj b)
  | v, _ => v

/-- Records bridge for `liftZipFloat64` over any pshape. The
    shape-preserving cellwise zip on the float64 buffer matches the
    value-level `liftZipFloat64` zip on the runtime-tagged values,
    under same-shape and `Valid` preconditions. -/
theorem recordsAlongBottom_liftZipFloat64
    (proj : Float → Float → Float)
    (a b : RawNDArray Float) (ps : PrivShape)
    (ha : a.Valid) (hb : b.Valid) (hsh : a.shape = b.shape) :
    (RawNDArrayValue.float64 (a.zipWith proj b)).recordsAlongBottom ps
      = List.zipWith (liftZipFloat64 proj)
          ((RawNDArrayValue.float64 a).recordsAlongBottom ps)
          ((RawNDArrayValue.float64 b).recordsAlongBottom ps) := by
  rw [RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArray.recordsAlongBottom_zipWith ps proj a b ha hb hsh]
  apply List.ext_getElem
  · simp [List.length_zipWith]
  · intro i hi _
    simp only [List.getElem_map, List.getElem_zipWith, liftZipFloat64]

/-- Same-aligned inputs have equal raw shapes. This rule-facing helper
    closes the source-alignment-derived chain
    `shared source ⟹ equal record counts ⟹ raw shape equality` in
    one step. Both inputs share a single `xs : List σ` (the shared
    source), so their records have the same length; combined with
    `shapeValid` for both and `hasOneRecordAxis` on the common pshape,
    the runtime shapes are equal via `shapeValid_unique_record_axis_eq`. -/
theorem ndarray_raw_shape_eq_via_shared_source
    {ps : PrivShape} (hone : hasOneRecordAxis ps)
    {raw1 raw2 : RawNDArray Float}
    (hsh1 : shapeValid ps raw1.shape) (hsh2 : shapeValid ps raw2.shape)
    {σ : Type} {proj1 proj2 : σ → RawNDArrayValue} {xs : List σ}
    (h1 : (RawNDArrayValue.float64 raw1).recordsAlongBottom ps = xs.map proj1)
    (h2 : (RawNDArrayValue.float64 raw2).recordsAlongBottom ps = xs.map proj2) :
    raw1.shape = raw2.shape := by
  have llen_raw1 : (raw1.recordsAlongBottom ps).length = xs.length := by
    have h := congrArg List.length h1
    simp only [RawNDArrayValue.recordsAlongBottom_float64, List.length_map] at h
    exact h
  have llen_raw2 : (raw2.recordsAlongBottom ps).length = xs.length := by
    have h := congrArg List.length h2
    simp only [RawNDArrayValue.recordsAlongBottom_float64, List.length_map] at h
    exact h
  have hrc : recordCount ps raw1.shape = recordCount ps raw2.shape := by
    rw [← RawNDArray.recordsAlongBottom_length _ _ hsh1,
        ← RawNDArray.recordsAlongBottom_length _ _ hsh2,
        llen_raw1, llen_raw2]
  exact shapeValid_unique_record_axis_eq _ hone hsh1 hsh2 hrc

/-- Value-level lift for "record axis at position 0" reshape: takes a
    per-record `RawNDArrayValue` and relabels its inner shape to
    `suffix_new`. Used as the per-row translator in the records
    bridge for `reshape` with `c = 1`. The underlying data is
    untouched; only the shape is rewritten (Lean reshape is
    metadata-only). -/
@[reducible] def liftReshapeRecord (suffix_new : List Nat) :
    RawNDArrayValue → RawNDArrayValue
  | .int64 r => .int64 ⟨suffix_new, r.data⟩
  | .float64 r => .float64 ⟨suffix_new, r.data⟩
  | .uint64 r => .uint64 ⟨suffix_new, r.data⟩

/-- Records bridge for record-head reshape at the value level. -/
theorem recordsAlongBottom_reshape_recordHead_float64
    {B : Nat} {suffix_old suffix_new : List Nat} {a : RawNDArray Float}
    (hsh : a.shape = B :: suffix_old)
    (heq : suffix_old.natProd = suffix_new.natProd) :
    ((RawNDArrayValue.float64
        (RawNDArray.reshape a (B :: suffix_new))).recordsAlongBottom
      (.record :: suffix_new.map .fixed))
      = ((RawNDArrayValue.float64 a).recordsAlongBottom
          (.record :: suffix_old.map .fixed)).map (liftReshapeRecord suffix_new) := by
  rw [RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.reshape_splitAxis0 hsh heq]
  simp only [List.map_map]
  apply List.map_congr_left
  intro r _
  rfl

/-- Int64 mirror. -/
theorem recordsAlongBottom_reshape_recordHead_int64
    {B : Nat} {suffix_old suffix_new : List Nat} {a : RawNDArray Int64}
    (hsh : a.shape = B :: suffix_old)
    (heq : suffix_old.natProd = suffix_new.natProd) :
    ((RawNDArrayValue.int64
        (RawNDArray.reshape a (B :: suffix_new))).recordsAlongBottom
      (.record :: suffix_new.map .fixed))
      = ((RawNDArrayValue.int64 a).recordsAlongBottom
          (.record :: suffix_old.map .fixed)).map (liftReshapeRecord suffix_new) := by
  rw [RawNDArrayValue.recordsAlongBottom_int64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArrayValue.recordsAlongBottom_int64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.reshape_splitAxis0 hsh heq]
  simp only [List.map_map]
  apply List.map_congr_left
  intro r _
  rfl

/-- UInt64 mirror. -/
theorem recordsAlongBottom_reshape_recordHead_uint64
    {B : Nat} {suffix_old suffix_new : List Nat} {a : RawNDArray UInt64}
    (hsh : a.shape = B :: suffix_old)
    (heq : suffix_old.natProd = suffix_new.natProd) :
    ((RawNDArrayValue.uint64
        (RawNDArray.reshape a (B :: suffix_new))).recordsAlongBottom
      (.record :: suffix_new.map .fixed))
      = ((RawNDArrayValue.uint64 a).recordsAlongBottom
          (.record :: suffix_old.map .fixed)).map (liftReshapeRecord suffix_new) := by
  rw [RawNDArrayValue.recordsAlongBottom_uint64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArrayValue.recordsAlongBottom_uint64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.reshape_splitAxis0 hsh heq]
  simp only [List.map_map]
  apply List.map_congr_left
  intro r _
  rfl

/-- Dtype-polymorphic records bridge for record-head reshape. The
    dispatcher collapses through `exists_wrapRaw` and the per-dtype
    lemmas above. -/
theorem recordsAlongBottom_reshape_recordHead
    {B : Nat} {suffix_old suffix_new : List Nat} {v : RawNDArrayValue}
    (hsh : v.shape = B :: suffix_old)
    (heq : suffix_old.natProd = suffix_new.natProd) :
    ((v.reshape (B :: suffix_new)).recordsAlongBottom
      (.record :: suffix_new.map .fixed))
      = (v.recordsAlongBottom (.record :: suffix_old.map .fixed)).map
          (liftReshapeRecord suffix_new) := by
  obtain ⟨κ, raw, rfl⟩ := v.exists_wrapRaw
  have h : raw.shape = B :: suffix_old := by
    rw [← RawNDArrayValue.wrapRaw_shape κ raw]; exact hsh
  cases κ with
  | int64 => exact recordsAlongBottom_reshape_recordHead_int64 h heq
  | float64 => exact recordsAlongBottom_reshape_recordHead_float64 h heq
  | uint64 => exact recordsAlongBottom_reshape_recordHead_uint64 h heq

/-- Records bridge for general-position reshape on a `RawNDArray α`
    (used as the building block for the dtype-polymorphic
    `recordsAlongBottom_reshape_general` below). Under the c=1
    paper condition `preIn.natProd = preOut.natProd ∧
    postIn.natProd = postOut.natProd`, the per-record flat slice
    formula (`extractRecord data pre.natProd B post.natProd r`) is
    independent of how `pre*post` is split — so input record b's
    data equals output record b's data, modulo shape relabel. -/
theorem RawNDArray.recordsAlongBottom_reshape_general_buf
    {α : Type} {preIn postIn preOut postOut : List ℕ} {B : ℕ}
    {a : RawNDArray α}
    (hsh : a.shape = preIn ++ B :: postIn)
    (h_pre : preIn.natProd = preOut.natProd)
    (h_post : postIn.natProd = postOut.natProd) :
    (RawNDArray.reshape a (preOut ++ B :: postOut)).recordsAlongBottom
        (preOut.map PrivDim.fixed ++ PrivDim.record :: postOut.map PrivDim.fixed)
      = (a.recordsAlongBottom
          (preIn.map PrivDim.fixed ++ PrivDim.record :: postIn.map PrivDim.fixed)).map
        (fun r => (⟨preOut ++ postOut, r.data⟩ : RawNDArray α)) := by
  -- Both sides reduce via the general-axis records bridge.
  show RawNDArray.recordsAlongBottom (α := α) _
      (⟨preOut ++ B :: postOut, a.data⟩ : RawNDArray α) = _
  rw [RawNDArray.recordsAlongBottom_general_axis preOut B postOut a.data]
  -- For the RHS, rewrite a as ⟨preIn ++ B :: postIn, a.data⟩ to apply the bridge.
  conv_rhs =>
    rw [show a = (⟨preIn ++ B :: postIn, a.data⟩ : RawNDArray α) by
          cases a; congr]
    rw [RawNDArray.recordsAlongBottom_general_axis preIn B postIn a.data]
  rw [show preIn.natProd = preOut.natProd from h_pre,
      show postIn.natProd = postOut.natProd from h_post]
  apply List.ext_getElem
  · simp [List.length_ofFn]
  · intro i hi₁ _
    rw [List.length_ofFn] at hi₁
    rw [List.getElem_ofFn, List.getElem_map, List.getElem_ofFn]

/-- Dtype-polymorphic records bridge for general-position reshape.
    Under the c=1 paper condition
    `preIn.natProd = preOut.natProd ∧ postIn.natProd = postOut.natProd`,
    output records equal input records under
    `liftReshapeRecord (preOut ++ postOut)`. -/
theorem recordsAlongBottom_reshape_general
    {preIn postIn preOut postOut : List ℕ} {B : ℕ} {v : RawNDArrayValue}
    (hsh : v.shape = preIn ++ B :: postIn)
    (h_pre : preIn.natProd = preOut.natProd)
    (h_post : postIn.natProd = postOut.natProd) :
    ((v.reshape (preOut ++ B :: postOut)).recordsAlongBottom
        (preOut.map PrivDim.fixed ++ PrivDim.record :: postOut.map PrivDim.fixed))
      = (v.recordsAlongBottom
          (preIn.map PrivDim.fixed ++ PrivDim.record :: postIn.map PrivDim.fixed)).map
        (liftReshapeRecord (preOut ++ postOut)) := by
  -- The dtype cases collapse through `exists_wrapRaw`,
  -- `recordsAlongBottom_wrapRaw`, and `reshape_wrapRaw`.
  obtain ⟨κ, raw, rfl⟩ := v.exists_wrapRaw
  have h : raw.shape = preIn ++ B :: postIn := by
    rw [← RawNDArrayValue.wrapRaw_shape κ raw]; exact hsh
  simp only [RawNDArrayValue.reshape_wrapRaw,
             RawNDArrayValue.recordsAlongBottom_wrapRaw,
             RawNDArray.recordsAlongBottom_reshape_general_buf h h_pre h_post,
             List.map_map]
  apply List.map_congr_left; intro r _
  cases κ <;> rfl

theorem recordsAlongBottom_liftMapRowsFloat64_recordHead
    (f : RawNDArray Float → RawNDArray Float)
    (raw : RawNDArray Float) (rest : PrivShape)
    (hvalid : raw.Valid)
    (hfshape : ∀ r, (f r).shape = r.shape)
    (hflen : ∀ shape data, (f ⟨shape, data⟩).data.length = data.length) :
    (RawNDArrayValue.float64 (raw.mapRows f)).recordsAlongBottom (.record :: rest)
      = ((RawNDArrayValue.float64 raw).recordsAlongBottom (.record :: rest)).map
          (liftMapRowsFloat64 f) := by
  rw [RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArrayValue.recordsAlongBottom_float64,
      RawNDArray.recordsAlongBottom_record_head,
      RawNDArray.splitAxis0_mapRows_eq f raw hvalid hfshape hflen,
      List.map_map, List.map_map]
  rfl

/-- Records of `.int64 raw` cast to math-`Int` view: bridges
    `(.int64 raw).recordsAlongBottom ps |>.map .intView` with
    `raw.intView.recordsAlongBottom ps`. -/
theorem RawNDArrayValue.recordsAlongBottom_int64_intView_map
    (ps : PrivShape) (raw : RawNDArray Int64) :
    ((RawNDArrayValue.int64 raw).recordsAlongBottom ps).map RawNDArrayValue.intView =
      raw.intView.recordsAlongBottom ps := by
  rw [RawNDArrayValue.recordsAlongBottom_int64, List.map_map,
      RawNDArray.recordsAlongBottom_map]
  rfl

/-! ### `PrivNDArrayStorage` operations and laws -/

namespace PrivNDArrayStorage

@[reducible] def value : PrivNDArrayStorage → RawNDArrayValue
  | .plain v => v
  | .latticeFloat64 raw p => .float64 (RawNDArray.descaleInt64ToFloat64 raw p.k)

@[simp] theorem value_plain (v : RawNDArrayValue) :
    (PrivNDArrayStorage.plain v).value = v := rfl

@[simp] theorem value_latticeFloat64
    (raw : RawNDArray Int64) (p : NDArrayFloat64LatticeProvenance) :
    (PrivNDArrayStorage.latticeFloat64 raw p).value =
      .float64 (RawNDArray.descaleInt64ToFloat64 raw p.k) := rfl

@[reducible] def records (storage : PrivNDArrayStorage) (ps : PrivShape) : List RawNDArrayValue :=
  match storage with
  | .plain raw => raw.recordsAlongBottom ps
  | .latticeFloat64 raw _ => (raw.recordsAlongBottom ps).map RawNDArrayValue.int64

@[simp] theorem records_plain (raw : RawNDArrayValue) (ps : PrivShape) :
    (PrivNDArrayStorage.plain raw).records ps = raw.recordsAlongBottom ps := rfl

@[simp] theorem records_latticeFloat64
    (raw : RawNDArray Int64) (p : NDArrayFloat64LatticeProvenance) (ps : PrivShape) :
    (PrivNDArrayStorage.latticeFloat64 raw p).records ps =
      (raw.recordsAlongBottom ps).map RawNDArrayValue.int64 := rfl

@[reducible]
def reshape (storage : PrivNDArrayStorage) (newShape : List Nat) :
    PrivNDArrayStorage :=
  match storage with
  | .plain raw => .plain (raw.reshape newShape)
  | .latticeFloat64 raw p => .latticeFloat64 (raw.reshape newShape) p

/-- Swap the first two axes while preserving the storage variant and lattice
    provenance. -/
@[reducible, python_unfold]
def swapAxes01 : PrivNDArrayStorage → PrivNDArrayStorage
  | .plain raw => .plain raw.swapAxes01
  | .latticeFloat64 raw p => .latticeFloat64 raw.swapAxes01 p

@[simp] theorem reshape_plain (raw : RawNDArrayValue) (newShape : List Nat) :
    (PrivNDArrayStorage.plain raw).reshape newShape =
      .plain (raw.reshape newShape) := rfl

@[simp] theorem reshape_latticeFloat64
    (raw : RawNDArray Int64) (p : NDArrayFloat64LatticeProvenance)
    (newShape : List Nat) :
    (PrivNDArrayStorage.latticeFloat64 raw p).reshape newShape =
      .latticeFloat64 (raw.reshape newShape) p := rfl

@[simp] theorem reshape_value (storage : PrivNDArrayStorage) (newShape : List Nat) :
    (storage.reshape newShape).value = storage.value.reshape newShape := by
  cases storage with
  | plain raw => rfl
  | latticeFloat64 raw p =>
      change RawNDArrayValue.float64
          (RawNDArray.descaleInt64ToFloat64 (raw.reshape newShape) p.k) =
        RawNDArrayValue.float64
          ((RawNDArray.descaleInt64ToFloat64 raw p.k).reshape newShape)
      rw [RawNDArray.descaleInt64ToFloat64_reshape]

theorem records_reshape_recordHead
    (storage : PrivNDArrayStorage) {B : Nat} {suffix_old suffix_new : List Nat}
    (hsh : storage.value.shape = B :: suffix_old)
    (heq : suffix_old.natProd = suffix_new.natProd) :
    (storage.reshape (B :: suffix_new)).records
        (.record :: suffix_new.map .fixed) =
      (storage.records (.record :: suffix_old.map .fixed)).map
        (liftReshapeRecord suffix_new) := by
  cases storage with
  | plain raw =>
      exact recordsAlongBottom_reshape_recordHead hsh heq
  | latticeFloat64 raw p =>
      have hraw_shape : raw.shape = B :: suffix_old := by
        have h := hsh
        rw [PrivNDArrayStorage.value_latticeFloat64,
          RawNDArrayValue.shape_float64,
          RawNDArray.descaleInt64ToFloat64_shape] at h
        exact h
      change
        ((RawNDArrayValue.int64 (raw.reshape (B :: suffix_new))).recordsAlongBottom
            (.record :: suffix_new.map .fixed)) =
          ((RawNDArrayValue.int64 raw).recordsAlongBottom
            (.record :: suffix_old.map .fixed)).map
            (liftReshapeRecord suffix_new)
      exact recordsAlongBottom_reshape_recordHead_int64 hraw_shape heq

theorem records_reshape_general
    (storage : PrivNDArrayStorage) {preIn postIn preOut postOut : List Nat}
    {B : Nat}
    (hsh : storage.value.shape = preIn ++ B :: postIn)
    (h_pre : preIn.natProd = preOut.natProd)
    (h_post : postIn.natProd = postOut.natProd) :
    (storage.reshape (preOut ++ B :: postOut)).records
        (preOut.map .fixed ++ .record :: postOut.map .fixed) =
      (storage.records (preIn.map .fixed ++ .record :: postIn.map .fixed)).map
        (liftReshapeRecord (preOut ++ postOut)) := by
  cases storage with
  | plain raw =>
      exact recordsAlongBottom_reshape_general hsh h_pre h_post
  | latticeFloat64 raw p =>
      have hraw_shape : raw.shape = preIn ++ B :: postIn := by
        have h := hsh
        rw [PrivNDArrayStorage.value_latticeFloat64,
          RawNDArrayValue.shape_float64,
          RawNDArray.descaleInt64ToFloat64_shape] at h
        exact h
      change
        ((RawNDArrayValue.int64
            (raw.reshape (preOut ++ B :: postOut))).recordsAlongBottom
            (preOut.map .fixed ++ .record :: postOut.map .fixed)) =
          ((RawNDArrayValue.int64 raw).recordsAlongBottom
            (preIn.map .fixed ++ .record :: postIn.map .fixed)).map
            (liftReshapeRecord (preOut ++ postOut))
      exact recordsAlongBottom_reshape_general
        (v := RawNDArrayValue.int64 raw)
        (hsh := by simpa [RawNDArrayValue.shape_int64] using hraw_shape)
        h_pre h_post

@[reducible] def valueRecord (storage : PrivNDArrayStorage) :
    RawNDArrayValue → RawNDArrayValue :=
  match storage with
  | .plain _ => id
  | .latticeFloat64 _ p =>
      fun rec => .float64 (RawNDArray.descaleInt64ToFloat64 rec.toInt64 p.k)

theorem value_recordsAlongBottom_eq_records_map_valueRecord
    (storage : PrivNDArrayStorage) (ps : PrivShape) :
    storage.value.recordsAlongBottom ps =
      (storage.records ps).map storage.valueRecord := by
  cases storage with
  | plain raw =>
      simp [PrivNDArrayStorage.value, PrivNDArrayStorage.records,
        PrivNDArrayStorage.valueRecord]
  | latticeFloat64 raw p =>
      rw [PrivNDArrayStorage.value, PrivNDArrayStorage.records,
        PrivNDArrayStorage.valueRecord,
        RawNDArrayValue.recordsAlongBottom_float64]
      simp only [RawNDArray.descaleInt64ToFloat64,
        RawNDArray.castInt64ToFloat64, RawNDArray.mulConstFloat]
      rw [RawNDArray.recordsAlongBottom_map, List.map_map]
      change
        List.map (RawNDArrayValue.float64 ∘
            RawNDArray.map (fun v => v * ScalarPrim.pow2NegNat p.k))
          ((RawNDArray.map Int64.toFloat raw).recordsAlongBottom ps) =
        List.map
          (fun rec =>
            RawNDArrayValue.float64
              (RawNDArray.map (fun v => v * ScalarPrim.pow2NegNat p.k)
                (RawNDArray.map Int64.toFloat rec.toInt64)))
          (List.map RawNDArrayValue.int64 (RawNDArray.recordsAlongBottom ps raw))
      rw [RawNDArray.recordsAlongBottom_map, List.map_map]
      rw [List.map_map]
      rfl

@[reducible] def ControlRel : PrivNDArrayStorage → PrivNDArrayStorage → Prop
  | .plain _, .plain _ => True
  | .latticeFloat64 _ p, .latticeFloat64 _ p' => p = p'
  | .plain _, .latticeFloat64 _ _ => False
  | .latticeFloat64 _ _, .plain _ => False

theorem ControlRel.refl (storage : PrivNDArrayStorage) :
    ControlRel storage storage := by
  cases storage <;> simp [ControlRel]

theorem valueRecord_eq_of_controlRel
    {storage storage' : PrivNDArrayStorage}
    (h : ControlRel storage storage') :
    storage.valueRecord = storage'.valueRecord := by
  cases storage with
  | plain raw =>
      cases storage' with
      | plain raw' => rfl
      | latticeFloat64 raw' p' => simp [ControlRel] at h
  | latticeFloat64 raw p =>
      cases storage' with
      | plain raw' => simp [ControlRel] at h
      | latticeFloat64 raw' p' =>
          simp [ControlRel] at h
          subst h
          rfl

theorem reshape_controlRel {storage storage' : PrivNDArrayStorage}
    (newShape newShape' : List Nat) (h : ControlRel storage storage') :
    ControlRel (storage.reshape newShape) (storage'.reshape newShape') := by
  cases storage with
  | plain raw =>
      cases storage' with
      | plain raw' => trivial
      | latticeFloat64 raw' p' => simp [ControlRel] at h
  | latticeFloat64 raw p =>
      cases storage' with
      | plain raw' => simp [ControlRel] at h
      | latticeFloat64 raw' p' =>
          simp [ControlRel] at h ⊢
          exact h

end PrivNDArrayStorage

/-! ### `PrivNDArray` operations and laws -/

namespace PrivNDArray

@[reducible, python_unfold] def value (v : PrivNDArray) : RawNDArrayValue :=
  v.storage.value

@[simp] theorem value_mk
    (storage : PrivNDArrayStorage) (pshape : PrivShape) (align : AlignTag)
    (bound : ℕ) (domain : NDArrayDomain) (maxRecords : Option ℕ) :
    ({ storage, pshape, align, bound, domain, maxRecords } : PrivNDArray).value =
      storage.value := rfl

@[simp] theorem value_mk_plain
    (raw : RawNDArrayValue) (pshape : PrivShape) (align : AlignTag)
    (bound : ℕ) (domain : NDArrayDomain) (maxRecords : Option ℕ) :
    ({ storage := .plain raw, pshape, align, bound, domain, maxRecords } :
      PrivNDArray).value = raw := rfl

@[simp] theorem value_mk_latticeFloat64
    (raw : RawNDArray Int64) (p : NDArrayFloat64LatticeProvenance)
    (pshape : PrivShape) (align : AlignTag)
    (bound : ℕ) (domain : NDArrayDomain) (maxRecords : Option ℕ) :
    ({ storage := .latticeFloat64 raw p, pshape, align, bound, domain,
       maxRecords } : PrivNDArray).value =
      .float64 (RawNDArray.descaleInt64ToFloat64 raw p.k) := rfl

@[reducible] def records (v : PrivNDArray) : List RawNDArrayValue :=
  v.storage.records v.pshape

theorem value_recordsAlongBottom_eq_records_map_valueRecord (v : PrivNDArray) :
    v.value.recordsAlongBottom v.pshape =
      v.records.map v.storage.valueRecord := by
  exact PrivNDArrayStorage.value_recordsAlongBottom_eq_records_map_valueRecord
    v.storage v.pshape

theorem records_eq_value_recordsAlongBottom_of_dtype_int64
    (v : PrivNDArray) (hdt : v.value.dtype = .int64) :
    v.records = v.value.recordsAlongBottom v.pshape := by
  cases v with
  | mk storage pshape align bound domain maxRecords =>
      cases storage with
      | plain raw =>
          simp [PrivNDArray.records, PrivNDArray.value,
            PrivNDArrayStorage.records, PrivNDArrayStorage.value]
      | latticeFloat64 raw p =>
          simp [RawNDArrayValue.dtype] at hdt

theorem records_eq_value_recordsAlongBottom_of_dtype_uint64
    (v : PrivNDArray) (hdt : v.value.dtype = .uint64) :
    v.records = v.value.recordsAlongBottom v.pshape := by
  cases v with
  | mk storage pshape align bound domain maxRecords =>
      cases storage with
      | plain raw =>
          simp [PrivNDArray.records, PrivNDArray.value,
            PrivNDArrayStorage.records, PrivNDArrayStorage.value]
      | latticeFloat64 raw p =>
          simp [RawNDArrayValue.dtype] at hdt

end PrivNDArray

/-- Per-record domain check for ndarrays. The `RawNDArrayValue` record
    is dtype-tagged; each domain constructor matches against its
    expected dtype. Dtype mismatch falls through (e.g., `.any d` on a
    record with different `dtype` evaluates to `False`); this folds
    the dtype-match invariant into the per-record check, so
    `MetadataComponent.DomainValid` does not need a separate `value.dtype = domain.dtype`
    conjunct. -/
def NDArrayDomain.checkRawRecord : NDArrayDomain → RawNDArrayValue → Prop
  | .int64 linf? l1? l2?, .int64 rec =>
      (∀ B, linf? = some B → RawNDArray.checkLinfLe B rec) ∧
      (∀ C, l1? = some C → RawNDArray.checkL1Le C rec) ∧
      (∀ C, l2? = some C → RawNDArray.checkL2SqLe C rec)
  | .int64 _ _ _, .float64 _ => False
  | .int64 _ _ _, .uint64 _ => False
  | .float64 finite _ _ _, .float64 rec =>
      finite = true → ∀ c ∈ rec.data, c.isFinite = true
  | .float64 _ _ _ _, .int64 _ => False
  | .float64 _ _ _ _, .uint64 _ => False
  | .uint64 linf?, .uint64 rec =>
      -- Cell-level linf bound for UInt64 labels.
      ∀ B, linf? = some B → ∀ c ∈ rec.data, c.toNat ≤ B
  | .uint64 _, .int64 _ => False
  | .uint64 _, .float64 _ => False

/-- Proof-facing interpretation of exact dyadic float64 provenance for
one record. Runtime storage carries the integer witness; this predicate
states that the public float record is exactly the descale of some int64
record satisfying the integer-side domain facts. -/
@[reducible] def NDArrayFloat64LatticeProvenance.checkRawRecord
    (p : NDArrayFloat64LatticeProvenance) (rec : RawNDArrayValue) : Prop :=
  match rec with
  | .float64 raw =>
      ∃ rawI : RawNDArray Int64,
        raw = RawNDArray.descaleInt64ToFloat64 rawI p.k ∧
        NDArrayDomain.checkRawRecord (.int64 p.linf? p.l1? p.l2?) (.int64 rawI)
  | _ => False

/-- Discharge `checkRawRecord` for the fact-free int64 domain from dtype
    agreement. -/
theorem NDArrayDomain.checkRawRecord_top_int64 {rec : RawNDArrayValue}
    (h : rec.dtype = .int64) :
    NDArrayDomain.checkRawRecord (.int64 none none none) rec := by
  cases rec with
  | int64 r => simp [NDArrayDomain.checkRawRecord]
  | float64 _ => simp [RawNDArrayValue.dtype] at h
  | uint64 _ => simp [RawNDArrayValue.dtype] at h

/-- Float mirror: the claim-free float64 domain (finite = false). -/
theorem NDArrayDomain.checkRawRecord_top_float64 {rec : RawNDArrayValue}
    (h : rec.dtype = .float64) :
    NDArrayDomain.checkRawRecord (.float64 false none none none) rec := by
  cases rec with
  | float64 r => simp [NDArrayDomain.checkRawRecord]
  | int64 _ => simp [RawNDArrayValue.dtype] at h
  | uint64 _ => simp [RawNDArrayValue.dtype] at h

theorem NDArrayDomain.checkRawRecord_float64_nonfinite
    {rec : RawNDArrayValue} {linf? l1? l2? : Option Float}
    (h : rec.dtype = .float64) :
    NDArrayDomain.checkRawRecord (.float64 false linf? l1? l2?) rec := by
  cases rec with
  | float64 r => simp [NDArrayDomain.checkRawRecord]
  | int64 _ => simp [RawNDArrayValue.dtype] at h
  | uint64 _ => simp [RawNDArrayValue.dtype] at h

/-- UInt64 mirror: the claim-free uint64 domain. -/
theorem NDArrayDomain.checkRawRecord_top_uint64 {rec : RawNDArrayValue}
    (h : rec.dtype = .uint64) :
    NDArrayDomain.checkRawRecord (.uint64 none) rec := by
  cases rec with
  | uint64 r => simp [NDArrayDomain.checkRawRecord]
  | int64 _ => simp [RawNDArrayValue.dtype] at h
  | float64 _ => simp [RawNDArrayValue.dtype] at h

/-- Domain check is preserved under per-record reshape (`liftReshapeRecord`
    only relabels shape, not data; all `checkRawRecord` arms read
    `rec.data` only: l1/l2/linf via `map`+sum, finite via cell scan). -/
theorem NDArrayDomain.checkRawRecord_liftReshapeRecord
    (dom : NDArrayDomain) (suffix : List Nat) (rec : RawNDArrayValue) :
    NDArrayDomain.checkRawRecord dom (liftReshapeRecord suffix rec) ↔
      NDArrayDomain.checkRawRecord dom rec := by
  cases dom <;> cases rec <;>
    simp [NDArrayDomain.checkRawRecord,
      RawNDArray.checkLinfLe, RawNDArray.checkL1Le, RawNDArray.checkL2SqLe,
      RawNDArray.l1Norm, RawNDArray.l2NormSq, RawNDArray.map]

/-- Lattice provenance checks are preserved under per-record reshape:
    the float record and its int64 witness are relabelled to the same
    suffix while their data is unchanged. -/
theorem NDArrayFloat64LatticeProvenance.checkRawRecord_liftReshapeRecord
    (p : NDArrayFloat64LatticeProvenance) (suffix : List Nat)
    (rec : RawNDArrayValue) :
    NDArrayFloat64LatticeProvenance.checkRawRecord p
        (liftReshapeRecord suffix rec) ↔
      NDArrayFloat64LatticeProvenance.checkRawRecord p rec := by
  cases rec with
  | int64 r =>
      simp [NDArrayFloat64LatticeProvenance.checkRawRecord]
  | uint64 r =>
      simp [NDArrayFloat64LatticeProvenance.checkRawRecord]
  | float64 raw =>
      constructor
      · intro h
        rcases h with ⟨rawI, hraw, hcheck⟩
        refine ⟨⟨raw.shape, rawI.data⟩, ?_, ?_⟩
        · cases raw with
          | mk sh data =>
            cases rawI with
            | mk ish idata =>
              simp [RawNDArray.descaleInt64ToFloat64,
                RawNDArray.castInt64ToFloat64, RawNDArray.mulConstFloat,
                RawNDArray.map] at hraw ⊢
              exact hraw.2
        · simpa [liftReshapeRecord] using
            (NDArrayDomain.checkRawRecord_liftReshapeRecord
              (.int64 p.linf? p.l1? p.l2?) raw.shape (.int64 rawI)).2 hcheck
      · intro h
        rcases h with ⟨rawI, hraw, hcheck⟩
        refine ⟨⟨suffix, rawI.data⟩, ?_, ?_⟩
        · simp [RawNDArray.descaleInt64ToFloat64,
            RawNDArray.castInt64ToFloat64, RawNDArray.mulConstFloat,
            RawNDArray.map, hraw]
        · simpa [liftReshapeRecord] using
            (NDArrayDomain.checkRawRecord_liftReshapeRecord
              (.int64 p.linf? p.l1? p.l2?) suffix (.int64 rawI)).2 hcheck

theorem NDArrayDomain.dtype_eq_int64_of_recordL1Bound?_some
    {d : NDArrayDomain} {C : Nat} (h : d.recordL1Bound? = some C) :
    d.dtype = .int64 := by
  cases d with
  | int64 _ _ _ => rfl
  | float64 _ _ _ _ => simp [NDArrayDomain.recordL1Bound?] at h
  | uint64 _ => simp [NDArrayDomain.recordL1Bound?] at h

theorem NDArrayDomain.dtype_eq_int64_of_recordL2Bound?_some
    {d : NDArrayDomain} {C : Nat} (h : d.recordL2Bound? = some C) :
    d.dtype = .int64 := by
  cases d with
  | int64 _ _ _ => rfl
  | float64 _ _ _ _ => simp [NDArrayDomain.recordL2Bound?] at h
  | uint64 _ => simp [NDArrayDomain.recordL2Bound?] at h

/-- Capability-style alias: if a domain carries the signed L1 norm
    capability, its dtype is `.int64`. -/
theorem NDArrayDomain.dtype_eq_int64_of_signedRecordL1Bound?_some
    {d : NDArrayDomain} {C : Nat} (h : d.signedRecordL1Bound? = some C) :
    d.dtype = .int64 :=
  NDArrayDomain.dtype_eq_int64_of_recordL1Bound?_some h

/-- Capability-style alias: signed L2 norm capability implies dtype
    `.int64`. -/
theorem NDArrayDomain.dtype_eq_int64_of_signedRecordL2Bound?_some
    {d : NDArrayDomain} {C : Nat} (h : d.signedRecordL2Bound? = some C) :
    d.dtype = .int64 :=
  NDArrayDomain.dtype_eq_int64_of_recordL2Bound?_some h

/-- All `top` arms in one κ-generic form (loadDB seeding). -/
theorem NDArrayDomain.checkRawRecord_top {κ : NDArrayDType}
    {rec : RawNDArrayValue} (h : rec.dtype = κ) :
    NDArrayDomain.checkRawRecord (NDArrayDomain.top κ) rec := by
  cases κ with
  | int64 => exact checkRawRecord_top_int64 h
  | float64 => exact checkRawRecord_top_float64 h
  | uint64 => exact checkRawRecord_top_uint64 h

/-! ### `PrivNDArray` metadata semantics

These four predicates form the value-level component model for
`PrivNDArray` (per ):

- `MetadataComponent.ShapeValid` — buffer length matches the runtime shape, the tracked
  `PrivShape` agrees with that shape, and exactly one record axis exists.
- `MetadataComponent.DomainValid` — every record along the bottom axis satisfies the
  declared `domain`.
- `ControlRel` — public metadata (pshape, align, domain, bound) is
  pairwise equal between two runs; sufficient to make rule success /
  error independent of the private payload.
- `BoundRel` — DB-free LCS bound on the observed records of `v` vs
  `v'` (matching the cap-level `Metric.lcs` distance).

`align` itself is *not* interpreted by any of these — it is an
env-level source-registry key consumed by `RecordSourceInv` (with
`PairwiseRecordSourceInv` as the derived pairwise view). -/

/-- Shape validity for `PrivNDArray`. Marked `@[reducible]` so the
    central `Semantics.ShapeValid` dispatcher unfolds transparently. -/
@[reducible] def PrivNDArray.ShapeValid (v : PrivNDArray) : Prop :=
  v.value.Valid ∧
  shapeValid v.pshape v.value.shape ∧
  hasOneRecordAxis v.pshape ∧
  -- dtype coherence: with multiple dtypes the per-record fold of
  -- `checkRawRecord` no longer pins the dtype of empty arrays, so the
  -- top-level value/domain dtype agreement is tracked here.
  v.value.dtype = v.domain.dtype

/-- Domain validity for `PrivNDArray`: every record along the bottom
    axis satisfies `domain.checkRawRecord`. -/
@[reducible] def PrivNDArray.DomainValid (v : PrivNDArray) : Prop :=
  ∀ rec ∈ v.value.recordsAlongBottom v.pshape,
    NDArrayDomain.checkRawRecord v.domain rec

/-- Storage validity for `PrivNDArray`.

Plain storage carries no extra obligation. Lattice-backed float64 storage
stores the canonical int64 witness, so its witness records must satisfy the
integer domain declared by the dyadic provenance payload. -/
@[reducible] def PrivNDArray.StorageValid (v : PrivNDArray) : Prop :=
  match v.storage with
  | .plain _ => True
  | .latticeFloat64 rawI p =>
      ∀ rec ∈ (RawNDArrayValue.int64 rawI).recordsAlongBottom v.pshape,
        NDArrayDomain.checkRawRecord (.int64 p.linf? p.l1? p.l2?) rec

/-- Provenance component used by the generic metadata dispatcher.
    Lattice provenance is represented by `PrivNDArrayStorage`, so this
    component delegates to storage validity. -/
@[reducible] def PrivNDArray.ProvenanceValid (v : PrivNDArray) : Prop :=
  v.StorageValid

@[simp] theorem PrivNDArray.StorageValid_mk_plain
    (raw : RawNDArrayValue) (pshape : PrivShape) (align : AlignTag)
    (bound : ℕ) (domain : NDArrayDomain) (maxRecords : Option ℕ) :
    ({ storage := .plain raw, pshape, align, bound, domain, maxRecords } :
      PrivNDArray).StorageValid := by
  trivial

@[simp] theorem PrivNDArray.ProvenanceValid_mk_plain
    (raw : RawNDArrayValue) (pshape : PrivShape) (align : AlignTag)
    (bound : ℕ) (domain : NDArrayDomain) (maxRecords : Option ℕ) :
    ({ storage := .plain raw, pshape, align, bound, domain, maxRecords } :
      PrivNDArray).ProvenanceValid := by
  trivial

/-- Public record-count upper bound for the NDArray's record axis.
    Mirrors `PrivDataFrame.SizeValid` and `PrivSeries.SizeValid`.

    Aggregate rules use this cap to derive Int64-overflow guards from
    `v.maxRecords` without inspecting private row counts. -/
@[reducible] def PrivNDArray.SizeValid (v : PrivNDArray) : Prop :=
  recordsCappedBy v.maxRecords (v.value.recordsAlongBottom v.pshape)

/-- Common helper for rule `metadata_sound.size` proofs: if the
    output's record list has the same length as the input's (which
    is the case for any shape-preserving rule), and `maxRecords` is
    preserved, the size cap propagates from input to output. -/
theorem PrivNDArray.SizeValid.of_records_length_eq
    {v w : PrivNDArray}
    (hSize : v.SizeValid)
    (hLen : (w.value.recordsAlongBottom w.pshape).length =
            (v.value.recordsAlongBottom v.pshape).length)
    (hMax : w.maxRecords = v.maxRecords) :
    w.SizeValid := by
  unfold PrivNDArray.SizeValid at *
  rw [hMax]
  exact recordsCappedBy_of_length_eq hSize hLen

/-- Bundled one-run metadata validity for `PrivNDArray`.
    It combines the array's shape, domain, size, and lattice-provenance
    invariants so rule authors can write a single `metadata_sound` proof.

    Per-component meaning:
    - `shape`: raw `value` is `Valid`, the data shape matches the
      declared `pshape`, and `pshape` carries exactly one record axis.
    - `domain`: each record (slice along the bottom/record axis)
      satisfies the declared `ValueDomain`.
    - `size`: the number of records respects the optional public
      `maxRecords` cap.
    - `provenance`: storage and domain agree on whether the value is plain
      or backed by an integer-lattice witness. -/
structure PrivNDArray.MetadataValid (v : PrivNDArray) : Prop where
  shape  : PrivNDArray.ShapeValid v
  domain : PrivNDArray.DomainValid v
  size   : PrivNDArray.SizeValid v
  provenance : PrivNDArray.ProvenanceValid v

/-- Metadata equality for `PrivNDArray`. Public fields (pshape, align,
    domain, bound, maxRecords) match pointwise. Storage control records only
    the public lattice provenance/kind, never the raw witness. -/
@[reducible] def PrivNDArray.ControlRel (v v' : PrivNDArray) : Prop :=
  v.pshape = v'.pshape ∧ v.align = v'.align ∧
  v.domain = v'.domain ∧ v.bound = v'.bound ∧
  v.maxRecords = v'.maxRecords ∧
  PrivNDArrayStorage.ControlRel v.storage v'.storage

namespace PrivNDArray.ControlRel

/-- `ControlRel` says the two `pshape` records agree. -/
theorem pshape_eq {v v' : PrivNDArray} (h : PrivNDArray.ControlRel v v') :
    v.pshape = v'.pshape := h.1

/-- `ControlRel` says the two `align` ids agree. -/
theorem align_eq {v v' : PrivNDArray} (h : PrivNDArray.ControlRel v v') :
    v.align = v'.align := h.2.1

/-- `ControlRel` says the two `domain` fields agree. -/
theorem domain_eq {v v' : PrivNDArray} (h : PrivNDArray.ControlRel v v') :
    v.domain = v'.domain := h.2.2.1

/-- `ControlRel` says the two `bound` fields agree. -/
theorem bound_eq {v v' : PrivNDArray} (h : PrivNDArray.ControlRel v v') :
    v.bound = v'.bound := h.2.2.2.1

/-- `ControlRel` says the two `maxRecords` fields agree. -/
theorem maxRecords_eq {v v' : PrivNDArray} (h : PrivNDArray.ControlRel v v') :
    v.maxRecords = v'.maxRecords := h.2.2.2.2.1

/-- `ControlRel` says the storage representation agrees on public
    lattice provenance/kind but not on private raw witnesses. -/
theorem storage_eq {v v' : PrivNDArray} (h : PrivNDArray.ControlRel v v') :
    PrivNDArrayStorage.ControlRel v.storage v'.storage := h.2.2.2.2.2

end PrivNDArray.ControlRel

/-- DB-free observed bound relation for
    `PrivNDArray`. LCS distance on records along the bottom (record)
    axis is at most `v.bound`, and the tracked bounds agree. -/
@[reducible] def PrivNDArray.BoundRel (v v' : PrivNDArray) : Prop :=
  v.bound = v'.bound ∧
  Metric.lcs.dist v.records v'.records ≤ v.bound

/-- DB-independent leaf-level output bound for `PrivNDArray`.
    The two paired records' LCS distance along the record axis is at
    most the first run's tracked `bound`. -/
@[reducible] def PrivNDArray.OutputBounded (v v' : PrivNDArray) : Prop :=
  Metric.lcs.dist v.records v'.records ≤ v.bound

/-- Number of privacy records. -/
def PrivNDArray.numRecords (v : PrivNDArray) : ℕ :=
  recordCount v.pshape v.value.shape

end PrivJail
