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
import PrivJail.Numeric

/-!
  Raw NDArray foundation: structure, validity, basic shape/indexing
  helpers. This model layer is intentionally separate from executable
  primitive boundaries, derived algorithms, and theorem-heavy proofs.

  This module is the only place where `RawNDArray α`, `RawNDArray.Valid`,
  `RawNDArray.validBool`, `RawNDArray.ndim`, `RawNDArray.size`, and the
  row-major `strides` / `flatIndex` helpers live.

  Runtime representation boundaries for `RawNDArray.validBool` and
  `RawNDArray.shape` are registered by the matching NumPy primitive layer.
  Generic list arithmetic lives in `PrivJail.Numeric`.

  `PrivJail/Raw/Numpy.lean` re-exports this module as the public raw
  NDArray import hub.
-/

namespace PrivJail

/-! ### RawNDArray: flat buffer + runtime shape -/

/-- A dynamically-shaped multidimensional array stored as a flat buffer. -/
structure RawNDArray (α : Type) where
  /-- Runtime shape: list of dimension sizes. -/
  shape : List Nat
  /-- Flat row-major data buffer. -/
  data : List α

/-! ### Runtime dtype union -/

/-- Supported NumPy cell dtypes. -/
inductive NDArrayDType : Type where
  | int64
  | float64
  | uint64
  deriving DecidableEq, Repr

attribute [python_ctor "ndDtypeInt64"] NDArrayDType.int64
attribute [python_ctor "ndDtypeFloat64"] NDArrayDType.float64
attribute [python_ctor "ndDtypeUInt64"] NDArrayDType.uint64

@[reducible] def NDArrayDType.denote : NDArrayDType → Type
  | .int64 => Int64
  | .float64 => Float
  | .uint64 => UInt64

/-- Default cell used only by total structural model fallbacks. -/
@[reducible] def NDArrayDType.defaultValue : (κ : NDArrayDType) → κ.denote
  | .int64 => 0
  | .float64 => (0.0 : Float)
  | .uint64 => 0

/-- Dtype-tagged raw NumPy runtime value. -/
inductive RawNDArrayValue : Type where
  | int64 : RawNDArray Int64 → RawNDArrayValue
  | float64 : RawNDArray Float → RawNDArrayValue
  | uint64 : RawNDArray UInt64 → RawNDArrayValue

attribute [python_ctor "rawNDArrayValueInt64" "payload"] RawNDArrayValue.int64
attribute [python_ctor "rawNDArrayValueFloat64" "payload"] RawNDArrayValue.float64
attribute [python_ctor "rawNDArrayValueUInt64" "payload"] RawNDArrayValue.uint64

attribute [python_unwrap] RawNDArrayValue.int64
attribute [python_unwrap] RawNDArrayValue.float64
attribute [python_unwrap] RawNDArrayValue.uint64

/-- Runtime dtype tag of a raw value. -/
def RawNDArrayValue.dtype : RawNDArrayValue → NDArrayDType
  | .int64 _ => .int64
  | .float64 _ => .float64
  | .uint64 _ => .uint64

/-- Shape of the underlying flat buffer. -/
def RawNDArrayValue.shape : RawNDArrayValue → List Nat
  | .int64 x => x.shape
  | .float64 x => x.shape
  | .uint64 x => x.shape

/-- Construct the runtime union arm selected by `κ`. -/
@[reducible] def RawNDArrayValue.wrapRaw : (κ : NDArrayDType) →
    RawNDArray κ.denote → RawNDArrayValue
  | .int64, x => .int64 x
  | .float64, x => .float64 x
  | .uint64, x => .uint64 x

/- Raw ndarrays are represented directly by NumPy arrays; the explicit
   runtime shape bridge is owned by `Raw.Numpy.Primitive`. -/

register_python_forbidden_extraction RawNDArray.data
  "numpy ndarray `.data` is a memoryview, not the Lean flat element list; use a named raw ndarray operation"
register_python_forbidden_extraction RawNDArray.mk
  "numpy ndarray values must be produced by a named raw ndarray operation"

/-- Validity: the data buffer has the correct number of elements. -/
@[reducible] def RawNDArray.Valid (x : RawNDArray α) : Prop :=
  x.data.length = x.shape.natProd

/-- Boolean validity check, used as a runtime guard at the Python
    boundary. The Lean side checks the `data.length = shape.natProd`
    invariant, while the Python extraction targets numpy's `.size` /
    `.shape` attributes so the boundary never touches
    `np.ndarray.data`, which is a memoryview rather than an element
    list. -/
@[reducible]
def RawNDArray.validBool (x : RawNDArray α) : Bool :=
  x.data.length == x.shape.natProd

/-- Buffer-length validity of the active dtype arm. -/
def RawNDArrayValue.Valid : RawNDArrayValue → Prop
  | .int64 x => x.Valid
  | .float64 x => x.Valid
  | .uint64 x => x.Valid

/-- Bridge: `validBool = true` iff the Lean `Valid` predicate holds. -/
theorem RawNDArray.validBool_eq_true_iff {α : Type} {x : RawNDArray α} :
    x.validBool = true ↔ x.Valid := by
  unfold RawNDArray.validBool RawNDArray.Valid
  exact Nat.beq_eq_true_eq _ _ ▸ Iff.rfl

/-- Number of dimensions (rank). -/
def RawNDArray.ndim (x : RawNDArray α) : Nat := x.shape.length

/-- Total number of elements. -/
def RawNDArray.size (x : RawNDArray α) : Nat := x.shape.natProd

/-! ### Strides and indexing helpers -/

/-- Row-major strides for a given shape. -/
def strides : List Nat → List Nat
  | [] => []
  | [_] => [1]
  | _ :: rest => (rest.natProd) :: strides rest

/-- Flat index from a multi-index and strides. -/
def flatIndex (idx strides : List Nat) : Nat :=
  (idx.zipWith (· * ·) strides).sum

/-! ### Elementwise structural map

Generic Lean helper — no `@[python_prim*]` attribute. The boundary
primitives (`absFloat`, `mulScalarFloat`, …) that *do* lower to a
single numpy op live in `Primitive.lean`. This helper is the
in-Lean building block they all share. -/

/-- Element-wise map over a `RawNDArray`. Shape is preserved. -/
def RawNDArray.map (f : α → β) (x : RawNDArray α) : RawNDArray β :=
  ⟨x.shape, x.data.map f⟩

theorem RawNDArray.map_valid {f : α → β} {x : RawNDArray α}
    (h : x.Valid) : (x.map f).Valid := by
  show (x.data.map f).length = x.shape.natProd
  rw [List.length_map]; exact h

/-- Element-wise binary operation on two `RawNDArray`s of the same shape. -/
def RawNDArray.zipWith (f : α → β → γ) (a : RawNDArray α) (b : RawNDArray β) :
    RawNDArray γ :=
  ⟨a.shape, a.data.zipWith f b.data⟩

theorem RawNDArray.zipWith_shape {f : α → β → γ} {a : RawNDArray α} {b : RawNDArray β} :
    (a.zipWith f b).shape = a.shape := rfl

/-- Concatenation along axis 0. -/
def RawNDArray.concatAxis0 (a b : RawNDArray α) : RawNDArray α :=
  match a.shape, b.shape with
  | m :: rest, n :: _ => ⟨(m + n) :: rest, a.data ++ b.data⟩
  | _, _ => a

/-- Filter rows along axis 0 by a boolean mask. -/
def RawNDArray.filterAxis0 (x : RawNDArray α) (mask : List Bool) : RawNDArray α :=
  match x.shape with
  | _ :: innerShape =>
      let innerSize := innerShape.natProd
      let pairs := List.ofFn (n := mask.length) fun i =>
        if mask.getD i.val false then
          some (x.data.drop (i.val * innerSize) |>.take innerSize)
        else none
      let filtered := pairs.filterMap id
      ⟨filtered.length :: innerShape, filtered.flatMap id⟩
  | _ => x

/-! ### Per-row mapping helper

`mapRows` applies a row function to each axis-0 slice. It's the
generic building block that row-wise composed pipelines
(`l2NormalizeRowsFloat`, …) compose with. -/

/-- Per-row operation: apply a function to each axis-0 slice of a 2D+ array.
    This is the general pattern for l1Clip/l1Normalize applied per-row. -/
def RawNDArray.mapRows {α : Type} (f : RawNDArray α → RawNDArray α) (x : RawNDArray α) :
    RawNDArray α :=
  match x.shape with
  | n :: innerShape =>
      let innerSize := innerShape.natProd
      let rows := List.ofFn (n := n) fun i =>
        f ⟨innerShape, x.data.drop (i.val * innerSize) |>.take innerSize⟩
      ⟨n :: innerShape, rows.flatMap (·.data)⟩
  | _ => x

/-- mapRows preserves shape. -/
theorem RawNDArray.mapRows_shape {α : Type} {f : RawNDArray α → RawNDArray α} {x : RawNDArray α} :
    (x.mapRows f).shape = x.shape := by
  cases x with | mk shape data =>
  simp only [mapRows]; cases shape <;> rfl

/-- mapRows preserves Valid when f preserves data length. -/
theorem RawNDArray.mapRows_valid
    {α : Type} {f : RawNDArray α → RawNDArray α}
    {x : RawNDArray α}
    (hvalid : x.Valid)
    (hflen : ∀ shape data, (f ⟨shape, data⟩).data.length = data.length) :
    (x.mapRows f).Valid := by
  unfold mapRows Valid
  cases hsh : x.shape with
  | nil => exact hvalid
  | cons n innerShape =>
      -- Need: (ofFn blocks).flatMap (·.data) |>.length = (n :: innerShape).natProd
      -- = n * innerShape.natProd
      let is := innerShape.natProd
      have hdata : x.data.length = n * is := by
        have : x.data.length = x.shape.natProd := hvalid
        rw [hsh] at this; exact this
      simp only [List.natProd_cons, List.length_flatMap]
      -- Each block has data length is
      have hblk : ∀ (i : Fin n),
          (f ⟨innerShape, x.data.drop (i.val * is) |>.take is⟩).data.length = is := by
        intro i; rw [hflen, List.length_take, Nat.min_eq_left]
        rw [List.length_drop, hdata]
        have : i.val + 1 ≤ n := i.isLt
        have : (i.val + 1) * is ≤ n * is := Nat.mul_le_mul_right is this
        have : i.val * is + is ≤ n * is := by rwa [Nat.add_mul, Nat.one_mul] at this
        exact Nat.le_sub_of_add_le (Nat.add_comm .. ▸ this)
      -- sum of block lengths = n * is
      rw [show (List.ofFn fun i => f ⟨innerShape, x.data.drop (i.val * is) |>.take is⟩).map
              (fun a => a.data.length) =
            List.ofFn (fun i => (f ⟨innerShape, x.data.drop (i.val * is) |>.take is⟩).data.length)
        from List.map_ofFn ..]
      simp only [hblk]
      clear hblk hdata hflen hvalid hsh f x
      induction n with
      | zero => simp [List.ofFn_zero]
      | succ m ih =>
          simp only [List.ofFn_succ, List.sum_cons, ih]
          rw [Nat.succ_mul, Nat.add_comm]

/-! ### Axis-0 / axis-swap structural helpers

Generic structural shape operations on the underlying flat buffer.
No `@[python_prim*]` attribute — these are in-Lean building blocks.
Python-facing ndarray primitives live in `Primitive.lean`; helpers here
retain explicit list-model defaults for proofs only. -/

/-- Data worker for `swapAxes01`: produce the rearranged flat buffer given
    explicit shape components `(m, n, innerSize)`. Element at `(j, i, k)` of
    the output (in the swapped shape) holds the element at `(i, j, k)` of
    the input (in the original shape). -/
def RawNDArray.swapAxes01Data (m n innerSize : Nat) (data : List α) (default : α) : List α :=
  List.ofFn (n := n * m * innerSize) fun idx =>
    let j := idx.val / (m * innerSize)
    let rem := idx.val % (m * innerSize)
    let i := rem / innerSize
    let k := rem % innerSize
    data.getD (i * (n * innerSize) + j * innerSize + k) default

/-- Internal list-model transpose of the two outermost axes of a rank-≥2 array.
    For shape `[m, n] ++ rest`, produces shape `[n, m] ++ rest`.
    Data is rearranged so that element at `(i, j, ...)` moves to `(j, i, ...)`. -/
def RawNDArray.swapAxes01WithDefault (x : RawNDArray α) (default : α) : RawNDArray α :=
  match x.shape with
  | m :: n :: rest =>
      ⟨n :: m :: rest, RawNDArray.swapAxes01Data m n rest.natProd x.data default⟩
  | _ => x  -- rank < 2: no-op (total helper; rules should prefer checked wrappers)

/-- Shape-checked transpose: produces `some` only when `x.shape` has rank ≥ 2.
    Internal list-model helper with an explicit default for proofs. -/
def RawNDArray.swapAxes01WithDefault? (x : RawNDArray α) (default : α) :
    Option (RawNDArray α) :=
  match x.shape with
  | _ :: _ :: _ => some (x.swapAxes01WithDefault default)
  | _ => none

/-- Split along axis 0: cut `[n] ++ innerShape` into `n` sub-arrays of
    shape `innerShape`. Returns a list of `RawNDArray` — the leading-axis
    slices (rows / batch entries) of the input. -/
def RawNDArray.splitAxis0 (x : RawNDArray α) : List (RawNDArray α) :=
  match x.shape with
  | n :: innerShape =>
      let innerSize := innerShape.natProd
      List.ofFn (n := n) fun i =>
        ⟨innerShape, x.data.drop (i.val * innerSize) |>.take innerSize⟩
  | [] => []

end PrivJail
