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

import PrivJail.RuleInterface
import PrivJail.Raw.Numpy
import PrivJail.Rules.NDArray.Impls.ValueOps

namespace PrivJail

/-! Executable metadata access and reshape implementations for private NDArrays. -/

/-- Helper for `shape2DFixedRecordNDArrayRule`: extracts the fixed leading dimension
    from a rank-2 ndarray with pshape `[.fixed M, .record]`. -/
@[python_unfold]
def shape2DFixedRecordParams? (v : PrivNDArray) : Option Nat :=
  match v.pshape with
  | [.fixed M, .record] => some M
  | _ => none


/-- Rank-2 shape accessor: returns `(M, recordCount)` as a pair of
    (public Nat, private Nat). Requires pshape `[.fixed M, .record]`.

    The `recordCount` is read from the runtime shape's second component
    (rather than via the recursive `recordsAlongBottom.length`) so the
    extractor can lower the rule body to a Python `value.payload.shape[1]?`
    expression without needing a Python kernel for `recordsAlongBottom`.
    The two formulations agree by
    `RawNDArrayValue.recordsAlongBottom_length_fixed_record`. -/
@[reducible] def shape2DFixedRecordNDArrayImpl :
    RuleImpl [.privNDArray] (.pair (.pub Nat) .privNat) :=
  fun env c =>
    match shape2DFixedRecordParams? (env.lookup .here) with
    | some M =>
        let recordCount := ((env.lookup .here).value.shape[1]?).getD 0
        (.ok (M, ⟨recordCount, (env.lookup .here).bound⟩), c)
    | none => (.error .shapeMismatch, c)

/-- Extract the tracked sensitivity bound of a private ndarray as a public Nat.
    Since `bound` is part of `ControlRel`, two control-related inputs return the
    same value — the output is genuinely public. -/
@[reducible] def ndArrayBoundImpl :
    RuleImpl [.privNDArray] (.pub Nat) :=
  fun env c => (.ok (env.lookup .here).bound, c)

/-! ### Public NDArray metadata getters

These rules expose public metadata that is already part of
`PrivNDArray.ControlRel`.  Python uses them for egrpc-visible
properties; direct field projections in generated rule bodies still go
through the private runtime slots declared by `@[python_private_fields]`.
-/

@[reducible] def ndArrayPShapeImpl :
    RuleImpl [.privNDArray] (.pub PrivShape) :=
  fun env c => (.ok (env.lookup .here).pshape, c)

@[reducible] def ndArrayAlignImpl :
    RuleImpl [.privNDArray] (.pub AlignTag) :=
  fun env c => (.ok (env.lookup .here).align, c)

@[reducible] def ndArrayDomainImpl :
    RuleImpl [.privNDArray] (.pub NDArrayDomain) :=
  fun env c => (.ok (env.lookup .here).domain, c)

@[reducible] def ndArrayMaxRecordsImpl :
    RuleImpl [.privNDArray] (.pub (Option Nat)) :=
  fun env c => (.ok (env.lookup .here).maxRecords, c)

/-! ### General NDArray shape API

`shape2DFixedRecordNDArrayRule` only handles rank-2 ndarrays whose pshape is
exactly `[.fixed M, .record]`.  The general shape API splits public
and private information across two verified rules:

- `ndArrayPublicShapeRule` returns `Option Int` per axis — `some n`
  for `.fixed n`, `none` for `.record`.  The whole list is `.pub`
  because `pshape` is preserved by `ControlRel`.
- `ndArrayRecordAxisSizeRule` returns the runtime size of the
  (unique) record axis as a `.privInt`, with the input ndarray's
  sensitivity bound carried through.

The Python facade combines both into `arr.shape` by substituting the
private record-axis size into the `none` slot.  The mixed
public/private list never lives inside Lean — the type system stays
homogeneous. -/

/-- Per-axis public shape: `.fixed n` → `some (Int.ofNat n)`, `.record`
    → `none`.  The whole list is `.pub` because `pshape` is part of
    `ControlRel`. -/
@[python_helper]
def privDimToOptionInt (d : PrivDim) : Option Int :=
  match d with
  | .fixed n => some (Int.ofNat n)
  | .record  => none

@[reducible] def ndArrayPublicShapeImpl :
    RuleImpl [.privNDArray] (.pub (List (Option Int))) :=
  fun env c =>
    (.ok ((env.lookup .here).pshape.map privDimToOptionInt), c)

/-! ### `ndArrayRecordAxisSizeRule`

Returns the runtime size of the (unique) record axis as a `.privInt`,
with the input ndarray's sensitivity bound carried through.  Errors
with `.shapeMismatch` if no record axis exists in `pshape` or the
runtime shape is shorter than the axis index (the latter can only
happen for inputs that violate `shapeValid`, which the sound proof
rules out via `EnvMetadataValid`). -/

/-- Find the position of the record axis using a `List.findIdx?` call.
    Equivalent to the recursive `recordAxisIdx` by
    `recordAxisIdxFlat_eq_recordAxisIdx`; the `findIdx?` form is what
    extracts cleanly to Python (no helper recursion). -/
@[python_helper]
def recordAxisIdxFlat (ps : PrivShape) : Option Nat :=
  ps.findIdx? (fun d => match d with | .record => true | _ => false)

@[reducible] def ndArrayRecordAxisSizeImpl :
    RuleImpl [.privNDArray] .privDimInt :=
  fun env c =>
    let v := env.lookup .here
    match recordAxisIdxFlat v.pshape with
    | some idx =>
        -- `.getD 0` keeps the success branch total — valid inputs
        -- satisfy `shapeValid`, so the index is always in bounds; the
        -- `getD 0` fallback only matters for invalid inputs the proof
        -- side rules out, and keeps `control_sound` simple (the
        -- runtime shape is not in `ControlRel`, only `pshape` is).
        let n := v.value.shapeAtGetD idx
        -- PrivDimInt wrap: base = ⟨n, bound⟩, align = input's align
        -- (ties the dim to its source record alignment), scale = 1
        -- (no reshape split factor at the initial read).
        (.ok ⟨⟨(Int.ofNat n), v.bound⟩, v.align, 1⟩, c)
    | none => (.error .shapeMismatch, c)

/-! ### `reshapeNDArrayRule` restricted form

Restricted to record axis at position 0 and `c = 1` (no record
split). Reshapes from `[.record, ..suffix_old..]` to
`[.record, ..suffix.map .fixed..]` preserving the record count and
the per-record data slice. Side conditions:

- `d.align = v.align` (alignment match)
- `d.scale = 1` (no record split in this restricted rule)
- `v.pshape` starts with `.record` (record axis at position 0)
- `d.base.value = v` runtime record count
- `suffix.natProd = v` per-record data size (size preservation) -/

/-- Per-record data size of `v` at runtime: total `data.length`
    divided by the record count. The rule's runtime check fixes
    `suffix.natProd` to this value. -/
@[reducible, python_unfold]
def ndArrayPerRecordSize (v : PrivNDArray) : ℕ :=
  v.value.shapeTailNatProd

/-! ### Reshape `-1`-inference helper + lemmas

    `reshapeInferSuffix per dims` resolves a Python-supplied `List ℤ`
    suffix (with at most one `-1` for numpy-style inference) against
    a public `per_record_size`. The pure helper plus the two
    invariants below are everything the soundness proof needs — the
    proof never has to reason about `-1` directly. -/

/-- Numpy-style `-1` inference + non-negativity guard.

    Written with only extractor-renderable list primitives
    (`List.filter`, `List.map`, `List.natProd`, `List.length`,
    `Int.toNat`) so the `@[python_unfold]` body can be lowered to
    Python list comprehensions. -/
@[reducible, python_unfold] def reshapeInferSuffix
    (per : ℕ) (dims : List ℤ) : Option (List ℕ) :=
  let neg_one_dims := dims.filter (fun x => x = -1)
  let neg_one_count := neg_one_dims.length
  let positive_dims := dims.filter (fun x => x ≠ -1)
  let negative_dims := positive_dims.filter (fun x => x < 0)
  if neg_one_count > 1 then none
  else if negative_dims.length ≠ 0 then none
  else
    let positive_product := (positive_dims.map Int.toNat).natProd
    if neg_one_count = 0 then
      if positive_product = per then some (dims.map Int.toNat)
      else none
    else
      if positive_product = 0 then none
      else
        let inferred := per / positive_product
        -- Divisibility check via `(per / k) * k = per`, avoiding `%`
        -- which has no extractor primitive.
        if inferred * positive_product ≠ per then none
        else
          some (dims.map (fun x => if x = -1 then inferred else x.toNat))

/-- Build the `[.record, ..suffix.map .fixed..]` shape from a list of
    public widths. Ordinary extraction lowers `List.map` and the registered
    `PrivDim` constructor representations. -/
@[python_unfold]
def mkRecordHeadPShape (suffix : List ℕ) : PrivShape :=
  PrivDim.record :: suffix.map PrivDim.fixed

/-- Build the `[..pre.map .fixed.., .record, ..post.map .fixed..]`
    shape from prefix (`pre`) / suffix (`post`) lists of public
    widths. The record axis sits at position `pre.length`. -/
@[python_unfold]
def mkGeneralPShape (pre post : List ℕ) : PrivShape :=
  pre.map PrivDim.fixed ++ PrivDim.record :: post.map PrivDim.fixed

/-- Payload-shape natProd: runtime shape with the record axis
    removed (i.e. `(preIn ++ postIn).natProd` for shape
    `preIn ++ B :: postIn`). Generalises `ndArrayPerRecordSize`
    (which only handles record axis at position 0). -/
@[reducible, python_unfold]
def ndArrayPayloadSize (v : PrivNDArray) : ℕ :=
  match recordAxisIdxFlat v.pshape with
  | some idx =>
      (v.value.shape.take idx ++ v.value.shape.drop (idx + 1)).natProd
  | none => 0

/-- General-form reshape implementation for arbitrary record-axis position
    with `c = 1`. Output shape = `pre ++ [B] ++ post` where `B` is the
    input's runtime record count and `pre` / `post` are public lists.
    Side conditions (paper c=1: P=P' AND Q=Q' individually):
    - `pre.natProd = (shape.take recAxisIdx).natProd` (prefix product preserved)
    - `post.natProd = (shape.drop (recAxisIdx + 1)).natProd` (suffix product preserved)
    plus `d.align = v.align` and `d.scale = 1`. -/
@[reducible] def reshapeNDArrayGeneralImpl :
    RuleImpl [.privNDArray, .list (.pub ℕ), .privDimInt, .list (.pub ℕ)] .privNDArray :=
  fun env c =>
    let v := env.lookup .here
    let pre : List ℕ := env.lookup (.there .here)
    let d := env.lookup (.there (.there .here))
    let post : List ℕ := env.lookup (.there (.there (.there .here)))
    let new_record_axis := ndArrayInputRecordAxisCount v
    let recAxisIdx := (recordAxisIdxFlat v.pshape).getD 0
    let inPre_natProd := (v.value.shape.take recAxisIdx).natProd
    let inPost_natProd := (v.value.shape.drop (recAxisIdx + 1)).natProd
    ((if _h_align : d.align = v.align then
        if _h_scale : d.scale = 1 then
          if _h_pre_eq : pre.natProd = inPre_natProd then
            if _h_post_eq : post.natProd = inPost_natProd then
              Result.ok {
                storage := v.storage.reshape (pre ++ new_record_axis :: post),
                pshape := mkGeneralPShape pre post,
                align := v.align,
                bound := v.bound,
                domain := v.domain,
                maxRecords := v.maxRecords }
            else (Result.error .shapeMismatch : Result PrivJailError PrivNDArray)
          else (Result.error .shapeMismatch : Result PrivJailError PrivNDArray)
        else (Result.error .domainMismatch : Result PrivJailError PrivNDArray)
      else (Result.error .alignmentMismatch : Result PrivJailError PrivNDArray)), c)
where
  /-- Extract input record count (= runtime shape value at the
      record axis position). -/
  @[reducible, python_unfold]
  ndArrayInputRecordAxisCount (v : PrivNDArray) : ℕ :=
    match recordAxisIdxFlat v.pshape with
    | some idx => (v.value.shape[idx]?).getD 0
    | none => 0

/-- Reshape rule implementation (restricted c=1, record axis at position 0).
    The output record count comes from the input runtime shape (NOT
    from `d.base.value`); the user-supplied `d` provides only public
    `align` / `scale` metadata. This keeps the rule control-sound:
    `d.base.value` is sensitive and could differ between adjacent
    worlds, so branching on it would break `ResultControlRel`. -/
@[reducible, python_unfold] def reshapeNDArrayImpl :
    RuleImpl [.privNDArray, .privDimInt, .list (.pub ℤ)] .privNDArray :=
  -- The suffix arrives as `.list (.pub ℤ)`. `reshapeInferSuffix`
  -- resolves numpy `-1` to a Nat suffix; the match must live inside
  -- the `.record :: _` pshape arm so that
  -- other pshape arms still return their pshape-determined error
  -- regardless of per-record-size (which is only metadata-invariant
  -- under that arm).
  fun env c =>
    let v := env.lookup .here
    let d := env.lookup (.there .here)
    let dims : List ℤ := env.lookup (.there (.there .here))
    ((if _h_align : d.align = v.align then
        if _h_scale : d.scale = 1 then
          match v.pshape with
          | .record :: _ =>
              let per_record_size := ndArrayPerRecordSize v
              match reshapeInferSuffix per_record_size dims with
              | none => (Result.error .valueError : Result PrivJailError PrivNDArray)
              | some suffix =>
                  let new_record_axis := v.value.shapeAtGetD 0
                  if _h_size : suffix.natProd = per_record_size then
                    Result.ok {
                      storage := v.storage.reshape (new_record_axis :: suffix),
                      pshape := mkRecordHeadPShape suffix,
                      align := v.align,
                      bound := v.bound,
                      domain := v.domain,
                      maxRecords := v.maxRecords }
                  else (Result.error .shapeMismatch : Result PrivJailError PrivNDArray)
          | _ => (Result.error .domainMismatch : Result PrivJailError PrivNDArray)
        else (Result.error .domainMismatch : Result PrivJailError PrivNDArray)
      else (Result.error .alignmentMismatch : Result PrivJailError PrivNDArray)), c)


end PrivJail
