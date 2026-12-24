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
import PrivJail.AggBound
import PrivJail.PrivTerm.Common
import PrivJail.PrivTerm.NDArray

/-! ### `PrivAggNDArray` — aggregate-output NDArray term family

Aggregate NDArray is a first-class aggregate-output term family,
mirroring `PrivAggSeries` / `PrivAggDataFrame` rather than treating
NDArray aggregates as zero-bound tables only.

Carries:
- `value` — the raw NDArray buffer (typed via `RawNDArrayValue`)
- `shape` — runtime shape of the buffer
- `layout` — describes how `domain` / `bound` attach; the current term
  representation supports the `.flat` layout
- `domain : List NDArrayDomain` — per-layout domain entries
- `bound : List AggBound` — per-layout sensitivity bounds

Distinguishing features vs `PrivNDArray`:
- **No record axis** — the entire NDArray is treated as a fixed-shape
  aggregate table. `hasOneRecordAxis` is not required.
- **No `pshape`** — only the runtime shape matters.
- **No `align` id** — `PrivAggNDArray` is a `NonRecordTy` output (no
  further row-aligned operation can split it back into records).
- **`BoundRel` is layout-aware** — for `.flat` zero-bound tables
  (`AggBound.uniform 0`), BoundRel reduces to raw value equality,
  which captures the public-equivalent semantics needed by the
  zero-bound-to-public bridge. For non-zero bounds, BoundRel uses
  the `AggBound` L1 / L2 components.

`BoundRelBody` interprets non-zero integer aggregate bounds directly
over the raw int64 cells. Float aggregate bounds are either zero-bound
public-equivalent tables or witness-based descales from an int64
lattice. -/

namespace PrivJail

/-! ### `AggNDArrayLayout` -/

inductive AggNDArrayLayout : Type where
  | flat
  deriving Repr, DecidableEq

/-- Aggregate-output NDArray term. -/
@[python_private_fields "value" "shape" "layout" "domain" "bound"]
structure PrivAggNDArray where
  value : RawNDArrayValue
  shape : List Nat
  layout : AggNDArrayLayout
  domain : List NDArrayDomain
  bound : List AggBound

namespace AggNDArrayLayout

attribute [python_ctor "flat"] AggNDArrayLayout.flat

/-- Layout-aware metadata-length predicate. `.flat` requires exactly
    one entry in each of `domain` / `bound`. -/
@[reducible] def validFor : AggNDArrayLayout →
    (shape : List ℕ) → (domain : List NDArrayDomain) →
    (bound : List AggBound) → Prop
  | .flat, _, domain, bound => domain.length = 1 ∧ bound.length = 1

end AggNDArrayLayout

/-! ### Metadata semantics -/

/-- Shape validity: raw buffer's shape matches the declared one, the
    raw buffer is `Valid` (data length = shape natProd), the layout's
    domain/bound lengths agree, and (for `.flat`) the buffer's dtype
    matches the first domain entry's dtype. The dtype link lets
    consumers dispatch on `value.dtype` while reading `domain` from
    the ControlRel side. -/
@[reducible] def PrivAggNDArray.ShapeValid (v : PrivAggNDArray) : Prop :=
  v.value.shape = v.shape ∧ v.value.Valid ∧
  v.layout.validFor v.shape v.domain v.bound ∧
  (match v.layout, v.domain with
   | .flat, d :: _ => v.value.dtype = d.dtype
   | _, _ => False)

/-- Domain validity: layout-aware per-cell check. For `.flat`, the
    single domain entry must validate the aggregate raw value via
    `NDArrayDomain.checkRawRecord`.

    Current producers emit "top" domains (`.int64 none none none`,
    `.float64 false none none none`, `.uint64 none`) which make
    `checkRawRecord` vacuously true. Producers that emit tighter Linf
    bounds prove those facts through `metadata_sound`. -/
@[reducible] def PrivAggNDArray.DomainValid (v : PrivAggNDArray) : Prop :=
  match v.layout, v.domain with
  | .flat, d :: _ => NDArrayDomain.checkRawRecord d v.value
  | _, _ => False

@[reducible] def PrivAggNDArray.SizeValid (_v : PrivAggNDArray) : Prop := True

/-- Bundled one-run metadata validity. -/
structure PrivAggNDArray.MetadataValid (v : PrivAggNDArray) : Prop where
  shape  : PrivAggNDArray.ShapeValid v
  domain : PrivAggNDArray.DomainValid v
  size   : PrivAggNDArray.SizeValid v

/-- Zero-bound predicate: the layout/bound combination carries an
    explicit zero sensitivity claim. For `.flat`, every component of
    the single `bound` entry is some-zero (`.nat 0` or `.float64 0.0`).
    The zero-bound-to-public bridge rule uses this predicate as its
    precondition.

    `IsZeroBound` is defined via the Boolean witness so it remains
    computationally decidable despite `AggBound`'s Float-valued
    components. -/
@[reducible, python_unfold]
def PrivAggNDArray.isZeroBoundBool (v : PrivAggNDArray) : Bool :=
  match v.bound with
  | b :: _ =>
      (b.l0.elim false AggBoundScalar.isZero) &&
      (b.l1.elim false AggBoundScalar.isZero) &&
      (b.linf.elim false AggBoundScalar.isZero) &&
      (b.l2.elim false AggBoundScalar.isZero)
  | [] => false

register_python_unfold PrivJail.PrivAggNDArray.isZeroBoundBool.match_1

@[reducible] def PrivAggNDArray.IsZeroBound (v : PrivAggNDArray) : Prop :=
  v.isZeroBoundBool = true

instance (v : PrivAggNDArray) : Decidable v.IsZeroBound :=
  decEq _ _

theorem PrivAggNDArray.isZeroBoundBool_eq_true_iff {v : PrivAggNDArray} :
    v.isZeroBoundBool = true ↔ v.IsZeroBound := Iff.rfl

/-- Metadata equality: public fields (shape, layout, domain, bound)
    match pointwise, plus a zero-bound implication that derives raw
    value equality.

    The 5th clause `v.IsZeroBound → v.value = v'.value` lets the
    zero-bound-to-public bridge rule discharge its `.pub` output
    equality in `control_sound`, which has no `EnvBoundRel` premise.
    For non-zero-bound aggregates the implication is vacuous and
    `ControlRel` reduces to the metadata-only 4-tuple. -/
@[reducible] def PrivAggNDArray.ControlRel (v v' : PrivAggNDArray) : Prop :=
  v.layout = v'.layout ∧ v.shape = v'.shape ∧
  v.domain = v'.domain ∧ v.bound = v'.bound ∧
  (v.IsZeroBound → v.value = v'.value)

namespace PrivAggNDArray.ControlRel

theorem layout_eq {v v' : PrivAggNDArray} (h : PrivAggNDArray.ControlRel v v') :
    v.layout = v'.layout := h.1

theorem shape_eq {v v' : PrivAggNDArray} (h : PrivAggNDArray.ControlRel v v') :
    v.shape = v'.shape := h.2.1

theorem domain_eq {v v' : PrivAggNDArray} (h : PrivAggNDArray.ControlRel v v') :
    v.domain = v'.domain := h.2.2.1

theorem bound_eq {v v' : PrivAggNDArray} (h : PrivAggNDArray.ControlRel v v') :
    v.bound = v'.bound := h.2.2.2.1

theorem zero_bound_value_eq {v v' : PrivAggNDArray}
    (h : PrivAggNDArray.ControlRel v v') (hz : v.IsZeroBound) :
    v.value = v'.value := h.2.2.2.2 hz

end PrivAggNDArray.ControlRel

/-- Layout-aware bound relation body.

    For `.flat .int64` aggregates the body mirrors
    `PrivAggSeries.BoundRelBody`: when `AggBound.l1 = some n` the L1
    distance on the buffer cells must be `≤ n`; an untracked component
    is `True`.

    For `.flat .float64` aggregates the body keeps the zero-bound
    public-equivalent semantics (`AggBound.uniform 0` → raw value
    equality); non-zero float bounds remain `True` (no float
    aggregate rule emits them in the current verified subset — the
    Sum-axis-0 path goes through the int64 quantize hourglass). -/
@[reducible] def PrivAggNDArray.BoundRelBody
    (layout : AggNDArrayLayout) (bound : List AggBound)
    (v v' : RawNDArrayValue) : Prop :=
  match layout, bound, v, v' with
  | .flat, b :: _, .int64 raw, .int64 raw' =>
      -- int64 path uses Nat-typed bounds (`.nat n`). Dyadic `.float64`
      -- bounds on an int64 value are accepted as fixed-point metadata:
      -- the raw int64 distance is bounded by `n`, while consumers that
      -- reveal a scalar result interpret the value at scale `2^-k`.
      (match b.l1 with
       | some (.nat n) => Metric.l1Int64List.dist raw.data raw'.data ≤ n
       | some (.float64 _) => False
       | some (.dyadic n _) => Metric.l1Int64List.dist raw.data raw'.data ≤ n
       | none => True) ∧
      (match b.l2 with
       | some (.nat n) => Metric.l2SqInt64List_dist raw.data raw'.data ≤ n * n
       | some (.float64 _) => False
       | some (.dyadic _ _) => False
       | none => True)
  | .flat, b :: _, .float64 raw, .float64 raw' =>
      -- float64 value path.
      -- Case A: all components some-zero (zero-bound aggregate, e.g.
      --   from `publicFloat64NDArrayToZeroBoundAggNDArrayRule`) ⇒ raw value equality.
      -- Case B: tracked float bound — witness-based via the int64
      --   lattice. The bound is interpreted as: the float buffers are
      --   exact descales of int64 buffers `rawI/rawI'` at scale `k`,
      --   the int aggregate satisfies its lattice distance bound `n`,
      --   and `B = descaleNatBound n k` (forward-derived, not
      --   back-inferred).
      (if (b.l0.elim false AggBoundScalar.isZero) &&
          (b.l1.elim false AggBoundScalar.isZero) &&
          (b.linf.elim false AggBoundScalar.isZero) &&
          (b.l2.elim false AggBoundScalar.isZero)
        then raw = raw'
        else
          -- L1 witness obligation
          (match b.l1 with
           | some (.float64 B) =>
               ∃ rawI rawI' : RawNDArray Int64, ∃ n k : Nat,
                 raw = RawNDArray.descaleInt64ToFloat64 rawI k ∧
                 raw' = RawNDArray.descaleInt64ToFloat64 rawI' k ∧
                 Metric.l1Int64List.dist rawI.data rawI'.data ≤ n ∧
                 B = descaleNatBound n k
           | some (.dyadic n k) =>
               ∃ rawI rawI' : RawNDArray Int64,
                 raw = RawNDArray.descaleInt64ToFloat64 rawI k ∧
                 raw' = RawNDArray.descaleInt64ToFloat64 rawI' k ∧
                 Metric.l1Int64List.dist rawI.data rawI'.data ≤ n
           | some (.nat _) => False
           | none => True) ∧
          -- L2 witness obligation (linear B; int dist² ≤ n² where B = descaleNatBound n k)
          (match b.l2 with
           | some (.float64 B) =>
               ∃ rawI rawI' : RawNDArray Int64, ∃ n k : Nat,
                 raw = RawNDArray.descaleInt64ToFloat64 rawI k ∧
                 raw' = RawNDArray.descaleInt64ToFloat64 rawI' k ∧
                 Metric.l2SqInt64List_dist rawI.data rawI'.data ≤ n * n ∧
                 B = descaleNatBound n k
           | some (.dyadic n k) =>
               ∃ rawI rawI' : RawNDArray Int64,
                 raw = RawNDArray.descaleInt64ToFloat64 rawI k ∧
                 raw' = RawNDArray.descaleInt64ToFloat64 rawI' k ∧
                 Metric.l2SqInt64List_dist rawI.data rawI'.data ≤ n * n
           | some (.nat _) => False
           | none => True))
  | .flat, b :: _, .uint64 raw, .uint64 raw' =>
      (if (b.l0.elim false AggBoundScalar.isZero) &&
          (b.l1.elim false AggBoundScalar.isZero) &&
          (b.linf.elim false AggBoundScalar.isZero) &&
          (b.l2.elim false AggBoundScalar.isZero)
        then raw = raw'
        else False)
  | _, _, _, _ => False

/-- DB-free bound relation: layout/shape/domain/bound match
    structurally, and the per-layout body holds. -/
@[reducible] def PrivAggNDArray.BoundRel (v v' : PrivAggNDArray) : Prop :=
  v.layout = v'.layout ∧ v.shape = v'.shape ∧
  v.domain = v'.domain ∧ v.bound = v'.bound ∧
  PrivAggNDArray.BoundRelBody v.layout v.bound v.value v'.value

/-- DB-independent output bound: mirrors `BoundRel` body. -/
@[reducible] def PrivAggNDArray.OutputBounded (v v' : PrivAggNDArray) : Prop :=
  PrivAggNDArray.BoundRelBody v.layout v.bound v.value v'.value

end PrivJail
