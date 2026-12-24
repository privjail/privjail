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
import PrivJail.PrivTerm.AggSeries
import PrivJail.Raw.Pandas

/-! ### `PrivAggDataFrame` — aggregate-output DataFrame term family

`PrivAggDataFrame` is the DataFrame counterpart of `PrivAggSeries`. It
carries a layout-partitioned `domain` / `bound` so that aggregate
operations like `groupby.sum` can attach per-output-column metadata
(`.byColumn`) rather than collapse everything into a single flattened
bound. -/

namespace PrivJail

/-! ### `AggDataFrameLayout` -/

inductive AggDataFrameLayout : Type where
  | flat
  | byColumn
  deriving Repr, DecidableEq

/-- Aggregate-output DataFrame term: the raw table plus a `layout`
    describing how `domain`/`bound` partition it. `PrivAggDataFrame` is
    a `NonRecordTy` output (no further row-aligned operation can split
    it back into records), so it carries no `align` identifier. -/
@[python_private_fields "value" "layout" "domain" "bound"]
structure PrivAggDataFrame where
  value : RawDataFrame
  layout : AggDataFrameLayout
  domain : List ValueDomain
  bound : List AggBound

namespace AggDataFrameLayout

attribute [python_ctor "flat"] AggDataFrameLayout.flat
attribute [python_ctor "byColumn"] AggDataFrameLayout.byColumn

/-- Layout-aware shape predicate: per-column counts must match
    `value.columns.length` under `.byColumn`. -/
@[reducible] def validFor : AggDataFrameLayout → (value : RawDataFrame) →
    (domain : List ValueDomain) → (bound : List AggBound) → Prop
  | .flat, _, domain, bound => domain.length = 1 ∧ bound.length = 1
  | .byColumn, v, domain, bound =>
      domain.length = v.columns.length ∧ bound.length = v.columns.length

end AggDataFrameLayout

/-! ### Metadata semantics

Mirrors `PrivAggSeries` but partitions per-column rather than per-cell.
For `.byColumn`, each output column carries its own L1 bound (the
`partitioned_distances` shape from Python PrivJail's `groupby.sum`).
Cell-level domain checks descend through all rows of the table. -/

@[reducible] def PrivAggDataFrame.ShapeValid (v : PrivAggDataFrame) : Prop :=
  v.layout.validFor v.value v.domain v.bound

/-- Per-cell domain check. For `.flat`, the single domain entry applies
    to every cell. For `.byColumn`, the `j`-th domain entry applies to
    every cell in the `j`-th column of every row. Only int64-cell
    payloads are accepted (`ValueDomain.checkInt64`). -/
@[reducible] def PrivAggDataFrame.DomainValid (v : PrivAggDataFrame) : Prop :=
  match v.layout with
  | .flat =>
      match v.domain with
      | d :: _ =>
          ∀ row ∈ v.value.rows,
            ∀ cell ∈ row, ∃ x : Int64, cell = RawValue.int64 x ∧ d.checkInt64 x
      | [] => False
  | .byColumn =>
      v.domain.length = v.value.columns.length ∧
      ∀ row ∈ v.value.rows,
        row.length = v.value.columns.length ∧
        ∀ j (hj : j < row.length) (hd : j < v.domain.length),
          ∃ x : Int64, (row[j]'hj) = RawValue.int64 x ∧
            (v.domain[j]'hd).checkInt64 x

@[reducible] def PrivAggDataFrame.SizeValid (_v : PrivAggDataFrame) : Prop := True

structure PrivAggDataFrame.MetadataValid (v : PrivAggDataFrame) : Prop where
  shape  : PrivAggDataFrame.ShapeValid v
  domain : PrivAggDataFrame.DomainValid v
  size   : PrivAggDataFrame.SizeValid v

@[reducible] def PrivAggDataFrame.ControlRel (v v' : PrivAggDataFrame) : Prop :=
  v.layout = v'.layout ∧ v.domain = v'.domain ∧ v.bound = v'.bound ∧
  v.value.index = v'.value.index ∧ v.value.columns = v'.value.columns

namespace PrivAggDataFrame.ControlRel

theorem layout_eq {v v' : PrivAggDataFrame} (h : PrivAggDataFrame.ControlRel v v') :
    v.layout = v'.layout := h.1

theorem domain_eq {v v' : PrivAggDataFrame} (h : PrivAggDataFrame.ControlRel v v') :
    v.domain = v'.domain := h.2.1

theorem bound_eq {v v' : PrivAggDataFrame} (h : PrivAggDataFrame.ControlRel v v') :
    v.bound = v'.bound := h.2.2.1

theorem index_eq {v v' : PrivAggDataFrame} (h : PrivAggDataFrame.ControlRel v v') :
    v.value.index = v'.value.index := h.2.2.2.1

theorem columns_eq {v v' : PrivAggDataFrame} (h : PrivAggDataFrame.ControlRel v v') :
    v.value.columns = v'.value.columns := h.2.2.2.2

end PrivAggDataFrame.ControlRel

/-- Per-column int64 view of a table: extracts the `j`-th cell of every
    row. Non-int64 cells (or missing positions) collapse to `0` so the
    L1 distance metric is well-defined; rules that produce
    `PrivAggDataFrame` must keep cells in the int64 lane themselves. -/
@[reducible] def RawDataFrame.colInt64Cells (df : RawDataFrame) (j : ℕ) :
    List Int64 :=
  df.rows.map (fun row =>
    match row[j]? with
    | some (RawValue.int64 x) => x
    | _ => 0)

/-- Layout-aware bound body. For `.flat`, the single bound's `l1` caps
    the L1 distance on the flattened cell list. For `.byColumn`, each
    `bound[j].l1` caps the per-column L1 distance. -/
@[reducible] def PrivAggDataFrame.BoundRelBody
    (layout : AggDataFrameLayout) (bound : List AggBound)
    (v v' : RawDataFrame) : Prop :=
  match layout, bound with
  | .flat, b :: _ =>
      match b.l1 with
      | some (.nat n) =>
          v.columns.length = v'.columns.length ∧
          Metric.l1Int64List.dist
            ((List.range v.columns.length).flatMap (RawDataFrame.colInt64Cells v))
            ((List.range v'.columns.length).flatMap (RawDataFrame.colInt64Cells v'))
            ≤ n
      | some (.float64 _) => False
      | some (.dyadic _ _) => False
      | none => True
  | .byColumn, bs =>
      v.columns.length = v'.columns.length ∧ bs.length = v.columns.length ∧
      ∀ j (_hj : j < v.columns.length) (hb : j < bs.length),
        match (bs[j]'hb).l1 with
        | some (.nat n) =>
            Metric.l1Int64List.dist
              (RawDataFrame.colInt64Cells v j)
              (RawDataFrame.colInt64Cells v' j)
              ≤ n
        | some (.float64 _) => False
        | some (.dyadic _ _) => False
        | none => True
  | _, _ => False

@[reducible] def PrivAggDataFrame.BoundRel (v v' : PrivAggDataFrame) : Prop :=
  v.layout = v'.layout ∧ v.domain = v'.domain ∧ v.bound = v'.bound ∧
  PrivAggDataFrame.BoundRelBody v.layout v.bound v.value v'.value

@[reducible] def PrivAggDataFrame.OutputBounded (v v' : PrivAggDataFrame) : Prop :=
  PrivAggDataFrame.BoundRelBody v.layout v.bound v.value v'.value

end PrivJail
