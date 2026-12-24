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
import PrivJail.Raw.Pandas

/-! ### `PrivAggSeries` — aggregate-output term family

`PrivAggSeries` carries a count-style or per-column-reduction aggregate
output. Its metadata is *partitioned*: `domain` and `bound` are lists,
and `layout` describes how each entry attaches to the underlying raw
series.

- `.flat`: one entry that applies to the whole vector. Used by
  histogram-style outputs (`value_counts`, `groupby.size`) where the
  natural sensitivity statement is vector-level L1.
- `.byValue`: one entry per series cell. Used by DataFrame reductions
  (`df.sum`, `df.count`, ...) where each output element corresponds to
  one input column and the domain/bound differ per cell.

`ValueDomain` is the per-cell range carrier. Count-style aggregate
ranges use `ValueDomain.int64 .any` or
`ValueDomain.int64 (.intRange (.interval ..))`.
-/

namespace PrivJail

/-! ### `AggSeriesLayout` and `PrivAggSeries` -/

inductive AggSeriesLayout : Type where
  | flat
  | byValue
  deriving Repr, DecidableEq

/-- Aggregate-output term: a count/reduction vector plus a `layout`
    describing how `domain`/`bound` attach to it.

    `PrivAggSeries` is a `NonRecordTy` output (no further row-aligned
    operation can split it back into records), so it carries no
    `align` identifier. -/
@[python_private_fields "value" "layout" "domain" "bound"]
structure PrivAggSeries where
  value : RawSeries
  layout : AggSeriesLayout
  domain : List ValueDomain
  bound : List AggBound

namespace AggSeriesLayout

attribute [python_ctor "flat"] AggSeriesLayout.flat
attribute [python_ctor "byValue"] AggSeriesLayout.byValue
attribute [python_structural_eq] AggSeriesLayout

/-- Layout-aware shape predicate: every entry length matches the layout
    convention. The cell-count `n` is the number of cells in the raw
    series (i.e. `RawSeriesValues.length`). -/
@[reducible] def validFor : AggSeriesLayout → (n : ℕ) →
    (domain : List ValueDomain) → (bound : List AggBound) → Prop
  | .flat, _, domain, bound => domain.length = 1 ∧ bound.length = 1
  | .byValue, n, domain, bound => domain.length = n ∧ bound.length = n

end AggSeriesLayout

/-- `ValueDomain.checkInt64`: per-cell predicate specialised to int64
    payloads. Aggregate outputs are int64-only at this stage; non-int64
    `ValueDomain` entries fail. -/
@[reducible] def ValueDomain.checkInt64 : ValueDomain → Int64 → Prop
  | .int64 s, x => s.check x
  | _, _ => False

/-! ### `PrivAggSeries` metadata semantics

Each component model predicate (`ShapeValid` / `DomainValid` /
`SizeValid` / `ControlRel` / `BoundRel` / `OutputBounded`) is defined
here next to the struct; the central `Semantics.lean` dispatcher
delegates here.

design note on `BoundRel`:
`PrivAggSeries` is currently a final-output type, so its `BoundRel`
states an *adjacency-guarded value-specific* distance bound (rather
than a universal-D `IsBounded` witness) between observed `v` and `v'`.
This is enough for `OutputRel` and the L1-Laplace bridge in
`PrivJail/DP.lean`. -/

/-- Shape validity: only the layout/length agreement is enforced here.
    `RawSeries.Valid` (`index.length = values.length`, etc.) is left to
    the rules that construct the term (mirrors `PrivSeries.ShapeValid`). -/
@[reducible] def PrivAggSeries.ShapeValid (v : PrivAggSeries) : Prop :=
  v.layout.validFor v.value.length v.domain v.bound

/-- Per-cell domain check. Each cell of `v.value.values` must satisfy
    the domain entry assigned to it by the layout. Non-int64 cell types
    are rejected by `ValueDomain.checkInt64`. -/
@[reducible] def PrivAggSeries.DomainValid (v : PrivAggSeries) : Prop :=
  match v.value.values with
  | .int64 xs =>
      match v.layout with
      | .flat =>
          match v.domain with
          | d :: _ => ∀ x ∈ xs, d.checkInt64 x
          | [] => False
      | .byValue =>
          v.domain.length = xs.length ∧
          ∀ i (hi : i < xs.length) (hd : i < v.domain.length),
            (v.domain[i]'hd).checkInt64 (xs[i]'hi)
  | _ => False

@[reducible] def PrivAggSeries.SizeValid (_v : PrivAggSeries) : Prop := True

/-- Bundled one-run metadata validity. -/
structure PrivAggSeries.MetadataValid (v : PrivAggSeries) : Prop where
  shape  : PrivAggSeries.ShapeValid v
  domain : PrivAggSeries.DomainValid v
  size   : PrivAggSeries.SizeValid v

@[reducible] def PrivAggSeries.ControlRel (v v' : PrivAggSeries) : Prop :=
  v.layout = v'.layout ∧ v.domain = v'.domain ∧ v.bound = v'.bound ∧
  v.value.index = v'.value.index ∧ v.value.name = v'.value.name

namespace PrivAggSeries.ControlRel

theorem layout_eq {v v' : PrivAggSeries} (h : PrivAggSeries.ControlRel v v') :
    v.layout = v'.layout := h.1

theorem domain_eq {v v' : PrivAggSeries} (h : PrivAggSeries.ControlRel v v') :
    v.domain = v'.domain := h.2.1

theorem bound_eq {v v' : PrivAggSeries} (h : PrivAggSeries.ControlRel v v') :
    v.bound = v'.bound := h.2.2.1

theorem index_eq {v v' : PrivAggSeries} (h : PrivAggSeries.ControlRel v v') :
    v.value.index = v'.value.index := h.2.2.2.1

theorem name_eq {v v' : PrivAggSeries} (h : PrivAggSeries.ControlRel v v') :
    v.value.name = v'.value.name := h.2.2.2.2

end PrivAggSeries.ControlRel

/-- Layout-aware bound relation body. For `.flat`, the first (and only)
    bound's `l1` cap applies to the whole vector. For `.byValue`, each
    cell carries its own `l1` cap (interpreted as `|xs[i] - xs'[i]|`). -/
@[reducible] def PrivAggSeries.BoundRelBody
    (layout : AggSeriesLayout) (bound : List AggBound)
    (vs vs' : RawSeriesValues) : Prop :=
  match layout, bound, vs, vs' with
  | .flat, b :: _, .int64 xs, .int64 xs' =>
      match b.l1 with
      | some (.nat n) => Metric.l1Int64List.dist xs xs' ≤ n
      | some (.float64 _) => False
      | some (.dyadic _ _) => False
      | none => True
  | .byValue, bs, .int64 xs, .int64 xs' =>
      bs.length = xs.length ∧ xs.length = xs'.length ∧
      ∀ i (hi : i < xs.length) (hi' : i < xs'.length) (hb : i < bs.length),
        match (bs[i]'hb).l1 with
        | some (.nat n) =>
            Metric.l1Int64List.dist [xs[i]'hi] [xs'[i]'hi'] ≤ n
        | some (.float64 _) => False
        | some (.dyadic _ _) => False
        | none => True
  | _, _, _, _ => False

/-- DB-free observed bound relation: layout/domain/bound match
    structurally, and the per-layout body holds. -/
@[reducible] def PrivAggSeries.BoundRel (v v' : PrivAggSeries) : Prop :=
  v.layout = v'.layout ∧ v.domain = v'.domain ∧ v.bound = v'.bound ∧
  PrivAggSeries.BoundRelBody v.layout v.bound v.value.values v'.value.values

/-- DB-independent output bound: mirrors `BoundRel` body (the
    adjacency guard lives at `Program.output_guarantee`). -/
@[reducible] def PrivAggSeries.OutputBounded (v v' : PrivAggSeries) : Prop :=
  PrivAggSeries.BoundRelBody v.layout v.bound v.value.values v'.value.values

end PrivJail
