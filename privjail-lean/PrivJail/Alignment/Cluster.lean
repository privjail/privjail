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

import PrivJail.Alignment.Source
import PrivJail.Alignment.Factor

namespace PrivJail

/-! ## Alignment / Cluster invariant

`SourceAlignRegistry` (metric-free canonical source registry keyed by
align id), the per-member metric layer (`MemberSourceEvidence`), and
the threaded invariant `SourceAlignInv` with its derived pairwise
query interface (`SourceAlignInv.sharedSources`). Patch-aware
extensions live in `Alignment.Semantics`. -/

/-! ### Canonical cluster sources

Each alignment cluster (keyed by align id) stores a single canonical
`ClusterSource`; every member leaf projects its records from that
source (`SourceAlignRegistry.membershipView`). -/

/-- Canonical σ-source for one alignment cluster (keyed by align id);
    all members project from this σ.

    The source's metric is stored as a `RecordMetricSpec` descriptor; the
    actual `Metric (List σ)` and its closure properties (such as filter
    nonexpansiveness) are theorems recovered from the descriptor, not
    fields. -/
structure ClusterSource : Type 1 where
  σ : Type
  metricSpec : RecordMetricSpec σ
  xs : List σ
  ys : List σ
  valid : metricSpec.Valid xs ∧ metricSpec.Valid ys

/-- Convenience accessor: the underlying `Metric (List σ)` of the cluster
    source, recovered from its `metricSpec`. -/
@[reducible] noncomputable def ClusterSource.m (src : ClusterSource) :
    Metric (List src.σ) := src.metricSpec.metric

/-- **Metric-free source registry** (the parent half of
    `SourceAlignInv`): the canonical cluster-source table keyed by
    align id, the align-id upper bounds, and the per-leaf records
    view (`membershipView`). Carries no metric/bound clauses — those
    live in `SourceAlignInv.memberMetric`, gated on each member's own
    `HasSourceBound`. -/
structure SourceAlignRegistry
    {Γ : List CoreTy} (env env' : Env Γ) (counter : ℕ) : Type 1 where
  cluster : ℕ → Option ClusterSource
  /-- Record leaves in `env` have align id `< counter`. -/
  alignLtRef :
    ∀ {leafTy : CoreTy} (rref : RecordRef Γ leafTy)
      (cap : RecordCap leafTy)
      {leaf : CoreTy.denote leafTy},
      rref.lookup? env = some leaf →
      cap.align leaf < counter
  /-- Record leaves in `env'` have align id `< counter`. -/
  alignLtRef' :
    ∀ {leafTy : CoreTy} (rref : RecordRef Γ leafTy)
      (cap : RecordCap leafTy)
      {leaf : CoreTy.denote leafTy},
      rref.lookup? env' = some leaf →
      cap.align leaf < counter
  
/-- Counter widening for `SourceAlignRegistry`: registries are
    counter-independent; only the `alignLtRef` bounds relax. -/
@[inline] noncomputable def SourceAlignRegistry.weaken
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    (cInv : SourceAlignRegistry env env' c) (hle : c ≤ c') :
    SourceAlignRegistry env env' c' where
  cluster := cInv.cluster
  alignLtRef := fun {_leafTy} rref cap {_leaf} hp =>
    Nat.lt_of_lt_of_le (cInv.alignLtRef rref cap hp) hle
  alignLtRef' := fun {_leafTy} rref cap {_leaf} hp =>
    Nat.lt_of_lt_of_le (cInv.alignLtRef' rref cap hp) hle

/-- **Core alias extension**: the metric-free part of the alias
    extension. The new env head is an alias of `env.lookup ref`, so
    every core registry delegates through the `.here → ref`
    re-pointing. -/
noncomputable def SourceAlignRegistry.aliasExtension
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    (cInv : SourceAlignRegistry env env' c)
    {ty : CoreTy} (ref : Ref Γ ty) :
    SourceAlignRegistry (.cons (env.lookup ref) env)
      (.cons (env'.lookup ref) env') c where
    cluster := cInv.cluster
    alignLtRef := fun {_leafTy} rref cap {_leaf} hp => by
      obtain ⟨rootTy, r, path⟩ := rref
      cases r with
      | here =>
          -- rref.ref = .here → leaf via path through env.lookup ref
          have hp' : (RecordRef.mk ty ref path).lookup? env = some _leaf := by
            simpa [RecordRef.lookup?, Env.lookup] using hp
          exact cInv.alignLtRef ⟨ty, ref, path⟩ cap hp'
      | there r' =>
          have hp' : (RecordRef.mk rootTy r' path).lookup? env = some _leaf := by
            simpa [RecordRef.lookup?, Env.lookup] using hp
          exact cInv.alignLtRef ⟨rootTy, r', path⟩ cap hp'
    alignLtRef' := fun {_leafTy} rref cap {_leaf} hp => by
      obtain ⟨rootTy, r, path⟩ := rref
      cases r with
      | here =>
          have hp' : (RecordRef.mk ty ref path).lookup? env' = some _leaf := by
            simpa [RecordRef.lookup?, Env.lookup] using hp
          exact cInv.alignLtRef' ⟨ty, ref, path⟩ cap hp'
      | there r' =>
          have hp' : (RecordRef.mk rootTy r' path).lookup? env' = some _leaf := by
            simpa [RecordRef.lookup?, Env.lookup] using hp
          exact cInv.alignLtRef' ⟨rootTy, r', path⟩ cap hp'


noncomputable def SourceAlignRegistry.fstProjection
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    {a b : CoreTy} {pv₁ : CoreTy.denote (.pair a b)}
    {pv₁' : CoreTy.denote (.pair a b)}
    (oldInv : SourceAlignRegistry (.cons pv₁ env) (.cons pv₁' env') c) :
    SourceAlignRegistry (.cons pv₁.1 env) (.cons pv₁'.1 env') c where
  cluster := oldInv.cluster
  alignLtRef := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, r, path⟩ := rref
    cases r with
    | here =>
        have hp_old : (RecordRef.mk (.pair a b) Ref.here (.fst path)).lookup?
            (.cons pv₁ env) = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
        exact oldInv.alignLtRef ⟨.pair a b, .here, .fst path⟩ cap hp_old
    | there r' =>
        have hp_old : (RecordRef.mk rootTy (Ref.there r') path).lookup?
            (.cons pv₁ env) = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact oldInv.alignLtRef ⟨rootTy, .there r', path⟩ cap hp_old
  alignLtRef' := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, r, path⟩ := rref
    cases r with
    | here =>
        have hp_old : (RecordRef.mk (.pair a b) Ref.here (.fst path)).lookup?
            (.cons pv₁' env') = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
        exact oldInv.alignLtRef' ⟨.pair a b, .here, .fst path⟩ cap hp_old
    | there r' =>
        have hp_old : (RecordRef.mk rootTy (Ref.there r') path).lookup?
            (.cons pv₁' env') = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact oldInv.alignLtRef' ⟨rootTy, .there r', path⟩ cap hp_old

noncomputable def SourceAlignRegistry.sndProjection
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    {a b : CoreTy} {pv₁ : CoreTy.denote (.pair a b)}
    {pv₁' : CoreTy.denote (.pair a b)}
    (oldInv : SourceAlignRegistry (.cons pv₁ env) (.cons pv₁' env') c) :
    SourceAlignRegistry (.cons pv₁.2 env) (.cons pv₁'.2 env') c where
  cluster := oldInv.cluster
  alignLtRef := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, r, path⟩ := rref
    cases r with
    | here =>
        have hp_old : (RecordRef.mk (.pair a b) Ref.here (.snd path)).lookup?
            (.cons pv₁ env) = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
        exact oldInv.alignLtRef ⟨.pair a b, .here, .snd path⟩ cap hp_old
    | there r' =>
        have hp_old : (RecordRef.mk rootTy (Ref.there r') path).lookup?
            (.cons pv₁ env) = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact oldInv.alignLtRef ⟨rootTy, .there r', path⟩ cap hp_old
  alignLtRef' := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, r, path⟩ := rref
    cases r with
    | here =>
        have hp_old : (RecordRef.mk (.pair a b) Ref.here (.snd path)).lookup?
            (.cons pv₁' env') = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
        exact oldInv.alignLtRef' ⟨.pair a b, .here, .snd path⟩ cap hp_old
    | there r' =>
        have hp_old : (RecordRef.mk rootTy (Ref.there r') path).lookup?
            (.cons pv₁' env') = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact oldInv.alignLtRef' ⟨rootTy, .there r', path⟩ cap hp_old

noncomputable def SourceAlignRegistry.listGetProjection
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    {a : CoreTy} {pvs : CoreTy.denote (.list a)}
    {pvs' : CoreTy.denote (.list a)}
    {pv pv' : CoreTy.denote a} (i : ℕ)
    (hi : pvs[i]? = some pv) (hi' : pvs'[i]? = some pv')
    (oldInv : SourceAlignRegistry (.cons pvs env) (.cons pvs' env') c) :
    SourceAlignRegistry (.cons pv env) (.cons pv' env') c where
  cluster := oldInv.cluster
  alignLtRef := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, r, path⟩ := rref
    cases r with
    | here =>
        have hp_old : (RecordRef.mk (.list a) Ref.here (.listIdx i path)).lookup?
            (.cons pvs env) = some _leaf := by
          simp [RecordRef.lookup?, Env.lookup, RecordPath.apply?, hi]
          simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
        exact oldInv.alignLtRef ⟨.list a, .here, .listIdx i path⟩ cap hp_old
    | there r' =>
        have hp_old : (RecordRef.mk rootTy (Ref.there r') path).lookup?
            (.cons pvs env) = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact oldInv.alignLtRef ⟨rootTy, .there r', path⟩ cap hp_old
  alignLtRef' := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, r, path⟩ := rref
    cases r with
    | here =>
        have hp_old : (RecordRef.mk (.list a) Ref.here (.listIdx i path)).lookup?
            (.cons pvs' env') = some _leaf := by
          simp [RecordRef.lookup?, Env.lookup, RecordPath.apply?, hi']
          simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
        exact oldInv.alignLtRef' ⟨.list a, .here, .listIdx i path⟩ cap hp_old
    | there r' =>
        have hp_old : (RecordRef.mk rootTy (Ref.there r') path).lookup?
            (.cons pvs' env') = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact oldInv.alignLtRef' ⟨rootTy, .there r', path⟩ cap hp_old

/-- Vacuous list head: extend the core invariant with an empty list.
    There are no record leaves, so every `.here` query is vacuous. -/
noncomputable def SourceAlignRegistry.consNilList
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ} {a : CoreTy}
    (oldInv : SourceAlignRegistry env env' c) :
    SourceAlignRegistry (.cons (ty := .list a) [] env)
      (.cons (ty := .list a) [] env') c where
  cluster := oldInv.cluster
  alignLtRef := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, r, path⟩ := rref
    cases r with
    | here =>
        cases path with
        | self => exact (nomatch cap)
        | listIdx i p =>
            exfalso
            simp [RecordRef.lookup?, Env.lookup, RecordPath.apply?] at hp
    | there r' =>
        have hp_old : (RecordRef.mk rootTy r' path).lookup? env = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact oldInv.alignLtRef ⟨rootTy, r', path⟩ cap hp_old
  alignLtRef' := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, r, path⟩ := rref
    cases r with
    | here =>
        cases path with
        | self => exact (nomatch cap)
        | listIdx i p =>
            exfalso
            simp [RecordRef.lookup?, Env.lookup, RecordPath.apply?] at hp
    | there r' =>
        have hp_old : (RecordRef.mk rootTy r' path).lookup? env' = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact oldInv.alignLtRef' ⟨rootTy, r', path⟩ cap hp_old

/-- **List-cons fuse for core invariants**: merge the top two entries
    — element head `x` below a list head `xs` — of a twice-extended
    core invariant into a single `(x :: xs)` list head.
    `.here (.listIdx 0 p)` maps to old `.there .here` with path `p`;
    `.here (.listIdx (i+1) p)` to old `.here (.listIdx i p)`; `.there r`
    to old `.there (.there r)`. `sourceMapEntryAt` / `sourceMapView?`
    conservatively `none`. -/
noncomputable def SourceAlignRegistry.fuseListConsProjection
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    {a : CoreTy} {x x' : a.denote} {xs xs' : List a.denote}
    (oldInv : SourceAlignRegistry (.cons (ty := .list a) xs (.cons x env))
      (.cons (ty := .list a) xs' (.cons x' env')) c) :
    SourceAlignRegistry (.cons (ty := .list a) (x :: xs) env)
      (.cons (ty := .list a) (x' :: xs') env') c where
  cluster := oldInv.cluster
  alignLtRef := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, r, path⟩ := rref
    cases r with
    | here =>
        cases path with
        | self => exact (nomatch cap)
        | listIdx i p =>
            cases i with
            | zero =>
                have hp_old : (RecordRef.mk a (Ref.there Ref.here) p).lookup?
                    (.cons (ty := .list a) xs (.cons x env)) = some _leaf := by
                  simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
                exact oldInv.alignLtRef ⟨a, .there .here, p⟩ cap hp_old
            | succ j =>
                have hp_old : (RecordRef.mk (.list a) Ref.here
                    (.listIdx j p)).lookup?
                    (.cons (ty := .list a) xs (.cons x env)) = some _leaf := by
                  simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
                exact oldInv.alignLtRef ⟨.list a, .here, .listIdx j p⟩ cap hp_old
    | there r' =>
        have hp_old : (RecordRef.mk rootTy (Ref.there (Ref.there r')) path).lookup?
            (.cons (ty := .list a) xs (.cons x env)) = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact oldInv.alignLtRef ⟨rootTy, .there (.there r'), path⟩ cap hp_old
  alignLtRef' := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, r, path⟩ := rref
    cases r with
    | here =>
        cases path with
        | self => exact (nomatch cap)
        | listIdx i p =>
            cases i with
            | zero =>
                have hp_old : (RecordRef.mk a (Ref.there Ref.here) p).lookup?
                    (.cons (ty := .list a) xs' (.cons x' env')) = some _leaf := by
                  simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
                exact oldInv.alignLtRef' ⟨a, .there .here, p⟩ cap hp_old
            | succ j =>
                have hp_old : (RecordRef.mk (.list a) Ref.here
                    (.listIdx j p)).lookup?
                    (.cons (ty := .list a) xs' (.cons x' env')) = some _leaf := by
                  simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
                exact oldInv.alignLtRef' ⟨.list a, .here, .listIdx j p⟩ cap hp_old
    | there r' =>
        have hp_old : (RecordRef.mk rootTy (Ref.there (Ref.there r')) path).lookup?
            (.cons (ty := .list a) xs' (.cons x' env')) = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact oldInv.alignLtRef' ⟨rootTy, .there (.there r'), path⟩ cap hp_old

/-- **Middle-drop for core invariants**: forget the second entry of a
    twice-extended core invariant. New `.here` queries pass through;
    `.there r` maps to old `.there (.there r)`.
    `sourceMapEntryAt` / `sourceMapView?` conservatively `none`. -/
noncomputable def SourceAlignRegistry.dropMiddle
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    {tyM ty : CoreTy} {u u' : tyM.denote} {w w' : ty.denote}
    (oldInv : SourceAlignRegistry (.cons w (.cons u env))
      (.cons w' (.cons u' env')) c) :
    SourceAlignRegistry (.cons w env) (.cons w' env') c where
  cluster := oldInv.cluster
  alignLtRef := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, r, path⟩ := rref
    cases r with
    | here =>
        have hp_old : (RecordRef.mk ty Ref.here path).lookup?
            (.cons w (.cons u env)) = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact oldInv.alignLtRef ⟨ty, .here, path⟩ cap hp_old
    | there r' =>
        have hp_old : (RecordRef.mk rootTy (Ref.there (Ref.there r')) path).lookup?
            (.cons w (.cons u env)) = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact oldInv.alignLtRef ⟨rootTy, .there (.there r'), path⟩ cap hp_old
  alignLtRef' := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, r, path⟩ := rref
    cases r with
    | here =>
        have hp_old : (RecordRef.mk ty Ref.here path).lookup?
            (.cons w' (.cons u' env')) = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact oldInv.alignLtRef' ⟨ty, .here, path⟩ cap hp_old
    | there r' =>
        have hp_old : (RecordRef.mk rootTy (Ref.there (Ref.there r')) path).lookup?
            (.cons w' (.cons u' env')) = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact oldInv.alignLtRef' ⟨rootTy, .there (.there r'), path⟩ cap hp_old

/-- **Core part of `fusePairProjection`**: fuse the top two core
    extensions of a twice-extended core invariant into a single pair
    entry. Pure ref remapping — `.here (.fst p)` maps to old `.there
    .here` with path `p`, `.here (.snd p)` to old `.here p`, `.there r`
    to old `.there (.there r)`. `sourceMapEntryAt` / `sourceMapView?`
    conservatively `none`. -/
noncomputable def SourceAlignRegistry.fusePairProjection
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    {a b : CoreTy} {pv₁ pv₁' : a.denote} {pv₂ pv₂' : b.denote}
    (oldInv : SourceAlignRegistry (.cons pv₂ (.cons pv₁ env))
      (.cons pv₂' (.cons pv₁' env')) c) :
    SourceAlignRegistry (.cons (ty := .pair a b) (pv₁, pv₂) env)
      (.cons (ty := .pair a b) (pv₁', pv₂') env') c where
  cluster := oldInv.cluster
  alignLtRef := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, r, path⟩ := rref
    cases r with
    | here =>
        cases path with
        | self => exact (nomatch cap)
        | fst p =>
            have hp_old : (RecordRef.mk a (Ref.there Ref.here) p).lookup?
                (.cons pv₂ (.cons pv₁ env)) = some _leaf := by
              simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
            exact oldInv.alignLtRef ⟨a, .there .here, p⟩ cap hp_old
        | snd p =>
            have hp_old : (RecordRef.mk b Ref.here p).lookup?
                (.cons pv₂ (.cons pv₁ env)) = some _leaf := by
              simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
            exact oldInv.alignLtRef ⟨b, .here, p⟩ cap hp_old
    | there r' =>
        have hp_old : (RecordRef.mk rootTy (Ref.there (Ref.there r')) path).lookup?
            (.cons pv₂ (.cons pv₁ env)) = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact oldInv.alignLtRef ⟨rootTy, .there (.there r'), path⟩
          cap hp_old
  alignLtRef' := fun {_leafTy} rref cap {_leaf} hp => by
    obtain ⟨rootTy, r, path⟩ := rref
    cases r with
    | here =>
        cases path with
        | self => exact (nomatch cap)
        | fst p =>
            have hp_old : (RecordRef.mk a (Ref.there Ref.here) p).lookup?
                (.cons pv₂' (.cons pv₁' env')) = some _leaf := by
              simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
            exact oldInv.alignLtRef' ⟨a, .there .here, p⟩ cap hp_old
        | snd p =>
            have hp_old : (RecordRef.mk b Ref.here p).lookup?
                (.cons pv₂' (.cons pv₁' env')) = some _leaf := by
              simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hp
            exact oldInv.alignLtRef' ⟨b, .here, p⟩ cap hp_old
    | there r' =>
        have hp_old : (RecordRef.mk rootTy (Ref.there (Ref.there r')) path).lookup?
            (.cons pv₂' (.cons pv₁' env')) = some _leaf := by
          simpa [RecordRef.lookup?, Env.lookup] using hp
        exact oldInv.alignLtRef' ⟨rootTy, .there (.there r'), path⟩
          cap hp_old

/- **Per-member metric/bound evidence**: every record leaf
    projects from the canonical cluster source keyed by its align id.
    `bound = none` members register only the records view; finite
    members additionally identify the source metric kind, the source
    distance bound, and projection nonexpansiveness for their own
    record metric.

    Pairwise queries (`SharedRecordSources`) are derived by merging two
    members of the same cluster. A new view/fresh head therefore adds
    one member's evidence and never has to prove cross-kind inequalities
    such as `LCS (map f rows) ≤ userBatch rows`.

    `MemberSourceEvidence.At` is one member's evidence against the
    cluster table: the records view (always) plus finite metric evidence
    gated on the member's own `HasSourceBound`. -/

/-- Same-kind finite evidence: the canonical source metric kind matches the
    member's record metric kind, the observed source distance is within the
    member bound, and the projection is 1-Lipschitz for that metric. -/
structure MemberSameKindEvidence (src : ClusterSource)
    {leafTy : CoreTy} (cap : RecordCap leafTy)
    (leaf : leafTy.denote) (proj : src.σ → cap.impl.Row) : Prop where
  sameKind :
    src.metricSpec.mode = cap.recordMetricMode leaf
  sourceBound :
    src.m.dist src.xs src.ys ≤ cap.impl.bound leaf
  nonexp :
    ∀ as bs : List src.σ,
      (cap.recordMetric leaf).dist (as.map proj) (bs.map proj)
        ≤ src.m.dist as bs

/-- LCS-normalized finite evidence for consumers whose record metric is LCS.
    The source metric may itself be LCS (`scale = 1`) or a validity-gated
    user-batch row source with finite `maxFreq`. -/
structure MemberScaledLcsEvidence (src : ClusterSource)
    {leafTy : CoreTy} (cap : RecordCap leafTy)
    (leaf : leafTy.denote) (proj : src.σ → cap.impl.Row)
    (scale : ℕ) : Prop where
  consumerKind :
    cap.recordMetricMode leaf = .lcs
  scale_eq :
    src.metricSpec.scale? = some scale
  sourceBound :
    scale * src.m.dist src.xs src.ys ≤ cap.impl.bound leaf
  nonexp :
    ∀ as bs : List src.σ,
      src.metricSpec.Valid as → src.metricSpec.Valid bs →
      (cap.recordMetric leaf).dist (as.map proj) (bs.map proj)
        ≤ scale * src.m.dist as bs

/-- User-batch finite evidence for a projection whose user-id representation
    may differ from the canonical source. Pointwise correspondence and metric
    nonexpansiveness are carried separately by
    `RecordMetricSpec.UserMapCoherent`. -/
structure MemberUserMapEvidence (src : ClusterSource)
    {leafTy : CoreTy} (cap : RecordCap leafTy)
    (leaf : leafTy.denote) (proj : src.σ → cap.impl.Row) : Prop where
  consumerMode : cap.recordMetricMode leaf = .user
  sourceBound :
    src.m.dist src.xs src.ys ≤ cap.impl.bound leaf

/-- Validity-conditioned finite evidence for a user-metric member whose
    canonical cluster source uses another metric. The predicate records the
    endpoint well-formedness needed by a total/defaulting raw accessor; its metric
    theorem remains reusable for every sublist satisfying the same predicate. -/
structure MemberConditionalUserEvidence (src : ClusterSource)
    {leafTy : CoreTy} (cap : RecordCap leafTy)
    (leaf : leafTy.denote) (proj : src.σ → cap.impl.Row) : Prop where
  consumerMode : cap.recordMetricMode leaf = .user
  sourceBound : src.m.dist src.xs src.ys ≤ cap.impl.bound leaf
  conditional : ∃ Valid : src.σ → Prop,
    ((∀ s ∈ src.xs, Valid s) ∧ (∀ s ∈ src.ys, Valid s)) ∧
    ∀ as bs : List src.σ,
      (∀ s ∈ as, Valid s) →
      (∀ s ∈ bs, Valid s) →
      (cap.recordMetric leaf).dist (as.map proj) (bs.map proj) ≤
        src.m.dist as bs

/-- Finite per-member metric evidence. This is intentionally a sum:
    scaled-LCS members and user-id-mapped user-batch members must not be
    treated as same-kind projections of the canonical source. -/
inductive MemberFiniteEvidence (src : ClusterSource)
    {leafTy : CoreTy} (cap : RecordCap leafTy)
    (leaf : leafTy.denote) (proj : src.σ → cap.impl.Row) : Prop where
  | sameKind :
      MemberSameKindEvidence src cap leaf proj →
      MemberFiniteEvidence src cap leaf proj
  | scaledLcs :
      (scale : ℕ) →
      MemberScaledLcsEvidence src cap leaf proj scale →
      MemberFiniteEvidence src cap leaf proj
  | userMap :
      MemberUserMapEvidence src cap leaf proj →
      MemberFiniteEvidence src cap leaf proj
  | conditionalUser :
      MemberConditionalUserEvidence src cap leaf proj →
      MemberFiniteEvidence src cap leaf proj

namespace MemberFiniteEvidence

/-- Build finite evidence from a same-kind metric witness. When the consumer
metric is LCS, same-kind forces the source kind to be LCS as well, so the
scaled view has scale `1`. -/
noncomputable def ofSameKind {src : ClusterSource}
    {leafTy : CoreTy} {cap : RecordCap leafTy}
    {leaf : leafTy.denote} {proj : src.σ → cap.impl.Row}
    (hkind : src.metricSpec.mode = cap.recordMetricMode leaf)
    (hbound : src.m.dist src.xs src.ys ≤ cap.impl.bound leaf)
    (hne :
      ∀ as bs : List src.σ,
        (cap.recordMetric leaf).dist (as.map proj) (bs.map proj)
          ≤ src.m.dist as bs) :
    MemberFiniteEvidence src cap leaf proj :=
  .sameKind
    { sameKind := hkind
      sourceBound := hbound
      nonexp := hne }

/-- LCS consumer destructor. Same-kind LCS evidence normalizes to scale `1`;
    scaled LCS evidence is returned unchanged. -/
noncomputable def toScaledLcs {src : ClusterSource}
    {leafTy : CoreTy} {cap : RecordCap leafTy}
    {leaf : leafTy.denote} {proj : src.σ → cap.impl.Row}
    (hm : MemberFiniteEvidence src cap leaf proj)
    (hconsumer : cap.recordMetricMode leaf = .lcs) :
    ∃ scale : ℕ, MemberScaledLcsEvidence src cap leaf proj scale := by
  cases hm with
  | scaledLcs scale hs =>
      exact ⟨scale, hs⟩
  | userMap hu =>
      have hk := hu.consumerMode
      rw [hconsumer] at hk
      cases hk
  | conditionalUser hu =>
      have hk := hu.consumerMode
      rw [hconsumer] at hk
      cases hk
  | sameKind h =>
      have hsrc : src.metricSpec.mode = .lcs :=
        h.sameKind.trans hconsumer
      refine ⟨1, hconsumer,
        src.metricSpec.scale?_eq_some_one_of_mode_lcs hsrc, ?_, ?_⟩
      · simpa using h.sourceBound
      · intro as bs _hvalid_as _hvalid_bs
        simpa using h.nonexp as bs

/-- Normalize either same-mode or already-mapped user-batch evidence for a
    user-metric consumer. A scaled-LCS member cannot have such a consumer
    metric. -/
noncomputable def toUserMap {src : ClusterSource}
    {leafTy : CoreTy} {cap : RecordCap leafTy}
    {leaf : leafTy.denote} {proj : src.σ → cap.impl.Row}
    (hm : MemberFiniteEvidence src cap leaf proj)
    (hconsumer : cap.recordMetricMode leaf = .user) :
    MemberUserMapEvidence src cap leaf proj := by
  cases hm with
  | sameKind h =>
      exact { consumerMode := hconsumer, sourceBound := h.sourceBound }
  | userMap h =>
      exact { consumerMode := hconsumer, sourceBound := h.sourceBound }
  | scaledLcs scale h =>
      have hk := h.consumerKind
      rw [hconsumer] at hk
      cases hk
  | conditionalUser h =>
      exact { consumerMode := hconsumer, sourceBound := h.sourceBound }

end MemberFiniteEvidence

/-- One member's evidence against the cluster table: the records view
    always exists, while finite metric evidence is gated on that member's
    own `HasSourceBound`. -/
def MemberSourceEvidence.At (cluster : ℕ → Option ClusterSource)
    {leafTy : CoreTy} (cap : RecordCap leafTy)
    (leaf leaf' : leafTy.denote) : Prop :=
  ∃ src : ClusterSource,
    cluster (cap.align leaf) = some src ∧
    ∃ proj : src.σ → cap.impl.Row,
      cap.impl.records leaf  = src.xs.map proj ∧
      cap.impl.records leaf' = src.ys.map proj ∧
      (∃ Valid : src.σ → Prop,
        (∀ row ∈ src.xs, Valid row) ∧
        (∀ row ∈ src.ys, Valid row) ∧
        src.metricSpec.UserMapCoherentOn (cap.metricSpec leaf) proj Valid) ∧
      src.metricSpec.UserMetadataCoherent (cap.metricSpec leaf) ∧
      (cap.HasSourceBound leaf →
        MemberFiniteEvidence src cap leaf proj)

def MemberSourceEvidence {Γ : List CoreTy}
    (cluster : ℕ → Option ClusterSource) (env env' : Env Γ) : Prop :=
  ∀ {leafTy : CoreTy} (rref : RecordRef Γ leafTy)
    (cap : RecordCap leafTy)
    {leaf leaf' : leafTy.denote},
    rref.lookup? env  = some leaf →
    rref.lookup? env' = some leaf' →
    MemberSourceEvidence.At cluster cap leaf leaf'

/-- **Cons-extension builder**: extend the member registry by one env
    head, supplying only the head's evidence; `.there` queries delegate
    to the base through the cluster-compatibility argument. -/
theorem MemberSourceEvidence.consOf
    {Γ : List CoreTy} {cluster cluster' : ℕ → Option ClusterSource}
    {env env' : Env Γ} {tyH : CoreTy} {w w' : tyH.denote}
    (base : MemberSourceEvidence cluster env env')
    (hclu : ∀ {leafTy : CoreTy} (rref : RecordRef Γ leafTy)
      (cap : RecordCap leafTy) {leaf : leafTy.denote},
      rref.lookup? env = some leaf →
      cluster' (cap.align leaf) = cluster (cap.align leaf))
    (hhead : ∀ {leafTy : CoreTy} (p : RecordPath tyH leafTy)
      (cap : RecordCap leafTy) {leaf leaf' : leafTy.denote},
      p.apply? w = some leaf → p.apply? w' = some leaf' →
      MemberSourceEvidence.At cluster' cap leaf leaf') :
    MemberSourceEvidence cluster' (.cons w env) (.cons w' env') := by
  intro leafTy rref cap leaf leaf' hl hl'
  obtain ⟨t, r, p⟩ := rref
  cases r with
  | here =>
      exact hhead p cap
        (by simpa [RecordRef.lookup?, Env.lookup] using hl)
        (by simpa [RecordRef.lookup?, Env.lookup] using hl')
  | there r' =>
      have hl_old : (⟨t, r', p⟩ : RecordRef Γ leafTy).lookup? env
          = some leaf := by
        simpa [RecordRef.lookup?, Env.lookup] using hl
      obtain ⟨src, hcl, rest⟩ := base ⟨t, r', p⟩ cap hl_old
          (by simpa [RecordRef.lookup?, Env.lookup] using hl')
      exact ⟨src, (hclu ⟨t, r', p⟩ cap hl_old).trans hcl, rest⟩

/-- Re-root `MemberSourceEvidence` along a query remap (same shape as
    `SharedRecordSources.ofRemap`); the cluster map is unchanged. -/
theorem MemberSourceEvidence.ofRemap
    {Γ Γ' : List CoreTy} {cluster : ℕ → Option ClusterSource}
    {env env' : Env Γ} {env₂ env₂' : Env Γ'}
    (old : MemberSourceEvidence cluster env env')
    (f : ∀ {leafTy : CoreTy} (rref : RecordRef Γ' leafTy)
      (_cap : RecordCap leafTy) {leaf leaf' : leafTy.denote},
      rref.lookup? env₂ = some leaf → rref.lookup? env₂' = some leaf' →
      Σ' rref' : RecordRef Γ leafTy,
        rref'.lookup? env = some leaf ∧ rref'.lookup? env' = some leaf') :
    MemberSourceEvidence cluster env₂ env₂' := by
  intro leafTy rref cap leaf leaf' hl hl'
  obtain ⟨rref', h, h'⟩ := f rref cap hl hl'
  exact old rref' cap h h'

/-- **SourceAlignInv**: the invariant `eval_sound` threads. Two
    conceptual layers:
    1. align-id well-formedness and metric-free source/view provenance in
       `core`;
    2. per-member metric/bound evidence — `memberMetric`, gated on each
       member's own `HasSourceBound`: a `bound = none` intermediate
       registers vacuously, while finite flows keep full transfer evidence.

    Pairwise rule-facing queries are derived by metric kind
    (`SourceAlignInv.sharedSources`): ordinary queries use an LCS anchor,
    while user-metric anchors use user-id-coherent evidence. Both
    require `HasSourceBound` only on the anchoring side. -/
structure SourceAlignInv {Γ : List CoreTy} (env env' : Env Γ)
    (c : ℕ) : Type 1 extends core : SourceAlignRegistry env env' c where
  memberMetric : MemberSourceEvidence core.cluster env env'

/-- Counter weakening (the metric layer is counter-independent). -/
noncomputable def SourceAlignInv.weaken
    {Γ : List CoreTy} {env env' : Env Γ} {c c' : ℕ}
    (h : c ≤ c') (inv : SourceAlignInv env env' c) :
    SourceAlignInv env env' c' :=
  { core := inv.core.weaken h
    memberMetric := inv.memberMetric }


namespace SourceAlignInv

/-- Middle-drop (letBind): metric queries re-root by skipping the
    dropped slot. -/
noncomputable def dropMiddle
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    {tyM tyW : CoreTy} {u : tyM.denote} {u' : tyM.denote}
    {w w' : tyW.denote}
    (inv : SourceAlignInv (.cons w (.cons u env))
      (.cons w' (.cons u' env')) c) :
    SourceAlignInv (.cons w env) (.cons w' env') c :=
  { core := inv.core.dropMiddle
    memberMetric := MemberSourceEvidence.ofRemap inv.memberMetric
      (f := by
        intro leafTy rref cap leaf leaf' hl hl'
        obtain ⟨t, r, p⟩ := rref
        cases r with
        | here =>
            exact ⟨⟨tyW, .here, p⟩,
              by simpa [RecordRef.lookup?, Env.lookup] using hl,
              by simpa [RecordRef.lookup?, Env.lookup] using hl'⟩
        | there r' =>
            exact ⟨⟨t, .there (.there r'), p⟩,
              by simpa [RecordRef.lookup?, Env.lookup] using hl,
              by simpa [RecordRef.lookup?, Env.lookup] using hl'⟩) }

/-- Pair fuse: component queries re-root through `.fst`/`.snd` paths —
    lossless under RecordRef keys. -/
noncomputable def fusePairProjection
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    {a b : CoreTy} {pv₁ pv₁' : a.denote} {pv₂ pv₂' : b.denote}
    (inv : SourceAlignInv (.cons pv₂ (.cons pv₁ env))
      (.cons pv₂' (.cons pv₁' env')) c) :
    SourceAlignInv (.cons (ty := .pair a b) (pv₁, pv₂) env)
      (.cons (ty := .pair a b) (pv₁', pv₂') env') c :=
  { core := inv.core.fusePairProjection
    memberMetric := MemberSourceEvidence.ofRemap inv.memberMetric
      (f := by
        intro leafTy rref cap leaf leaf' hl hl'
        obtain ⟨t, r, p⟩ := rref
        cases r with
        | here =>
            cases p with
            | self => exact (nomatch cap)
            | fst p =>
                exact ⟨⟨a, .there .here, p⟩,
                  by simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hl,
                  by simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hl'⟩
            | snd p =>
                exact ⟨⟨b, .here, p⟩,
                  by simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hl,
                  by simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hl'⟩
        | there r' =>
            exact ⟨⟨t, .there (.there r'), p⟩,
              by simpa [RecordRef.lookup?, Env.lookup] using hl,
              by simpa [RecordRef.lookup?, Env.lookup] using hl'⟩) }

/-- List-cons fuse. -/
noncomputable def fuseListConsProjection
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    {a : CoreTy} {x x' : a.denote} {xs xs' : List a.denote}
    (inv : SourceAlignInv (.cons (ty := .list a) xs (.cons x env))
      (.cons (ty := .list a) xs' (.cons x' env')) c) :
    SourceAlignInv (.cons (ty := .list a) (x :: xs) env)
      (.cons (ty := .list a) (x' :: xs') env') c :=
  { core := inv.core.fuseListConsProjection
    memberMetric := MemberSourceEvidence.ofRemap inv.memberMetric
      (f := by
        intro leafTy rref cap leaf leaf' hl hl'
        obtain ⟨t, r, p⟩ := rref
        cases r with
        | here =>
            cases p with
            | self => exact (nomatch cap)
            | listIdx k p =>
                cases k with
                | zero =>
                    exact ⟨⟨a, .there .here, p⟩,
                      by simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hl,
                      by simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hl'⟩
                | succ k =>
                    exact ⟨⟨.list a, .here, .listIdx k p⟩,
                      by simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hl,
                      by simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hl'⟩
        | there r' =>
            exact ⟨⟨t, .there (.there r'), p⟩,
              by simpa [RecordRef.lookup?, Env.lookup] using hl,
              by simpa [RecordRef.lookup?, Env.lookup] using hl'⟩) }

/-- First projection. -/
noncomputable def fstProjection
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    {a b : CoreTy} {pv : CoreTy.denote (.pair a b)}
    {pv' : CoreTy.denote (.pair a b)}
    (inv : SourceAlignInv (.cons pv env) (.cons pv' env') c) :
    SourceAlignInv (.cons pv.1 env) (.cons pv'.1 env') c :=
  { core := inv.core.fstProjection
    memberMetric := MemberSourceEvidence.ofRemap inv.memberMetric
      (f := by
        intro leafTy rref cap leaf leaf' hl hl'
        obtain ⟨t, r, p⟩ := rref
        cases r with
        | here =>
            exact ⟨⟨.pair a b, .here, .fst p⟩,
              by simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hl,
              by simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hl'⟩
        | there r' =>
            exact ⟨⟨t, .there r', p⟩,
              by simpa [RecordRef.lookup?, Env.lookup] using hl,
              by simpa [RecordRef.lookup?, Env.lookup] using hl'⟩) }

/-- Second projection. -/
noncomputable def sndProjection
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    {a b : CoreTy} {pv : CoreTy.denote (.pair a b)}
    {pv' : CoreTy.denote (.pair a b)}
    (inv : SourceAlignInv (.cons pv env) (.cons pv' env') c) :
    SourceAlignInv (.cons pv.2 env) (.cons pv'.2 env') c :=
  { core := inv.core.sndProjection
    memberMetric := MemberSourceEvidence.ofRemap inv.memberMetric
      (f := by
        intro leafTy rref cap leaf leaf' hl hl'
        obtain ⟨t, r, p⟩ := rref
        cases r with
        | here =>
            exact ⟨⟨.pair a b, .here, .snd p⟩,
              by simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hl,
              by simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?] using hl'⟩
        | there r' =>
            exact ⟨⟨t, .there r', p⟩,
              by simpa [RecordRef.lookup?, Env.lookup] using hl,
              by simpa [RecordRef.lookup?, Env.lookup] using hl'⟩) }

/-- ListGet projection (`pvs[i]? = some pv`). -/
noncomputable def listGetProjection
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    {a : CoreTy} {pvs : CoreTy.denote (.list a)}
    {pvs' : CoreTy.denote (.list a)}
    {pv pv' : CoreTy.denote a} (i : ℕ)
    (hi : pvs[i]? = some pv) (hi' : pvs'[i]? = some pv')
    (inv : SourceAlignInv (.cons pvs env) (.cons pvs' env') c) :
    SourceAlignInv (.cons pv env) (.cons pv' env') c :=
  { core := inv.core.listGetProjection i hi hi'
    memberMetric := MemberSourceEvidence.ofRemap inv.memberMetric
      (f := by
        intro leafTy rref cap leaf leaf' hl hl'
        obtain ⟨t, r, p⟩ := rref
        cases r with
        | here =>
            exact ⟨⟨.list a, .here, .listIdx i p⟩,
              by simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?, hi] using hl,
              by simpa [RecordRef.lookup?, Env.lookup, RecordPath.apply?, hi'] using hl'⟩
        | there r' =>
            exact ⟨⟨t, .there r', p⟩,
              by simpa [RecordRef.lookup?, Env.lookup] using hl,
              by simpa [RecordRef.lookup?, Env.lookup] using hl'⟩) }

/-- Cons-alias extension: the new head aliases `env.lookup ref`; member
    queries at the head re-root to `ref`. -/
noncomputable def consAlias
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    {ty : CoreTy} (inv : SourceAlignInv env env' c) (ref : Ref Γ ty) :
    SourceAlignInv (.cons (env.lookup ref) env)
      (.cons (env'.lookup ref) env') c :=
  { core := inv.core.aliasExtension ref
    memberMetric := MemberSourceEvidence.ofRemap inv.memberMetric
      (f := by
        intro leafTy rref cap leaf leaf' hl hl'
        obtain ⟨t, r, p⟩ := rref
        cases r with
        | here =>
            exact ⟨⟨ty, ref, p⟩,
              by simpa [RecordRef.lookup?, Env.lookup] using hl,
              by simpa [RecordRef.lookup?, Env.lookup] using hl'⟩
        | there r' =>
            exact ⟨⟨t, r', p⟩,
              by simpa [RecordRef.lookup?, Env.lookup] using hl,
              by simpa [RecordRef.lookup?, Env.lookup] using hl'⟩) }

/-- Nil-list head: paths into `[]` have no leaves, so head member
    queries are vacuous. -/
noncomputable def consNilList
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    {a : CoreTy} (inv : SourceAlignInv env env' c) :
    SourceAlignInv (.cons (ty := .list a) [] env)
      (.cons (ty := .list a) [] env') c :=
  { core := inv.core.consNilList
    memberMetric := by
      intro leafTy rref cap leaf leaf' hl hl'
      obtain ⟨t, r, p⟩ := rref
      cases r with
      | here =>
          cases p with
          | self => exact (nomatch cap)
          | listIdx k p =>
              exfalso
              simp [RecordRef.lookup?, Env.lookup, RecordPath.apply?] at hl
      | there r' =>
          exact inv.memberMetric ⟨t, r', p⟩ cap
            (by simpa [RecordRef.lookup?, Env.lookup] using hl)
            (by simpa [RecordRef.lookup?, Env.lookup] using hl') }

/-- **Derived pairwise shared-source queries** (rule-facing API): both
    members' projections come from the same canonical cluster source
    (align equality identifies the cluster), the anchor's metric
    clauses open its gated per-member evidence, and the second member's
    nonexpansiveness stays gated on its own `HasSourceBound`. -/
noncomputable def sharedSources
    {Γ : List CoreTy} {env env' : Env Γ} {c : ℕ}
    (inv : SourceAlignInv env env' c) :
    SharedRecordSources env env' where
  sharedSource := by
    intro leafTy₁ leafTy₂ rref₁ cap₁ rref₂ cap₂ leaf₁ leaf₁' leaf₂ leaf₂'
      hl₁ hl₁' hl₂ hl₂' hk hlcs halign hfin
    obtain ⟨src₁, hcl₁, proj₁, hx₁, hy₁, _hcoh₁, _hmeta₁, hmet₁⟩ :=
      inv.memberMetric rref₁ cap₁ hl₁ hl₁'
    obtain ⟨src₂, hcl₂, proj₂, hx₂, hy₂, _hcoh₂, _hmeta₂, hmet₂⟩ :=
      inv.memberMetric rref₂ cap₂ hl₂ hl₂'
    rw [halign] at hcl₁
    obtain rfl : src₁ = src₂ := Option.some.inj (hcl₁.symm.trans hcl₂)
    let hm₁ := hmet₁ hfin
    cases hm₁ with
    | sameKind hm₁ =>
        refine ⟨src₁.σ, src₁.metricSpec, src₁.xs, src₁.ys, proj₁, proj₂,
          hx₁, hy₁, hx₂, hy₂, hm₁.sourceBound, hm₁.sameKind,
          hm₁.nonexp, ?_⟩
        intro hfin₂
        cases hmet₂ hfin₂ with
        | sameKind hm₂ => exact hm₂.nonexp
        | userMap hm₂ =>
            have hk₂ := hm₂.consumerMode
            rw [← hk, hlcs] at hk₂
            cases hk₂
        | conditionalUser hm₂ =>
            have hk₂ := hm₂.consumerMode
            rw [← hk, hlcs] at hk₂
            cases hk₂
        | scaledLcs scale hs₂ =>
            intro as bs
            have hsrc_lcs : src₁.metricSpec.mode = .lcs := by
              exact (hm₁.sameKind.trans hk).trans hs₂.consumerKind
            rw [RecordCap.recordMetric_eq_lcs_of_mode _ _ hs₂.consumerKind]
            exact Nat.le_trans (lcsDist_map_le proj₂ as bs)
              (src₁.metricSpec.lcs_dist_le_metric_of_mode hsrc_lcs as bs)
    | scaledLcs scale hs₁ =>
        have hkind₂ : cap₂.recordMetricMode leaf₂ = .lcs := by
          rw [← hk]
          exact hs₁.consumerKind
        refine ⟨src₁.σ, RecordMetricSpec.lcs, src₁.xs, src₁.ys, proj₁, proj₂,
          hx₁, hy₁, hx₂, hy₂, ?_, ?_, ?_, ?_⟩
        · exact Nat.le_trans
            (src₁.metricSpec.lcs_dist_le_scale_metric_of_scale hs₁.scale_eq
              src₁.valid.1 src₁.valid.2)
            hs₁.sourceBound
        · simpa [RecordMetricSpec.mode] using hs₁.consumerKind.symm
        · intro as bs
          rw [RecordCap.recordMetric_eq_lcs_of_mode _ _ hs₁.consumerKind]
          exact lcsDist_map_le proj₁ as bs
        · intro _hfin₂ as bs
          rw [RecordCap.recordMetric_eq_lcs_of_mode _ _ hkind₂]
          exact lcsDist_map_le proj₂ as bs
    | userMap hu₁ =>
        have hk₁ := hu₁.consumerMode
        rw [hlcs] at hk₁
        cases hk₁
    | conditionalUser hu₁ =>
        have hk₁ := hu₁.consumerMode
        rw [hlcs] at hk₁
        cases hk₁
  sourceAlignedView := by
    intro leafTy₁ leafTy₂ rref₁ cap₁ rref₂ cap₂ leaf₁ leaf₁' leaf₂ leaf₂'
      hl₁ hl₁' hl₂ hl₂' hlcs halign hfin
    obtain ⟨src₁, hcl₁, proj₁, hx₁, hy₁, _hcoh₁, _hmeta₁, hmet₁⟩ :=
      inv.memberMetric rref₁ cap₁ hl₁ hl₁'
    obtain ⟨src₂, hcl₂, proj₂, hx₂, hy₂, _hcoh₂, _hmeta₂, _hmet₂⟩ :=
      inv.memberMetric rref₂ cap₂ hl₂ hl₂'
    rw [halign] at hcl₁
    obtain rfl : src₁ = src₂ := Option.some.inj (hcl₁.symm.trans hcl₂)
    let hm₁ := hmet₁ hfin
    cases hm₁ with
    | sameKind hm₁ =>
        exact ⟨src₁.σ, src₁.metricSpec, src₁.xs, src₁.ys, proj₁, proj₂,
          hx₁, hy₁, hx₂, hy₂, hm₁.sourceBound, hm₁.sameKind,
          hm₁.nonexp⟩
    | scaledLcs scale hs₁ =>
        refine ⟨src₁.σ, RecordMetricSpec.lcs, src₁.xs, src₁.ys, proj₁, proj₂,
          hx₁, hy₁, hx₂, hy₂, ?_, ?_, ?_⟩
        · exact Nat.le_trans
            (src₁.metricSpec.lcs_dist_le_scale_metric_of_scale hs₁.scale_eq
              src₁.valid.1 src₁.valid.2)
            hs₁.sourceBound
        · simpa [RecordMetricSpec.mode] using hs₁.consumerKind.symm
        · intro as bs
          rw [RecordCap.recordMetric_eq_lcs_of_mode _ _ hs₁.consumerKind]
          exact lcsDist_map_le proj₁ as bs
    | userMap hu₁ =>
        have hk₁ := hu₁.consumerMode
        rw [hlcs] at hk₁
        cases hk₁
    | conditionalUser hu₁ =>
        have hk₁ := hu₁.consumerMode
        rw [hlcs] at hk₁
        cases hk₁
  userSourceAlignedView := by
    intro leafTy₁ leafTy₂ rref₁ cap₁ rref₂ cap₂ leaf₁ leaf₁' leaf₂ leaf₂'
      hl₁ hl₁' hl₂ hl₂' huser halign hfin
    obtain ⟨src₁, hcl₁, proj₁, hx₁, hy₁, hcoh₁, hmeta₁, hmet₁⟩ :=
      inv.memberMetric rref₁ cap₁ hl₁ hl₁'
    obtain ⟨src₂, hcl₂, proj₂, hx₂, hy₂, _hcoh₂, _hmeta₂, _hmet₂⟩ :=
      inv.memberMetric rref₂ cap₂ hl₂ hl₂'
    rw [halign] at hcl₁
    obtain rfl : src₁ = src₂ := Option.some.inj (hcl₁.symm.trans hcl₂)
    obtain ⟨Valid, hvalid₁, hvalid₁', hcoh₁⟩ := hcoh₁
    refine ⟨src₁.σ, src₁.metricSpec, src₁.xs, src₁.ys, proj₁, proj₂,
      hx₁, hy₁, hx₂, hy₂, ?_, Valid, hvalid₁, hvalid₁', hcoh₁,
      hmeta₁⟩
    cases hmet₁ hfin with
    | sameKind hm => exact hm.sourceBound
    | scaledLcs scale hm =>
        have hmode : cap₁.recordMetricMode leaf₁ = .user :=
          RecordMetricSpec.mode_eq_user_of_userGrouping?_isSome
            (cap₁.metricSpec leaf₁) huser
        rw [hm.consumerKind] at hmode
        cases hmode
    | userMap hm => exact hm.sourceBound
    | conditionalUser hm => exact hm.sourceBound

end SourceAlignInv

end PrivJail
