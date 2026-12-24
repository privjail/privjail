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

import PrivJail.CoreTypes
import PrivJail.Metric.UserBatch
import PrivJail.Result

/-- Destructure a cons-cons `List.Forall₂` (Prop-mode inversion used in
    Type-valued recursion via `(·).1` / `(·).2`). -/
theorem List.Forall₂.cons_inversion {α β : Type _} {R : α → β → Prop}
    {a : α} {b : β} {as : List α} {bs : List β}
    (h : List.Forall₂ R (a :: as) (b :: bs)) : R a b ∧ List.Forall₂ R as bs := by
  cases h; exact ⟨‹_›, ‹_›⟩

namespace PrivJail

/-! ## One-run metadata validity — the `metadata_sound` obligation

`MetadataValid ty v` is the bundled single-run metadata invariant
that every successful rule application must establish for its output.
It is the canonical predicate threaded through

* `RuleSoundness.metadata_sound`
* `EnvMetadataValid.metadata` (the per-slot env invariant)
* `Program.eval_metadataValid`
* `Args.lookupEnv_metadataValid`

— the per-component recursive dispatchers `MetadataComponent.ShapeValid` /
`MetadataComponent.DomainValid` / `MetadataComponent.SizeValid` /
`MetadataComponent.FiniteValid` / `MetadataComponent.ProvenanceValid`
defined below are an implementation detail used to give the global predicate
a uniform shape over the `CoreTy` index (pair / list / pub / composite). For
the semantic meaning of each component on a private term family, open the
corresponding `PrivTerm/<Family>.lean` and inspect `PrivX.MetadataValid`. -/

/-! ### Generic component layer: `MetadataComponent`

`MetadataComponent.ShapeValid` / `MetadataComponent.DomainValid` /
`MetadataComponent.SizeValid` / `MetadataComponent.FiniteValid` /
`MetadataComponent.ProvenanceValid` are the `CoreTy`-indexed component
dispatchers used by the `MetadataValid` projection theorems and by a small
number of generic helpers that quantify over one component across all
`CoreTy` shapes (notably the `.list` and `.pair` recursion). Each dispatcher
delegates its nontrivial private leaves to the corresponding leaf predicate
defined in `PrivTerm/<Family>.lean` and is vacuous at other leaves.

This is not a compatibility namespace: it is the stable internal
generic-component layer underneath `MetadataValid`. New rule-local
proofs should still prefer the local leaf projections
(`PrivSeries.MetadataValid.domain`, etc.); `MetadataComponent` is the
right name only when the proof must be polymorphic in `ty`. -/

namespace MetadataComponent

/-- Shape validity dispatcher. -/
@[reducible] def ShapeValid : (ty : CoreTy) → CoreTy.denote ty → Prop
  | .privNDArray, v => PrivNDArray.ShapeValid v
  | .privSeries, v => PrivSeries.ShapeValid v
  | .privDataFrame, v => PrivDataFrame.ShapeValid v
  | .privAggNDArray, v => PrivAggNDArray.ShapeValid v
  | .privAggSeries, v => PrivAggSeries.ShapeValid v
  | .privAggDataFrame, v => PrivAggDataFrame.ShapeValid v
  | .pair a b, v => ShapeValid a v.1 ∧ ShapeValid b v.2
  | .list a, xs => listForall (ShapeValid a) xs
  | _, _ => True
where
  listForall {α : Type} (p : α → Prop) : List α → Prop
    | [] => True
    | x :: xs => p x ∧ listForall p xs

/-- Domain validity dispatcher. -/
@[reducible] def DomainValid : (ty : CoreTy) → CoreTy.denote ty → Prop
  | .privNDArray, v => PrivNDArray.DomainValid v
  | .privSeries, v => PrivSeries.DomainValid v
  | .privDataFrame, v => PrivDataFrame.DomainValid v
  | .privAggNDArray, v => PrivAggNDArray.DomainValid v
  | .privAggSeries, v => PrivAggSeries.DomainValid v
  | .privAggDataFrame, v => PrivAggDataFrame.DomainValid v
  | .pair a b, v => DomainValid a v.1 ∧ DomainValid b v.2
  | .list a, xs => listForall (DomainValid a) xs
  | _, _ => True
where
  listForall {α : Type} (p : α → Prop) : List α → Prop
    | [] => True
    | x :: xs => p x ∧ listForall p xs

/-- Size validity dispatcher. Private array/table leaves delegate to their
    family-specific size invariant; scalar and public leaves are vacuous. -/
@[reducible] def SizeValid : (ty : CoreTy) → CoreTy.denote ty → Prop
  | .privNDArray, v => PrivNDArray.SizeValid v
  | .privSeries, v => PrivSeries.SizeValid v
  | .privDataFrame, v => PrivDataFrame.SizeValid v
  | .privAggNDArray, v => PrivAggNDArray.SizeValid v
  | .privAggSeries, v => PrivAggSeries.SizeValid v
  | .privAggDataFrame, v => PrivAggDataFrame.SizeValid v
  | .pair a b, v => SizeValid a v.1 ∧ SizeValid b v.2
  | .list a, xs => listForall (SizeValid a) xs
  | _, _ => True
where
  listForall {α : Type} (p : α → Prop) : List α → Prop
    | [] => True
    | x :: xs => p x ∧ listForall p xs

/-- Float-finiteness dispatcher: every float cell carried by the value
    is finite. Vacuous for non-float kinds and for types that cannot
    carry float cells. -/
@[reducible] def FiniteValid : (ty : CoreTy) → CoreTy.denote ty → Prop
  | .privSeries, v => PrivSeries.FiniteValid v
  | .privDataFrame, v => PrivDataFrame.FiniteValid v
  | .pair a b, v => FiniteValid a v.1 ∧ FiniteValid b v.2
  | .list a, xs => listForall (FiniteValid a) xs
  | _, _ => True
where
  listForall {α : Type} (p : α → Prop) : List α → Prop
    | [] => True
    | x :: xs => p x ∧ listForall p xs

/-- Provenance validity dispatcher. Currently non-trivial only for
    `privNDArray`; other leaves remain vacuous until they gain explicit
    provenance metadata. -/
@[reducible] def ProvenanceValid : (ty : CoreTy) → CoreTy.denote ty → Prop
  | .privNDArray, v => PrivNDArray.ProvenanceValid v
  | .pair a b, v => ProvenanceValid a v.1 ∧ ProvenanceValid b v.2
  | .list a, xs => listForall (ProvenanceValid a) xs
  | _, _ => True
where
  listForall {α : Type} (p : α → Prop) : List α → Prop
    | [] => True
    | x :: xs => p x ∧ listForall p xs

end MetadataComponent

/-! ### `MetadataValid`: the primary bundled obligation -/

/-- Bundled one-run metadata validity for a `CoreTy.denote ty` value.
    The primary `metadata_sound` / `eval_metadataValid` /
    `EnvMetadataValid.metadata` target type.

    For private leaf families, this `@[reducible] def` *reduces* to the
    family's local `PrivX.MetadataValid` structure (defined alongside
    the term in `PrivTerm/<Family>.lean`). Rule proofs hovering over a
    `metadata_sound` goal therefore see the leaf-specific obligation
    directly. Composite shapes (`pair`, `list`) recurse; scalar and public
    leaves (`privNat`, `privInt`, `privFloat`, `privDimInt`, `pub α`) are
    vacuously `True`. -/
@[reducible] def MetadataValid : (ty : CoreTy) → CoreTy.denote ty → Prop
  | .privNDArray, v => PrivNDArray.MetadataValid v
  | .privSeries, v => PrivSeries.MetadataValid v
  | .privDataFrame, v => PrivDataFrame.MetadataValid v
  | .privAggNDArray, v => PrivAggNDArray.MetadataValid v
  | .privAggSeries, v => PrivAggSeries.MetadataValid v
  | .privAggDataFrame, v => PrivAggDataFrame.MetadataValid v
  | .pair a b, v => MetadataValid a v.1 ∧ MetadataValid b v.2
  | .list a, xs => listForall (MetadataValid a) xs
  | _, _ => True
where
  listForall {α : Type} (p : α → Prop) : List α → Prop
    | [] => True
    | x :: xs => p x ∧ listForall p xs

namespace MetadataValid

/-- Convert `MetadataValid.listForall` to `MetadataComponent.ShapeValid.listForall` via a
    pointwise IH. Recurses structurally on the list, so termination is
    decoupled from `ty` recursion in the projection theorems. -/
private theorem shape_listForall {a : CoreTy}
    (ih : ∀ v : a.denote, MetadataValid a v → MetadataComponent.ShapeValid a v) :
    ∀ xs : List a.denote,
      MetadataValid.listForall (MetadataValid a) xs →
      MetadataComponent.ShapeValid.listForall (MetadataComponent.ShapeValid a) xs
  | [], _ => True.intro
  | _ :: rest, h => ⟨ih _ h.1, shape_listForall ih rest h.2⟩

/-- Analogue of `shape_listForall` for the `domain` projection. -/
private theorem domain_listForall {a : CoreTy}
    (ih : ∀ v : a.denote, MetadataValid a v → MetadataComponent.DomainValid a v) :
    ∀ xs : List a.denote,
      MetadataValid.listForall (MetadataValid a) xs →
      MetadataComponent.DomainValid.listForall (MetadataComponent.DomainValid a) xs
  | [], _ => True.intro
  | _ :: rest, h => ⟨ih _ h.1, domain_listForall ih rest h.2⟩

/-- Analogue of `shape_listForall` for the `size` projection. -/
private theorem size_listForall {a : CoreTy}
    (ih : ∀ v : a.denote, MetadataValid a v → MetadataComponent.SizeValid a v) :
    ∀ xs : List a.denote,
      MetadataValid.listForall (MetadataValid a) xs →
      MetadataComponent.SizeValid.listForall (MetadataComponent.SizeValid a) xs
  | [], _ => True.intro
  | _ :: rest, h => ⟨ih _ h.1, size_listForall ih rest h.2⟩

/-- Project a `MetadataValid` bundle to its `MetadataComponent.ShapeValid` component. -/
theorem shape : ∀ {ty : CoreTy} {v : CoreTy.denote ty},
    MetadataValid ty v → MetadataComponent.ShapeValid ty v
  | .privNat, _, _ => trivial
  | .privInt, _, _ => trivial
  | .privFloat, _, _ => trivial
  | .privDimInt, _, _ => trivial
  | .privNDArray, _, h => PrivNDArray.MetadataValid.shape h
  | .privSeries, _, h => PrivSeries.MetadataValid.shape h
  | .privDataFrame, _, h => PrivDataFrame.MetadataValid.shape h
  | .privAggNDArray, _, h => PrivAggNDArray.MetadataValid.shape h
  | .privAggSeries, _, h => PrivAggSeries.MetadataValid.shape h
  | .privAggDataFrame, _, h => PrivAggDataFrame.MetadataValid.shape h
  | .pub _, _, _ => trivial
  | .pair _ _, _, h => ⟨shape h.1, shape h.2⟩
  | .list _, _, h => shape_listForall (fun _ => shape) _ h
termination_by ty _ _ => sizeOf ty

/-- Project a `MetadataValid` bundle to its `MetadataComponent.DomainValid` component. -/
theorem domain : ∀ {ty : CoreTy} {v : CoreTy.denote ty},
    MetadataValid ty v → MetadataComponent.DomainValid ty v
  | .privNat, _, _ => trivial
  | .privInt, _, _ => trivial
  | .privFloat, _, _ => trivial
  | .privDimInt, _, _ => trivial
  | .privNDArray, _, h => PrivNDArray.MetadataValid.domain h
  | .privSeries, _, h => PrivSeries.MetadataValid.domain h
  | .privDataFrame, _, h => PrivDataFrame.MetadataValid.domain h
  | .privAggNDArray, _, h => PrivAggNDArray.MetadataValid.domain h
  | .privAggSeries, _, h => PrivAggSeries.MetadataValid.domain h
  | .privAggDataFrame, _, h => PrivAggDataFrame.MetadataValid.domain h
  | .pub _, _, _ => trivial
  | .pair _ _, _, h => ⟨domain h.1, domain h.2⟩
  | .list _, _, h => domain_listForall (fun _ => domain) _ h
termination_by ty _ _ => sizeOf ty

/-- Project a `MetadataValid` bundle to its `MetadataComponent.SizeValid` component. -/
theorem size : ∀ {ty : CoreTy} {v : CoreTy.denote ty},
    MetadataValid ty v → MetadataComponent.SizeValid ty v
  | .privNat, _, _ => trivial
  | .privInt, _, _ => trivial
  | .privFloat, _, _ => trivial
  | .privDimInt, _, _ => trivial
  | .privNDArray, _, h => PrivNDArray.MetadataValid.size h
  | .privSeries, _, h => PrivSeries.MetadataValid.size h
  | .privDataFrame, _, h => PrivDataFrame.MetadataValid.size h
  | .privAggNDArray, _, h => PrivAggNDArray.MetadataValid.size h
  | .privAggSeries, _, h => PrivAggSeries.MetadataValid.size h
  | .privAggDataFrame, _, h => PrivAggDataFrame.MetadataValid.size h
  | .pub _, _, _ => trivial
  | .pair _ _, _, h => ⟨size h.1, size h.2⟩
  | .list _, _, h => size_listForall (fun _ => size) _ h
termination_by ty _ _ => sizeOf ty

/-- Analogue of `shape_listForall` for the `finite` projection. -/
private theorem finite_listForall {a : CoreTy}
    (ih : ∀ v : a.denote, MetadataValid a v → MetadataComponent.FiniteValid a v) :
    ∀ xs : List a.denote,
      MetadataValid.listForall (MetadataValid a) xs →
      MetadataComponent.FiniteValid.listForall (MetadataComponent.FiniteValid a) xs
  | [], _ => True.intro
  | _ :: rest, h => ⟨ih _ h.1, finite_listForall ih rest h.2⟩

/-- Analogue of `shape_listForall` for the `provenance` projection. -/
private theorem provenance_listForall {a : CoreTy}
    (ih : ∀ v : a.denote, MetadataValid a v → MetadataComponent.ProvenanceValid a v) :
    ∀ xs : List a.denote,
      MetadataValid.listForall (MetadataValid a) xs →
      MetadataComponent.ProvenanceValid.listForall (MetadataComponent.ProvenanceValid a) xs
  | [], _ => True.intro
  | _ :: rest, h => ⟨ih _ h.1, provenance_listForall ih rest h.2⟩

/-- Project a `MetadataValid` bundle to its `MetadataComponent.FiniteValid` component. -/
theorem finite : ∀ {ty : CoreTy} {v : CoreTy.denote ty},
    MetadataValid ty v → MetadataComponent.FiniteValid ty v
  | .privNat, _, _ => trivial
  | .privInt, _, _ => trivial
  | .privFloat, _, _ => trivial
  | .privDimInt, _, _ => trivial
  | .privNDArray, _, _ => trivial
  | .privSeries, _, h => PrivSeries.MetadataValid.finite h
  | .privDataFrame, _, h => PrivDataFrame.MetadataValid.finite h
  | .privAggNDArray, _, _ => trivial
  | .privAggSeries, _, _ => trivial
  | .privAggDataFrame, _, _ => trivial
  | .pub _, _, _ => trivial
  | .pair _ _, _, h => ⟨finite h.1, finite h.2⟩
  | .list _, _, h => finite_listForall (fun _ => finite) _ h
termination_by ty _ _ => sizeOf ty

/-- Project a `MetadataValid` bundle to its
    `MetadataComponent.ProvenanceValid` component. -/
theorem provenance : ∀ {ty : CoreTy} {v : CoreTy.denote ty},
    MetadataValid ty v → MetadataComponent.ProvenanceValid ty v
  | .privNat, _, _ => trivial
  | .privInt, _, _ => trivial
  | .privFloat, _, _ => trivial
  | .privDimInt, _, _ => trivial
  | .privNDArray, _, h => PrivNDArray.MetadataValid.provenance h
  | .privSeries, _, _ => trivial
  | .privDataFrame, _, _ => trivial
  | .privAggNDArray, _, _ => trivial
  | .privAggSeries, _, _ => trivial
  | .privAggDataFrame, _, _ => trivial
  | .pub _, _, _ => trivial
  | .pair _ _, _, h => ⟨provenance h.1, provenance h.2⟩
  | .list _, _, h => provenance_listForall (fun _ => provenance) _ h
termination_by ty _ _ => sizeOf ty

/-- List-helper for the `.list` arm of `mk`: build
    `MetadataValid.listForall` from per-element `MetadataComponent.ShapeValid` /
    `MetadataComponent.DomainValid` / `MetadataComponent.SizeValid` (recursing structurally on the list).
    Used by `mk` to satisfy the `.list` case of the dispatcher. -/
private theorem mk_listForall {a : CoreTy}
    (ih : ∀ v : a.denote,
      MetadataComponent.ShapeValid a v → MetadataComponent.DomainValid a v → MetadataComponent.SizeValid a v →
      MetadataComponent.FiniteValid a v → MetadataComponent.ProvenanceValid a v → MetadataValid a v) :
    ∀ xs : List a.denote,
      MetadataComponent.ShapeValid.listForall (MetadataComponent.ShapeValid a) xs →
      MetadataComponent.DomainValid.listForall (MetadataComponent.DomainValid a) xs →
      MetadataComponent.SizeValid.listForall (MetadataComponent.SizeValid a) xs →
      MetadataComponent.FiniteValid.listForall (MetadataComponent.FiniteValid a) xs →
      MetadataComponent.ProvenanceValid.listForall (MetadataComponent.ProvenanceValid a) xs →
      MetadataValid.listForall (MetadataValid a) xs
  | [], _, _, _, _, _ => True.intro
  | _ :: rest, hs, hd, hz, hf, hp =>
      ⟨ih _ hs.1 hd.1 hz.1 hf.1 hp.1,
        mk_listForall ih rest hs.2 hd.2 hz.2 hf.2 hp.2⟩

/-- Build a `MetadataValid ty v` from its five components. Recurses
    on `ty` so each leaf case can apply the family's local
    `PrivX.MetadataValid.mk` constructor. -/
theorem mk : ∀ {ty : CoreTy} {v : CoreTy.denote ty},
    MetadataComponent.ShapeValid ty v → MetadataComponent.DomainValid ty v → MetadataComponent.SizeValid ty v →
    MetadataComponent.FiniteValid ty v → MetadataComponent.ProvenanceValid ty v →
    MetadataValid ty v
  | .privNat, _, _, _, _, _, _ => trivial
  | .privInt, _, _, _, _, _, _ => trivial
  | .privFloat, _, _, _, _, _, _ => trivial
  | .privDimInt, _, _, _, _, _, _ => trivial
  | .privNDArray, _, hs, hd, hz, _, hp => ⟨hs, hd, hz, hp⟩
  | .privSeries, _, hs, hd, hz, hf, _ => ⟨hs, hd, hz, hf⟩
  | .privDataFrame, _, hs, hd, hz, hf, _ => ⟨hs, hd, hz, hf⟩
  | .privAggNDArray, _, hs, hd, hz, _, _ => ⟨hs, hd, hz⟩
  | .privAggSeries, _, hs, hd, hz, _, _ => ⟨hs, hd, hz⟩
  | .privAggDataFrame, _, hs, hd, hz, _, _ => ⟨hs, hd, hz⟩
  | .pub _, _, _, _, _, _, _ => trivial
  | .pair _ _, _, hs, hd, hz, hf, hp =>
      ⟨mk hs.1 hd.1 hz.1 hf.1 hp.1, mk hs.2 hd.2 hz.2 hf.2 hp.2⟩
  | .list _, _, hs, hd, hz, hf, hp =>
      mk_listForall (fun _ => mk) _ hs hd hz hf hp
termination_by ty _ _ _ _ _ _ => sizeOf ty

end MetadataValid

/-! ### Environments and typed references -/

inductive Ref : List CoreTy → CoreTy → Type 1 where
  | here {Γ : List CoreTy} {ty : CoreTy} : Ref (ty :: Γ) ty
  | there {Γ : List CoreTy} {ty ty' : CoreTy} : Ref Γ ty → Ref (ty' :: Γ) ty

namespace Ref

/-- A type-preserving renaming between de Bruijn environments. -/
abbrev Renaming (Γ Δ : List CoreTy) : Type 1 :=
  ∀ {ty : CoreTy}, Ref Γ ty → Ref Δ ty

namespace Renaming

/-- Identity renaming. -/
@[reducible] def id {Γ : List CoreTy} : Renaming Γ Γ :=
  fun ref => ref

/-- Composition of typed renamings. -/
@[reducible] def comp {Γ Δ Θ : List CoreTy}
    (σ : Renaming Δ Θ) (ρ : Renaming Γ Δ) : Renaming Γ Θ :=
  fun ref => σ (ρ ref)

/-- Add one fresh head to the target environment. -/
@[reducible] def weaken {Γ : List CoreTy} (headTy : CoreTy) :
    Renaming Γ (headTy :: Γ) :=
  fun ref => .there ref

/-- Transport a renaming under a shared fresh head. -/
@[reducible] def lift {Γ Δ : List CoreTy} (ρ : Renaming Γ Δ)
    (headTy : CoreTy) : Renaming (headTy :: Γ) (headTy :: Δ)
  | _, .here => .here
  | _, .there ref => .there (ρ ref)

/-- Context obtained by successively adding the listed types as fresh
    de Bruijn heads, in list order. -/
def extendContext : List CoreTy → List CoreTy → List CoreTy
  | Γ, [] => Γ
  | Γ, headTy :: rest => extendContext (headTy :: Γ) rest

/-- Add several fresh heads to the target environment. -/
@[reducible] def weakenMany {Γ : List CoreTy} :
    (headTys : List CoreTy) → Renaming Γ (extendContext Γ headTys)
  | [] => id
  | headTy :: rest => fun ref =>
      weakenMany (Γ := headTy :: Γ) rest (.there ref)

end Renaming

/-- Apply a typed renaming to a reference. -/
@[reducible] def rename {Γ Δ : List CoreTy} {ty : CoreTy}
    (ref : Ref Γ ty) (ρ : Renaming Γ Δ) : Ref Δ ty :=
  ρ ref

/-- Weaken a reference under one fresh head. -/
@[reducible] def weaken {Γ : List CoreTy} {ty : CoreTy}
    (ref : Ref Γ ty) (headTy : CoreTy) : Ref (headTy :: Γ) ty :=
  ref.rename (Renaming.weaken headTy)

end Ref

inductive Env : List CoreTy → Type 1 where
  | nil : Env []
  | cons {Γ : List CoreTy} {ty : CoreTy} : CoreTy.denote ty → Env Γ → Env (ty :: Γ)

@[simp] def Env.lookup {Γ : List CoreTy} {ty : CoreTy} : Env Γ → Ref Γ ty → CoreTy.denote ty
  | .cons v _, Ref.here => v
  | .cons _ env, Ref.there ref => env.lookup ref

/-! ### `Args` — heterogeneous list of refs for an n-ary rule call.

`Args Γ inTys` bundles a `Ref Γ ty` per `ty ∈ inTys`. Used by
`Program.rule : Rule inTys outTy → Args Γ inTys → Program Γ outTy`
to translate from rule-level positional arguments to program-level
env refs. -/

inductive Args : List CoreTy → List CoreTy → Type 1 where
  | nil  {Γ : List CoreTy} : Args Γ []
  | cons {Γ : List CoreTy} {ty : CoreTy} {tys : List CoreTy} :
      Ref Γ ty → Args Γ tys → Args Γ (ty :: tys)

/-- Look up each ref in `args` against the program-level `env` to build
    the rule-level `Env inTys`. -/
def Args.lookupEnv {Γ inTys : List CoreTy} :
    Args Γ inTys → Env Γ → Env inTys
  | .nil, _ => .nil
  | .cons ref rest, env => .cons (env.lookup ref) (rest.lookupEnv env)

/-- Project a rule-level `Ref inTys ty` back to the program-level
    `Ref Γ ty` carried by `args`. -/
def Args.lookup {Γ inTys : List CoreTy} :
    Args Γ inTys → {ty : CoreTy} → Ref inTys ty → Ref Γ ty
  | .nil, _, ref => nomatch ref
  | .cons ref _, _, .here => ref
  | .cons _ rest, _, .there ref' => rest.lookup ref'

/-- Rename every outer reference in an argument list. -/
def Args.rename {Γ Δ tys : List CoreTy} (args : Args Γ tys)
    (ρ : Ref.Renaming Γ Δ) : Args Δ tys :=
  match args with
  | .nil => .nil
  | .cons ref rest => .cons (ref.rename ρ) (rest.rename ρ)

/-- Weaken an `Args` by adding a fresh slot at the head of the outer
    context through the general typed renaming API. -/
def Args.weaken {Γ tys : List CoreTy} (ty' : CoreTy) :
    Args Γ tys → Args (ty' :: Γ) tys :=
  fun args => args.rename (Ref.Renaming.weaken ty')

/-- The identity `Args` from a context to itself: each rule-level slot
    looks up the corresponding program-level slot. Used by helpers that
    convert single-rule evidence into program-level fragments. -/
def Args.identity : (Γ : List CoreTy) → Args Γ Γ
  | [] => .nil
  | ty :: rest => .cons .here ((Args.identity rest).weaken ty)

/-- Extend an `Args` with a shared fresh head: the new rule-level head
    maps to the new program-level head. -/
def Args.extendHead {Γ tys : List CoreTy} (ty' : CoreTy)
    (args : Args Γ tys) : Args (ty' :: Γ) (ty' :: tys) :=
  .cons .here (args.weaken ty')

@[simp] theorem Args.weaken_lookupEnv {Γ tys : List CoreTy} (ty' : CoreTy)
    (args : Args Γ tys) (v : ty'.denote) (env : Env Γ) :
    (args.weaken ty').lookupEnv (.cons v env) = args.lookupEnv env := by
  induction args with
  | nil => rfl
  | cons ref rest ih =>
      change Env.cons (env.lookup ref)
          ((rest.weaken ty').lookupEnv (.cons v env)) =
        Env.cons (env.lookup ref) (rest.lookupEnv env)
      rw [ih]

@[simp] theorem Args.lookupEnv_extendHead {Γ tys : List CoreTy} {ty' : CoreTy}
    (args : Args Γ tys) (v : ty'.denote) (env : Env Γ) :
    (args.extendHead ty').lookupEnv (.cons v env) =
      .cons v (args.lookupEnv env) := by
  simp [Args.extendHead, Args.lookupEnv, Env.lookup, Args.weaken_lookupEnv]

@[simp] theorem Args.identity_lookupEnv {Γ : List CoreTy} (env : Env Γ) :
    (Args.identity Γ).lookupEnv env = env := by
  induction env with
  | nil => rfl
  | cons v env ih =>
      simp [Args.identity, Args.lookupEnv, Args.weaken_lookupEnv, Env.lookup, ih]

@[simp] theorem Args.lookupEnv_lookup {Γ inTys : List CoreTy}
    (args : Args Γ inTys) (env : Env Γ) {ty : CoreTy} (ref : Ref inTys ty) :
    (args.lookupEnv env).lookup ref = env.lookup (args.lookup ref) := by
  induction args generalizing ty with
  | nil => cases ref
  | cons r _ ih =>
      cases ref with
      | here => rfl
      | there ref' => exact ih ref'

/-! ### Control-flow equivalence -/

/-- Control-flow / metadata equality dispatcher. Each `.privX` branch
    points to the `PrivX.ControlRel` predicate defined alongside the
    structure. Strong enough to make rule success/failure independent
    of the concrete private values at the same counter. -/
@[reducible] def ControlRel : (ty : CoreTy) → CoreTy.denote ty → CoreTy.denote ty → Prop
  | .privNat, v, v' => v.bound = v'.bound
  | .privInt, v, v' => v.bound = v'.bound
  | .privFloat, v, v' => v.k = v'.k ∧ v.boundInt = v'.boundInt
  | .privDimInt, v, v' =>
      v.base.bound = v'.base.bound ∧ v.align = v'.align ∧ v.scale = v'.scale
  | .privNDArray, v, v' => PrivNDArray.ControlRel v v'
  | .privSeries, v, v' => PrivSeries.ControlRel v v'
  | .privDataFrame, v, v' => PrivDataFrame.ControlRel v v'
  | .privAggNDArray, v, v' => PrivAggNDArray.ControlRel v v'
  | .privAggSeries, v, v' => PrivAggSeries.ControlRel v v'
  | .privAggDataFrame, v, v' => PrivAggDataFrame.ControlRel v v'
  | .pub _, n, n' => n = n'
  | .pair a b, v, v' => ControlRel a v.1 v'.1 ∧ ControlRel b v.2 v'.2
  | .list a, xs, ys => List.Forall₂ (ControlRel a) xs ys

inductive EnvControlRel : {Γ : List CoreTy} → Env Γ → Env Γ → Prop where
  | nil : EnvControlRel .nil .nil
  | cons {Γ : List CoreTy} {ty : CoreTy} {v v' : CoreTy.denote ty}
      {env env' : Env Γ} :
      ControlRel ty v v' → EnvControlRel env env' →
      EnvControlRel (.cons v env) (.cons v' env')

theorem EnvControlRel.lookup {Γ : List CoreTy} {ty : CoreTy} {env env' : Env Γ}
    (h : EnvControlRel env env') (ref : Ref Γ ty) :
    ControlRel ty (env.lookup ref) (env'.lookup ref) := by
  induction h with
  | nil => cases ref
  | cons hv _ ih =>
      cases ref with
      | here => exact hv
      | there ref => exact ih ref

/-- `ControlRel` is reflexive: every value is control-related to itself. -/
theorem ControlRel.refl : (ty : CoreTy) → (v : CoreTy.denote ty) → ControlRel ty v v
  | .privNat, _ => rfl
  | .privInt, _ => rfl
  | .privFloat, _ => ⟨rfl, rfl⟩
  | .privDimInt, _ => ⟨rfl, rfl, rfl⟩
  | .privNDArray, _ => ⟨rfl, rfl, rfl, rfl, rfl, PrivNDArrayStorage.ControlRel.refl _⟩
  | .privSeries, _ => ⟨rfl, rfl, rfl, rfl, rfl⟩
  | .privDataFrame, _ => ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  | .privAggNDArray, _ => ⟨rfl, rfl, rfl, rfl, fun _ => rfl⟩
  | .privAggSeries, _ => ⟨rfl, rfl, rfl, rfl, rfl⟩
  | .privAggDataFrame, _ => ⟨rfl, rfl, rfl, rfl, rfl⟩
  | .pub _, _ => rfl
  | .pair a b, v => ⟨ControlRel.refl a v.1, ControlRel.refl b v.2⟩
  | .list a, xs => by
      induction xs with
      | nil => exact List.Forall₂.nil
      | cons x xs ih => exact List.Forall₂.cons (ControlRel.refl a x) ih

theorem EnvControlRel.refl : {Γ : List CoreTy} → (env : Env Γ) → EnvControlRel env env
  | [], .nil => .nil
  | _ :: _, .cons v env => .cons (ControlRel.refl _ v) (EnvControlRel.refl env)

-- `EnvMetadataValid` / `EnvBoundRel` are defined at the end of this file.

/-- Result-level indistinguishability on the observable deterministic
    projection: both `Result`s are `.ok` with `ControlRel`-matching
    payloads, or both are `.error` with the same error kind. The `.ok`
    branch is the inductive strengthening that lets the error-timing /
    error-kind / public-output guarantees compose across rules (later
    steps branch and error on earlier outputs' metadata). -/
def ResultControlRel (ty : CoreTy)
    (r r' : Result PrivJailError (CoreTy.denote ty)) : Prop :=
  match r, r' with
  | .ok v, .ok v' => ControlRel ty v v'
  | .error e, .error e' => e = e'
  | _, _ => False

/-- Control-flow equality for two evaluations: same counter and
    `ResultControlRel` on the result component, both established by
    `control_sound`. Counter equality is an
    internal proof invariant, not a public guarantee: it is needed because
    fresh alignments are generated from the counter and can affect later
    success/error checks. -/
def EvalControlRel (ty : CoreTy)
    (r r' : Result PrivJailError (CoreTy.denote ty) × ℕ) : Prop :=
  r.2 = r'.2 ∧ ResultControlRel ty r.1 r'.1

/-- DB-free observed bound relation dispatcher. Each
    `.privX` branch delegates to the `PrivX.BoundRel` predicate defined
    alongside the structure in `PrivTerm/*.lean`. No alignment, source
    function, or DB-adjacency information appears here.

    `.pub` is `True`: public equality belongs to `ControlRel`, not to
    sensitivity. Pair/list recurse structurally. -/
@[reducible] def BoundRel :
    (ty : CoreTy) → CoreTy.denote ty → CoreTy.denote ty → Prop
  | .privNat, v, v' => PrivNat.BoundRel v v'
  | .privInt, v, v' => PrivInt.BoundRel v v'
  | .privFloat, v, v' => PrivFloat.BoundRel v v'
  | .privDimInt, v, v' => PrivDimInt.BoundRel v v'
  | .privNDArray, v, v' => PrivNDArray.BoundRel v v'
  | .privSeries, v, v' => PrivSeries.BoundRel v v'
  | .privDataFrame, v, v' => PrivDataFrame.BoundRel v v'
  | .privAggNDArray, v, v' => PrivAggNDArray.BoundRel v v'
  | .privAggSeries, v, v' => PrivAggSeries.BoundRel v v'
  | .privAggDataFrame, v, v' => PrivAggDataFrame.BoundRel v v'
  | .pub _, _, _ => True
  | .pair a b, v, v' => BoundRel a v.1 v'.1 ∧ BoundRel b v.2 v'.2
  | .list a, xs, ys => List.Forall₂ (BoundRel a) xs ys



/-! ### List element extraction helpers -/

/-- For a list-typed `MetadataComponent.ShapeValid`, indexing into the list with `xs[i]? = some x`
    yields `MetadataComponent.ShapeValid` for the element. Used by `listGet`. -/
theorem MetadataComponent.ShapeValid.list_get? {a : CoreTy} :
    ∀ {xs : List a.denote} {i : Nat} {x : a.denote},
    MetadataComponent.ShapeValid (.list a) xs → xs[i]? = some x → MetadataComponent.ShapeValid a x
  | [], _, _, _, h => by simp at h
  | y :: ys, 0, _, hsh, hi => by
      simp at hi; subst hi; exact hsh.1
  | _ :: ys, Nat.succ k, _, hsh, hi =>
      MetadataComponent.ShapeValid.list_get? (xs := ys) (i := k) hsh.2 hi

/-- For a list-typed `MetadataComponent.DomainValid`, indexing with `xs[i]? = some x` yields
    `MetadataComponent.DomainValid` for the element. -/
theorem MetadataComponent.DomainValid.list_get? {a : CoreTy} :
    ∀ {xs : List a.denote} {i : Nat} {x : a.denote},
    MetadataComponent.DomainValid (.list a) xs → xs[i]? = some x → MetadataComponent.DomainValid a x
  | [], _, _, _, h => by simp at h
  | y :: ys, 0, _, hdv, hi => by
      simp at hi; subst hi; exact hdv.1
  | _ :: ys, Nat.succ k, _, hdv, hi =>
      MetadataComponent.DomainValid.list_get? (xs := ys) (i := k) hdv.2 hi

/-- For a list-typed `MetadataComponent.SizeValid`, indexing with `xs[i]? = some x` yields
    `MetadataComponent.SizeValid` for the element. Used by `listGet`. -/
theorem MetadataComponent.SizeValid.list_get? {a : CoreTy} :
    ∀ {xs : List a.denote} {i : Nat} {x : a.denote},
    MetadataComponent.SizeValid (.list a) xs → xs[i]? = some x → MetadataComponent.SizeValid a x
  | [], _, _, _, h => by simp at h
  | y :: ys, 0, _, hsz, hi => by
      simp at hi; subst hi; exact hsz.1
  | _ :: ys, Nat.succ k, _, hsz, hi =>
      MetadataComponent.SizeValid.list_get? (xs := ys) (i := k) hsz.2 hi

/-- For a list-typed `MetadataComponent.FiniteValid`, indexing with `xs[i]? = some x` yields
    `MetadataComponent.FiniteValid` for the element. -/
theorem MetadataComponent.FiniteValid.list_get? {a : CoreTy} :
    ∀ {xs : List a.denote} {i : Nat} {x : a.denote},
    MetadataComponent.FiniteValid (.list a) xs → xs[i]? = some x → MetadataComponent.FiniteValid a x
  | [], _, _, _, h => by simp at h
  | y :: ys, 0, _, hf, hi => by
      simp at hi; subst hi; exact hf.1
  | _ :: ys, Nat.succ k, _, hf, hi =>
      MetadataComponent.FiniteValid.list_get? (xs := ys) (i := k) hf.2 hi

/-- For a list-typed `MetadataComponent.ProvenanceValid`, indexing with
    `xs[i]? = some x` yields `MetadataComponent.ProvenanceValid` for the
    element. -/
theorem MetadataComponent.ProvenanceValid.list_get? {a : CoreTy} :
    ∀ {xs : List a.denote} {i : Nat} {x : a.denote},
    MetadataComponent.ProvenanceValid (.list a) xs → xs[i]? = some x →
      MetadataComponent.ProvenanceValid a x
  | [], _, _, _, h => by simp at h
  | y :: ys, 0, _, hp, hi => by
      simp at hi; subst hi; exact hp.1
  | _ :: ys, Nat.succ k, _, hp, hi =>
      MetadataComponent.ProvenanceValid.list_get? (xs := ys) (i := k) hp.2 hi

/-- For `List.Forall₂ R xs ys` and `xs[i]? = some x`, there exists `y` with
    `ys[i]? = some y` and `R x y`. Used to extract the per-element relation
    from `ControlRel.list` / `BoundRel.list` / `PrivRel.list`. -/
theorem List.Forall₂.get?_rel {α β : Type _} {R : α → β → Prop} :
    ∀ {xs : List α} {ys : List β} {i : Nat} {x : α},
    List.Forall₂ R xs ys → xs[i]? = some x →
    ∃ y, ys[i]? = some y ∧ R x y
  | [], _, _, _, _, hi => by simp at hi
  | _ :: _, _, 0, _, h, hi => by
      simp at hi; subst hi
      cases h with
      | cons hxy _ => exact ⟨_, by simp, hxy⟩
  | _ :: xs, _ :: ys, Nat.succ k, x, h, hi => by
      cases h with
      | cons _ hxs =>
          obtain ⟨y, hy, hxy⟩ := List.Forall₂.get?_rel (xs := xs) (ys := ys) (i := k) hxs hi
          exact ⟨y, hy, hxy⟩

/-! # Env-level rule-soundness premises

This file collects the env-level premise structures used in rule
soundness obligations:

* `EnvMetadataValid env` — per-slot `MetadataValid` on every env entry. The
  primary single-run env predicate consumed by
  `RuleSoundness.metadata_sound`. Rule proofs that need only one
  component access it via `(envVal.metadata ref).shape` (or
  `.domain` / `.size` / `.finite` / `.provenance`) — there is no separate
  component projection theorem on `EnvMetadataValid`.
* `EnvControlInv env env'` — adjacency-free relational premise (both envs valid +
  `EnvControlRel`) consumed by `RuleSoundness.control_sound`.
  `RuleSoundness.counter_sound` is an unconditional single-run property and
  therefore takes no environment invariant.
* `EnvBoundRel env env'` — DB-free per-slot `BoundRel`. It is carried by
  `EnvMetricInv` together with `SourceAlignInv` for
  `RuleSoundness.bound_sound` and `RuleSoundness.align_sound`.

Source / alignment / patch / semantic-OAV premises live in
`PrivJail.Alignment.*` (Source, Factor, Cluster, Output, Patch, Semantics). -/


/-! ### Env premise structures

Two layers of single-run and two-run validity invariants:

- `EnvMetadataValid`: per-slot `MetadataValid` (bundling shape, domain, size,
  finiteness, and provenance — see `MetadataComponent.{ShapeValid, DomainValid,
  SizeValid, FiniteValid, ProvenanceValid}`).
  Consumed by `metadata_sound`.
- `EnvControlInv`: two-run, adjacency-free metadata/control relation
  plus single-run validity for both sides. Consumed by `control_sound`;
  counter monotonicity is proved independently by `counter_sound`. -/

/-- One-run env well-formedness: every env slot satisfies the bundled
    `MetadataValid` (shape, domain, size, finiteness, and provenance). Rule
    proofs that need one component use the `MetadataValid.shape`, `.domain`,
    `.size`, `.finite`, or `.provenance` projection. -/
structure EnvMetadataValid {Γ : List CoreTy} (env : Env Γ) : Prop where
  metadata : ∀ {ty : CoreTy} (ref : Ref Γ ty), MetadataValid ty (env.lookup ref)

/-- Shared two-run premise for `RuleSoundness.control_sound`: the environments
    are control-related and each side is independently metadata-valid.
    `RuleSoundness.counter_sound` is an unconditional single-run property. -/
structure EnvControlInv {Γ : List CoreTy} (env env' : Env Γ) : Prop where
  control : EnvControlRel env env'
  valid : EnvMetadataValid env
  valid' : EnvMetadataValid env'


-- Args-based projection helpers (`Args.lookupEnv_envMetadataValid`,
-- `Args.lookupEnv_envControlInv`, `Args.lookupEnv_metadataValid`) live
-- in `PrivJail/Args.lean`.


/-! ### Env premise projection helpers

Thin wrappers over the existing `.control` / `.valid` / `.valid'`
fields plus their `.lookup` calls, so rule proofs can name the per-
slot accessor directly. -/

namespace EnvControlInv

/-- Reflexive control invariant for a metadata-valid environment. -/
theorem refl {Γ : List CoreTy} (env : Env Γ) (hvalid : EnvMetadataValid env) :
    EnvControlInv env env where
  control := EnvControlRel.refl env
  valid := hvalid
  valid' := hvalid

end EnvControlInv


/-! ### DB-free env premises

`EnvBoundRel` and `SharedRecordSources` are the rule-author-facing
DB-free env-level relations. Their bodies talk only about already-produced
values (`BoundRel ty v v'`) and observed shared sources
(`BoundSharedSource`, defined below) — no `DB`, no `mDB`, no
`IsBounded`, no `hAdj`. -/

/-- DB-free env bound relation: `BoundRel ty` for every env slot.
    Single field; auxiliary one-run invariants (`shape`, `domain`, `size`,
    `finite`, `provenance`) stay in `EnvMetadataValid`. -/
structure EnvBoundRel {Γ : List CoreTy} (env env' : Env Γ) : Prop where
  bound : ∀ {ty : CoreTy} (ref : Ref Γ ty),
            BoundRel ty (env.lookup ref) (env'.lookup ref)

namespace EnvBoundRel

@[inline] def boundRel {Γ : List CoreTy} {env env' : Env Γ}
    (h : EnvBoundRel env env') {ty : CoreTy} (ref : Ref Γ ty) :
    BoundRel ty (env.lookup ref) (env'.lookup ref) :=
  h.bound ref

/-- Extend `EnvBoundRel` with a new head entry. -/
theorem cons {Γ : List CoreTy} {env env' : Env Γ}
    {ty₁ : CoreTy} {v₁ v₁' : CoreTy.denote ty₁}
    (hhead : BoundRel ty₁ v₁ v₁') (h : EnvBoundRel env env') :
    EnvBoundRel (.cons v₁ env) (.cons v₁' env') where
  bound {ty} ref := by
    cases ref with
    | here => exact hhead
    | there ref' => exact h.boundRel ref'

end EnvBoundRel


/-- `EnvMetadataValid` for the empty env. Vacuous because `Ref [] ty` has no
    inhabitants. Used as the base of `EnvMetadataValid.consMetadata` chains when
    constructing the singleton initial env from a DB input. -/
theorem EnvMetadataValid.nil : EnvMetadataValid (Env.nil : Env []) where
  metadata {_} ref := nomatch ref

/-- Extend `EnvMetadataValid` with a new head entry whose `MetadataValid` is
    already bundled. Primary `EnvMetadataValid` builder for new code; pair with
    `eval_metadataValid` for the recursive Program proofs. -/
theorem EnvMetadataValid.consMetadata {Γ : List CoreTy} {env : Env Γ}
    {ty₁ : CoreTy} {v₁ : CoreTy.denote ty₁}
    (hmd : MetadataValid ty₁ v₁) (h : EnvMetadataValid env) :
    EnvMetadataValid (.cons v₁ env) where
  metadata {ty} ref := by
    cases ref with
    | here => exact hmd
    | there r => exact h.metadata r

end PrivJail
