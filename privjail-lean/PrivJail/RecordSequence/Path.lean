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

import PrivJail.RecordSequence.Core

namespace PrivJail

/-! ## Paths to record-bearing leaves -/

/-- A path through a possibly compound `CoreTy` to a leaf component. -/
inductive RecordPath : CoreTy → CoreTy → Type 1 where
  | self {ty : CoreTy} : RecordPath ty ty
  | fst {a b leafTy : CoreTy} (p : RecordPath a leafTy) :
      RecordPath (.pair a b) leafTy
  | snd {a b leafTy : CoreTy} (p : RecordPath b leafTy) :
      RecordPath (.pair a b) leafTy
  | listIdx {a leafTy : CoreTy} (i : ℕ) (p : RecordPath a leafTy) :
      RecordPath (.list a) leafTy

/-- A `CoreTy` with no record-capable leaf. Compound types recurse through
their children; leaf capability lookup is centralized in the registry. -/
@[reducible] def NonRecordTy : CoreTy → Prop
  | .pair a b => NonRecordTy a ∧ NonRecordTy b
  | .list a => NonRecordTy a
  | ty => (RecordCap.canonical? ty).isNone

/-- Every leaf reachable through a record path from a non-record type is
also non-record. -/
theorem nonRecord_of_path : ∀ {rootTy leafTy : CoreTy}, NonRecordTy rootTy →
    RecordPath rootTy leafTy → NonRecordTy leafTy
  | _, _, h, .self => h
  | .pair _ _, _, ⟨ha, _⟩, .fst p => nonRecord_of_path ha p
  | .pair _ _, _, ⟨_, hb⟩, .snd p => nonRecord_of_path hb p
  | .list a, _, h, .listIdx _ p =>
      nonRecord_of_path (rootTy := a) (show NonRecordTy a from h) p

/-- A non-record type cannot carry record capability evidence. -/
theorem NonRecordTy.noCap {ty : CoreTy} (h : NonRecordTy ty)
    (cap : RecordCap ty) : False := by
  cases cap <;> simp [NonRecordTy, RecordCap.canonical?] at h

def RecordPath.apply? : {rootTy leafTy : CoreTy} →
    RecordPath rootTy leafTy → CoreTy.denote rootTy →
      Option (CoreTy.denote leafTy)
  | _, _, .self, v => some v
  | _, _, .fst p, v => p.apply? v.1
  | _, _, .snd p, v => p.apply? v.2
  | _, _, .listIdx i p, (xs : List _) => xs[i]? >>= p.apply?

/-- A reference to a record-bearing leaf inside an environment slot. -/
structure RecordRef (Γ : List CoreTy) (leafTy : CoreTy) where
  rootTy : CoreTy
  ref : Ref Γ rootTy
  path : RecordPath rootTy leafTy

@[reducible] def RecordRef.ofRef {Γ : List CoreTy} {ty : CoreTy}
    (ref : Ref Γ ty) : RecordRef Γ ty :=
  { rootTy := ty, ref := ref, path := .self }

def RecordRef.lookup? {Γ : List CoreTy} {leafTy : CoreTy}
    (rref : RecordRef Γ leafTy) (env : Env Γ) : Option (CoreTy.denote leafTy) :=
  rref.path.apply? (env.lookup rref.ref)

@[simp] theorem RecordRef.lookup?_ofRef {Γ : List CoreTy} {ty : CoreTy}
    (ref : Ref Γ ty) (env : Env Γ) :
    (RecordRef.ofRef ref).lookup? env = some (env.lookup ref) := rfl

def RecordPath.appendFst : {rootTy : CoreTy} → {a b : CoreTy} →
    RecordPath rootTy (.pair a b) → RecordPath rootTy a
  | _, _, _, .self => .fst .self
  | _, _, _, .fst p => .fst (p.appendFst)
  | _, _, _, .snd p => .snd (p.appendFst)
  | _, _, _, .listIdx i p => .listIdx i (p.appendFst)

def RecordPath.appendSnd : {rootTy : CoreTy} → {a b : CoreTy} →
    RecordPath rootTy (.pair a b) → RecordPath rootTy b
  | _, _, _, .self => .snd .self
  | _, _, _, .fst p => .fst (p.appendSnd)
  | _, _, _, .snd p => .snd (p.appendSnd)
  | _, _, _, .listIdx i p => .listIdx i (p.appendSnd)

@[simp] theorem RecordPath.appendFst_apply? : {rootTy : CoreTy} →
    {a b : CoreTy} → (path : RecordPath rootTy (.pair a b)) →
    (v : CoreTy.denote rootTy) →
    path.appendFst.apply? v = (path.apply? v).map (·.1)
  | _, _, _, .self, _ => rfl
  | _, _, _, .fst p, v => p.appendFst_apply? v.1
  | _, _, _, .snd p, v => p.appendFst_apply? v.2
  | _, _, _, .listIdx i p, (xs : List _) => by
      show (xs[i]? >>= p.appendFst.apply?) = (xs[i]? >>= p.apply?).map (·.1)
      cases xs[i]? with
      | none => rfl
      | some v => exact p.appendFst_apply? v

@[simp] theorem RecordPath.appendSnd_apply? : {rootTy : CoreTy} →
    {a b : CoreTy} → (path : RecordPath rootTy (.pair a b)) →
    (v : CoreTy.denote rootTy) →
    path.appendSnd.apply? v = (path.apply? v).map (·.2)
  | _, _, _, .self, _ => rfl
  | _, _, _, .fst p, v => p.appendSnd_apply? v.1
  | _, _, _, .snd p, v => p.appendSnd_apply? v.2
  | _, _, _, .listIdx i p, (xs : List _) => by
      show (xs[i]? >>= p.appendSnd.apply?) = (xs[i]? >>= p.apply?).map (·.2)
      cases xs[i]? with
      | none => rfl
      | some v => exact p.appendSnd_apply? v

def RecordPath.appendListIdx (i : ℕ) :
    {rootTy : CoreTy} → {a : CoreTy} →
    RecordPath rootTy (.list a) → RecordPath rootTy a
  | _, _, .self => .listIdx i .self
  | _, _, .fst p => .fst (p.appendListIdx i)
  | _, _, .snd p => .snd (p.appendListIdx i)
  | _, _, .listIdx j p => .listIdx j (p.appendListIdx i)

@[simp] theorem RecordPath.appendListIdx_apply? (i : ℕ) :
    {rootTy : CoreTy} → {a : CoreTy} →
    (path : RecordPath rootTy (.list a)) → (v : CoreTy.denote rootTy) →
    (path.appendListIdx i).apply? v = path.apply? v >>= (·[i]?)
  | _, _, .self, _ => by
      show (RecordPath.listIdx i RecordPath.self).apply? _ = _
      simp [RecordPath.apply?]
  | _, _, .fst p, v => p.appendListIdx_apply? i v.1
  | _, _, .snd p, v => p.appendListIdx_apply? i v.2
  | _, _, .listIdx j p, (xs : List _) => by
      show (xs[j]? >>= (p.appendListIdx i).apply?) =
        xs[j]? >>= p.apply? >>= (·[i]?)
      cases xs[j]? with
      | none => rfl
      | some v => exact p.appendListIdx_apply? i v

@[reducible] def RecordRef.there {Γ : List CoreTy} {ty ty' : CoreTy}
    (rref : RecordRef Γ ty) : RecordRef (ty' :: Γ) ty :=
  { rootTy := rref.rootTy, ref := .there rref.ref, path := rref.path }

@[simp] theorem RecordRef.lookup?_there {Γ : List CoreTy} {ty ty' : CoreTy}
    (rref : RecordRef Γ ty) (v : CoreTy.denote ty') (env : Env Γ) :
    (rref.there (ty' := ty')).lookup? (.cons v env) = rref.lookup? env := rfl

@[reducible] def RecordRef.here {Γ : List CoreTy} {rootTy leafTy : CoreTy}
    (path : RecordPath rootTy leafTy) : RecordRef (rootTy :: Γ) leafTy :=
  { rootTy := rootTy, ref := .here, path := path }

@[simp] theorem RecordRef.lookup?_here {Γ : List CoreTy}
    {rootTy leafTy : CoreTy} (path : RecordPath rootTy leafTy)
    (v : CoreTy.denote rootTy) (env : Env Γ) :
    (RecordRef.here (Γ := Γ) path).lookup? (.cons v env) = path.apply? v := rfl

@[reducible] def RecordRef.viaArgs {Γ inTys : List CoreTy}
    {leafTy : CoreTy} (args : Args Γ inTys) (rref : RecordRef inTys leafTy) :
    RecordRef Γ leafTy :=
  { rootTy := rref.rootTy, ref := args.lookup rref.ref, path := rref.path }

@[simp] theorem RecordRef.lookup?_viaArgs {Γ inTys : List CoreTy}
    {leafTy : CoreTy} (args : Args Γ inTys) (rref : RecordRef inTys leafTy)
    (env : Env Γ) :
    (rref.viaArgs args).lookup? env = rref.lookup? (args.lookupEnv env) := by
  simp [RecordRef.viaArgs, RecordRef.lookup?, Args.lookupEnv_lookup]

end PrivJail
