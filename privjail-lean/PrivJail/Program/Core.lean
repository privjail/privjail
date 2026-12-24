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

namespace PrivJail

/-! Closed, executable PrivJail programs.

The core language is reference-normal: structural operations consume
typed `Ref`s from the current environment, and `letBind` is the only
constructor that sequences subprograms. The optional
`PrivJail.Program.Builder` module provides a presentation layer for
compound operands without introducing a second AST or a core dependency.

`Ref` is a typed de Bruijn index. Names used for variables in prose and
nested surface expressions are presentation/building notation only;
they do not introduce another runtime language or evaluator.

The core is `db`-free: it is an env-input, term-output computation. Full
programs supply the database as the head of a singleton initial env via
`DBProgram`. -/

inductive Program : List CoreTy → CoreTy → Type 1 where
  | var {Γ : List CoreTy} {ty : CoreTy} : Ref Γ ty → Program Γ ty
  | letBind {Γ : List CoreTy} {ty₁ ty₂ : CoreTy} :
      Program Γ ty₁ → Program (ty₁ :: Γ) ty₂ → Program Γ ty₂
  | pair {Γ : List CoreTy} {ty₁ ty₂ : CoreTy} :
      Ref Γ ty₁ → Ref Γ ty₂ → Program Γ (.pair ty₁ ty₂)
  | fst {Γ : List CoreTy} {ty₁ ty₂ : CoreTy} :
      Ref Γ (.pair ty₁ ty₂) → Program Γ ty₁
  | snd {Γ : List CoreTy} {ty₁ ty₂ : CoreTy} :
      Ref Γ (.pair ty₁ ty₂) → Program Γ ty₂
  | listGet {Γ : List CoreTy} {a : CoreTy} :
      Ref Γ (.pub Nat) → Ref Γ (.list a) → Program Γ a
  /-- Public literal: embed a runtime-known `α` value as a `.pub α`
      program. DB-independent, counter-preserving. Used to feed
      constants into n-ary rules with `.pub α` arguments (e.g.,
      `gtConstInt64SeriesRule`, `clipInt64SeriesRule`). -/
  | pubLit {Γ : List CoreTy} {α : Type} :
      α → Program Γ (.pub α)
  /-- N-ary rule application. Takes a verified `Rule`; the runtime
      side (`r.impl`) is wired into evaluation, while soundness
      (`r.sound : Nonempty (RuleSoundness r.impl)`) is supplied
      automatically via `Program.sound`. Bare `RuleImpl` cannot be
      used here — the constructor signature enforces verification. -/
  | rule {Γ : List CoreTy} {inTys : List CoreTy} {outTy : CoreTy} :
      Rule inTys outTy → Args Γ inTys → Program Γ outTy
  /-- Metadata-stable branching. The condition is read from the env
      at a `.pub Bool` ref; `EnvControlRel.lookup` guarantees adjacent
      inputs see the same boolean, so both runs always take the same
      branch. No separate stability premise needed. -/
  | branch {Γ : List CoreTy} {ty : CoreTy} :
      (cond : Ref Γ (.pub Bool)) →
      Program Γ ty → Program Γ ty →
      Program Γ ty

-- Note: `DBProgram` (the public verified DB-backed program) is defined
-- at the end of this file.

namespace Program

def eval {Γ : List CoreTy} {ty : CoreTy}
    (env : Env Γ) (c : ℕ) :
    Program Γ ty → RuleResult (CoreTy.denote ty)
  | .var ref => (.ok (env.lookup ref), c)
  | .letBind p body =>
      let (v?, c') := p.eval env c
      match v? with
      | .error e => (.error e, c')
      | .ok v => body.eval (.cons v env) c'
  | .pair left right => (.ok (env.lookup left, env.lookup right), c)
  | .fst pairRef => (.ok (env.lookup pairRef).1, c)
  | .snd pairRef => (.ok (env.lookup pairRef).2, c)
  | .listGet indexRef listRef =>
      let j := env.lookup indexRef
      let xs := env.lookup listRef
      match xs[j]? with
      | some x => (.ok x, c)
      | none => (.error .indexError, c)
  | .pubLit v => (.ok v, c)
  | .rule r args =>
      r.impl (args.lookupEnv env) c
  | .branch cond thenP elseP =>
      if env.lookup cond then thenP.eval env c else elseP.eval env c

/-- Rename all free references in a program. The `letBind` body is
    transported under its fresh head with `Ref.Renaming.lift`. -/
def rename {Γ Δ : List CoreTy} {ty : CoreTy}
    (p : Program Γ ty) (ρ : Ref.Renaming Γ Δ) : Program Δ ty :=
  match p with
  | .var ref => .var (ref.rename ρ)
  | .letBind p body =>
      .letBind (p.rename ρ) (body.rename (Ref.Renaming.lift ρ _))
  | .pair left right => .pair (left.rename ρ) (right.rename ρ)
  | .fst pairRef => .fst (pairRef.rename ρ)
  | .snd pairRef => .snd (pairRef.rename ρ)
  | .listGet indexRef listRef =>
      .listGet (indexRef.rename ρ) (listRef.rename ρ)
  | .pubLit v => .pubLit v
  | .rule r args => .rule r (args.rename ρ)
  | .branch cond thenP elseP =>
      .branch (cond.rename ρ) (thenP.rename ρ) (elseP.rename ρ)

/-- Weaken a program under one fresh environment head. -/
@[reducible] def weaken {Γ : List CoreTy} {ty : CoreTy}
    (p : Program Γ ty) (headTy : CoreTy) : Program (headTy :: Γ) ty :=
  p.rename (Ref.Renaming.weaken headTy)

/-- Evaluate a DB-backed program core at a concrete DB instance.
    Builds the singleton initial env from `db.initValue D 0`. -/
def evalDB {db : DBSpec} {ty : CoreTy}
    (core : Program [db.initTy] ty) (D : db.Input) :
    RuleResult (CoreTy.denote ty) :=
  let (init, c) := db.initValue D 0
  core.eval (.cons init .nil) c

/-- Evaluate from a starting counter `c` rather than `0`. The Python
    runtime threads a global counter through successive program calls;
    `evalDBFrom` exposes that interface so we can state monotonicity of
    the counter across boundaries (e.g., `try/except`). -/
def evalDBFrom {db : DBSpec} {ty : CoreTy}
    (core : Program [db.initTy] ty) (D : db.Input) (c : ℕ) :
    RuleResult (CoreTy.denote ty) :=
  let (init, c') := db.initValue D c
  core.eval (.cons init .nil) c'

end Program

/-! ### Public API -/

namespace Program

/-- Run a DB-backed program core, discarding the internal counter.
    Returns a typed error result. -/
def runDB {db : DBSpec} {ty : CoreTy}
    (core : Program [db.initTy] ty) (D : db.Input) :
    Result PrivJailError (CoreTy.denote ty) :=
  (core.evalDB D).1

/-- Convenience: drop the error kind, returning `Option`. -/
def runDB? {db : DBSpec} {ty : CoreTy}
    (core : Program [db.initTy] ty) (D : db.Input) :
    Option (CoreTy.denote ty) :=
  (core.runDB D).toOption

end Program

/-- Bundle a `Program` as a `RuleImpl`. Pure runtime, computable. -/
@[reducible] def Program.toImpl {inTys : List CoreTy} {outTy : CoreTy}
    (p : Program inTys outTy) : RuleImpl inTys outTy :=
  fun env c => p.eval env c

/-! ### `DBProgram`: DB-backed verified public API

Wraps `Program` against a fixed `DBSpec` schema. This is the public
runtime boundary for full programs; `PrivJail.Program.Proof` derives the
DB-level guarantees without adding proof data to this structure.

`run` is computable: it projects the runtime program and evaluates it
through `Program.runDB`. -/
structure DBProgram (db : DBSpec) (ty : CoreTy) where
  program : Program [db.initTy] ty

namespace DBProgram

/-- Evaluate at a concrete DB instance. Returns a typed error result;
    the internal counter is dropped. Thin wrapper around
    `Program.runDB`. -/
@[reducible] def run {db : DBSpec} {ty : CoreTy}
    (p : DBProgram db ty) (D : db.Input) :
    Result PrivJailError (CoreTy.denote ty) :=
  p.program.runDB D


end DBProgram

end PrivJail
