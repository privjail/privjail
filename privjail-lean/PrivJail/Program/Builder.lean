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

import PrivJail.Program.Core
import Lean.Parser.Do

namespace PrivJail
namespace Program

/-! ### Presentation builders

Builders accept compound operands and make their evaluation order
explicit with `letBind`. They elaborate to the reference-normal core,
so evaluation, soundness, and extraction only handle one program AST.
The dependency is one-way: this module imports `PrivJail.Program.Core`,
while the core module does not import the builders. -/

namespace Builder

/-- Typed heterogeneous program operands for an n-ary rule call. -/
inductive ProgramArgs (Γ : List CoreTy) : List CoreTy → Type 1 where
  | nil : ProgramArgs Γ []
  | cons {ty : CoreTy} {tys : List CoreTy} :
      Program Γ ty → ProgramArgs Γ tys → ProgramArgs Γ (ty :: tys)

namespace ProgramArgs

/-- Rename all operands into a new outer environment. -/
def rename {Γ Δ tys : List CoreTy} (args : ProgramArgs Γ tys)
    (ρ : Ref.Renaming Γ Δ) : ProgramArgs Δ tys :=
  match args with
  | .nil => .nil
  | .cons p rest => .cons (p.rename ρ) (rest.rename ρ)

/-- Canonical refs for operands successively bound in list order. -/
def boundRefs (Γ : List CoreTy) :
    (tys : List CoreTy) → Args (Ref.Renaming.extendContext Γ tys) tys
  | [] => .nil
  | headTy :: rest =>
      .cons
        (Ref.Renaming.weakenMany (Γ := headTy :: Γ) rest
          (Ref.here : Ref (headTy :: Γ) headTy))
        (boundRefs (headTy :: Γ) rest)

/-- Evaluate operands left-to-right and bind them around a core body. -/
def bind {Γ : List CoreTy} {outTy : CoreTy} :
    {tys : List CoreTy} → ProgramArgs Γ tys →
      Program (Ref.Renaming.extendContext Γ tys) outTy → Program Γ outTy
  | [], .nil, body => body
  | _ :: _, .cons head rest, body =>
      .letBind head (bind (rest.rename (Ref.Renaming.weaken _)) body)

end ProgramArgs

/-- Bind one computed value. The continuation receives its fresh head
    reference and a typed renaming for every reference in the outer
    context, avoiding hand-written de Bruijn shifts without changing the
    resulting core `letBind`. -/
@[reducible] def bind {Γ : List CoreTy} {boundTy outTy : CoreTy}
    (value : Program Γ boundTy)
    (body : Ref (boundTy :: Γ) boundTy →
      Ref.Renaming Γ (boundTy :: Γ) → Program (boundTy :: Γ) outTy) :
    Program Γ outTy :=
  .letBind value (body .here (Ref.Renaming.weaken boundTy))

/-- Call a verified rule with direct references, then bind only its result.
    This is the composition form for mixed pipelines where rule operands
    are already in scope: unlike `call`, it introduces no operand copies. -/
@[reducible] def bindRule {Γ inTys : List CoreTy} {boundTy outTy : CoreTy}
    (rule : Rule inTys boundTy) (args : Args Γ inTys)
    (body : Ref (boundTy :: Γ) boundTy →
      Ref.Renaming Γ (boundTy :: Γ) → Program (boundTy :: Γ) outTy) :
    Program Γ outTy :=
  bind (.rule rule args) body

/-! ### Program composition syntax

`program% (name := arg n, ...) do` gives each statically positioned outer
argument a stable source name while nested binds extend that environment.
Advanced uses may bind a name to an explicit `Ref` term instead. Rule calls and
ordinary program operands use the same `let name ← ...` form; each bind expands
directly to `bindRule` or `bind`. The macro inserts the typed renaming
applications needed to transport every active ref into the continuation's
context.

The block accepts only these statements:

* `let name ← call rule with [ref, ...]`
* `let name ← pub value`
* `let name ← listGet listRef indexRef`
* `let name ← pair leftRef rightRef`, `fst pairRef`, or `snd pairRef`
* `let name ← program`
* one final `return ref`, `return program`, `return call rule with [ref, ...]`,
  or a structural `return pair` / `fst` / `snd`

Use sites opt in with `open scoped Program.Builder.ProgramDo`, so the
specialized statements do not extend ordinary `do` blocks globally. Initial
ref names and bound names share one namespace; shadowing is rejected.
Bracketed rule operands elaborate directly to typed heterogeneous `Args`;
the DSL intentionally has no untyped list or raw-`Args` escape syntax.
`arg n` accepts only a Nat literal and expands statically to `n` applications
of `.there` around `.here`; ordinary elaboration checks its type and range.

There is no builder AST or evaluator behind this syntax. -/

namespace ProgramDo

declare_syntax_cat programRefDecl
scoped syntax (name := programRefTermDecl) ident " := " term : programRefDecl
scoped syntax (name := programRefArgDecl) (priority := high)
  ident " := " "arg " num : programRefDecl

declare_syntax_cat programRefArgs
scoped syntax "[" term,* "]" : programRefArgs

scoped syntax (name := programRuleCall)
  "call " term " with " programRefArgs : term
scoped syntax (name := programDo)
  "program% " "(" programRefDecl,* ")" " do " doSeq : term

open scoped ProgramDo

open Lean Macro in
private def expandProgramRefArgs
    (args : TSyntax `programRefArgs) : MacroM (TSyntax `term) := do
  match args with
  | `(programRefArgs| [$refs:term,*]) =>
      let mut result : TSyntax `term ← `(.nil)
      for ref in refs.getElems.toList.reverse do
        result ← `(.cons $ref $result)
      return result
  | _ => Macro.throwUnsupported

open Lean Macro in
private partial def expandProgramDo
    (active : Array (TSyntax `ident))
    (items : List (TSyntax `doElem)) : MacroM (TSyntax `term) := do
  let liftActive (rename : TSyntax `ident) (body : TSyntax `term) := do
    let mut body := body
    for ref in active.toList.reverse do
      body ← `(let $ref := $rename $ref; $body)
    return body
  match items with
  | [] =>
      Macro.throwError
        "program% block must end with `return program`, `return call rule with [...]`, or a structural return"
  | item :: rest =>
      let expandBind (name : TSyntax `ident) (value : TSyntax `term) := do
        if active.any fun prior => prior.getId == name.getId then
          Macro.throwErrorAt name s!"program% name '{name.getId}' is already in scope"
        let body ← expandProgramDo (active.push name) rest
        let rename ← withFreshMacroScope do `(ident| __programRename)
        let body ← liftActive rename body
        `(Program.Builder.bind $value fun $name $rename => $body)
      match item with
      | `(doElem| let $name:ident ← call $rule:term with $refs:programRefArgs) =>
          if active.any fun prior => prior.getId == name.getId then
            Macro.throwErrorAt name s!"program% name '{name.getId}' is already in scope"
          let args ← expandProgramRefArgs refs
          let body ← expandProgramDo (active.push name) rest
          let rename ← withFreshMacroScope do `(ident| __programRename)
          let body ← liftActive rename body
          `(Program.Builder.bindRule $rule $args fun $name $rename => $body)
      | `(doElem| let $name:ident ← pub $value:term) =>
          expandBind name (← `(.pubLit $value))
      | `(doElem| let $name:ident ← listGet $list:term $index:term) =>
          expandBind name (← `(.listGet $index $list))
      | `(doElem| let $name:ident ← pair $left:term $right:term) =>
          expandBind name (← `(.pair $left $right))
      | `(doElem| let $name:ident ← fst $pair:term) =>
          expandBind name (← `(.fst $pair))
      | `(doElem| let $name:ident ← snd $pair:term) =>
          expandBind name (← `(.snd $pair))
      | `(doElem| let $name:ident ← $value:term) =>
          expandBind name value
      | `(doElem| return call $rule:term with $refs:programRefArgs) =>
          if rest.isEmpty then
            let args ← expandProgramRefArgs refs
            `(.rule $rule $args)
          else
            Macro.throwErrorAt item
              "`return call` must be the final statement in a program% block"
      | `(doElem| return pair $left:term $right:term) =>
          if rest.isEmpty then
            `(.pair $left $right)
          else
            Macro.throwErrorAt item "`return pair` must be the final statement"
      | `(doElem| return fst $pair:term) =>
          if rest.isEmpty then
            `(.fst $pair)
          else
            Macro.throwErrorAt item "`return fst` must be the final statement"
      | `(doElem| return snd $pair:term) =>
          if rest.isEmpty then
            `(.snd $pair)
          else
            Macro.throwErrorAt item "`return snd` must be the final statement"
      | `(doElem| return $name:ident) =>
          if !rest.isEmpty then
            Macro.throwErrorAt item "`return` must be the final statement in a program% block"
          if active.any fun ref =>
              ref.getId.eraseMacroScopes == name.getId.eraseMacroScopes then
            `(.var $name)
          else
            return name
      | `(doElem| return $result:term) =>
          if rest.isEmpty then
            return result
          else
            Macro.throwErrorAt item "`return` must be the final statement in a program% block"
      | _ =>
          Macro.throwErrorAt item
            "unsupported program% statement; expected `let name ← ...` or final `return`"

open Lean Macro in
scoped macro_rules (kind := programDo)
  | `(program% ($refs:programRefDecl,*) do $body:doSeq) => do
      let mut active := #[]
      let mut declarations : Array (TSyntax `ident × TSyntax `term) := #[]
      for ref in refs.getElems do
        match ref with
        | `(programRefDecl| $name:ident := arg $index:num) =>
            if active.any fun prior => prior.getId == name.getId then
              Macro.throwErrorAt name s!"program% name '{name.getId}' is already in scope"
            let some depth := index.raw.isNatLit? | Macro.throwUnsupported
            let mut value : TSyntax `term ← `(.here)
            for _ in List.range depth do
              value ← `(.there $value)
            active := active.push name
            declarations := declarations.push (name, value)
        | `(programRefDecl| $name:ident := $value:term) =>
            if active.any fun prior => prior.getId == name.getId then
              Macro.throwErrorAt name s!"program% name '{name.getId}' is already in scope"
            active := active.push name
            declarations := declarations.push (name, value)
        | _ => Macro.throwUnsupported
      let items := (Lean.Parser.Term.getDoElems body).toList
      let mut result ← expandProgramDo active items
      for (name, value) in declarations.toList.reverse do
        result ← `(let $name := $value; $result)
      return result

end ProgramDo

section ProgramDoExamples

open scoped ProgramDo

/-- Opening the DSL scope does not reinterpret ordinary applications outside
    a `program%` block. -/
example {α β γ : Type} (pub fst snd : α → β)
    (listGet pair : α → α → γ) (x y : α) :
    (pub x, fst x, snd x, listGet x y, pair x y) =
      (pub x, fst x, snd x, listGet x y, pair x y) :=
  rfl

/-- The surface syntax is definitionally the same left-to-right core
    `letBind` sequence, including lifting an initial outer reference. -/
example {Γ : List CoreTy} {a b c : CoreTy}
    (first : Rule [a] b) (second : Rule [b] c) (input : Ref Γ a)
    (env : Env Γ) (counter : Nat) :
    (program% (input := input) do
        let middle ← call first with [input]
        let output ← call second with [middle]
        return .pair output input : Program Γ (.pair c a)).eval env counter =
      (.letBind
          (.rule first (.cons input .nil))
          (.letBind
            (.rule second (.cons .here .nil))
            (.pair .here (.there (.there input)))) :
        Program Γ (.pair c a)).eval env counter :=
  rfl

/-- Positional declarations are ordinary `Ref` constructors. This checks
    positions zero through two against a heterogeneous context, leaving both
    the selected type and context range to normal Lean elaboration. -/
example {a b c d : CoreTy} (combine : Rule [a, b, c] d) :
    (program% (first := arg 0, second := arg 1, third := arg 2) do
        return call combine with [first, second, third] :
      Program [a, b, c] d) =
      .rule combine (.cons .here
        (.cons (.there .here) (.cons (.there (.there .here)) .nil))) :=
  rfl

/-- Multiple source names may intentionally refer to the same argument. -/
example {a b : CoreTy} (combine : Rule [a, a] b) :
    (program% (left := arg 0, right := arg 0) do
        return call combine with [left, right] : Program [a] b) =
      .rule combine (.cons .here (.cons .here .nil)) :=
  rfl

/-- Empty bracketed operands lower to `Args.nil`. -/
example {Γ : List CoreTy} {a b : CoreTy}
    (source : Rule [] a) (finish : Rule [a] b) :
    (program% () do
        let value ← call source with []
        return call finish with [value] : Program Γ b) =
      .letBind (.rule source .nil) (.rule finish (.cons .here .nil)) :=
  rfl

/-- Bracketed operands preserve heterogeneous order, and user names cannot
    capture the macro's hygienic renaming parameter. -/
example {Γ : List CoreTy} {a b c d : CoreTy}
    (combine : Rule [a, b] c) (finish : Rule [c, a] d)
    (left : Ref Γ a) (right : Ref Γ b) :
    (program% (left := left, right := right) do
        let __programRename ← call combine with [left, right]
        return call finish with [__programRename, left] : Program Γ d) =
      .letBind
        (.rule combine (.cons left (.cons right .nil)))
        (.rule finish (.cons .here (.cons (.there left) .nil))) :=
  rfl

/-- A standard do-style bind with an ordinary program RHS still lowers through
    `Builder.bind`, independently of the specialized forms. -/
example {Γ : List CoreTy} {a : CoreTy} (value : Ref Γ a) :
    (program% (value := value) do
        let rebound ← .var value
        return rebound : Program Γ a) =
      .letBind (.var value) (.var .here) :=
  rfl

/-- Public literals and reference-only list lookup lower to core operands. -/
example {Γ : List CoreTy} :
    (program% () do
        let value ← pub (4 : Nat)
        return .var value : Program Γ (.pub Nat)) =
      .letBind (.pubLit 4) (.var .here) :=
  rfl

example {a : CoreTy} :
    (program% (values := arg 0, index := arg 1) do
        let value ← listGet values index
        return .var value : Program [.list a, .pub Nat] a) =
      .letBind (.listGet (.there .here) .here) (.var .here) :=
  rfl

/-- Pair construction supports both a bound intermediate and a direct return. -/
example {a b : CoreTy} :
    (program% (left := arg 0, right := arg 1) do
        let result ← pair left right
        return .var result : Program [a, b] (.pair a b)) =
      .letBind (.pair .here (.there .here)) (.var .here) :=
  rfl

example {a b : CoreTy} :
    (program% (left := arg 0, right := arg 1) do
        return pair left right : Program [a, b] (.pair a b)) =
      .pair .here (.there .here) :=
  rfl

/-- The projection shorthands lower directly to reference-normal core
    projection programs before the ordinary bind expansion. -/
example {Γ : List CoreTy} {a b : CoreTy} (pair : Ref Γ (.pair a b)) :
    (program% (pair := pair) do
        let first ← fst pair
        return .var first : Program Γ a) =
      .letBind (.fst pair) (.var .here) :=
  rfl

example {a b : CoreTy} :
    (program% (value := arg 0) do
        return fst value : Program [.pair a b] a) =
      .fst .here :=
  rfl

example {a b : CoreTy} :
    (program% (value := arg 0) do
        return snd value : Program [.pair a b] b) =
      .snd .here :=
  rfl

example {Γ : List CoreTy} {a b : CoreTy} (pair : Ref Γ (.pair a b)) :
    (program% (pair := pair) do
        let second ← snd pair
        return .var second : Program Γ b) =
      .letBind (.snd pair) (.var .here) :=
  rfl

end ProgramDoExamples

/-- Evaluate both operands left-to-right, then pair their bound refs. -/
def pair {Γ : List CoreTy} {leftTy rightTy : CoreTy}
    (left : Program Γ leftTy) (right : Program Γ rightTy) :
    Program Γ (.pair leftTy rightTy) :=
  .letBind left <|
    .letBind (right.weaken leftTy) <|
      .pair (.there .here) .here

/-- Evaluate a pair operand, then project its first component. -/
def fst {Γ : List CoreTy} {leftTy rightTy : CoreTy}
    (pairProgram : Program Γ (.pair leftTy rightTy)) : Program Γ leftTy :=
  .letBind pairProgram (.fst .here)

/-- Evaluate a pair operand, then project its second component. -/
def snd {Γ : List CoreTy} {leftTy rightTy : CoreTy}
    (pairProgram : Program Γ (.pair leftTy rightTy)) : Program Γ rightTy :=
  .letBind pairProgram (.snd .here)

/-- Evaluate the list first and the public index second, then perform
    the reference-local lookup. Errors short-circuit at each `letBind`. -/
def listGet {Γ : List CoreTy} {a : CoreTy}
    (listProgram : Program Γ (.list a))
    (indexProgram : Program Γ (.pub Nat)) : Program Γ a :=
  .letBind listProgram <|
    .letBind (indexProgram.weaken (.list a)) <|
      .listGet .here (.there .here)

/-- Fixed-index surface form. The literal is still bound as a public
    value before entering the reference-only core lookup. -/
def listGetNat {Γ : List CoreTy} {a : CoreTy}
    (index : Nat) (listProgram : Program Γ (.list a)) : Program Γ a :=
  listGet listProgram (.pubLit index)

/-- Evaluate the condition once, then run only the selected branch. -/
def branch {Γ : List CoreTy} {ty : CoreTy}
    (cond : Program Γ (.pub Bool))
    (thenP elseP : Program Γ ty) : Program Γ ty :=
  .letBind cond <|
    .branch .here (thenP.weaken (.pub Bool)) (elseP.weaken (.pub Bool))

/-- Evaluate rule operands left-to-right, then call the verified rule
    with canonical refs to the bound values. -/
def call {Γ inTys : List CoreTy} {outTy : CoreTy}
    (r : Rule inTys outTy) (operands : ProgramArgs Γ inTys) :
    Program Γ outTy :=
  operands.bind (.rule r (ProgramArgs.boundRefs Γ inTys))

end Builder
end Program
end PrivJail
