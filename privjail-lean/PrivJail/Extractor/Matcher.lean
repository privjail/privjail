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

import Lean
import PrivJail.Extractor.Attributes
import PrivJail.Extractor.IR
import PrivJail.Extractor.Util

/-!
# Matcher pattern recovery and Python case rendering

This module owns the machinery that turns a Lean `Meta.MatcherApp`
into:

* a `NestedPat` tree per alt (recovered from the matcher's equation
  theorems), and
* a Python `case` pattern string (with an optional `if` guard for
  pure-enum class-tag scrutinees).

Pattern recovery is fail-closed. Constructor order and field arity are
never used to guess a missing equation pattern.

The helpers here depend only on `Lean.Meta`, the `@[python_ctor]`
attribute registry (`PrivJail.Extractor.Attributes.getPythonCtorSpec?`),
and the generic identifier helpers from `PrivJail.Extractor.Util`.
They have no knowledge of `pyExprIR`, the rule/program layer, or any
PrivJail-specific terms. Expression-position matcher lowering
(`lowerMatcherExprIR?` / `lowerMatcherExprIRMulti?`) still lives next
to `pyExprIR` in `Python.lean` because it recurses through expression
lowering.
-/

namespace PrivJail.Extractor.Matcher

open Lean Meta
open PrivJail
open PrivJail.Extractor.Util

/-- Lean match pattern tree captured from a matcher's equation
    theorem. Leaves are wildcards (free variables); nodes are
    constructor applications with one sub-pattern per explicit
    field. Used to emit conjunctive `isinstance` checks and drilled
    field accessors for nested patterns like `.int64 (.intRange d)`. -/
inductive NestedPat where
  | wild : NestedPat
  | ctor : Name → Array NestedPat → NestedPat
deriving Inhabited

/-- A recovered matcher pattern after representation metadata and proof
    erasure have been resolved. Constructor children are exactly the Python
    runtime fields, in metadata order; the selected representation is stored
    on the node so later rendering never has to guess field offsets or indexed
    constructor variants. Lists and products use `none` because they have
    dedicated sequence/tuple representations. -/
inductive RuntimePat where
  | wild : RuntimePat
  | ctor : Name → Option PythonCtorSpec → Array RuntimePat → RuntimePat
deriving Inhabited

partial def RuntimePat.toString : RuntimePat → String
  | .wild => "_"
  | .ctor cn _ subs =>
      let n := cn.toString
      if subs.isEmpty then n
      else n ++ "(" ++ String.intercalate ", " (subs.toList.map RuntimePat.toString) ++ ")"

/-- Build a `NestedPat` from a Lean expression: `.fvar _` becomes
    `wild`, `.const cn args` with `cn` a constructor becomes
    `ctor cn (subs)` where `subs` covers the trailing `numFields`
    args of the application (skipping implicit params). Returns
    `none` for shapes we can't decode. -/
partial def exprToNestedPat? (e : Expr) : MetaM (Option NestedPat) := do
  let e ← whnf e
  match e with
  | .fvar _ => return some NestedPat.wild
  | _ =>
    let (fn, args) := appFnArgs e
    match fn with
    | .const cn _ =>
        let env ← getEnv
        match env.find? cn with
        | some (.ctorInfo ci) =>
            let totalArgs := args.size
            if totalArgs < ci.numFields then return none
            let fieldsStart := totalArgs - ci.numFields
            let mut subs : Array NestedPat := #[]
            for i in [fieldsStart : totalArgs] do
              match ← exprToNestedPat? args[i]! with
              | some p => subs := subs.push p
              | none => return none
            return some (NestedPat.ctor cn subs)
        | _ => return none
    | .fvar _ => return some NestedPat.wild
    | _ => return none

/-- Parse an equation theorem's `Eq.lhs` to recover the discriminant's
    full nested pattern for the single-discriminant matcher case. -/
partial def extractAltNestedPat? (numParams : Nat) (ty : Expr) :
    MetaM (Option NestedPat) := do
  forallTelescopeReducing ty fun _ body => do
    let body ← whnf body
    match body with
    | .app (.app (.app (.const ``Eq _) _) lhs) _ =>
        let (_fn, args) := appFnArgs lhs
        if args.size < numParams + 2 then return none
        exprToNestedPat? args[numParams + 1]!
    | _ => return none

/-- Multi-discriminand sibling of the single-discr `NestedPat` extractor.
    One `NestedPat` per discriminand from a multi-discriminand matcher's
    equation theorem `Eq.lhs`. -/
partial def extractAltNestedPatsMulti?
    (numParams numDiscrs : Nat) (ty : Expr) :
    MetaM (Option (Array NestedPat)) := do
  forallTelescopeReducing ty fun _ body => do
    let body ← whnf body
    match body with
    | .app (.app (.app (.const ``Eq _) _) lhs) _ =>
        let (_fn, args) := appFnArgs lhs
        if args.size < numParams + numDiscrs + 1 then return none
        let mut out : Array NestedPat := #[]
        for i in [:numDiscrs] do
          let some p ← exprToNestedPat? args[numParams + i + 1]! | return none
          out := out.push p
        return some out
    | _ => return none

/-- Look up the kind index for a ctor's i-th explicit field by
    reading its type signature. For
    `ValueDomain.int64 : ValueDomainSpec .int64 → ValueDomain`, field
    0's type is `ValueDomainSpec .int64`, so its first-arg head Name
    is `.int64` — the right index for nested kind-aware ctor
    lookups inside the `.int64` branch. -/
partial def ctorFieldIndexHead?
    (env : Lean.Environment) (ctorName : Name) (fieldIdx : Nat) :
    Option Name := Id.run do
  match env.find? ctorName with
  | some (.ctorInfo ci) =>
      let mut t := ci.type
      let mut remaining := ci.numParams + fieldIdx
      while remaining > 0 do
        match t with
        | .forallE _ _ body _ => t := body
        | _ => return none
        remaining := remaining - 1
      match t with
      | .forallE _ ty _ _ =>
          let (_fn, args) := ty.withApp fun f a => (f, a)
          match args[0]? with
          | some a =>
              let (afn, _) := a.withApp fun f a => (f, a)
              match afn with
              | .const n _ => return some n
              | _ => return none
          | none => return none
      | _ => return none
  | _ => return none

/-- Validate every constructor representation reachable from a recovered
    matcher pattern. Lists and products use explicit sequence/tuple bridges;
    all other constructors require validated `python_ctor` metadata. -/
partial def NestedPat.toRuntimePat (indexHead? : Option Name)
    (pat : NestedPat) : MetaM RuntimePat := do
  match pat with
  | .wild => pure .wild
  | .ctor cn subs =>
      if cn == ``List.cons || cn == ``List.nil || cn == ``Prod.mk then
        let mut runtimeSubs : Array RuntimePat := #[]
        for sub in subs do
          runtimeSubs := runtimeSubs.push (← sub.toRuntimePat none)
        return .ctor cn none runtimeSubs
      else
        let env ← getEnv
        let some spec := getPythonCtorSpec? env cn indexHead? |
          throwError
            "matcher pattern constructor `{cn}` has no `python_ctor` metadata"
        let runtimeFieldIndices ← validatePythonCtorSpec cn spec
        let mut runtimeSubs : Array RuntimePat := #[]
        for h : i in [:runtimeFieldIndices.size] do
          let sourceIndex := runtimeFieldIndices[i]
          let some sub := subs[sourceIndex]? |
            throwError
              "matcher pattern constructor `{cn}` is missing recovered source \
               field {sourceIndex} required by Python runtime field `{spec.fields[i]!}`"
          runtimeSubs := runtimeSubs.push
            (← sub.toRuntimePat (ctorFieldIndexHead? env cn sourceIndex))
        return .ctor cn (some spec) runtimeSubs

partial def RuntimePat.flattenListPat? : RuntimePat →
    Option (Array RuntimePat × Option RuntimePat)
  | .ctor cn _ subs =>
      if cn == ``List.nil then
        some (#[], none)
      else if cn == ``List.cons then
        if h : subs.size = 2 then
          let head := subs[0]'(by omega)
          let tail := subs[1]'(by omega)
          match tail.flattenListPat? with
          | some (rest, t?) => some (#[head] ++ rest, t?)
          | none => some (#[head], some tail)
        else
          none
      else
        none
  | _ => none

/-- Walk a `RuntimePat` against a structured base expression. The result is
    one condition per constructor/list-shape test and one accessor per wild
    leaf, both in left-to-right order. List patterns use structured `len`,
    subscript, and slice nodes. A missing constructor representation fails
    closed.

    `indexHead?` is the kind index for kind-parametric constructors at the
    current nesting level. Descending through a constructor field derives the
    next index from that field's type. -/
partial def RuntimePat.walkIR
    (base : PrivJail.Extractor.IR.PyExpr) (pat : RuntimePat) :
    Option (Array PrivJail.Extractor.IR.PyExpr ×
            Array PrivJail.Extractor.IR.PyExpr) := do
  go base pat
where
  go (base : PrivJail.Extractor.IR.PyExpr) (pat : RuntimePat) :
      Option (Array PrivJail.Extractor.IR.PyExpr ×
              Array PrivJail.Extractor.IR.PyExpr) :=
    match pat with
    | .wild => some (#[], #[base])
    | .ctor cn spec? subs => Id.run do
        if cn == ``List.cons || cn == ``List.nil then
          let some (elements, tail?) := pat.flattenListPat? | return none
          let cmp := if tail?.isNone then "==" else ">="
          let mut conds : Array PrivJail.Extractor.IR.PyExpr :=
            #[.infix cmp (.call "len" #[base]) (.raw s!"{elements.size}")]
          let mut accessors : Array PrivJail.Extractor.IR.PyExpr := #[]
          for i in [:elements.size] do
            let elemBase : PrivJail.Extractor.IR.PyExpr :=
              .subscript base (.raw s!"{i}")
            let some (cs, accs) := go elemBase elements[i]! | return none
            conds := conds ++ cs
            accessors := accessors ++ accs
          if let some tailPat := tail? then
            let tailBase : PrivJail.Extractor.IR.PyExpr :=
              .subscript base (.raw s!"{elements.size}:")
            let some (cs, accs) := go tailBase tailPat | return none
            conds := conds ++ cs
            accessors := accessors ++ accs
          return some (conds, accessors)
        if cn == ``Prod.mk then
          if subs.size != 2 then return none
          let mut conds : Array PrivJail.Extractor.IR.PyExpr := #[]
          let mut accessors : Array PrivJail.Extractor.IR.PyExpr := #[]
          for i in [:2] do
            let child := PrivJail.Extractor.IR.PyExpr.subscript base (.raw s!"{i}")
            let some (cs, accs) := go child subs[i]! | return none
            conds := conds ++ cs
            accessors := accessors ++ accs
          return some (conds, accessors)
        let some spec := spec? | return none
        let cond :=
          if spec.representation == .classRef then
            PrivJail.Extractor.IR.PyExpr.infix "is" base (.var spec.className)
          else
            PrivJail.Extractor.IR.PyExpr.mkIsInstance base spec.className
        let mut conds : Array PrivJail.Extractor.IR.PyExpr := #[cond]
        let mut accessors : Array PrivJail.Extractor.IR.PyExpr := #[]
        if subs.size != spec.fields.size then return none
        for i in [:spec.fields.size] do
          let subBase := PrivJail.Extractor.IR.PyExpr.mkProj base spec.fields[i]!
          let some (cs, accs) := go subBase subs[i]! |
            return none
          conds := conds ++ cs
          accessors := accessors ++ accs
        return some (conds, accessors)

/-- Recover per-alt `NestedPat`s for a single-discriminand matcher by
    walking its equation theorems. Returns `none` if the matcher's
    equations can't be located, the eqn count doesn't match the alt
    count, or any alt's `Eq.lhs` doesn't decode to a `NestedPat`. -/
partial def matcherAltNestedPats?
    (m : Lean.Meta.MatcherApp) : MetaM (Option (Array NestedPat)) := do
  let eqns ←
    try Lean.Meta.Match.getEquationsFor m.matcherName
    catch _ => return none
  if eqns.eqnNames.size != m.alts.size then return none
  let mut pats : Array NestedPat := #[]
  for eqName in eqns.eqnNames do
    let info ← getConstInfo eqName
    let some p ← extractAltNestedPat? m.params.size info.type | return none
    pats := pats.push p
  return some pats

/-- Multi-discriminand sibling of `matcherAltNestedPats?`. Returns
    one `Array NestedPat` per alt (length = `m.discrs.size`) by
    walking each equation theorem's `Eq.lhs`. -/
partial def matcherAltNestedPatsMulti?
    (m : Lean.Meta.MatcherApp) : MetaM (Option (Array (Array NestedPat))) := do
  let eqns ←
    try Lean.Meta.Match.getEquationsFor m.matcherName
    catch _ => return none
  if eqns.eqnNames.size != m.alts.size then return none
  let mut pats : Array (Array NestedPat) := #[]
  for eqName in eqns.eqnNames do
    let info ← getConstInfo eqName
    let some p ← extractAltNestedPatsMulti? m.params.size m.discrs.size info.type | return none
    pats := pats.push p
  return some pats

/-- Internal: render `pat` to a Python case string starting at binder
    index `bIdx` and accumulating any required `case … if <guard>:`
    sub-conditions. Generated class-reference binders are threaded separately
    so siblings cannot reuse a fresh name. Returns
    `(pattern, nextBinder, guards, generatedBinders)` or `none` if a
    constructor is not registered.

    When `pat` has explicit `python_class_ref` metadata, the pattern is
    emitted as a fresh `_pe{N}` binder and a guard `"_pe{N} is
    <className>"` is appended to `guards`. Normal instance constructors,
    including zero-field constructors, keep the `Cls(sub₁, …)` form. -/
partial def nestedPatToPythonCaseAux
    (reserved binders : Array String) (pat : RuntimePat) (bIdx : Nat)
    (guards generated : Array String) :
    Option (String × Nat × Array String × Array String) :=
  match pat with
  | .wild =>
      if h : bIdx < binders.size then
        some (binders[bIdx]'h, bIdx + 1, guards, generated)
      else
        none
  | .ctor cn spec? subs => Id.run do
      -- Special-case Lean `List` patterns → Python sequence patterns.
      -- `[p₀, p₁, …]` for fixed-length closed lists, `[p₀, …, *rest]`
      -- for open-tail patterns. Python's `match` natively supports
      -- both. We do NOT register `List.cons` / `List.nil` as
      -- `@[python_ctor]` because Python lists are runtime sequences,
      -- not dataclasses — a fake ctor spec would be semantically wrong.
      if cn == ``List.cons || cn == ``List.nil then
        match pat.flattenListPat? with
        | none => return none
        | some (elements, tail?) =>
            let mut subStrs : Array String := #[]
            let mut curBIdx := bIdx
            let mut curGuards := guards
            let mut curGenerated := generated
            for elem in elements do
              -- List elements have no kind index (List itself is not
              -- kind-parametric in the sense of `ValueDomainSpec k`).
              match nestedPatToPythonCaseAux reserved binders elem
                      curBIdx curGuards curGenerated with
              | none => return none
              | some (s, b', g', generated') =>
                  subStrs := subStrs.push s
                  curBIdx := b'
                  curGuards := g'
                  curGenerated := generated'
            match tail? with
            | none =>
                let body := "[" ++ String.intercalate ", " subStrs.toList ++ "]"
                return some (body, curBIdx, curGuards, curGenerated)
            | some tailPat =>
                -- Render the tail pattern (typically a `wild` binder
                -- for the rest of the list) and prefix it with `*`.
                match nestedPatToPythonCaseAux reserved binders tailPat
                        curBIdx curGuards curGenerated with
                | none => return none
                | some (tailS, b', g', generated') =>
                    let body :=
                      "[" ++ String.intercalate ", "
                              (subStrs.toList ++ [s!"*{tailS}"]) ++ "]"
                    return some (body, b', g', generated')
      -- Special-case Lean `Prod.mk` → Python tuple pattern `(p₁, p₂)`.
      -- `Prod` has no `@[python_ctor]` spec (pairs are bare tuples in
      -- the value/expr layer too — see `pyExprIR`'s `Prod.mk` arm), so
      -- without this special-case tuple patterns would be unsupported when a
      -- `some (D, M)` pattern appears inside a multi-discriminant match.
      if cn == ``Prod.mk then
        if subs.size != 2 then return none
        let pA := subs[0]!
        let pB := subs[1]!
        match nestedPatToPythonCaseAux reserved binders pA bIdx guards generated with
        | none => return none
        | some (sA, bA, gA, generatedA) =>
            match nestedPatToPythonCaseAux reserved binders pB bA gA generatedA with
            | none => return none
            | some (sB, bB, gB, generatedB) =>
                return some (s!"({sA}, {sB})", bB, gB, generatedB)
      match spec? with
      | none => return none
      | some spec =>
          let nExplicit := spec.fields.size
          if subs.size != nExplicit then return none
          if spec.representation == .classRef then
            if nExplicit != 0 then return none
            let binder := freshName (reserved ++ binders ++ generated)
              s!"_pe{guards.size}"
            return some (binder, bIdx,
              guards.push s!"{binder} is {spec.className}", generated.push binder)
          let mut subStrs : Array String := #[]
          let mut curBIdx := bIdx
          let mut curGuards := guards
          let mut curGenerated := generated
          for i in [:nExplicit] do
            let sub := subs[i]!
            match nestedPatToPythonCaseAux reserved binders sub curBIdx
                curGuards curGenerated with
            | none => return none
            | some (s, b', g', generated') =>
                subStrs := subStrs.push s
                curBIdx := b'
                curGuards := g'
                curGenerated := generated'
          let body :=
            if subStrs.isEmpty then s!"{spec.className}()"
            else s!"{spec.className}(" ++
              String.intercalate ", " subStrs.toList ++ ")"
          return some (body, curBIdx, curGuards, curGenerated)

/-- Join an accumulated guard list into a single Python expression. -/
def guardsToOptString (guards : Array String) : Option String :=
  if guards.isEmpty then none
  else some (String.intercalate " and " guards.toList)

/-- Render a single-discriminant `NestedPat` as a Python `case` pattern with
    an optional guard. Wild leaves consume binders left-to-right. Generated
    class-reference binders avoid `reserved` names. Returns `none` when the
    recovered pattern lacks required constructor metadata. -/
partial def nestedPatToPythonCase?
    (reserved binders : Array String) (pat : RuntimePat) :
    Option (String × Option String) := do
  let (s, nextBinder, guards, _) ←
    nestedPatToPythonCaseAux reserved binders pat 0 #[] #[]
  if nextBinder != binders.size then none
  return (s, guardsToOptString guards)

/-- Render an array of per-discriminand `NestedPat`s as a Python tuple
    `case (p1, p2, …)[ if <guard>]:`. Binders and guards are threaded
    left-to-right across successive discriminand patterns. Returns
    `none` if any ctor isn't registered. -/
partial def nestedPatsToPythonCaseMulti?
    (reserved binders : Array String) (pats : Array RuntimePat) :
    Option (String × Option String) := Id.run do
  let mut bIdx : Nat := 0
  let mut subStrs : Array String := #[]
  let mut allGuards : Array String := #[]
  let mut generated : Array String := #[]
  for j in [:pats.size] do
    let pat := pats[j]!
    match nestedPatToPythonCaseAux reserved binders pat bIdx allGuards generated with
    | none => return none
    | some (s, b', g', generated') =>
        subStrs := subStrs.push s
        bIdx := b'
        allGuards := g'
        generated := generated'
  if bIdx != binders.size then return none
  let body := "(" ++ String.intercalate ", " subStrs.toList ++ ")"
  return some (body, guardsToOptString allGuards)

end PrivJail.Extractor.Matcher
