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
import PrivJail.Extractor.Matcher
import PrivJail.Extractor.Util

/-!
  Generic Lean → Python lowering core.

  This file is `Rule` / `Program` agnostic: it knows about `Lean.Expr`,
  Lean's matcher / equation machinery, and the `@[python_*]` attribute
  surface, but it does NOT depend on `PrivJail.RuleInterface` or
  `PrivJail.Program`. The Rule-specific renderers (`renderRule`,
  `pyProgramStmt`, `renderRuleTerm`, `renderMethodInsertion`,
  `renderFunctionInsertion`, the `#print_python_rule` elab) live in
  `PrivJail/Extractor/ProgramPython.lean` so that file split makes the
  Rule / Program boundary explicit.

  Strategy: a direct, structural translation of Lean expressions.

  * Lambda binders are collected, named, and threaded through nested
    rendering passes via `withCollectedLambdas`.
  * `Result.ok v` → `(ok(v), c)`; `Result.error e` → `(error(e), c)`.
  * `match d with | C₁ x => … | C₂ y => …` → Python `match d:`
    (3.10+) at statement context, or a structured `match`-as-IIFE at
    expression context (with statement lift when possible via
    `pyStmtValueAssign`).
  * `if h : cond then a else b` (dite) → `if cond: a else: b`.
  * `let x := e₁; e₂` → `x = e₁; e₂`.
  * `f a₁ … aₙ` where `f` has `@[python_prim*]` → `name(a₁, …, aₙ)`.
  * `@[python_unfold]` defs are delta-unfolded once and re-entered.
  * Constructor applications use explicit `@[python_ctor]` /
    `@[python_class_ref]` metadata to distinguish instances from class-object
    markers (with `Bool.true` / `Bool.false` directly lowered to Python
    `True` / `False`).
  * Field projections `v.field` use the `@[python_fields]`-declared
    name table.

  Statement-level lowering (`pyStmtResult` / `pyStmtPair` /
  `pyStmtValueAssign`) emits the common `PrivJail.Extractor.IR.PyStmt`,
  rendered to Python source by `IR.Print.stmt`. Unsupported Lean
  constructs hard-error at lowering time rather than degrading to
  pretty-printed Lean fragments.
-/

open Lean Meta Elab Command Term

namespace PrivJail.Extractor.Python

open PrivJail.Extractor.Util
open PrivJail.Extractor.Matcher

/-! ### Small helpers

Generic `Lean.Expr` / `Name` / `String` utilities (`isConst`,
`appFnArgs`, `sanitizePyId`, `stripNamespace`, `substituteInline`,
`explicitConstArgs`, `asciifyForPyId`, `renderBinderName`, `freshName`,
`escapeForFString`) live in `PrivJail.Extractor.Util` and are reused
verbatim via `open` above. -/

private def withPythonEvalContext
    (env : Environment) (declName : Name)
    (ir : PrivJail.Extractor.IR.PyExpr) :
    PrivJail.Extractor.IR.PyExpr :=
  match getPythonEvalContext? env declName with
  | none => ir
  | some ctx =>
      .call "_pj_eval_context" #[
        .raw ctx,
        .lambdaE #[] ir
      ]

/-- Count how many `Ref.there` wrappers a reference expression has.
    `.here` → 0, `.there .here` → 1, etc. -/
partial def refDepth (e : Expr) : MetaM Nat := do
  let e ← whnf e
  let (fn, args) := appFnArgs e
  if isConst fn `PrivJail.Ref.here then
    return 0
  else if isConst fn `PrivJail.Ref.there then
    return (← refDepth args.back!) + 1
  else
    throwError "pyExpr.refDepth: unsupported Ref expression `{e}`; \
                only `PrivJail.Ref.here` / `PrivJail.Ref.there` chains are recognised"

/-! ### Lambda binder collection

Field metadata for `@[python_fields]`-annotated structs lives in
`PrivJail.Extractor.Attributes`. This file consumes its validated view.

Binder-name rendering helpers (`asciifyForPyId`, `renderBinderName`,
`freshName`) live in `PrivJail.Extractor.Util`. -/

partial def collectLambdas.go (e : Expr) (names : Array String)
    (vars : Std.HashMap FVarId String) :
    MetaM (Array String × Expr × Std.HashMap FVarId String) := do
  match e with
  | .lam n ty body _ =>
      withLocalDecl n .default ty fun x => do
        let name := freshBinderName vars names n
        collectLambdas.go (body.instantiate1 x) (names.push name)
          (vars.insert x.fvarId! name)
  | _ => pure (names, e, vars)

def collectLambdas (e : Expr) : MetaM (Array String × Expr × Std.HashMap FVarId String) :=
  collectLambdas.go e #[] {}

/-! `withCollectedLambdas` (the CPS-style multi-binder lambda
    collector) lives in `PrivJail.Extractor.Util`. It is `open`-ed at
    the top of this file via the namespace import; callers reference it
    by its bare name. -/

/-! ### Expression printer

Auto-unfold uses `isPythonUnfold` from `PrivJail.Extractor.Attributes`
directly — both the `@[python_unfold]` attribute and the
`register_python_unfold` command for stdlib decls flow through that
single registry, so there is no longer a need for a wrapper in this
file. -/

/-! `NestedPat` and per-equation pattern recovery now live in
    `PrivJail.Extractor.Matcher` and are reused via the `open` above. -/

/-- Resolve and validate an attribute-owned Python exception contract. -/
private def pythonExcClassOf? (env : Environment) (ctorName : Name) : MetaM (Option String) := do
  if (getPythonExceptionClass? env ctorName).isNone then return none
  return some (← validatePythonException ctorName)

mutual


/- ### `pyExprIR`: structured Python expression IR

This function lowers supported Lean expressions to `IR.PyExpr`, which the
pretty-printer renders to Python source. Unsupported syntax is a hard error;
`.raw` is limited to audited leaves such as literals, slices, and validated
`@[python_prim_inline]` templates.

PrivJail-specific `pyExpr` special cases such as `ValueKind.payload`,
`ValueKind.domainSpec`, `to*List`, the categorical projection helpers,
and `intMaxAbs?` should live as definition-side metadata
(`@[python_unfold]`, `@[python_passthrough]`, `@[python_ctor]`,
`@[python_fields]`) plus generic syntax lowering. The extractor should
not carry project-specific hooks for them. -/

/-- Value-position `match` lowering.
    Emits an `((arm if isinstance(scrut, Ctor) else ...))` ternary
    chain wrapped in a single-arg lambda so `scrut` evaluates once.

    Conservative: returns `none` (caller falls through to the dispatch
    chain) unless every constructor of the discriminant's inductive
    has a `@[python_ctor]` spec. This means the lowering only fires
    when the Lean author has explicitly opted the inductive into
    value-position match Python rendering; un-tagged inductives keep
    flowing through `pyStmtResult` at the statement boundary.

    Multi-discriminant matches (`match d1, d2 with | …`) dispatch to
    the sibling `lowerMatcherExprIRMulti?` below.  -/
private partial def bindMatcherArm
    (body : PrivJail.Extractor.IR.PyExpr) (binders : Array String)
    (args : Array PrivJail.Extractor.IR.PyExpr) :
    Option PrivJail.Extractor.IR.PyExpr :=
  if binders.size != args.size then none
  else some (.app (.lambdaE binders body) args)

partial def lowerMatcherExprIRMulti?
    (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String) (m : Lean.Meta.MatcherApp)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM (Option PrivJail.Extractor.IR.PyExpr) := do
  let numDiscrs := m.discrs.size
  if numDiscrs < 2 then return none
  let env ← getEnv
  let mut indexHeads : Array (Option Name) := #[]
  for d in m.discrs do
    let dType ← whnf (← inferType d)
    let some indName := dType.getAppFn.constName? | return none
    let some (.inductInfo _) := env.find? indName | return none
    indexHeads := indexHeads.push
      (dType.getAppArgs[0]? >>= fun a => a.getAppFn.constName?)
  let some recovered ← matcherAltNestedPatsMulti? m | return none
  if recovered.size != m.alts.size then return none
  let mut altPats : Array (Array RuntimePat) := #[]
  for h : i in [:recovered.size] do
    let rawPats := recovered[i]
    if rawPats.size != numDiscrs then return none
    let mut runtimePats : Array RuntimePat := #[]
    for j in [:numDiscrs] do
      runtimePats := runtimePats.push
        (← rawPats[j]!.toRuntimePat (indexHeads[j]?.bind id))
    altPats := altPats.push runtimePats
  let discrIRs ← m.discrs.toList.mapM (fun d => pyExprIR vars envVar slotNames d Γ)
  let discrArr : Array PrivJail.Extractor.IR.PyExpr := discrIRs.toArray
  let scrutName := freshName (assignedNames vars ++ slotNames ++ #[envVar])
    s!"_m{slotNames.size}"
  let renderArm (altIdx : Nat) : MetaM
      (Option (PrivJail.Extractor.IR.PyExpr ×
        Array PrivJail.Extractor.IR.PyExpr)) := do
    let alt := m.alts[altIdx]!
    let numFields := m.altInfos[altIdx]!.numFields
    withCollectedLambdasReserved alt (slotNames ++ #[envVar, scrutName]) vars
        fun altNames altBody altVars => do
      let bodyIR ← pyExprIR altVars envVar slotNames altBody Γ
      let used := altNames.extract 0 numFields
      let mut accs : Array PrivJail.Extractor.IR.PyExpr := #[]
      let mut conds : Array PrivJail.Extractor.IR.PyExpr := #[]
      for p in [:numDiscrs] do
        let base : PrivJail.Extractor.IR.PyExpr :=
          .subscript (.var scrutName) (.raw (toString p))
        let some (cs, childAccs) := altPats[altIdx]![p]!.walkIR base |
          return none
        conds := conds ++ cs
        accs := accs ++ childAccs
      if accs.size == 0 && numFields == 1 then
        let binder := used[0]!
        if bodyIR.referencesVar binder then return none
        return some (bodyIR, conds)
      let some applied := bindMatcherArm bodyIR used accs | return none
      return some (applied, conds)
  if m.alts.isEmpty then return none
  let lastIdx := m.alts.size - 1
  let some (tail, _) ← renderArm lastIdx | return none
  let mut chain := tail
  let mut k := lastIdx
  while k > 0 do
    k := k - 1
    let some (armBody, conds) ← renderArm k | return none
    if conds.isEmpty then
      chain := armBody
    else
      let mut cond := conds[0]!
      for j in [1:conds.size] do
        cond := .infix "and" cond conds[j]!
      chain := PrivJail.Extractor.IR.PyExpr.mkTernary cond armBody chain
  return some (.app (.lambdaE #[scrutName] chain) #[.tuple discrArr])


partial def lowerMatcherExprIR?
    (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String) (m : Lean.Meta.MatcherApp)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM (Option PrivJail.Extractor.IR.PyExpr) := do
  if m.discrs.size == 0 then return none
  if m.discrs.size > 1 then
    return ← lowerMatcherExprIRMulti? vars envVar slotNames m Γ
  let discr := m.discrs[0]!
  let discrType ← whnf (← inferType discr)
  let some indName := discrType.getAppFn.constName? | return none
  let env ← getEnv
  let some (.inductInfo iInfo) := env.find? indName | return none
  -- Every constructor must carry a `@[python_ctor]` spec unless it is
  -- one of the explicit Lean-List/Python-sequence bridge constructors.
  -- Lists are recovered and rendered structurally by `walkNestedPat`;
  -- pretending `cons`/`nil` are Python classes would be incorrect.
  let indexHead? : Option Name :=
    discrType.getAppArgs[0]? >>= fun a => a.getAppFn.constName?
  for cn in iInfo.ctors do
    if cn == ``List.cons || cn == ``List.nil then
      pure ()
    else
      match getPythonCtorSpec? env cn indexHead? with
      | some s => let _ ← validatePythonCtorSpec cn s
      | none   => return none
  let some recovered ← matcherAltNestedPats? m | return none
  if recovered.size != m.alts.size then return none
  let mut altPats : Array RuntimePat := #[]
  for pat in recovered do
    altPats := altPats.push (← pat.toRuntimePat indexHead?)
  let discrIR ← pyExprIR vars envVar slotNames discr Γ
  let scrutName := freshName (assignedNames vars ++ slotNames ++ #[envVar])
    s!"_m{slotNames.size}"
  let scrutRef : PrivJail.Extractor.IR.PyExpr := .var scrutName
  let renderArm (i : Nat) : MetaM
      (Option (PrivJail.Extractor.IR.PyExpr ×
        Array PrivJail.Extractor.IR.PyExpr)) := do
    let alt := m.alts[i]!
    let pat := altPats[i]!
    let numFields := m.altInfos[i]!.numFields
    withCollectedLambdasReserved alt
      (slotNames ++ #[envVar, scrutName]) vars
      fun altNames altBody altVars => do
        let bIR ← pyExprIR altVars envVar slotNames altBody Γ
        let used := altNames.extract 0 numFields
        let some (cs, accs) := pat.walkIR scrutRef | return none
        if accs.size == 0 && numFields == 1 then
          let binder := used[0]!
          if bIR.referencesVar binder then return none
          return some (bIR, cs)
        let some applied := bindMatcherArm bIR used accs | return none
        return some (applied, cs)
  if m.alts.isEmpty then return none
  let lastIdx := m.alts.size - 1
  let some (tail, _) ← renderArm lastIdx | return none
  let mut chain := tail
  let mut k := lastIdx
  while k > 0 do
    k := k - 1
    let some (armBody, conds) ← renderArm k | return none
    if conds.isEmpty then
      chain := armBody
    else
      let mut cond := conds[0]!
      for j in [1:conds.size] do
        cond := .infix "and" cond conds[j]!
      chain := PrivJail.Extractor.IR.PyExpr.mkTernary cond armBody chain
  return some (.app (.lambdaE #[scrutName] chain) #[discrIR])

private partial def numericTypeName? (e : Expr) : MetaM (Option String) := do
  let e ← whnf e
  return e.getAppFn.constName?.map (·.toString)

private partial def builtinOpSupportsType (op ty : String) : Bool :=
  match op with
  | "add" | "sub" | "mul" | "div" | "le" | "lt" =>
      ["Nat", "Int", "Int64", "UInt64", "Float"].contains ty
  | "beq" =>
      ["Nat", "Int", "Int64", "UInt64", "Float", "Bool", "String"].contains ty
  | "max" | "min" => ["Nat", "Int", "Int64", "UInt64"].contains ty
  | "neg" => ["Int", "Int64", "Float"].contains ty
  | "pow" => ["Nat", "Int"].contains ty
  | "natCast" | "ofNat" =>
      ["Nat", "Int", "Int64", "UInt64", "Float"].contains ty
  | "ofScientific" => ty == "Float"
  | _ => false

private partial def requireCanonicalInstance (descr : String) (inst : Expr) :
    MetaM Unit := do
  let instType ← instantiateMVars (← inferType inst)
  if instType.hasFVar then
    throwError
      "{descr} lowering rejected noncanonical typeclass instance \
       `{← ppExpr inst}`: its class type is not closed"
  let isCanonical ← withoutModifyingState do
    try
      let canonical ← withLCtx {} {} <| synthInstance instType
      isDefEq inst canonical
    catch _ => pure false
  unless isCanonical do
    throwError
      "{descr} lowering rejected noncanonical typeclass instance \
       `{← ppExpr inst}`"

private partial def requireConcreteBuiltinInstance (op : String) (ty inst : Expr) :
    MetaM String := do
  let some tyName ← numericTypeName? ty |
    throwError "builtin `{op}` lowering requires a concrete numeric type, got `{← ppExpr ty}`"
  unless builtinOpSupportsType op tyName do
    throwError "builtin `{op}` lowering does not support concrete type `{tyName}`"
  -- Re-synthesize without local instances, then compare definitionally.
  -- This follows Lean's canonical instance resolution instead of depending
  -- on compiler-internal declaration names or wrapper shapes.
  requireCanonicalInstance s!"builtin `{op}` for `{tyName}`" inst
  return tyName

/-- Types whose built-in Python representation has a reviewed structural
    equality contract. Constructor metadata is deliberately irrelevant here:
    it specifies representation shape, not the semantics of `__eq__` (and its
    fields may contain pandas or NumPy values). -/
private partial def pythonEqualitySafeType (ty : Expr) (fuel : Nat := 8) :
    MetaM Bool := do
  if fuel == 0 then return false
  let ty ← whnf ty
  let (head, args) := appFnArgs ty
  let some n := head.constName? | return false
  if [``Nat, ``Int, ``Int64, ``UInt64, ``Bool, ``String].contains n then
    return true
  if n == ``List || n == ``Option then
    let some elem := args.back? | return false
    return ← pythonEqualitySafeType elem (fuel - 1)
  if n == ``Prod then
    if args.size < 2 then return false
    return (← pythonEqualitySafeType args[args.size - 2]! (fuel - 1)) &&
      (← pythonEqualitySafeType args[args.size - 1]! (fuel - 1))
  let env ← getEnv
  unless isPythonStructuralEq env n do return false
  let some (.inductInfo info) := env.find? n | return false
  let paramArgs := args.extract 0 (min info.numParams args.size)
  if paramArgs.size != info.numParams then return false
  for ctor in info.ctors do
    let some (.ctorInfo ctorInfo) := env.find? ctor | return false
    let some spec := getPythonCtorSpec? env ctor | return false
    let _ ← validatePythonCtorSpec ctor spec
    let appliedCtor := mkAppN (.const ctor []) paramArgs
    let ctorTy ← inferType appliedCtor
    let fieldsSafe ← forallTelescopeReducing ctorTy fun xs _ => do
      let fieldVars := xs.extract (xs.size - ctorInfo.numFields) xs.size
      for x in fieldVars do
        let explicit := (← x.fvarId!.getBinderInfo).isExplicit
        if explicit && !(← isProp (← inferType x)) then
          unless ← pythonEqualitySafeType (← inferType x) (fuel - 1) do
            return false
      return true
    unless fieldsSafe do return false
  return true

private partial def rawNatValue? : PrivJail.Extractor.IR.PyExpr → Option Nat
  | .raw src => src.toNat?
  | _ => none

private partial def wrapUInt64IR (x : PrivJail.Extractor.IR.PyExpr) :
    PrivJail.Extractor.IR.PyExpr :=
  match rawNatValue? x with
  | some n =>
      if n < 18446744073709551616 then x
      else .infix "%" x (.raw "18446744073709551616")
  | none => .infix "%" x (.raw "18446744073709551616")

private partial def wrapInt64IR (x : PrivJail.Extractor.IR.PyExpr) :
    PrivJail.Extractor.IR.PyExpr :=
  match rawNatValue? x with
  | some n =>
      if n < 9223372036854775808 then x
      else
        .infix "-"
          (.infix "%" (.infix "+" x (.raw "9223372036854775808"))
            (.raw "18446744073709551616"))
          (.raw "9223372036854775808")
  | none =>
      .infix "-"
        (.infix "%" (.infix "+" x (.raw "9223372036854775808"))
          (.raw "18446744073709551616"))
        (.raw "9223372036854775808")

/-- Lower Lean's built-in arithmetic, comparison, boolean, power,
    and min/max operators to Python infix / `max(…)` / `min(…)` IR.
    Returns `none` if `fn` isn't one of these; callers (currently only
    `pyExprIR`) fall through to the next lowering attempt. -/
partial def tryLowerBuiltinOp?
    (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String) (fn : Expr) (args : Array Expr)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM (Option PrivJail.Extractor.IR.PyExpr) := do
  if isConst fn ``HAdd.hAdd && args.size >= 6 then
    let tyName ← requireConcreteBuiltinInstance "add" args[0]! args[3]!
    let a ← pyExprIR vars envVar slotNames args[4]! Γ
    let b ← pyExprIR vars envVar slotNames args[5]! Γ
    let result := .infix "+" a b
    return some (if tyName == "Int64" then wrapInt64IR result
      else if tyName == "UInt64" then wrapUInt64IR result else result)
  else if isConst fn ``HSub.hSub && args.size >= 6 then
    let tyName ← requireConcreteBuiltinInstance "sub" args[0]! args[3]!
    let a ← pyExprIR vars envVar slotNames args[4]! Γ
    let b ← pyExprIR vars envVar slotNames args[5]! Γ
    if tyName == "Nat" then
      -- Lean natural-number subtraction saturates at zero. Python's `-`
      -- does not, so preserve the source semantics at the extractor
      -- boundary instead of teaching individual rules about this case.
      return some (.call "max" #[.infix "-" a b, .raw "0"])
    else
      let result := .infix "-" a b
      return some (if tyName == "Int64" then wrapInt64IR result
        else if tyName == "UInt64" then wrapUInt64IR result else result)
  else if isConst fn ``HMul.hMul && args.size >= 6 then
    let tyName ← requireConcreteBuiltinInstance "mul" args[0]! args[3]!
    let a ← pyExprIR vars envVar slotNames args[4]! Γ
    let b ← pyExprIR vars envVar slotNames args[5]! Γ
    let result := .infix "*" a b
    return some (if tyName == "Int64" then wrapInt64IR result
      else if tyName == "UInt64" then wrapUInt64IR result else result)
  else if (isConst fn ``LE.le || isConst fn ``LT.lt
        || isConst fn ``GE.ge || isConst fn ``GT.gt) && args.size >= 4 then
    let relation := if isConst fn ``LE.le || isConst fn ``GE.ge then "le" else "lt"
    let _ ← requireConcreteBuiltinInstance relation args[0]! args[1]!
    let op : String :=
      if isConst fn ``LE.le then "<="
      else if isConst fn ``LT.lt then "<"
      else if isConst fn ``GE.ge then ">="
      else ">"
    let a ← pyExprIR vars envVar slotNames args[args.size - 2]! Γ
    let b ← pyExprIR vars envVar slotNames args[args.size - 1]! Γ
    return some (.infix op a b)
  else if isConst fn ``Eq && args.size >= 3 then
    unless ← pythonEqualitySafeType args[0]! do
      throwError
        "Eq lowering rejected type `{← ppExpr args[0]!}`: its Python \
         representation has no validated structural-equality contract"
    let a ← pyExprIR vars envVar slotNames args[args.size - 2]! Γ
    let b ← pyExprIR vars envVar slotNames args[args.size - 1]! Γ
    return some (PrivJail.Extractor.IR.PyExpr.mkInfix "==" a b)
  else if isConst fn ``BEq.beq && args.size >= 4 then
    let _ ← requireConcreteBuiltinInstance "beq" args[0]! args[1]!
    let a ← pyExprIR vars envVar slotNames args[args.size - 2]! Γ
    let b ← pyExprIR vars envVar slotNames args[args.size - 1]! Γ
    return some (PrivJail.Extractor.IR.PyExpr.mkInfix "==" a b)
  else if isConst fn ``Ne && args.size >= 3 then
    unless ← pythonEqualitySafeType args[0]! do
      throwError
        "Ne lowering rejected type `{← ppExpr args[0]!}`: its Python \
         representation has no validated structural-equality contract"
    let a ← pyExprIR vars envVar slotNames args[args.size - 2]! Γ
    let b ← pyExprIR vars envVar slotNames args[args.size - 1]! Γ
    return some (PrivJail.Extractor.IR.PyExpr.mkInfix "!=" a b)
  else if isConst fn ``And && args.size >= 2 then
    let a ← pyExprIR vars envVar slotNames args[args.size - 2]! Γ
    let b ← pyExprIR vars envVar slotNames args[args.size - 1]! Γ
    return some (.infix "and" a b)
  else if isConst fn ``Or && args.size >= 2 then
    let a ← pyExprIR vars envVar slotNames args[args.size - 2]! Γ
    let b ← pyExprIR vars envVar slotNames args[args.size - 1]! Γ
    return some (.infix "or" a b)
  -- `Bool.and` / `Bool.or` are the Bool-valued conjuncts (`&&` / `||`
  -- as well as the explicit `Bool.and x y` form). In Python scalar /
  -- comprehension contexts these render with `and` / `or`; pandas-side
  -- vectorisation uses the dedicated `andBoolSeriesRule` /
  -- `orBoolSeriesRule` raw primitives instead.
  else if isConst fn ``Bool.and && args.size >= 2 then
    let a ← pyExprIR vars envVar slotNames args[0]! Γ
    let b ← pyExprIR vars envVar slotNames args[1]! Γ
    return some (.infix "and" a b)
  else if isConst fn ``Bool.or && args.size >= 2 then
    let a ← pyExprIR vars envVar slotNames args[0]! Γ
    let b ← pyExprIR vars envVar slotNames args[1]! Γ
    return some (.infix "or" a b)
  else if isConst fn ``HPow.hPow && args.size >= 6 then
    let _ ← requireConcreteBuiltinInstance "pow" args[0]! args[3]!
    let a ← pyExprIR vars envVar slotNames args[4]! Γ
    let b ← pyExprIR vars envVar slotNames args[5]! Γ
    return some (.infix "**" a b)
  -- Integer division. Lean `Int64` / `Int` division is T-division
  -- (truncation toward zero, division by zero yields 0); Python `//`
  -- is floor division, so these route through the `_int64_tdiv`
  -- template kernel instead. Other dividend types stay unhandled (hard
  -- error downstream) until a faithful mapping is decided.
  else if isConst fn ``HDiv.hDiv && args.size >= 6 then
    let tyName ← requireConcreteBuiltinInstance "div" args[0]! args[3]!
    if tyName == "Int64" || tyName == "Int" then
      let a ← pyExprIR vars envVar slotNames args[4]! Γ
      let b ← pyExprIR vars envVar slotNames args[5]! Γ
      let reserved := assignedNames vars ++ slotNames ++ #[envVar]
      let aName := freshName reserved "_tdiv_a"
      let bName := freshName (reserved.push aName) "_tdiv_b"
      let av : PrivJail.Extractor.IR.PyExpr := .var aName
      let bv : PrivJail.Extractor.IR.PyExpr := .var bName
      let magnitude := .infix "//" (.call "abs" #[av]) (.call "abs" #[bv])
      let signed := .ternary
        (.infix "!=" (.infix "<" av (.raw "0")) (.infix "<" bv (.raw "0")))
        (.prefixOp "-" magnitude) magnitude
      let quotient := .ternary (.infix "==" bv (.raw "0")) (.raw "0") signed
      let quotient := if tyName == "Int64" then wrapInt64IR quotient else quotient
      return some (.letIn aName a (.letIn bName b quotient))
    else if tyName == "Nat" || tyName == "UInt64" then
      let a ← pyExprIR vars envVar slotNames args[4]! Γ
      let b ← pyExprIR vars envVar slotNames args[5]! Γ
      return some (.ternary (.infix "==" b (.raw "0")) (.raw "0")
        (.infix "//" a b))
    else if tyName == "Float" then
      throwError
        "builtin Float division is unsupported: Python scalar `/` raises on \
         zero while Lean Float division is IEEE-754. Use a verified \
         `@[python_prim*]` boundary with explicit IEEE semantics."
    else
      return none
  else if isConst fn ``Max.max && args.size >= 4 then
    let _ ← requireConcreteBuiltinInstance "max" args[0]! args[1]!
    let a ← pyExprIR vars envVar slotNames args[args.size - 2]! Γ
    let b ← pyExprIR vars envVar slotNames args[args.size - 1]! Γ
    return some (.call "max" #[a, b])
  else if isConst fn ``Min.min && args.size >= 4 then
    let _ ← requireConcreteBuiltinInstance "min" args[0]! args[1]!
    let a ← pyExprIR vars envVar slotNames args[args.size - 2]! Γ
    let b ← pyExprIR vars envVar slotNames args[args.size - 1]! Γ
    return some (.call "min" #[a, b])
  else return none

/-- Lower stdlib `Option` / `List` / `Prod` / `GetElem?` constants to
    Python ctor/tuple/list IR. Returns `none` if `fn` isn't one of the
    handled cases. -/
partial def tryLowerStdData?
    (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String) (fn : Expr) (args : Array Expr)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM (Option PrivJail.Extractor.IR.PyExpr) := do
  if isConst fn ``List.casesOn && args.size >= 5 then
    let xsIR ← pyExprIR vars envVar slotNames args[2]! Γ
    let nilIR ← pyExprIR vars envVar slotNames args[3]! Γ
    let headIR : PrivJail.Extractor.IR.PyExpr :=
      .subscript xsIR (.raw "0")
    let tailIR : PrivJail.Extractor.IR.PyExpr :=
      .subscript xsIR (.raw "1:")
    let consE := args[4]!.headBeta
    let consIR ← match consE with
      | .lam binderH tyH bodyH _ =>
          withLocalDecl binderH .default tyH fun headFV => do
            let bodyAfterHead := bodyH.instantiate1 headFV
            match bodyAfterHead with
            | .lam binderT tyT bodyT _ =>
                withLocalDecl binderT .default tyT fun tailFV => do
                  let reserved := slotNames ++ #[envVar]
                  let headName := freshBinderName vars reserved binderH
                  let tailName := freshBinderName vars (reserved.push headName) binderT
                  let bodyInst := bodyT.instantiate1 tailFV
                  let vars' := vars.insert headFV.fvarId! headName
                                   |>.insert tailFV.fvarId! tailName
                  let bodyIR ← pyExprIR vars' envVar slotNames bodyInst Γ
                  return PrivJail.Extractor.IR.PyExpr.app
                    (.lambdaE #[headName, tailName] bodyIR) #[headIR, tailIR]
            | _ =>
                let fIR ← pyExprIR vars envVar slotNames args[4]! Γ
                return PrivJail.Extractor.IR.PyExpr.app fIR #[headIR, tailIR]
      | _ =>
          let fIR ← pyExprIR vars envVar slotNames args[4]! Γ
          return PrivJail.Extractor.IR.PyExpr.app fIR #[headIR, tailIR]
    return some (PrivJail.Extractor.IR.PyExpr.mkTernaryΓ Γ xsIR consIR nilIR)
  else if isConst fn ``Option.elim && args.size >= 5 then
    let optIR ← pyExprIR vars envVar slotNames args[2]! Γ
    let defaultIR ← pyExprIR vars envVar slotNames args[3]! Γ
    let fEInit := args[4]!.headBeta
    let fE ← match fEInit with
      | .const cn _ =>
          if PrivJail.isPythonUnfold (← getEnv) cn then
            match ← Lean.Meta.delta? fEInit
                    (fun m => m == cn) (allowOpaque := false) with
            | some body =>
                let body' ← Core.betaReduce (← instantiateMVars body)
                pure body'.headBeta
            | none => pure fEInit
          else pure fEInit
      | _ => pure fEInit
    let fBodyIR : PrivJail.Extractor.IR.PyExpr ← match fE with
      | .lam binderA tyA bodyA _ =>
          withLocalDecl binderA .default tyA fun aFV => do
            let bodyInst := bodyA.instantiate1 aFV
            let aName := freshBinderName vars (slotNames ++ #[envVar]) binderA
            let vars' := vars.insert aFV.fvarId! aName
            let bodyIR ← pyExprIR vars' envVar slotNames bodyInst Γ
            pure <| PrivJail.Extractor.IR.PyExpr.applyOne
              (.lambdaE #[aName] bodyIR)
              (PrivJail.Extractor.IR.PyExpr.mkProjΓ Γ optIR "payload")
      | _ => do
          let fIR ← pyExprIR vars envVar slotNames args[4]! Γ
          pure <| PrivJail.Extractor.IR.PyExpr.app fIR
            #[PrivJail.Extractor.IR.PyExpr.mkProjΓ Γ optIR "payload"]
    return some <| PrivJail.Extractor.IR.PyExpr.mkTernaryΓ Γ
      (PrivJail.Extractor.IR.PyExpr.mkIsInstanceΓ Γ optIR "some")
      fBodyIR defaultIR
  else if isConst fn ``Option.some && args.size >= 2 then
    let v ← pyExprIR vars envVar slotNames args.back! Γ
    return some (.ctorFields "some" #["payload"] #[v])
  else if isConst fn ``Option.none then
    return some (.ctorFields "none" #[] #[])
  else if isConst fn ``Option.isSome && args.size >= 2 then
    let v ← pyExprIR vars envVar slotNames args[1]! Γ
    return some (PrivJail.Extractor.IR.PyExpr.mkIsInstanceΓ Γ v "some")
  else if isConst fn ``Option.isNone && args.size >= 2 then
    let v ← pyExprIR vars envVar slotNames args[1]! Γ
    return some (PrivJail.Extractor.IR.PyExpr.mkIsInstanceΓ Γ v "none")
  else if isConst fn ``Option.get && args.size >= 3 then
    let v ← pyExprIR vars envVar slotNames args[1]! Γ
    return some (PrivJail.Extractor.IR.PyExpr.mkProjΓ Γ v "payload")
  else if isConst fn ``Option.getD && args.size >= 3 then
    let v ← pyExprIR vars envVar slotNames args[1]! Γ
    let d ← pyExprIR vars envVar slotNames args[2]! Γ
    return some (PrivJail.Extractor.IR.PyExpr.mkTernaryΓ Γ
                   (PrivJail.Extractor.IR.PyExpr.mkIsInstanceΓ Γ v "some")
                   (PrivJail.Extractor.IR.PyExpr.mkProjΓ Γ v "payload") d)
  else if isConst fn ``Option.bind && args.size >= 4 then
    let o ← pyExprIR vars envVar slotNames args[2]! Γ
    let fE := args[3]!.headBeta
    let oPayload := PrivJail.Extractor.IR.PyExpr.mkProjΓ Γ o "payload"
    let cond := PrivJail.Extractor.IR.PyExpr.mkIsInstanceΓ Γ o "some"
    let noneVal : PrivJail.Extractor.IR.PyExpr := .ctorFields "none" #[] #[]
    let Γbody := PrivJail.Extractor.IR.AssumptionSet.assumeTrue cond Γ
    match fE with
    | .lam n ty body _ =>
        return ← withLocalDecl n .default ty fun x => do
          let body' := body.instantiate1 x
          let argName := freshBinderName vars (slotNames ++ #[envVar]) n
          let vars' := vars.insert x.fvarId! argName
          let bodyIR ← pyExprIR vars' envVar slotNames body' Γbody
          let applied := PrivJail.Extractor.IR.PyExpr.applyOne
            (.lambdaE #[argName] bodyIR) oPayload
          return some (PrivJail.Extractor.IR.PyExpr.mkTernaryΓ Γ cond applied noneVal)
    | _ =>
        let f ← pyExprIR vars envVar slotNames args[3]! Γ
        let appliedIR := PrivJail.Extractor.IR.PyExpr.applyOne f oPayload
        return some (PrivJail.Extractor.IR.PyExpr.mkTernaryΓ Γ cond
          appliedIR noneVal)
  else if isConst fn ``Prod.mk && args.size >= 4 then
    let a ← pyExprIR vars envVar slotNames args[2]! Γ
    let b ← pyExprIR vars envVar slotNames args[3]! Γ
    return some (.tuple #[a, b])
  else if isConst fn ``List.nil then
    return some (.list #[])
  else if isConst fn ``List.cons && args.size >= 3 then
    let h ← pyExprIR vars envVar slotNames args[1]! Γ
    let t ← pyExprIR vars envVar slotNames args[2]! Γ
    match t with
    | .list parts => return some (.list (#[h] ++ parts))
    | _ => return some (.infix "+" (.list #[h]) t)
  else if isConst fn ``List.length then
    let xs ← pyExprIR vars envVar slotNames args.back! Γ
    return some (.call "len" #[xs])
  else if isConst fn ``List.sum then
    if args.size != 4 then
      throwError "List.sum lowering expected four elaborated arguments, got {args.size}"
    let some tyName ← numericTypeName? args[0]! |
      throwError "List.sum lowering requires a concrete reviewed element type"
    unless ["Nat", "Int", "Int64", "UInt64"].contains tyName do
      throwError "List.sum lowering does not support element type `{tyName}`"
    requireCanonicalInstance s!"List.sum Add for `{tyName}`" args[1]!
    requireCanonicalInstance s!"List.sum Zero for `{tyName}`" args[2]!
    let xs ← pyExprIR vars envVar slotNames args[3]! Γ
    let result : PrivJail.Extractor.IR.PyExpr := .call "sum" #[xs]
    return some (if tyName == "Int64" then wrapInt64IR result
      else if tyName == "UInt64" then wrapUInt64IR result else result)
  else if isConst fn ``List.zip then
    let xs ← pyExprIR vars envVar slotNames args[args.size - 2]! Γ
    let ys ← pyExprIR vars envVar slotNames args[args.size - 1]! Γ
    return some (.call "list" #[.call "zip" #[xs, ys]])
  else if isConst fn ``List.head? then
    let xs ← pyExprIR vars envVar slotNames args.back! Γ
    return some
      (PrivJail.Extractor.IR.PyExpr.mkTernaryΓ Γ
        (.infix ">" (.call "len" #[xs]) (.raw "0"))
        (.ctorFields "some" #["payload"] #[.subscript xs (.raw "0")])
        (.ctorFields "none" #[] #[]))
  else if isConst fn ``List.tail then
    let xs ← pyExprIR vars envVar slotNames args.back! Γ
    return some (.ternary (.infix ">" (.call "len" #[xs]) (.raw "0"))
      (.subscript xs (.raw "1:")) (.list #[]))
  else if isConst fn ``List.set && args.size >= 4 then
    -- Lean `List.set xs i a` replaces the element at `i`, and is a
    -- no-op when `i` is out of bounds. Render this as a guarded Python
    -- slice update. This is a general list representation bridge used by
    -- metadata such as `ProdDomain`, not a raw pandas/numpy primitive.
    let xs ← pyExprIR vars envVar slotNames args[1]! Γ
    let i ← pyExprIR vars envVar slotNames args[2]! Γ
    let a ← pyExprIR vars envVar slotNames args[3]! Γ
    let reserved := assignedNames vars ++ slotNames ++ #[envVar]
    let indexName := freshName reserved "_j"
    let valueName := freshName (reserved.push indexName) "_x"
    return some (.comp true
      (.ternary (.infix "==" (.var indexName) i) a (.var valueName))
      s!"{indexName}, {valueName}" (.call "enumerate" #[xs]) none)
  else if isConst fn ``List.findIdx? && args.size >= 3 then
    let predIR ← pyExprIR vars envVar slotNames args[1]! Γ
    let xsIR ← pyExprIR vars envVar slotNames args[2]! Γ
    -- Inline `List.findIdx?` as
    --   `next((some(_i) for _i, _x in enumerate(xs) if <pred>(_x)), none())`
    -- via IR.PyExpr.comp (generator form). The predicate remains a
    -- structured lexical application, so no rendered-source substitution
    -- or dedicated template helper is required.
    let reserved := assignedNames vars ++ slotNames ++ #[envVar]
    let indexName := freshName reserved "_i"
    let valueName := freshName (reserved.push indexName) "_x"
    let predBody : PrivJail.Extractor.IR.PyExpr :=
      PrivJail.Extractor.IR.PyExpr.applyOne predIR (.var valueName)
    return some (.call "next" #[
      .comp false (.ctorFields "some" #["payload"] #[.var indexName])
        s!"{indexName}, {valueName}"
        (.call "enumerate" #[xsIR]) (some predBody),
      .ctorFields "none" #[] #[]])
  else if isConst fn ``GetElem?.getElem? && args.size >= 7 then
    let collTy ← whnf args[0]!
    unless collTy.getAppFn.isConstOf ``List do
      throwError
        "getElem? lowering supports only canonical List storage, got `{← ppExpr args[0]!}`"
    let idxTy ← whnf args[1]!
    unless idxTy.isConstOf ``Nat do
      throwError
        "getElem? lowering supports only Nat indices, got `{← ppExpr args[1]!}`"
    requireCanonicalInstance "List getElem?" args[4]!
    let xs ← pyExprIR vars envVar slotNames args[5]! Γ
    let i ← pyExprIR vars envVar slotNames args[6]! Γ
    return some
      (PrivJail.Extractor.IR.PyExpr.mkTernaryΓ Γ
        (.infix "and" (.infix "<=" (.raw "0") i)
          (.infix "<" i (.call "len" #[xs])))
        (.ctorFields "some" #["payload"] #[.subscript xs i])
        (.ctorFields "none" #[] #[]))
  else return none

/-- Lower a fully-applied `python_exception` constructor. Dynamic
    `Option String` messages are unwrapped once through a lexical lambda;
    passing the Option wrapper itself to a Python exception is never allowed. -/
partial def lowerPythonExceptionValue?
    (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String) (fn : Expr) (args : Array Expr)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM (Option PrivJail.Extractor.IR.PyExpr) := do
  let .const ctorName _ := fn | return none
  let some cls ← pythonExcClassOf? (← getEnv) ctorName | return none
  let runtimeArgs ← explicitConstArgs ctorName args
  unless runtimeArgs.size == 1 do
    throwError
      "python_exception constructor `{ctorName}` must be fully applied to its \
       single `Option String` runtime field; got {runtimeArgs.size} arguments"
  let msgArg ← whnf runtimeArgs[0]!
  let (mfn, margs) := appFnArgs msgArg
  if isConst mfn ``Option.none then
    return some (.call cls #[])
  if isConst mfn ``Option.some then
    let some payload := margs.back? |
      throwError "malformed Option.some message for python_exception `{ctorName}`"
    return some (.call cls #[← pyExprIR vars envVar slotNames payload Γ])
  let msgIR ← pyExprIR vars envVar slotNames msgArg Γ
  let msgName := freshName (assignedNames vars ++ slotNames ++ #[envVar]) "_exc_msg"
  let msgRef : PrivJail.Extractor.IR.PyExpr := .var msgName
  let value := PrivJail.Extractor.IR.PyExpr.mkTernaryΓ Γ
    (.isInstance msgRef "some")
    (.call cls #[.proj msgRef "payload"])
    (.call cls #[])
  return some (.app (.lambdaE #[msgName] value) #[msgIR])

/-- Lower the generic `Result` boundary constructors and any exception
    constructor carrying a validated `python_exception` contract. -/
partial def tryLowerResultError?
    (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String) (fn : Expr) (args : Array Expr)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM (Option PrivJail.Extractor.IR.PyExpr) := do
  if isConst fn `PrivJail.Result.ok && args.size >= 1 then
    let v ← pyExprIR vars envVar slotNames args.back! Γ
    return some (.ctor "ok" #[v])
  if isConst fn `PrivJail.Result.error && args.size >= 1 then
    let v ← pyExprIR vars envVar slotNames args.back! Γ
    return some (.ctor "error" #[v])
  lowerPythonExceptionValue? vars envVar slotNames fn args Γ

/-- Lower string concatenation chains (`HAppend.hAppend` /
    `String.append`) into structured Python concatenation when every leaf
    is either a string literal or a `toString` call. Falls back to an
    `(a + b)` infix when an unrecognised shape blocks flattening, or
    handles a standalone `toString x` call (literal → quoted str,
    everything else → `str(x)`). Takes the head expression `e`
    because the flattener walks the entire append tree, not just its
    top-level arguments. -/
private partial def requireReviewedToString (args : Array Expr) : MetaM Unit := do
  if args.size != 3 then
    throwError "toString lowering expected three elaborated arguments, got {args.size}"
  let ty ← whnf args[0]!
  let some tyName := ty.getAppFn.constName? |
    throwError "toString lowering requires a concrete reviewed type"
  unless [``String, ``Nat, ``Int, ``Int64, ``UInt64].contains tyName do
    throwError
      "toString lowering does not preserve the canonical formatting of `{tyName}`"
  requireCanonicalInstance s!"toString for `{tyName}`" args[1]!

private partial def reviewedHAppendKind (args : Array Expr) : MetaM String := do
  if args.size != 6 then
    throwError "HAppend lowering expected six elaborated arguments, got {args.size}"
  requireCanonicalInstance "HAppend" args[3]!
  let lhsTy ← whnf args[0]!
  let rhsTy ← whnf args[1]!
  let outTy ← whnf args[2]!
  if lhsTy.isConstOf ``String && rhsTy.isConstOf ``String &&
      outTy.isConstOf ``String then
    return "string"
  if lhsTy.getAppFn.isConstOf ``List && rhsTy.getAppFn.isConstOf ``List &&
      outTy.getAppFn.isConstOf ``List then
    unless (← isDefEq lhsTy rhsTy) && (← isDefEq lhsTy outTy) do
      throwError "HAppend List lowering requires identical input/output list types"
    return "list"
  throwError
    "HAppend lowering supports only canonical String or homogeneous List append; \
     got `{← ppExpr lhsTy}`, `{← ppExpr rhsTy}` -> `{← ppExpr outTy}`"

partial def tryLowerStringOps?
    (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String) (e : Expr) (fn : Expr) (args : Array Expr)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM (Option PrivJail.Extractor.IR.PyExpr) := do
  if isConst fn ``HAppend.hAppend && args.size >= 6 then
    let appendKind ← reviewedHAppendKind args
    if appendKind == "list" then
      let a ← pyExprIR vars envVar slotNames args[4]! Γ
      let b ← pyExprIR vars envVar slotNames args[5]! Γ
      return some (.infix "+" a b)
    let mut pieces : Array PrivJail.Extractor.IR.PyExpr := #[]
    let mut stack : Array Expr := #[e]
    let mut bailed := false
    while !stack.isEmpty do
      if bailed then break
      let top := stack.back!
      stack := stack.pop
      let top := top.headBeta
      let (fn', args') := appFnArgs top
      if isConst fn' ``HAppend.hAppend && args'.size >= 6 then
        let nestedKind ← reviewedHAppendKind args'
        unless nestedKind == "string" do
          throwError "mixed String/List HAppend chain is unsupported"
        stack := stack.push args'[5]!
        stack := stack.push args'[4]!
      else if isConst fn' ``String.append && args'.size >= 2 then
        stack := stack.push args'[1]!
        stack := stack.push args'[0]!
      else if isConst fn' ``toString && args'.size >= 3 then
        requireReviewedToString args'
        let inner := args'[2]!.headBeta
        if let .lit (.strVal s) := inner then
          pieces := pieces.push (.raw (reprStr s))
        else
          let value ← pyExprIR vars envVar slotNames args'[2]! Γ
          pieces := pieces.push (.call "str" #[value])
      else if let .lit (.strVal s) := top then
        pieces := pieces.push (.raw (reprStr s))
      else
        bailed := true
    if !bailed then
      if pieces.isEmpty then return some (.raw "''")
      let mut result := pieces[0]!
      for piece in pieces.extract 1 pieces.size do
        result := .infix "+" result piece
      return some result
    let a ← pyExprIR vars envVar slotNames args[4]! Γ
    let b ← pyExprIR vars envVar slotNames args[5]! Γ
    return some (.infix "+" a b)
  if isConst fn ``toString && args.size >= 3 then
    requireReviewedToString args
    let inner ← whnf args[2]!
    if let .lit (.strVal s) := inner then
      return some (.raw (reprStr s))
    let v ← pyExprIR vars envVar slotNames args[2]! Γ
    return some (.call "str" #[v])
  return none

/-- Lower unary Lean operators (`Neg.neg`, `Int.natAbs`, `Nat.succ`,
    `Not`) into Python prefix / `abs(…)` / `(… + 1)` / `(not …)` IR. -/
partial def tryLowerUnaryOp?
    (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String) (fn : Expr) (args : Array Expr)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM (Option PrivJail.Extractor.IR.PyExpr) := do
  if isConst fn ``Neg.neg && args.size >= 3 then
    let tyName ← requireConcreteBuiltinInstance "neg" args[0]! args[1]!
    let v ← pyExprIR vars envVar slotNames args.back! Γ
    let result := .prefixOp "-" v
    return some (if tyName == "Int64" then wrapInt64IR result else result)
  if isConst fn ``Int.natAbs && args.size >= 1 then
    let v ← pyExprIR vars envVar slotNames args.back! Γ
    return some (.call "abs" #[v])
  if isConst fn ``Nat.succ && args.size >= 1 then
    let v ← pyExprIR vars envVar slotNames args.back! Γ
    return some (.infix "+" v (.raw "1"))
  if isConst fn ``Not && args.size >= 1 then
    let v ← pyExprIR vars envVar slotNames args.back! Γ
    return some (.prefixOp "not " v)
  return none

/-- Lower reviewed list combinators. `List.foldr max init xs` on naturals
    becomes `max([init] + xs)`; `List.all` becomes a Python `all`
    comprehension and `List.map` becomes a list comprehension. For the
    higher-order combinators, a
    `.lam` predicate/function position is unwrapped under
    `withLocalDecl` so the body is lowered against the introduced
    binder; a non-lambda function position is eta-expanded so
    `pyExprIR` sees `f x` (rather than bare `f`, which would route
    through the nullary-ctor path). -/
partial def tryLowerListCombinator?
    (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String) (fn : Expr) (args : Array Expr)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM (Option PrivJail.Extractor.IR.PyExpr) := do
  if isConst fn ``List.foldr && args.size >= 5 then
    let reducer := args[2]!.headBeta
    let reducerArgs := reducer.getAppArgs
    if reducer.getAppFn.isConstOf ``Max.max && reducerArgs.size >= 2 then
      let tyName ← requireConcreteBuiltinInstance "max"
        reducerArgs[0]! reducerArgs[1]!
      unless tyName == "Nat" do
        throwError "List.foldr max lowering only supports Nat, got `{tyName}`"
      let init ← pyExprIR vars envVar slotNames args[3]! Γ
      let xs ← pyExprIR vars envVar slotNames args[4]! Γ
      return some (.call "max" #[.infix "+" (.list #[init]) xs])
    return none
  if isConst fn ``List.all && args.size >= 3 then
    let xs ← pyExprIR vars envVar slotNames args[1]! Γ
    let reserved := slotNames ++ #[envVar]
    let pE := args[2]!.headBeta
    match pE with
    | .lam n ty body _ =>
        return ← withLocalDecl n .default ty fun x => do
          let argName := freshBinderName vars reserved n
          let body' := body.instantiate1 x
          let bodyIR ← pyExprIR (vars.insert x.fvarId! argName) envVar
                                  slotNames body' Γ
          return some (.call "all" #[.comp false bodyIR argName xs none])
    | _ =>
        let p ← pyExprIR vars envVar slotNames args[2]! Γ
        let argName := freshName (assignedNames vars ++ reserved) "_x"
        return some (.call "all" #[.comp false (.app p #[.var argName])
          argName xs none])
  -- `List.filter p xs` → `[x for x in xs if p(x)]` (filter clause on a
  -- list comprehension; the comprehension body is the element itself).
  -- Signature: `@List.filter α (p : α → Bool) (l : List α)`.
  if isConst fn ``List.filter && args.size >= 3 then
    let xs ← pyExprIR vars envVar slotNames args[2]! Γ
    let reserved := slotNames ++ #[envVar]
    let pE := args[1]!.headBeta
    match pE with
    | .lam n ty body _ =>
        return ← withLocalDecl n .default ty fun x => do
          let argName := freshBinderName vars reserved n
          let body' := body.instantiate1 x
          let condIR ← pyExprIR (vars.insert x.fvarId! argName) envVar
                                  slotNames body' Γ
          return some (.comp true (.var argName) argName xs (some condIR))
    | _ =>
        let p ← pyExprIR vars envVar slotNames args[1]! Γ
        let argName := freshName (assignedNames vars ++ reserved) "_x"
        return some (.comp true (.var argName) argName xs
          (some (.app p #[.var argName])))
  -- `List.range n` has list semantics, so materialize Python's lazy range.
  if isConst fn ``List.range && args.size >= 1 then
    let n ← pyExprIR vars envVar slotNames args[0]! Γ
    return some (.call "list" #[.call "range" #[n]])
  if isConst fn ``List.map && args.size >= 4 then
    let xs ← pyExprIR vars envVar slotNames args[3]! Γ
    let reserved := slotNames ++ #[envVar]
    let fE := args[2]!.headBeta
    match fE with
    | .lam n ty body _ =>
        return ← withLocalDecl n .default ty fun x => do
          let argName := freshBinderName vars reserved n
          let body' := body.instantiate1 x
          let bodyIR ← pyExprIR (vars.insert x.fvarId! argName) envVar
                                  slotNames body' Γ
          return some (.comp true bodyIR argName xs none)
    | _ =>
        let argTy ← Lean.Meta.inferType args[3]! >>= fun t => do
          match (← whnf t).getAppFn, (← whnf t).getAppArgs with
          | .const ``List _, #[α] => pure α
          | _, _                  => pure (Lean.mkConst ``Lean.Name)
        let argName := freshName (assignedNames vars ++ reserved) "_x"
        return ← withLocalDecl `_x .default argTy fun x => do
          let body := Lean.mkApp args[2]! x
          let bodyIR ← pyExprIR (vars.insert x.fvarId! argName) envVar
                                  slotNames body Γ
          return some (.comp true bodyIR argName xs none)
  if isConst fn ``List.mapIdx && args.size >= 4 then
    -- `List.mapIdx (f : Nat → α → β) (as : List α) : List β`.  Render
    -- as `[<body> for j, t in enumerate(xs)]`.  Implicit args: α, β.
    -- Explicit: f at args[2], xs at args[3].  Two-binder lambda
    -- (`fun j t => …`) is expected; a single-binder or non-lambda
    -- function position falls through to an eta-expanded form.
    let xs ← pyExprIR vars envVar slotNames args[3]! Γ
    let reserved := slotNames ++ #[envVar]
    let fE := args[2]!.headBeta
    match fE with
    | .lam jName _ body₁ _ =>
        return ← withLocalDecl jName .default (Lean.mkConst ``Nat) fun jVar => do
          let jArg := freshBinderName vars reserved jName
          let body₁' := (body₁.instantiate1 jVar).headBeta
          match body₁' with
          | .lam tName tTy body _ =>
              return ← withLocalDecl tName .default tTy fun tVar => do
                let tArg := freshBinderName vars (reserved.push jArg) tName
                let body' := body.instantiate1 tVar
                let bodyIR ← pyExprIR
                    ((vars.insert jVar.fvarId! jArg).insert tVar.fvarId! tArg)
                    envVar slotNames body' Γ
                return some
                  (.comp true bodyIR s!"{jArg}, {tArg}"
                    (.call "enumerate" #[xs]) none)
          | _ =>
              -- single-arg lambda: eta-expand against the second arg
              let argTy ← Lean.Meta.inferType args[3]! >>= fun t => do
                match (← whnf t).getAppFn, (← whnf t).getAppArgs with
                | .const ``List _, #[α] => pure α
                | _, _                  => pure (Lean.mkConst ``Lean.Name)
              let tArg := freshName (assignedNames vars ++ reserved.push jArg) "_t"
              return ← withLocalDecl `_t .default argTy fun tVar => do
                let body := Lean.mkApp body₁' tVar
                let bodyIR ← pyExprIR
                    ((vars.insert jVar.fvarId! jArg).insert tVar.fvarId! tArg)
                    envVar slotNames body Γ
                return some
                  (.comp true bodyIR s!"{jArg}, {tArg}"
                    (.call "enumerate" #[xs]) none)
    | _ =>
        -- non-lambda head: apply the structured function IR in the
        -- comprehension rather than constructing Python source text.
        let fIR ← pyExprIR vars envVar slotNames args[2]! Γ
        let jArg := freshName (assignedNames vars ++ reserved) "_j"
        let tArg := freshName (assignedNames vars ++ reserved.push jArg) "_t"
        return some (.comp true (.app fIR #[.var jArg, .var tArg])
          s!"{jArg}, {tArg}" (.call "enumerate" #[xs]) none)
  -- `List.mapM` for the `Option` monad: render as the "all-some
  -- collect" pattern.  Per-element failure short-circuits to `none`;
  -- per-element success collects to `some(list)`.  Detection: the
  -- first arg of `List.mapM @m @inst …` is the monad type — only the
  -- `Option` case is lowered here (other monads stay through the
  -- normal `delta?` / unfold path).  Args:
  --   `@List.mapM m inst α β f xs` — args.size == 6.
  if isConst fn ``List.mapM && args.size >= 6 then
    let mTy ← whnf args[0]!
    if mTy.isConstOf ``Option then
      let xs ← pyExprIR vars envVar slotNames args[5]! Γ
      let fE := args[4]!.headBeta
      let reserved := assignedNames vars ++ slotNames ++ #[envVar]
      let outName := freshName reserved "_mapm_out"
      let resultName := freshName (reserved.push outName) "_mapm_result"
      let mkMapM (binder : String)
          (perElement : PrivJail.Extractor.IR.PyExpr) :
          PrivJail.Extractor.IR.PyExpr :=
        let result : PrivJail.Extractor.IR.PyExpr := .var resultName
        let out : PrivJail.Extractor.IR.PyExpr := .var outName
        let success := .infix "is"
          (.methodCall out "append" #[.proj result "payload"]) .noneLit
        let step := .letIn resultName perElement
          (.ternary (.isInstance result "some") success (.boolLit false))
        let completed := .call "all" #[.comp false step binder xs none]
        .letIn outName (.list #[])
          (.ternary completed
            (.ctorFields "some" #["payload"] #[out])
            (.ctorFields "none" #[] #[]))
      match fE with
      | .lam n ty body _ =>
          return ← withLocalDecl n .default ty fun x => do
            let argName := freshName (reserved.push outName |>.push resultName)
              (renderBinderName n)
            let body' := body.instantiate1 x
            let bodyIR ← pyExprIR (vars.insert x.fvarId! argName) envVar
                                  slotNames body' Γ
            return some (mkMapM argName bodyIR)
      | _ =>
          let p ← pyExprIR vars envVar slotNames args[4]! Γ
          let binder := freshName (reserved.push outName |>.push resultName) "_mapm_item"
          return some (mkMapM binder
            (PrivJail.Extractor.IR.PyExpr.applyOne p (.var binder)))
  return none

/-- Lower numeric casts and integer-bound constants:

    * unbounded conversions are identities; fixed-width conversions use
      explicit modulo/two's-complement normalization.
    * `Int.toNat x`: render as `max(int(x), 0)` (Python `int` is
      already integer-typed; the `max(…, 0)` clamps the negative case
      that Lean's `Int.toNat` defines to be `0`).
    * `OfNat.ofNat`: render the literal directly.
    * `Int64.maxValue` / `Int64.minValue`: render the exact two's-
      complement bounds so overflow checks compare against the same
      values Lean uses.
    * `decide p`: render `p` directly (Python infix operators already
      produce `bool`, so the wrapper is identity).
    -/
partial def tryLowerNumericCast?
    (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String) (fn : Expr) (args : Array Expr)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM (Option PrivJail.Extractor.IR.PyExpr) := do
  if (isConst fn ``Int.ofNat || isConst fn ``Int64.toInt
        || isConst fn ``UInt64.toNat) && args.size >= 1 then
    return some (← pyExprIR vars envVar slotNames args.back! Γ)
  if isConst fn ``UInt64.ofNat && args.size >= 1 then
    return some (wrapUInt64IR
      (← pyExprIR vars envVar slotNames args.back! Γ))
  if isConst fn ``Int64.ofNat && args.size >= 1 then
    return some (wrapInt64IR
      (← pyExprIR vars envVar slotNames args.back! Γ))
  if isConst fn ``Nat.cast && args.size >= 3 then
    let target ← requireConcreteBuiltinInstance "natCast" args[0]! args[1]!
    let x ← pyExprIR vars envVar slotNames args.back! Γ
    if target == "Nat" || target == "Int" then return some x
    if target == "Int64" then return some (wrapInt64IR x)
    if target == "UInt64" then return some (wrapUInt64IR x)
    if target == "Float" then return some (.call "float" #[x])
    throwError "Nat.cast lowering does not support target type `{target}`"
  if isConst fn ``Int.toNat && args.size >= 1 then
    let x ← pyExprIR vars envVar slotNames args.back! Γ
    return some (.call "max" #[.call "int" #[x], .raw "0"])
  if isConst fn ``OfNat.ofNat && args.size >= 3 then
    let target ← requireConcreteBuiltinInstance "ofNat" args[0]! args[2]!
    let x ← pyExprIR vars envVar slotNames args[1]! Γ
    if target == "Nat" || target == "Int" then return some x
    if target == "Int64" then return some (wrapInt64IR x)
    if target == "UInt64" then return some (wrapUInt64IR x)
    if target == "Float" then return some (.call "float" #[x])
    throwError
      "OfNat lowering rejected unsupported/custom target type `{target}`"
  if isConst fn ``OfScientific.ofScientific && args.size >= 5 then
    let _ ← requireConcreteBuiltinInstance "ofScientific" args[0]! args[1]!
    -- `(0.5 : Float)` elaborates to `ofScientific 5 true 1`; render the
    -- Python float literal `5e-1` so the decimal value is bit-identical.
    if let some m ← getNatValue? args[2]! then
      if let some e ← getNatValue? args[4]! then
        let sign := args[3]!.isConstOf ``Bool.true
        return some (.raw (toString m ++ (if sign then "e-" else "e") ++ toString e))
  if isConst fn ``Int64.maxValue then
    return some (.raw "9223372036854775807")
  if isConst fn ``Int64.minValue then
    return some (.raw "(-9223372036854775808)")
  if isConst fn ``decide && args.size >= 1 then
    return some (← pyExprIR vars envVar slotNames args[0]! Γ)
  return none

partial def pyExprIR (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String) (e : Expr)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM PrivJail.Extractor.IR.PyExpr := do
  let e ← instantiateMVars e.headBeta
  match e with
  | .fvar id =>
      match vars.get? id with
      | some name => return .var name
      | none      =>
          throwError
            "pyExprIR: unknown free variable `{← ppExpr e}` ({id.name}). \
             The lowering caller must register every live fvar; refusing \
             to emit a guessed Python fragment."
  | .lit (.natVal n) => return .raw (toString n)
  | .lit (.strVal s) => return .raw (reprStr s)
  | .lam n ty body _ =>
      withLocalDecl n .default ty fun x => do
        let argName := freshName
          (assignedNames vars ++ slotNames ++ #[envVar]) (renderBinderName n)
        let body' := body.instantiate1 x
        let bodyIR ← pyExprIR (vars.insert x.fvarId! argName) envVar
                                slotNames body' Γ
        return .lambdaE #[argName] bodyIR
  | .proj structName idx target =>
      let env ← getEnv
      let mut projectionField? : Option String := none
      if let some structInfo := Lean.getStructureInfo? env structName then
        if let some projectionName := structInfo.getProjFn? idx then
          projectionField? := some (stripNamespace projectionName)
          if let some reason :=
              PrivJail.pythonForbiddenExtractionReason? env projectionName then
            throwError
              "pyExprIR: declaration `{projectionName}` is opaque at the Python \
               representation boundary: {reason}."
      let baseIR ← pyExprIR vars envVar slotNames target Γ
      if let some sourceField := projectionField? then
        if isPythonPassthroughField env structName sourceField then
          return baseIR
      if (getPythonFields? env structName).isSome then
        let spec ← validatePythonFields structName
        let some runtimeIndex := spec.runtimePosition? idx |
          throwError
            "pyExprIR: projection `{structName}` source field {idx} is erased \
             or absent from its validated Python runtime layout"
        let field := spec.fields[runtimeIndex]!
        if isPythonInternalStruct env structName then
          return .subscript baseIR (.raw (toString runtimeIndex))
        return PrivJail.Extractor.IR.PyExpr.mkProjΓ Γ baseIR
          (pythonProjectionFieldName env structName field)
      throwError
        "pyExprIR: missing Python projection metadata for \
         `{structName}` field index {idx} while lowering `{← ppExpr e}`. \
         Register `@[python_fields]`, `@[python_passthrough]`, or \
         `@[python_internal_struct]`; refusing guessed field access."
  | .letE n ty value body _ =>
      if ← Meta.isProp ty then
        pyExprIR vars envVar slotNames (body.instantiate1 value) Γ
      else
        withLocalDecl n .default ty fun x => do
          let varName := freshName
            (assignedNames vars ++ slotNames ++ #[envVar]) (renderBinderName n)
          let valueRed ← instantiateMVars value.headBeta
          let valueIR ← pyExprIR vars envVar slotNames valueRed Γ
          let vars' := vars.insert x.fvarId! varName
          let bodyIR ← pyExprIR vars' envVar slotNames (body.instantiate1 x) Γ
          return .letIn varName valueIR bodyIR
  | _ =>
      -- Value-position `match` lowering.
      -- Only handles exhaustive single-discriminant matches over an
      -- inductive whose every constructor carries a `@[python_ctor]`
      -- spec; every other shape returns `none`, leaving statement-level
      -- structural match lowering to report unsupported patterns
      -- explicitly. Statement-level match continues
      -- through `pyStmtResult` / `pyStmtPair`.
      if let some matcher ← Lean.Meta.matchMatcherApp? e then
        if let some ir ← lowerMatcherExprIR? vars envVar slotNames matcher Γ then
          return ir
        throwError
          "pyExprIR: failed to recover a structural Python pattern for \
           value matcher `{matcher.matcherName}` while lowering `{← ppExpr e}`. \
           Unsupported matcher shapes are rejected rather than guessed."
      let (fn, args) := appFnArgs e
      if let .const n _ := fn then
        if let some reason := PrivJail.pythonForbiddenExtractionReason? (← getEnv) n then
          throwError
            "pyExprIR: declaration `{n}` is opaque at the Python \
             representation boundary: {reason}."
      -- `env.lookup ref` → slot variable. The slot vector is the
      -- entry point used by every extracted rule body, so this bridge
      -- belongs in the generic IR lowerer.
      if isConst fn `PrivJail.Env.lookup then
        if args.isEmpty then
          throwError "pyExprIR: malformed `Env.lookup` application `{← ppExpr e}`"
        let refExpr := args.back!
        let depth ← refDepth refExpr
        match slotNames[depth]? with
        | some name => return .var name
        | none      =>
            throwError
              "pyExprIR: `Env.lookup` reference depth {depth} has no Python \
               slot (available slots: {slotNames.size}) while lowering \
               `{← ppExpr e}`."
      -- Arithmetic / comparison / boolean / pow / min / max operators
      -- → infix or `max(…)` / `min(…)` IR via the dedicated pass.
      if let some ir ← tryLowerBuiltinOp? vars envVar slotNames fn args Γ then
        return ir
      -- Option / List / Prod / GetElem? constants → dedicated stdlib pass.
      if let some ir ← tryLowerStdData? vars envVar slotNames fn args Γ then
        return ir
      -- `@dite α c inst (fun h => then) (fun h => else)` → Python
      -- ternary, via `mkTernary` for `boolLit`-aware constant folding
      -- (e.g. when `isinstance(some(x), some)` folds to True the
      -- whole ternary collapses to its `then` arm).
      if (isConst fn ``dite || isConst fn ``ite) && args.size >= 5 then
        let cond ← pyExprIR vars envVar slotNames args[1]! Γ
        let thenArm ← instantiateMVars (args[3]!.headBeta)
        let elseArm ← instantiateMVars (args[4]!.headBeta)
        let Γthen := PrivJail.Extractor.IR.AssumptionSet.assumeTrue cond Γ
        let Γelse := PrivJail.Extractor.IR.AssumptionSet.assumeFalse cond Γ
        let thenIR ← withCollectedLambdas thenArm #[] vars
          fun _ thenBody vars' => do
            pyExprIR vars' envVar slotNames thenBody Γthen
        let elseIR ← withCollectedLambdas elseArm #[] vars
          fun _ elseBody vars'' => do
            pyExprIR vars'' envVar slotNames elseBody Γelse
        return PrivJail.Extractor.IR.PyExpr.mkTernaryΓ Γ cond thenIR elseIR
      if let some ir ← tryLowerStringOps? vars envVar slotNames e fn args Γ then
        return ir
      if let some ir ← tryLowerUnaryOp? vars envVar slotNames fn args Γ then
        return ir
      if let some ir ← tryLowerResultError? vars envVar slotNames fn args Γ then
        return ir
      if let some ir ← tryLowerListCombinator? vars envVar slotNames fn args Γ then
        return ir
      if let some ir ← tryLowerNumericCast? vars envVar slotNames fn args Γ then
        return ir
      if let .const n _ := fn then
        let env ← getEnv
        match validatePythonPrimitiveAttrs env n with
        | .error msg => throwError "pyExprIR: {msg}"
        | .ok () => pure ()
        -- @[python_prim_inline "tmpl"] — retain explicit arguments as IR
        -- children and substitute `{N}` placeholders only in the printer.
        if let some tmpl := getPythonPrimInline? env n then
          let pyArgs ← explicitConstArgs n args
          match substituteInline tmpl (Array.replicate pyArgs.size "") with
            | .ok _ => pure ()
            | .error msg =>
                throwError "pyExprIR: invalid `python_prim_inline` on `{n}`: {msg}"
          let argIRs ← pyArgs.toList.mapM
            (fun a => pyExprIR vars envVar slotNames a Γ)
          return withPythonEvalContext env n
            (.inlineTemplate tmpl argIRs.toArray)
        -- @[python_prim_method] — `last_arg.<name>(other args)`
        if let some methodName := getPythonPrimMethod? env n then
          let pyArgs ← explicitConstArgs n args
          let some receiver := pyArgs.back? |
            throwError
              "pyExprIR: `python_prim_method` `{n}` requires at least one \
               explicit runtime argument for its receiver"
          let receiverIR ← pyExprIR vars envVar slotNames receiver Γ
          let rest := pyArgs.pop
          let restIR ← rest.toList.mapM
            (fun a => pyExprIR vars envVar slotNames a Γ)
          return withPythonEvalContext env n (.methodCall receiverIR methodName restIR.toArray)
        -- @[python_prim_infix] — `(arg1 op arg2)`
        if let some op := getPythonPrimInfix? env n then
          let pyArgs ← explicitConstArgs n args
          if pyArgs.size != 2 then
            throwError
              "pyExprIR: `python_prim_infix` `{n}` requires exactly two \
               explicit runtime arguments; got {pyArgs.size}"
          let a ← pyExprIR vars envVar slotNames pyArgs[0]! Γ
          let b ← pyExprIR vars envVar slotNames pyArgs[1]! Γ
          return withPythonEvalContext env n (.infix op a b)
        -- @[python_prim] — function-call rename.
        if let some pyName := getPythonPrimName? env n then
          let pyArgs ← explicitConstArgs n args
          let rendered ← pyArgs.toList.mapM (fun a => do
            pyExprIR vars envVar slotNames a Γ)
          return withPythonEvalContext env n (.call pyName rendered.toArray)
        -- Struct projection: emit `arg.field` instead of `field(arg)`.
        if let .str structName field := n then
          let env ← getEnv
          if (Lean.isStructure env structName) &&
             (Lean.getStructureFieldsFlattened env structName |>.contains field.toName) &&
             args.size > 0 then
              let explicitArgs ← explicitConstArgs n args
              if let some target := explicitArgs.back? then
                let targetIR ← pyExprIR vars envVar slotNames target Γ
                -- Passthrough: the struct has no Python wrapper, so
                -- the projection is just the receiver.
                if isPythonPassthroughField env structName field then
                  return targetIR
                if (getPythonFields? env structName).isSome then
                  let spec ← validatePythonFields structName
                  let sourceFields := Lean.getStructureFieldsFlattened env structName
                  let some sourceIndex := sourceFields.toList.findIdx? (· == field.toName) |
                    throwError
                      "pyExprIR: projection `{n}` is not a field of `{structName}`"
                  let some runtimeIndex := spec.runtimePosition? sourceIndex |
                    throwError
                      "pyExprIR: projection `{n}` refers to an erased field"
                  let runtimeField := spec.fields[runtimeIndex]!
                  if isPythonInternalStruct env structName then
                    return .subscript targetIR (.raw (toString runtimeIndex))
                  return PrivJail.Extractor.IR.PyExpr.mkProjΓ Γ targetIR
                    (pythonProjectionFieldName env structName runtimeField)
        -- `<Struct>.mk` constructors.  Default: kwarg-style ctor
        -- `Foo(a=…, b=…)`.  A struct marked `@[python_internal_struct]`
        -- is an internal proof/extraction helper rendered as an
        -- anonymous Python tuple `(v0, v1, …)` with positional
        -- indexing on projection.
        if let .str structName "mk" := n then
          let env ← getEnv
          if (getPythonFields? env structName).isSome then
            let fieldSpec ← validatePythonFields structName
            let runtimeArgs ← explicitConstArgs n args
            if runtimeArgs.size != fieldSpec.fields.size then
              throwError
                "pyExprIR: structure constructor `{n}` supplied \
                 {runtimeArgs.size} runtime arguments, but validated \
                 python_fields requires {fieldSpec.fields.size}"
            let mut argIRs : Array IR.PyExpr := #[]
            let mut kwargs : Array (String × IR.PyExpr) := #[]
            for h : idx in [:runtimeArgs.size] do
              let argIR ← pyExprIR vars envVar slotNames runtimeArgs[idx] Γ
              argIRs := argIRs.push argIR
              kwargs := kwargs.push (fieldSpec.fields[idx]!, argIR)
            if isPythonInternalStruct env structName then
              return .tuple argIRs
            else
              let className ←
                match getPythonCtorSpec? env n with
                | some spec =>
                    let _ ← validatePythonCtorSpec n spec
                    if spec.representation != .instance then
                      throwError
                        "pyExprIR: structure constructor `{n}` cannot use a \
                         class-reference Python representation"
                    if spec.fields != kwargs.map (·.1) then
                      throwError
                        "pyExprIR: constructor metadata fields `{spec.fields}` \
                         do not match structure fields `{kwargs.map (·.1)}` for `{n}`"
                    pure spec.className
                | none => pure fieldSpec.className
              return .kwCall className #[] kwargs
        -- Auto-unfold pass: definitions tagged with `@[python_unfold]`
        -- get delta-unfolded and re-entered. Recursive defs are refused
        -- with a hard error — plain `delta?` on a recursive function
        -- returns a body that still contains `n`, so a naive re-entry
        -- would loop until stack overflow. Recursive definitions must
        -- instead use an explicit supported lowering.
        -- `@[python_helper]` constants are rendered as a module-level
        -- function call `_<name>(arg0, arg1, …)`.  The helper body
        -- itself is emitted once by `renderPythonHelpers` at the end
        -- of `fillTemplate`.
        if isPythonHelper (← getEnv) n then
          let explicitArgs ← explicitConstArgs n args
          let rendered ← explicitArgs.toList.mapM (fun a => do
            pyExprIR vars envVar slotNames a Γ)
          let helperName := pythonHelperName n
          return .helperCall n helperName rendered.toArray
        if isPythonUnfold (← getEnv) n then
          if let some body ← Lean.Meta.delta? e (fun m => m == n) (allowOpaque := false) then
            -- After `delta?`, the body may still contain metavariables
            -- that were resolved in the outer expression's context.
            -- `instantiateMVars` + full `Core.betaReduce` (rather than
            -- just `headBeta`) ensures all bound variables are pushed
            -- past the unfolded function's binders so the re-entered
            -- `pyExprIR` doesn't see free `_fvar` leftovers from the
            -- outer match scrutinees.  Fixes the `unknown free
            -- variable _fvar.XXXX` failure on helpers that pattern-
            -- match on `Option`-typed projections inside their body.
            let body' ← Core.betaReduce (← instantiateMVars body)
            if body'.find? (fun e' => e'.isConstOf n) |>.isSome then
              throwError
                "pyExprIR: refusing to auto-unfold recursive `{n}` — \
                 unfolded body still references `{n}`, which would \
                 loop. Remove `@[python_unfold]`, add `@[python_prim*]`, \
                 or extend the renderer with structural-recursion \
                 lowering."
            return ← pyExprIR vars envVar slotNames body' Γ
        -- Hard error for unknown applied constants. Only inductive data
        -- constructors are allowed through the final fall-back —
        -- everything else (a Lean def without `@[python_prim*]` and not
        -- explicitly marked `@[python_unfold]` / `@[python_helper]`) is a semantic mismatch
        -- waiting to happen, so refuse silently rendering it as a
        -- Python function call.
        let env ← getEnv
        if let some (.ctorInfo cInfo) := env.find? n then
          -- Index-aware ctor spec on the construction side (mirror of
          -- match lowering). An indexed constructor must resolve to a
          -- registered concrete Python representation.
          let mut idxHead : Option Name := none
          for a in args do
            if idxHead.isNone then
              let aw ← whnf a
              if let .const hn _ := aw.getAppFn then
                if let some spec := getPythonCtorSpec? env n (some hn) then
                  if spec.indexHead? == some hn then
                    idxHead := some hn
          let spec? := getPythonCtorSpec? env n idxHead
          -- `Bool` is the sole built-in constructor representation.
          if n == ``Bool.true then return .boolLit true
          if n == ``Bool.false then return .boolLit false
          let explicitArgs ← explicitConstArgs n args
          let rendered ← explicitArgs.toList.mapM (fun a => do
            pyExprIR vars envVar slotNames a Γ)
          -- `@[python_unwrap]` ctors are erased at the boundary.
          if isPythonUnwrap env n then
            if rendered.length == 1 then return rendered.head!
            throwError
              "pyExprIR: `@[python_unwrap]` constructor `{n}` has \
               {rendered.length} runtime fields; exactly one is required."
          -- `@[python_passthrough]` structs are transparent at the boundary.
          if (getPythonPassthroughField? env cInfo.induct).isSome then
            if rendered.length == 1 then return rendered.head!
            throwError
              "pyExprIR: passthrough constructor `{n}` has {rendered.length} \
               runtime fields; exactly one is required."
          match spec? with
          | some spec =>
              let _ ← validatePythonCtorSpec n spec
              let runtimeArgs := rendered.toArray
              if spec.representation == .classRef then
                if runtimeArgs.isEmpty then return .var spec.className
                throwError
                  "pyExprIR: class-reference constructor `{n}` received \
                   {runtimeArgs.size} runtime arguments"
              if runtimeArgs.size == spec.fields.size then
                return .ctorFields spec.className spec.fields runtimeArgs
              if runtimeArgs.isEmpty && !spec.fields.isEmpty then
                -- A fieldful constructor may occur as a first-class function
                -- and be applied by surrounding structured IR. Its Python
                -- class is the callable boundary representation.
                return .var spec.className
              throwError
                "pyExprIR: partial constructor application `{n}` supplied \
                 {runtimeArgs.size} of {spec.fields.size} runtime fields; \
                 only an unapplied constructor reference or a full \
                 application is supported"
          | none =>
              throwError
                "pyExprIR: constructor `{n}` has no required \
                 `@[python_ctor]` metadata (index head: {idxHead}). \
                 Refusing to guess a Python class name while lowering \
                 `{← ppExpr e}`."
        throwError
          "pyExprIR: cannot render applied Lean constant `{n}` — \
           it has no `@[python_prim*]` annotation, is not in the \
           explicitly marked `@[python_unfold]` / `@[python_helper]`, \
           and is not a known data constructor. Annotate the definition \
           with the appropriate extraction contract."
      else
        throwError
          "pyExprIR: cannot render non-constant head `{fn}` of \
           application `{e}` — only `.fvar`, `.const`, and the \
           explicitly recognized operator constants are supported. \
           Lift the head to a binding or extend the renderer."

end


/-- `True : Prop` literal? -/
private def isTrueProp (e : Expr) : Bool :=
  match e with
  | .const ``True _ => true
  | _ => false

/-- `False : Prop` literal? -/
private def isFalseProp (e : Expr) : Bool :=
  match e with
  | .const ``False _ => true
  | _ => false

/-! ### Statement-level renderer

`pyStmtPair` walks an expression of type `(Result α, ℕ)`. At each leaf
`(value, new_counter)` it emits `privjail.counter = new_counter` (only if
the counter changed) and then delegates to `pyStmtResult`, which emits
the success/error leaves via the supplied `ResultSink`:

* `.ret` (the default for top-level rule bodies): `return v` or raise the
  exception selected by validated `python_exception` metadata.
* `.assign name` (used when the rule body is inlined inside a composed
  `Program.letBind`): `name = v` and then control falls through to the
  next statement. Errors still `raise`, so Python exception propagation
  short-circuits the letBind chain naturally.

The counter is treated as global state on the Python side (the runtime
exposes it as `privjail.counter`); the rule snapshots it to a local
`c` at function entry so the body — which may reference `c`
repeatedly, e.g. `align=c` — is unaffected by the final update.
-/

/-- Where a Result.ok leaf should land: as a `return` (top-level rule
    bodies) or as an assignment to a name (rule bodies inlined inside a
    composed `Program.letBind`). -/
inductive ResultSink where
  | ret
  | assign : String → ResultSink
  deriving Inhabited

-- `renderRaisePythonException` lives inside the `pyStmtMatch` mutual
-- block below so it can recurse through statement-level matches in
-- `*ErrorKind`-style dispatchers.

/-- Emit the success leaf for the given `ResultSink` as a `PyStmt`. -/
def emitResultOkIR (sink : ResultSink) (v : PrivJail.Extractor.IR.PyExpr) :
    PrivJail.Extractor.IR.PyStmt :=
  match sink with
  | .ret         => .ret v
  | .assign name => .assign name v

/-- Delta-unfold `e` once if its head is a `@[python_unfold]` constant,
    matching `pyExprIR`'s own auto-unfold behaviour at the const-head
    site. Used by `pyStmtResult` / `pyStmtPair` so a matcher hidden
    inside an auto-unfolded helper (e.g. `addConstInt64OutSpec`,
    `ValueDomain.intMaxAbs?`) is exposed to the statement-level match
    lowering instead of being re-rendered as an expression-position
    `((lambda _m: …))(discr)` IIFE.

    Recursive `@[python_unfold]` decls are refused (the unfolded body
    still references the decl name); the original expression is
    returned unchanged so the existing pyExprIR safeguard fires. -/
partial def autoUnfoldOnce (e : Expr) : MetaM Expr := do
  let e ← instantiateMVars e.headBeta
  let (fn, _) := appFnArgs e
  if let .const n _ := fn then
    if isPythonUnfold (← getEnv) n then
      if let some body ← Lean.Meta.delta? e (fun m => m == n) (allowOpaque := false) then
        let body' := body.headBeta
        if body'.find? (fun e' => e'.isConstOf n) |>.isSome then
          return e
        return body'
  return e

mutual

/-- Lower a `Result.error` payload carrying `python_exception` metadata to a
    structured Python raise.

    If the payload is itself a `match` (typical for `*ErrorKind`-style
    dispatchers like `matMulAggErrorKind` / `sumRowsAggErrorKind`),
    lower the match as a statement that assigns to a fresh `_err`
    variable per arm and then `raise _err`, avoiding an
    expression-position IIFE. -/
partial def renderRaisePythonException
    (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String) (e : Expr)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM PrivJail.Extractor.IR.PyStmt := do
  let e ← autoUnfoldOnce e
  if let some matcher ← Meta.matchMatcherApp? e then
    let errName := freshName (assignedNames vars ++ slotNames ++ #[envVar])
      s!"_err{slotNames.size}"
    let assign ← pyStmtMatch vars envVar slotNames matcher "_e"
      (fun altVars altBody =>
        renderRaisePythonExceptionAs altVars envVar slotNames errName altBody Γ)
      Γ
    return assign.then (.raiseValue (.var errName))
  let (fn, args) := appFnArgs e
  if let some exc ← lowerPythonExceptionValue? vars envVar slotNames fn args Γ then
    return .raiseValue exc
  return .raiseValue (← pyExprIR vars envVar slotNames e Γ)

/-- Render a match arm whose body is itself a `*ErrorKind` payload,
    assigning the resulting exception expression to `errName` so the
    outer `raise errName` picks it up.  Recurses on nested matches. -/
partial def renderRaisePythonExceptionAs
    (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String) (errName : String) (body : Expr)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM PrivJail.Extractor.IR.PyStmt := do
  let body ← autoUnfoldOnce body
  if let some matcher ← Meta.matchMatcherApp? body then
    return ← pyStmtMatch vars envVar slotNames matcher "_e"
      (fun innerVars innerBody =>
        renderRaisePythonExceptionAs innerVars envVar slotNames errName innerBody Γ)
      Γ
  let (fn, args) := appFnArgs body
  if let some exc ← lowerPythonExceptionValue? vars envVar slotNames fn args Γ then
    return .assign errName exc
  return .assign errName (← pyExprIR vars envVar slotNames body Γ)

/-- Shared statement-level matcher lowering.

    Used by `pyStmtResult` / `pyStmtPair` / `pyStmtValueAssign` so the
    three renderers agree on:

    * hoisting matcher-shaped or string-long discriminands to fresh
      `_t{N}{tmpSuffix}` locals (matcher discriminands go through
      `pyStmtValueAssign` for structure-preserving lowering);
    * fail-closed `case` pattern recovery via
      `nestedPatToPythonCase?` / `nestedPatsToPythonCaseMulti?`;
    * binding alt fields with the right `fvar → name` map for the body
      renderer.

    Only the alt body lowering differs between the three sites; that
    work is delegated to `renderAlt`. -/
partial def pyStmtMatch
    (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String)
    (matcher : Lean.Meta.MatcherApp) (tmpSuffix : String)
    (renderAlt : Std.HashMap FVarId String → Expr →
                 MetaM PrivJail.Extractor.IR.PyStmt)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM PrivJail.Extractor.IR.PyStmt := do
  let numDiscrs := matcher.discrs.size
  if numDiscrs == 0 then
    throwError "pyStmtMatch: matcher `{matcher.matcherName}` has no discriminants"
  let mut hoistPrefix : PrivJail.Extractor.IR.PyStmt := .skip
  let mut hoistCount : Nat := 0
  let mut discrExprs : Array PrivJail.Extractor.IR.PyExpr := #[]
  let mut reservedNames := assignedNames vars ++ slotNames ++ #[envVar]
  for d in matcher.discrs do
    let dUnfolded ← autoUnfoldOnce d
    if (← Meta.matchMatcherApp? dUnfolded).isSome then
      let tmp := freshName reservedNames
        s!"_t{slotNames.size + hoistCount}{tmpSuffix}"
      reservedNames := reservedNames.push tmp
      let valStmt ← pyStmtValueAssign vars envVar slotNames tmp dUnfolded Γ
      hoistPrefix := hoistPrefix.then valStmt
      hoistCount := hoistCount + 1
      discrExprs := discrExprs.push (.var tmp)
      continue
    let dIR ← pyExprIR vars envVar slotNames d Γ
    let dStr := PrivJail.Extractor.IR.Print.expr dIR
    if dStr.length > 120 then
      let tmp := freshName reservedNames
        s!"_t{slotNames.size + hoistCount}{tmpSuffix}"
      reservedNames := reservedNames.push tmp
      -- Keep the structured IR for the assign value so `collectOuterLets`
      -- (in `Print.stmt`) can hoist any expression-position lets out of
      -- the rendered discriminand.
      hoistPrefix := hoistPrefix.then (.assign tmp dIR)
      hoistCount := hoistCount + 1
      discrExprs := discrExprs.push (.var tmp)
    else
      discrExprs := discrExprs.push dIR
  let discrExpr :=
    if numDiscrs == 1 then discrExprs[0]!
    else PrivJail.Extractor.IR.PyExpr.tuple discrExprs
  let nestedPats? ← do
    if numDiscrs == 1 then
      let some pats ← matcherAltNestedPats? matcher | pure none
      let firstDiscrExpr ← whnf matcher.discrs[0]!
      let firstDiscrType ← whnf (← inferType firstDiscrExpr)
      let indexHead? : Option Name :=
        firstDiscrType.getAppArgs[0]? >>= fun a => a.getAppFn.constName?
      pure (some (← pats.mapM (·.toRuntimePat indexHead?)))
    else pure none
  let nestedPatsMulti? ← do
    if numDiscrs > 1 then
      let some allPats ← matcherAltNestedPatsMulti? matcher | pure none
      let mut indexHeads : Array (Option Name) := #[]
      for d in matcher.discrs do
        let dExpr ← whnf d
        let dType ← whnf (← inferType dExpr)
        let h : Option Name :=
          dType.getAppArgs[0]? >>= fun a => a.getAppFn.constName?
        indexHeads := indexHeads.push h
      let mut runtimePats : Array (Array RuntimePat) := #[]
      for pats in allPats do
        if pats.size != indexHeads.size then
          throwError
            "pyStmtMatch: recovered {pats.size} patterns for \
             {indexHeads.size} discriminants"
        let mut row : Array RuntimePat := #[]
        for j in [:pats.size] do
          row := row.push (← pats[j]!.toRuntimePat (indexHeads[j]?.bind id))
        runtimePats := runtimePats.push row
      pure (some runtimePats)
    else pure none
  if numDiscrs == 1 && nestedPats?.isNone then
    throwError
      "pyStmtMatch: could not recover equation patterns for matcher \
       `{matcher.matcherName}` (single discriminant, {matcher.alts.size} alternatives)"
  if numDiscrs > 1 && nestedPatsMulti?.isNone then
    throwError
      "pyStmtMatch: could not recover equation patterns for matcher \
       `{matcher.matcherName}` ({numDiscrs} discriminants, \
       {matcher.alts.size} alternatives)"
  let mut cases : Array
      (String × Option PrivJail.Extractor.IR.PyExpr ×
        PrivJail.Extractor.IR.PyStmt) := #[]
  let altsTotal := matcher.alts.size
  for h : i in [:matcher.alts.size] do
    let alt := matcher.alts[i]
    let altReduced ← whnf alt
    let numFields := matcher.altInfos[i]!.numFields
    let (patStr, guard?, armStmt) ← withCollectedLambdasReserved altReduced
      (slotNames ++ #[envVar]) vars
      fun altNames altBody altVars => do
        let fieldNames := altNames.extract 0 numFields
        let reserved := assignedNames altVars ++ slotNames ++ #[envVar]
        let isWildcard : Bool :=
          match nestedPats? with
          | some pats =>
              if h : i < pats.size then
                match pats[i]'h with | .wild => true | _ => false
              else false
          | none =>
            match nestedPatsMulti? with
            | some allPats =>
              if h : i < allPats.size then
                  (allPats[i]'h).all
                    (fun p => match p with | .wild => true | _ => false)
                else false
            | none => false
        if isWildcard && i + 1 != altsTotal then
          throwError
            "pyStmtMatch: recovered a catch-all pattern before the final \
             alternative for matcher `{matcher.matcherName}` (alternative \
             {i + 1}/{altsTotal}); refusing constructor-order guessing"
        let (patStr, guard?) ←
          if isWildcard then
            match fieldNames.toList with
            | [] => pure ("_", none)
            | [x] => pure (x, none)
            | xs =>
                if numDiscrs == xs.length then
                  pure ("(" ++ String.intercalate ", " xs ++ ")", none)
                else
                  throwError
                    "pyStmtMatch: catch-all alternative {i} of \
                     `{matcher.matcherName}` has {xs.length} binders for \
                     {numDiscrs} discriminants"
          else
            match nestedPats?, nestedPatsMulti? with
            | some pats, _ =>
                let some pat := pats[i]? |
                  throwError
                    "pyStmtMatch: missing recovered pattern {i} for \
                     `{matcher.matcherName}`"
                let some rendered :=
                    nestedPatToPythonCase? reserved fieldNames pat |
                  throwError
                    "pyStmtMatch: cannot render recovered pattern \
                     `{pat.toString}` for matcher `{matcher.matcherName}` \
                     alternative {i}; constructor metadata or binder \
                     structure is incomplete"
                pure rendered
            | _, some allPats =>
                let some pats := allPats[i]? |
                  throwError
                    "pyStmtMatch: missing recovered pattern tuple {i} for \
                     `{matcher.matcherName}`"
                let some rendered :=
                    nestedPatsToPythonCaseMulti? reserved fieldNames pats |
                  throwError
                    "pyStmtMatch: cannot render recovered multi-pattern for \
                     matcher `{matcher.matcherName}` alternative {i}; \
                     constructor metadata or binder structure is incomplete"
                pure rendered
            | none, none =>
                throwError "pyStmtMatch: internal missing matcher pattern recovery"
        let armStmt ← renderAlt altVars altBody
        pure (patStr, guard?, armStmt)
    cases := cases.push (patStr, guard?.map .raw, armStmt)
  return hoistPrefix.then (.matchCase discrExpr cases)

partial def pyStmtResult (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String) (sink : ResultSink)
    (e : Expr)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM PrivJail.Extractor.IR.PyStmt := do
  let e ← autoUnfoldOnce e
  if let some matcher ← Meta.matchMatcherApp? e then
    return ← pyStmtMatch vars envVar slotNames matcher ""
      (fun altVars altBody => pyStmtResult altVars envVar slotNames sink altBody Γ) Γ
  let (fn, args) := appFnArgs e
  if (isConst fn ``dite || isConst fn ``ite) && args.size >= 5 then
    let condExpr := args[1]!.headBeta
    let thenArm ← instantiateMVars (args[3]!.headBeta)
    let elseArm ← instantiateMVars (args[4]!.headBeta)
    if isTrueProp condExpr then
      return ← withCollectedLambdas thenArm #[] vars
        fun _ thenBody thenVars =>
          pyStmtResult thenVars envVar slotNames sink thenBody Γ
    if isFalseProp condExpr then
      return ← withCollectedLambdas elseArm #[] vars
        fun _ elseBody elseVars =>
          pyStmtResult elseVars envVar slotNames sink elseBody Γ
    let cond ← pyExprIR vars envVar slotNames condExpr Γ
    let Γthen := PrivJail.Extractor.IR.AssumptionSet.assumeTrue cond Γ
    let Γelse := PrivJail.Extractor.IR.AssumptionSet.assumeFalse cond Γ
    let thenStmt ← withCollectedLambdas thenArm #[] vars
      fun _ thenBody thenVars =>
        pyStmtResult thenVars envVar slotNames sink thenBody Γthen
    let elseStmt ← withCollectedLambdas elseArm #[] vars
      fun _ elseBody elseVars =>
        pyStmtResult elseVars envVar slotNames sink elseBody Γelse
    return .ifElse cond thenStmt elseStmt
  if let .letE n ty value body _ := e then
    if ← Meta.isProp ty then
      return ← pyStmtResult vars envVar slotNames sink (body.instantiate1 value) Γ
    return ← withLocalDecl n .default ty fun x => do
      let varName := freshBinderName vars (slotNames ++ #[envVar]) n
      let vars' := vars.insert x.fvarId! varName
      let rest ← pyStmtResult vars' envVar slotNames sink (body.instantiate1 x) Γ
      let valueRed ← instantiateMVars value.headBeta
      if (← Meta.matchMatcherApp? valueRed).isSome then
        let valStmt ← pyStmtResult vars envVar slotNames
                                     (.assign varName) valueRed Γ
        pure (PrivJail.Extractor.IR.PyStmt.then valStmt rest)
      else
        let val ← pyExprIR vars envVar slotNames valueRed Γ
        pure (PrivJail.Extractor.IR.PyStmt.then
                (.assign varName val) rest)
  if isConst fn `PrivJail.Result.ok then
    let v ← pyExprIR vars envVar slotNames args.back! Γ
    return emitResultOkIR sink v
  if isConst fn `PrivJail.Result.error then
    return ← renderRaisePythonException vars envVar slotNames args.back! Γ
  let v ← pyExprIR vars envVar slotNames e Γ
  return emitResultOkIR sink v

partial def pyStmtPair (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String) (sink : ResultSink)
    (counterName : String) (e : Expr)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM PrivJail.Extractor.IR.PyStmt := do
  let e ← autoUnfoldOnce e
  if let some matcher ← Meta.matchMatcherApp? e then
    return ← pyStmtMatch vars envVar slotNames matcher ""
      (fun altVars altBody =>
        pyStmtPair altVars envVar slotNames sink counterName altBody Γ) Γ
  let (fn, args) := appFnArgs e
  if (isConst fn ``dite || isConst fn ``ite) && args.size >= 5 then
    let cond ← pyExprIR vars envVar slotNames args[1]! Γ
    let thenArm ← instantiateMVars (args[3]!.headBeta)
    let elseArm ← instantiateMVars (args[4]!.headBeta)
    let Γthen := PrivJail.Extractor.IR.AssumptionSet.assumeTrue cond Γ
    let Γelse := PrivJail.Extractor.IR.AssumptionSet.assumeFalse cond Γ
    let thenStmt ← withCollectedLambdas thenArm #[] vars
      fun _ thenBody thenVars =>
        pyStmtPair thenVars envVar slotNames sink counterName thenBody Γthen
    let elseStmt ← withCollectedLambdas elseArm #[] vars
      fun _ elseBody elseVars =>
        pyStmtPair elseVars envVar slotNames sink counterName elseBody Γelse
    return .ifElse cond thenStmt elseStmt
  if let .letE n ty value body _ := e then
    if ← Meta.isProp ty then
      return ← pyStmtPair vars envVar slotNames sink counterName
        (body.instantiate1 value) Γ
    return ← withLocalDecl n .default ty fun x => do
      let varName := freshBinderName vars (slotNames ++ #[envVar, counterName]) n
      let vars' := vars.insert x.fvarId! varName
      let rest ← pyStmtPair vars' envVar slotNames sink counterName (body.instantiate1 x) Γ
      let valueRed ← instantiateMVars value.headBeta
      if (← Meta.matchMatcherApp? valueRed).isSome then
        let valStmt ← pyStmtResult vars envVar slotNames (.assign varName) valueRed Γ
        pure (PrivJail.Extractor.IR.PyStmt.then valStmt rest)
      else
        let val ← pyExprIR vars envVar slotNames valueRed Γ
        pure (PrivJail.Extractor.IR.PyStmt.then
                (.assign varName val) rest)
  if isConst fn ``Prod.mk && args.size == 4 then
    let resultExpr := args[2]!
    let counterExpr := args[3]!
    let counterExpr ← instantiateMVars counterExpr.headBeta
    let cntIR ← pyExprIR vars envVar slotNames counterExpr Γ
    let resultStmt ← pyStmtResult vars envVar slotNames sink resultExpr Γ
    match cntIR with
    | .var name =>
        if name == counterName then return resultStmt
    | _ => pure ()
    return PrivJail.Extractor.IR.PyStmt.then
             (.counterSet cntIR) resultStmt
  let v ← pyExprIR vars envVar slotNames e Γ
  return emitResultOkIR sink v

/-- Statement-lower an arbitrary value expression to assignments of
    `target = …`. Unlike `pyStmtResult` (which unwraps `Result.ok` and
    raises on `Result.error`), this preserves the expression value
    verbatim — `Result.ok x` becomes `target = ok(x)`, `Result.error e`
    becomes `target = error(e)` — so downstream callers can `match`
    on the result themselves.

    Used by the long-discriminand hoist in `pyStmtResult` / `pyStmtPair`:
    when the discriminand is itself a matcher (typically an auto-unfolded
    helper like `addConstInt64OutSpec` or `ValueDomain.intMaxAbs?`),
    routing it through this helper emits a structured Python `match`
    block assigning a fresh `_t{N}` local instead of an
    expression-position IIFE. -/
partial def pyStmtValueAssign
    (vars : Std.HashMap FVarId String) (envVar : String)
    (slotNames : Array String) (target : String) (e : Expr)
    (Γ : PrivJail.Extractor.IR.AssumptionSet) :
    MetaM PrivJail.Extractor.IR.PyStmt := do
  let e ← autoUnfoldOnce e
  if let some matcher ← Meta.matchMatcherApp? e then
    return ← pyStmtMatch vars envVar slotNames matcher "_d"
      (fun altVars altBody =>
        pyStmtValueAssign altVars envVar slotNames target altBody Γ) Γ
  let (fn, args) := appFnArgs e
  if (isConst fn ``dite || isConst fn ``ite) && args.size >= 5 then
    let condExpr := args[1]!.headBeta
    let thenArm ← instantiateMVars (args[3]!.headBeta)
    let elseArm ← instantiateMVars (args[4]!.headBeta)
    if isTrueProp condExpr then
      return ← withCollectedLambdas thenArm #[] vars
        fun _ thenBody thenVars =>
          pyStmtValueAssign thenVars envVar slotNames target thenBody Γ
    if isFalseProp condExpr then
      return ← withCollectedLambdas elseArm #[] vars
        fun _ elseBody elseVars =>
          pyStmtValueAssign elseVars envVar slotNames target elseBody Γ
    let cond ← pyExprIR vars envVar slotNames condExpr Γ
    let Γthen := PrivJail.Extractor.IR.AssumptionSet.assumeTrue cond Γ
    let Γelse := PrivJail.Extractor.IR.AssumptionSet.assumeFalse cond Γ
    let thenStmt ← withCollectedLambdas thenArm #[] vars
      fun _ thenBody thenVars =>
        pyStmtValueAssign thenVars envVar slotNames target thenBody Γthen
    let elseStmt ← withCollectedLambdas elseArm #[] vars
      fun _ elseBody elseVars =>
        pyStmtValueAssign elseVars envVar slotNames target elseBody Γelse
    return .ifElse cond thenStmt elseStmt
  if let .letE n ty value body _ := e then
    if ← Meta.isProp ty then
      return ← pyStmtValueAssign vars envVar slotNames target
        (body.instantiate1 value) Γ
    return ← withLocalDecl n .default ty fun x => do
      let varName := freshBinderName vars (slotNames ++ #[envVar, target]) n
      let vars' := vars.insert x.fvarId! varName
      let rest ← pyStmtValueAssign vars' envVar slotNames target (body.instantiate1 x) Γ
      let valueRed ← instantiateMVars value.headBeta
      let valueU ← autoUnfoldOnce valueRed
      if (← Meta.matchMatcherApp? valueU).isSome then
        let valStmt ← pyStmtValueAssign vars envVar slotNames varName valueU Γ
        pure (PrivJail.Extractor.IR.PyStmt.then valStmt rest)
      else
        let val ← pyExprIR vars envVar slotNames valueRed Γ
        pure (PrivJail.Extractor.IR.PyStmt.then
                (.assign varName val) rest)
  let v ← pyExprIR vars envVar slotNames e Γ
  return .assign target v

end

/-! ### Rule / Program extraction layer

The `Rule`/`Program`-specific rendering layer
(`renderRule`, `pyProgramStmt`, `renderRuleTerm`, `renderRuleBody`,
`renderMethodInsertion`, `renderFunctionInsertion`, and the
`#print_python_rule` elab) lives in
`PrivJail/Extractor/ProgramPython.lean`. The generic Expr → Python
core in this file is `Rule`/`Program` agnostic. -/

end PrivJail.Extractor.Python
