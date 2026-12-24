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
import PrivJail.Extractor.Python
import PrivJail.Extractor.Python.Numeric
import PrivJail.Extractor.Python.Runtime
import PrivJail.RuleInterface
import PrivJail.Program.Core

/-!
  Rule / Program extraction layer.

  Builds on the generic Lean→Python lowering in `PrivJail.Extractor.Python`
  (`pyExprIR`, `pyStmtPair`, `pyStmtResult`, …) to render verified `Rule`
  declarations and `Program.toRule`-derived rule bodies to Python source.

  This file lives separately from `PrivJail/Extractor/Python.lean`.
  The generic core is `Rule`/`Program` agnostic; this layer brings in
  the `PrivJail.Rule` / `PrivJail.Program` types and the
  `#print_python_rule` / template-fill helpers (`renderRuleBody`,
  `renderMethodInsertion`, `renderFunctionInsertion`) that the
  `Template.lean` directive expander consumes.
-/

open Lean Meta Elab Command Term

namespace PrivJail.Extractor.Python

open PrivJail.Extractor.Util

/-! ### Top-level: print a rule implementation -/

/-- Render a `Rule.impl` expression as a Python function definition.
    The counter is treated
    as `privjail.counter` (global module state) rather than a function
    parameter. Public method/property/function binding lives in the
    template's `@privjail:` directives; this function emits the bare
    Python definition only. -/
def renderRule (_declName? : Option Name) (ruleName : String) (arity : Nat)
    (applyExpr : Expr) : MetaM String := do
  unless isPythonIdentifier ruleName do
    throwError "invalid Python rule function name `{ruleName}`"
  let reduced ← withTransparency .default <| whnf applyExpr
  let slotNames := (List.range arity).toArray.map (fun i => s!"x{i}")
  -- CPS lambda collection: run the subsequent lowering inside the
  -- `withLocalDecl` scope established by the binders, so the body's
  -- fvars remain valid when `pyStmtPair` (and the matcher pipeline
  -- it transitively calls) traverses them. Collecting the body outside
  -- this scope would leave nested `@[python_unfold]` expressions with
  -- stale free variables (for example in `l1ClipRowsResult` and
  -- `shape2DFixedRecordParams?`).
  withCollectedLambdasReserved reduced slotNames {} fun names body vars => do
    if names.size != 2 then
      throwError "expected `fun env c => …` (2 binders) for Rule.impl; \
                  got {names.size}:\n{← ppExpr reduced}"
    let counterName := names[1]!
    let envName := names[0]!
    let body ← instantiateMVars body
    let header := s!"def {ruleName}({String.intercalate ", " slotNames.toList}):"
    let prologue := s!"    {counterName} = privjail.counter"
    let bodyStmt ← pyStmtPair vars envName slotNames .ret counterName body PrivJail.Extractor.IR.AssumptionSet.empty
    let bodyStr := PrivJail.Extractor.IR.Print.stmt "    " bodyStmt
    let bodyWithPrologue :=
      if bodyStmt.referencesVar counterName then
        s!"{prologue}\n{bodyStr}"
      else
        bodyStr
    return s!"{header}\n{bodyWithPrologue}"

/-- Count constructor depth of `List.cons … (List.cons … List.nil)`. -/
private partial def countListLength : Expr → Nat
  | e =>
    let (fn, args) := appFnArgs e
    if isConst fn ``List.cons && args.size > 2 then
      match args[2]? with
      | some tail => 1 + countListLength tail
      | none => 0
    else
      0

/-- Resolve a rule-shaped term to its executable implementation
    (`Rule.impl`) plus the Python arity. Only `PrivJail.Rule inTys outTy`
    is accepted, which statically bundles the runtime function with a
    `Nonempty (RuleSoundness …)` proof — so anything that reaches the
    Python output is statically guaranteed to be sound.

    Bare `RuleImpl` extraction is **rejected**: a `RuleImpl`
    carries no soundness witness in its type, which would let an
    unsound function escape into the Python module. Use
    `Program.toRule` to recover the boundary.

    Returns `none` if the term's type isn't `PrivJail.Rule`; every public
    caller treats that result as a hard extraction error. -/
private def tryRuleApply (rule : Expr) : MetaM (Option (Expr × Nat)) := do
  let ty ← inferType rule
  let (fn, args) := appFnArgs ty
  let mkApplyExpr ←
    if isConst fn ``PrivJail.Rule then
      pure fun r => mkAppM ``PrivJail.Rule.impl #[r]
    else
      return none
  let inTysExpr := args[0]!
  let inTysList ← whnf inTysExpr
  let arity := countListLength inTysList
  let applyExpr ← mkApplyExpr rule
  return some (applyExpr, arity)

/-! ### Composed-rule Program walker

A `Rule` produced by `Program.toRule` has body
`fun env c => Program.eval env c <prog>`, which `whnf` alone cannot
reduce past `Program.eval`'s outer call (its recursor only fires once
the Program scrutinee is a literal ctor, and `whnf` does not push
through the def in our typical setup).

We render such rules by walking the reference-normal `Program` AST
directly and emitting Python statements per ctor. Only `letBind`
introduces a temporary; structural refs lower directly to existing
slot names. The leaf result is delivered via the `ResultSink` that the
surrounding rendering passes in:
`.ret` for the top-level body, `.assign name` when the program sits
inside a composed `.letBind`. Unsupported `Program` constructors are
hard errors — never emit half-rendered Python. -/

/-- Walk an `Args Γ inTys` expression and translate each ref to the
    corresponding outer slot name. Used to render `Program.rule r args`
    by mapping the inner rule's slot 0/1/… to the outer Program env. -/
private partial def argsToSlots
    (argsExpr : Expr) (slotNames : Array String) : MetaM (Array String) := do
  let argsExpr ← whnf argsExpr
  let (fn, args) := appFnArgs argsExpr
  if isConst fn ``PrivJail.Args.nil then
    return #[]
  if isConst fn ``PrivJail.Args.cons then
    -- Args.cons {Γ} {ty} {tys} (ref : Ref Γ ty) (rest : Args Γ tys)
    let refExpr := args[3]!
    let rest := args[4]!
    let depth ← refDepth refExpr
    let some name := slotNames[depth]? |
      throwError
        "argsToSlots: reference depth {depth} has no Program input slot \
         (available slots: {slotNames.size}) while lowering `{← ppExpr argsExpr}`"
    let restSlots ← argsToSlots rest slotNames
    return #[name] ++ restSlots
  throwError "argsToSlots: unsupported `Args` constructor `{fn}`"

private def programSlot (where_ : String) (slotNames : Array String)
    (depth : Nat) : MetaM String :=
  match slotNames[depth]? with
  | some name => pure name
  | none =>
      throwError
        "pyProgramStmt({where_}): reference depth {depth} has no Program \
         slot (available slots: {slotNames.size})"

/-- Walk a closed `Program Γ ty` literal and emit Python statements at
    the given indent. The final value is delivered via `sink`. -/
partial def pyProgramStmt
    (vars : Std.HashMap FVarId String) (slotNames : Array String)
    (sink : ResultSink) (counterName : String)
    (prog : Expr) : MetaM PrivJail.Extractor.IR.PyStmt := do
  let prog ← whnf prog
  let (fn, args) := appFnArgs prog
  -- Program.var Γ ty ref
  if isConst fn ``PrivJail.Program.var then
    let refExpr := args[2]!
    let depth ← refDepth refExpr
    let name ← programSlot "var" slotNames depth
    return emitResultOkIR sink (.var name)
  -- Program.pubLit Γ α v
  if isConst fn ``PrivJail.Program.pubLit then
    let v := args[2]!
    let vIR ← pyExprIR vars "<env>" slotNames v PrivJail.Extractor.IR.AssumptionSet.empty
    return emitResultOkIR sink vIR
  -- Program.letBind Γ ty₁ ty₂ p body
  if isConst fn ``PrivJail.Program.letBind then
    let p := args[3]!
    let body := args[4]!
    let bindName := freshName (assignedNames vars ++ slotNames)
      s!"_lb{slotNames.size}"
    let pStmt ← pyProgramStmt vars slotNames (.assign bindName)
                                counterName p
    let bodyStmt ← pyProgramStmt vars (#[bindName] ++ slotNames) sink
                                  counterName body
    return PrivJail.Extractor.IR.PyStmt.then pStmt bodyStmt
  -- Program.rule Γ inTys outTy r args
  if isConst fn ``PrivJail.Program.rule then
    let ruleExpr := args[3]!
    let argsExpr := args[4]!
    let ruleSlots ← argsToSlots argsExpr slotNames
    let some (ruleApply, _arity) ← tryRuleApply ruleExpr |
      throwError "pyProgramStmt(.rule): not a Rule"
    let reduced ← withTransparency .default <| whnf ruleApply
    -- CPS lambda collection: keep the rule's `env`/`c` binders' scope
    -- open through the entire body render, so nested `@[python_unfold]`
    -- re-entry into the matcher pipeline can resolve them as live fvars
    -- (cf. `renderRule` / `renderRuleBody`).
    -- The nested rule's `env`/counter binders are interpreted against
    -- `ruleSlots` and the enclosing `counterName`. Any other live fvars
    -- remain lexical captures of a specialized enclosing Program.
    match reduced with
    | .lam envBinder envTy envBody _ =>
        withLocalDecl envBinder .default envTy fun envFVar => do
          let rest := envBody.instantiate1 envFVar
          match rest with
          | .lam counterBinder counterTy counterBody _ =>
              withLocalDecl counterBinder .default counterTy fun counterFVar => do
                let envName := freshName (assignedNames vars ++ slotNames)
                  (renderBinderName envBinder)
                let vars' := vars.insert envFVar.fvarId! envName
                let vars' := vars'.insert counterFVar.fvarId! counterName
                let body ← instantiateMVars (counterBody.instantiate1 counterFVar)
                let (bodyFn, bodyArgs) := appFnArgs body
                if isConst bodyFn ``PrivJail.Program.eval && bodyArgs.size >= 5 then
                  pyProgramStmt vars' ruleSlots sink counterName bodyArgs[4]!
                else
                  pyStmtPair vars' envName ruleSlots sink counterName body
                    PrivJail.Extractor.IR.AssumptionSet.empty
          | _ =>
              throwError "Program.rule: rule.impl must have a counter lambda"
    | _ =>
        throwError "Program.rule: rule.impl must have an environment lambda"
  -- Program.branch Γ ty cond thenP elseP
  else if isConst fn ``PrivJail.Program.branch then
    let condRef := args[2]!
    let thenP := args[3]!
    let elseP := args[4]!
    let depth ← refDepth condRef
    let condName ← programSlot "branch" slotNames depth
    let thenStmt ← pyProgramStmt vars slotNames sink counterName thenP
    let elseStmt ← pyProgramStmt vars slotNames sink counterName elseP
    return .ifElse (.var condName) thenStmt elseStmt
  -- Program.fst Γ ty₁ ty₂ pairRef
  else if isConst fn ``PrivJail.Program.fst then
    let pairRef := args[3]!
    let depth ← refDepth pairRef
    let pairName ← programSlot "fst" slotNames depth
    return emitResultOkIR sink (.subscript (.var pairName) (.raw "0"))
  -- Program.snd Γ ty₁ ty₂ pairRef
  else if isConst fn ``PrivJail.Program.snd then
    let pairRef := args[3]!
    let depth ← refDepth pairRef
    let pairName ← programSlot "snd" slotNames depth
    return emitResultOkIR sink (.subscript (.var pairName) (.raw "1"))
  -- Program.pair Γ ty₁ ty₂ left right
  else if isConst fn ``PrivJail.Program.pair then
    let leftRef := args[3]!
    let rightRef := args[4]!
    let leftDepth ← refDepth leftRef
    let rightDepth ← refDepth rightRef
    let leftName ← programSlot "pair.left" slotNames leftDepth
    let rightName ← programSlot "pair.right" slotNames rightDepth
    return emitResultOkIR sink (.tuple #[.var leftName, .var rightName])
  -- Program.listGet Γ a indexRef listRef
  else if isConst fn ``PrivJail.Program.listGet then
    let indexRef := args[2]!
    let listRef := args[3]!
    let indexDepth ← refDepth indexRef
    let listDepth ← refDepth listRef
    let indexName ← programSlot "listGet.index" slotNames indexDepth
    let listName ← programSlot "listGet.list" slotNames listDepth
    return emitResultOkIR sink (.subscript (.var listName) (.var indexName))
  else
    throwError "pyProgramStmt: unsupported `Program` constructor `{fn}`"

/-- Build a Python function name from a rule term. If the rule is a
    constant applied to literal arguments (e.g. `columnByIndexDataFrameRule 0`), the arg
    values are appended as suffixes (`colRule_0`). -/
private def ruleNameOf (rule : Expr) : MetaM String := do
  let (fn, args) := appFnArgs rule
  let base := match fn with
    | .const n _ => stripNamespace n
    | _ => "extracted_rule"
  let some declName := fn.constName? | return base
  if args.isEmpty then return base
  let info ← getConstInfo declName
  let mut tyW := info.type
  let mut parts : Array String := #[]
  for arg in args do
    tyW ← whnf tyW
    match tyW with
    | .forallE _ _ body bi =>
        if bi.isExplicit then
          let argReduced ← whnf arg
          let s : String ← match argReduced with
            | .lit (.natVal n) => pure (toString n)
            | _ => do let p ← ppExpr argReduced; pure p.pretty
          parts := parts.push (sanitizePyId s)
        tyW := body.instantiate1 arg
    | _ => pure ()
  if parts.isEmpty then return base
  return base ++ "_" ++ String.intercalate "_" parts.toList

/-- Render a rule term to Python source. Throws if the term isn't a
    `Rule`. -/
def renderRuleTerm (rule : Expr) : TermElabM String := do
  match ← tryRuleApply rule with
  | some (applyExpr, arity) =>
      let (fn, _) := appFnArgs rule
      renderRule fn.constName? (← ruleNameOf rule) arity applyExpr
  | none =>
      throwError "not a `Rule`: {← inferType rule}"

/-- `#print_python_rule term` — extracts and prints `term`'s rule body. -/
elab "#print_python_rule " t:term : command => do
  Command.liftTermElabM do
    let rule ← Term.elabTerm t none >>= instantiateMVars
    logInfo (← renderRuleTerm rule)

/-! ### Template fill-in: insert generated bodies into a hand-written `.py`

The user writes a Python module containing class declarations and
template directives (`# @privjail: …`) that name verified rules to
splice in. The extractor scans for those directives, renders the
matching rule's body using the template's parameter names, and
inserts the generated `def …:` block into the class body.

Result: a fully-typed `.py` file where the verified methods live
directly inside the class body — visible to mypy/pyright/etc.
-/

/-- Shims around Lean 4 v4.30+'s `String.{trim,drop,takeWhile,…}` which
    now return `String.Slice`. The rest of this section stays
    `String`-typed by materialising the slice via `String.Slice.copy`. -/
def strTrim (s : String) : String := String.Slice.copy s.trimAscii
def strTrimLeft (s : String) : String := String.Slice.copy s.trimAsciiStart
def strDrop (s : String) (n : Nat) : String := String.Slice.copy (s.drop n)
def strTake (s : String) (n : Nat) : String := String.Slice.copy (s.take n)
def strTakeWhile (s : String) (p : Char → Bool) : String :=
  String.Slice.copy (s.takeWhile p)

/-- Match a Python class header: `<indent>class <Name>[(bases)]:`. -/
def parseClassLine (line : String) : Option String := do
  let trim := strTrimLeft line
  unless trim.startsWith "class " do failure
  let afterKw := strDrop trim 6
  let name := strTakeWhile afterKw fun c => c != '(' && c != ':' && c != ' '
  if name.isEmpty then failure
  return name

structure RuleBodyRendering where
  source : String
  helperCalls : Array Name

/-- Lower and render only the body of a rule (no `def …:` header). The given
    `slotNames` are used in place of `x0, x1, …`, letting the caller
    line them up with template-provided parameter names. The output
    has zero leading indent on each line; the caller is expected to
    prepend the desired indent.

    `tryRuleApply` rejects bare `RuleImpl`; this entry point accepts
    `Rule` declarations only. -/
def renderRuleBodyWithHelpers (declName : Name) (slotNames : Array String) :
    MetaM RuleBodyRendering := do
  let some (applyExpr, _arity) ← tryRuleApply (Expr.const declName []) |
    throwError "`{declName}` is not a verified `Rule`"
  let reduced ← withTransparency .default <| whnf applyExpr
  -- Keep the `env` / counter binder scopes open through lowering so nested
  -- unfolds and matcher arms retain valid fvars.
  withCollectedLambdasReserved reduced slotNames {} fun names body vars => do
    if names.size != 2 then
      throwError "expected `fun env c => …` (2 binders) for `{declName}.impl`; \
                  got {names.size}"
    let counterName := names[1]!
    let envName := names[0]!
    let body ← instantiateMVars body
    let prologue := s!"{counterName} = privjail.counter"
    -- Composed-rule detection: `Program.toRule`-derived bodies reduce to
    -- `Program.eval Γ ty env c <prog>`. Hand off to `pyProgramStmt` so
    -- the Program AST is walked structurally instead of being printed
    -- as a literal `eval(env, c, …Program)` call.
    let (fn', args') := appFnArgs body
    if isConst fn' ``PrivJail.Program.eval && args'.size >= 5 then
      let prog := args'[4]!
      let bodyStmt ← pyProgramStmt vars slotNames .ret counterName prog
      let bodyStr := PrivJail.Extractor.IR.Print.stmt "" bodyStmt
      let source :=
        if bodyStmt.referencesVar counterName then
          s!"{prologue}\n{bodyStr}"
        else
          bodyStr
      return { source, helperCalls := bodyStmt.helperCalls }
    else
      let bodyStmt ← pyStmtPair vars envName slotNames .ret counterName body PrivJail.Extractor.IR.AssumptionSet.empty
      let bodyStr := PrivJail.Extractor.IR.Print.stmt "" bodyStmt
      let source :=
        if bodyStmt.referencesVar counterName then
          s!"{prologue}\n{bodyStr}"
        else
          bodyStr
      return { source, helperCalls := bodyStmt.helperCalls }

/-- Convenience entry point for commands and focused tests that only need
    rendered source. Template extraction uses
    `renderRuleBodyWithHelpers` so helper provenance remains structural. -/
def renderRuleBody (declName : Name) (slotNames : Array String) : MetaM String := do
  return (← renderRuleBodyWithHelpers declName slotNames).source

private structure PythonHelperRendering where
  source : String
  dependencies : Array Name

/-- Render a `@[python_helper]`-tagged Lean def as a Python module-
    level helper function:

        def _<name>(p0, p1, …):
            <body using pyExprIR>

    Called for each helper in the structural dependency closure selected by
    `fillTemplate`. -/
private def renderPythonHelperWithDependencies (declName : Name) :
    MetaM PythonHelperRendering := do
  let info ← getConstInfo declName
  let some value := info.value? |
    throwError "`@[python_helper]` def `{declName}` has no value (opaque or constructor)"
  let reduced ← withTransparency .default <| whnf value
  let helperName := pythonHelperName declName
  withCollectedLambdas reduced #[] {} fun names body vars => do
    let body ← instantiateMVars body
    let paramList := String.intercalate ", " names.toList
    let header := s!"def {helperName}({paramList}):"
    -- Statement-level lowering: matches / let-bindings in the helper
    -- body become real Python `match ... case ...:` / assignment
    -- statements instead of an expression-position lambda IIFE chain.
    -- The final value is captured in a fresh `_ret` local and
    -- returned, keeping generated helpers statement-oriented.
    let retName := freshName names "_ret"
    let bodyStmt ← pyStmtValueAssign vars "<env>" #[] retName body
                    PrivJail.Extractor.IR.AssumptionSet.empty
    let bodyStmtFull := bodyStmt.then (.ret (.var retName))
    let bodyStr := PrivJail.Extractor.IR.Print.stmt "    " bodyStmtFull
    return {
      source := s!"{header}\n{bodyStr}"
      dependencies := bodyStmtFull.helperCalls
    }

def renderPythonHelper (declName : Name) : MetaM String := do
  return (← renderPythonHelperWithDependencies declName).source

/-- Reject two fully-qualified Lean helpers that collapse to the same
    rendered module-level Python identifier. The lexicographically smallest
    colliding pair is reported, independent of extension iteration order. -/
private def validatePythonHelperNames (helpers : Array Name) : MetaM Unit := do
  let mut collision? : Option (String × String × String) := none
  for i in [:helpers.size] do
    for j in [i + 1 : helpers.size] do
      let a := helpers[i]!.toString
      let b := helpers[j]!.toString
      let renderedA := pythonHelperName helpers[i]!
      let renderedB := pythonHelperName helpers[j]!
      if renderedA == renderedB then
        let lo := if a < b then a else b
        let hi := if a < b then b else a
        let candidate := (renderedA, lo, hi)
        match collision? with
        | none => collision? := some candidate
        | some current =>
            let candidateKey := candidate.2.1 ++ "\n" ++ candidate.2.2
            let currentKey := current.2.1 ++ "\n" ++ current.2.2
            if candidateKey < currentKey then
              collision? := some candidate
  if let some (rendered, a, b) := collision? then
    throwError
      "Python helper name collision: `{a}` and `{b}` both render as \
       `{rendered}`. Rename one declaration; namespace stripping is not \
       allowed to select a winner."

/-- Render the structural transitive closure of `@[python_helper]` roots.
    Dependencies come only from `PyExpr.helperCall` nodes in lowered helper
    bodies; handwritten template text is intentionally not inspected. Output
    order is the lexicographic order of fully-qualified Lean names. Helper-name
    uniqueness is a module-wide annotation invariant, so collisions among all
    registered helpers are rejected before closure traversal. -/
def renderPythonHelpers (roots : Array Name) : MetaM String := do
  let env ← getEnv
  let helpers := (listPythonHelpers env).qsort
    (fun a b => a.toString < b.toString)
  validatePythonHelperNames helpers
  let mut selected : NameSet := {}
  for root in roots do
    unless isPythonHelper env root do
      throwError "structural helper dependency `{root}` is not registered with @[python_helper]"
    selected := selected.insert root
  let mut rendered : Array (Name × PythonHelperRendering) := #[]
  let mut renderedNames : NameSet := {}
  let mut changed := true
  while changed do
    changed := false
    for n in helpers do
      if selected.contains n && !renderedNames.contains n then
        let block ← renderPythonHelperWithDependencies n
        rendered := rendered.push (n, block)
        renderedNames := renderedNames.insert n
        for dep in block.dependencies do
          unless isPythonHelper env dep do
            throwError
              "helper `{n}` structurally calls `{dep}`, which is not registered with @[python_helper]"
          if !selected.contains dep then
            selected := selected.insert dep
        changed := true
  let mut blocks : Array String := #[]
  for n in helpers do
    if selected.contains n then
      let some (_, block) := rendered.find? (fun item => item.1 == n) |
        throwError "internal error: selected helper `{n}` was not rendered"
      blocks := blocks.push block.source
  if blocks.isEmpty then return ""
  return "\n\n" ++ String.intercalate "\n\n\n" blocks.toList ++ "\n"

/-- Walk a literal `List.cons …` / `List.nil` chain produced by Lean
    elaboration. Returns the element expressions in original order.
    Falls back to `[]` for any unrecognised head shape (the caller
    treats this as "no type info available" and skips annotations). -/
private partial def listLitExprs (e : Expr) : MetaM (List Expr) := do
  let e ← whnf e
  let (fn, args) := appFnArgs e
  if let some n := fn.constName? then
    if n == ``List.nil then return []
    if n == ``List.cons && args.size >= 3 then
      let rest ← listLitExprs args[2]!
      return args[1]! :: rest
  return []

/-- Map a Lean type appearing inside `CoreTy.pub α` to a Python type
    name. Falls back to `Any` for unrecognised carriers — the rule
    extractor never *requires* annotations, so an `Any` annotation is
    always sound. -/
private partial def pubTyToPyName (e : Expr) : MetaM String := do
  let e ← whnf e
  let (fn, args) := appFnArgs e
  let some name := fn.constName? | return "Any"
  if name == ``PrivJail.NDArrayFloat64LatticeProvenance then
    return "NDArrayFloat64LatticeProvenance"
  match name with
  | ``Nat    => return "int"
  | ``Int    => return "int"
  | ``Int64  => return "int"
  | ``UInt64 => return "int"
  | ``Bool   => return "__import__(\"builtins\").bool"
  | ``String => return "str"
  | ``Float  => return "float"
  | ``Option =>
      if args.size >= 1 then
        let elemName ← pubTyToPyName args.back!
        return s!"some[{elemName}] | none"
      return "some[Any] | none"
  | ``List   =>
      if args.size >= 1 then
        let elemName ← pubTyToPyName args.back!
        return s!"list[{elemName}]"
      return "list"
  | ``RawNDArray => return "np.ndarray"
  | ``PrivJail.PrivDim => return "PrivDim"
  | ``PrivJail.NDArrayDomain => return "NDArrayDomain"
  | ``PrivJail.ValueDomain => return "ValueDomain"
  | ``PrivJail.AggBound => return "AggBound"
  | ``PrivJail.AggNDArrayLayout => return "flat"
  | ``PrivJail.AggSeriesLayout => return "flat | byValue"
  | ``PrivJail.AggDataFrameLayout => return "flat | byColumn"
  | ``PrivJail.DFPrivacyUnit => return "row | user"
  | _             => return "Any"

/-- Map a `CoreTy` expression to the Python class name that
    `CoreTy.denote` lands on at runtime. The mapping mirrors
    `CoreTy.denote` in `PrivJail/CoreTypes.lean` — keep them in sync
    when new `CoreTy` constructors are added. -/
private partial def coreTyToPyName (e : Expr) : MetaM String := do
  let e ← whnf e
  let (fn, args) := appFnArgs e
  let some name := fn.constName? | return "Any"
  match name with
  | ``CoreTy.privNat             => return "PrivInt"
  | ``CoreTy.privInt             => return "PrivInt"
  | ``CoreTy.privFloat           => return "PrivFloat"
  | ``CoreTy.privDimInt          => return "PrivDimInt"
  | ``CoreTy.privNDArray         => return "PrivNDArray"
  | ``CoreTy.privSeries          => return "PrivSeries"
  | ``CoreTy.privDataFrame       => return "PrivDataFrame"
  | ``CoreTy.privAggNDArray      => return "PrivAggNDArray"
  | ``CoreTy.privAggSeries       => return "PrivAggSeries"
  | ``CoreTy.privAggDataFrame    => return "PrivAggDataFrame"
  | ``CoreTy.pub                 =>
      if args.size >= 1 then return ← pubTyToPyName args.back!
      return "Any"
  | ``CoreTy.pair                =>
      if args.size >= 2 then
        let a ← coreTyToPyName args[0]!
        let b ← coreTyToPyName args[1]!
        return s!"tuple[{a}, {b}]"
      return "tuple"
  | ``CoreTy.list                =>
      if args.size >= 1 then
        let a ← coreTyToPyName args.back!
        return s!"list[{a}]"
      return "list"
  | _ => return "Any"

/-- Extract `(inputTypeList, outputType)` from `Rule [...] _`-typed
    declarations. Returns `none` when the type is not a `Rule`. -/
private def ruleSignature? (declName : Name) :
    MetaM (Option (List Expr × Expr)) := do
  let ty ← inferType (.const declName [])
  let ty ← whnf ty
  let (fn, args) := appFnArgs ty
  if isConst fn ``PrivJail.Rule && args.size >= 2 then
    let inputs ← listLitExprs args[0]!
    return some (inputs, args[1]!)
  return none

private def pyTupleExpr (xs : Array String) : String :=
  match xs.toList with
  | [] => "()"
  | [x] => s!"({x},)"
  | xs => s!"({String.intercalate ", " xs})"

private def appendBodyLines
    (lines : Array String) (indent : String) (body : String) :
    Array String :=
  body.splitOn "\n" |>.foldl
    (fun acc bl => acc.push (if bl.isEmpty then "" else indent ++ bl))
    lines

private def validatePostHook (postHook : Option String) : MetaM Unit :=
  match postHook with
  | none => pure ()
  | some hook =>
      unless isPythonQualifiedName hook do
        throwError "invalid Python post-rule hook name `{hook}`"

structure TemplateInsertion where
  lines : Array String
  helperCalls : Array Name

/-- Render one method definition for insertion into a class body. The
    method indent is the class body indent (typically 4 spaces). Slot
    names are `self, x1, x2, …`; type annotations are derived from
    the rule's `Rule [...] _` signature when possible (egrpc prep)
    and fall back to the un-annotated form on unknown shapes.

    `isProperty := true` emits a `@property` decorator and rejects
    any rule with non-self arguments (Python `@property` getters take
    only `self`). -/
def renderMethodInsertion
    (mth : String) (declName : Name) (methodIndent : String)
    (isProperty : Bool := false)
    (postHook : Option String := none)
    (emitEgrpc : Bool := false) :
    MetaM TemplateInsertion := do
  unless isPythonIdentifier mth do
    throwError "invalid Python method name `{mth}`"
  validatePostHook postHook
  let arity ← (do
    let some (_, a) ← tryRuleApply (Expr.const declName []) | pure 0
    pure a)
  if isProperty && arity != 1 then
    throwError "`def_property \"{mth}\" {declName}`: properties take only \
                `self`, but the rule has arity {arity}"
  let extraSlots := (List.range (arity - 1)).toArray.map (fun i => s!"x{i+1}")
  let slots := #["self"] ++ extraSlots
  let body ← renderRuleBodyWithHelpers declName slots
  let bodyIndent := methodIndent ++ "    "
  let mut lines : Array String := #[]
  let provenance := if isProperty then "def_property" else "def_method"
  lines := #[s!"{methodIndent}# auto-generated from `{declName}` (template `@privjail: {provenance}`)"]
  if isProperty then
    lines := lines.push s!"{methodIndent}{if emitEgrpc then "@egrpc.property" else "@property"}"
  else if emitEgrpc then
    lines := lines.push s!"{methodIndent}@egrpc.method"
  -- Best-effort type annotations: emit `def m(self, x1: T1, x2: T2,
  -- …) -> R:` when the rule's `Rule [...] _` signature reveals
  -- concrete `CoreTy`s; fall back to the un-annotated form on any
  -- unknown shape.
  let sigOpt ← ruleSignature? declName
  let signatureLine ← match sigOpt with
    | some (inputs, outTy) =>
        if inputs.length != arity then
          pure s!"{methodIndent}def {mth}({String.intercalate ", " slots.toList}):"
        else do
          let inputsArr := inputs.toArray
          let mut paramStrs : Array String := #["self"]
          for i in [1:arity] do
            match inputsArr[i]? with
            | some tyExpr =>
                let tyName ← coreTyToPyName tyExpr
                paramStrs := paramStrs.push s!"x{i}: {tyName}"
            | none =>
                paramStrs := paramStrs.push s!"x{i}"
          let retName ← coreTyToPyName outTy
          pure s!"{methodIndent}def {mth}({String.intercalate ", " paramStrs.toList}) -> {retName}:"
    | none =>
        pure s!"{methodIndent}def {mth}({String.intercalate ", " slots.toList}):"
  lines := lines.push signatureLine
  match postHook with
  | none =>
      lines := appendBodyLines lines bodyIndent body.source
  | some hook =>
      lines := lines.push s!"{bodyIndent}def __rule():"
      lines := appendBodyLines lines (bodyIndent ++ "    ") body.source
      let kind := if isProperty then "property" else "method"
      lines := lines.push
        s!"{bodyIndent}return {hook}(__rule(), inputs={pyTupleExpr slots}, rule=\"{declName}\", kind=\"{kind}\")"
  return { lines, helperCalls := body.helperCalls }

/-- Render one top-level function definition. The `defIndent` is
    typically `""` (module-level). Slot names are `x1, x2, …` —
    no `self`. -/
def renderFunctionInsertion
    (fn : String) (declName : Name) (defIndent : String)
    (postHook : Option String := none)
    (emitEgrpc : Bool := false) :
    MetaM TemplateInsertion := do
  unless isPythonIdentifier fn do
    throwError "invalid Python function name `{fn}`"
  validatePostHook postHook
  let arity ← (do
    let some (_, a) ← tryRuleApply (Expr.const declName []) | pure 0
    pure a)
  let slots := (List.range arity).toArray.map (fun i => s!"x{i+1}")
  let body ← renderRuleBodyWithHelpers declName slots
  let bodyIndent := defIndent ++ "    "
  let mut lines : Array String :=
    #[s!"{defIndent}# auto-generated from `{declName}` (template `@privjail: def_function`)"]
  if emitEgrpc then
    lines := lines.push s!"{defIndent}@egrpc.function"
  let sigOpt ← ruleSignature? declName
  let signatureLine ← match sigOpt with
    | some (inputs, outTy) =>
        if inputs.length != arity then
          pure s!"{defIndent}def {fn}({String.intercalate ", " slots.toList}):"
        else do
          let inputsArr := inputs.toArray
          let mut paramStrs : Array String := #[]
          for i in [0:arity] do
            match inputsArr[i]? with
            | some tyExpr =>
                let tyName ← coreTyToPyName tyExpr
                paramStrs := paramStrs.push s!"x{i+1}: {tyName}"
            | none =>
                paramStrs := paramStrs.push s!"x{i+1}"
          let retName ← coreTyToPyName outTy
          pure s!"{defIndent}def {fn}({String.intercalate ", " paramStrs.toList}) -> {retName}:"
    | none =>
        pure s!"{defIndent}def {fn}({String.intercalate ", " slots.toList}):"
  lines := lines.push signatureLine
  match postHook with
  | none =>
      lines := appendBodyLines lines bodyIndent body.source
  | some hook =>
      lines := lines.push s!"{bodyIndent}def __rule():"
      lines := appendBodyLines lines (bodyIndent ++ "    ") body.source
      lines := lines.push
        s!"{bodyIndent}return {hook}(__rule(), inputs={pyTupleExpr slots}, rule=\"{declName}\", kind=\"function\")"
  return { lines, helperCalls := body.helperCalls }

end PrivJail.Extractor.Python
