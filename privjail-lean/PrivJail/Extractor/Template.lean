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
import PrivJail.Extractor.ProgramPython

/-!
  Template directive layer.

  `# @privjail: <kind> <args>` comment lines in the template let the
  template author declare which verified methods and functions to
  generate. Supported directives are `def_method`, `def_property`, and
  `def_function`; each expands to a verified Python definition at the
  directive's location.

  This file lives separately from the extractor's rule-rendering
  layer: `Python.lean` is the generic Expr → PyExpr/PyStmt core;
  `ProgramPython.lean` brings in `Rule`/`Program` and exposes
  `render*Insertion` / `renderRuleTerm`, which this file consumes to
  expand template directives.
-/

open Lean Meta Elab Command

namespace PrivJail.Extractor.Python

/-! ### Template directives

The directive grammar is deliberately line-oriented:

```
# @privjail: def_method "name" ruleName [egrpc] [hook=postHook]
# @privjail: def_function "name" ruleName [egrpc] [hook=postHook]
```

`ruleName` is resolved as a Lean global constant; the extractor rejects
anything that isn't a `Rule` (via `tryRuleApply`). Directive kinds share
the same one-line scanner and argument grammar. -/

/-- Parse a single template directive line. Returns
    `(indent, kind, args)` where `indent` is the leading whitespace,
    `kind` is the directive name (e.g. `"def_method"`), and `args` is
    the remaining text after `kind`. -/
private def parseDirective (line : String) :
    Option (String × String × String) := do
  let trim := strTrimLeft line
  let pref := "# @privjail:"
  unless trim.startsWith pref do failure
  let indent := strTake line (line.length - trim.length)
  let rest := strTrim (strDrop trim pref.length)
  let parts := rest.splitOn " "
  if parts.length < 1 then failure
  let kind := strTrim parts[0]!
  let args := strTrim (String.intercalate " " (parts.drop 1))
  return (indent, kind, args)

private structure InsertionOptions where
  hook : Option String := none
  egrpc : Bool := false

private def parseInsertionOptions : List String → Option InsertionOptions
  | [] => some {}
  | tok :: rest => do
      let opts ← parseInsertionOptions rest
      if tok == "egrpc" || tok == "egrpc=true" then
        return { opts with egrpc := true }
      else if tok == "egrpc=false" then
        return { opts with egrpc := false }
      else if tok.startsWith "hook=" then
        if opts.hook.isSome then failure
        let hook := strDrop tok "hook=".length
        if hook.isEmpty then failure
        return { opts with hook := some hook }
      else
        failure

/-- Parse insertion arguments:
    `"name" ruleName [egrpc] [hook=postHook]`.
    Returns `(methodOrFunctionName, ruleName, options)`. -/
private def parseDefMethodArgs (s : String) :
    Option (String × String × InsertionOptions) := do
  let trimmed := strTrim s
  unless trimmed.startsWith "\"" do failure
  let afterOpen := strDrop trimmed 1
  let parts := afterOpen.splitOn "\""
  if parts.length < 2 then failure
  let methodName := parts[0]!
  let rest := strTrim (String.intercalate "\"" (parts.drop 1))
  let tokens := rest.splitOn " " |>.filter (fun t => !(strTrim t).isEmpty)
  let ruleName ← tokens[0]?
  if ruleName.isEmpty then failure
  let opts ← parseInsertionOptions (tokens.drop 1)
  return (methodName, ruleName, opts)

/-- Resolve a dotted identifier string (e.g. `"PrivJail.sumInt64SeriesRule"`
    or just `"sumInt64SeriesRule"`) into a Lean `Name`. Unqualified names
    are tried first under `PrivJail` and then as-is. -/
private def resolveRuleDeclName (s : String) : MetaM Name := do
  let mkDottedName (str : String) : Name :=
    let parts := str.splitOn "."
    parts.foldl (fun acc p => Name.mkStr acc p) Name.anonymous
  let asGiven := mkDottedName s
  let env ← getEnv
  if !s.contains '.' then
    let qualified := Name.mkStr2 "PrivJail" s
    if env.contains qualified then return qualified
  if env.contains asGiven then return asGiven
  throwError "template directive references unknown declaration `{s}`"

/-- Walk `tmpl`. For each `class X:` block, emit the template as-is and
    expand `# @privjail: …` directives in place into verified method
    bodies. The template directive set is the single source of truth
    for Python API binding. -/
def fillTemplate (tmpl : String) : MetaM String := do
  let lines := (tmpl.splitOn "\n").toArray
  let mut output : Array String := #[]
  let mut helperRoots : Array Name := #[]
  let mut pendingClass : Option String := none
  for line in lines do
    let isBlank := strTrim line == ""
    let isTopLevel := !isBlank && !line.startsWith " " && !line.startsWith "\t"
    if isTopLevel then
      if pendingClass.isSome then
        pendingClass := none
    if let some cls := parseClassLine line then
      pendingClass := some cls
    if let some (_indent, kind, args) := parseDirective line then
      if kind == "def_method" || kind == "def_property" then
        let some (methodName, ruleName, opts) := parseDefMethodArgs args |
          throwError "malformed `{kind}` directive: {line}"
        if pendingClass.isNone then
          throwError "`{kind}` directive outside a class block: {line}"
        let declName ← resolveRuleDeclName ruleName
        let isProperty := kind == "def_property"
        let insertion ← renderMethodInsertion methodName declName _indent
                            (isProperty := isProperty)
                            (postHook := opts.hook)
                            (emitEgrpc := opts.egrpc)
        output := output.push ""
        output := output ++ insertion.lines
        helperRoots := helperRoots ++ insertion.helperCalls
        continue
      if kind == "def_function" then
        let some (fnName, ruleName, opts) := parseDefMethodArgs args |
          throwError "malformed `def_function` directive: {line}"
        if pendingClass.isSome then
          throwError "`def_function` must be at module scope, not inside a \
                      class block: {line}"
        let declName ← resolveRuleDeclName ruleName
        let insertion ← renderFunctionInsertion fnName declName _indent
                        (postHook := opts.hook)
                        (emitEgrpc := opts.egrpc)
        output := output.push ""
        output := output ++ insertion.lines
        helperRoots := helperRoots ++ insertion.helperCalls
        continue
      throwError "unsupported template directive `{kind}`: {line}"
    output := output.push line
  let body := String.intercalate "\n" output.toList
  -- Append only helpers structurally reachable from generated rule bodies.
  -- Handwritten template text is not parsed for helper-like identifiers.
  let helpers ← renderPythonHelpers helperRoots
  return body ++ helpers

/-- `#extract_python_template "in.py.template" "out.py"` — read the
    template, expand every `# @privjail: …` directive in place, and
    write the result. Lines outside directives pass through unchanged. -/
elab "#extract_python_template " inPath:str outPath:str : command => do
  Command.liftTermElabM do
    let template ← IO.FS.readFile inPath.getString
    let filled ← fillTemplate template
    IO.FS.writeFile outPath.getString filled
    logInfo s!"filled template {inPath.getString} → {outPath.getString}"

end PrivJail.Extractor.Python
