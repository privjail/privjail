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

/-!
# Generic extractor utilities

Small helpers that depend only on Lean's core API (`Expr`, `Name`,
`String`, `MetaM`) and have no knowledge of PrivJail terms, the
Python IR, or the rule/program layer. Anything here should be safe to
share between the generic expression lowering core, the matcher
machinery, and the rule/program rendering layer.
-/

namespace PrivJail.Extractor.Util

open Lean Meta

/-- Test whether `e` is the constant `n`. -/
def isConst (e : Expr) (n : Name) : Bool :=
  match e with
  | .const n' _ => n' == n
  | _ => false

/-- Split an application into its head and explicit-argument array. -/
def appFnArgs (e : Expr) : Expr × Array Expr :=
  e.withApp fun f args => (f, args)

def pythonKeywords : List String :=
  ["False", "None", "True", "and", "as", "assert", "async", "await",
   "break", "case", "class", "continue", "def", "del", "elif", "else",
   "except", "finally", "for", "from", "global", "if", "import", "in",
   "is", "lambda", "match", "nonlocal", "not", "or", "pass", "raise",
   "return", "try", "type", "while", "with", "yield"]

/-- Whether `s` is a valid unqualified Python identifier accepted by the
    extractor's generated-source subset. -/
def isAsciiLetter (c : Char) : Bool :=
  let n := c.toNat
  (65 <= n && n <= 90) || (97 <= n && n <= 122)

def isAsciiDigit (c : Char) : Bool :=
  let n := c.toNat
  48 <= n && n <= 57

def isPythonIdentifier (s : String) : Bool :=
  match s.toList with
  | [] => false
  | first :: rest =>
      (isAsciiLetter first || first == '_') &&
        rest.all (fun c => isAsciiLetter c || isAsciiDigit c || c == '_') &&
        !pythonKeywords.contains s

/-- Whether every dot-separated component is a valid Python identifier. -/
def isPythonQualifiedName (s : String) : Bool :=
  (s.splitOn ".").all isPythonIdentifier

/-- Canonicalize a Lean-facing name to a valid Python identifier.

    Ordinary ASCII identifiers are preserved. Lean punctuation and
    subscript digits receive readable escapes; every other invalid
    character receives a code-point escape, so distinct source names do
    not collapse silently. Leading digits and Python keywords are escaped
    after character normalization. -/
def sanitizePyId (s : String) : String :=
  let body := s.foldl (init := "") fun acc c =>
    match c with
    | '₀' => acc.push '0'
    | '₁' => acc.push '1'
    | '₂' => acc.push '2'
    | '₃' => acc.push '3'
    | '₄' => acc.push '4'
    | '₅' => acc.push '5'
    | '₆' => acc.push '6'
    | '₇' => acc.push '7'
    | '₈' => acc.push '8'
    | '₉' => acc.push '9'
    | '′' | '\'' => acc ++ "_p"
    | '?' => acc ++ "_q"
    | '!' => acc ++ "_b"
    | c =>
        if isAsciiLetter c || isAsciiDigit c || c == '_' then acc.push c
        else acc ++ s!"_u{c.toNat}"
  let body := if body.isEmpty then "_" else body
  let body := if isAsciiDigit body.front then "_" ++ body else body
  if pythonKeywords.contains body then body ++ "_" else body

/-- Render the last component of a Lean `Name` as a Python-safe id. -/
def stripNamespace : Name → String
  | .str _ s => sanitizePyId s
  | .num p i => stripNamespace p ++ toString i
  | .anonymous => "_"

/-- Canonical module-level name for a `@[python_helper]` declaration. -/
def pythonHelperName (n : Name) : String :=
  "_" ++ stripNamespace n

/-- Substitute `{N}` placeholders in `tmpl` with the N-th explicit argument.
    A digit-starting placeholder is extractor syntax, so malformed braces and
    out-of-range indices are errors rather than literal fallbacks. Other
    braces remain ordinary Python text. -/
def substituteInline (tmpl : String) (args : Array String) : Except String String := do
  let chars := tmpl.toList
  let n := chars.length
  let mut result := ""
  let mut i : Nat := 0
  while i < n do
    let c := chars[i]!
    if c == '{' && i + 1 < n then
      let mut j := i + 1
      let mut digits := ""
      while j < n && (chars[j]!).isDigit do
        digits := digits.push chars[j]!
        j := j + 1
      if !digits.isEmpty then
        if j >= n || chars[j]! != '}' then
          throw s!"malformed inline placeholder at character {i}: expected `}}`"
        let idx := digits.toNat!
        if idx >= args.size then
          throw ("inline placeholder {" ++ toString idx ++
            s!"}} is out of range for {args.size} explicit arguments")
        result := result ++ args[idx]!
        i := j + 1
        continue
    result := result.push c
    i := i + 1
  return result

/-- Drop implicit / instance / Prop args from `args`, keeping only the
    explicit data-carrying ones. Prop args (proof terms passed to e.g.
    `IntDomain.interval lo hi (h : lo ≤ hi)`) have no Python value and
    would otherwise force a `<binder> = None` placeholder at the call
    site. -/
def explicitConstArgs (declName : Name) (args : Array Expr) : MetaM (Array Expr) := do
  let info ← getConstInfo declName
  let mut ty := info.type
  let mut out := #[]
  for arg in args do
    ty ← whnf ty
    match ty with
    | .forallE _ α body bi =>
        if bi.isExplicit then
          let isPropArg ← Meta.isProp α
          if !isPropArg then out := out.push arg
        ty := body.instantiate1 arg
    | _ => out := out.push arg
  return out

/-- Transliterate Unicode subscript digits to ASCII (and a handful of
    other Lean-favoured glyphs) so binder names like `v₁` become valid
    Python identifiers. Python's PEP 3131 identifier rules exclude
    subscripts (category `No`). -/
def asciifyForPyId (s : String) : String :=
  sanitizePyId s

/-- Render a binder name as a Python-friendly identifier, stripping the
    macro-scope hygiene suffixes Lean adds (e.g. `s._@.Mod.NNN._hyg.45`)
    and transliterating subscripts. -/
def renderBinderName (n : Name) : String :=
  sanitizePyId n.eraseMacroScopes.toString

/-- Disambiguate `name` against names already in `acc` by appending
    `_2`, `_3`, … until unique. -/
def freshName (acc : Array String) (name : String) : String :=
  if !acc.contains name then name
  else Id.run do
    let mut i := 2
    while acc.contains s!"{name}_{i}" do
      i := i + 1
    return s!"{name}_{i}"

/-- Python names currently assigned to Lean free variables. -/
def assignedNames (vars : Std.HashMap FVarId String) : Array String :=
  vars.toList.toArray.map (·.2)

/-- Allocate a canonical Python identifier against active free-variable
    names and any additional names reserved by the caller. -/
def freshBinderName (vars : Std.HashMap FVarId String)
    (reserved : Array String) (suggested : Name) : String :=
  freshName (assignedNames vars ++ reserved) (renderBinderName suggested)

/-- Escape a string literal for inclusion in a Python f-string body. -/
def escapeForFString (s : String) : String :=
  s.foldl (init := "") fun acc c =>
    match c with
    | '\\' => acc ++ "\\\\"
    | '"'  => acc ++ "\\\""
    | '{'  => acc ++ "{{"
    | '}'  => acc ++ "}}"
    | '\n' => acc ++ "\\n"
    | '\t' => acc ++ "\\t"
    | c    => acc.push c

/-- Strip leading `.lam` binders from `e`, introducing each as a fresh
    local via `withLocalDecl` and registering its python-side binder
    name in `vars`. Prop-typed binders (proof witnesses introduced by
    `if h : p then …`) are silently consumed — they don't surface in
    Python, and `explicitConstArgs` filters any matching application
    argument.

    The continuation `k` receives the accumulated binder-name array,
    the lambda-free body, and the updated `vars` map, all under the
    `withLocalDecl` scope so subsequent expressions referencing the
    binders remain valid. -/
private partial def withCollectedLambdasCore {α} (e : Expr)
    (reserved names : Array String)
    (vars : Std.HashMap FVarId String)
    (k : Array String → Expr → Std.HashMap FVarId String → MetaM α) :
    MetaM α := do
  match e with
  | .lam n ty body _ =>
      let isPropBinder ← Meta.isProp ty
      withLocalDecl n .default ty fun x => do
        let body' := body.instantiate1 x
        if isPropBinder then
          withCollectedLambdasCore body' reserved names vars k
        else
          let name := freshBinderName vars (reserved ++ names) n
          withCollectedLambdasCore body' reserved (names.push name)
            (vars.insert x.fvarId! name) k
  | _ => k names e vars

/-- Collect runtime lambda binders and keep their local declarations alive
    while `k` runs. `names` contains only binders collected from `e`. -/
partial def withCollectedLambdas {α} (e : Expr) (names : Array String)
    (vars : Std.HashMap FVarId String)
    (k : Array String → Expr → Std.HashMap FVarId String → MetaM α) :
    MetaM α :=
  withCollectedLambdasCore e #[] names vars k

/-- `withCollectedLambdas` with an explicit set of Python identifiers that
    newly collected binders must avoid. Reserved names are not returned to
    the callback. -/
partial def withCollectedLambdasReserved {α} (e : Expr)
    (reserved : Array String) (vars : Std.HashMap FVarId String)
    (k : Array String → Expr → Std.HashMap FVarId String → MetaM α) :
    MetaM α :=
  withCollectedLambdasCore e reserved #[] vars k

end PrivJail.Extractor.Util
