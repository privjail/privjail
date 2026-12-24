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
import PrivJail.Extractor.Util

/-!
  Lightweight extraction attributes.

  `@[python_prim "name"]` — associate a Lean primitive (a `def`) with a
  trusted Python implementation name. Used by the extractor to emit
  `name(args...)` instead of recursing into the Lean definition body.

  This module imports no PrivJail rule definitions: rule modules import it
  and attach the attribute where each primitive is defined.
-/

open Lean

namespace PrivJail

open PrivJail.Extractor.Util

syntax (name := python_prim) "python_prim" str : attr
syntax (name := python_prim_method) "python_prim_method" str : attr
syntax (name := python_prim_infix) "python_prim_infix" str : attr
syntax (name := python_prim_inline) "python_prim_inline" str : attr
syntax (name := python_eval_context) "python_eval_context" str : attr
/-- `@[python_exception "ExceptionClass"]` — declare the Python exception
    class corresponding to a Lean error constructor.  The extractor keeps
    the generic `Result.error` protocol, while the error definition owns the
    target-runtime representation of each variant. -/
syntax (name := python_exception) "python_exception" str : attr
/-- `@[python_ctor "ClassName" "field1" "field2" …]` — tag an inductive
    constructor whose Python runtime representation is a class with
    `__match_args__ = ("field1", "field2", …)`. Used by the value-position
    `match` lowering to render `isinstance(scrut, ClassName)` tests
    and `scrut.field0` field accessors when the constructor name itself
    doesn't match the Python class name and the binder names aren't
    reusable. -/
syntax (name := python_ctor) "python_ctor" str (str)* : attr
/-- `@[python_class_ref "ClassName"]` — tag a nullary Lean constructor
    whose Python value is the class object itself, rather than an instance.
    This is intentionally distinct from a zero-field `@[python_ctor]`, which
    renders as `ClassName()`. -/
syntax (name := python_class_ref) "python_class_ref" str : attr

private def parsePyStr (descr : String) (stx : Syntax) : AttrM String := do
  match stx[1].isStrLit? with
  | some s => pure s
  | none   => throwErrorAt stx s!"expected {descr} string literal"

initialize pythonPrimAttr : ParametricAttribute String ←
  registerParametricAttribute {
    name     := `python_prim
    descr    := "render the tagged Lean def as `name(args)` in extracted Python"
    getParam := fun _ stx => parsePyStr "Python primitive name" stx
  }

initialize pythonPrimMethodAttr : ParametricAttribute String ←
  registerParametricAttribute {
    name     := `python_prim_method
    descr    := "render the tagged Lean def as a Python method call \
                 `last_arg.<name>(other args)`. The receiver is the last \
                 explicit argument (Lean idiom: parameters-first, data-last)."
    getParam := fun _ stx => parsePyStr "Python method name" stx
  }

initialize pythonPrimInfixAttr : ParametricAttribute String ←
  registerParametricAttribute {
    name     := `python_prim_infix
    descr    := "render the tagged binary Lean def as `(arg1 <op> arg2)` \
                 using the supplied operator (e.g. \"+\", \"-\", \"*\")."
    getParam := fun _ stx => parsePyStr "Python infix operator" stx
  }

initialize pythonPrimInlineAttr : ParametricAttribute String ←
  registerParametricAttribute {
    name     := `python_prim_inline
    descr    := "render the tagged Lean def using a Python template with \
                 `{0}`, `{1}`, … placeholders that pick explicit arg N \
                 (0-indexed). Most general of the `python_prim*` family — \
                 e.g. `\"({1} > {0})\"` reorders args, `\"{0}[{1}]\"` \
                 emits getitem syntax."
    getParam := fun _ stx => parsePyStr "Python inline template" stx
  }

initialize pythonEvalContextAttr : ParametricAttribute String ←
  registerParametricAttribute {
    name     := `python_eval_context
    descr    := "evaluate the tagged Python primitive expression under \
                 the supplied Python context-manager expression, without \
                 changing the primitive expression template"
    getParam := fun _ stx => parsePyStr "Python evaluation context" stx
  }

initialize pythonExceptionAttr : ParametricAttribute String ←
  registerParametricAttribute {
    name     := `python_exception
    descr    := "map the tagged Lean error constructor to a Python exception class"
    getParam := fun _ stx => do
      let cls ← parsePyStr "Python exception class" stx
      unless isPythonQualifiedName cls do
        throwErrorAt stx "invalid Python exception class `{cls}`"
      pure cls
  }

/-- How a Lean constructor is represented at the Python boundary. -/
inductive PythonCtorRepresentation where
  /-- A normal Python object: construction calls `ClassName(...)` and
      matching uses `isinstance`. -/
  | instance
  /-- The constructor value is the Python class object itself. Matching uses
      identity (`value is ClassName`) and construction emits `ClassName`.
      Only zero-runtime-field constructors may use this representation. -/
  | classRef
  deriving Inhabited, Repr, BEq

/-- Spec for `@[python_ctor]` / `@[python_class_ref]`: `className` is the
    Python class name; `fields` lists the runtime constructor field order.
    `representation` explicitly distinguishes a normal nullary instance
    (`ClassName()`) from a class-object marker (`ClassName`).

    For normal instances, `className` is the target of
    `isinstance(scrut, className)` against; `fields` lists the
    `__match_args__` order (Python attribute names). When the inductive
    constructor has zero fields, `fields` is empty and the test
    `isinstance(scrut, className)` suffices.

    `indexHead?` is set when the same Lean constructor must render to
    different Python classes depending on its inductive's index. For
    example, `ValueDomainSpec.categorical : {k : ValueKind} →
    CategoryDomain k.denote → ValueDomainSpec k` maps to
    `IntCategorical` when `k = .int64` and `BoolCategorical` when
    `k = .bool`. `indexHead? = none` is the kind-agnostic default. -/
structure PythonCtorSpec where
  className  : String
  fields     : Array String
  representation : PythonCtorRepresentation := .instance
  indexHead? : Option Name := none
  deriving Inhabited, Repr

/-- Storage for `python_ctor` entries. Indexed by Lean constructor
    `Name` to a list of specs (kind-specific overrides + a kind-agnostic
    default). Populated by `@[python_ctor "Cls" "f1" "f2" …]`,
    `register_python_ctor`, and `register_python_ctor_at`. The
    `register_python_ctor*` commands are escape hatches for stdlib /
    Mathlib constructors that `attribute` syntax can't reach (Lean
    refuses `attribute` on imported decls when the attribute is a
    plain `ParametricAttribute`). -/
initialize pythonCtorExt :
    SimplePersistentEnvExtension (Name × PythonCtorSpec)
                                  (NameMap (List PythonCtorSpec)) ←
  registerSimplePersistentEnvExtension {
    name          := `pythonCtorExt
    addImportedFn := fun arr =>
      arr.foldl (init := ∅) fun acc sub =>
        sub.foldl (init := acc) fun m (n, s) =>
          m.insert n ((m.find? n |>.getD []) ++ [s])
    addEntryFn    := fun m (n, s) =>
      m.insert n ((m.find? n |>.getD []) ++ [s])
  }

private def parsePythonCtorSpec (stx : Syntax) : AttrM PythonCtorSpec := do
  -- syntax: `python_ctor` str (str)*
  let className ← match stx[1].isStrLit? with
    | some s => pure s
    | none   => throwErrorAt stx "expected Python class name string literal"
  let mut fields : Array String := #[]
  for arg in stx[2].getArgs do
    match arg.isStrLit? with
    | some s => fields := fields.push s
    | none   => throwErrorAt arg "expected Python field name string literal"
  return { className, fields }

private def parsePythonClassRefSpec (stx : Syntax) : AttrM PythonCtorSpec := do
  let className ← match stx[1].isStrLit? with
    | some s => pure s
    | none   => throwErrorAt stx "expected Python class name string literal"
  return { className, fields := #[], representation := .classRef }

initialize registerBuiltinAttribute {
  name             := `python_ctor
  descr            := "tag an inductive constructor with its Python class name \
                       and field accessor order. Consumed by value-position \
                       `match` lowering."
  applicationTime  := .afterTypeChecking
  add              := fun declName stx _kind => do
    let spec ← parsePythonCtorSpec stx
    modifyEnv fun env => pythonCtorExt.addEntry env (declName, spec)
}

initialize registerBuiltinAttribute {
  name             := `python_class_ref
  descr            := "tag a nullary inductive constructor whose Python value is the class object itself"
  applicationTime  := .afterTypeChecking
  add              := fun declName stx _kind => do
    let spec ← parsePythonClassRefSpec stx
    modifyEnv fun env => pythonCtorExt.addEntry env (declName, spec)
}

/-- Command form of `@[python_ctor]` that bypasses the Lean restriction
    forbidding attribute application on imported declarations.
    Use this for stdlib / Mathlib constructors:

    ```lean
    register_python_ctor Option.some "some" "payload"
    register_python_ctor Option.none "none"
    ``` -/
syntax (name := registerPythonCtorCmd)
  "register_python_ctor" ident str (str)* : command

/-- Kind-aware variant. Pairs a Lean constructor with a Python class
    that depends on the inductive's index. Useful for kind-parametric
    inductives whose Python runtime classes differ per index — e.g.
    `ValueDomainSpec.categorical` maps to `IntCategorical` when the
    discriminant has type `ValueDomainSpec .int64` and to
    `BoolCategorical` when it has type `ValueDomainSpec .bool`.

    ```lean
    register_python_ctor_at PrivJail.ValueKind.int64
      ValueDomainSpec.categorical "IntCategorical" "cats"
    register_python_ctor_at PrivJail.ValueKind.bool
      ValueDomainSpec.categorical "BoolCategorical" "cats"
    ```

    `lowerMatcherExprIR?` reads the discriminant's first explicit
    type argument; if its head matches an `indexHead?` spec, that
    spec wins. Otherwise the kind-agnostic spec (registered via
    `register_python_ctor` or `@[python_ctor]`) is used. -/
syntax (name := registerPythonCtorAtCmd)
  "register_python_ctor_at" ident ident str (str)* : command

open Lean Elab Command in
@[command_elab registerPythonCtorCmd]
def elabRegisterPythonCtor : CommandElab := fun stx => do
  match stx with
  | `(register_python_ctor $n:ident $cls:str $fields:str*) =>
      let declName ← liftCoreM <| Lean.realizeGlobalConstNoOverloadCore n.getId
      let spec : PythonCtorSpec :=
        { className  := cls.getString
          fields     := fields.map (·.getString)
          indexHead? := none }
      liftCoreM <| Lean.modifyEnv fun env =>
        pythonCtorExt.addEntry env (declName, spec)
  | _ => Lean.Elab.throwUnsupportedSyntax

open Lean Elab Command in
@[command_elab registerPythonCtorAtCmd]
def elabRegisterPythonCtorAt : CommandElab := fun stx => do
  match stx with
  | `(register_python_ctor_at $idx:ident $n:ident $cls:str $fields:str*) =>
      let declName ← liftCoreM <| Lean.realizeGlobalConstNoOverloadCore n.getId
      let indexName ← liftCoreM <| Lean.realizeGlobalConstNoOverloadCore idx.getId
      let spec : PythonCtorSpec :=
        { className  := cls.getString
          fields     := fields.map (·.getString)
          indexHead? := some indexName }
      liftCoreM <| Lean.modifyEnv fun env =>
        pythonCtorExt.addEntry env (declName, spec)
  | _ => Lean.Elab.throwUnsupportedSyntax

/-- `@[python_fields "f1" "f2" …]` — declare the Python field names
    that back a Lean structure's positional projections (`structure
    Foo where a : T; b : U` → `["a", "b"]` by default).
    Annotating the structure itself makes the extractor look up
    field names via metadata instead of a hand-maintained list.

    This annotation also explicitly adopts the package's structure-class
    convention: the Python class name is the short Lean structure name. The
    extractor validates that name and rejects collisions with every other
    registered structure rather than guessing between namespaced classes. -/
syntax (name := python_fields) "python_fields" str (str)* : attr

private def validatePythonFieldNames (descr : String) (fields : Array String) :
    AttrM Unit := do
  for field in fields do
    if !isPythonIdentifier field then
      throwError "{descr} contains invalid Python identifier `{field}`"
  if fields.toList.eraseDups.length != fields.size then
    throwError "{descr} contains duplicate field names `{fields}`"

private def requireStructureTarget (descr : String) (declName : Name) : AttrM Unit := do
  unless Lean.isStructure (← getEnv) declName do
    throwError "{descr} target `{declName}` is not a structure"

initialize pythonFieldsExt :
    SimplePersistentEnvExtension (Name × Array String)
                                  (NameMap (Array String)) ←
  registerSimplePersistentEnvExtension {
    name          := `pythonFieldsExt
    addImportedFn := fun arr =>
      arr.foldl (init := ∅) fun acc sub =>
        sub.foldl (init := acc) fun m (n, fs) => m.insert n fs
    addEntryFn    := fun m (n, fs) => m.insert n fs
  }

/-- Records an explicit `python_fields` annotation. A private-only annotation
    also populates `pythonFieldsExt`, but intentionally does not enter this set;
    a later explicit annotation may then replace that private-only field list. -/
initialize pythonExplicitFieldsExt :
    SimplePersistentEnvExtension Name NameSet ←
  registerSimplePersistentEnvExtension {
    name          := `pythonExplicitFieldsExt
    addImportedFn := fun arr =>
      arr.foldl (init := {}) fun acc sub => sub.foldl (init := acc) NameSet.insert
    addEntryFn    := fun s n => s.insert n
  }

initialize pythonPrivateFieldsExt :
    SimplePersistentEnvExtension (Name × Array String) (NameMap (Array String)) ←
  registerSimplePersistentEnvExtension {
    name          := `pythonPrivateFieldsExt
    addImportedFn := fun arr =>
      arr.foldl (init := ∅) fun acc sub =>
        sub.foldl (init := acc) fun m (n, fs) => m.insert n fs
    addEntryFn    := fun m (n, fs) => m.insert n fs
  }

private def parsePythonFields (stx : Syntax) : AttrM (Array String) := do
  let mut fields : Array String := #[]
  match stx[1].isStrLit? with
  | some s => fields := fields.push s
  | none   => throwErrorAt stx "expected at least one Python field name string literal"
  for arg in stx[2].getArgs do
    match arg.isStrLit? with
    | some s => fields := fields.push s
    | none   => throwErrorAt arg "expected Python field name string literal"
  return fields

initialize registerBuiltinAttribute {
  name             := `python_fields
  descr            := "declare the Python field names for the positional projections of a Lean structure"
  applicationTime  := .afterTypeChecking
  add              := fun declName stx _kind => do
    let fs ← parsePythonFields stx
    requireStructureTarget "python_fields" declName
    validatePythonFieldNames "python_fields" fs
    let env ← getEnv
    if (pythonExplicitFieldsExt.getState env).contains declName then
      throwError "duplicate python_fields annotation on `{declName}`"
    if let some privateFields :=
        (pythonPrivateFieldsExt.getState env).find? declName then
      for field in privateFields do
        unless fs.contains field do
          throwError
            "python_private_fields field `{field}` is not present in the explicit \
             python_fields list for `{declName}`"
    modifyEnv fun env =>
      pythonExplicitFieldsExt.addEntry
        (pythonFieldsExt.addEntry env (declName, fs)) declName
}

def getPythonFields? (env : Environment) (structName : Name) : Option (Array String) :=
  (pythonFieldsExt.getState env).find? structName

/-- `@[python_internal_struct]` — marks a `@[python_fields]`-annotated
    Lean structure as an internal proof/extraction helper.  The
    extractor lowers its ctor (`Foo.mk a b`) to an anonymous Python
    tuple `(a, b)` and its field projection (`p.x`) to positional
    indexing `p[i]` instead of `p.x`.

    Apply to internal record types that should not appear as runtime
    classes (e.g. `MatMulAggParams`, `SumRowsAggParams`).  Do NOT
    apply to representation bridges like `RawDataFrame` whose Python
    runtime is a real object (pandas DataFrame) whose attribute names
    happen to match the `python_fields` list. -/
syntax (name := python_internal_struct) "python_internal_struct" : attr

initialize pythonInternalStructExt :
    SimplePersistentEnvExtension Name (NameSet) ←
  registerSimplePersistentEnvExtension {
    name          := `pythonInternalStructExt
    addImportedFn := fun arr =>
      arr.foldl (init := ∅) fun acc sub =>
        sub.foldl (init := acc) NameSet.insert
    addEntryFn    := fun m n => m.insert n
  }

initialize registerBuiltinAttribute {
  name             := `python_internal_struct
  descr            := "mark a python_fields struct as an internal helper (rendered as a Python tuple)"
  applicationTime  := .afterTypeChecking
  add              := fun declName _stx _kind => do
    modifyEnv fun env => pythonInternalStructExt.addEntry env declName
}

def isPythonInternalStruct (env : Environment) (n : Name) : Bool :=
  (pythonInternalStructExt.getState env).contains n

/-- `@[python_private_fields "f1" "f2" …]` — declare a structure's Python
    field names, and mark those fields as private at projection sites.

    Construction uses the public field names (`Foo(a=...)`), while
    projections render with a leading underscore (`x._a`).  Use this
    instead of `@[python_fields]` for runtime classes whose public
    attributes are verified generated properties and whose actual stored
    metadata lives in private slots. -/
syntax (name := python_private_fields) "python_private_fields" str (str)* : attr

private def parsePythonPrivateFields (stx : Syntax) : AttrM (Array String) := do
  let mut ordered : Array String := #[]
  match stx[1].isStrLit? with
  | some s =>
      ordered := ordered.push s
  | none   => throwErrorAt stx "expected at least one Python field name string literal"
  for arg in stx[2].getArgs do
    match arg.isStrLit? with
    | some s =>
        ordered := ordered.push s
    | none   => throwErrorAt arg "expected Python field name string literal"
  return ordered

initialize registerBuiltinAttribute {
  name             := `python_private_fields
  descr            := "declare Python fields whose projections use private Python slots"
  applicationTime  := .afterTypeChecking
  add              := fun declName stx _kind => do
    let fs ← parsePythonPrivateFields stx
    requireStructureTarget "python_private_fields" declName
    validatePythonFieldNames "python_private_fields" fs
    let env ← getEnv
    if (pythonPrivateFieldsExt.getState env).contains declName then
      throwError "duplicate python_private_fields annotation on `{declName}`"
    if (pythonExplicitFieldsExt.getState env).contains declName then
      let some publicFields := (pythonFieldsExt.getState env).find? declName |
        throwError "internal missing python_fields metadata for `{declName}`"
      for field in fs do
        unless publicFields.contains field do
          throwError
            "python_private_fields field `{field}` is not present in the explicit \
             python_fields list for `{declName}`"
    modifyEnv fun env =>
      let env :=
        if (pythonExplicitFieldsExt.getState env).contains declName then env
        else pythonFieldsExt.addEntry env (declName, fs)
      pythonPrivateFieldsExt.addEntry env (declName, fs)
}

def isPythonPrivateField (env : Environment) (structName : Name) (fieldName : String) :
    Bool :=
  match (pythonPrivateFieldsExt.getState env).find? structName with
  | some fs => fs.contains fieldName
  | none    => false

def getPythonPrivateFields? (env : Environment) (structName : Name) :
    Option (Array String) :=
  (pythonPrivateFieldsExt.getState env).find? structName

def pythonProjectionFieldName (env : Environment) (structName : Name) (fieldName : String) :
    String :=
  if isPythonPrivateField env structName fieldName then s!"_{fieldName}" else fieldName

/-- Source-field indices that survive extraction for a constructor. The
    indices are relative to the constructor's own fields (parameters are not
    included), and retain gaps for erased `Prop` or non-explicit fields. -/
def runtimeCtorFieldIndices (ctorName : Name) : Lean.Meta.MetaM (Array Nat) := do
  let env ← getEnv
  let some (.ctorInfo info) := env.find? ctorName |
    throwError "Python runtime-field metadata target `{ctorName}` is not a constructor"
  Lean.Meta.forallTelescopeReducing info.type fun xs _ => do
    let fieldVars := xs.extract (xs.size - info.numFields) xs.size
    let mut indices : Array Nat := #[]
    for h : i in [:fieldVars.size] do
      let x := fieldVars[i]
      let explicit := (← x.fvarId!.getBinderInfo).isExplicit
      if explicit && !(← Lean.Meta.isProp (← Lean.Meta.inferType x)) then
        indices := indices.push i
    return indices

/-- Validated runtime contract supplied by `python_fields` (directly, or by a
    standalone `python_private_fields`). The Python class name convention is
    part of that annotation contract: it is the short Lean structure name. -/
structure ValidatedPythonFields where
  className : String
  fields : Array String
  privateFields : Array String
  runtimeFieldIndices : Array Nat
  deriving Inhabited, Repr

/-- Validate structure field metadata at extraction use. This rechecks
    imported metadata, verifies the exact proof-erased constructor layout, and
    enforces that private fields are a subset of the public construction
    fields. -/
def validatePythonFields (structName : Name) :
    Lean.Meta.MetaM ValidatedPythonFields := do
  let env ← getEnv
  unless Lean.isStructure env structName do
    throwError "python_fields metadata target `{structName}` is not a structure"
  let some fields := getPythonFields? env structName |
    throwError "structure `{structName}` has no python_fields metadata"
  for field in fields do
    if !isPythonIdentifier field then
      throwError
        "python_fields for `{structName}` contains invalid Python identifier `{field}`"
  if fields.toList.eraseDups.length != fields.size then
    throwError "python_fields for `{structName}` contains duplicate fields `{fields}`"
  let privateFields := (getPythonPrivateFields? env structName).getD #[]
  for field in privateFields do
    if !isPythonIdentifier field then
      throwError
        "python_private_fields for `{structName}` contains invalid Python identifier `{field}`"
    unless fields.contains field do
      throwError
        "python_private_fields field `{field}` is not present in python_fields for `{structName}`"
  if privateFields.toList.eraseDups.length != privateFields.size then
    throwError
      "python_private_fields for `{structName}` contains duplicate fields `{privateFields}`"
  let ctorName ←
    match env.find? structName with
    | some (.inductInfo info) =>
        match info.ctors with
        | [ctorName] => pure ctorName
        | ctors =>
            throwError
              "python_fields structure `{structName}` has {ctors.length} constructors; exactly one is required"
    | _ => throwError "python_fields target `{structName}` is not an inductive structure"
  let runtimeFieldIndices ← runtimeCtorFieldIndices ctorName
  if fields.size != runtimeFieldIndices.size then
    throwError
      "python_fields for `{structName}` declares {fields.size} fields, but its \
       constructor has {runtimeFieldIndices.size} runtime data fields after proof erasure"
  let className := stripNamespace structName
  if !isPythonQualifiedName className then
    throwError
      "python_fields structure `{structName}` has invalid conventional Python class name `{className}`"
  let collisions := (pythonFieldsExt.getState env).foldl
    (fun acc otherName _ =>
      if otherName != structName && stripNamespace otherName == className then
        acc.push otherName
      else acc) (#[] : Array Name)
  unless collisions.isEmpty do
    throwError
      "python_fields conventional class name `{className}` for `{structName}` \
       collides with registered structure(s) `{collisions}`"
  return { className, fields, privateFields, runtimeFieldIndices }

def ValidatedPythonFields.runtimePosition? (spec : ValidatedPythonFields)
    (sourceFieldIndex : Nat) : Option Nat :=
  spec.runtimeFieldIndices.toList.findIdx? (· == sourceFieldIndex)

def ValidatedPythonFields.fieldForSourceIndex? (spec : ValidatedPythonFields)
    (sourceFieldIndex : Nat) : Option String :=
  match spec.runtimePosition? sourceFieldIndex with
  | some runtimeIndex => spec.fields[runtimeIndex]?
  | none => none

/-- `@[python_unfold]` — mark a pure Lean helper as delta-unfoldable by
    the extractor. The tagged definition's body is inlined and re-lowered
    by the generic Python renderer instead of being emitted as a Python
    function call. Use this for project-side pure helpers whose body uses
    only generic Lean syntax the renderer supports (constructor /
    projection / `python_prim*` calls, `if`/`match`, arithmetic, `List.map`,
    list/option/result pattern matching).

    Recursive definitions are refused at unfold time (the renderer's
    cycle guard catches them); do not tag mutually recursive helpers.
    For representation-bridge helpers (Python uses a different runtime
    shape than Lean), do not use this attribute — keep them in the
    bridge layer.

    Imported stdlib declarations (e.g. `Int64.toNatClampNeg`) can't
    accept the attribute directly; use `register_python_unfold` instead. -/
syntax (name := python_unfold) "python_unfold" : attr

initialize pythonUnfoldExt :
    SimplePersistentEnvExtension Name (NameSet) ←
  registerSimplePersistentEnvExtension {
    name          := `pythonUnfoldExt
    addImportedFn := fun arr =>
      arr.foldl (init := {}) fun acc sub =>
        sub.foldl (init := acc) fun s n => s.insert n
    addEntryFn    := fun s n => s.insert n
  }

initialize registerBuiltinAttribute {
  name             := `python_unfold
  descr            := "mark a pure Lean helper as delta-unfoldable by \
                       the Python extractor"
  applicationTime  := .afterTypeChecking
  add              := fun declName _stx _kind => do
    modifyEnv fun env => pythonUnfoldExt.addEntry env declName
}

/-- Command form of `@[python_unfold]` for stdlib / Mathlib declarations
    that `attribute` syntax can't reach.

    ```lean
    register_python_unfold Int64.toNatClampNeg
    ``` -/
syntax (name := registerPythonUnfoldCmd)
  "register_python_unfold" ident : command

open Lean Elab Command in
@[command_elab registerPythonUnfoldCmd]
def elabRegisterPythonUnfold : CommandElab := fun stx => do
  match stx with
  | `(register_python_unfold $n:ident) =>
      let declName ← liftCoreM <| Lean.realizeGlobalConstNoOverloadCore n.getId
      liftCoreM <| Lean.modifyEnv fun env =>
        pythonUnfoldExt.addEntry env declName
  | _ => Lean.Elab.throwUnsupportedSyntax

def isPythonUnfold (env : Environment) (declName : Name) : Bool :=
  (pythonUnfoldExt.getState env).contains declName

/-- Enumerate declarations marked for generic extractor unfolding. Audit
    tooling uses this to enforce layer ownership; lowering normally calls
    `isPythonUnfold` directly. -/
def listPythonUnfolds (env : Environment) : Array Name :=
  (pythonUnfoldExt.getState env).toArray

/-- `@[python_helper]` — mark a Lean def as a Python module-level
    helper function.  Calls to the tagged def are rendered as
    `_<name>(arg0, arg1, …)` instead of being inlined; the helper
    body is emitted once at module scope.  Use this for deep
    validators (`matMulAggParams?`, `sumRowsAggParams?`) so each
    public method body stays small and references the helper, rather
    than duplicating a deep tree of `some`/`none`/shape checks at
    every call site. -/
syntax (name := python_helper) "python_helper" : attr

initialize pythonHelperExt :
    SimplePersistentEnvExtension Name (NameSet) ←
  registerSimplePersistentEnvExtension {
    name          := `pythonHelperExt
    addImportedFn := fun arr =>
      arr.foldl (init := {}) fun acc sub =>
        sub.foldl (init := acc) fun s n => s.insert n
    addEntryFn    := fun s n => s.insert n
  }

initialize registerBuiltinAttribute {
  name             := `python_helper
  descr            := "mark a Lean def as a Python module-level helper function"
  applicationTime  := .afterTypeChecking
  add              := fun declName _stx _kind => do
    modifyEnv fun env => pythonHelperExt.addEntry env declName
}

def isPythonHelper (env : Environment) (declName : Name) : Bool :=
  (pythonHelperExt.getState env).contains declName

def listPythonHelpers (env : Environment) : Array Name :=
  (pythonHelperExt.getState env).toArray

/-- `@[python_passthrough]` — mark a single-data-field Lean structure as
    transparent at the Python boundary. The struct's only data field
    has no corresponding Python attribute: the Python runtime value IS
    the field's value, with the struct wrapper erased.

    Concrete example: `CategoryDomain α := { categories : List α, nodup }`
    in Lean wraps a list; Python's `IntCategorical(cats)` ctor binds
    `cd_cats` directly to the list. When the extractor sees a projection
    `cd.categories` whose receiver was bound from a destructured
    `IntCategorical(cd_cats)`, the projection must render to `cd_cats`
    itself rather than `cd_cats.categories` (which would `AttributeError`).

    The attribute records the name of the field that's invisible at
    the Python boundary. Use `@[python_passthrough "categories"]
    structure CategoryDomain ...` to declare that `CategoryDomain`'s
    `categories` projection is the identity at the Python level. -/
syntax (name := python_passthrough) "python_passthrough" str : attr

initialize pythonPassthroughExt :
    SimplePersistentEnvExtension (Name × String) (NameMap String) ←
  registerSimplePersistentEnvExtension {
    name          := `pythonPassthroughExt
    addImportedFn := fun arr =>
      arr.foldl (init := ∅) fun acc sub =>
        sub.foldl (init := acc) fun m (n, f) => m.insert n f
    addEntryFn    := fun m (n, f) => m.insert n f
  }

initialize registerBuiltinAttribute {
  name             := `python_passthrough
  descr            := "mark a single-data-field Lean struct as transparent \
                       at the Python boundary; the named field's projection \
                       renders as the receiver itself"
  applicationTime  := .afterTypeChecking
  add              := fun declName stx _kind => do
    let field ← match stx[1].isStrLit? with
      | some s => pure s
      | none   => throwErrorAt stx "expected Python passthrough field name string literal"
    modifyEnv fun env => pythonPassthroughExt.addEntry env (declName, field)
}

/-- If `structName` is `@[python_passthrough "f"]` and `fieldName == f`,
    return `some ()`; otherwise `none`. Used by the projection lowering
    to detect that a `cd.f` projection should render to the receiver. -/
def isPythonPassthroughField (env : Environment) (structName : Name)
    (fieldName : String) : Bool :=
  match (pythonPassthroughExt.getState env).find? structName with
  | some f => f == fieldName
  | none   => false

/-- The `@[python_passthrough]` field name registered for `structName`,
    if any. The construction-side dual of `isPythonPassthroughField`:
    a passthrough struct's `mk` renders as its single data argument. -/
def getPythonPassthroughField? (env : Environment) (structName : Name) :
    Option String :=
  (pythonPassthroughExt.getState env).find? structName

/-- `@[python_unwrap]` — mark an inductive constructor whose Python
    runtime value IS its payload (the constructor itself is erased
    at the Python boundary).

    Use this for kind-tag wrappers like `RawValue.int64 : Int64 → RawValue`
    where Python rows carry plain numeric values and the per-cell tag
    only exists in Lean's type system. An application `RawValue.int64 x`
    renders as `x` directly; the `int64(_)` `_Tagged` subclass is
    never instantiated.

    Constructors with arity other than 1 are not supported (the
    attribute lookup is only consulted by the 1-arg ctor render path). -/
syntax (name := python_unwrap) "python_unwrap" : attr

initialize pythonUnwrapExt :
    SimplePersistentEnvExtension Name (NameSet) ←
  registerSimplePersistentEnvExtension {
    name          := `pythonUnwrapExt
    addImportedFn := fun arr =>
      arr.foldl (init := {}) fun acc sub =>
        sub.foldl (init := acc) fun s n => s.insert n
    addEntryFn    := fun s n => s.insert n
  }

initialize registerBuiltinAttribute {
  name             := `python_unwrap
  descr            := "mark an inductive ctor as erased at the Python \
                       boundary; `Ctor x` renders to `x` itself"
  applicationTime  := .afterTypeChecking
  add              := fun declName _stx _kind => do
    modifyEnv fun env => pythonUnwrapExt.addEntry env declName
}

def isPythonUnwrap (env : Environment) (declName : Name) : Bool :=
  (pythonUnwrapExt.getState env).contains declName

/-- `@[python_structural_eq]` is an explicit representation contract for an
    inductive whose Python classes compare by constructor tag and runtime data
    fields. Constructor metadata alone does not imply this contract. The
    extractor additionally checks every runtime field type recursively before
    lowering Lean `Eq`/`Ne` to Python equality. -/
syntax (name := python_structural_eq) "python_structural_eq" : attr

initialize pythonStructuralEqExt :
    SimplePersistentEnvExtension Name NameSet ←
  registerSimplePersistentEnvExtension {
    name          := `pythonStructuralEqExt
    addImportedFn := fun arr =>
      arr.foldl (init := {}) fun acc sub =>
        sub.foldl (init := acc) fun s n => s.insert n
    addEntryFn    := fun s n => s.insert n
  }

initialize registerBuiltinAttribute {
  name             := `python_structural_eq
  descr            := "assert that an inductive's Python representation has structural equality"
  applicationTime  := .afterTypeChecking
  add              := fun declName _stx _kind => do
    modifyEnv fun env => pythonStructuralEqExt.addEntry env declName
}

def isPythonStructuralEq (env : Environment) (declName : Name) : Bool :=
  (pythonStructuralEqExt.getState env).contains declName

/-- Index of declarations whose primitive metadata was attached by a
    `register_python_prim*` command. Mapping values remain in the original
    `ParametricAttribute` extensions; this set only avoids an all-module scan
    for the overwhelmingly common source-owned attribute lookup. -/
initialize pythonPrimitiveRegistrationTargetsExt :
    SimplePersistentEnvExtension Name NameSet ←
  registerSimplePersistentEnvExtension {
    name          := `pythonPrimitiveRegistrationTargetsExt
    addImportedFn := fun arr =>
      arr.foldl (init := {}) fun acc sub => sub.foldl (init := acc) NameSet.insert
    addEntryFn    := fun targets declName => targets.insert declName
  }

/-- Enumerate declarations targeted by an explicit
    `register_python_prim*` command. Audit tooling uses this index to inspect
    imported non-project declarations without scanning every declaration in
    the Lean environment. -/
def listPythonPrimitiveRegistrationTargets (env : Environment) : Array Name :=
  (pythonPrimitiveRegistrationTargetsExt.getState env).toArray

/-- One persistent primitive-attribute entry together with the module that
    attached it. The owner is part of the boundary audit contract: source
    attributes are owned by the declaration module, while
    `register_python_prim*` entries are owned by the explicit interop module. -/
private structure PythonParamEntry where
  owner : Name
  value : String

/-- Return every parameter attached to `declName` through `attr`, including
    registrations made in a later boundary module. `ParametricAttribute`'s
    standard lookup only checks the module that defines `declName`; the
    `register_python_prim*` commands intentionally attach metadata from a
    different module, so those entries require a full imported-module scan. -/
private def getPythonParamEntriesWithOwners (attr : ParametricAttribute String)
    (env : Environment) (declName : Name) : Array PythonParamEntry := Id.run do
  let localValue? := (attr.ext.getState env).2.find? declName
  let mut entries := #[]
  if let some value := localValue? then
    entries := entries.push { owner := env.header.mainModule, value }
  for _module in env.header.modules, (moduleIdx : ModuleIdx) in 0...* do
    let moduleEntries := attr.ext.getModuleEntries env moduleIdx
    let entry? :=
      if attr.preserveOrder then
        moduleEntries.find? (·.1 == declName)
      else
        moduleEntries.binSearch (declName, "") fun a b => Name.quickLt a.1 b.1
    if let some (_, value) := entry? then
      entries := entries.push {
        owner := env.header.moduleNames[moduleIdx]!
        value
      }
  return entries

private def getPythonParamEntries (attr : ParametricAttribute String)
    (env : Environment) (declName : Name) : Array String :=
  let localValue? := (attr.ext.getState env).2.find? declName
  if localValue?.isNone &&
      !(pythonPrimitiveRegistrationTargetsExt.getState env).contains declName then
    (attr.getParam? env declName).toArray
  else
    (getPythonParamEntriesWithOwners attr env declName).map (·.value)

private def getPythonParam? (attr : ParametricAttribute String)
    (env : Environment) (declName : Name) : Option String :=
  (getPythonParamEntries attr env declName)[0]?

/-- Look up the Python primitive name registered for `declName`, if any. -/
def getPythonPrimName? (env : Environment) (declName : Name) : Option String :=
  getPythonParam? pythonPrimAttr env declName

def getPythonPrimMethod? (env : Environment) (declName : Name) : Option String :=
  getPythonParam? pythonPrimMethodAttr env declName

def getPythonPrimInfix? (env : Environment) (declName : Name) : Option String :=
  getPythonParam? pythonPrimInfixAttr env declName

def getPythonPrimInline? (env : Environment) (declName : Name) : Option String :=
  getPythonParam? pythonPrimInlineAttr env declName

def getPythonEvalContext? (env : Environment) (declName : Name) : Option String :=
  getPythonParam? pythonEvalContextAttr env declName

/-- Module that attached the selected `python_prim*` mapping. Duplicate or
    incompatible mappings are rejected by `validatePythonPrimitiveAttrs`; this
    accessor therefore reports the unique primitive owner and deliberately
    ignores a separately attached evaluation context. -/
def getPythonPrimitiveAnnotationOwner? (env : Environment) (declName : Name) : Option Name :=
  let entries :=
    [getPythonParamEntriesWithOwners pythonPrimAttr env declName,
     getPythonParamEntriesWithOwners pythonPrimMethodAttr env declName,
     getPythonParamEntriesWithOwners pythonPrimInfixAttr env declName,
     getPythonParamEntriesWithOwners pythonPrimInlineAttr env declName]
      |>.foldl (init := #[]) (· ++ ·)
  entries[0]?.map (·.owner)

private def getPythonEvalContextAnnotationOwner?
    (env : Environment) (declName : Name) : Option Name :=
  (getPythonParamEntriesWithOwners pythonEvalContextAttr env declName)[0]?.map (·.owner)

def getPythonExceptionClass? (env : Environment) (declName : Name) : Option String :=
  pythonExceptionAttr.getParam? env declName

/-- Validate the generic exception representation contract. An annotated
    declaration must be a constructor with exactly one runtime field of type
    `Option String`; `none` means no Python message argument and `some s`
    supplies `s`. -/
def validatePythonException (ctorName : Name) : Lean.Meta.MetaM String := do
  let env ← getEnv
  let some cls := getPythonExceptionClass? env ctorName |
    throwError "constructor `{ctorName}` has no python_exception metadata"
  unless isPythonQualifiedName cls do
    throwError "constructor `{ctorName}` has invalid Python exception class `{cls}`"
  let some (.ctorInfo info) := env.find? ctorName |
    throwError "python_exception target `{ctorName}` is not a constructor"
  let runtimeFieldIndices ← runtimeCtorFieldIndices ctorName
  unless runtimeFieldIndices.size == 1 do
    throwError
      "python_exception constructor `{ctorName}` must have exactly one \
       runtime `Option String` field; found {runtimeFieldIndices.size}"
  Lean.Meta.forallTelescopeReducing info.type fun xs _ => do
    let fieldVars := xs.extract (xs.size - info.numFields) xs.size
    let sourceIndex := runtimeFieldIndices[0]!
    let fieldTy ← Lean.Meta.whnf (← Lean.Meta.inferType fieldVars[sourceIndex]!)
    let (fieldHead, fieldArgs) := fieldTy.withApp fun f args => (f, args)
    unless fieldHead.isConstOf ``Option && fieldArgs.size == 1 &&
        fieldArgs[0]!.isConstOf ``String do
      throwError
        "python_exception constructor `{ctorName}` message field has type \
         `{← Lean.Meta.ppExpr fieldTy}`; expected `Option String`"
    pure cls

/-- Validate the mutually-exclusive primitive annotation family at first
    extraction use. This catches metadata imported from older modules as well
    as newly registered attributes. Arity-specific checks remain at the call
    site, where proof/implicit arguments have already been removed. -/
def validatePythonPrimitiveAttrs (env : Environment) (declName : Name) :
    Except String Unit := do
  let registered :=
    [("python_prim", getPythonParamEntries pythonPrimAttr env declName),
     ("python_prim_method", getPythonParamEntries pythonPrimMethodAttr env declName),
     ("python_prim_infix", getPythonParamEntries pythonPrimInfixAttr env declName),
     ("python_prim_inline", getPythonParamEntries pythonPrimInlineAttr env declName),
     ("python_eval_context", getPythonParamEntries pythonEvalContextAttr env declName)]
  for (attrName, values) in registered do
    if values.size > 1 then
      throw s!"`{declName}` has duplicate `{attrName}` registrations: {values}"
  let attrs :=
    [("python_prim", getPythonPrimName? env declName),
     ("python_prim_method", getPythonPrimMethod? env declName),
     ("python_prim_infix", getPythonPrimInfix? env declName),
     ("python_prim_inline", getPythonPrimInline? env declName)]
      |>.filter (·.2.isSome)
  if attrs.length > 1 then
    throw s!"`{declName}` has incompatible Python primitive attributes: {attrs.map (·.1)}"
  match getPythonPrimName? env declName with
  | some pyName =>
      if !isPythonQualifiedName pyName then
        throw s!"`{declName}` has invalid Python primitive name `{pyName}`"
  | none => pure ()
  match getPythonPrimMethod? env declName with
  | some methodName =>
      if !isPythonIdentifier methodName then
        throw s!"`{declName}` has invalid Python method name `{methodName}`"
  | none => pure ()
  match getPythonPrimInfix? env declName with
  | some op =>
      let allowed := ["+", "-", "*", "/", "//", "%", "**", "@",
        "<", "<=", ">", ">=", "==", "!=", "&", "|", "^", "and", "or"]
      if !allowed.contains op then
        throw s!"`{declName}` has unsupported Python infix operator `{op}`"
  | none => pure ()
  if (getPythonEvalContext? env declName).isSome && attrs.isEmpty then
    throw s!"`{declName}` has `python_eval_context` without a `python_prim*` attribute"
  if let some contextOwner := getPythonEvalContextAnnotationOwner? env declName then
    let some primitiveOwner := getPythonPrimitiveAnnotationOwner? env declName |
      throw s!"`{declName}` has `python_eval_context` without a persistent primitive owner"
    if contextOwner != primitiveOwner then
      throw s!"`{declName}` has `python_eval_context` owned by `{contextOwner}` but its primitive mapping is owned by `{primitiveOwner}`"

/-- Count explicit, proof-relevant runtime arguments exactly as primitive
    lowering does. Used to reject impossible method/infix/template command
    registrations before they enter the persistent environment. -/
private def pythonPrimitiveRuntimeArity (declName : Name) : Lean.Meta.MetaM Nat := do
  let info ← getConstInfo declName
  Lean.Meta.forallTelescopeReducing info.type fun xs _ => do
    let mut arity := 0
    for x in xs do
      if (← x.fvarId!.getBinderInfo).isExplicit &&
          !(← Lean.Meta.isProp (← Lean.Meta.inferType x)) then
        arity := arity + 1
    return arity

private def validatePythonPrimitiveRegistrationArity
    (attrName : String) (declName : Name) (value : String) : Lean.Meta.MetaM Unit := do
  let arity ← pythonPrimitiveRuntimeArity declName
  match attrName with
  | "python_prim_method" =>
      if arity == 0 then
        throwError
          "`{declName}` has a `python_prim_method` registration but no explicit runtime receiver"
  | "python_prim_infix" =>
      if arity != 2 then
        throwError
          "`{declName}` has a `python_prim_infix` registration but {arity} explicit runtime arguments; expected 2"
  | "python_prim_inline" =>
      match substituteInline value (Array.replicate arity "") with
      | .ok _ => pure ()
      | .error message =>
          throwError "invalid `python_prim_inline` registration on `{declName}`: {message}"
  | _ => pure ()

/-- Attach primitive metadata to a declaration imported from another module.
    Entries use the same persistent extension as the corresponding
    `ParametricAttribute`; the custom lookup above is what permits the entry
    to live in a boundary module rather than the declaration's source module. -/
private def registerPythonPrimitiveParam (attr : ParametricAttribute String)
    (attrName : String) (declName : Name) (value : String) :
    Lean.Elab.Command.CommandElabM Unit := do
  let env ← getEnv
  unless (getPythonParamEntries attr env declName).isEmpty do
    throwError "`{declName}` already has a `{attrName}` registration"
  let candidate := pythonPrimitiveRegistrationTargetsExt.addEntry
    (attr.ext.addEntry env (declName, value)) declName
  match validatePythonPrimitiveAttrs candidate declName with
  | .error message => throwError message
  | .ok () => pure ()
  Lean.Elab.Command.liftTermElabM do
    validatePythonPrimitiveRegistrationArity attrName declName value
  setEnv candidate

/-- Command forms of the primitive annotation family for imported
    declarations. They are intended for explicit boundary modules; ordinary
    source-owned definitions should continue to use `@[python_prim*]`. -/
syntax (name := registerPythonPrimCmd)
  "register_python_prim" ident str : command
syntax (name := registerPythonPrimInlineCmd)
  "register_python_prim_inline" ident str : command
syntax (name := registerPythonPrimMethodCmd)
  "register_python_prim_method" ident str : command
syntax (name := registerPythonPrimInfixCmd)
  "register_python_prim_infix" ident str : command
syntax (name := registerPythonEvalContextCmd)
  "register_python_eval_context" ident str : command

open Lean Elab Command in
@[command_elab registerPythonPrimCmd]
def elabRegisterPythonPrim : CommandElab := fun stx => do
  match stx with
  | `(register_python_prim $n:ident $value:str) =>
      let declName ← liftCoreM <| Lean.realizeGlobalConstNoOverloadCore n.getId
      registerPythonPrimitiveParam pythonPrimAttr "python_prim" declName value.getString
  | _ => Lean.Elab.throwUnsupportedSyntax

open Lean Elab Command in
@[command_elab registerPythonPrimInlineCmd]
def elabRegisterPythonPrimInline : CommandElab := fun stx => do
  match stx with
  | `(register_python_prim_inline $n:ident $value:str) =>
      let declName ← liftCoreM <| Lean.realizeGlobalConstNoOverloadCore n.getId
      registerPythonPrimitiveParam
        pythonPrimInlineAttr "python_prim_inline" declName value.getString
  | _ => Lean.Elab.throwUnsupportedSyntax

open Lean Elab Command in
@[command_elab registerPythonPrimMethodCmd]
def elabRegisterPythonPrimMethod : CommandElab := fun stx => do
  match stx with
  | `(register_python_prim_method $n:ident $value:str) =>
      let declName ← liftCoreM <| Lean.realizeGlobalConstNoOverloadCore n.getId
      registerPythonPrimitiveParam
        pythonPrimMethodAttr "python_prim_method" declName value.getString
  | _ => Lean.Elab.throwUnsupportedSyntax

open Lean Elab Command in
@[command_elab registerPythonPrimInfixCmd]
def elabRegisterPythonPrimInfix : CommandElab := fun stx => do
  match stx with
  | `(register_python_prim_infix $n:ident $value:str) =>
      let declName ← liftCoreM <| Lean.realizeGlobalConstNoOverloadCore n.getId
      registerPythonPrimitiveParam
        pythonPrimInfixAttr "python_prim_infix" declName value.getString
  | _ => Lean.Elab.throwUnsupportedSyntax

open Lean Elab Command in
@[command_elab registerPythonEvalContextCmd]
def elabRegisterPythonEvalContext : CommandElab := fun stx => do
  match stx with
  | `(register_python_eval_context $n:ident $value:str) =>
      let declName ← liftCoreM <| Lean.realizeGlobalConstNoOverloadCore n.getId
      registerPythonPrimitiveParam
        pythonEvalContextAttr "python_eval_context" declName value.getString
  | _ => Lean.Elab.throwUnsupportedSyntax

/-- Look up the Python class/field spec registered for an inductive
    constructor, if any. Returns `none` for plain constructors that
    pyExprIR's default lowering should handle (structure projections,
    `arg{i}` fallback).

    When `indexHead?` is supplied (the head Name of the inductive's
    first explicit type argument — e.g. `PrivJail.ValueKind.int64`
    for a discriminant of type `ValueDomainSpec .int64`), the kind-
    specific entry registered via `register_python_ctor_at` wins.
    Otherwise the kind-agnostic entry (registered via
    `@[python_ctor]` / `register_python_ctor`) is returned. -/
def getPythonCtorSpec? (env : Environment) (declName : Name)
    (indexHead? : Option Name := none) : Option PythonCtorSpec :=
  match (pythonCtorExt.getState env).find? declName with
  | none      => none
  | some []   => none
  | some specs =>
      let specific? :=
        match indexHead? with
        | none   => none
        | some h => specs.find? fun s => s.indexHead? == some h
      match specific? with
      | some s => some s
      | none   => specs.find? fun s => s.indexHead?.isNone

/-- Validate constructor metadata before it reaches either expression or
    matcher lowering. Field names must be unique identifiers, registrations
    for the same index must be unique, and the declared field count must
    match Lean constructor data fields. -/
def validatePythonCtorSpec (declName : Name)
    (spec : PythonCtorSpec) : Lean.Meta.MetaM (Array Nat) := do
  if !isPythonQualifiedName spec.className then
    throwError "constructor `{declName}` has invalid Python class name `{spec.className}`"
  for field in spec.fields do
    if !isPythonIdentifier field then
      throwError "constructor `{declName}` has invalid Python field name `{field}`"
  if spec.fields.toList.eraseDups.length != spec.fields.size then
    throwError "constructor `{declName}` has duplicate Python fields `{spec.fields}`"
  let env ← getEnv
  let specs := (pythonCtorExt.getState env).find? declName |>.getD []
  if (specs.filter (fun s => s.indexHead? == spec.indexHead?)).length != 1 then
    throwError "constructor `{declName}` has duplicate registrations for index `{spec.indexHead?}`"
  let runtimeFieldIndices ← runtimeCtorFieldIndices declName
  if spec.representation == .classRef && !runtimeFieldIndices.isEmpty then
    throwError
      "constructor `{declName}` uses `python_class_ref` but has \
       {runtimeFieldIndices.size} runtime data fields"
  if runtimeFieldIndices.size != spec.fields.size then
    throwError
      "constructor `{declName}` has {runtimeFieldIndices.size} runtime data fields \
       after proof erasure but metadata declares {spec.fields.size} fields"
  return runtimeFieldIndices

/-! ### Opaque representation boundaries -/

/-- Persistent metadata for declarations whose runtime representation is
    intentionally opaque to generic extraction. Boundary modules register a
    reason; lowerers enforce the policy without declaration-specific checks. -/
initialize pythonForbiddenExtractionExt :
    SimplePersistentEnvExtension (Name × String) (NameMap String) ←
  registerSimplePersistentEnvExtension {
    name := `pythonForbiddenExtractionExt
    addImportedFn := fun arr =>
      arr.foldl (init := ∅) fun acc sub =>
        sub.foldl (init := acc) fun m (n, reason) => m.insert n reason
    addEntryFn := fun m (n, reason) => m.insert n reason
  }

def pythonForbiddenExtractionReason? (env : Environment) (declName : Name) :
    Option String :=
  (pythonForbiddenExtractionExt.getState env).find? declName

syntax (name := registerPythonForbiddenExtractionCmd)
  "register_python_forbidden_extraction " ident str : command

open Lean Elab Command in
@[command_elab registerPythonForbiddenExtractionCmd]
def elabRegisterPythonForbiddenExtraction : CommandElab := fun stx => do
  match stx with
  | `(register_python_forbidden_extraction $n:ident $reason:str) =>
      let declName ← resolveGlobalConstNoOverload n
      liftCoreM <| Lean.modifyEnv fun env =>
        pythonForbiddenExtractionExt.addEntry env (declName, reason.getString)
  | _ => Lean.Elab.throwUnsupportedSyntax

end PrivJail
