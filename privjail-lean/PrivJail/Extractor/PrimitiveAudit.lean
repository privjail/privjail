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

import Lean.Elab.DeclarationRange
import PrivJail.Extractor.Attributes

/-!
# Python primitive audit inventory

This module exposes a read-only view of the Python primitive attributes already
registered in a Lean environment.  It deliberately does not participate in
lowering: tests import the application modules first, then use this API to
compare the discovered boundaries with the reviewed contract manifest.
-/

open Lean Meta
open Lean Elab Command

namespace PrivJail.Extractor.PrimitiveAudit

/-- One erased proposition parameter available to justify a primitive contract. -/
structure ErasedProofParameter where
  name : String
  type : String
  deriving Repr, ToJson

/-- One declaration that replaces its Lean body with a Python operation. -/
structure Boundary where
  declaration : String
  declarationModule : String
  declarationLine : Nat
  annotationOwner : String
  attachment : String
  kind : String
  operation : String
  evalContext : Option String
  erasedProofParameters : Array ErasedProofParameter
  deriving Repr, ToJson

/-- A source-level computational definition without a Python primitive boundary. -/
structure NonBoundaryDefinition where
  declaration : String
  declarationModule : String
  declarationLine : Nat
  type : String
  deriving Repr, ToJson

/-- An extraction directive attached in a raw layer that must stay independent
    of Python lowering. -/
structure MisplacedExtractionDirective where
  declaration : String
  declarationModule : String
  declarationLine : Nat
  directive : String
  deriving Repr, ToJson

/-- Versioned environment document consumed by the Python audit. -/
structure InventoryDocument where
  schemaVersion : Nat := 8
  boundaries : Array Boundary
  declarations : Array String
  nonBoundaryDefinitions : Array NonBoundaryDefinition
  misplacedExtractionDirectives : Array MisplacedExtractionDirective
  deriving Repr, ToJson

private def primitiveKindAndOperation?
    (env : Environment) (declName : Name) : Option (String × String) :=
  if let some operation := getPythonPrimName? env declName then
    some ("python_prim", operation)
  else if let some operation := getPythonPrimInline? env declName then
    some ("python_prim_inline", operation)
  else if let some operation := getPythonPrimMethod? env declName then
    some ("python_prim_method", operation)
  else if let some operation := getPythonPrimInfix? env declName then
    some ("python_prim_infix", operation)
  else
    none

private def declarationLine (declName : Name) : CoreM Nat := do
  let some ranges <- findDeclarationRanges? declName | return 0
  return ranges.selectionRange.pos.line

private def erasedProofParameters (declName : Name) : MetaM (Array ErasedProofParameter) := do
  let info ← getConstInfo declName
  forallTelescopeReducing info.type fun parameters _ => do
    let mut result := #[]
    for parameter in parameters do
      let type ← inferType parameter
      if ← isProp type then
        result := result.push {
          name := (← getFVarLocalDecl parameter).userName.toString
          type := (← ppExpr type).pretty
        }
    return result

private def isProjectModule (moduleName : String) : Bool :=
  moduleName == "PrivJail" || moduleName.startsWith "PrivJail."

private def declarationModuleName (env : Environment) (declName : Name) : String :=
  match env.getModuleIdxFor? declName with
  | some moduleIdx => env.header.moduleNames[moduleIdx]!.toString
  | none => env.header.mainModule.toString

private def boundaryFor? (env : Environment) (moduleName : String)
    (declName : Name) : MetaM (Option Boundary) := do
  if (getPythonEvalContext? env declName).isSome &&
      (primitiveKindAndOperation? env declName).isNone then
    match validatePythonPrimitiveAttrs env declName with
    | .error message =>
        throwError "invalid Python extraction metadata on `{declName}`: {message}"
    | .ok () =>
        throwError "internal audit error: orphan evaluation context on `{declName}`"
  let some (kind, operation) := primitiveKindAndOperation? env declName |
    return none
  match validatePythonPrimitiveAttrs env declName with
  | .error message =>
      throwError "invalid Python primitive `{declName}`: {message}"
  | .ok () => pure ()
  let some annotationOwner := getPythonPrimitiveAnnotationOwner? env declName |
    throwError "Python primitive `{declName}` has no persistent annotation owner"
  let ownerName := annotationOwner.toString
  if !isProjectModule ownerName then
    return none
  let attachment := if ownerName == moduleName then "direct" else "posthoc"
  return some {
    declaration := declName.toString
    declarationModule := moduleName
    declarationLine := ← declarationLine declName
    annotationOwner := ownerName
    attachment
    kind
    operation
    evalContext := getPythonEvalContext? env declName
    erasedProofParameters := ← erasedProofParameters declName
  }

/-- Discover every Python primitive boundary owned by an imported `PrivJail.*`
module, including post-hoc registrations on Lean core declarations.

The result is sorted by source module, source line, and declaration name so its
JSON representation is stable and reviewable.
-/
def inventory : MetaM (Array Boundary) := do
  let env <- getEnv
  let mut boundaries : Array Boundary := #[]
  let mut visited : NameSet := {}
  -- Direct project boundaries, including forbidden registrations on project
  -- declarations, are discoverable by scanning project modules only.
  for h : moduleIdx in [:env.header.moduleData.size] do
    let moduleName := env.header.moduleNames[moduleIdx]!.toString
    if isProjectModule moduleName then
      for info in env.header.moduleData[moduleIdx].constants do
        visited := visited.insert info.name
        if let some boundary ← boundaryFor? env moduleName info.name then
          boundaries := boundaries.push boundary
  -- Explicit post-hoc registrations are indexed when attached, so core and
  -- standard-library targets can be audited directly without an all-module
  -- declaration scan.
  for declName in listPythonPrimitiveRegistrationTargets env do
    unless visited.contains declName do
      let moduleName := declarationModuleName env declName
      if let some boundary ← boundaryFor? env moduleName declName then
        boundaries := boundaries.push boundary
  return boundaries.qsort fun a b =>
    a.declarationModule < b.declarationModule ||
      (a.declarationModule == b.declarationModule &&
        (a.declarationLine < b.declarationLine ||
          (a.declarationLine == b.declarationLine && a.declaration < b.declaration)))

private def environmentDeclarations : CoreM (Array String) := do
  let env ← getEnv
  let mut declarations : Array String := #[]
  for h : moduleIdx in [:env.header.moduleData.size] do
    let moduleName := env.header.moduleNames[moduleIdx]!.toString
    if isProjectModule moduleName then
      for info in env.header.moduleData[moduleIdx].constants do
        declarations := declarations.push info.name.toString
  for declName in listPythonPrimitiveRegistrationTargets env do
    if let some owner := getPythonPrimitiveAnnotationOwner? env declName then
      if isProjectModule owner.toString then
        declarations := declarations.push declName.toString
  return declarations.toList.eraseDups.toArray.qsort (fun a b => a < b)

private def isDefinitionOrTheorem : ConstantInfo -> Bool
  | .defnInfo _ => true
  | .opaqueInfo _ => true
  | .thmInfo _ => true
  | _ => false

private def isCompilerGeneratedDefinition (env : Environment) (declName : Name) : CoreM Bool := do
  if declName.isInternalDetail || isAuxRecursor env declName || isNoConfusion env declName then
    return true
  return ← isMatcher declName

private def primitiveOwnershipModule (moduleName : String) : Bool :=
  moduleName == "PrivJail.Raw.Pandas.Primitive" ||
    moduleName == "PrivJail.Raw.Numpy.Primitive"

private def extractionIndependentRawModule (moduleName : String) : Bool :=
  moduleName == "PrivJail.Raw.Pandas.Model" ||
    moduleName == "PrivJail.Raw.Numpy.Model" ||
    moduleName == "PrivJail.Raw.Pandas.Proofs" ||
    moduleName.startsWith "PrivJail.Raw.Pandas.Proofs." ||
    moduleName == "PrivJail.Raw.Numpy.Proofs" ||
    moduleName.startsWith "PrivJail.Raw.Numpy.Proofs."

/-- Find source-level declarations that do not declare a Python primitive boundary.

Primitive ownership modules contain boundary definitions only. Reference workers and predicates
belong in Model or Derived modules; theorem-bearing material belongs under Proofs. The check
uses environment declaration kinds and source ranges rather than parsing Lean source.
Equation-compiler declarations are excluded; source theorems are reported because they belong in
the companion `Proofs` tree.
-/
private def nonBoundaryDefinitions : MetaM (Array NonBoundaryDefinition) := do
  let env <- getEnv
  let mut definitions : Array NonBoundaryDefinition := #[]
  for h : moduleIdx in [:env.header.moduleData.size] do
    let moduleName := env.header.moduleNames[moduleIdx]!.toString
    if primitiveOwnershipModule moduleName then
      for info in env.header.moduleData[moduleIdx].constants do
        if isDefinitionOrTheorem info && (primitiveKindAndOperation? env info.name).isNone &&
            !(← isCompilerGeneratedDefinition env info.name) then
          let line <- declarationLine info.name
          if line > 0 then
            definitions := definitions.push {
              declaration := info.name.toString
              declarationModule := moduleName
              declarationLine := line
              type := (← ppExpr info.type).pretty
            }
  return definitions.qsort fun a b =>
    a.declarationModule < b.declarationModule ||
      (a.declarationModule == b.declarationModule &&
        (a.declarationLine < b.declarationLine ||
          (a.declarationLine == b.declarationLine && a.declaration < b.declaration)))

/-- Find Python lowering directives in raw semantic-model and proof modules.

`Model` describes executable Lean semantics without knowing about extraction;
`Proofs` establishes properties of those semantics. Only `Primitive` owns
trusted Python boundaries, while `Derived` may request generic unfolding or a
generated helper.
-/
private def misplacedExtractionDirectives : CoreM (Array MisplacedExtractionDirective) := do
  let env <- getEnv
  let unfolds := (listPythonUnfolds env).toList
  let helpers := (listPythonHelpers env).toList
  let mut directives : Array MisplacedExtractionDirective := #[]
  for h : moduleIdx in [:env.header.moduleData.size] do
    let moduleName := env.header.moduleNames[moduleIdx]!.toString
    if extractionIndependentRawModule moduleName then
      for info in env.header.moduleData[moduleIdx].constants do
        let line <- declarationLine info.name
        if line > 0 then
          if unfolds.contains info.name then
            directives := directives.push {
              declaration := info.name.toString
              declarationModule := moduleName
              declarationLine := line
              directive := "python_unfold"
            }
          if helpers.contains info.name then
            directives := directives.push {
              declaration := info.name.toString
              declarationModule := moduleName
              declarationLine := line
              directive := "python_helper"
            }
  return directives.qsort fun a b =>
    a.declarationModule < b.declarationModule ||
      (a.declarationModule == b.declarationModule &&
        (a.declarationLine < b.declarationLine ||
          (a.declarationLine == b.declarationLine &&
            (a.declaration < b.declaration ||
              (a.declaration == b.declaration && a.directive < b.directive)))))

/-- Render the versioned environment inventory as deterministic JSON. -/
def renderInventory : MetaM String := do
  let document : InventoryDocument := {
    boundaries := ← inventory
    declarations := ← environmentDeclarations
    nonBoundaryDefinitions := ← nonBoundaryDefinitions
    misplacedExtractionDirectives := ← misplacedExtractionDirectives
  }
  return Json.pretty (toJson document) 120

/-- Write the current inventory to `path`. Intended for test drivers. -/
def writeInventory (path : System.FilePath) : MetaM Unit := do
  IO.FS.writeFile path (← renderInventory)

/-- Emit the environment inventory for an audit/test driver.

The driver imports the application before invoking this command, so imported
module metadata and persistent primitive attributes are the source of truth.
The inventory records the persistent entry's owner module and derives direct
versus post-hoc attachment from it. Source ranges for a post-hoc command are
not retained by the extension, so only its optional line remains manifest
metadata.
-/
elab "#write_python_primitive_inventory " path:str : command => do
  Command.liftTermElabM do
    writeInventory path.getString

end PrivJail.Extractor.PrimitiveAudit
