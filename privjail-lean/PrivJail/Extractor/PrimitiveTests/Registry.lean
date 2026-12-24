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
import PrivJail.Extractor.PrimitiveAudit

open Lean
open Lean Elab Command

namespace PrivJail.Extractor.PrimitiveTests

/-! The coverage index is derived from the fixture term itself.  No source file
maintains a separate hand-written case-ID list: the canonical registration
command evaluates the same `List Json` used by the parity runner and groups
only its observed terminal declarations.  Python tests remain responsible for
executing those cases and comparing their results with the backend. -/

structure Coverage where
  declaration : String
  caseIds : Array String
  successfulCaseIds : Array String
  deriving Repr, ToJson, Inhabited

structure RegistryDocument where
  schemaVersion : Nat := 2
  coverage : Array Coverage
  deriving Repr, ToJson

initialize primitiveTestRegistryExt :
    SimplePersistentEnvExtension Coverage (Array Coverage) ←
  registerSimplePersistentEnvExtension {
    name := `primitiveTestRegistryExt
    addImportedFn := fun arrays => arrays.foldl (init := #[]) fun acc entries => acc ++ entries
    addEntryFn := fun entries entry => entries.push entry
  }

def coverage (env : Environment) : Array Coverage :=
  primitiveTestRegistryExt.getState env

private structure Observation where
  id : String
  declaration : String
  parity : Bool

private def caseDeclaration (json : Json) : Except String String := do
  match json.getObjVal? "steps" with
  | .ok stepsJson =>
      let steps ← fromJson? (α := Array Json) stepsJson
      if steps.isEmpty then
        throw "fixture pipeline has no steps"
      (steps[steps.size - 1]!).getObjValAs? String "declaration"
  | .error _ => json.getObjValAs? String "declaration"

private def parseObservation (json : Json) : Except String Observation := do
  let id ← json.getObjValAs? String "id"
  if id.isEmpty then
    throw "primitive fixture case ID must be non-empty"
  let declaration ← caseDeclaration json
  if declaration.isEmpty then
    throw s!"primitive fixture `{id}` has an empty observed declaration"
  let admitted ← json.getObjValAs? Bool "admitted"
  let mode ← match json.getObjVal? "mode" with
    | .ok value =>
        match fromJson? (α := String) value with
        | .ok mode => pure mode
        | .error message => throw s!"primitive fixture `{id}` has invalid mode: {message}"
    | .error _ => pure "parity"
  unless ["parity", "contract_rejection", "backend_error"].contains mode do
    throw s!"primitive fixture `{id}` has unsupported mode `{mode}`"
  let status? ← match json.getObjVal? "expected" with
    | .ok expected => some <$> expected.getObjValAs? String "status"
    | .error _ => pure none
  return {
    id
    declaration
    parity := mode == "parity" && admitted && status? == some "ok"
  }

private def sortedUnique (values : Array String) : Array String :=
  values.qsort (· < ·) |>.toList.eraseDups.toArray

private def deriveCoverage (cases : List Json) : Except String (Array Coverage) := do
  let mut groups : Array Coverage := #[]
  let mut allIds : Array String := #[]
  for json in cases do
    let observation ← parseObservation json
    if allIds.contains observation.id then
      throw s!"duplicate primitive fixture case ID `{observation.id}`"
    allIds := allIds.push observation.id
    match groups.findIdx? (·.declaration == observation.declaration) with
    | some index =>
        let some current := groups[index]? | throw "coverage group index out of bounds"
        groups := groups.set! index {
          declaration := current.declaration
          caseIds := current.caseIds.push observation.id
          successfulCaseIds :=
            if observation.parity then current.successfulCaseIds.push observation.id
            else current.successfulCaseIds
        }
    | none =>
        groups := groups.push {
          declaration := observation.declaration
          caseIds := #[observation.id]
          successfulCaseIds := if observation.parity then #[observation.id] else #[]
        }
  return (groups.map fun group : Coverage =>
    ({
      declaration := group.declaration
      caseIds := sortedUnique group.caseIds
      successfulCaseIds := sortedUnique group.successfulCaseIds
    } : Coverage)).qsort (fun a b => a.declaration < b.declaration)

private def registerCoverage (derived : Array Coverage) : CommandElabM Unit := do
  let env ← getEnv
  let existing := coverage env
  for entry in derived do
    unless !(existing.any (·.declaration == entry.declaration)) do
      throwError s!"duplicate primitive fixture coverage for `{entry.declaration}`"
  setEnv (derived.foldl (init := env) fun current entry =>
    primitiveTestRegistryExt.addEntry current entry
  )

syntax (name := registerPythonPrimitiveFixturesCmd)
  "register_python_primitive_fixtures" term : command

@[command_elab registerPythonPrimitiveFixturesCmd]
def elabRegisterPythonPrimitiveFixtures : CommandElab := fun stx => do
  match stx with
  | `(register_python_primitive_fixtures $value:term) =>
      let values ← liftTermElabM <| unsafe Term.evalTerm (List Json)
        (mkApp (mkConst ``List [Level.zero]) (mkConst ``Json)) value
      match deriveCoverage values with
      | .ok derived => registerCoverage derived
      | .error message => throwError message
  | _ => throwUnsupportedSyntax

private def missingText (boundary : PrimitiveAudit.Boundary) (suffix : String) : String :=
  s!"primitive fixture coverage {suffix} for `{boundary.declaration}` " ++
    s!"({boundary.declarationModule}.lean:{boundary.declarationLine}, annotationOwner " ++
    s!"`{boundary.annotationOwner}`, attachment `{boundary.attachment}`)"

def registryWarnings : MetaM (Array String) := do
  let env ← getEnv
  let boundaries ← PrimitiveAudit.inventory
  let registered := coverage env
  let mut warnings : Array String := #[]
  for declaration in sortedUnique (registered.map (·.declaration)) do
    let entries := registered.filter (·.declaration == declaration)
    if entries.size > 1 then
      warnings := warnings.push (
        s!"duplicate primitive fixture coverage for `{declaration}` " ++
          s!"({entries.size} imported registrations)")
  for boundary in boundaries do
    let entries := registered.filter (·.declaration == boundary.declaration)
    if entries.isEmpty then
      warnings := warnings.push (missingText boundary "missing")
    else if entries.size == 1 then
      let entry := entries[0]!
      if entry.successfulCaseIds.isEmpty then
        warnings := warnings.push (missingText boundary "has no admitted parity success")
  for declaration in sortedUnique (registered.map (·.declaration)) do
    unless boundaries.any (·.declaration == declaration) do
      let caseIds := registered.filter (·.declaration == declaration) |>.flatMap (·.caseIds)
      warnings := warnings.push (
        s!"stale primitive fixture coverage `{declaration}` " ++
          s!"(case IDs: {(sortedUnique caseIds).toList})")
  return warnings

def renderRegistry : MetaM String := do
  let document : RegistryDocument := {
    coverage := (coverage (← getEnv)).qsort (fun a b => a.declaration < b.declaration)
  }
  pure (Json.pretty (toJson document) 120)

elab "#write_python_primitive_test_registry " path:str : command => do
  Command.liftTermElabM do
    IO.FS.writeFile path.getString (← renderRegistry)

elab "#warn_python_primitive_test_registry" : command => do
  Command.liftTermElabM do
    for warning in ← registryWarnings do
      logWarning warning

end PrivJail.Extractor.PrimitiveTests
