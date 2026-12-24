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

import PrivJail.Extractor.PrimitiveTests.FixtureAll

/-!
# Primitive correspondence fixtures

Compatibility writer for the historical extractor command. Case constructors
live in the domain modules below `PrimitiveTests.Profiles`; coverage is derived
from the same ordered fixture list imported here.
-/

open Lean
open Lean Elab Command

namespace PrivJail.Extractor.PrimitiveParityFixtures

def fixtures : Json :=
  Json.mkObj [
    ("schema_version", 1),
    ("cases", toJson PrimitiveTests.allCases)
  ]

def writeFixtures (path : System.FilePath) : IO Unit :=
  IO.FS.writeFile path (Json.pretty fixtures 120)

elab "#write_python_primitive_parity_fixtures " path:str : command => do
  Command.liftTermElabM do
    writeFixtures path.getString

end PrivJail.Extractor.PrimitiveParityFixtures
