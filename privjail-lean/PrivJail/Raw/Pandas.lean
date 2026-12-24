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

import PrivJail.Raw.Pandas.Proofs

/-!
  Raw (untracked) DataFrame primitives — pandas-style ADTs and pure
  operations, no privacy / domain concepts. Mirrors what a Python
  backend would expose as raw column/row manipulation.

  Domain-side checks (`ProdDomain.checkDataFrame`,
  `ValueDomain.checkColumn`, `ValueDomain.categoricalTargets`,
  `ProdDomain.categoricalAt`) live in `PrivTerm.lean` because they
  bridge the raw layer with the `Domain` types.

  This file is the public import hub. The implementation is split
  across:
  - `Basic.lean`: raw ADTs and representation-independent accessors.
  - `Model.lean`: pure list, row, and cell reference semantics.
  - `Primitive.lean`: pandas-facing primitive operations and Python
    attributes.
  - `Derived.lean`: derived pipelines built from primitives.
  - `Validity.lean`: structural representation invariants.
  - `Proofs.lean`: theorem-heavy bridge material.

  Python representation and positional bridges for these carriers live in
  the matching model, primitive, derived, and proof layers under this module.
-/

namespace PrivJail

-- Definitions live in the split modules imported above; this namespace is
-- intentionally empty.

end PrivJail
