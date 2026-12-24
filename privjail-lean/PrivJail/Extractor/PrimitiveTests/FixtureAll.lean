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
import PrivJail.Extractor.PrimitiveTests.Profiles.Scalar
import PrivJail.Extractor.PrimitiveTests.Profiles.NDArray
import PrivJail.Extractor.PrimitiveTests.Profiles.Pandas

open Lean

namespace PrivJail.Extractor.PrimitiveTests

/-! Ordered fixture aggregation shared by the parity writer and the coverage
registration module.  The extraction driver imports the compiled registration
module; it does not reevaluate these expected values for each template. -/
def allCases : List Json :=
  Profiles.Scalar.cases ++
  Profiles.NDArray.initialCases ++
  Profiles.NDArray.clipCases ++
  Profiles.Pandas.clipCases ++
  Profiles.NDArray.numericCases ++
  Profiles.Pandas.initialCases ++
  Profiles.NDArray.trailingCases ++
  Profiles.Pandas.trailingCases ++
  Profiles.Pandas.dataFrameCoverageCases ++
  Profiles.Scalar.representationCoveragePrefixCases ++
  Profiles.Pandas.representationCoverageCases ++
  Profiles.NDArray.representationCoverageSuffixCases ++
  Profiles.NDArray.coverageCases ++
  Profiles.Pandas.seriesCoverageCases

end PrivJail.Extractor.PrimitiveTests
