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

import PrivJail.PrivTerm.Common
import PrivJail.PrivTerm.Scalar
import PrivJail.PrivTerm.NDArray
import PrivJail.PrivTerm.Series
import PrivJail.PrivTerm.DataFrame
import PrivJail.PrivTerm.AggNDArray
import PrivJail.PrivTerm.AggSeries
import PrivJail.PrivTerm.AggDataFrame

/-! Import hub for privacy-tracked value types.

Each term family owns its structure and semantic predicates in a
dedicated module. Importing `PrivJail.PrivTerm` exposes the complete
set of scalar, ndarray, Series, DataFrame, and aggregate term types together
with their explicit project-runtime representation boundaries. -/
