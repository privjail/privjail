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

import PrivJail.Rules.NDArray.Impls.ValueOps
import PrivJail.Rules.NDArray.Impls.Structural
import PrivJail.Rules.NDArray.Impls.Quantize
import PrivJail.Rules.NDArray.Impls.Cellwise
import PrivJail.Rules.NDArray.Impls.ClipNormalize
import PrivJail.Rules.NDArray.Impls.Reductions
import PrivJail.Rules.NDArray.Impls.Transpose
import PrivJail.Rules.NDArray.Impls.FloatOps
import PrivJail.Rules.NDArray.Impls.MetadataReshape
import PrivJail.Rules.NDArray.Impls.AggregateConversions
import PrivJail.Rules.NDArray.Impls.UIntGather

/-! Import hub for feature-split private-NDArray runtime implementations.
Each executable definition is owned by the feature whose proofs verify it. -/
