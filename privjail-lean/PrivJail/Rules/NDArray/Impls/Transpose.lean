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

import PrivJail.RuleInterface
import PrivJail.Raw.Numpy
import PrivJail.Rules.NDArray.Impls.ValueOps

namespace PrivJail

/-! Executable rank-2 transpose implementation for private NDArrays. -/

/-! Transpose the two axes of a rank-2 dynamic ndarray.
    Restricted to rank-2 pshape `[d₁, d₂]` (record axis ∈ {0, 1}).
    Higher-rank transpose would require a general n-axis transpose theorem,
    deferred. Runtime rank is checked by an executable value-level guard;
    the raw swap itself is the default-free dtype-generic `swapAxes01`
    primitive. -/

@[reducible, python_unfold]
def transposeNDArrayOutput (v : PrivNDArray) (d₁ d₂ : PrivDim) : PrivNDArray :=
  { storage := v.storage.swapAxes01
    pshape := [d₂, d₁]
    align := v.align
    bound := v.bound
    domain := v.domain
    maxRecords := v.maxRecords }

@[python_unfold]
def transposeNDArrayResult (v : PrivNDArray) :
    Result PrivJailError PrivNDArray :=
  match v.pshape with
  | [dim1, dim2] =>
      if v.value.rankAtLeast2 then
        .ok (transposeNDArrayOutput v dim1 dim2)
      else
        .error .shapeMismatch
  | _ => .error .notImplementedError

@[reducible] def transposeNDArrayImpl :
    RuleImpl [.privNDArray] .privNDArray :=
  fun env c => (transposeNDArrayResult (env.lookup .here), c)


end PrivJail
