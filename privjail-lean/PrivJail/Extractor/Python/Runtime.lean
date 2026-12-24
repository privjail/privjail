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

import PrivJail.Extractor.Attributes
import PrivJail.PrivTerm

/-! Posthoc Python registrations for non-raw PrivJail runtime metadata. -/

namespace PrivJail

register_python_prim_inline IntDomain.lo?
  "(some({0}.lo) if {0}.lo is not None else none())"
register_python_prim_inline IntDomain.hi?
  "(some({0}.hi) if {0}.hi is not None else none())"
register_python_prim IntDomain.interval "interval"
register_python_prim FloatDomain.interval "floatInterval"
register_python_prim_inline ValueKind.directMkDomain "{0}({1})"

register_python_prim_inline NDArrayFloat64LatticeProvenance.linfBound? "{0}.linf"
register_python_prim_inline NDArrayFloat64LatticeProvenance.l1Bound? "{0}.l1"
register_python_prim_inline NDArrayFloat64LatticeProvenance.l2Bound? "{0}.l2"

register_python_prim_inline PrivNDArrayStorage.value "{0}.value"
register_python_prim_inline PrivNDArrayStorage.reshape "{0}.reshape({1})"
register_python_prim_inline PrivNDArrayStorage.swapAxes01 "{0}.swapAxes01()"

end PrivJail
