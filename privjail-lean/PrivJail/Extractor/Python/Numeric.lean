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
import PrivJail.Numeric

/-! Python registrations for backend-independent numeric and list helpers. -/

namespace PrivJail

register_python_prim_inline Float.isFinite "math.isfinite({0})"
register_python_prim_inline ScalarPrim.floatBitsExact "np.float64({0}).view(np.uint64)"
register_python_prim_inline ScalarPrim.floatCeil "np.ceil({0})"
register_python_prim_inline ScalarPrim.floatAbs "abs({0})"
register_python_prim_inline ScalarPrim.floatNeg "(-{0})"
register_python_prim_inline ScalarPrim.floatToInt64 "int({0})"
register_python_prim_method ScalarPrim.natBitLength "bit_length"
register_python_prim_inline ScalarPrim.natToFloat "float({0})"
register_python_prim_inline ScalarPrim.pow2NegNat "(2.0 ** (-int({0})))"
register_python_prim_inline ScalarPrim.natIsqrt "math.isqrt({0})"
register_python_prim_inline ScalarPrim.sqrtFloat "math.sqrt({0})"

register_python_prim_inline List.take "{1}[:{0}]"
register_python_prim_inline List.count "list({1}).count({0})"
register_python_prim_inline List.natProd "math.prod({0})"
register_python_unfold catCount
register_python_unfold catHist

end PrivJail
