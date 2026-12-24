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
import PrivJail.Raw.Pandas
import PrivJail.Extractor.Attributes

namespace PrivJail

/-- Row-level shape as a private bounded row count and public column count. -/
@[reducible] def shapeRowDataFrameImpl : RuleImpl [.privDataFrame] (.pair .privNat (.pub Int)) :=
  fun env c =>
    let df := env.lookup .here
    match df.unit with
    | .user _ _ => (.error .domainMismatch, c)
    | .row => (.ok (⟨df.value.nrows, df.bound⟩, Int.ofNat df.domain.length), c)

end PrivJail
