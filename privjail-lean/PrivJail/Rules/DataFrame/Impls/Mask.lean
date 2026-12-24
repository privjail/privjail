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

@[reducible] def maskDataFrameImpl :
    RuleImpl [.privDataFrame, .privSeries] (.privDataFrame) :=
  fun env c =>
    let df := env.lookup .here
    let mask := env.lookup (.there .here)
    -- User-level masking uses the unit-aware rule, which preserves the
    -- user key and max-frequency metadata.
    match df.unit with
    | .user _ _ => (.error .domainMismatch, c)
    | .row =>
        -- Arm order matches `ValueDomain`'s ctor declaration order so the
        -- Python extractor's positional fallback can label each arm correctly.
        match mask.domain with
        | .int64 _ => (.error .domainMismatch, c)
        | .nullableInt64 _ => (.error .domainMismatch, c)
        | .uint64 _ => (.error .domainMismatch, c)
        | .nullableUInt64 _ => (.error .domainMismatch, c)
        | .bool _ =>
            if df.align = mask.align then
              (.ok { value := df.value.maskRowsBySeries mask.value,
                     domain := df.domain,
                     unit := df.unit,
                     maxRecords := df.maxRecords,
                     align := c,
                     bound := df.bound }, c + 1)
            else (.error .alignmentMismatch, c)
        | .nullableBool _ => (.error .domainMismatch, c)
        | .string _ => (.error .domainMismatch, c)
        | .nullableString _ => (.error .domainMismatch, c)
        | .float64 _ => (.error .domainMismatch, c)
        | .nullableFloat64 _ => (.error .domainMismatch, c)


end PrivJail
