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

@[reducible] def dataFrameColumnsImpl :
    RuleImpl [.privDataFrame] (.pub (List String)) :=
  fun env c => (.ok (rawDataFrameColumnNames (env.lookup .here).value), c)

@[reducible] def dataFrameDomainImpl :
    RuleImpl [.privDataFrame] (.pub ProdDomain) :=
  fun env c => (.ok (env.lookup .here).domain, c)

@[reducible] def dataFrameAlignImpl :
    RuleImpl [.privDataFrame] (.pub AlignTag) :=
  fun env c => (.ok (env.lookup .here).align, c)

@[reducible] def dataFrameBoundImpl :
    RuleImpl [.privDataFrame] (.pub Nat) :=
  fun env c => (.ok (env.lookup .here).bound, c)

@[reducible] def dataFrameUnitImpl :
    RuleImpl [.privDataFrame] (.pub DFPrivacyUnit) :=
  fun env c => (.ok (env.lookup .here).unit, c)

@[reducible] def dataFrameMaxRecordsImpl :
    RuleImpl [.privDataFrame] (.pub (Option Nat)) :=
  fun env c => (.ok (env.lookup .here).maxRecords, c)

end PrivJail
