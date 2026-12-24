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

import PrivJail.Rules.DataFrame.Impls.Metadata
import PrivJail.Rules.DataFrame.Impls.ColumnSelection
import PrivJail.Rules.DataFrame.Impls.HeadTail
import PrivJail.Rules.DataFrame.Impls.Sort
import PrivJail.Rules.DataFrame.Impls.Assignment
import PrivJail.Rules.DataFrame.Impls.Mask
import PrivJail.Rules.DataFrame.Impls.Dropna
import PrivJail.Rules.DataFrame.Impls.GroupBy
import PrivJail.Rules.DataFrame.Impls.Shape
import PrivJail.Rules.DataFrame.Impls.NDArrayConversion
import PrivJail.Rules.DataFrame.Impls.Aggregate
import PrivJail.Rules.DataFrame.Impls.User

/-! Executable implementations for verified DataFrame receiver rules. -/
