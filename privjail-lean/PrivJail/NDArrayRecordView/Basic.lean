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

import PrivJail.PrivShape
import PrivJail.Raw.Numpy

/-! Executable record-view definitions bridging `PrivShape` and `RawNDArray`. -/

namespace PrivJail

/-- Slice one privacy record from a flat ndarray buffer. -/
def extractRecord (data : List α)
    (outerSize recSize innerSize recIdx : Nat) : List α :=
  (List.ofFn (n := outerSize) fun o =>
    data.drop (o.val * recSize * innerSize + recIdx * innerSize) |>.take innerSize).flatten

/-- Extract records along the record axis selected by a `PrivShape`. -/
def RawNDArray.recordsAlongBottom (ps : PrivShape) (x : RawNDArray α) :
    List (RawNDArray α) :=
  go ps x.shape x.data 1 []
where
  go (ps : PrivShape) (shape : List Nat) (data : List α) (outerSize : Nat) :
      List Nat →
      List (RawNDArray α) :=
    fun outerShape =>
    match ps, shape with
    | .record :: _, n :: restShape =>
        let innerSize := restShape.natProd
        let recordShape := outerShape ++ restShape
        List.ofFn (n := n) fun r =>
          if outerSize = 1 then
            ⟨recordShape, data.drop (r.val * innerSize) |>.take innerSize⟩
          else
            ⟨recordShape, extractRecord data outerSize n innerSize r.val⟩
    | .fixed _ :: restPs, d :: restShape =>
        go restPs restShape data (outerSize * d) (outerShape ++ [d])
    | _, _ => []

end PrivJail
