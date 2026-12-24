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

import PrivJail.Rules.NDArray.Impls.AggregateConversions
import PrivJail.Rules.NDArray.Proofs.MetadataReshape
import PrivJail.Rules.NDArray.Proofs.Transpose

noncomputable section

namespace PrivJail

/-! NDArray dtype conversion, histogram, lattice matmul, and descale proofs. -/

/-! ### Int64 lattice matmul record bridge

These proof-only bridges relate the raw lattice matmul boundary to a sum of
per-record integer outer products. The resulting cell bounds feed the verified
private-private matmul rule.
-/

private def RawNDArray.matMulInt64LatticeIntCell
    (N M : Nat) (left right : RawNDArray Int64) (idx : Nat) : Int :=
  let i := idx / M
  let j := idx % M
  (List.range N).foldl
    (fun acc k =>
      acc +
        ((left.data.getD (i * N + k) 0).toInt *
          (right.data.getD (k * M + j) 0).toInt))
    0

private theorem RawNDArray.matMulInt64Lattice_intView_eq_formula
    {D N M : Nat} {left right : RawNDArray Int64}
    (hleft : left.shape = [D, N])
    (hright : right.shape = [N, M])
    (hrange : ∀ idx, idx < D * M →
      Int64.minValue.toInt ≤ RawNDArray.matMulInt64LatticeIntCell N M left right idx ∧
        RawNDArray.matMulInt64LatticeIntCell N M left right idx ≤ Int64.maxValue.toInt) :
    (RawNDArray.matMulInt64Lattice D M left right).data.map Int64.toInt =
      List.ofFn (n := D * M)
        (fun idx : Fin (D * M) =>
          RawNDArray.matMulInt64LatticeIntCell N M left right idx.val) := by
  apply List.ext_getElem
  · rw [List.length_map, RawNDArray.matMulInt64Lattice_data_length D M left right,
      List.length_ofFn]
  · intro idx h₁ _h₂
    have hDM₁ : idx < D * M := by
      simpa [RawNDArray.matMulInt64Lattice_data_length D M left right] using h₁
    rw [List.getElem_map]
    simp only [hleft, hright, ↓reduceIte,
      List.getElem_ofFn]
    show (Int64.ofInt (RawNDArray.matMulInt64LatticeIntCell N M left right idx)).toInt =
      RawNDArray.matMulInt64LatticeIntCell N M left right idx
    exact Int64.toInt_ofInt_of_in_range (hrange idx hDM₁).1 (hrange idx hDM₁).2

private theorem List.take_drop_getD
    {α : Type} (l : List α) (k n i : Nat) (default : α)
    (hi : i < n) :
    ((l.drop k).take n).getD i default = l.getD (k + i) default := by
  by_cases h : k + i < l.length
  · have hdrop : i < (l.drop k).length := by
      rw [List.length_drop]
      omega
    have htake : i < ((l.drop k).take n).length := by
      rw [List.length_take]
      omega
    rw [← List.getElem_eq_getD (h := htake),
      ← List.getElem_eq_getD (h := h)]
    rw [List.getElem_take, List.getElem_drop]
  · have hdrop_short : ((l.drop k).take n).length ≤ i := by
      rw [List.length_take, List.length_drop]
      omega
    have hleft : ((l.drop k).take n).getD i default = default := by
      rw [List.getD_eq_getElem?_getD]
      have hnone : ((l.drop k).take n)[i]? = none := by
        rw [List.getElem?_eq_none]
        exact hdrop_short
      rw [hnone]
      rfl
    have hright : l.getD (k + i) default = default := by
      rw [List.getD_eq_getElem?_getD]
      have hnone : l[k + i]? = none := by
        rw [List.getElem?_eq_none]
        omega
      rw [hnone]
      rfl
    rw [hleft, hright]

private theorem RawNDArray.record_fixed_rank2_cell_getD
    (N M : Nat) (data : List Int64) (k j : Nat)
    (_hk : k < N) (hj : j < M) :
    ((data.drop (k * M)).take M).getD j 0 =
      data.getD (k * M + j) 0 := by
  exact List.take_drop_getD data (k * M) M j 0 hj

private theorem RawNDArray.fixed_record_rank2_cell_getD
    (D N : Nat) (data : List Int64) (k i : Nat)
    (hvalid : data.length = D * N) (hk : k < N) (hi : i < D) :
    (if D = 1
     then List.take 1 (List.drop k data)
     else extractRecord data D N 1 k).getD i 0 =
      data.getD (i * N + k) 0 := by
  have hdual := RawNDArray.swap_record_data_eq_dual D N data (0 : Int64) hvalid k hk
  rw [← hdual]
  rw [List.take_drop_getD (RawNDArray.swapAxes01Data D N 1 data (0 : Int64)) (k * D) D i 0 hi]
  have hidx : k * D + i < N * D := by
    have hle : (k + 1) * D ≤ N * D := Nat.mul_le_mul_right _ hk
    have hsucc : (k + 1) * D = k * D + D := by rw [Nat.add_mul, Nat.one_mul]
    omega
  have hidxLen : k * D + i < (RawNDArray.swapAxes01Data D N 1 data (0 : Int64)).length := by
    rw [RawNDArray.swapAxes01Data_rank2_length]
    exact hidx
  rw [← List.getElem_eq_getD (h := hidxLen)]
  have key := RawNDArray.swapAxes01Data_rank2_get D N data (0 : Int64) (k * D + i) hidx
  rw [key]
  have hDpos : 0 < D := by omega
  have hmod : (k * D + i) % D = i := by
    rw [Nat.add_comm (k * D) i, Nat.add_mul_mod_self_right]
    exact Nat.mod_eq_of_lt hi
  have hdiv : (k * D + i) / D = k := by
    rw [Nat.add_comm (k * D) i, Nat.add_mul_div_right _ _ hDpos, Nat.div_eq_of_lt hi]
    omega
  rw [hmod, hdiv]

private theorem List.length_flatMap_map_const
    {α β γ : Type} (xs : List α) (ys : List β) (g : α → β → γ) :
    (xs.flatMap (fun x => ys.map fun y => g x y)).length =
      xs.length * ys.length := by
  induction xs with
  | nil => simp
  | cons _ xs ih =>
      rw [List.flatMap_cons, List.length_append, List.length_map, ih, List.length_cons]
      ring

private theorem List.flatMap_map_getD
    {α β γ : Type} (xs : List α) (ys : List β) (g : α → β → γ)
    (i j : Nat) (defaultα : α) (defaultβ : β) (defaultγ : γ)
    (hi : i < xs.length) (hj : j < ys.length) :
    (xs.flatMap (fun x => ys.map (fun y => g x y))).getD
        (i * ys.length + j) defaultγ =
      g (xs.getD i defaultα) (ys.getD j defaultβ) := by
  induction xs generalizing i with
  | nil =>
      simp at hi
  | cons x xs ih =>
      cases i with
      | zero =>
          have hhead : 0 * ys.length + j < (ys.map fun y => g x y).length := by
            rw [List.length_map]
            omega
          rw [List.flatMap_cons, List.getD_eq_getElem?_getD, List.getElem?_append]
          rw [if_pos hhead, List.getElem?_map]
          rw [show 0 * ys.length + j = j by simp]
          rw [List.getElem?_eq_getElem hj]
          simp only [Option.map_some, Option.getD_some]
          have hyGet : ys[j]'hj = ys.getD j defaultβ := List.getElem_eq_getD defaultβ
          simp [hyGet]
      | succ i =>
          have hiTail : i < xs.length := by simpa using hi
          have ih' := ih i hiTail
          have htail :
              i * ys.length + j <
                (xs.flatMap (fun x => ys.map fun y => g x y)).length := by
            rw [List.length_flatMap_map_const]
            have hle : (i + 1) * ys.length ≤ xs.length * ys.length :=
              Nat.mul_le_mul_right _ hiTail
            have hlt : i * ys.length + j < (i + 1) * ys.length := by
              rw [Nat.add_mul, Nat.one_mul]
              omega
            exact Nat.lt_of_lt_of_le hlt hle
          have hidx :
              Nat.succ i * ys.length + j =
                (ys.map (fun y => g x y)).length + (i * ys.length + j) := by
            rw [List.length_map, Nat.succ_mul]
            omega
          have happ :
              Nat.succ i * ys.length + j <
                (ys.map (fun y => g x y) ++
                  xs.flatMap (fun x => ys.map fun y => g x y)).length := by
            rw [hidx, List.length_append]
            exact Nat.add_lt_add_left htail _
          rw [List.flatMap_cons, List.getD_eq_getElem?_getD, List.getElem?_append]
          have hnlt :
              ¬ Nat.succ i * ys.length + j < (ys.map fun y => g x y).length := by
            rw [hidx]
            omega
          rw [if_neg hnlt]
          have hsub :
              Nat.succ i * ys.length + j - (ys.map fun y => g x y).length =
                i * ys.length + j := by
            rw [List.length_map, Nat.succ_mul]
            omega
          rw [hsub]
          rw [← List.getD_eq_getElem?_getD]
          simpa using ih'

private theorem RawNDArray.outerProductInt64AsInt_cell_getD
    {D M : Nat} {x y : RawNDArray Int64}
    (hxLen : x.data.length = D) (hyLen : y.data.length = M)
    {i j : Nat} (hi : i < D) (hj : j < M) :
    (RawNDArray.outerProductInt64AsInt D M x y).data.getD (i * M + j) 0 =
      (x.data.getD i 0).toInt * (y.data.getD j 0).toInt := by
  unfold RawNDArray.outerProductInt64AsInt
  have hi' : i < x.data.length := by simpa [hxLen] using hi
  have hj' : j < y.data.length := by simpa [hyLen] using hj
  simpa [hyLen] using
    (List.flatMap_map_getD x.data y.data
      (fun xv yv => xv.toInt * yv.toInt) i j (0 : Int64) (0 : Int64) (0 : Int)
      hi' hj')

private theorem List.zipWith_ofFn_same
    {α β γ : Type} {n : Nat} (f : Fin n → α) (g : Fin n → β)
    (h : α → β → γ) :
    List.zipWith h (List.ofFn f) (List.ofFn g) =
      List.ofFn (n := n) fun i => h (f i) (g i) := by
  apply List.ext_getElem
  · rw [List.length_zipWith, List.length_ofFn, List.length_ofFn, List.length_ofFn]
    simp
  · intro i hi₁ hi₂
    rw [List.getElem_zipWith, List.getElem_ofFn, List.getElem_ofFn, List.getElem_ofFn]

private theorem List.exists_of_mem_zipWith {α β γ : Type} {f : α → β → γ} :
    ∀ {as : List α} {bs : List β} {x : γ},
      x ∈ List.zipWith f as bs → ∃ a ∈ as, ∃ b ∈ bs, f a b = x
  | [], _, _, h => by simp at h
  | _ :: _, [], _, h => by simp at h
  | a :: as, b :: bs, x, h => by
      rw [List.zipWith_cons_cons, List.mem_cons] at h
      rcases h with rfl | h
      · exact ⟨a, List.mem_cons_self .., b, List.mem_cons_self .., rfl⟩
      · obtain ⟨a', ha, b', hb, hx⟩ := exists_of_mem_zipWith h
        exact ⟨a', List.mem_cons_of_mem _ ha, b', List.mem_cons_of_mem _ hb, hx⟩

private theorem List.foldl_range_int_eq_add_sum_ofFn
    (n : Nat) (f : Nat → Int) (acc : Int) :
    (List.range n).foldl (fun acc k => acc + f k) acc =
      acc + (List.ofFn (n := n) fun k : Fin n => f k.val).sum := by
  induction n generalizing acc f with
  | zero => simp
  | succ n ih =>
      rw [List.range_succ_eq_map, List.foldl_cons, List.foldl_map]
      have ih' := ih (fun k => f (Nat.succ k)) (acc + f 0)
      rw [ih']
      simp [List.ofFn_succ]
      rw [add_assoc]

private theorem List.sum_ofFn_eq_range_foldl_int
    (n : Nat) (f : Nat → Int) :
    (List.ofFn (n := n) fun k : Fin n => f k.val).sum =
      (List.range n).foldl (fun acc k => acc + f k) 0 := by
  have h := List.foldl_range_int_eq_add_sum_ofFn n f 0
  simpa using h.symm

private theorem RawNDArray.sumList_outerProductInt64AsInt_cell_getD_ij
    {D N M : Nat} {left right : RawNDArray Int64}
    (hleftShape : left.shape = [D, N])
    (hrightShape : right.shape = [N, M])
    (hleftValid : left.Valid) (hrightValid : right.Valid)
    {i j : Nat} (hi : i < D) (hj : j < M) :
    (RawNDArray.sumList
      (List.zipWith (RawNDArray.outerProductInt64AsInt D M)
        (left.recordsAlongBottom [.fixed D, .record])
        (right.recordsAlongBottom [.record, .fixed M])) [D, M]).data.getD (i * M + j) 0 =
      RawNDArray.matMulInt64LatticeIntCell N M left right (i * M + j) := by
  cases left with
  | mk leftShape leftData =>
      cases right with
      | mk rightShape rightData =>
          cases hleftShape
          cases hrightShape
          have hleftLen : leftData.length = D * N := by
            simpa [RawNDArray.Valid, List.natProd] using hleftValid
          have hrightLen : rightData.length = N * M := by
            simpa [RawNDArray.Valid, List.natProd] using hrightValid
          let leftRec : Fin N → RawNDArray Int64 := fun k =>
            if D = 1
            then (⟨[D], leftData.drop k.val |>.take 1⟩ : RawNDArray Int64)
            else ⟨[D], extractRecord leftData D N 1 k.val⟩
          let rightRec : Fin N → RawNDArray Int64 := fun k =>
            (⟨[M], rightData.drop (k.val * M) |>.take M⟩ : RawNDArray Int64)
          have hleftRecLen : ∀ k : Fin N, (leftRec k).data.length = D := by
            intro k
            dsimp [leftRec]
            by_cases hD : D = 1
            · simp [hD, List.length_take, List.length_drop, hleftLen]
              have hk : k.val < N := k.isLt
              omega
            · simp [hD]
              have hData : leftData.length = D * N * 1 := by
                rw [hleftLen]
                ring
              rw [RawNDArray.extractRecord_length leftData D N 1 k.val hData k.isLt]
              simp
          have hrightRecLen : ∀ k : Fin N, (rightRec k).data.length = M := by
            intro k
            dsimp [rightRec]
            rw [List.length_take, List.length_drop, hrightLen]
            rw [Nat.min_eq_left]
            · have hle : k.val * M + M ≤ N * M := by
                calc k.val * M + M
                    = (k.val + 1) * M := by rw [Nat.add_mul, Nat.one_mul]
                  _ ≤ N * M := Nat.mul_le_mul_right _ k.isLt
              omega
          have houterLen :
              ∀ x ∈ (List.ofFn (n := N) fun k : Fin N =>
                RawNDArray.outerProductInt64AsInt D M (leftRec k) (rightRec k)),
                x.data.length = [D, M].natProd := by
            intro x hx
            obtain ⟨k, rfl⟩ := List.mem_ofFn.mp hx
            rw [RawNDArray.outerProductInt64AsInt_data_length
              (hleftRecLen k) (hrightRecLen k)]
            simp [List.natProd]
          have hMpos : 0 < M := by omega
          have hidx : i * M + j < [D, M].natProd := by
            simp [List.natProd]
            have hlt : i * M + j < (i + 1) * M := by
              rw [Nat.add_mul, Nat.one_mul]
              omega
            have hle : (i + 1) * M ≤ D * M := Nat.mul_le_mul_right _ hi
            exact Nat.lt_of_lt_of_le hlt hle
          rw [RawNDArray.recordsAlongBottom_fixed_record_rank2,
            RawNDArray.recordsAlongBottom_record_fixed_rank2]
          change
            (RawNDArray.sumList
              (List.zipWith (RawNDArray.outerProductInt64AsInt D M)
                (List.ofFn leftRec) (List.ofFn rightRec)) [D, M]).data.getD
                (i * M + j) 0 =
              RawNDArray.matMulInt64LatticeIntCell N M ⟨[D, N], leftData⟩
                ⟨[N, M], rightData⟩ (i * M + j)
          rw [List.zipWith_ofFn_same leftRec rightRec (RawNDArray.outerProductInt64AsInt D M)]
          rw [RawNDArray.sumList_data_getD _ _ houterLen (i * M + j) hidx]
          rw [List.map_ofFn]
          change
              (List.ofFn (n := N) fun k : Fin N =>
                (RawNDArray.outerProductInt64AsInt D M (leftRec k) (rightRec k)).data.getD
                  (i * M + j) 0).sum =
              RawNDArray.matMulInt64LatticeIntCell N M ⟨[D, N], leftData⟩
                ⟨[N, M], rightData⟩ (i * M + j)
          have hterms :
              (List.ofFn (n := N) fun k : Fin N =>
                (RawNDArray.outerProductInt64AsInt D M (leftRec k) (rightRec k)).data.getD
                  (i * M + j) 0)
              =
              (List.ofFn (n := N) fun k : Fin N =>
                (leftData.getD (i * N + k.val) 0).toInt *
                  (rightData.getD (k.val * M + j) 0).toInt) := by
            apply List.ext_getElem
            · simp
            · intro k hk₁ hk₂
              have hkN : k < N := by simpa using hk₁
              let kk : Fin N := ⟨k, hkN⟩
              rw [List.getElem_ofFn, List.getElem_ofFn]
              rw [RawNDArray.outerProductInt64AsInt_cell_getD
                (hleftRecLen kk) (hrightRecLen kk) hi hj]
              have hleftCell :
                  ((leftRec kk).data.getD i 0).toInt =
                    (leftData.getD (i * N + k) 0).toInt := by
                have hcell := RawNDArray.fixed_record_rank2_cell_getD D N leftData k i
                  hleftLen hkN hi
                dsimp [leftRec, kk]
                by_cases hD : D = 1
                · simp [hD] at hcell ⊢
                  simpa using congrArg Int64.toInt hcell
                · simp [hD] at hcell ⊢
                  simpa using congrArg Int64.toInt hcell
              have hrightCell :
                  ((rightRec kk).data.getD j 0).toInt =
                    (rightData.getD (k * M + j) 0).toInt := by
                have hcell := RawNDArray.record_fixed_rank2_cell_getD N M rightData k j
                  hkN hj
                dsimp [rightRec, kk]
                simpa using congrArg Int64.toInt hcell
              rw [hleftCell, hrightCell]
          rw [hterms]
          rw [List.sum_ofFn_eq_range_foldl_int N
            (fun k => (leftData.getD (i * N + k) 0).toInt *
              (rightData.getD (k * M + j) 0).toInt)]
          unfold RawNDArray.matMulInt64LatticeIntCell
          have hdiv : (i * M + j) / M = i := by
            rw [Nat.add_comm (i * M) j, Nat.add_mul_div_right _ _ hMpos,
              Nat.div_eq_of_lt hj]
            omega
          have hmod : (i * M + j) % M = j := by
            rw [Nat.add_comm (i * M) j, Nat.add_mul_mod_self_right]
            exact Nat.mod_eq_of_lt hj
          rw [hdiv, hmod]

private theorem RawNDArray.sumList_outerProductInt64AsInt_eq_matMul_formula
    {D N M : Nat} {left right : RawNDArray Int64}
    (hleftShape : left.shape = [D, N])
    (hrightShape : right.shape = [N, M])
    (hleftValid : left.Valid) (hrightValid : right.Valid) :
    (RawNDArray.sumList
      (List.zipWith (RawNDArray.outerProductInt64AsInt D M)
        (left.recordsAlongBottom [.fixed D, .record])
        (right.recordsAlongBottom [.record, .fixed M])) [D, M]).data =
      List.ofFn (n := D * M)
        (fun idx : Fin (D * M) =>
          RawNDArray.matMulInt64LatticeIntCell N M left right idx.val) := by
  have houterLen :
      ∀ x ∈ (List.zipWith (RawNDArray.outerProductInt64AsInt D M)
        (left.recordsAlongBottom [.fixed D, .record])
        (right.recordsAlongBottom [.record, .fixed M])),
        x.data.length = [D, M].natProd := by
    cases left with
    | mk leftShape leftData =>
        cases right with
        | mk rightShape rightData =>
            cases hleftShape
            cases hrightShape
            have hleftLen : leftData.length = D * N := by
              simpa [RawNDArray.Valid, List.natProd] using hleftValid
            have hrightLen : rightData.length = N * M := by
              simpa [RawNDArray.Valid, List.natProd] using hrightValid
            let leftRec : Fin N → RawNDArray Int64 := fun k =>
              if D = 1
              then (⟨[D], leftData.drop k.val |>.take 1⟩ : RawNDArray Int64)
              else ⟨[D], extractRecord leftData D N 1 k.val⟩
            let rightRec : Fin N → RawNDArray Int64 := fun k =>
              (⟨[M], rightData.drop (k.val * M) |>.take M⟩ : RawNDArray Int64)
            have hleftRecLen : ∀ k : Fin N, (leftRec k).data.length = D := by
              intro k
              dsimp [leftRec]
              by_cases hD : D = 1
              · simp [hD, List.length_take, List.length_drop, hleftLen]
                omega
              · simp [hD]
                have hData : leftData.length = D * N * 1 := by
                  rw [hleftLen]
                  ring
                rw [RawNDArray.extractRecord_length leftData D N 1 k.val hData k.isLt]
                simp
            have hrightRecLen : ∀ k : Fin N, (rightRec k).data.length = M := by
              intro k
              dsimp [rightRec]
              rw [List.length_take, List.length_drop, hrightLen]
              rw [Nat.min_eq_left]
              · have hle : k.val * M + M ≤ N * M := by
                  calc k.val * M + M
                      = (k.val + 1) * M := by rw [Nat.add_mul, Nat.one_mul]
                    _ ≤ N * M := Nat.mul_le_mul_right _ k.isLt
                omega
            rw [RawNDArray.recordsAlongBottom_fixed_record_rank2,
              RawNDArray.recordsAlongBottom_record_fixed_rank2]
            rw [List.zipWith_ofFn_same leftRec rightRec (RawNDArray.outerProductInt64AsInt D M)]
            intro x hx
            obtain ⟨k, rfl⟩ := List.mem_ofFn.mp hx
            rw [RawNDArray.outerProductInt64AsInt_data_length
              (hleftRecLen k) (hrightRecLen k)]
            simp [List.natProd]
  apply List.ext_getElem
  · rw [RawNDArray.sumList_data_length _ _ houterLen, List.length_ofFn]
    simp [List.natProd]
  · intro idx hleftIdx hrightIdx
    have hlenLeft :=
      (RawNDArray.sumList_data_length
        (List.zipWith (RawNDArray.outerProductInt64AsInt D M)
          (left.recordsAlongBottom [.fixed D, .record])
          (right.recordsAlongBottom [.record, .fixed M])) [D, M] houterLen)
    have hidxDM : idx < D * M := by
      rw [hlenLeft] at hleftIdx
      simpa [List.natProd] using hleftIdx
    by_cases hMzero : M = 0
    · rw [hMzero, Nat.mul_zero] at hidxDM
      exact False.elim (Nat.not_lt_zero _ hidxDM)
    have hMpos : 0 < M := Nat.pos_of_ne_zero hMzero
    let i := idx / M
    let j := idx % M
    have hj : j < M := by
      dsimp [j]
      exact Nat.mod_lt _ hMpos
    have hi : i < D := by
      dsimp [i]
      exact Nat.div_lt_of_lt_mul (by simpa [Nat.mul_comm] using hidxDM)
    have hdecomp : i * M + j = idx := by
      dsimp [i, j]
      rw [Nat.mul_comm (idx / M) M]
      exact Nat.div_add_mod idx M
    rw [List.getElem_eq_getD (fallback := (0 : Int))]
    rw [List.getElem_ofFn]
    have hcell := RawNDArray.sumList_outerProductInt64AsInt_cell_getD_ij
      hleftShape hrightShape hleftValid hrightValid hi hj
    rw [hdecomp] at hcell
    exact hcell

theorem RawNDArray.matMulInt64Lattice_intView_eq_sumList_outerProduct
    {D N M : Nat} {left right : RawNDArray Int64}
    (hleftShape : left.shape = [D, N])
    (hrightShape : right.shape = [N, M])
    (hleftValid : left.Valid) (hrightValid : right.Valid)
    (hrange : ∀ z ∈ (RawNDArray.sumList
      (List.zipWith (RawNDArray.outerProductInt64AsInt D M)
        (left.recordsAlongBottom [.fixed D, .record])
        (right.recordsAlongBottom [.record, .fixed M])) [D, M]).data,
      Int64.minValue.toInt ≤ z ∧ z ≤ Int64.maxValue.toInt) :
    (RawNDArray.matMulInt64Lattice D M left right).data.map Int64.toInt =
      (RawNDArray.sumList
        (List.zipWith (RawNDArray.outerProductInt64AsInt D M)
          (left.recordsAlongBottom [.fixed D, .record])
          (right.recordsAlongBottom [.record, .fixed M])) [D, M]).data := by
  have hsum := RawNDArray.sumList_outerProductInt64AsInt_eq_matMul_formula
    hleftShape hrightShape hleftValid hrightValid
  have hcellRange :
      ∀ idx, idx < D * M →
        Int64.minValue.toInt ≤ RawNDArray.matMulInt64LatticeIntCell N M left right idx ∧
          RawNDArray.matMulInt64LatticeIntCell N M left right idx ≤ Int64.maxValue.toInt := by
    intro idx hidx
    apply hrange
    rw [hsum]
    exact List.mem_ofFn.mpr ⟨⟨idx, hidx⟩, rfl⟩
  exact (RawNDArray.matMulInt64Lattice_intView_eq_formula
    hleftShape hrightShape hcellRange).trans hsum.symm

private theorem int64_range_of_natAbs_le_top {z : ℤ}
    (h : z.natAbs ≤ Int64.maxValue.toInt.natAbs) :
    Int64.minValue.toInt ≤ z ∧ z ≤ Int64.maxValue.toInt := by
  have hmax : Int64.maxValue.toInt = 2 ^ 63 - 1 := Int64.toInt_maxValue
  have hmin : Int64.minValue.toInt = -2 ^ 63 := Int64.toInt_minValue
  have hmaxAbs : Int64.maxValue.toInt.natAbs = 2 ^ 63 - 1 := by
    rw [hmax]
    decide
  rw [hmaxAbs] at h
  refine ⟨?_, ?_⟩
  · rw [hmin]
    omega
  · rw [hmax]
    omega

/-- The record-norm fact selected by the executable common-norm policy. -/
private def RawNDArray.checkMatMulRecordNorm
    (useL2 : Bool) (C : Nat) (row : RawNDArray Int64) : Prop :=
  if useL2 then RawNDArray.checkL2SqLe C row
  else RawNDArray.checkL1Le C row

/-- The matching domain projection for the selected matmul norm. -/
private def NDArrayDomain.signedRecordMatMulBound?
    (useL2 : Bool) (domain : NDArrayDomain) : Option Nat :=
  if useL2 then domain.signedRecordL2Bound?
  else domain.signedRecordL1Bound?

private theorem NDArrayDomain.dtype_eq_int64_of_signedRecordMatMulBound?_some
    {useL2 : Bool} {domain : NDArrayDomain} {C : Nat}
    (h : domain.signedRecordMatMulBound? useL2 = some C) :
    domain.dtype = .int64 := by
  cases useL2 with
  | false =>
      exact NDArrayDomain.dtype_eq_int64_of_signedRecordL1Bound?_some
        (by simpa [NDArrayDomain.signedRecordMatMulBound?] using h)
  | true =>
      exact NDArrayDomain.dtype_eq_int64_of_signedRecordL2Bound?_some
        (by simpa [NDArrayDomain.signedRecordMatMulBound?] using h)

private theorem PrivNDArray.record_toInt64_checkMatMulRecordNorm
    {useL2 : Bool} {v : PrivNDArray} {rec : RawNDArrayValue} {C : Nat}
    (hvalid : PrivNDArray.MetadataValid v)
    (hdom : v.domain.signedRecordMatMulBound? useL2 = some C)
    (hrec : rec ∈ v.value.recordsAlongBottom v.pshape) :
    RawNDArray.checkMatMulRecordNorm useL2 C rec.toInt64 := by
  cases useL2 with
  | false =>
      exact PrivNDArray.record_toInt64_checkL1Le_of_signedRecordL1Bound
        hvalid (by simpa [NDArrayDomain.signedRecordMatMulBound?] using hdom) hrec
  | true =>
      exact PrivNDArray.record_toInt64_checkL2SqLe_of_signedRecordL2Bound
        hvalid (by simpa [NDArrayDomain.signedRecordMatMulBound?] using hdom) hrec

private theorem PrivNDArray.recordsAlongBottom_toInt64_eq_map_toInt64_of_matMulBound
    {useL2 : Bool} {v : PrivNDArray} {C : Nat}
    (hvalid : PrivNDArray.MetadataValid v)
    (hdom : v.domain.signedRecordMatMulBound? useL2 = some C) :
    v.value.toInt64.recordsAlongBottom v.pshape =
      (v.value.recordsAlongBottom v.pshape).map RawNDArrayValue.toInt64 := by
  apply PrivNDArray.recordsAlongBottom_toInt64_eq_map_toInt64_of_dtype_int64
  rw [PrivNDArray.value_dtype_eq_domain_dtype hvalid]
  exact NDArrayDomain.dtype_eq_int64_of_signedRecordMatMulBound?_some hdom

private theorem RawNDArray.checkMatMulRecordNorm_zero_replicate
    (useL2 : Bool) (shape : List Nat) (n C : Nat) :
    RawNDArray.checkMatMulRecordNorm useL2 C
      ({ shape := shape, data := List.replicate n 0 } : RawNDArray Int64) := by
  cases useL2 with
  | false =>
      exact RawNDArray.checkL1Le_zero_replicate shape n C
  | true =>
      exact RawNDArray.checkL2SqLe_zero_replicate shape n C

private theorem RawNDArray.int_cell_natAbs_le_l1Norm
    (row : RawNDArray Int) (c : Int) (hc : c ∈ row.data) :
    c.natAbs ≤ row.l1Norm := by
  rw [RawNDArray.l1Norm_eq_sum_map_natAbs]
  exact List.le_sum_of_mem (List.mem_map.mpr ⟨c, hc, rfl⟩)

theorem RawNDArray.sumList_outerProductInt64AsInt_cell_natAbs_le
    {D N M Cx Cy : Nat} {useL2 : Bool} {left right : RawNDArray Int64}
    (hleftShape : left.shape = [D, N])
    (hrightShape : right.shape = [N, M])
    (hleftValid : left.Valid) (hrightValid : right.Valid)
    (hNormLeft : ∀ rec ∈ left.recordsAlongBottom [.fixed D, .record],
      RawNDArray.checkMatMulRecordNorm useL2 Cx rec)
    (hNormRight : ∀ rec ∈ right.recordsAlongBottom [.record, .fixed M],
      RawNDArray.checkMatMulRecordNorm useL2 Cy rec) :
    ∀ z ∈ (RawNDArray.sumList
      (List.zipWith (RawNDArray.outerProductInt64AsInt D M)
        (left.recordsAlongBottom [.fixed D, .record])
        (right.recordsAlongBottom [.record, .fixed M])) [D, M]).data,
      z.natAbs ≤ N * (Cx * Cy) := by
  have hleftShapeValid : shapeValid [.fixed D, .record] left.shape := by
    rw [hleftShape]
    simp [shapeValid]
  have hrightShapeValid : shapeValid [.record, .fixed M] right.shape := by
    rw [hrightShape]
    simp [shapeValid]
  have hleftRecLen :
      ∀ rec ∈ left.recordsAlongBottom [.fixed D, .record], rec.data.length = D := by
    intro rec hrec
    have h := RawNDArray.recordsAlongBottom_record_data_length
      [.fixed D, .record] left hleftValid hleftShapeValid (by simp [hasOneRecordAxis]) rec hrec
    simpa [payloadShape, List.natProd] using h
  have hrightRecLen :
      ∀ rec ∈ right.recordsAlongBottom [.record, .fixed M], rec.data.length = M := by
    intro rec hrec
    have h := RawNDArray.recordsAlongBottom_record_data_length
      [.record, .fixed M] right hrightValid hrightShapeValid (by simp [hasOneRecordAxis]) rec hrec
    simpa [payloadShape, List.natProd] using h
  have houterLen :
      ∀ x ∈ (List.zipWith (RawNDArray.outerProductInt64AsInt D M)
        (left.recordsAlongBottom [.fixed D, .record])
        (right.recordsAlongBottom [.record, .fixed M])),
        x.data.length = [D, M].natProd := by
    intro x hx
    obtain ⟨lx, hlx, ry, hry, rfl⟩ := List.exists_of_mem_zipWith hx
    rw [RawNDArray.outerProductInt64AsInt_data_length
      (hleftRecLen lx hlx) (hrightRecLen ry hry)]
    simp [List.natProd]
  have houterCells :
      ∀ x ∈ (List.zipWith (RawNDArray.outerProductInt64AsInt D M)
        (left.recordsAlongBottom [.fixed D, .record])
        (right.recordsAlongBottom [.record, .fixed M])),
        ∀ z ∈ x.data, z.natAbs ≤ Cx * Cy := by
    intro x hx z hz
    obtain ⟨lx, hlx, ry, hry, rfl⟩ := List.exists_of_mem_zipWith hx
    cases useL2 with
    | false =>
        have hL1 := RawNDArray.outerProductInt64AsInt_l1Norm_le
          (hleftRecLen lx hlx) (hrightRecLen ry hry)
          (by simpa [RawNDArray.checkMatMulRecordNorm] using hNormLeft lx hlx)
          (by simpa [RawNDArray.checkMatMulRecordNorm] using hNormRight ry hry)
        exact Nat.le_trans
          (RawNDArray.int_cell_natAbs_le_l1Norm
            (RawNDArray.outerProductInt64AsInt D M lx ry) z hz)
          hL1
    | true =>
        have hL2 := RawNDArray.outerProductInt64AsInt_l2NormSq_le
          (hleftRecLen lx hlx) (hrightRecLen ry hry)
          (by simpa [RawNDArray.checkMatMulRecordNorm] using hNormLeft lx hlx)
          (by simpa [RawNDArray.checkMatMulRecordNorm] using hNormRight ry hry)
        exact RawNDArray.int_cell_natAbs_le_of_l2NormSq_le_sq
          (RawNDArray.outerProductInt64AsInt D M lx ry) (Cx * Cy) hL2 z hz
  have hsum := RawNDArray.sumList_cell_natAbs_le
    (List.zipWith (RawNDArray.outerProductInt64AsInt D M)
      (left.recordsAlongBottom [.fixed D, .record])
      (right.recordsAlongBottom [.record, .fixed M]))
    [D, M] houterLen (Cx * Cy) houterCells
  have hleftCount :
      (left.recordsAlongBottom [.fixed D, .record]).length = N := by
    cases left with
    | mk sh data =>
        cases hleftShape
        rw [RawNDArray.recordsAlongBottom_fixed_record_rank2
          (m := N) (n := D) (data := data)]
        simp
  have hrightCount :
      (right.recordsAlongBottom [.record, .fixed M]).length = N := by
    cases right with
    | mk sh data =>
        cases hrightShape
        rw [RawNDArray.recordsAlongBottom_record_fixed_rank2
          (m := N) (n := M) (data := data)]
        simp
  intro z hz
  have hzBound := hsum z hz
  rw [List.length_zipWith, hleftCount, hrightCount, Nat.min_self] at hzBound
  exact hzBound

theorem RawNDArray.matMulInt64Lattice_cell_natAbs_le_of_record_norm_bounds
    {D N M Cx Cy : Nat} {useL2 : Bool} {left right : RawNDArray Int64}
    (hleftShape : left.shape = [D, N])
    (hrightShape : right.shape = [N, M])
    (hleftValid : left.Valid) (hrightValid : right.Valid)
    (hRange : N * (Cx * Cy) ≤ Int64.maxValue.toInt.natAbs)
    (hNormLeft : ∀ rec ∈ left.recordsAlongBottom [.fixed D, .record],
      RawNDArray.checkMatMulRecordNorm useL2 Cx rec)
    (hNormRight : ∀ rec ∈ right.recordsAlongBottom [.record, .fixed M],
      RawNDArray.checkMatMulRecordNorm useL2 Cy rec) :
    ∀ c ∈ (RawNDArray.matMulInt64Lattice D M left right).data,
      c.toInt.natAbs ≤ N * (Cx * Cy) := by
  have hsumCells := RawNDArray.sumList_outerProductInt64AsInt_cell_natAbs_le
    hleftShape hrightShape hleftValid hrightValid hNormLeft hNormRight
  have hIntRange :
      ∀ z ∈ (RawNDArray.sumList
        (List.zipWith (RawNDArray.outerProductInt64AsInt D M)
          (left.recordsAlongBottom [.fixed D, .record])
          (right.recordsAlongBottom [.record, .fixed M])) [D, M]).data,
        Int64.minValue.toInt ≤ z ∧ z ≤ Int64.maxValue.toInt := by
    intro z hz
    exact int64_range_of_natAbs_le_top (Nat.le_trans (hsumCells z hz) hRange)
  have hEq := RawNDArray.matMulInt64Lattice_intView_eq_sumList_outerProduct
    hleftShape hrightShape hleftValid hrightValid hIntRange
  intro c hc
  have hcMap : c.toInt ∈
      (RawNDArray.matMulInt64Lattice D M left right).data.map Int64.toInt :=
    List.mem_map.mpr ⟨c, hc, rfl⟩
  rw [hEq] at hcMap
  exact hsumCells c.toInt hcMap

/-! ### PrivJail int64 → float64 dtype-only `astype`

This rule is used by `PrivNDArray / scalar` on int64 inputs: the input
is first cast to float64 through the one-op raw numpy `astype('float64')`
boundary, then the existing verified float division rule runs. The cast
preserves control metadata and drops all numeric claims on the float64
domain, matching the existing scalar float arithmetic rules. -/

theorem castInt64ToFloat64_liftMap (x : RawNDArray Int64) :
    RawNDArrayValue.float64 (RawNDArray.castInt64ToFloat64 x)
      = liftMapInt64ToFloat64 Int64.toFloat (.int64 x) := rfl

theorem descaleInt64ToFloat64_liftMap (x : RawNDArray Int64) (k : Nat) :
    RawNDArrayValue.float64 (RawNDArray.descaleInt64ToFloat64 x k)
      = liftMapInt64ToFloat64
          (fun z : Int64 => z.toFloat * ScalarPrim.pow2NegNat k)
          (.int64 x) := by
  simp [RawNDArray.descaleInt64ToFloat64, RawNDArray.mulConstFloat,
    RawNDArray.castInt64ToFloat64, liftMapInt64ToFloat64, RawNDArray.map,
    List.map_map]

def castInt64ToFloat64NDArrayRuleSound :
    RuleSoundness castInt64ToFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [castInt64ToFloat64NDArrayImpl, hdom])
  control_sound := control_sound_same_counter (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [castInt64ToFloat64NDArrayImpl, hdom]) (by
    intro env env' c ctx
    obtain ⟨hps, hal, hd, hb, hmr⟩ := ctx.control.lookup .here
    show ResultControlRel _ (castInt64ToFloat64NDArrayImpl env c).1
      (castInt64ToFloat64NDArrayImpl env' c).1
    dsimp only [castInt64ToFloat64NDArrayImpl, RuleImpl]
    cases hdom : (env.lookup .here).domain with
    | int64 linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        exact ⟨hps, hal, rfl, hb, hmr.1, trivial⟩
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    | uint64 linf =>
        have hdom' : (env'.lookup .here).domain = .uint64 linf := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    )
  metadata_sound := by
    intro env w c c' envVal happly
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- shape
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | int64 linf l1 l2 =>
          simp only [castInt64ToFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          have hdt : (env.lookup .here).value.dtype = .int64 := by
            rw [hdtc, hdom]; rfl
          refine ⟨?_, ?_, hone, ?_⟩
          · exact RawNDArrayValue.castInt64ToFloat64_valid hdt hvalid
          · rw [RawNDArrayValue.castInt64ToFloat64_shape_of_dtype _ hdt]
            exact hsh
          · rw [RawNDArrayValue.castInt64ToFloat64_dtype]
            rfl
      | float64 _ _ _ _ => simp [castInt64ToFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [castInt64ToFloat64NDArrayImpl, hdom] at happly
    · -- domain: claim-free float64 output
      cases hdom : (env.lookup .here).domain with
      | int64 linf l1 l2 =>
          simp only [castInt64ToFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          intro rec hrec
          exact NDArrayDomain.checkRawRecord_top_float64
            (RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec)
      | float64 _ _ _ _ => simp [castInt64ToFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [castInt64ToFloat64NDArrayImpl, hdom] at happly
    · -- size: cast preserves shape
      have ⟨_, hsh, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | int64 linf l1 l2 =>
          simp only [castInt64ToFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
          have hv : (env.lookup .here).value =
              .int64 (env.lookup .here).value.toInt64 :=
            RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 (by
              rw [hdtc, hdom]; rfl)
          unfold PrivNDArray.SizeValid at hsz ⊢
          exact recordsCappedBy_of_length_eq hsz (by
            rw [hv]
            change
              (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (RawNDArrayValue.float64
                  (RawNDArray.castInt64ToFloat64
                    (env.lookup .here).value.toInt64))).length =
              (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (RawNDArrayValue.int64 (env.lookup .here).value.toInt64)).length
            rw [castInt64ToFloat64_liftMap,
                liftMapInt64ToFloat64_recordsAlongBottom]
            simp)
      | float64 _ _ _ _ => simp [castInt64ToFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [castInt64ToFloat64NDArrayImpl, hdom] at happly
    · -- provenance: plain cast does not establish lattice provenance.
      cases hdom : (env.lookup .here).domain with
      | int64 linf l1 l2 =>
          simp only [castInt64ToFloat64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly
          cases hw
          simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
      | float64 _ _ _ _ => simp [castInt64ToFloat64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [castInt64ToFloat64NDArrayImpl, hdom] at happly
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    obtain ⟨hps, _, hd, _, _⟩ := hinv.control.lookup .here
    dsimp only [castInt64ToFloat64NDArrayImpl, RuleImpl] at happly₁ happly₂
    cases hdom : (env.lookup .here).domain with
    | int64 linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
          rw [← hd]; exact hdom
        simp only [hdom, hdom', Prod.mk.injEq] at happly₁ happly₂
        obtain ⟨hw, _⟩ := happly₁; obtain ⟨hw', _⟩ := happly₂
        cases hw; cases hw'
        obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
        refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
        let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
        let raw' : RawNDArray Int64 := (env'.lookup .here).value.toInt64
        have hv : (env.lookup .here).value = .int64 raw :=
          RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 (by
            rw [hdtc, hdom]; rfl)
        have hv' : (env'.lookup .here).value = .int64 raw' :=
          RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 (by
            rw [hdtc', hdom']; rfl)
        have hrecords :
            (env.lookup .here).records =
              (env.lookup .here).value.recordsAlongBottom
                (env.lookup .here).pshape :=
          PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
            (env.lookup .here) (by rw [hdtc, hdom]; rfl)
        have hrecords' :
            (env'.lookup .here).records =
              (env'.lookup .here).value.recordsAlongBottom
                (env.lookup .here).pshape := by
          have h :=
            PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
              (env'.lookup .here) (by rw [hdtc', hdom']; rfl)
          rw [← hps] at h
          exact h
        have hrecords_raw :
            (env.lookup .here).records =
              RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (.int64 raw) := by
          rw [hrecords, hv]
        have hrecords_raw' :
            (env'.lookup .here).records =
              RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (.int64 raw') := by
          rw [hrecords', hv']
        show lcsDist _ _ ≤ (env.lookup .here).bound
        simp only [PrivNDArray.records, PrivNDArrayStorage.records]
        rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hps.symm,
            hv, hv']
        simp only [RawNDArrayValue.castInt64ToFloat64]
        rw [castInt64ToFloat64_liftMap, castInt64ToFloat64_liftMap,
            liftMapInt64ToFloat64_recordsAlongBottom,
            liftMapInt64ToFloat64_recordsAlongBottom]
        rw [← hrecords_raw, ← hrecords_raw']
        exact (lcsDist_map_le _ _ _).trans hdist
    | float64 _ _ _ _ =>
        simp [hdom] at happly₁
    | uint64 _ =>
        simp [hdom] at happly₁
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    dsimp only [castInt64ToFloat64NDArrayImpl, RuleImpl] at h₁ h₂
    cases hdom : (env.lookup .here).domain with
    | int64 linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
          rw [← (hinv.control.lookup .here).2.2.1]; exact hdom
        simp only [hdom, hdom', Prod.mk.injEq] at h₁ h₂
        obtain ⟨hw, hc⟩ := h₁; obtain ⟨hw', hc'⟩ := h₂
        cases hw; cases hc; cases hw'; cases hc'
        let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
        let raw' : RawNDArray Int64 := (env'.lookup .here).value.toInt64
        have hv : (env.lookup .here).value = .int64 raw :=
          RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 (by
            rw [hdtc, hdom]; rfl)
        have hv' : (env'.lookup .here).value = .int64 raw' :=
          RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 (by
            rw [hdtc', hdom']; rfl)
        refine alignPreserved hinv.sourceAlign .here
          .privNDArray .privNDArray
          (liftMapInt64ToFloat64 Int64.toFloat)
          rfl rfl ?_hcr ?_hcr'
          (Nat.le_refl _) rfl
          (fun xs ys => lcsDist_map_le _ _ _)
          (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
            simp [RecordMetricSpec.UserMapCoherentOn])
          (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
            simp [RecordMetricSpec.UserMetadataCoherent])
          hmono trivial
        case _hcr =>
          have hrecords :
              (env.lookup .here).records =
                (env.lookup .here).value.recordsAlongBottom
                  (env.lookup .here).pshape :=
            PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
              (env.lookup .here) (by rw [hdtc, hdom]; rfl)
          have hrecords_raw :
              (env.lookup .here).records =
                RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                  (.int64 raw) := by
            rw [hrecords, hv]
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [hv]
          simp only [RawNDArrayValue.castInt64ToFloat64]
          rw [castInt64ToFloat64_liftMap,
              liftMapInt64ToFloat64_recordsAlongBottom]
          rw [← hrecords_raw]
        case _hcr' =>
          have hrecords' :
              (env'.lookup .here).records =
                (env'.lookup .here).value.recordsAlongBottom
                  (env'.lookup .here).pshape :=
            PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
              (env'.lookup .here) (by rw [hdtc', hdom']; rfl)
          have hrecords_raw' :
              (env'.lookup .here).records =
                RawNDArrayValue.recordsAlongBottom (env'.lookup .here).pshape
                  (.int64 raw') := by
            rw [hrecords', hv']
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [hv']
          simp only [RawNDArrayValue.castInt64ToFloat64]
          rw [castInt64ToFloat64_liftMap,
              liftMapInt64ToFloat64_recordsAlongBottom]
          rw [← hrecords_raw']
    | float64 _ _ _ _ =>
        simp [hdom] at h₁
    | uint64 _ =>
        simp [hdom] at h₁)

/-! ### Int64 → UInt64 dtype-only `astype`

`castInt64ToUInt64NDArrayImpl` is the numpy-shaped `arr.astype(uint64)`
on a private int64 NDArray:
* Pure dtype conversion. NO `K` argument, NO range check.
* Output dtype: `uint64`. Per-cell value: `Int64.toUInt64`
  (numpy wraparound semantics: negative int64 maps to large uint64).
* Output inherits the input's record axis (`pshape`), `align`,
  `bound`, `maxRecords`. Domain is conservatively `.uint64 none`;
  a range claim requires a separate visible range or clip operation.

The range restriction for labels is a separate visible operation. -/

/-- Records bridge: `recordsAlongBottom` of the cast output equals
    per-record cast of the input's records. The structural shape stays
    the same; only cell dtype changes.

    Proof: `RawNDArrayValue.recordsAlongBottom_int64` /
    `_uint64` reduce to `(raw.recordsAlongBottom ps).map .int64` /
    `.map .uint64`. Then `RawNDArray.recordsAlongBottom_map` (records
    commute with element-wise map) gives the equality. -/
theorem RawNDArrayValue.recordsAlongBottom_castInt64ToUInt64
    (ps : PrivShape) (x : RawNDArray Int64) :
    (RawNDArrayValue.uint64 (RawNDArray.castInt64ToUInt64 x)).recordsAlongBottom ps =
      ((RawNDArrayValue.int64 x).recordsAlongBottom ps).map
        (fun rec => match rec with
          | .int64 r => RawNDArrayValue.uint64 (RawNDArray.castInt64ToUInt64 r)
          | _ => rec) := by
  -- `castInt64ToUInt64 x = x.map Int64.toUInt64` definitionally.
  -- `RawNDArray.recordsAlongBottom_map` gives records commute with map.
  rw [RawNDArrayValue.recordsAlongBottom_int64,
      RawNDArrayValue.recordsAlongBottom_uint64,
      show (RawNDArray.castInt64ToUInt64 x) = x.map Int64.toUInt64 from rfl,
      RawNDArray.recordsAlongBottom_map, List.map_map, List.map_map]
  apply List.map_congr_left
  intro r _; rfl

def castInt64ToUInt64NDArrayRuleSound :
    RuleSoundness castInt64ToUInt64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [castInt64ToUInt64NDArrayImpl, hdom])
  control_sound := control_sound_same_counter (by
    intro env c
    cases hdom : (env.lookup .here).domain <;>
      simp [castInt64ToUInt64NDArrayImpl, hdom]) (by
    intro env env' c ctx
    obtain ⟨hps, hal, hd, hb, hmr⟩ := ctx.control.lookup .here
    show ResultControlRel _ (castInt64ToUInt64NDArrayImpl env c).1
      (castInt64ToUInt64NDArrayImpl env' c).1
    dsimp only [castInt64ToUInt64NDArrayImpl, RuleImpl]
    cases hdom : (env.lookup .here).domain with
    | int64 linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        exact ⟨hps, hal, rfl, hb, hmr.1, trivial⟩
    | float64 finite linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    | uint64 linf =>
        have hdom' : (env'.lookup .here).domain = .uint64 linf := by
          rw [← hd]; exact hdom
        rw [hdom']
        simp [ResultControlRel]
    )
  metadata_sound := by
    intro env w c c' envVal happly
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- shape
      have ⟨hvalid, hsh, hone, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | int64 linf l1 l2 =>
          simp only [castInt64ToUInt64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          have hdt : (env.lookup .here).value.dtype = .int64 := by
            rw [hdtc, hdom]; rfl
          refine ⟨?_, ?_, hone, ?_⟩
          · exact RawNDArrayValue.castInt64ToUInt64_valid hdt hvalid
          · rw [RawNDArrayValue.castInt64ToUInt64_shape_of_dtype _ hdt]
            exact hsh
          · rw [RawNDArrayValue.castInt64ToUInt64_dtype]
            rfl
      | float64 _ _ _ _ => simp [castInt64ToUInt64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [castInt64ToUInt64NDArrayImpl, hdom] at happly
    · -- domain: conservative uint64 output
      cases hdom : (env.lookup .here).domain with
      | int64 linf l1 l2 =>
          simp only [castInt64ToUInt64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          intro rec hrec
          exact NDArrayDomain.checkRawRecord_top_uint64
            (RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec)
      | float64 _ _ _ _ => simp [castInt64ToUInt64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [castInt64ToUInt64NDArrayImpl, hdom] at happly
    · -- size: cast preserves shape
      have ⟨_, _hsh, _, hdtc⟩ := (envVal.metadata (ty := .privNDArray) .here).shape
      cases hdom : (env.lookup .here).domain with
      | int64 linf l1 l2 =>
          simp only [castInt64ToUInt64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly; cases hw
          have hsz : (env.lookup .here).SizeValid := (envVal.metadata .here).size
          have hv : (env.lookup .here).value =
              .int64 (env.lookup .here).value.toInt64 :=
            RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 (by
              rw [hdtc, hdom]; rfl)
          unfold PrivNDArray.SizeValid at hsz ⊢
          exact recordsCappedBy_of_length_eq hsz (by
            rw [hv]
            change
              (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (RawNDArrayValue.uint64
                  (RawNDArray.castInt64ToUInt64
                    (env.lookup .here).value.toInt64))).length =
              (RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (RawNDArrayValue.int64 (env.lookup .here).value.toInt64)).length
            rw [RawNDArrayValue.recordsAlongBottom_castInt64ToUInt64]
            simp)
      | float64 _ _ _ _ => simp [castInt64ToUInt64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [castInt64ToUInt64NDArrayImpl, hdom] at happly
    · -- provenance: uint64 outputs cannot carry float lattice provenance.
      cases hdom : (env.lookup .here).domain with
      | int64 linf l1 l2 =>
          simp only [castInt64ToUInt64NDArrayImpl, hdom, Prod.mk.injEq] at happly
          obtain ⟨hw, _⟩ := happly
          cases hw
          simp [PrivNDArray.ProvenanceValid, PrivNDArray.StorageValid]
      | float64 _ _ _ _ => simp [castInt64ToUInt64NDArrayImpl, hdom] at happly
      | uint64 _ => simp [castInt64ToUInt64NDArrayImpl, hdom] at happly
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    obtain ⟨hps, _, hd, _, _⟩ := hinv.control.lookup .here
    refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
    dsimp only [castInt64ToUInt64NDArrayImpl, RuleImpl] at happly₁ happly₂
    cases hdom : (env.lookup .here).domain with
    | int64 linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
          rw [← hd]; exact hdom
        simp only [hdom, hdom', Prod.mk.injEq] at happly₁ happly₂
        obtain ⟨hw₁, _⟩ := happly₁
        obtain ⟨hw₂, _⟩ := happly₂
        cases hw₁; cases hw₂
        obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
        let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
        let raw' : RawNDArray Int64 := (env'.lookup .here).value.toInt64
        have hv : (env.lookup .here).value = .int64 raw :=
          RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 (by
            rw [hdtc, hdom]; rfl)
        have hv' : (env'.lookup .here).value = .int64 raw' :=
          RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 (by
            rw [hdtc', hdom']; rfl)
        have hrecords :
            (env.lookup .here).records =
              (env.lookup .here).value.recordsAlongBottom
                (env.lookup .here).pshape :=
          PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
            (env.lookup .here) (by rw [hdtc, hdom]; rfl)
        have hrecords' :
            (env'.lookup .here).records =
              (env'.lookup .here).value.recordsAlongBottom
                (env.lookup .here).pshape := by
          have h :=
            PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
              (env'.lookup .here) (by rw [hdtc', hdom']; rfl)
          rw [← hps] at h
          exact h
        have hrecords_raw :
            (env.lookup .here).records =
              RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (.int64 raw) := by
          rw [hrecords, hv]
        have hrecords_raw' :
            (env'.lookup .here).records =
              RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                (.int64 raw') := by
          rw [hrecords', hv']
        simp only [PrivNDArray.records, PrivNDArrayStorage.records]
        rw [show (env'.lookup .here).pshape = (env.lookup .here).pshape from hps.symm,
            hv, hv']
        simp only [RawNDArrayValue.castInt64ToUInt64]
        rw [RawNDArrayValue.recordsAlongBottom_castInt64ToUInt64,
            RawNDArrayValue.recordsAlongBottom_castInt64ToUInt64]
        rw [← hrecords_raw, ← hrecords_raw']
        exact (lcsDist_map_le _ _ _).trans hdist
    | float64 _ _ _ _ =>
        simp [hdom] at happly₁
    | uint64 _ =>
        simp [hdom] at happly₁
  align_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ _hctrl_out hmono
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    dsimp only [castInt64ToUInt64NDArrayImpl, RuleImpl] at happly₁ happly₂
    cases hdom : (env.lookup .here).domain with
    | int64 linf l1 l2 =>
        have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
          rw [← (hinv.control.lookup .here).2.2.1]; exact hdom
        simp only [hdom, hdom', Prod.mk.injEq] at happly₁ happly₂
        obtain ⟨hw₁, hc₁⟩ := happly₁
        obtain ⟨hw₂, hc₂⟩ := happly₂
        cases hw₁; cases hc₁; cases hw₂; cases hc₂
        let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
        let raw' : RawNDArray Int64 := (env'.lookup .here).value.toInt64
        have hv : (env.lookup .here).value = .int64 raw :=
          RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 (by
            rw [hdtc, hdom]; rfl)
        have hv' : (env'.lookup .here).value = .int64 raw' :=
          RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 (by
            rw [hdtc', hdom']; rfl)
        let translator : RawNDArrayValue → RawNDArrayValue := fun rec =>
          match rec with
          | .int64 r => RawNDArrayValue.uint64 (RawNDArray.castInt64ToUInt64 r)
          | _ => rec
        refine alignPreserved hinv.sourceAlign .here
          RecordCap.privNDArray RecordCap.privNDArray
          translator
          ?_h_align ?_h_align' ?_h_records ?_h_records'
          ?_h_bound rfl ?_h_nonexp
          (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
            simp [RecordMetricSpec.UserMapCoherentOn])
          (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
            simp [RecordMetricSpec.UserMetadataCoherent])
          hmono ?_h_finite
        case _h_align => rfl
        case _h_align' => rfl
        case _h_records =>
          have hrecords :
              (env.lookup .here).records =
                (env.lookup .here).value.recordsAlongBottom
                  (env.lookup .here).pshape :=
            PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
              (env.lookup .here) (by rw [hdtc, hdom]; rfl)
          have hrecords_raw :
              (env.lookup .here).records =
                RawNDArrayValue.recordsAlongBottom (env.lookup .here).pshape
                  (.int64 raw) := by
            rw [hrecords, hv]
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [hv]
          simp only [RawNDArrayValue.castInt64ToUInt64]
          rw [RawNDArrayValue.recordsAlongBottom_castInt64ToUInt64]
          rw [← hrecords_raw]
        case _h_records' =>
          have hrecords' :
              (env'.lookup .here).records =
                (env'.lookup .here).value.recordsAlongBottom
                  (env'.lookup .here).pshape :=
            PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
              (env'.lookup .here) (by rw [hdtc', hdom']; rfl)
          have hrecords_raw' :
              (env'.lookup .here).records =
                RawNDArrayValue.recordsAlongBottom (env'.lookup .here).pshape
                  (.int64 raw') := by
            rw [hrecords', hv']
          simp only [PrivNDArray.records, PrivNDArrayStorage.records]
          rw [hv']
          simp only [RawNDArrayValue.castInt64ToUInt64]
          rw [RawNDArrayValue.recordsAlongBottom_castInt64ToUInt64]
          rw [← hrecords_raw']
        case _h_bound =>
          -- labels.bound ≤ output.bound (w.bound = labels.bound)
          show (env.lookup .here).bound ≤ _
          exact Nat.le_refl _
        case _h_nonexp =>
          intro xs ys
          exact lcsDist_map_le _ _ _
        case _h_finite =>
          trivial
    | float64 _ _ _ _ =>
        simp [hdom] at happly₁
    | uint64 _ =>
        simp [hdom] at happly₁

@[reducible] def histogramDDKeyValueInt64
    (edges : List (List Int)) : RawNDArrayValue → Option Nat
  | .int64 row => RawNDArray.histogramDDKeyInt64 edges row
  | .float64 _ => none
  | .uint64 _ => none

theorem histogramDD_targets_nodup (edges : List (List Int)) :
    ((List.range (histogramDDBinsShape edges).natProd).map some).Nodup := by
  have h : (List.range (histogramDDBinsShape edges).natProd).Nodup :=
    List.nodup_range
  exact h.map (fun _ _ heq => Option.some.inj heq)

theorem RawNDArray.histogramDDInt64_data_eq_records
    (raw : RawNDArray Int64) (edges : List (List Int)) :
    (RawNDArray.histogramDDInt64 raw edges).data =
      catHistInt64
        ((List.range (histogramDDBinsShape edges).natProd).map some)
        (((RawNDArrayValue.int64 raw).recordsAlongBottom
            [.record]).map (histogramDDKeyValueInt64 edges)) := by
  unfold RawNDArray.histogramDDInt64 histogramDDBinsShape
  rw [RawNDArrayValue.recordsAlongBottom_int64,
    RawNDArray.recordsAlongBottom_record_head]
  apply congrArg (fun xs =>
    catHistInt64
      ((List.range (List.map (fun e => e.length - 1) edges).natProd).map some)
      xs)
  rw [List.map_map]
  rfl

theorem RawNDArray.histogramDDInt64_checkLinfLe
    (raw : RawNDArray Int64) (edges : List (List Int)) {N : Nat}
    (hCap : raw.splitAxis0.length ≤ N)
    (hFit : N ≤ exactBinary64IntBound) :
    RawNDArray.checkLinfLe N (RawNDArray.histogramDDInt64 raw edges) := by
  unfold RawNDArray.checkLinfLe
  intro c hc
  rw [RawNDArray.histogramDDInt64_data_eq_records] at hc
  unfold catHistInt64 at hc
  simp only [List.mem_map] at hc
  obtain ⟨n, hn, rfl⟩ := hc
  have hn_le_len :
      n ≤ (((RawNDArrayValue.int64 raw).recordsAlongBottom [.record]).map
        (histogramDDKeyValueInt64 edges)).length :=
    catHist_cells_le_length
      ((List.range (histogramDDBinsShape edges).natProd).map some)
      (((RawNDArrayValue.int64 raw).recordsAlongBottom [.record]).map
        (histogramDDKeyValueInt64 edges))
      hn
  have hn_le_N : n ≤ N := by
    exact Nat.le_trans
      (by
        simpa [RawNDArrayValue.recordsAlongBottom_int64,
          RawNDArray.recordsAlongBottom_record_head] using hn_le_len)
      hCap
  have hN_fit : N < 2^63 := by
    unfold exactBinary64IntBound at hFit
    norm_num at hFit ⊢
    omega
  have hn_fit : n < 2^63 := Nat.lt_of_le_of_lt hn_le_N hN_fit
  rw [Int64.toInt_ofNat_of_lt hn_fit]
  simpa [Int.natAbs_natCast] using hn_le_N

private theorem histogramDD_maxRecords_lt_int64 {N : Nat}
    (h : N ≤ exactBinary64IntBound) : N < 2^63 := by
  unfold exactBinary64IntBound at h
  norm_num at h ⊢
  omega

private theorem histogramDDEdgesValid_eq_true_iff (D : Nat)
    (edges : List (List Int)) :
    histogramDDEdgesValid D edges = true ↔
      edges.length = D ∧
        ∀ x ∈ edges,
          (1 < x.length ∧ ∀ v ∈ x,
            v.natAbs ≤ exactBinary64IntBound) ∧
          strictIncreasingIntList x = true := by
  simp [histogramDDEdgesValid, histogramDDIntExactBinary64]

def histogramDDInt64NDArrayRuleSound :
    RuleSoundness histogramDDInt64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp [histogramDDInt64NDArrayImpl]
    repeat
      first
      | rfl
      | split)
  control_sound := control_sound_same_counter (by
    intro env c
    dsimp [histogramDDInt64NDArrayImpl]
    repeat
      first
      | rfl
      | split) (by
    intro env env' c ctx
    have hctrl := ctx.control
    have hv := hctrl.lookup .here
    have hedges : (env.lookup (.there .here) : List (List Int)) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have hpshape : (env.lookup .here).pshape = (env'.lookup .here).pshape :=
      PrivNDArray.ControlRel.pshape_eq hv
    have hdomain : (env.lookup .here).domain = (env'.lookup .here).domain :=
      PrivNDArray.ControlRel.domain_eq hv
    have hbound : (env.lookup .here).bound = (env'.lookup .here).bound :=
      PrivNDArray.ControlRel.bound_eq hv
    have hmax : (env.lookup .here).maxRecords =
        (env'.lookup .here).maxRecords :=
      PrivNDArray.ControlRel.maxRecords_eq hv
    dsimp [histogramDDInt64NDArrayImpl]
    simp only [hedges, hpshape, hdomain, hbound, hmax]
    cases (env'.lookup .here).maxRecords with
    | none => rfl
    | some N =>
        by_cases hN : N ≤ exactBinary64IntBound
        · have hNlit : N ≤ 9007199254740992 := by
            simpa [exactBinary64IntBound] using hN
          simp [hNlit]
          cases (env'.lookup .here).pshape with
          | nil => rfl
          | cons d rest =>
              cases d <;> try rfl
              cases rest with
              | nil => rfl
              | cons d2 rest2 =>
                  cases d2 <;> try rfl
                  next D =>
                    cases rest2 with
                    | nil =>
                        let edges' : List (List Int) :=
                          env'.lookup (.there .here)
                        by_cases hed :
                            edges'.length = D ∧
                              ∀ x ∈ edges',
                                (1 < x.length ∧ ∀ v ∈ x,
                                  v.natAbs ≤ exactBinary64IntBound) ∧
                                strictIncreasingIntList x = true
                        · have hed' :
                              (env'.lookup (.there .here) : List (List Int)).length = D ∧
                                ∀ x ∈ (env'.lookup (.there .here) : List (List Int)),
                                  (1 < x.length ∧ ∀ v ∈ x,
                                    v.natAbs ≤ exactBinary64IntBound) ∧
                                  strictIncreasingIntList x = true := by
                            simpa [edges'] using hed
                          have hEdges : histogramDDEdgesValid D
                              (env'.lookup (.there .here)) = true :=
                            (histogramDDEdgesValid_eq_true_iff D _).2 hed'
                          simp only [dif_pos hEdges]
                          cases hdom : (env'.lookup .here).domain with
                          | int64 linf l1 l2 =>
                              cases linf with
                              | none => simp [ResultControlRel]
                              | some B =>
                                  by_cases hB : B ≤ exactBinary64IntBound <;>
                                    simp [hB, ResultControlRel, ControlRel,
                                      PrivAggNDArray.ControlRel,
                                      PrivAggNDArray.IsZeroBound,
                                      PrivAggNDArray.isZeroBoundBool]
                          | float64 _ _ _ _ => simp [ResultControlRel]
                          | uint64 _ => simp [ResultControlRel]
                        · have hed' :
                              ¬ ((env'.lookup (.there .here) : List (List Int)).length = D ∧
                                  ∀ x ∈ (env'.lookup (.there .here) : List (List Int)),
                                    (1 < x.length ∧ ∀ v ∈ x,
                                      v.natAbs ≤ exactBinary64IntBound) ∧
                                    strictIncreasingIntList x = true) := by
                            simpa [edges'] using hed
                          have hEdges : histogramDDEdgesValid D
                              (env'.lookup (.there .here)) ≠ true := fun h =>
                            hed' ((histogramDDEdgesValid_eq_true_iff D _).1 h)
                          simp only [dif_neg hEdges]
                          rfl
                    | cons _ _ => rfl
        · have hNlit : ¬ N ≤ 9007199254740992 := by
            simpa [exactBinary64IntBound] using hN
          simp [hNlit]
          rfl
    )
  metadata_sound := by
    intro env w c c' hvalid happly
    dsimp [histogramDDInt64NDArrayImpl] at happly
    cases hM : (env.lookup .here).maxRecords with
    | none => rw [hM] at happly; simp at happly
    | some N =>
        rw [hM] at happly
        by_cases hN : N ≤ exactBinary64IntBound
        · have hNlit : N ≤ 9007199254740992 := by
            simpa [exactBinary64IntBound] using hN
          simp [hNlit] at happly
          cases hps : (env.lookup .here).pshape with
          | nil => rw [hps] at happly; simp at happly
          | cons d rest =>
              rw [hps] at happly
              cases d with
              | fixed _ => simp at happly
              | record =>
                cases rest with
                | nil => simp at happly
                | cons d2 rest2 =>
                  cases d2 with
                  | record => simp at happly
                  | fixed D =>
                      cases rest2 with
                      | nil =>
                        let edges : List (List Int) :=
                          env.lookup (.there .here)
                        by_cases hed :
                            edges.length = D ∧
                              ∀ x ∈ edges,
                                (1 < x.length ∧ ∀ v ∈ x,
                                  v.natAbs ≤ exactBinary64IntBound) ∧
                                strictIncreasingIntList x = true
                        · have hed' :
                              (env.lookup (.there .here) : List (List Int)).length = D ∧
                                ∀ x ∈ (env.lookup (.there .here) : List (List Int)),
                                  (1 < x.length ∧ ∀ v ∈ x,
                                    v.natAbs ≤ exactBinary64IntBound) ∧
                                  strictIncreasingIntList x = true := by
                            simpa [edges] using hed
                          have hEdges : histogramDDEdgesValid D
                              (env.lookup (.there .here)) = true :=
                            (histogramDDEdgesValid_eq_true_iff D _).2 hed'
                          simp only [dif_pos hEdges] at happly
                          cases hdom : (env.lookup .here).domain with
                          | int64 linf l1 l2 =>
                              cases linf with
                              | none => simp [hdom] at happly
                              | some B =>
                                have hB : B ≤ exactBinary64IntBound := by
                                  by_contra hB
                                  simp [hdom, hB] at happly
                                simp only [hdom, dif_pos hB, Prod.mk.injEq,
                                  Result.ok.injEq] at happly
                                obtain ⟨hw, _⟩ := happly
                                subst hw
                                refine ⟨?shape, ?domain, trivial⟩
                                · refine ⟨?_, ?_, ?_, ?_⟩
                                  · simp [histogramDDBinsShape]
                                  · exact RawNDArray.histogramDDInt64_valid
                                      (env.lookup .here).value.toInt64
                                      (env.lookup (.there .here))
                                  · exact ⟨rfl, rfl⟩
                                  · rfl
                                · show PrivAggNDArray.DomainValid
                                    {
                                      value := .int64
                                        (RawNDArray.histogramDDInt64
                                          (env.lookup .here).value.toInt64
                                          (env.lookup (.there .here))),
                                      shape := histogramDDBinsShape
                                        (env.lookup (.there .here)),
                                      layout := .flat,
                                      domain := [NDArrayDomain.int64 (some N) none none],
                                      bound := [{
                                        l0 := none,
                                        l1 := some (AggBoundScalar.nat
                                          (env.lookup .here).bound),
                                        linf := none,
                                        l2 := none
                                      }]
                                    }
                                  simp only [PrivAggNDArray.DomainValid,
                                    NDArrayDomain.checkRawRecord]
                                  refine ⟨?_, ?_, ?_⟩
                                  · intro B hB
                                    cases hB
                                    let raw : RawNDArray Int64 :=
                                      (env.lookup .here).value.toInt64
                                    have hdt : (env.lookup .here).value.dtype = .int64 := by
                                      have hhead := (hvalid.metadata .here).shape.2.2.2
                                      rw [hdom] at hhead
                                      simpa [NDArrayDomain.dtype] using hhead
                                    have hraw :
                                        (env.lookup .here).value = .int64 raw :=
                                      RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt
                                    have hSize := (hvalid.metadata .here).size
                                    unfold MetadataComponent.SizeValid
                                      PrivNDArray.SizeValid at hSize
                                    rw [hM, hraw, hps] at hSize
                                    simp [recordsCappedBy,
                                      RawNDArray.recordsAlongBottom_record_head] at hSize
                                    exact RawNDArray.histogramDDInt64_checkLinfLe
                                      raw
                                      (env.lookup (.there .here))
                                      hSize
                                      hN
                                  · intro C hC
                                    cases hC
                                  · intro C hC
                                    cases hC
                          | float64 _ _ _ _ =>
                              rw [hdom] at happly; simp at happly
                          | uint64 _ =>
                              rw [hdom] at happly; simp at happly
                        · have hed' :
                              ¬ ((env.lookup (.there .here) : List (List Int)).length = D ∧
                                  ∀ x ∈ (env.lookup (.there .here) : List (List Int)),
                                    (1 < x.length ∧ ∀ v ∈ x,
                                      v.natAbs ≤ exactBinary64IntBound) ∧
                                    strictIncreasingIntList x = true) := by
                            simpa [edges] using hed
                          have hEdges : histogramDDEdgesValid D
                              (env.lookup (.there .here)) ≠ true := fun h =>
                            hed' ((histogramDDEdgesValid_eq_true_iff D _).1 h)
                          simp only [dif_neg hEdges] at happly
                          simp at happly
                      | cons _ _ => simp at happly
        · have hNlit : ¬ N ≤ 9007199254740992 := by
            simpa [exactBinary64IntBound] using hN
          simp [hNlit] at happly
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    have hvctrl := hctrl.lookup .here
    have hedges : (env.lookup (.there .here) : List (List Int)) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    have hpshape : (env.lookup .here).pshape = (env'.lookup .here).pshape :=
      PrivNDArray.ControlRel.pshape_eq hvctrl
    have hdomain : (env.lookup .here).domain = (env'.lookup .here).domain :=
      PrivNDArray.ControlRel.domain_eq hvctrl
    have hboundEq : (env.lookup .here).bound = (env'.lookup .here).bound :=
      PrivNDArray.ControlRel.bound_eq hvctrl
    have hmax : (env.lookup .here).maxRecords =
        (env'.lookup .here).maxRecords :=
      PrivNDArray.ControlRel.maxRecords_eq hvctrl
    dsimp [histogramDDInt64NDArrayImpl] at happly₁ happly₂
    cases hM : (env.lookup .here).maxRecords with
    | none => rw [hM] at happly₁; simp at happly₁
    | some N =>
        have hM' : (env'.lookup .here).maxRecords = some N := hmax ▸ hM
        rw [hM] at happly₁
        rw [hM'] at happly₂
        by_cases hN : N ≤ exactBinary64IntBound
        · have hNlit : N ≤ 9007199254740992 := by
            simpa [exactBinary64IntBound] using hN
          simp [hNlit] at happly₁
          simp [hNlit] at happly₂
          cases hps : (env.lookup .here).pshape with
          | nil => rw [hps] at happly₁; simp at happly₁
          | cons d rest =>
              have hps' : (env'.lookup .here).pshape = d :: rest := hpshape ▸ hps
              rw [hps] at happly₁
              rw [hps'] at happly₂
              cases d with
              | fixed _ => simp at happly₁
              | record =>
                cases rest with
                | nil => simp at happly₁
                | cons d2 rest2 =>
                  cases d2 with
                  | record => simp at happly₁
                  | fixed D =>
                      cases rest2 with
                      | nil =>
                        let edges : List (List Int) :=
                          env.lookup (.there .here)
                        by_cases hed :
                            edges.length = D ∧
                              ∀ x ∈ edges,
                                (1 < x.length ∧ ∀ v ∈ x,
                                  v.natAbs ≤ exactBinary64IntBound) ∧
                                strictIncreasingIntList x = true
                        · have hed₁ :
                              (env.lookup (.there .here) : List (List Int)).length = D ∧
                                ∀ x ∈ (env.lookup (.there .here) : List (List Int)),
                                  (1 < x.length ∧ ∀ v ∈ x,
                                    v.natAbs ≤ exactBinary64IntBound) ∧
                                  strictIncreasingIntList x = true := by
                            simpa [edges] using hed
                          have hed₂ :
                              (env'.lookup (.there .here) : List (List Int)).length = D ∧
                                ∀ x ∈ (env'.lookup (.there .here) : List (List Int)),
                                  (1 < x.length ∧ ∀ v ∈ x,
                                    v.natAbs ≤ exactBinary64IntBound) ∧
                                  strictIncreasingIntList x = true := by
                            simpa [← hedges] using hed₁
                          have hEdges₁ : histogramDDEdgesValid D
                              (env.lookup (.there .here)) = true :=
                            (histogramDDEdgesValid_eq_true_iff D _).2 hed₁
                          have hEdges₂ : histogramDDEdgesValid D
                              (env'.lookup (.there .here)) = true :=
                            (histogramDDEdgesValid_eq_true_iff D _).2 hed₂
                          simp only [dif_pos hEdges₁] at happly₁
                          simp only [dif_pos hEdges₂] at happly₂
                          cases hdom : (env.lookup .here).domain with
                          | int64 linf l1 l2 =>
                              have hdom' : (env'.lookup .here).domain =
                                  .int64 linf l1 l2 := hdomain ▸ hdom
                              cases linf with
                              | none => simp [hdom] at happly₁
                              | some B =>
                                have hB : B ≤ exactBinary64IntBound := by
                                  by_contra hB
                                  simp [hdom, hB] at happly₁
                                simp only [hdom, hdom', dif_pos hB, Prod.mk.injEq,
                                  Result.ok.injEq] at happly₁ happly₂
                                obtain ⟨hw, _⟩ := happly₁
                                obtain ⟨hw', _⟩ := happly₂
                                subst hw
                                subst hw'
                                refine ⟨rfl, ?_, ?_, ?_, ?_⟩
                                · exact congrArg histogramDDBinsShape hedges
                                · exact PrivAggNDArray.ControlRel.domain_eq hctrl_out
                                · exact PrivAggNDArray.ControlRel.bound_eq hctrl_out
                                · simp only [PrivAggNDArray.BoundRelBody, hedges, and_true]
                                  change Metric.l1Int64List.dist
                                      (RawNDArray.histogramDDInt64
                                        (env.lookup .here).value.toInt64
                                        (env'.lookup (.there .here))).data
                                      (RawNDArray.histogramDDInt64
                                        (env'.lookup .here).value.toInt64
                                        (env'.lookup (.there .here))).data ≤
                                    (env.lookup .here).bound
                                  rw [← hedges]
                                  let raw : RawNDArray Int64 :=
                                    (env.lookup .here).value.toInt64
                                  let raw' : RawNDArray Int64 :=
                                    (env'.lookup .here).value.toInt64
                                  have hdt : (env.lookup .here).value.dtype = .int64 := by
                                    have hhead := (hvalid.metadata .here).shape.2.2.2
                                    rw [hdom] at hhead
                                    simpa [NDArrayDomain.dtype] using hhead
                                  have hdt' : (env'.lookup .here).value.dtype = .int64 := by
                                    have hhead := (hvalid'.metadata .here).shape.2.2.2
                                    rw [hdom'] at hhead
                                    simpa [NDArrayDomain.dtype] using hhead
                                  have hraw :
                                      (env.lookup .here).value = .int64 raw :=
                                    RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt
                                  have hraw' :
                                      (env'.lookup .here).value = .int64 raw' :=
                                    RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt'
                                  obtain ⟨_hbeq, hdist⟩ := hinv.bound.boundRel .here
                                  have hrecords :
                                      (env.lookup .here).records =
                                        ((RawNDArrayValue.int64 raw).recordsAlongBottom
                                          [.record]) := by
                                    rw [PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
                                      (env.lookup .here) hdt, hraw, hps]
                                    simp [RawNDArray.recordsAlongBottom_record_head]
                                  have hrecords' :
                                      (env'.lookup .here).records =
                                        ((RawNDArrayValue.int64 raw').recordsAlongBottom
                                          [.record]) := by
                                    rw [PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
                                      (env'.lookup .here) hdt', hraw', hps']
                                    simp [RawNDArray.recordsAlongBottom_record_head]
                                  have hLen : ((RawNDArrayValue.int64 raw).recordsAlongBottom
                                        [.record]).length < 2^63 := by
                                    have hSize := (hvalid.metadata .here).size
                                    unfold MetadataComponent.SizeValid
                                      PrivNDArray.SizeValid at hSize
                                    rw [hM, hraw, hps] at hSize
                                    simp [recordsCappedBy,
                                      RawNDArray.recordsAlongBottom_record_head] at hSize
                                    simpa [RawNDArray.recordsAlongBottom_record_head]
                                      using Nat.lt_of_le_of_lt hSize
                                        (histogramDD_maxRecords_lt_int64 hN)
                                  have hLen' : ((RawNDArrayValue.int64 raw').recordsAlongBottom
                                        [.record]).length < 2^63 := by
                                    have hSize := (hvalid'.metadata .here).size
                                    unfold MetadataComponent.SizeValid
                                      PrivNDArray.SizeValid at hSize
                                    rw [hM', hraw', hps'] at hSize
                                    simp [recordsCappedBy,
                                      RawNDArray.recordsAlongBottom_record_head] at hSize
                                    simpa [RawNDArray.recordsAlongBottom_record_head]
                                      using Nat.lt_of_le_of_lt hSize
                                        (histogramDD_maxRecords_lt_int64 hN)
                                  rw [RawNDArray.histogramDDInt64_data_eq_records,
                                    RawNDArray.histogramDDInt64_data_eq_records]
                                  exact Nat.le_trans
                                    (catHistInt64_l1_le_lcsDist
                                      ((List.range
                                        (histogramDDBinsShape
                                          (env.lookup (.there .here) :
                                            List (List Int))).natProd).map some)
                                      (histogramDD_targets_nodup
                                        (env.lookup (.there .here)))
                                      (((RawNDArrayValue.int64 raw).recordsAlongBottom
                                        [.record]).map
                                        (histogramDDKeyValueInt64
                                          (env.lookup (.there .here))))
                                      (((RawNDArrayValue.int64 raw').recordsAlongBottom
                                        [.record]).map
                                        (histogramDDKeyValueInt64
                                          (env.lookup (.there .here))))
                                      (by rw [List.length_map]; exact hLen)
                                      (by rw [List.length_map]; exact hLen'))
                                    (Nat.le_trans
                                      (lcsDist_map_le _ _ _)
                                      (by simpa [hrecords, hrecords'] using hdist))
                          | float64 _ _ _ _ =>
                              rw [hdom] at happly₁; simp at happly₁
                          | uint64 _ =>
                              rw [hdom] at happly₁; simp at happly₁
                        · have hed' :
                              ¬ ((env.lookup (.there .here) : List (List Int)).length = D ∧
                                  ∀ x ∈ (env.lookup (.there .here) : List (List Int)),
                                    (1 < x.length ∧ ∀ v ∈ x,
                                      v.natAbs ≤ exactBinary64IntBound) ∧
                                    strictIncreasingIntList x = true) := by
                            simpa [edges] using hed
                          have hEdges : histogramDDEdgesValid D
                              (env.lookup (.there .here)) ≠ true := fun h =>
                            hed' ((histogramDDEdgesValid_eq_true_iff D _).1 h)
                          simp only [dif_neg hEdges] at happly₁
                          simp at happly₁
                      | cons _ _ => simp at happly₁
        · have hNlit : ¬ N ≤ 9007199254740992 := by
            simpa [exactBinary64IntBound] using hN
          simp [hNlit] at happly₁
  align_sound := fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono

theorem matMulInt64LatticeAggParams?_eq_of_controlRel
    {left left' right right' : PrivNDArray}
    (hl : ControlRel .privNDArray left left')
    (hr : ControlRel .privNDArray right right') :
    matMulInt64LatticeAggParams? left right =
      matMulInt64LatticeAggParams? left' right' := by
  unfold matMulInt64LatticeAggParams?
  rw [hl.1, hr.1, hl.2.1, hr.2.1, hl.2.2.1, hr.2.2.1,
      hl.2.2.2.2.1, hr.2.2.2.2.1]

private theorem matMulInt64LatticeCommonNorm?_some
    {left right : NDArrayDomain} {norm : MatMulInt64LatticeCommonNorm}
    (h : matMulInt64LatticeCommonNorm? left right = some norm) :
    left.signedRecordMatMulBound? norm.useL2 = some norm.Cx ∧
      right.signedRecordMatMulBound? norm.useL2 = some norm.Cy := by
  cases left <;> cases right <;>
    try simp [matMulInt64LatticeCommonNorm?] at h
  case int64.int64 linfL l1L l2L linfR l1R l2R =>
    cases l2L <;> cases l2R <;> cases l1L <;> cases l1R <;>
      simp [NDArrayDomain.signedRecordMatMulBound?,
        NDArrayDomain.signedRecordL1Bound?, NDArrayDomain.recordL1Bound?,
        NDArrayDomain.signedRecordL2Bound?, NDArrayDomain.recordL2Bound?] at h ⊢
    all_goals
      subst norm
      simp

theorem matMulInt64LatticeAggParams?_some
    {left right : PrivNDArray} {p : MatMulInt64LatticeAggParams}
    (h : matMulInt64LatticeAggParams? left right = some p) :
    left.pshape = [.fixed p.D, .record] ∧
      right.pshape = [.record, .fixed p.M] ∧
      left.domain.signedRecordMatMulBound? p.useL2 = some p.Cx ∧
      right.domain.signedRecordMatMulBound? p.useL2 = some p.Cy ∧
      (∃ Nl Nr, left.maxRecords = some Nl ∧ right.maxRecords = some Nr ∧
        p.N = min Nl Nr) ∧
      p.N * (p.Cx * p.Cy) ≤ Int64.maxValue.toInt.natAbs ∧
      p.N * (p.Cx * p.Cy) ≤ exactBinary64IntBound ∧
      left.align = right.align := by
  unfold matMulInt64LatticeAggParams? at h
  split at h <;> try contradiction
  next D M Nl Nr hLeftShape hRightShape hLeftMax hRightMax =>
    cases hNorm : matMulInt64LatticeCommonNorm? left.domain right.domain with
    | none => simp [hNorm] at h
    | some norm =>
        rw [hNorm] at h
        dsimp only at h
        by_cases hInt : min Nl Nr * (norm.Cx * norm.Cy) ≤
            Int64.maxValue.toInt.natAbs
        · rw [if_pos hInt] at h
          by_cases hExact : min Nl Nr * (norm.Cx * norm.Cy) ≤ exactBinary64IntBound
          · rw [if_pos hExact] at h
            by_cases hAlign : left.align = right.align
            · rw [if_pos hAlign] at h
              cases h
              obtain ⟨hDomLeft, hDomRight⟩ :=
                matMulInt64LatticeCommonNorm?_some hNorm
              exact ⟨hLeftShape, hRightShape, hDomLeft, hDomRight,
                ⟨Nl, Nr, hLeftMax, hRightMax, rfl⟩,
                hInt, hExact, hAlign⟩
            · rw [if_neg hAlign] at h
              contradiction
          · rw [if_neg hExact] at h
            contradiction
        · rw [if_neg hInt] at h
          contradiction

theorem matMulInt64LatticeAggParams?_left_value_eq_int64_toInt64
    {left right : PrivNDArray} {p : MatMulInt64LatticeAggParams}
    (h : matMulInt64LatticeAggParams? left right = some p)
    (hvalid : PrivNDArray.MetadataValid left) :
    left.value = .int64 left.value.toInt64 := by
  obtain ⟨_, _, hdom, _, _, _, _, _⟩ := matMulInt64LatticeAggParams?_some h
  have hdtc := PrivNDArray.value_dtype_eq_domain_dtype hvalid
  have hdt_dom : left.domain.dtype = .int64 :=
    NDArrayDomain.dtype_eq_int64_of_signedRecordMatMulBound?_some hdom
  have hdt : left.value.dtype = .int64 := by rw [hdtc, hdt_dom]
  exact RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt

theorem matMulInt64LatticeAggParams?_right_value_eq_int64_toInt64
    {left right : PrivNDArray} {p : MatMulInt64LatticeAggParams}
    (h : matMulInt64LatticeAggParams? left right = some p)
    (hvalid : PrivNDArray.MetadataValid right) :
    right.value = .int64 right.value.toInt64 := by
  obtain ⟨_, _, _, hdom, _, _, _, _⟩ := matMulInt64LatticeAggParams?_some h
  have hdtc := PrivNDArray.value_dtype_eq_domain_dtype hvalid
  have hdt_dom : right.domain.dtype = .int64 :=
    NDArrayDomain.dtype_eq_int64_of_signedRecordMatMulBound?_some hdom
  have hdt : right.value.dtype = .int64 := by rw [hdtc, hdt_dom]
  exact RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt

theorem matMulInt64LatticeAggErrorKind_eq_of_controlRel
    {left left' right right' : PrivNDArray}
    (hl : ControlRel .privNDArray left left')
    (hr : ControlRel .privNDArray right right') :
    matMulInt64LatticeAggErrorKind left right =
      matMulInt64LatticeAggErrorKind left' right' := by
  unfold matMulInt64LatticeAggErrorKind
  rw [hl.1, hr.1, hl.2.1, hr.2.1, hl.2.2.1, hr.2.2.1,
      hl.2.2.2.2.1, hr.2.2.2.2.1]

theorem matMulInt64LatticeAggResult_ok_inv {left right : PrivNDArray}
    {out : PrivAggNDArray}
    (h : matMulInt64LatticeAggResult left right = .ok out) :
    ∃ p rawLeft rawRight,
      matMulInt64LatticeAggParams? left right = some p ∧
      rawLeft = left.value.toInt64 ∧ rawRight = right.value.toInt64 ∧
      out = {
        value := .int64 (RawNDArray.matMulInt64Lattice p.D p.M rawLeft rawRight),
        shape := [p.D, p.M],
        layout := .flat,
        domain := [NDArrayDomain.int64 (some (p.N * (p.Cx * p.Cy))) none none],
        bound := [if p.useL2 then
          AggBound.l2Nat (left.bound * (p.Cx * p.Cy))
        else AggBound.l1Nat (left.bound * (p.Cx * p.Cy))] } := by
  unfold matMulInt64LatticeAggResult at h
  cases hP : matMulInt64LatticeAggParams? left right with
  | none => rw [hP] at h; cases h
  | some p =>
      refine ⟨p, left.value.toInt64, right.value.toInt64, rfl, rfl, rfl, ?_⟩
      rw [hP] at h
      cases h
      rfl

theorem matMulInt64LatticeAggResult_control
    {left left' right right' : PrivNDArray}
    (hl : ControlRel .privNDArray left left')
    (hr : ControlRel .privNDArray right right') :
    ResultControlRel .privAggNDArray
      (matMulInt64LatticeAggResult left right)
      (matMulInt64LatticeAggResult left' right') := by
  have hPeq := matMulInt64LatticeAggParams?_eq_of_controlRel hl hr
  have hEKeq := matMulInt64LatticeAggErrorKind_eq_of_controlRel hl hr
  unfold matMulInt64LatticeAggResult
  cases hP : matMulInt64LatticeAggParams? left right with
  | none =>
      rw [hPeq] at hP
      rw [hP]
      simp [ResultControlRel, hEKeq]
  | some p =>
      have hP' : matMulInt64LatticeAggParams? left' right' = some p := hPeq ▸ hP
      rw [hP']
      show PrivAggNDArray.ControlRel _ _
      refine ⟨rfl, rfl, rfl, ?_, ?_⟩
      · rw [hl.2.2.2.1]
      · intro hz
        cases hUseL2 : p.useL2 <;>
          simp [hUseL2, PrivAggNDArray.IsZeroBound,
            PrivAggNDArray.isZeroBoundBool, AggBound.l1Nat, AggBound.l2Nat] at hz

theorem matMulInt64LatticeAggResult_output_cell_natAbs_le
    {left right : PrivNDArray} {p : MatMulInt64LatticeAggParams}
    {rawLeft rawRight : RawNDArray Int64}
    (hP : matMulInt64LatticeAggParams? left right = some p)
    (hL : rawLeft = left.value.toInt64)
    (hR : rawRight = right.value.toInt64)
    (hvalidL : PrivNDArray.MetadataValid left)
    (hvalidR : PrivNDArray.MetadataValid right) :
    ∀ c ∈ (RawNDArray.matMulInt64Lattice p.D p.M rawLeft rawRight).data,
      c.toInt.natAbs ≤ p.N * (p.Cx * p.Cy) := by
  subst rawLeft
  subst rawRight
  obtain ⟨hpsLeft, hpsRight, hdomLeft, hdomRight,
    ⟨NcapL, NcapR, hmaxLeft, hmaxRight, hNdef⟩,
    hRange, _hExact, _hAlign⟩ := matMulInt64LatticeAggParams?_some hP
  have hvalLeft := matMulInt64LatticeAggParams?_left_value_eq_int64_toInt64 hP hvalidL
  have hvalRight := matMulInt64LatticeAggParams?_right_value_eq_int64_toInt64 hP hvalidR
  have hrawValidLeft : left.value.toInt64.Valid := by
    have h := hvalidL.shape.1
    rw [hvalLeft] at h
    simpa using h
  have hrawValidRight : right.value.toInt64.Valid := by
    have h := hvalidR.shape.1
    rw [hvalRight] at h
    simpa using h
  have hshapeValidLeft : shapeValid [.fixed p.D, .record] left.value.toInt64.shape := by
    have h := hvalidL.shape.2.1
    rw [hpsLeft, hvalLeft] at h
    simpa using h
  have hshapeValidRight : shapeValid [.record, .fixed p.M] right.value.toInt64.shape := by
    have h := hvalidR.shape.2.1
    rw [hpsRight, hvalRight] at h
    simpa using h
  obtain ⟨Nleft, hrawShapeLeft⟩ := shapeValid_fixed_record_inv hshapeValidLeft
  obtain ⟨Nright, hrawShapeRight⟩ := shapeValid_record_fixed_inv hshapeValidRight
  have hNormLeft :
      ∀ rec ∈ left.value.toInt64.recordsAlongBottom [.fixed p.D, .record],
        RawNDArray.checkMatMulRecordNorm p.useL2 p.Cx rec := by
    intro rec hrec
    have h := PrivNDArray.record_toInt64_checkMatMulRecordNorm
      (rec := RawNDArrayValue.int64 rec) hvalidL hdomLeft (by
        rw [hvalLeft, hpsLeft, RawNDArrayValue.recordsAlongBottom_int64]
        exact List.mem_map.mpr ⟨rec, hrec, rfl⟩)
    simpa using h
  have hNormRight :
      ∀ rec ∈ right.value.toInt64.recordsAlongBottom [.record, .fixed p.M],
        RawNDArray.checkMatMulRecordNorm p.useL2 p.Cy rec := by
    intro rec hrec
    have h := PrivNDArray.record_toInt64_checkMatMulRecordNorm
      (rec := RawNDArrayValue.int64 rec) hvalidR hdomRight (by
        rw [hvalRight, hpsRight, RawNDArrayValue.recordsAlongBottom_int64]
        exact List.mem_map.mpr ⟨rec, hrec, rfl⟩)
    simpa using h
  have hlenLeft :
      (left.value.recordsAlongBottom left.pshape).length = Nleft := by
    rw [hvalLeft, hpsLeft, RawNDArrayValue.recordsAlongBottom_int64, List.length_map]
    cases hraw : left.value.toInt64 with
    | mk sh data =>
        rw [hraw] at hrawShapeLeft
        cases hrawShapeLeft
        rw [RawNDArray.recordsAlongBottom_fixed_record_rank2
          (m := Nleft) (n := p.D) (data := data)]
        simp
  have hlenRight :
      (right.value.recordsAlongBottom right.pshape).length = Nright := by
    rw [hvalRight, hpsRight, RawNDArrayValue.recordsAlongBottom_int64, List.length_map]
    cases hraw : right.value.toInt64 with
    | mk sh data =>
        rw [hraw] at hrawShapeRight
        cases hrawShapeRight
        rw [RawNDArray.recordsAlongBottom_record_fixed_rank2
          (m := Nright) (n := p.M) (data := data)]
        simp
  have hcapLeft : Nleft ≤ NcapL := by
    have hsize := hvalidL.size
    unfold PrivNDArray.SizeValid at hsize
    rw [hmaxLeft] at hsize
    unfold recordsCappedBy at hsize
    simpa [hlenLeft] using hsize
  have hcapRight : Nright ≤ NcapR := by
    have hsize := hvalidR.size
    unfold PrivNDArray.SizeValid at hsize
    rw [hmaxRight] at hsize
    unfold recordsCappedBy at hsize
    simpa [hlenRight] using hsize
  by_cases hEq : Nleft = Nright
  · intro c hc
    have hRangeLeft : Nleft * (p.Cx * p.Cy) ≤ Int64.maxValue.toInt.natAbs := by
      have hcap : Nleft ≤ p.N := by
        rw [hNdef]
        exact Nat.le_min.mpr ⟨hcapLeft, by simpa [hEq] using hcapRight⟩
      exact Nat.le_trans (Nat.mul_le_mul_right (p.Cx * p.Cy) hcap) hRange
    have hcell := RawNDArray.matMulInt64Lattice_cell_natAbs_le_of_record_norm_bounds
      (D := p.D) (N := Nleft) (M := p.M) (Cx := p.Cx) (Cy := p.Cy)
      (useL2 := p.useL2)
      (left := left.value.toInt64) (right := right.value.toInt64)
      hrawShapeLeft (by simpa [hEq] using hrawShapeRight)
      hrawValidLeft hrawValidRight hRangeLeft hNormLeft
      (by simpa [hEq] using hNormRight)
    have hcBound := hcell c hc
    have hcap : Nleft ≤ p.N := by
      rw [hNdef]
      exact Nat.le_min.mpr ⟨hcapLeft, by simpa [hEq] using hcapRight⟩
    exact Nat.le_trans hcBound (Nat.mul_le_mul_right (p.Cx * p.Cy) hcap)
  · intro c hc
    have hcZero : c.toInt = 0 := by
      unfold RawNDArray.matMulInt64Lattice at hc
      simp [hrawShapeLeft, hrawShapeRight, hEq] at hc
      have hcEq : c = 0 := hc.2
      rw [hcEq]
      simp
    rw [hcZero]
    exact Nat.zero_le _

def matMulInt64LatticeNDArrayRuleSound :
    RuleSoundness matMulInt64LatticeNDArrayImpl where
  counter_sound := counter_sound_same (fun _ _ => rfl)
  control_sound := control_sound_same_counter (fun _ _ => rfl) (by
    intro env env' c ctx
    exact matMulInt64LatticeAggResult_control
      (ctx.control.lookup .here) (ctx.control.lookup (.there .here))
    )
  metadata_sound := by
    intro env w c c' hvalid happly
    simp only [matMulInt64LatticeNDArrayImpl, Prod.mk.injEq] at happly
    obtain ⟨hres, _⟩ := happly
    obtain ⟨p, rawLeft, rawRight, hP, hL, hR, hw⟩ :=
      matMulInt64LatticeAggResult_ok_inv hres
    cases hw
    refine ⟨⟨?val_shape, ?val_valid, ?layout_valid, ?dtype⟩, ?domain, trivial⟩
    · show (RawNDArrayValue.int64
          (RawNDArray.matMulInt64Lattice p.D p.M rawLeft rawRight)).shape = [p.D, p.M]
      rw [RawNDArrayValue.shape_int64, RawNDArray.matMulInt64Lattice_shape]
    · show (RawNDArrayValue.int64
          (RawNDArray.matMulInt64Lattice p.D p.M rawLeft rawRight)).Valid
      exact RawNDArray.matMulInt64Lattice_valid (D := p.D) (M := p.M)
        (left := rawLeft) (right := rawRight)
    · exact ⟨rfl, rfl⟩
    · rfl
    · show PrivAggNDArray.DomainValid
        ({ value := .int64 (RawNDArray.matMulInt64Lattice p.D p.M rawLeft rawRight),
           shape := [p.D, p.M],
           layout := .flat,
           domain := [NDArrayDomain.int64 (some (p.N * (p.Cx * p.Cy))) none none],
           bound := [if p.useL2 then
             AggBound.l2Nat ((env.lookup .here).bound * (p.Cx * p.Cy))
           else AggBound.l1Nat ((env.lookup .here).bound * (p.Cx * p.Cy))] } :
             PrivAggNDArray)
      simp only [PrivAggNDArray.DomainValid]
      refine ⟨?linf, ?l1, ?l2⟩
      · intro B hB
        injection hB with hBeq
        rw [← hBeq]
        unfold RawNDArray.checkLinfLe
        exact matMulInt64LatticeAggResult_output_cell_natAbs_le
          hP hL hR (hvalid.metadata .here) (hvalid.metadata (.there .here))
      · intro _ h; cases h
      · intro _ h; cases h
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have hvalid := hinv.valid
    have hvalid' := hinv.valid'
    simp only [matMulInt64LatticeNDArrayImpl, Prod.mk.injEq] at happly₁ happly₂
    obtain ⟨hres₁, _⟩ := happly₁
    obtain ⟨hres₂, _⟩ := happly₂
    obtain ⟨p, rawLeft, rawRight, hP, hL, hR, hw⟩ :=
      matMulInt64LatticeAggResult_ok_inv hres₁
    obtain ⟨p', rawLeft', rawRight', hP', hL', hR', hw'⟩ :=
      matMulInt64LatticeAggResult_ok_inv hres₂
    have hPeq := matMulInt64LatticeAggParams?_eq_of_controlRel
      (hctrl.lookup .here) (hctrl.lookup (.there .here))
    rw [hP, hP'] at hPeq
    have hpEq : p = p' := Option.some.inj hPeq
    subst hpEq
    cases hw
    cases hw'
    refine ⟨hctrl_out.1, hctrl_out.2.1, hctrl_out.2.2.1,
      hctrl_out.2.2.2.1, ?_⟩
    unfold PrivAggNDArray.BoundRelBody
    have hSome := matMulInt64LatticeAggParams?_some hP
    obtain ⟨hpsLeft, hpsRight, hdomLeft, hdomRight,
      ⟨NcapL, NcapR, hmaxLeft, hmaxRight, hNdef⟩,
      hRange, _hExact, hAlign⟩ := hSome
    have hSome' := matMulInt64LatticeAggParams?_some hP'
    have hvalLeft := matMulInt64LatticeAggParams?_left_value_eq_int64_toInt64
      hP (hvalid.metadata .here)
    have hvalRight := matMulInt64LatticeAggParams?_right_value_eq_int64_toInt64
      hP (hvalid.metadata (.there .here))
    have hvalLeft' := matMulInt64LatticeAggParams?_left_value_eq_int64_toInt64
      hP' (hvalid'.metadata .here)
    have hvalRight' := matMulInt64LatticeAggParams?_right_value_eq_int64_toInt64
      hP' (hvalid'.metadata (.there .here))
    have hrawLeftEq : rawLeft = (env.lookup .here).value.toInt64 := hL
    have hrawRightEq : rawRight = (env.lookup (.there .here)).value.toInt64 := hR
    have hrawLeftEq' : rawLeft' = (env'.lookup .here).value.toInt64 := hL'
    have hrawRightEq' : rawRight' = (env'.lookup (.there .here)).value.toInt64 := hR'
    subst rawLeft
    subst rawRight
    subst rawLeft'
    subst rawRight'
    have hrawValidLeft : (env.lookup .here).value.toInt64.Valid := by
      have h := (hvalid.metadata .here).shape.1
      rw [hvalLeft] at h
      simpa using h
    have hrawValidRight : (env.lookup (.there .here)).value.toInt64.Valid := by
      have h := (hvalid.metadata (.there .here)).shape.1
      rw [hvalRight] at h
      simpa using h
    have hrawValidLeft' : (env'.lookup .here).value.toInt64.Valid := by
      have h := (hvalid'.metadata .here).shape.1
      rw [hvalLeft'] at h
      simpa using h
    have hrawValidRight' : (env'.lookup (.there .here)).value.toInt64.Valid := by
      have h := (hvalid'.metadata (.there .here)).shape.1
      rw [hvalRight'] at h
      simpa using h
    have hshapeValidLeft :
        shapeValid [.fixed p.D, .record] (env.lookup .here).value.toInt64.shape := by
      have h := (hvalid.metadata .here).shape.2.1
      rw [hpsLeft, hvalLeft] at h
      simpa using h
    have hshapeValidRight :
        shapeValid [.record, .fixed p.M] (env.lookup (.there .here)).value.toInt64.shape := by
      have h := (hvalid.metadata (.there .here)).shape.2.1
      rw [hpsRight, hvalRight] at h
      simpa using h
    have hshapeValidLeft' :
        shapeValid [.fixed p.D, .record] (env'.lookup .here).value.toInt64.shape := by
      have h := (hvalid'.metadata .here).shape.2.1
      have hps' : (env'.lookup .here).pshape = [.fixed p.D, .record] := by
        have hctrlLeft := hctrl.lookup .here
        rw [← hctrlLeft.1]
        exact hpsLeft
      rw [hps', hvalLeft'] at h
      simpa using h
    have hshapeValidRight' :
        shapeValid [.record, .fixed p.M] (env'.lookup (.there .here)).value.toInt64.shape := by
      have h := (hvalid'.metadata (.there .here)).shape.2.1
      have hps' : (env'.lookup (.there .here)).pshape = [.record, .fixed p.M] := by
        have hctrlRight := hctrl.lookup (.there .here)
        rw [← hctrlRight.1]
        exact hpsRight
      rw [hps', hvalRight'] at h
      simpa using h
    obtain ⟨Nleft, hshapeLeft⟩ := shapeValid_fixed_record_inv hshapeValidLeft
    obtain ⟨Nright, hshapeRight⟩ := shapeValid_record_fixed_inv hshapeValidRight
    obtain ⟨Nleft', hshapeLeft'⟩ := shapeValid_fixed_record_inv hshapeValidLeft'
    obtain ⟨Nright', hshapeRight'⟩ := shapeValid_record_fixed_inv hshapeValidRight'
    have hfinLeft : RecordCap.privNDArray.HasSourceBound (env.lookup .here) :=
      trivial
    obtain ⟨σ, kind, xs, ys, proj₁, proj₂,
      h1xs, h1ys, h2xs, h2ys, hsrcBound, hkind, _hne₁, _hne₂⟩ :=
      hinv.sourceAlign.sharedSources.sharedSourceOfRef
        (.privNDArray) (.privNDArray) .here (.there .here)
        rfl rfl hAlign hfinLeft
    have hdomLeft' :
        (env'.lookup .here).domain.signedRecordMatMulBound? p.useL2 = some p.Cx := by
      have hctrlLeft := hctrl.lookup .here
      rw [← hctrlLeft.2.2.1]
      exact hdomLeft
    have hdomRight' :
        (env'.lookup (.there .here)).domain.signedRecordMatMulBound? p.useL2 =
          some p.Cy := by
      have hctrlRight := hctrl.lookup (.there .here)
      rw [← hctrlRight.2.2.1]
      exact hdomRight
    have hdtLeft : (env.lookup .here).value.dtype = .int64 := by
      rw [PrivNDArray.value_dtype_eq_domain_dtype (hvalid.metadata .here)]
      exact NDArrayDomain.dtype_eq_int64_of_signedRecordMatMulBound?_some hdomLeft
    have hdtRight : (env.lookup (.there .here)).value.dtype = .int64 := by
      rw [PrivNDArray.value_dtype_eq_domain_dtype (hvalid.metadata (.there .here))]
      exact NDArrayDomain.dtype_eq_int64_of_signedRecordMatMulBound?_some hdomRight
    have hdtLeft' : (env'.lookup .here).value.dtype = .int64 := by
      rw [PrivNDArray.value_dtype_eq_domain_dtype (hvalid'.metadata .here)]
      exact NDArrayDomain.dtype_eq_int64_of_signedRecordMatMulBound?_some hdomLeft'
    have hdtRight' : (env'.lookup (.there .here)).value.dtype = .int64 := by
      rw [PrivNDArray.value_dtype_eq_domain_dtype (hvalid'.metadata (.there .here))]
      exact NDArrayDomain.dtype_eq_int64_of_signedRecordMatMulBound?_some hdomRight'
    have hrecordsLeft :
        (env.lookup .here).records =
          (env.lookup .here).value.recordsAlongBottom
            (env.lookup .here).pshape :=
      PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
        (env.lookup .here) hdtLeft
    have hrecordsRight :
        (env.lookup (.there .here)).records =
          (env.lookup (.there .here)).value.recordsAlongBottom
            (env.lookup (.there .here)).pshape :=
      PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
        (env.lookup (.there .here)) hdtRight
    have hrecordsLeft' :
        (env'.lookup .here).records =
          (env'.lookup .here).value.recordsAlongBottom
            (env'.lookup .here).pshape :=
      PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
        (env'.lookup .here) hdtLeft'
    have hrecordsRight' :
        (env'.lookup (.there .here)).records =
          (env'.lookup (.there .here)).value.recordsAlongBottom
            (env'.lookup (.there .here)).pshape :=
      PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
        (env'.lookup (.there .here)) hdtRight'
    have h1xsRec : (env.lookup .here).value.recordsAlongBottom
        (env.lookup .here).pshape = xs.map proj₁ := by
      rw [← hrecordsLeft]
      exact h1xs
    have h1ysRec : (env'.lookup .here).value.recordsAlongBottom
        (env'.lookup .here).pshape = ys.map proj₁ := by
      rw [← hrecordsLeft']
      exact h1ys
    have h2xsRec : (env.lookup (.there .here)).value.recordsAlongBottom
        (env.lookup (.there .here)).pshape = xs.map proj₂ := by
      rw [← hrecordsRight]
      exact h2xs
    have h2ysRec : (env'.lookup (.there .here)).value.recordsAlongBottom
        (env'.lookup (.there .here)).pshape = ys.map proj₂ := by
      rw [← hrecordsRight']
      exact h2ys
    have h1xsRecP : (env.lookup .here).value.recordsAlongBottom
        [.fixed p.D, .record] = xs.map proj₁ := by
      rw [← hpsLeft]
      exact h1xsRec
    have h2xsRecP : (env.lookup (.there .here)).value.recordsAlongBottom
        [.record, .fixed p.M] = xs.map proj₂ := by
      rw [← hpsRight]
      exact h2xsRec
    have hpsLeft' : (env'.lookup .here).pshape = [.fixed p.D, .record] := by
      have hctrlLeft := hctrl.lookup .here
      rw [← hctrlLeft.1]
      exact hpsLeft
    have hpsRight' : (env'.lookup (.there .here)).pshape = [.record, .fixed p.M] := by
      have hctrlRight := hctrl.lookup (.there .here)
      rw [← hctrlRight.1]
      exact hpsRight
    have h1ysRecP : (env'.lookup .here).value.recordsAlongBottom
        [.fixed p.D, .record] = ys.map proj₁ := by
      rw [← hpsLeft']
      exact h1ysRec
    have h2ysRecP : (env'.lookup (.there .here)).value.recordsAlongBottom
        [.record, .fixed p.M] = ys.map proj₂ := by
      rw [← hpsRight']
      exact h2ysRec
    have hRawLeftRecs :
        (env.lookup .here).value.toInt64.recordsAlongBottom [.fixed p.D, .record] =
          xs.map (fun z => (proj₁ z).toInt64) := by
      have hrec := PrivNDArray.recordsAlongBottom_toInt64_eq_map_toInt64_of_matMulBound
        (hvalid.metadata .here) hdomLeft
      rw [hpsLeft] at hrec
      rw [h1xsRecP] at hrec
      simpa [List.map_map, Function.comp] using hrec
    have hRawRightRecs :
        (env.lookup (.there .here)).value.toInt64.recordsAlongBottom [.record, .fixed p.M] =
          xs.map (fun z => (proj₂ z).toInt64) := by
      have hrec := PrivNDArray.recordsAlongBottom_toInt64_eq_map_toInt64_of_matMulBound
        (hvalid.metadata (.there .here)) hdomRight
      rw [hpsRight] at hrec
      rw [h2xsRecP] at hrec
      simpa [List.map_map, Function.comp] using hrec
    have hRawLeftRecs' :
        (env'.lookup .here).value.toInt64.recordsAlongBottom [.fixed p.D, .record] =
          ys.map (fun z => (proj₁ z).toInt64) := by
      have hrec := PrivNDArray.recordsAlongBottom_toInt64_eq_map_toInt64_of_matMulBound
        (hvalid'.metadata .here) hdomLeft'
      rw [hpsLeft'] at hrec
      rw [h1ysRecP] at hrec
      simpa [List.map_map, Function.comp] using hrec
    have hRawRightRecs' :
        (env'.lookup (.there .here)).value.toInt64.recordsAlongBottom [.record, .fixed p.M] =
          ys.map (fun z => (proj₂ z).toInt64) := by
      have hrec := PrivNDArray.recordsAlongBottom_toInt64_eq_map_toInt64_of_matMulBound
        (hvalid'.metadata (.there .here)) hdomRight'
      rw [hpsRight'] at hrec
      rw [h2ysRecP] at hrec
      simpa [List.map_map, Function.comp] using hrec
    have hNenv : Nleft = Nright := by
      have hlen1 : ((env.lookup .here).value.toInt64.recordsAlongBottom [.fixed p.D, .record]).length =
          xs.length := by rw [hRawLeftRecs, List.length_map]
      have hlen2 : ((env.lookup (.there .here)).value.toInt64.recordsAlongBottom [.record, .fixed p.M]).length =
          xs.length := by rw [hRawRightRecs, List.length_map]
      rw [RawNDArray.recordsAlongBottom_length _ _ hshapeValidLeft,
          hshapeLeft] at hlen1
      rw [RawNDArray.recordsAlongBottom_length _ _ hshapeValidRight,
          hshapeRight] at hlen2
      simpa using hlen1.trans hlen2.symm
    have hNenv' : Nleft' = Nright' := by
      have hlen1 : ((env'.lookup .here).value.toInt64.recordsAlongBottom [.fixed p.D, .record]).length =
          ys.length := by rw [hRawLeftRecs', List.length_map]
      have hlen2 : ((env'.lookup (.there .here)).value.toInt64.recordsAlongBottom [.record, .fixed p.M]).length =
          ys.length := by rw [hRawRightRecs', List.length_map]
      rw [RawNDArray.recordsAlongBottom_length _ _ hshapeValidLeft',
          hshapeLeft'] at hlen1
      rw [RawNDArray.recordsAlongBottom_length _ _ hshapeValidRight',
          hshapeRight'] at hlen2
      simpa using hlen1.trans hlen2.symm
    classical
    let fx : σ → RawNDArray Int64 := fun z =>
      if z ∈ xs ∨ z ∈ ys then (proj₁ z).toInt64
      else ({ shape := [p.D], data := List.replicate p.D 0 } : RawNDArray Int64)
    let fy : σ → RawNDArray Int64 := fun z =>
      if z ∈ xs ∨ z ∈ ys then (proj₂ z).toInt64
      else ({ shape := [p.M], data := List.replicate p.M 0 } : RawNDArray Int64)
    have hfx_xs : xs.map fx = xs.map (fun z => (proj₁ z).toInt64) := by
      apply List.map_congr_left
      intro z hz
      show (if z ∈ xs ∨ z ∈ ys then (proj₁ z).toInt64
            else ({ shape := [p.D], data := List.replicate p.D 0 } : RawNDArray Int64)) =
        (proj₁ z).toInt64
      rw [if_pos (Or.inl hz)]
    have hfy_xs : xs.map fy = xs.map (fun z => (proj₂ z).toInt64) := by
      apply List.map_congr_left
      intro z hz
      show (if z ∈ xs ∨ z ∈ ys then (proj₂ z).toInt64
            else ({ shape := [p.M], data := List.replicate p.M 0 } : RawNDArray Int64)) =
        (proj₂ z).toInt64
      rw [if_pos (Or.inl hz)]
    have hfx_ys : ys.map fx = ys.map (fun z => (proj₁ z).toInt64) := by
      apply List.map_congr_left
      intro z hz
      show (if z ∈ xs ∨ z ∈ ys then (proj₁ z).toInt64
            else ({ shape := [p.D], data := List.replicate p.D 0 } : RawNDArray Int64)) =
        (proj₁ z).toInt64
      rw [if_pos (Or.inr hz)]
    have hfy_ys : ys.map fy = ys.map (fun z => (proj₂ z).toInt64) := by
      apply List.map_congr_left
      intro z hz
      show (if z ∈ xs ∨ z ∈ ys then (proj₂ z).toInt64
            else ({ shape := [p.M], data := List.replicate p.M 0 } : RawNDArray Int64)) =
        (proj₂ z).toInt64
      rw [if_pos (Or.inr hz)]
    have hLenFx : ∀ z, (fx z).data.length = p.D := by
      intro z
      unfold fx
      by_cases hz : z ∈ xs ∨ z ∈ ys
      · rw [if_pos hz]
        rcases hz with hz | hz
        · have hmem : (proj₁ z).toInt64 ∈
              (env.lookup .here).value.toInt64.recordsAlongBottom [.fixed p.D, .record] := by
            rw [hRawLeftRecs]
            exact List.mem_map.mpr ⟨z, hz, rfl⟩
          have hlen := RawNDArray.recordsAlongBottom_record_data_length
            [.fixed p.D, .record] (env.lookup .here).value.toInt64
            hrawValidLeft hshapeValidLeft (by simp [hasOneRecordAxis])
            (proj₁ z).toInt64 hmem
          simpa [payloadShape, List.natProd] using hlen
        · have hmem : (proj₁ z).toInt64 ∈
              (env'.lookup .here).value.toInt64.recordsAlongBottom [.fixed p.D, .record] := by
            rw [hRawLeftRecs']
            exact List.mem_map.mpr ⟨z, hz, rfl⟩
          have hlen := RawNDArray.recordsAlongBottom_record_data_length
            [.fixed p.D, .record] (env'.lookup .here).value.toInt64
            hrawValidLeft' hshapeValidLeft' (by simp [hasOneRecordAxis])
            (proj₁ z).toInt64 hmem
          simpa [payloadShape, List.natProd] using hlen
      · rw [if_neg hz]
        simp
    have hLenFy : ∀ z, (fy z).data.length = p.M := by
      intro z
      unfold fy
      by_cases hz : z ∈ xs ∨ z ∈ ys
      · rw [if_pos hz]
        rcases hz with hz | hz
        · have hmem : (proj₂ z).toInt64 ∈
              (env.lookup (.there .here)).value.toInt64.recordsAlongBottom [.record, .fixed p.M] := by
            rw [hRawRightRecs]
            exact List.mem_map.mpr ⟨z, hz, rfl⟩
          have hlen := RawNDArray.recordsAlongBottom_record_data_length
            [.record, .fixed p.M] (env.lookup (.there .here)).value.toInt64
            hrawValidRight hshapeValidRight (by simp [hasOneRecordAxis])
            (proj₂ z).toInt64 hmem
          simpa [payloadShape, List.natProd] using hlen
        · have hmem : (proj₂ z).toInt64 ∈
              (env'.lookup (.there .here)).value.toInt64.recordsAlongBottom [.record, .fixed p.M] := by
            rw [hRawRightRecs']
            exact List.mem_map.mpr ⟨z, hz, rfl⟩
          have hlen := RawNDArray.recordsAlongBottom_record_data_length
            [.record, .fixed p.M] (env'.lookup (.there .here)).value.toInt64
            hrawValidRight' hshapeValidRight' (by simp [hasOneRecordAxis])
            (proj₂ z).toInt64 hmem
          simpa [payloadShape, List.natProd] using hlen
      · rw [if_neg hz]
        simp
    have hNormFx : ∀ z, RawNDArray.checkMatMulRecordNorm p.useL2 p.Cx (fx z) := by
      intro z
      unfold fx
      by_cases hz : z ∈ xs ∨ z ∈ ys
      · rw [if_pos hz]
        rcases hz with hz | hz
        · apply PrivNDArray.record_toInt64_checkMatMulRecordNorm
            (hvalid.metadata .here) hdomLeft
          rw [h1xsRec]
          exact List.mem_map.mpr ⟨z, hz, rfl⟩
        · apply PrivNDArray.record_toInt64_checkMatMulRecordNorm
            (hvalid'.metadata .here) hdomLeft'
          rw [h1ysRec]
          exact List.mem_map.mpr ⟨z, hz, rfl⟩
      · rw [if_neg hz]
        exact RawNDArray.checkMatMulRecordNorm_zero_replicate
          p.useL2 [p.D] p.D p.Cx
    have hNormFy : ∀ z, RawNDArray.checkMatMulRecordNorm p.useL2 p.Cy (fy z) := by
      intro z
      unfold fy
      by_cases hz : z ∈ xs ∨ z ∈ ys
      · rw [if_pos hz]
        rcases hz with hz | hz
        · apply PrivNDArray.record_toInt64_checkMatMulRecordNorm
            (hvalid.metadata (.there .here)) hdomRight
          rw [h2xsRec]
          exact List.mem_map.mpr ⟨z, hz, rfl⟩
        · apply PrivNDArray.record_toInt64_checkMatMulRecordNorm
            (hvalid'.metadata (.there .here)) hdomRight'
          rw [h2ysRec]
          exact List.mem_map.mpr ⟨z, hz, rfl⟩
      · rw [if_neg hz]
        exact RawNDArray.checkMatMulRecordNorm_zero_replicate
          p.useL2 [p.M] p.M p.Cy
    have hNleft_le_pN : Nleft ≤ p.N := by
      have hsize := (hvalid.metadata .here).size
      change PrivNDArray.SizeValid (env.lookup .here) at hsize
      unfold PrivNDArray.SizeValid at hsize
      rw [hmaxLeft] at hsize
      have hlen : ((env.lookup .here).value.recordsAlongBottom
          (env.lookup .here).pshape).length = xs.length := by
        rw [h1xsRec, List.length_map]
      have hrawLen : ((env.lookup .here).value.toInt64.recordsAlongBottom
          [.fixed p.D, .record]).length = Nleft := by
        rw [RawNDArray.recordsAlongBottom_length _ _ hshapeValidLeft, hshapeLeft]
        rfl
      have hxs : xs.length = Nleft := by
        rw [hRawLeftRecs, List.length_map] at hrawLen
        exact hrawLen
      rw [h1xsRec] at hsize
      have hleftCap : Nleft ≤ NcapL := by
        simpa [recordsCappedBy, hxs] using hsize
      rw [hNdef]
      exact Nat.le_min.mpr ⟨hleftCap, by
        have hsizeR := (hvalid.metadata (.there .here)).size
        change PrivNDArray.SizeValid (env.lookup (.there .here)) at hsizeR
        unfold PrivNDArray.SizeValid at hsizeR
        rw [hmaxRight] at hsizeR
        have hlenR : ((env.lookup (.there .here)).value.recordsAlongBottom
            (env.lookup (.there .here)).pshape).length = xs.length := by
          rw [h2xsRec, List.length_map]
        have hrightCap : Nright ≤ NcapR := by
          have hrawLenR : ((env.lookup (.there .here)).value.toInt64.recordsAlongBottom
              [.record, .fixed p.M]).length = Nright := by
            rw [RawNDArray.recordsAlongBottom_length _ _ hshapeValidRight, hshapeRight]
            rfl
          rw [hRawRightRecs, List.length_map] at hrawLenR
          have hxsR : xs.length = Nright := hrawLenR
          rw [h2xsRec] at hsizeR
          simpa [recordsCappedBy, hxsR] using hsizeR
        simpa [hNenv] using hrightCap⟩
    have hNleft'_le_pN : Nleft' ≤ p.N := by
      have hctrlLeft := hctrl.lookup .here
      have hctrlRight := hctrl.lookup (.there .here)
      have hmaxLeft' : (env'.lookup .here).maxRecords = some NcapL := by
        rw [← hctrlLeft.2.2.2.2.1]
        exact hmaxLeft
      have hmaxRight' : (env'.lookup (.there .here)).maxRecords = some NcapR := by
        rw [← hctrlRight.2.2.2.2.1]
        exact hmaxRight
      have hsize := (hvalid'.metadata .here).size
      change PrivNDArray.SizeValid (env'.lookup .here) at hsize
      unfold PrivNDArray.SizeValid at hsize
      rw [hmaxLeft'] at hsize
      have hlen : ((env'.lookup .here).value.recordsAlongBottom
          (env'.lookup .here).pshape).length = ys.length := by
        rw [h1ysRec, List.length_map]
      have hrawLen : ((env'.lookup .here).value.toInt64.recordsAlongBottom
          [.fixed p.D, .record]).length = Nleft' := by
        rw [RawNDArray.recordsAlongBottom_length _ _ hshapeValidLeft', hshapeLeft']
        rfl
      have hys : ys.length = Nleft' := by
        rw [hRawLeftRecs', List.length_map] at hrawLen
        exact hrawLen
      rw [h1ysRec] at hsize
      have hleftCap : Nleft' ≤ NcapL := by
        simpa [recordsCappedBy, hys] using hsize
      rw [hNdef]
      exact Nat.le_min.mpr ⟨hleftCap, by
        have hsizeR := (hvalid'.metadata (.there .here)).size
        change PrivNDArray.SizeValid (env'.lookup (.there .here)) at hsizeR
        unfold PrivNDArray.SizeValid at hsizeR
        rw [hmaxRight'] at hsizeR
        have hlenR : ((env'.lookup (.there .here)).value.recordsAlongBottom
            (env'.lookup (.there .here)).pshape).length = ys.length := by
          rw [h2ysRec, List.length_map]
        have hrightCap : Nright' ≤ NcapR := by
          have hrawLenR : ((env'.lookup (.there .here)).value.toInt64.recordsAlongBottom
              [.record, .fixed p.M]).length = Nright' := by
            rw [RawNDArray.recordsAlongBottom_length _ _ hshapeValidRight', hshapeRight']
            rfl
          rw [hRawRightRecs', List.length_map] at hrawLenR
          have hysR : ys.length = Nright' := hrawLenR
          rw [h2ysRec] at hsizeR
          simpa [recordsCappedBy, hysR] using hsizeR
        simpa [hNenv'] using hrightCap⟩
    have hRangeSum :
        ∀ z ∈ (RawNDArray.sumList
          (List.zipWith (RawNDArray.outerProductInt64AsInt p.D p.M)
            ((env.lookup .here).value.toInt64.recordsAlongBottom [.fixed p.D, .record])
            ((env.lookup (.there .here)).value.toInt64.recordsAlongBottom [.record, .fixed p.M])) [p.D, p.M]).data,
          Int64.minValue.toInt ≤ z ∧ z ≤ Int64.maxValue.toInt := by
      intro z hz
      have hcell := RawNDArray.sumList_outerProductInt64AsInt_cell_natAbs_le
        (D := p.D) (N := Nleft) (M := p.M) (Cx := p.Cx) (Cy := p.Cy)
        (left := (env.lookup .here).value.toInt64)
        (right := (env.lookup (.there .here)).value.toInt64)
        hshapeLeft (by simpa [hNenv] using hshapeRight)
        hrawValidLeft hrawValidRight
        (by
          intro rec hrec
          have hmem : rec ∈ xs.map fx := by
            rw [hfx_xs, ← hRawLeftRecs]
            exact hrec
          obtain ⟨z0, hz0, rfl⟩ := List.mem_map.mp hmem
          exact hNormFx z0)
        (by
          intro rec hrec
          have hmem : rec ∈ xs.map fy := by
            rw [hfy_xs, ← hRawRightRecs]
            exact hrec
          obtain ⟨z0, hz0, rfl⟩ := List.mem_map.mp hmem
          exact hNormFy z0)
        z hz
      exact Int64.toInt_range_of_natAbs_le_maxValue
        (Nat.le_trans hcell (Nat.le_trans
          (Nat.mul_le_mul_right (p.Cx * p.Cy) hNleft_le_pN) hRange))
    have hRangeSum' :
        ∀ z ∈ (RawNDArray.sumList
          (List.zipWith (RawNDArray.outerProductInt64AsInt p.D p.M)
            ((env'.lookup .here).value.toInt64.recordsAlongBottom [.fixed p.D, .record])
            ((env'.lookup (.there .here)).value.toInt64.recordsAlongBottom [.record, .fixed p.M])) [p.D, p.M]).data,
          Int64.minValue.toInt ≤ z ∧ z ≤ Int64.maxValue.toInt := by
      intro z hz
      have hcell := RawNDArray.sumList_outerProductInt64AsInt_cell_natAbs_le
        (D := p.D) (N := Nleft') (M := p.M) (Cx := p.Cx) (Cy := p.Cy)
        (left := (env'.lookup .here).value.toInt64)
        (right := (env'.lookup (.there .here)).value.toInt64)
        hshapeLeft' (by simpa [hNenv'] using hshapeRight')
        hrawValidLeft' hrawValidRight'
        (by
          intro rec hrec
          have hmem : rec ∈ ys.map fx := by
            rw [hfx_ys, ← hRawLeftRecs']
            exact hrec
          obtain ⟨z0, hz0, rfl⟩ := List.mem_map.mp hmem
          exact hNormFx z0)
        (by
          intro rec hrec
          have hmem : rec ∈ ys.map fy := by
            rw [hfy_ys, ← hRawRightRecs']
            exact hrec
          obtain ⟨z0, hz0, rfl⟩ := List.mem_map.mp hmem
          exact hNormFy z0)
        z hz
      exact Int64.toInt_range_of_natAbs_le_maxValue
        (Nat.le_trans hcell (Nat.le_trans
          (Nat.mul_le_mul_right (p.Cx * p.Cy) hNleft'_le_pN) hRange))
    have hMatEq :=
      RawNDArray.matMulInt64Lattice_intView_eq_sumList_outerProduct
        hshapeLeft (by simpa [hNenv] using hshapeRight)
        hrawValidLeft hrawValidRight hRangeSum
    have hMatEq' :=
      RawNDArray.matMulInt64Lattice_intView_eq_sumList_outerProduct
        hshapeLeft' (by simpa [hNenv'] using hshapeRight')
        hrawValidLeft' hrawValidRight' hRangeSum'
    have hzip_xs :
        List.zipWith (RawNDArray.outerProductInt64AsInt p.D p.M)
            ((env.lookup .here).value.toInt64.recordsAlongBottom [.fixed p.D, .record])
            ((env.lookup (.there .here)).value.toInt64.recordsAlongBottom [.record, .fixed p.M])
          = xs.map (fun z => RawNDArray.outerProductInt64AsInt p.D p.M (fx z) (fy z)) := by
      rw [hRawLeftRecs, hRawRightRecs, ← hfx_xs, ← hfy_xs]
      exact List.zipWith_map_same _ _ _ _
    have hzip_ys :
        List.zipWith (RawNDArray.outerProductInt64AsInt p.D p.M)
            ((env'.lookup .here).value.toInt64.recordsAlongBottom [.fixed p.D, .record])
            ((env'.lookup (.there .here)).value.toInt64.recordsAlongBottom [.record, .fixed p.M])
          = ys.map (fun z => RawNDArray.outerProductInt64AsInt p.D p.M (fx z) (fy z)) := by
      rw [hRawLeftRecs', hRawRightRecs', ← hfx_ys, ← hfy_ys]
      exact List.zipWith_map_same _ _ _ _
    have hlcsBound : lcsDist xs ys ≤ (env.lookup .here).bound := by
      have hcapKind :
          RecordCap.privNDArray.recordMetricMode (env.lookup .here) = .lcs := rfl
      simpa [Metric.lcs] using
        kind.lcs_bound_of_mode (hkind.trans hcapKind) hsrcBound
    have hmul :
        lcsDist xs ys * (p.Cx * p.Cy) ≤
          (env.lookup .here).bound * (p.Cx * p.Cy) :=
      Nat.mul_le_mul_right _ hlcsBound
    cases hUseL2 : p.useL2 with
    | false =>
        simp only [RawNDArray.checkMatMulRecordNorm, hUseL2,
          Bool.false_eq_true, ↓reduceIte] at hNormFx hNormFy
        simp only [Bool.false_eq_true, ↓reduceIte, AggBound.l1Nat]
        change
          Metric.l1Int64List.dist
            (RawNDArray.matMulInt64Lattice p.D p.M
              (env.lookup .here).value.toInt64
              (env.lookup (.there .here)).value.toInt64).data
            (RawNDArray.matMulInt64Lattice p.D p.M
              (env'.lookup .here).value.toInt64
              (env'.lookup (.there .here)).value.toInt64).data
              ≤ (env.lookup .here).bound * (p.Cx * p.Cy) ∧ True
        refine ⟨?_, trivial⟩
        change Metric.l1IntList.dist
          (List.map Int64.toInt
            (RawNDArray.matMulInt64Lattice p.D p.M
              (env.lookup .here).value.toInt64
              (env.lookup (.there .here)).value.toInt64).data)
          (List.map Int64.toInt
            (RawNDArray.matMulInt64Lattice p.D p.M
              (env'.lookup .here).value.toInt64
              (env'.lookup (.there .here)).value.toInt64).data)
            ≤ (env.lookup .here).bound * (p.Cx * p.Cy)
        rw [hMatEq, hMatEq', hzip_xs, hzip_ys]
        have hsumDist :=
          RawNDArray.sumList_outerProductInt64AsInt_l1_dist_le_lcsDist
            (D := p.D) (M := p.M) (Cx := p.Cx) (Cy := p.Cy)
            fx fy hLenFx hLenFy
            (fun z => by
              simpa [RawNDArray.checkMatMulRecordNorm] using hNormFx z)
            (fun z => by
              simpa [RawNDArray.checkMatMulRecordNorm] using hNormFy z)
            xs ys
        exact Nat.le_trans hsumDist hmul
    | true =>
        simp only [RawNDArray.checkMatMulRecordNorm, hUseL2,
          ↓reduceIte] at hNormFx hNormFy
        simp only [↓reduceIte, AggBound.l2Nat]
        change True ∧
          Metric.l2SqInt64List_dist
            (RawNDArray.matMulInt64Lattice p.D p.M
              (env.lookup .here).value.toInt64
              (env.lookup (.there .here)).value.toInt64).data
            (RawNDArray.matMulInt64Lattice p.D p.M
              (env'.lookup .here).value.toInt64
              (env'.lookup (.there .here)).value.toInt64).data
              ≤ (env.lookup .here).bound * (p.Cx * p.Cy) *
                ((env.lookup .here).bound * (p.Cx * p.Cy))
        refine ⟨trivial, ?_⟩
        unfold Metric.l2SqInt64List_dist
        rw [hMatEq, hMatEq', hzip_xs, hzip_ys]
        have hsumDist :=
          RawNDArray.sumList_outerProductInt64AsInt_l2Sq_dist_le_lcsDist
            (D := p.D) (M := p.M) (Cx := p.Cx) (Cy := p.Cy)
            fx fy hLenFx hLenFy
            (fun z => by
              simpa [RawNDArray.checkMatMulRecordNorm] using hNormFx z)
            (fun z => by
              simpa [RawNDArray.checkMatMulRecordNorm] using hNormFy z)
            xs ys
        exact Nat.le_trans hsumDist (Nat.mul_le_mul hmul hmul)
  align_sound := (fun _hinv _hrun _hrun' _hout hmono =>
    alignNonRecord hmono)

def descaleInt64ToFloat64NDArrayRuleSound :
    RuleSoundness descaleInt64ToFloat64NDArrayImpl where
  counter_sound := counter_sound_same (by
    intro env c
    dsimp [descaleInt64ToFloat64NDArrayImpl]
    repeat
      first
      | rfl
      | split)
  control_sound := control_sound_same_counter (by
    intro env c
    dsimp [descaleInt64ToFloat64NDArrayImpl]
    repeat
      first
      | rfl
      | split) (by
    intro env env' c ctx
    have hctrl_cs := ctx.control
    obtain ⟨hps, hal, hd, hb, hrest⟩ := hctrl_cs.lookup .here
    have h_k : (env.lookup (.there .here) : Int) =
        env'.lookup (.there .here) := hctrl_cs.lookup (.there .here)
    show ResultControlRel _ (descaleInt64ToFloat64NDArrayImpl env c).1
      (descaleInt64ToFloat64NDArrayImpl env' c).1
    dsimp [descaleInt64ToFloat64NDArrayImpl]
    rw [h_k]
    by_cases h0 : (0 : Int) ≤ env'.lookup (.there .here)
    · simp [h0]
      cases hdom : (env.lookup .here).domain with
      | int64 linf l1 l2 =>
          have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
            rw [← hd]; exact hdom
          rw [hdom']
          cases linf with
          | none =>
              simp [ResultControlRel]
          | some linfC =>
              by_cases hlinf : linfC ≤ exactBinary64IntBound
              · simp [descaleNDArrayDomainLinfOk, hlinf]
                by_cases hk : (env'.lookup (.there .here) : Int) ≤ (descaleScaleMax : Int)
                · rw [if_pos (by simpa [descaleScaleMax] using hk),
                      if_pos (by simpa [descaleScaleMax] using hk)]
                  exact ⟨hps, hal, rfl, hb, hrest.1, rfl⟩
                · rw [if_neg (by simpa [descaleScaleMax] using hk),
                      if_neg (by simpa [descaleScaleMax] using hk)]
                  simp [ResultControlRel]
              · simp [descaleNDArrayDomainLinfOk, hlinf, ResultControlRel]
      | float64 finite linf l1 l2 =>
          have hdom' : (env'.lookup .here).domain = .float64 finite linf l1 l2 := by
            rw [← hd]; exact hdom
          rw [hdom']
          simp [ResultControlRel]
      | uint64 linf =>
          have hdom' : (env'.lookup .here).domain = .uint64 linf := by
            rw [← hd]; exact hdom
          rw [hdom']
          simp [ResultControlRel]
    · simp [h0, ResultControlRel]
    )
  metadata_sound := by
    intro env w c c' envVal happly
    dsimp [descaleInt64ToFloat64NDArrayImpl] at happly
    by_cases h0 : (0 : Int) ≤ env.lookup (.there .here)
    · rw [if_pos h0] at happly
      cases hdom : (env.lookup .here).domain with
      | int64 linf l1 l2 =>
          rw [hdom] at happly
          cases hlinf? : linf with
          | none =>
              rw [hlinf?] at happly
              exact absurd happly (by simp)
          | some linfC =>
              rw [hlinf?] at happly
              by_cases hlinf : linfC ≤ exactBinary64IntBound
              · simp [descaleNDArrayDomainLinfOk, hlinf] at happly
                by_cases hk : (env.lookup (.there .here) : Int) ≤ (descaleScaleMax : Int)
                · rw [if_pos (by simpa [descaleScaleMax] using hk)] at happly
                  injection happly with hres _
                  injection hres with hw
                  cases hw
                  have ⟨hvalid, hsh, hone, hdtc⟩ :=
                    (envVal.metadata (ty := .privNDArray) .here).shape
                  have hdomValid : MetadataComponent.DomainValid
                      .privNDArray (env.lookup .here) :=
                    (envVal.metadata .here).domain
                  have hdt : (env.lookup .here).value.dtype = .int64 := by
                    rw [hdtc, hdom]; rfl
                  have hv : (env.lookup .here).value =
                      .int64 (env.lookup .here).value.toInt64 :=
                    RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 hdt
                  rw [hv] at hvalid hsh
                  change ∀ rec ∈
                      (env.lookup .here).value.recordsAlongBottom
                        (env.lookup .here).pshape,
                      NDArrayDomain.checkRawRecord
                        (env.lookup .here).domain rec at hdomValid
                  rw [hv, hdom] at hdomValid
                  refine ⟨?shape, ?domain, ?size, ?prov⟩
                  · refine ⟨?_, ?_, hone, ?_⟩
                    · exact RawNDArray.descaleInt64ToFloat64_valid hvalid
                    · rw [RawNDArrayValue.shape_float64,
                          RawNDArray.descaleInt64ToFloat64_shape]
                      exact hsh
                    · rfl
                  · intro rec hrec
                    exact NDArrayDomain.checkRawRecord_float64_nonfinite
                      (RawNDArrayValue.recordsAlongBottom_dtype _ _ rec hrec)
                  · have hsz : (env.lookup .here).SizeValid :=
                      (envVal.metadata .here).size
                    unfold PrivNDArray.SizeValid at hsz ⊢
                    rw [hv] at hsz
                    exact recordsCappedBy_of_length_eq hsz (by
                      change
                        ((RawNDArrayValue.float64
                          (RawNDArray.descaleInt64ToFloat64
                            (env.lookup .here).value.toInt64
                            (env.lookup (.there .here) : Int).toNat)).recordsAlongBottom
                              (env.lookup .here).pshape).length =
                          ((RawNDArrayValue.int64
                            (env.lookup .here).value.toInt64).recordsAlongBottom
                              (env.lookup .here).pshape).length
                      rw [descaleInt64ToFloat64_liftMap,
                          liftMapInt64ToFloat64_recordsAlongBottom]
                      simp)
                  · simp only [PrivNDArray.ProvenanceValid]
                    intro rec hrec
                    simpa [hlinf?] using hdomValid rec hrec
                · rw [if_neg (by simpa [descaleScaleMax] using hk)] at happly
                  exact absurd happly (by simp)
              · exact absurd happly (by simp [descaleNDArrayDomainLinfOk, hlinf])
      | float64 _ _ _ _ =>
          rw [hdom] at happly
          exact absurd happly (by simp)
      | uint64 _ =>
          rw [hdom] at happly
          exact absurd happly (by simp)
    · rw [if_neg h0] at happly
      exact absurd happly (by simp)
  bound_sound := by
    intro env env' w w' c c' hinv happly₁ happly₂ hctrl_out
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hctrl.lookup .here
    have h_k : (env.lookup (.there .here) : Int) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    dsimp [descaleInt64ToFloat64NDArrayImpl] at happly₁ happly₂
    by_cases h0 : (0 : Int) ≤ env.lookup (.there .here)
    · have h0' : (0 : Int) ≤ env'.lookup (.there .here) := h_k ▸ h0
      rw [if_pos h0] at happly₁
      rw [if_pos h0'] at happly₂
      cases hdom : (env.lookup .here).domain with
      | int64 linf l1 l2 =>
          have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
            rw [← hctrlH.2.2.1]; exact hdom
          rw [hdom] at happly₁
          rw [hdom'] at happly₂
          cases hlinf? : linf with
          | none =>
              rw [hlinf?] at happly₁
              exact absurd happly₁ (by simp)
          | some linfC =>
              rw [hlinf?] at happly₁ happly₂
              by_cases hlinf : linfC ≤ exactBinary64IntBound
              · simp [descaleNDArrayDomainLinfOk, hlinf] at happly₁ happly₂
                by_cases hk : (env.lookup (.there .here) : Int) ≤ (descaleScaleMax : Int)
                · have hk' : (env'.lookup (.there .here) : Int) ≤ (descaleScaleMax : Int) :=
                    h_k ▸ hk
                  rw [if_pos (by simpa [descaleScaleMax] using hk)] at happly₁
                  rw [if_pos (by simpa [descaleScaleMax] using hk')] at happly₂
                  injection happly₁ with hres₁ _
                  injection happly₂ with hres₂ _
                  injection hres₁ with hw₁
                  injection hres₂ with hw₂
                  cases hw₁; cases hw₂
                  obtain ⟨_, hdist⟩ := hinv.bound.boundRel .here
                  refine ⟨PrivNDArray.ControlRel.bound_eq hctrl_out, ?_⟩
                  let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
                  let raw' : RawNDArray Int64 := (env'.lookup .here).value.toInt64
                  have hv : (env.lookup .here).value = .int64 raw :=
                    RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 (by
                      rw [hdtc, hdom]; rfl)
                  have hv' : (env'.lookup .here).value = .int64 raw' :=
                    RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 (by
                      rw [hdtc', hdom']; rfl)
                  have hrecords :
                      (env.lookup .here).records =
                        (raw.recordsAlongBottom (env.lookup .here).pshape).map
                          RawNDArrayValue.int64 := by
                    have hrec :=
                      PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
                        (env.lookup .here) (by rw [hdtc, hdom]; rfl)
                    rw [hrec, hv, RawNDArrayValue.recordsAlongBottom_int64]
                  have hrecords' :
                      (env'.lookup .here).records =
                        (raw'.recordsAlongBottom (env'.lookup .here).pshape).map
                          RawNDArrayValue.int64 := by
                    have hrec :=
                      PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
                        (env'.lookup .here) (by rw [hdtc', hdom']; rfl)
                    rw [hrec, hv', RawNDArrayValue.recordsAlongBottom_int64]
                  show lcsDist _ _ ≤ (env.lookup .here).bound
                  simp only [PrivNDArray.records, PrivNDArrayStorage.records]
                  rw [← hrecords, ← hrecords']
                  exact hdist
                · rw [if_neg (by simpa [descaleScaleMax] using hk)] at happly₁
                  exact absurd happly₁ (by simp)
              · exact absurd happly₁ (by simp [descaleNDArrayDomainLinfOk, hlinf])
      | float64 _ _ _ _ =>
          rw [hdom] at happly₁
          exact absurd happly₁ (by simp)
      | uint64 _ =>
          rw [hdom] at happly₁
          exact absurd happly₁ (by simp)
    · rw [if_neg h0] at happly₁
      exact absurd happly₁ (by simp)
  align_sound := (by
    intro env env' w w' c c' hinv h₁ h₂ _hctrl_out hmono
    have hctrl := hinv.control
    have ⟨_, _, _, hdtc⟩ := (hinv.valid.metadata (ty := .privNDArray) .here).shape
    have ⟨_, _, _, hdtc'⟩ := (hinv.valid'.metadata (ty := .privNDArray) .here).shape
    have hctrlH := hctrl.lookup .here
    have h_k : (env.lookup (.there .here) : Int) =
        env'.lookup (.there .here) := hctrl.lookup (.there .here)
    dsimp [descaleInt64ToFloat64NDArrayImpl] at h₁ h₂
    by_cases h0 : (0 : Int) ≤ env.lookup (.there .here)
    · have h0' : (0 : Int) ≤ env'.lookup (.there .here) := h_k ▸ h0
      rw [if_pos h0] at h₁
      rw [if_pos h0'] at h₂
      cases hdom : (env.lookup .here).domain with
      | int64 linf l1 l2 =>
          have hdom' : (env'.lookup .here).domain = .int64 linf l1 l2 := by
            rw [← hctrlH.2.2.1]; exact hdom
          rw [hdom] at h₁
          rw [hdom'] at h₂
          cases hlinf? : linf with
          | none =>
              rw [hlinf?] at h₁
              exact absurd h₁ (by simp)
          | some linfC =>
              rw [hlinf?] at h₁ h₂
              by_cases hlinf : linfC ≤ exactBinary64IntBound
              · simp [descaleNDArrayDomainLinfOk, hlinf] at h₁ h₂
                by_cases hk : (env.lookup (.there .here) : Int) ≤ (descaleScaleMax : Int)
                · have hk' : (env'.lookup (.there .here) : Int) ≤ (descaleScaleMax : Int) :=
                    h_k ▸ hk
                  rw [if_pos (by simpa [descaleScaleMax] using hk)] at h₁
                  rw [if_pos (by simpa [descaleScaleMax] using hk')] at h₂
                  injection h₁ with hres₁ hc₁
                  injection h₂ with hres₂ hc₂
                  injection hres₁ with hw₁
                  injection hres₂ with hw₂
                  cases hw₁; cases hc₁; cases hw₂; cases hc₂
                  let raw : RawNDArray Int64 := (env.lookup .here).value.toInt64
                  let raw' : RawNDArray Int64 := (env'.lookup .here).value.toInt64
                  have hv : (env.lookup .here).value = .int64 raw :=
                    RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 (by
                      rw [hdtc, hdom]; rfl)
                  have hv' : (env'.lookup .here).value = .int64 raw' :=
                    RawNDArrayValue.eq_int64_toInt64_of_dtype_int64 (by
                      rw [hdtc', hdom']; rfl)
                  refine alignPreserved hinv.sourceAlign .here
                    .privNDArray .privNDArray
                    id
                    rfl rfl ?_hcr ?_hcr'
                    (Nat.le_refl _) rfl
                    (fun xs ys => lcsDist_map_le _ _ _)
                    (fun {σ} (kind : RecordMetricSpec σ) proj Valid _hcoh => by
                      simp [RecordMetricSpec.UserMapCoherentOn])
                    (fun {σ} (kind : RecordMetricSpec σ) _hmeta => by
                      simp [RecordMetricSpec.UserMetadataCoherent])
                    hmono trivial
                  case _hcr =>
                    have hrecords :
                        (env.lookup .here).records =
                          (raw.recordsAlongBottom (env.lookup .here).pshape).map
                            RawNDArrayValue.int64 := by
                      have hrec :=
                        PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
                          (env.lookup .here) (by rw [hdtc, hdom]; rfl)
                      rw [hrec, hv, RawNDArrayValue.recordsAlongBottom_int64]
                    simp only [PrivNDArray.records, PrivNDArrayStorage.records]
                    rw [List.map_id, ← hrecords]
                  case _hcr' =>
                    have hrecords' :
                        (env'.lookup .here).records =
                          (raw'.recordsAlongBottom (env'.lookup .here).pshape).map
                            RawNDArrayValue.int64 := by
                      have hrec :=
                        PrivNDArray.records_eq_value_recordsAlongBottom_of_dtype_int64
                          (env'.lookup .here) (by rw [hdtc', hdom']; rfl)
                      rw [hrec, hv', RawNDArrayValue.recordsAlongBottom_int64]
                    simp only [PrivNDArray.records, PrivNDArrayStorage.records]
                    rw [List.map_id, ← hrecords']
                · rw [if_neg (by simpa [descaleScaleMax] using hk)] at h₁
                  exact absurd h₁ (by simp)
              · exact absurd h₁ (by simp [descaleNDArrayDomainLinfOk, hlinf])
      | float64 _ _ _ _ =>
          rw [hdom] at h₁
          exact absurd h₁ (by simp)
      | uint64 _ =>
          rw [hdom] at h₁
          exact absurd h₁ (by simp)
    · rw [if_neg h0] at h₁
      exact absurd h₁ (by simp))

end PrivJail
