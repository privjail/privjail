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

import PrivJail.Raw.Numpy.Basic
import PrivJail.Raw.Numpy.Proofs.Model
import PrivJail.Raw.Numpy.Proofs.Primitive
import PrivJail.Raw.Numpy.Proofs.Derived
import PrivJail.Numeric
import PrivJail.Metric.List
import PrivJail.Extractor.Attributes
import PrivJail.Int64
import Mathlib.Data.List.GetD
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Push

/-!
  Raw NDArray proofs layer: theorem-heavy material that doesn't fit
  next to its primitive. Proofs may import Basic / Primitive /
  Derived. This file should not grow ordinary `@[python_prim*]`
  entries; executable raw numpy boundaries belong in `Primitive.lean`
  or a small derived composition in `Derived.lean`.

  This file contains:
  - `flatten_block_extract` (List-level helper) and the
    `splitAxis0_*` bridges that consume it
    (`splitAxis0_mapRows_eq`, `mapAxis0Binary_splitAxis0`,
    `mapAxis0BinaryRank3_splitAxis0`,
    `splitAxis0_broadcastMulRank3`,
    `splitAxis0_concatAxis1Float`)
  - The `sumColumnsInt64_*` heavy theorems
    (`_valid`, `_intView_data_eq`, `_cell_natAbs_le`)
  - L2 norm sensitivity machinery (Cauchy-Schwarz, L2 EditPath,
    aggregate sensitivity proofs)
  - Native ⇔ math-view equivalence proofs
  - Validity preservation theorems beyond short shape companions
-/

namespace PrivJail

/-! ### Primitive and derived validity contracts

The primitive layer keeps only short shape, data-length, and simp companions.
Validity preservation and derived correspondence proofs live here so the
executable boundary module has no theorem-heavy dependency surface.
-/

theorem RawNDArray.zipWithByLeft_valid (proj : Float → Float → Float)
    (a b : RawNDArray Float) :
    (RawNDArray.zipWithByLeft proj a b).Valid := by
  show (List.ofFn _).length = a.shape.natProd
  rw [List.length_ofFn]

theorem RawNDArray.subScaledInt64Public_valid
    {x : RawNDArray Int64} {k : Nat} {estimate : List ℤ}
    (hvalid : x.Valid) (hlen : estimate.length = x.data.length) :
    (RawNDArray.subScaledInt64Public x k estimate).Valid := by
  show (RawNDArray.subScaledInt64Public x k estimate).data.length =
    (RawNDArray.subScaledInt64Public x k estimate).shape.natProd
  rw [RawNDArray.subScaledInt64Public_data_length hlen,
    RawNDArray.subScaledInt64Public_shape, hvalid]

theorem RawNDArray.histogramDDInt64_valid
    (x : RawNDArray Int64) (edges : List (List Int)) :
    (RawNDArray.histogramDDInt64 x edges).Valid := by
  unfold RawNDArray.histogramDDInt64 RawNDArray.histogramDDInt64Model
    RawNDArray.Valid catHistInt64 catHist
  simp

theorem RawNDArray.castInt64ToFloat64_valid {x : RawNDArray Int64}
    (h : x.Valid) : (RawNDArray.castInt64ToFloat64 x).Valid := by
  show (x.data.map _).length = x.shape.natProd
  rw [List.length_map]
  exact h

theorem RawNDArray.clipFloat_valid {lo hi : Float} {x : RawNDArray Float}
    (h : x.Valid) : (RawNDArray.clipFloat lo hi x).Valid :=
  RawNDArray.map_valid h

theorem RawNDArray.mulConstFloat_valid {a : Float} {x : RawNDArray Float}
    (h : x.Valid) : (RawNDArray.mulConstFloat a x).Valid :=
  RawNDArray.map_valid h

theorem RawNDArray.mulScalarFloatToInt64_valid
    {x : RawNDArray Float} {scale : Float} (h : x.Valid) :
    (RawNDArray.mulScalarFloatToInt64 x scale).Valid :=
  RawNDArray.map_valid h

theorem RawNDArray.addConstFloat_valid {a : Float} {x : RawNDArray Float}
    (h : x.Valid) : (RawNDArray.addConstFloat a x).Valid :=
  RawNDArray.map_valid h

theorem RawNDArray.floorFloat_valid {x : RawNDArray Float}
    (h : x.Valid) : (RawNDArray.floorFloat x).Valid :=
  RawNDArray.map_valid h

theorem RawNDArray.clipInt64Cells_valid {lo hi : Int64} {x : RawNDArray Int64}
    (h : x.Valid) : (RawNDArray.clipInt64Cells lo hi x).Valid :=
  RawNDArray.map_valid h

theorem RawNDArray.subFloat_valid (a b : RawNDArray Float) :
    (RawNDArray.subFloat a b).Valid :=
  RawNDArray.zipWithByLeft_valid _ a b

theorem RawNDArray.mulFloat_valid (a b : RawNDArray Float) :
    (RawNDArray.mulFloat a b).Valid :=
  RawNDArray.zipWithByLeft_valid _ a b

theorem RawNDArray.castInt64ToUInt64_valid {x : RawNDArray Int64}
    (h : x.Valid) : (RawNDArray.castInt64ToUInt64 x).Valid := by
  show (x.data.map _).length = x.shape.natProd
  rw [List.length_map]
  exact h

theorem RawNDArray.clipUInt64Upper_valid {x : RawNDArray UInt64} {upper : ℕ}
    (h : x.Valid) : (RawNDArray.clipUInt64Upper x upper).Valid := by
  rw [RawNDArray.clipUInt64Upper]
  split
  · show (x.data.map _).length = x.shape.natProd
    rw [List.length_map]
    exact h
  · exact h

theorem RawNDArray.descaleInt64ToFloat64_valid {x : RawNDArray Int64} {k : Nat}
    (h : x.Valid) : (RawNDArray.descaleInt64ToFloat64 x k).Valid := by
  rw [RawNDArray.descaleInt64ToFloat64]
  show ((RawNDArray.castInt64ToFloat64 x).data.map _).length =
    (RawNDArray.castInt64ToFloat64 x).shape.natProd
  rw [List.length_map]
  exact RawNDArray.castInt64ToFloat64_valid h

theorem RawNDArray.clipUInt64Upper_eq_map (x : RawNDArray UInt64) (upper : ℕ) :
    RawNDArray.clipUInt64Upper x upper =
      x.map (fun c => if c.toNat ≤ upper then c else UInt64.ofNat upper) := by
  rw [RawNDArray.clipUInt64Upper]
  split
  · rfl
  · rename_i hupper
    have hcell : ∀ c : UInt64, c.toNat ≤ upper := by
      intro c
      exact Nat.le_trans (Nat.le_of_lt c.toNat_lt_size) (Nat.le_of_not_gt hupper)
    cases x
    simp [RawNDArray.map, hcell]

theorem RawNDArray.clipUInt64_eq_map (x : RawNDArray UInt64) (K : ℕ) :
    RawNDArray.clipUInt64 x K =
      x.map (fun c => if c.toNat ≤ K - 1 then c else UInt64.ofNat (K - 1)) := by
  rw [RawNDArray.clipUInt64, RawNDArray.clipUInt64Upper_eq_map]
  by_cases hK : K = 0 <;> simp [hK]

theorem RawNDArray.clipUInt64_valid {x : RawNDArray UInt64} {K : ℕ}
    (h : x.Valid) : (RawNDArray.clipUInt64 x K).Valid := by
  rw [RawNDArray.clipUInt64]
  exact RawNDArray.clipUInt64Upper_valid h

/-! ### Structural contracts for shape-changing primitive boundaries -/

theorem RawNDArray.matMulInt64Lattice_valid
    (D M : Nat) (left right : RawNDArray Int64) :
    (RawNDArray.matMulInt64Lattice D M left right).Valid := by
  unfold RawNDArray.Valid
  rw [RawNDArray.matMulInt64Lattice_data_length D M left right,
    RawNDArray.matMulInt64Lattice_shape D M left right]
  show D * M = D * (M * 1)
  ring

theorem RawNDArray.mapAxis0BinaryRank3_valid {α β γ : Type _} (D M : Nat)
    (f : RawNDArray α → RawNDArray β → RawNDArray γ)
    (a : RawNDArray α) (b : RawNDArray β)
    (hlen : ∀ ra rb, (f ra rb).data.length = D * M) :
    (RawNDArray.mapAxis0BinaryRank3 D M f a b).Valid := by
  show ((List.zipWith f a.splitAxis0 b.splitAxis0).flatMap
        (·.data)).length =
    (List.zipWith f a.splitAxis0 b.splitAxis0).length * (D * (M * 1))
  rw [List.flatMap_def, List.length_flatten]
  have hsum : (List.map List.length
      ((List.zipWith f a.splitAxis0 b.splitAxis0).map (·.data))).sum
      = (List.zipWith f a.splitAxis0 b.splitAxis0).length * (D * M) := by
    rw [List.map_map]
    have hmap_const : List.map (List.length ∘ fun x => x.data)
        (List.zipWith f a.splitAxis0 b.splitAxis0) =
        List.replicate (List.zipWith f a.splitAxis0 b.splitAxis0).length
          (D * M) := by
      apply List.ext_getElem
      · simp [List.length_replicate]
      · intro k hk₁ _hk₂
        rw [List.getElem_map, List.getElem_replicate, List.getElem_zipWith]
        show (f _ _).data.length = D * M
        exact hlen _ _
    rw [hmap_const]
    have sum_repl : ∀ k, (List.replicate k (D * M)).sum = k * (D * M) := by
      intro k
      induction k with
      | zero => simp
      | succ n ih => rw [List.replicate_succ, List.sum_cons, ih]; ring
    exact sum_repl _
  rw [hsum]
  ring

theorem RawNDArray.broadcastMulRank3_shape {B D M : Nat}
    {a b : RawNDArray Float}
    (hash : a.shape = [B, D, 1]) (hbsh : b.shape = [B, 1, M]) :
    (RawNDArray.broadcastMulRank3 a b).shape = [B, D, M] := by
  unfold broadcastMulRank3
  rw [show (a.shape[1]?).getD 0 = D from by rw [hash]; rfl,
      show (b.shape[2]?).getD 0 = M from by rw [hbsh]; rfl]
  rw [RawNDArray.mapAxis0BinaryRank3_shape]
  have hcountA : a.splitAxis0.length = B := by
    unfold splitAxis0; rw [hash]; simp [List.length_ofFn]
  have hcountB : b.splitAxis0.length = B := by
    unfold splitAxis0; rw [hbsh]; simp [List.length_ofFn]
  rw [List.length_zipWith, hcountA, hcountB]
  simp

theorem RawNDArray.broadcastMulRank3_valid (a b : RawNDArray Float) :
    (RawNDArray.broadcastMulRank3 a b).Valid := by
  unfold broadcastMulRank3
  exact RawNDArray.mapAxis0BinaryRank3_valid _ _ _ _ _
    (fun ra rb => RawNDArray.singleRowBroadcastOuterAt_data_length _ _ ra rb)

theorem RawNDArray.mapAxis0Binary_valid {α β γ : Type _} (M : Nat)
    (f : RawNDArray α → RawNDArray β → RawNDArray γ)
    (a : RawNDArray α) (b : RawNDArray β)
    (hlen : ∀ ra rb, (f ra rb).data.length = M) :
    (RawNDArray.mapAxis0Binary M f a b).Valid := by
  show ((List.zipWith f a.splitAxis0 b.splitAxis0).flatMap (·.data)).length =
    (List.zipWith f a.splitAxis0 b.splitAxis0).length * (M * 1)
  rw [List.flatMap_def, List.length_flatten]
  have hsum : (List.map List.length
      ((List.zipWith f a.splitAxis0 b.splitAxis0).map (·.data))).sum
      = (List.zipWith f a.splitAxis0 b.splitAxis0).length * M := by
    rw [List.map_map]
    have hmap_const : List.map (List.length ∘ fun x => x.data)
        (List.zipWith f a.splitAxis0 b.splitAxis0) =
        List.replicate (List.zipWith f a.splitAxis0 b.splitAxis0).length M := by
      apply List.ext_getElem
      · simp [List.length_replicate]
      · intro k hk₁ _hk₂
        rw [List.getElem_map, List.getElem_replicate, List.getElem_zipWith]
        show (f _ _).data.length = M
        exact hlen _ _
    rw [hmap_const]
    have sum_repl : ∀ k, (List.replicate k M).sum = k * M := by
      intro k
      induction k with
      | zero => simp
      | succ n ih => rw [List.replicate_succ, List.sum_cons, ih]; ring
    exact sum_repl _
  rw [hsum]
  ring

theorem RawNDArray.mapAxis0Binary_shape_of_same_head {α β γ : Type _} (M : Nat)
    (f : RawNDArray α → RawNDArray β → RawNDArray γ)
    {a : RawNDArray α} {b : RawNDArray β} {N restA restB}
    (hash : a.shape = N :: restA) (hbsh : b.shape = N :: restB) :
    (RawNDArray.mapAxis0Binary M f a b).shape = [N, M] := by
  rw [RawNDArray.mapAxis0Binary_shape]
  have hcountA : a.splitAxis0.length = N := by
    unfold splitAxis0; rw [hash]; simp [List.length_ofFn]
  have hcountB : b.splitAxis0.length = N := by
    unfold splitAxis0; rw [hbsh]; simp [List.length_ofFn]
  rw [List.length_zipWith, hcountA, hcountB]
  simp

theorem RawNDArray.concatAxis1Float_shape {B D1 D2 : Nat}
    {a b : RawNDArray Float}
    (hash : a.shape = [B, D1]) (hbsh : b.shape = [B, D2]) :
    (RawNDArray.concatAxis1Float a b).shape = [B, D1 + D2] := by
  unfold concatAxis1Float
  rw [show (a.shape[1]?).getD 0 = D1 from by rw [hash]; rfl,
      show (b.shape[1]?).getD 0 = D2 from by rw [hbsh]; rfl]
  exact RawNDArray.mapAxis0Binary_shape_of_same_head (D1 + D2) _ hash hbsh

theorem RawNDArray.concatAxis1Float_valid (a b : RawNDArray Float) :
    (RawNDArray.concatAxis1Float a b).Valid := by
  unfold concatAxis1Float
  exact RawNDArray.mapAxis0Binary_valid _ _ _ _
    (fun ra rb => RawNDArray.singleRowConcatAt_data_length _ _ ra rb)

theorem RawNDArray.subByRowsKeepdimsFloat_shape {B D : Nat}
    {a rows : RawNDArray Float}
    (hash : a.shape = [B, D]) (hrowsh : rows.shape = [B, 1]) :
    (RawNDArray.subByRowsKeepdimsFloat a rows).shape = [B, D] := by
  unfold RawNDArray.subByRowsKeepdimsFloat
  rw [show (a.shape[1]?).getD 0 = D from by rw [hash]; rfl]
  exact RawNDArray.mapAxis0Binary_shape_of_same_head D _ hash hrowsh

theorem RawNDArray.subByRowsKeepdimsFloat_valid
    (a rows : RawNDArray Float) :
    (RawNDArray.subByRowsKeepdimsFloat a rows).Valid := by
  unfold RawNDArray.subByRowsKeepdimsFloat
  exact RawNDArray.mapAxis0Binary_valid _ _ _ _
    (fun ra rb => RawNDArray.singleRowSubKeepdimFloat_data_length _ ra rb)

theorem RawNDArray.divByRowsKeepdimsFloat_shape {B D : Nat}
    {a rows : RawNDArray Float}
    (hash : a.shape = [B, D]) (hrowsh : rows.shape = [B, 1]) :
    (RawNDArray.divByRowsKeepdimsFloat a rows).shape = [B, D] := by
  unfold RawNDArray.divByRowsKeepdimsFloat
  rw [show (a.shape[1]?).getD 0 = D from by rw [hash]; rfl]
  exact RawNDArray.mapAxis0Binary_shape_of_same_head D _ hash hrowsh

theorem RawNDArray.divByRowsKeepdimsFloat_valid
    (a rows : RawNDArray Float) :
    (RawNDArray.divByRowsKeepdimsFloat a rows).Valid := by
  unfold RawNDArray.divByRowsKeepdimsFloat
  exact RawNDArray.mapAxis0Binary_valid _ _ _ _
    (fun ra rb => RawNDArray.singleRowDivKeepdimFloat_data_length _ ra rb)

theorem RawNDArray.clipUInt64Upper_cell_bound (x : RawNDArray UInt64)
    (upper : Nat) {c : UInt64}
    (hc : c ∈ (RawNDArray.clipUInt64Upper x upper).data) :
    c.toNat ≤ upper := by
  rw [RawNDArray.clipUInt64Upper_eq_map] at hc
  change c ∈ x.data.map (fun orig =>
    if orig.toNat ≤ upper then orig else UInt64.ofNat upper) at hc
  obtain ⟨orig, _, h_eq⟩ := List.mem_map.mp hc
  by_cases h : orig.toNat ≤ upper
  · simp [h] at h_eq
    rw [← h_eq]; exact h
  · simp [h] at h_eq
    rw [← h_eq]
    exact Nat.mod_le _ _

/-- For each cell `c` in `clipUInt64 x K`, `c.toNat ≤ K - 1`. -/
theorem RawNDArray.clipUInt64_cell_bound (x : RawNDArray UInt64) (K : Nat)
    {c : UInt64} (hc : c ∈ (RawNDArray.clipUInt64 x K).data) :
    c.toNat ≤ K - 1 := by
  rw [RawNDArray.clipUInt64] at hc
  by_cases hK : K = 0
  · rw [hK]
    have hc' : c ∈ (RawNDArray.clipUInt64Upper x 0).data := by
      simpa [hK] using hc
    exact RawNDArray.clipUInt64Upper_cell_bound x 0 hc'
  · simpa [hK] using
      RawNDArray.clipUInt64Upper_cell_bound x (K - 1) (by
        simpa [hK] using hc)

theorem RawNDArray.gatherRow_length (table : RawNDArray Float) (D : Nat)
    (idx : UInt64)
    (h_bound : (idx.toNat + 1) * D ≤ table.data.length) :
    (RawNDArray.gatherRow table D idx).length = D := by
  show (List.take D (List.drop (idx.toNat * D) table.data)).length = D
  rw [List.length_take, List.length_drop]
  have : table.data.length - idx.toNat * D ≥ D := by
    have h := h_bound
    have : idx.toNat * D + D ≤ table.data.length := by
      rw [show (idx.toNat + 1) * D = idx.toNat * D + D by ring] at h
      exact h
    omega
  omega

/-! ### `flatten_block_extract` and `splitAxis0_mapRows_eq`

List-level block-extract foundation + the `mapRows` round-trip
bridge that consumes it. Used downstream by
`mapAxis0Binary_splitAxis0`, `splitAxis0_concatAxis1Float`, and the
explicit DataFrame-to-NDArray interop proof module. -/

/-- Extracting the i-th block from a flatMap of equal-length blocks. -/
theorem flatten_block_extract
    (blocks : List (List α)) (blockSize : Nat)
    (hlen : ∀ b ∈ blocks, b.length = blockSize)
    (i : Nat) (hi : i < blocks.length) :
    List.take blockSize (List.drop (i * blockSize) (List.flatten blocks)) = blocks.get ⟨i, hi⟩ := by
  induction blocks generalizing i with
  | nil => exact absurd hi (Nat.not_lt_zero i)
  | cons hd tl ih =>
      have hhd : hd.length = blockSize := hlen hd (List.mem_cons_self ..)
      have htl : ∀ b ∈ tl, b.length = blockSize := fun b hb => hlen b (List.mem_cons_of_mem _ hb)
      simp only [List.flatten_cons]
      cases i with
      | zero =>
          simp only [Nat.zero_mul, List.drop_zero]
          simp [hhd]
      | succ j =>
          simp only [List.get_cons_succ]
          have hmul : (j + 1) * blockSize = blockSize + j * blockSize := by
            rw [Nat.succ_mul, Nat.add_comm]
          rw [hmul]
          have hdropHd : List.drop (blockSize + j * blockSize) hd = [] :=
            List.drop_eq_nil_of_le (by rw [hhd]; exact Nat.le_add_right ..)
          rw [List.drop_append, hdropHd, List.nil_append]
          have hsub : blockSize + j * blockSize - hd.length = j * blockSize := by
            rw [hhd]; exact Nat.add_sub_cancel_left ..
          rw [hsub]
          have hj : j < tl.length := Nat.lt_of_succ_lt_succ hi
          exact ih htl j hj

theorem flatten_ofFn_block_extract
    {α : Type} {n blockSize : Nat}
    (rows : Fin n → RawNDArray α)
    (hlen : ∀ i : Fin n, (rows i).data.length = blockSize)
    (i : Nat) (hi : i < n) :
    List.take blockSize
        (List.drop (i * blockSize)
          ((List.ofFn rows).flatMap (fun x => x.data))) =
      (rows ⟨i, hi⟩).data := by
  have hblocks : ∀ b ∈ (List.ofFn rows).map (fun x => x.data),
      b.length = blockSize := by
    intro b hb
    rw [List.mem_map] at hb
    obtain ⟨row, hrow, rfl⟩ := hb
    rw [List.mem_iff_getElem] at hrow
    obtain ⟨j, hj, hrow_eq⟩ := hrow
    have hjn : j < n := by
      simpa [List.length_ofFn] using hj
    subst hrow_eq
    rw [List.getElem_ofFn] at *
    exact hlen ⟨j, hjn⟩
  have hflat :
      (List.ofFn rows).flatMap (fun x => x.data) =
        ((List.ofFn rows).map (fun x => x.data)).flatten := by
    simp [List.flatMap]
  rw [hflat]
  have hext := flatten_block_extract
    ((List.ofFn rows).map (fun x => x.data)) blockSize hblocks i
    (by simpa [List.length_map, List.length_ofFn] using hi)
  rw [hext]
  rw [List.get_eq_getElem, List.getElem_map, List.getElem_ofFn]

theorem flatMap_ofFn_data_length
    {α : Type} {n blockSize : Nat}
    (rows : Fin n → RawNDArray α)
    (hlen : ∀ i : Fin n, (rows i).data.length = blockSize) :
    ((List.ofFn rows).flatMap (fun x => x.data)).length = n * blockSize := by
  rw [List.length_flatMap]
  rw [show (List.ofFn rows).map (fun x => x.data.length) =
      List.ofFn (fun i => (rows i).data.length) from List.map_ofFn ..]
  simp only [hlen]
  induction n with
  | zero => simp [List.ofFn_zero]
  | succ m ih =>
      have ih' : (List.ofFn fun _ : Fin m => blockSize).sum = m * blockSize := by
        let rows' : Fin m → RawNDArray α := fun i => rows i.castSucc
        have hlen' : ∀ i : Fin m, (rows' i).data.length = blockSize := by
          intro i
          exact hlen i.castSucc
        simpa only [hlen'] using ih rows' hlen'
      simp only [List.ofFn_succ, List.sum_cons, ih']
      rw [Nat.succ_mul, Nat.add_comm]

theorem take_drop_block_length
    {α : Type} {xs : List α} {n blockSize i : Nat}
    (hxs : xs.length = n * blockSize) (hi : i < n) :
    (List.take blockSize (List.drop (i * blockSize) xs)).length = blockSize := by
  rw [List.length_take, List.length_drop, hxs]
  apply Nat.min_eq_left
  apply Nat.le_sub_of_add_le
  have h := Nat.mul_le_mul_right blockSize (Nat.succ_le_of_lt hi)
  rw [Nat.succ_mul] at h
  simpa [Nat.add_comm] using h

/-- mapRows via flatMap round-trips correctly: `splitAxis0 (mapRows f x) = (splitAxis0 x).map f`
    when `f` preserves data length.

    The proof requires showing that `take/drop` on the `flatMap` of equal-length blocks
    extracts the i-th transformed block. This is a standard but tedious list arithmetic
    lemma (take/drop distributes over concatenation of fixed-size blocks). -/
theorem RawNDArray.splitAxis0_mapRows_eq {α : Type}
    (f : RawNDArray α → RawNDArray α)
    (x : RawNDArray α)
    (hvalid : x.Valid)
    (hfshape : ∀ r, (f r).shape = r.shape)
    (hflen : ∀ shape data, (f ⟨shape, data⟩).data.length = data.length) :
    (x.mapRows f).splitAxis0 = x.splitAxis0.map f := by
  cases x with | mk shape data =>
  simp only [mapRows, splitAxis0]
  cases shape with
  | nil => rfl
  | cons n innerShape =>
      simp only [List.map_ofFn]
      congr 1; funext i
      let is := innerShape.natProd
      let mapped := List.ofFn (fun j : Fin n => f ⟨innerShape,
        List.take is (List.drop (j.val * is) data)⟩)
      have hfm : mapped.flatMap (·.data) = (mapped.map (·.data)).flatten := by
        simp [List.flatMap]
      have hdata' : data.length = n * is := hvalid
      have hdropLen : ∀ (j : Fin n), is ≤ (data.drop (j.val * is)).length := by
        intro j; rw [List.length_drop, hdata']
        have : j.val + 1 ≤ n := j.isLt
        have : (j.val + 1) * is ≤ n * is := Nat.mul_le_mul_right is this
        have : j.val * is + is ≤ n * is := by rwa [Nat.add_mul, Nat.one_mul] at this
        exact Nat.le_sub_of_add_le (Nat.add_comm .. ▸ this)
      have hblockLen : ∀ b ∈ mapped.map (·.data), b.length = is := by
        intro b hb
        obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hb
        obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hr
        rw [hflen, List.length_take, Nat.min_eq_left (hdropLen j)]
      conv_lhs => rw [hfm]
      have hml : mapped.length = n := List.length_ofFn ..
      have hi : i.val < (mapped.map (·.data)).length := by
        rw [List.length_map, hml]; exact i.isLt
      have hext := flatten_block_extract (mapped.map (·.data)) is hblockLen i.val hi
      show ⟨innerShape, List.take is (List.drop (i.val * is) (mapped.map (·.data)).flatten)⟩ =
           f ⟨innerShape, List.take is (List.drop (i.val * is) data)⟩
      rw [hext]
      rw [List.get_eq_getElem, List.getElem_map, List.getElem_ofFn]
      have hfs : (f ⟨innerShape, List.take is (List.drop (i.val * is) data)⟩).shape = innerShape := by
        rw [hfshape]
      exact match f ⟨innerShape, List.take is (List.drop (i.val * is) data)⟩, hfs with
      | ⟨_, d⟩, rfl => rfl

/-! ### L1 sensitivity: `l1Norm_l1Clip_le`

`‖l1Clip C x‖₁ ≤ C` — the defining bound on the L1 clip output. -/

private theorem sum_div_le (l : List ℕ) (N : ℕ) (hN : 0 < N) :
    (l.map (· / N)).sum ≤ l.sum / N := by
  rw [Nat.le_div_iff_mul_le hN]
  induction l with
  | nil => simp
  | cons hd tl ih =>
      simp only [List.map_cons, List.sum_cons]
      rw [Nat.add_mul]
      exact Nat.add_le_add (Nat.div_mul_le_self _ _) ih

private theorem sum_map_mul_right (l : List ℕ) (c : ℕ) :
    (l.map (· * c)).sum = l.sum * c := by
  induction l with
  | nil => simp
  | cons hd tl ih =>
      simp only [List.map_cons, List.sum_cons]
      rw [Nat.add_mul, ih]

private theorem RawNDArray.l1Norm_scaleToRadius_le
    (C : Nat) (x : RawNDArray Int) (hN : 0 < x.l1Norm) :
    RawNDArray.l1Norm
      ⟨x.shape, x.data.map
        (fun v => Int.tdiv (v * (C : Int)) (x.l1Norm : Int))⟩ ≤ C := by
  rw [l1Norm_eq_sum_map_natAbs]
  show ((x.data.map
    (fun v => Int.tdiv (v * (C : Int)) (x.l1Norm : Int))).map Int.natAbs).sum ≤ C
  rw [List.map_map]
  have hbody : ∀ v : Int,
      (Int.natAbs ∘ fun v => Int.tdiv (v * (C : Int)) (x.l1Norm : Int)) v
        = (v.natAbs * C) / x.l1Norm := by
    intro v
    show (Int.tdiv (v * (C : Int)) (x.l1Norm : Int)).natAbs = _
    rw [Int.natAbs_tdiv, Int.natAbs_mul, Int.natAbs_natCast, Int.natAbs_natCast]
    rfl
  have hMap : (x.data.map
        (Int.natAbs ∘ fun v => Int.tdiv (v * (C : Int)) (x.l1Norm : Int)))
        = x.data.map (fun v => (v.natAbs * C) / x.l1Norm) := by
    apply List.map_congr_left
    intros v _
    exact hbody v
  rw [hMap]
  have hSplit : (x.data.map fun v => (v.natAbs * C) / x.l1Norm)
      = (x.data.map (fun v => v.natAbs * C)).map (· / x.l1Norm) := by
    rw [List.map_map]
    rfl
  rw [hSplit]
  have hMulRight : (x.data.map (fun v => v.natAbs * C)).sum
      = (x.data.map Int.natAbs).sum * C := by
    have : x.data.map (fun v => v.natAbs * C)
        = (x.data.map Int.natAbs).map (· * C) := by
      rw [List.map_map]
      rfl
    rw [this, sum_map_mul_right]
  calc ((x.data.map fun v => v.natAbs * C).map (· / x.l1Norm)).sum
      ≤ (x.data.map fun v => v.natAbs * C).sum / x.l1Norm := sum_div_le _ _ hN
    _ = (x.data.map Int.natAbs).sum * C / x.l1Norm := by rw [hMulRight]
    _ = x.l1Norm * C / x.l1Norm := by rw [← l1Norm_eq_sum_map_natAbs]
    _ = C := Nat.mul_div_cancel_left _ hN

theorem RawNDArray.l1Norm_l1Clip_le (C : Nat) (x : RawNDArray Int) :
    (x.l1Clip C).l1Norm ≤ C := by
  unfold l1Clip
  split_ifs with h
  · exact h
  · push Not at h
    have hN : 0 < x.l1Norm := Nat.lt_of_le_of_lt (Nat.zero_le _) h
    exact RawNDArray.l1Norm_scaleToRadius_le C x hN

/-! ### L2 sensitivity: `l2NormSq_l2Clip_le`

`‖l2Clip C x‖₂² ≤ C²` — the defining squared bound on the L2 clip
output. The proof routes through the ceiling integer square root
`ceilSqrt` and avoids real arithmetic. -/

private theorem sum_map_le_sum_map {α : Type} (l : List α) (f g : α → ℕ)
    (h : ∀ a ∈ l, f a ≤ g a) : (l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => simp
  | cons hd tl ih =>
      simp only [List.map_cons, List.sum_cons]
      exact Nat.add_le_add (h hd (List.mem_cons_self ..))
        (ih (fun a ha => h a (List.mem_cons_of_mem _ ha)))

private theorem div_sq_le_sq_div (a n : Nat) (hn : 0 < n) :
    (a / n) * (a / n) ≤ (a * a) / (n * n) := by
  rw [Nat.le_div_iff_mul_le (Nat.mul_pos hn hn)]
  calc (a / n) * (a / n) * (n * n)
      = ((a / n) * n) * ((a / n) * n) := by ring
    _ ≤ a * a :=
        Nat.mul_le_mul (Nat.div_mul_le_self a n) (Nat.div_mul_le_self a n)

private theorem int_floor_sub_tdiv_natAbs_le_one
    (a : Int) {b : Int} (hb : 0 < b) :
    (a / b - Int.tdiv a b).natAbs ≤ 1 := by
  rw [Int.ediv_eq_tdiv]
  by_cases h : 0 ≤ a ∨ b ∣ a
  · simp [h]
  · simp [h, Int.sign_eq_one_of_pos hb]

private def listIntL2Sq (xs : List Int) : Nat :=
  (xs.map fun z => z.natAbs * z.natAbs).sum

private def listIntAbsSum (xs : List Int) : Nat :=
  (xs.map Int.natAbs).sum

private theorem nat_le_of_sq_le_sq {a n : Nat} (h : a * a ≤ n * n) : a ≤ n := by
  by_contra hlt
  push Not at hlt
  exact absurd h (Nat.not_le.mpr (Nat.mul_self_lt_mul_self hlt))

private theorem listIntAbsSum_le_ceilSqrt_length_mul_of_l2Sq_le
    (xs : List Int) {R : Nat}
    (hL2 : listIntL2Sq xs ≤ R * R) :
    listIntAbsSum xs ≤ ceilSqrt xs.length * R := by
  apply nat_le_of_sq_le_sq
  have hCauchy :=
    ListIntSqL2.sq_sum_le_length_mul_sum_sq_nat (xs.map Int.natAbs)
  have hCauchy' :
      listIntAbsSum xs * listIntAbsSum xs ≤ xs.length * listIntL2Sq xs := by
    simpa [listIntAbsSum, listIntL2Sq, List.map_map, pow_two] using hCauchy
  calc
    listIntAbsSum xs * listIntAbsSum xs
        ≤ xs.length * listIntL2Sq xs := hCauchy'
    _ ≤ xs.length * (R * R) := Nat.mul_le_mul_left xs.length hL2
    _ ≤ (ceilSqrt xs.length * R) * (ceilSqrt xs.length * R) := by
      have hLen : xs.length ≤ ceilSqrt xs.length * ceilSqrt xs.length :=
        ceilSqrt_spec xs.length
      nlinarith

private theorem listIntL2Sq_zip_add_unit_le (xs es : List Int)
    (hLen : es.length = xs.length)
    (hErr : ∀ e ∈ es, e.natAbs ≤ 1) :
    listIntL2Sq (List.zipWith (fun a e => a + e) xs es) ≤
      listIntL2Sq xs + 2 * listIntAbsSum xs + xs.length := by
  induction xs generalizing es with
  | nil =>
      cases es <;> simp [listIntL2Sq, listIntAbsSum] at hLen ⊢
  | cons a xs ih =>
      cases es with
      | nil => simp at hLen
      | cons e es =>
          simp only [List.length_cons, Nat.succ.injEq] at hLen
          have he : e.natAbs ≤ 1 := hErr e (by simp)
          have htail : ∀ x ∈ es, x.natAbs ≤ 1 := by
            intro x hx
            exact hErr x (List.mem_cons_of_mem _ hx)
          have ih' := ih es hLen htail
          simp [listIntL2Sq, listIntAbsSum] at ih'
          simp [listIntL2Sq, listIntAbsSum]
          have hcellAbs : (a + e).natAbs ≤ a.natAbs + 1 := by
            exact (Int.natAbs_add_le a e).trans (Nat.add_le_add_left he _)
          have hcellSq : (a + e).natAbs * (a + e).natAbs ≤
              (a.natAbs + 1) * (a.natAbs + 1) :=
            Nat.mul_self_le_mul_self hcellAbs
          have hcellBound : (a + e).natAbs * (a + e).natAbs ≤
              a.natAbs * a.natAbs + 2 * a.natAbs + 1 := by
            nlinarith
          calc
            (a + e).natAbs * (a + e).natAbs +
                (List.zipWith (fun x y => (x + y).natAbs * (x + y).natAbs) xs es).sum
                ≤ (a.natAbs * a.natAbs + 2 * a.natAbs + 1) +
                    ((List.map (fun z => z.natAbs * z.natAbs) xs).sum +
                      2 * (List.map Int.natAbs xs).sum + xs.length) := by
                  exact Nat.add_le_add hcellBound ih'
            _ = a.natAbs * a.natAbs + (List.map (fun z => z.natAbs * z.natAbs) xs).sum +
                  2 * (a.natAbs + (List.map Int.natAbs xs).sum) + (xs.length + 1) := by
                  ring

private theorem listIntAbsSum_floor_div_le_tdiv_slack
    (xs : List Int) {R denom : Nat} (hden : 0 < denom) :
    listIntAbsSum (xs.map (fun v => (v * (R : Int)) / (denom : Int))) ≤
      listIntAbsSum (xs.map (fun v => Int.tdiv (v * (R : Int)) (denom : Int))) +
        xs.length := by
  induction xs with
  | nil => simp [listIntAbsSum]
  | cons a xs ih =>
      simp [listIntAbsSum] at ih ⊢
      let f : Int := (a * (R : Int)) / (denom : Int)
      let t : Int := Int.tdiv (a * (R : Int)) (denom : Int)
      have hdiff : (f - t).natAbs ≤ 1 := by
        exact int_floor_sub_tdiv_natAbs_le_one (a * (R : Int))
          (by exact_mod_cast hden)
      have hfAbs : f.natAbs ≤ t.natAbs + 1 := by
        have hf : f = t + (f - t) := by omega
        rw [hf]
        exact (Int.natAbs_add_le t (f - t)).trans
          (Nat.add_le_add_left hdiff _)
      have htAbs : t.natAbs = (a * (R : Int)).natAbs / denom := by
        dsimp [t]
        rw [Int.natAbs_tdiv, Int.natAbs_natCast]
        rfl
      calc
        f.natAbs +
            (List.map (fun z => ((z * ↑R) / ↑denom).natAbs) xs).sum
            ≤ (t.natAbs + 1) +
                ((List.map
                  (fun z => (Int.tdiv (z * ↑R) ↑denom).natAbs) xs).sum +
                    xs.length) := by
              exact Nat.add_le_add hfAbs ih
        _ = t.natAbs +
              (List.map (fun z => (Int.tdiv (z * ↑R) ↑denom).natAbs) xs).sum +
              (xs.length + 1) := by
              omega
        _ = (a * (R : Int)).natAbs / denom +
              (List.map (fun z => (Int.tdiv (z * ↑R) ↑denom).natAbs) xs).sum +
              (xs.length + 1) := by
              rw [htAbs]

private theorem listIntAbsSum_floor_div_le_radius
    (xs : List Int) {R C denom : Nat}
    (hden : 0 < denom)
    (htrunc :
      listIntAbsSum (xs.map (fun v => Int.tdiv (v * (R : Int)) (denom : Int))) ≤ R)
    (hRS : R + xs.length ≤ C) :
    listIntAbsSum (xs.map (fun v => (v * (R : Int)) / (denom : Int))) ≤ C := by
  let truncList := xs.map (fun v => Int.tdiv (v * (R : Int)) (denom : Int))
  have hfloor :=
    listIntAbsSum_floor_div_le_tdiv_slack (xs := xs) (R := R)
      (denom := denom) hden
  calc
    listIntAbsSum (xs.map (fun v => (v * (R : Int)) / (denom : Int)))
        ≤ listIntAbsSum truncList + xs.length := by
          simpa [truncList] using hfloor
    _ ≤ R + xs.length := Nat.add_le_add_right htrunc _
    _ ≤ C := hRS

private theorem listIntL2Sq_floor_div_le_tdiv_slack
    (xs : List Int) {R denom : Nat} (hden : 0 < denom) :
    listIntL2Sq (xs.map (fun v => (v * (R : Int)) / (denom : Int))) ≤
      listIntL2Sq (xs.map (fun v => Int.tdiv (v * (R : Int)) (denom : Int))) +
        2 * listIntAbsSum (xs.map (fun v => Int.tdiv (v * (R : Int)) (denom : Int))) +
        xs.length := by
  induction xs with
  | nil => simp [listIntL2Sq, listIntAbsSum]
  | cons a xs ih =>
      simp [listIntL2Sq, listIntAbsSum] at ih ⊢
      let f : Int := (a * (R : Int)) / (denom : Int)
      let t : Int := Int.tdiv (a * (R : Int)) (denom : Int)
      have hdiff : (f - t).natAbs ≤ 1 := by
        exact int_floor_sub_tdiv_natAbs_le_one (a * (R : Int))
          (by exact_mod_cast hden)
      have hfAbs : f.natAbs ≤ t.natAbs + 1 := by
        have hf : f = t + (f - t) := by omega
        rw [hf]
        exact (Int.natAbs_add_le t (f - t)).trans (Nat.add_le_add_left hdiff _)
      have hfSq : f.natAbs * f.natAbs ≤ (t.natAbs + 1) * (t.natAbs + 1) :=
        Nat.mul_self_le_mul_self hfAbs
      have hfBound : f.natAbs * f.natAbs ≤
          t.natAbs * t.natAbs + 2 * t.natAbs + 1 := by
        nlinarith
      have htAbs : t.natAbs = (a * (R : Int)).natAbs / denom := by
        dsimp [t]
        rw [Int.natAbs_tdiv, Int.natAbs_natCast]
        rfl
      calc
        f.natAbs * f.natAbs +
            (List.map
              (fun z => ((z * ↑R) / ↑denom).natAbs * ((z * ↑R) / ↑denom).natAbs)
              xs).sum
            ≤ (t.natAbs * t.natAbs + 2 * t.natAbs + 1) +
                ((List.map
                  (fun z => (Int.tdiv (z * ↑R) ↑denom).natAbs *
                    (Int.tdiv (z * ↑R) ↑denom).natAbs) xs).sum +
                    2 *
                      (List.map (fun z => (Int.tdiv (z * ↑R) ↑denom).natAbs) xs).sum +
                    xs.length) := by
              exact Nat.add_le_add hfBound ih
        _ = t.natAbs * t.natAbs +
              (List.map
                (fun z => (Int.tdiv (z * ↑R) ↑denom).natAbs *
                  (Int.tdiv (z * ↑R) ↑denom).natAbs) xs).sum +
              2 *
                (t.natAbs +
                  (List.map (fun z => (Int.tdiv (z * ↑R) ↑denom).natAbs) xs).sum) +
              (xs.length + 1) := by
              ring
        _ = (a * (R : Int)).natAbs / denom * ((a * (R : Int)).natAbs / denom) +
              (List.map
                (fun z => (Int.tdiv (z * ↑R) ↑denom).natAbs *
                  (Int.tdiv (z * ↑R) ↑denom).natAbs) xs).sum +
              2 *
                ((a * (R : Int)).natAbs / denom +
                  (List.map (fun z => (Int.tdiv (z * ↑R) ↑denom).natAbs) xs).sum) +
              (xs.length + 1) := by
              rw [htAbs]

private theorem listIntL2Sq_floor_div_le_radius
    (xs : List Int) {R C denom : Nat}
    (hden : 0 < denom)
    (htrunc :
      listIntL2Sq (xs.map (fun v => Int.tdiv (v * (R : Int)) (denom : Int))) ≤ R * R)
    (hRS : R + ceilSqrt xs.length ≤ C) :
    listIntL2Sq (xs.map (fun v => (v * (R : Int)) / (denom : Int))) ≤ C * C := by
  let truncList := xs.map (fun v => Int.tdiv (v * (R : Int)) (denom : Int))
  have hfloor :=
    listIntL2Sq_floor_div_le_tdiv_slack (xs := xs) (R := R) (denom := denom) hden
  have hAbs :
      listIntAbsSum truncList ≤ ceilSqrt xs.length * R := by
    have hAbs' :=
      listIntAbsSum_le_ceilSqrt_length_mul_of_l2Sq_le truncList htrunc
    simpa [truncList] using hAbs'
  have hLen : xs.length ≤ ceilSqrt xs.length * ceilSqrt xs.length :=
    ceilSqrt_spec xs.length
  calc
    listIntL2Sq (xs.map (fun v => (v * (R : Int)) / (denom : Int)))
        ≤ listIntL2Sq truncList + 2 * listIntAbsSum truncList + xs.length := by
          simpa [truncList] using hfloor
    _ ≤ R * R + 2 * (ceilSqrt xs.length * R) +
          ceilSqrt xs.length * ceilSqrt xs.length := by
          nlinarith
    _ = (R + ceilSqrt xs.length) * (R + ceilSqrt xs.length) := by
          ring
    _ ≤ C * C := Nat.mul_self_le_mul_self hRS

theorem RawNDArray.l2NormSq_l2Clip_le (C : Nat) (x : RawNDArray Int) :
    (x.l2Clip C).l2NormSq ≤ C * C := by
  unfold l2Clip
  split_ifs with h
  · exact h
  · push Not at h
    have hNSq : 0 < x.l2NormSq := Nat.lt_of_le_of_lt (Nat.zero_le _) h
    set n := ceilSqrt x.l2NormSq with hn_def
    have hn : 0 < n := ceilSqrt_pos hNSq
    have hnn : x.l2NormSq ≤ n * n := ceilSqrt_spec _
    show RawNDArray.l2NormSq
        ⟨x.shape, x.data.map (fun v => Int.tdiv (v * (C : Int)) ((n : Nat) : Int))⟩ ≤ C * C
    rw [l2NormSq_eq_sum]
    show ((x.data.map (fun v => Int.tdiv (v * (C : Int)) ((n : Nat) : Int))).map
      (fun v => v.natAbs * v.natAbs)).sum ≤ C * C
    rw [List.map_map]
    have hMap : (x.data.map
          ((fun v => v.natAbs * v.natAbs) ∘
            fun v => Int.tdiv (v * (C : Int)) ((n : Nat) : Int)))
        = x.data.map (fun v => ((v.natAbs * C) / n) * ((v.natAbs * C) / n)) := by
      apply List.map_congr_left
      intro v _
      show (Int.tdiv (v * (C : Int)) ((n : Nat) : Int)).natAbs *
           (Int.tdiv (v * (C : Int)) ((n : Nat) : Int)).natAbs = _
      rw [Int.natAbs_tdiv, Int.natAbs_mul, Int.natAbs_natCast, Int.natAbs_natCast]
      rfl
    rw [hMap]
    have hnum : (x.data.map (fun v => (v.natAbs * C) * (v.natAbs * C)))
        = (x.data.map (fun v => v.natAbs * v.natAbs)).map (· * (C * C)) := by
      rw [List.map_map]
      apply List.map_congr_left
      intro v _
      show (v.natAbs * C) * (v.natAbs * C) = (v.natAbs * v.natAbs) * (C * C)
      ring
    calc (x.data.map (fun v => ((v.natAbs * C) / n) * ((v.natAbs * C) / n))).sum
        ≤ (x.data.map (fun v =>
            ((v.natAbs * C) * (v.natAbs * C)) / (n * n))).sum :=
          sum_map_le_sum_map _ _ _ (fun v _ => div_sq_le_sq_div _ n hn)
      _ = ((x.data.map (fun v => (v.natAbs * C) * (v.natAbs * C))).map
            (· / (n * n))).sum := by rw [List.map_map]; rfl
      _ ≤ (x.data.map (fun v => (v.natAbs * C) * (v.natAbs * C))).sum / (n * n) :=
          sum_div_le _ _ (Nat.mul_pos hn hn)
      _ = (x.data.map (fun v => v.natAbs * v.natAbs)).sum * (C * C) / (n * n) := by
          rw [hnum, sum_map_mul_right]
      _ = x.l2NormSq * (C * C) / (n * n) := by rw [← l2NormSq_eq_sum]
      _ ≤ (n * n) * (C * C) / (n * n) :=
          Nat.div_le_div_right (Nat.mul_le_mul_right _ hnn)
      _ = C * C := Nat.mul_div_cancel_left _ (Nat.mul_pos hn hn)

/-! ### Axis-0 splitting bridges

Per-row slices of constructed outputs equal the row-applied
functions, for the family of constructions that build `[N, M]`-shaped
NDArrays via `(_.flatMap (·.data))`. All consume
`flatten_block_extract` above. -/

/-- Helper: `splitAxis0` of a concrete rank-2 RawNDArray reduces to
    a `List.ofFn` over the rows. -/
theorem RawNDArray.splitAxis0_rank2 {α : Type} (n m : ℕ) (data : List α) :
    (⟨[n, m], data⟩ : RawNDArray α).splitAxis0 =
      List.ofFn (n := n) (fun i : Fin n =>
        (⟨[m], (data.drop (i.val * m)).take m⟩ : RawNDArray α)) := by
  unfold RawNDArray.splitAxis0
  simp only [List.natProd, Nat.mul_one]

theorem RawNDArray.splitAxis0_rank3 {α : Type} (n d m : ℕ) (data : List α) :
    (⟨[n, d, m], data⟩ : RawNDArray α).splitAxis0 =
      List.ofFn (n := n) (fun i : Fin n =>
        (⟨[d, m], (data.drop (i.val * (d * m))).take (d * m)⟩
          : RawNDArray α)) := by
  unfold RawNDArray.splitAxis0
  simp only [List.natProd, Nat.mul_one]

/-- Leading-axis-preserving reshape commutes with `splitAxis0`. For the
    restricted form `[B, ..suffix_old..] → [B, ..suffix_new..]` with
    `suffix_old.natProd = suffix_new.natProd`, each output axis-0 slice
    is the same buffer slice as the corresponding input slice with a
    relabeled shape. -/
theorem RawNDArray.reshape_splitAxis0 {α : Type}
    {B : Nat} {suffix_old suffix_new : List Nat} {a : RawNDArray α}
    (hsh : a.shape = B :: suffix_old)
    (heq : suffix_old.natProd = suffix_new.natProd) :
    (RawNDArray.reshape a (B :: suffix_new)).splitAxis0 =
      a.splitAxis0.map (fun r => (⟨suffix_new, r.data⟩ : RawNDArray α)) := by
  show (⟨B :: suffix_new, a.data⟩ : RawNDArray α).splitAxis0 = _
  unfold RawNDArray.splitAxis0
  rw [hsh]
  show List.ofFn (n := B) (fun i =>
        (⟨suffix_new,
            (a.data.drop (i.val * suffix_new.natProd)).take suffix_new.natProd⟩
          : RawNDArray α))
    = (List.ofFn (n := B) (fun i =>
        (⟨suffix_old,
            (a.data.drop (i.val * suffix_old.natProd)).take suffix_old.natProd⟩
          : RawNDArray α))).map (fun r => ⟨suffix_new, r.data⟩)
  apply List.ext_getElem
  · simp [List.length_ofFn]
  · intro i hi₁ _
    rw [List.length_ofFn] at hi₁
    rw [List.getElem_ofFn, List.getElem_map, List.getElem_ofFn]
    show (⟨suffix_new,
            (a.data.drop (i * suffix_new.natProd)).take suffix_new.natProd⟩
          : RawNDArray α)
      = ⟨suffix_new,
          (a.data.drop (i * suffix_old.natProd)).take suffix_old.natProd⟩
    rw [heq]

/-- Valid for reshape: needs the new shape to preserve total size. -/
theorem RawNDArray.reshape_valid_of_eq_natProd {α : Type}
    {a : RawNDArray α} {newShape : List Nat}
    (hvalid : a.Valid) (heq : newShape.natProd = a.shape.natProd) :
    (RawNDArray.reshape a newShape).Valid := by
  show a.data.length = newShape.natProd
  rw [heq]; exact hvalid

theorem RawNDArrayValue.reshape_valid
    {newShape : List Nat} {v : RawNDArrayValue}
    (hv : v.Valid) (heq : newShape.natProd = v.shape.natProd) :
    (v.reshape newShape).Valid := by
  cases v with
  | float64 raw => exact RawNDArray.reshape_valid_of_eq_natProd hv heq
  | int64 raw => exact RawNDArray.reshape_valid_of_eq_natProd hv heq
  | uint64 raw => exact RawNDArray.reshape_valid_of_eq_natProd hv heq


theorem RawNDArray.mapAxis0Binary_splitAxis0 {α β γ : Type _} (M : ℕ)
    (f : RawNDArray α → RawNDArray β → RawNDArray γ)
    (a : RawNDArray α) (b : RawNDArray β)
    (hlen : ∀ ra rb, (f ra rb).data.length = M)
    (hfsh : ∀ ra rb, (f ra rb).shape = [M]) :
    (RawNDArray.mapAxis0Binary M f a b).splitAxis0 =
      List.zipWith f a.splitAxis0 b.splitAxis0 := by
  unfold mapAxis0Binary
  show (⟨[(List.zipWith f a.splitAxis0 b.splitAxis0).length, M],
        (List.zipWith f a.splitAxis0 b.splitAxis0).flatMap (·.data)⟩
        : RawNDArray γ).splitAxis0 = _
  have hblocks : ∀ blk ∈
      (List.zipWith f a.splitAxis0 b.splitAxis0).map (·.data),
      blk.length = M := by
    intro blk hblk
    rw [List.mem_map] at hblk
    obtain ⟨r, hr, rfl⟩ := hblk
    rw [List.mem_iff_getElem] at hr
    obtain ⟨k, hk, rfl⟩ := hr
    rw [List.getElem_zipWith]
    exact hlen _ _
  have hshape : ∀ r ∈ List.zipWith f a.splitAxis0 b.splitAxis0,
      r.shape = [M] := by
    intro r hr
    rw [List.mem_iff_getElem] at hr
    obtain ⟨i, hi, rfl⟩ := hr
    rw [List.getElem_zipWith]
    exact hfsh _ _
  rw [List.flatMap_def, RawNDArray.splitAxis0_rank2]
  apply List.ext_getElem
  · simp [List.length_ofFn]
  · intro i hi₁ hi₂
    rw [List.length_ofFn] at hi₁
    have hi_blocks : i <
        ((List.zipWith f a.splitAxis0 b.splitAxis0).map (·.data)).length := by
      simpa [List.length_map] using hi₁
    have hext := flatten_block_extract
      ((List.zipWith f a.splitAxis0 b.splitAxis0).map (·.data))
      M hblocks i hi_blocks
    rw [List.getElem_ofFn]
    show (⟨[M],
        ((((List.zipWith f a.splitAxis0 b.splitAxis0).map (·.data)).flatten).drop
            (i * M)).take M⟩ : RawNDArray γ)
        = (List.zipWith f a.splitAxis0 b.splitAxis0)[i]
    rw [hext]
    rw [List.get_eq_getElem, List.getElem_map]
    have hshape_i :
        (List.zipWith f a.splitAxis0 b.splitAxis0)[i].shape = [M] :=
      hshape (List.zipWith f a.splitAxis0 b.splitAxis0)[i]
        (List.getElem_mem _)
    cases hrec : (List.zipWith f a.splitAxis0 b.splitAxis0)[i] with
    | mk sh d =>
        rw [hrec] at hshape_i
        cases hshape_i
        rfl

theorem RawNDArray.mapAxis0_splitAxis0 {α : Type} (M : ℕ)
    (f : RawNDArray α → RawNDArray α) {x : RawNDArray α} {N rest}
    (hsh : x.shape = N :: rest)
    (hlen : ∀ r, (f r).data.length = M)
    (hfsh : ∀ r, (f r).shape = [M]) :
    (x.mapAxis0 M f).splitAxis0 = x.splitAxis0.map f := by
  have hblocks : ∀ b ∈ (x.splitAxis0.map f).map (·.data), b.length = M := by
    intro b hb
    rw [List.mem_map] at hb
    obtain ⟨r, hr, rfl⟩ := hb
    obtain ⟨r₀, _, rfl⟩ := List.mem_map.mp hr
    exact hlen r₀
  have hcount : x.splitAxis0.length = N := by
    unfold splitAxis0
    rw [hsh]
    simp [List.length_ofFn]
  unfold mapAxis0
  rw [hsh]
  show (⟨[N, M], (x.splitAxis0.map f).flatMap (·.data)⟩
        : RawNDArray α).splitAxis0 = _
  rw [List.flatMap_def]
  rw [RawNDArray.splitAxis0_rank2]
  apply List.ext_getElem
  · simp [List.length_ofFn, hcount]
  · intro i hi₁ hi₂
    rw [List.length_ofFn] at hi₁
    rw [List.length_map] at hi₂
    have hi_blocks : i < ((x.splitAxis0.map f).map (·.data)).length := by
      simp only [List.length_map]
      rw [hcount]
      exact hi₁
    have hext := flatten_block_extract ((x.splitAxis0.map f).map (·.data))
                    M hblocks i hi_blocks
    rw [List.getElem_ofFn, List.getElem_map]
    show (⟨[M],
        ((((x.splitAxis0.map f).map (·.data)).flatten).drop (i * M)).take M⟩
          : RawNDArray α) = f x.splitAxis0[i]
    rw [hext]
    rw [List.get_eq_getElem, List.getElem_map, List.getElem_map]
    have := hfsh x.splitAxis0[i]
    cases hfr : f x.splitAxis0[i] with
    | mk sh d =>
        rw [hfr] at this
        cases this
        rfl

theorem RawNDArray.mapAxis0_valid {α : Type} (M : ℕ)
    (f : RawNDArray α → RawNDArray α) {x : RawNDArray α} {N rest}
    (hsh : x.shape = N :: rest)
    (hlen : ∀ r, (f r).data.length = M) :
    (x.mapAxis0 M f).Valid := by
  have hcount : x.splitAxis0.length = N := by
    unfold splitAxis0
    rw [hsh]
    simp [List.length_ofFn]
  show (x.mapAxis0 M f).data.length = (x.mapAxis0 M f).shape.natProd
  unfold mapAxis0
  rw [hsh]
  show ((x.splitAxis0.map f).flatMap (·.data)).length
    = ([N, M] : List ℕ).natProd
  rw [List.length_flatMap]
  have hmapped : ((x.splitAxis0.map f).map (fun r => r.data.length)).sum
      = ((x.splitAxis0.map f).map (fun _ => M)).sum := by
    congr 1
    apply List.map_congr_left
    intro r hr
    obtain ⟨r₀, _, rfl⟩ := List.mem_map.mp hr
    exact hlen r₀
  have hsum : ∀ (l : List (RawNDArray α)), (l.map (fun _ => M)).sum = l.length * M := by
    intro l
    induction l with
    | nil => simp
    | cons a t ih =>
        simp only [List.map_cons, List.sum_cons, List.length_cons, ih,
          Nat.succ_mul]
        omega
  rw [show (List.map (fun x => x.data.length) (x.splitAxis0.map f)).sum
        = ((x.splitAxis0.map f).map (fun r => r.data.length)).sum from rfl,
      hmapped, hsum]
  simp [List.natProd, List.length_map, hcount]

theorem RawNDArray.mapAxis0BinaryRank3_splitAxis0 {α β γ : Type _}
    (D M : ℕ)
    (f : RawNDArray α → RawNDArray β → RawNDArray γ)
    (a : RawNDArray α) (b : RawNDArray β)
    (hlen : ∀ ra rb, (f ra rb).data.length = D * M)
    (hfsh : ∀ ra rb, (f ra rb).shape = [D, M]) :
    (RawNDArray.mapAxis0BinaryRank3 D M f a b).splitAxis0 =
      List.zipWith f a.splitAxis0 b.splitAxis0 := by
  unfold mapAxis0BinaryRank3
  show (⟨[(List.zipWith f a.splitAxis0 b.splitAxis0).length, D, M],
        (List.zipWith f a.splitAxis0 b.splitAxis0).flatMap (·.data)⟩
        : RawNDArray γ).splitAxis0 = _
  have hblocks : ∀ blk ∈
      (List.zipWith f a.splitAxis0 b.splitAxis0).map (·.data),
      blk.length = D * M := by
    intro blk hblk
    rw [List.mem_map] at hblk
    obtain ⟨r, hr, rfl⟩ := hblk
    rw [List.mem_iff_getElem] at hr
    obtain ⟨k, hk, rfl⟩ := hr
    rw [List.getElem_zipWith]
    exact hlen _ _
  have hshape : ∀ r ∈ List.zipWith f a.splitAxis0 b.splitAxis0,
      r.shape = [D, M] := by
    intro r hr
    rw [List.mem_iff_getElem] at hr
    obtain ⟨i, hi, rfl⟩ := hr
    rw [List.getElem_zipWith]
    exact hfsh _ _
  rw [List.flatMap_def, RawNDArray.splitAxis0_rank3]
  apply List.ext_getElem
  · simp [List.length_ofFn]
  · intro i hi₁ hi₂
    rw [List.length_ofFn] at hi₁
    have hi_blocks : i <
        ((List.zipWith f a.splitAxis0 b.splitAxis0).map (·.data)).length := by
      simpa [List.length_map] using hi₁
    have hext := flatten_block_extract
      ((List.zipWith f a.splitAxis0 b.splitAxis0).map (·.data))
      (D * M) hblocks i hi_blocks
    rw [List.getElem_ofFn]
    show (⟨[D, M],
        ((((List.zipWith f a.splitAxis0 b.splitAxis0).map (·.data)).flatten).drop
            (i * (D * M))).take (D * M)⟩ : RawNDArray γ)
        = (List.zipWith f a.splitAxis0 b.splitAxis0)[i]
    rw [hext]
    rw [List.get_eq_getElem, List.getElem_map]
    have hshape_i :
        (List.zipWith f a.splitAxis0 b.splitAxis0)[i].shape = [D, M] :=
      hshape (List.zipWith f a.splitAxis0 b.splitAxis0)[i]
        (List.getElem_mem _)
    cases hrec : (List.zipWith f a.splitAxis0 b.splitAxis0)[i] with
    | mk sh d =>
        rw [hrec] at hshape_i
        cases hshape_i
        rfl

theorem RawNDArray.splitAxis0_broadcastMulRank3 {B D M : ℕ}
    {a b : RawNDArray Float}
    (hash : a.shape = [B, D, 1]) (hbsh : b.shape = [B, 1, M]) :
    (RawNDArray.broadcastMulRank3 a b).splitAxis0 =
      List.zipWith (RawNDArray.singleRowBroadcastOuterAt D M)
        a.splitAxis0 b.splitAxis0 := by
  unfold broadcastMulRank3
  rw [show (a.shape[1]?).getD 0 = D from by rw [hash]; rfl,
      show (b.shape[2]?).getD 0 = M from by rw [hbsh]; rfl]
  exact RawNDArray.mapAxis0BinaryRank3_splitAxis0 D M _ _ _
    (fun ra rb => RawNDArray.singleRowBroadcastOuterAt_data_length D M
      ra rb)
    (fun ra rb => RawNDArray.singleRowBroadcastOuterAt_shape D M ra rb)

theorem RawNDArray.splitAxis0_concatAxis1Float {B D1 D2 : ℕ}
    {a b : RawNDArray Float}
    (hash : a.shape = [B, D1]) (hbsh : b.shape = [B, D2]) :
    (RawNDArray.concatAxis1Float a b).splitAxis0 =
      List.zipWith (RawNDArray.singleRowConcatAt D1 D2)
        a.splitAxis0 b.splitAxis0 := by
  unfold concatAxis1Float
  rw [show (a.shape[1]?).getD 0 = D1 from by rw [hash]; rfl,
      show (b.shape[1]?).getD 0 = D2 from by rw [hbsh]; rfl]
  exact RawNDArray.mapAxis0Binary_splitAxis0 (D1 + D2) _ _ _
    (fun ra rb => RawNDArray.singleRowConcatAt_data_length D1 D2 ra rb)
    (fun ra rb => RawNDArray.singleRowConcatAt_shape D1 D2 ra rb)


/-! ### zipWith equivalence under aligned-source

Under same-shape + Valid (the aligned-source case), the total
by-left binary kernels (`zipWithByLeft`, `subFloat`, `mulFloat`)
agree with the buffer-level `zipWith`. The privjail layer's
`recordsAlongBottom_zipWith` bridge can then be applied inside
bound_sound / align_sound. -/

theorem RawNDArray.zipWithByLeft_eq_zipWith {proj : Float → Float → Float}
    {a b : RawNDArray Float}
    (ha : a.Valid) (hb : b.Valid) (hsh : a.shape = b.shape) :
    RawNDArray.zipWithByLeft proj a b = a.zipWith proj b := by
  unfold zipWithByLeft zipWith
  congr 1
  apply List.ext_getElem
  · simp [List.length_ofFn, List.length_zipWith, ha, hb, ← hsh]
  · intro i hi _
    rw [List.length_ofFn] at hi
    have hia : i < a.data.length := by rw [ha]; exact hi
    have hib : i < b.data.length := by rw [hb, ← hsh]; exact hi
    simp only [List.getElem_ofFn, List.getElem_zipWith,
      List.getElem?_eq_getElem hia, List.getElem?_eq_getElem hib,
      Option.getD_some]

theorem RawNDArray.subFloat_eq_zipWith {a b : RawNDArray Float}
    (ha : a.Valid) (hb : b.Valid) (hsh : a.shape = b.shape) :
    a.subFloat b = a.zipWith (· - ·) b :=
  RawNDArray.zipWithByLeft_eq_zipWith ha hb hsh

theorem RawNDArray.mulFloat_eq_zipWith {a b : RawNDArray Float}
    (ha : a.Valid) (hb : b.Valid) (hsh : a.shape = b.shape) :
    a.mulFloat b = a.zipWith (· * ·) b :=
  RawNDArray.zipWithByLeft_eq_zipWith ha hb hsh

/-! ### Small structural bridges: map / reshape / swapAxes / splitAxis0 -/

/-- splitAxis0 commutes with map: splitting then mapping = mapping then splitting. -/
theorem RawNDArray.splitAxis0_map {α β : Type} {f : α → β} {x : RawNDArray α} :
    (x.map f).splitAxis0 = x.splitAxis0.map (RawNDArray.map f) := by
  simp only [map, splitAxis0]
  cases x.shape with
  | nil => rfl
  | cons n rest =>
      simp only [List.map_ofFn]; congr 1; funext i
      show (⟨rest, (x.data.map f).drop _ |>.take _⟩ : RawNDArray β)
         = ⟨rest, (x.data.drop _ |>.take _).map f⟩
      congr 1; rw [← List.map_drop, ← List.map_take]

theorem RawNDArray.reshape_valid {α : Type} {x : RawNDArray α} {newShape : List Nat}
    (h : x.Valid) (hprod : newShape.natProd = x.shape.natProd) :
    (x.reshape newShape).Valid := by
  show x.data.length = newShape.natProd; rw [hprod]; exact h

theorem RawNDArray.descaleInt64ToFloat64_eq_map
    (x : RawNDArray Int64) (k : Nat) :
    RawNDArray.descaleInt64ToFloat64 x k =
      x.map (fun v => Int64.toFloat v * ScalarPrim.pow2NegNat k) := by
  cases x
  simp [RawNDArray.descaleInt64ToFloat64, RawNDArray.castInt64ToFloat64,
    RawNDArray.mulConstFloat, RawNDArray.map, List.map_map]

theorem RawNDArray.descaleInt64ToFloat64_reshape
    (x : RawNDArray Int64) (newShape : List Nat) (k : Nat) :
    RawNDArray.descaleInt64ToFloat64 (x.reshape newShape) k =
      (RawNDArray.descaleInt64ToFloat64 x k).reshape newShape := by
  cases x
  simp [RawNDArray.descaleInt64ToFloat64, RawNDArray.reshape,
    RawNDArray.castInt64ToFloat64, RawNDArray.mulConstFloat, RawNDArray.map]

theorem RawNDArray.valid_of_descaleInt64ToFloat64_valid
    {x : RawNDArray Int64} {k : Nat}
    (h : (RawNDArray.descaleInt64ToFloat64 x k).Valid) :
    x.Valid := by
  cases x
  simpa [RawNDArray.Valid, RawNDArray.descaleInt64ToFloat64,
    RawNDArray.castInt64ToFloat64, RawNDArray.mulConstFloat, RawNDArray.map]
    using h

theorem RawNDArray.swapAxes01_shape {α : Type} {x : RawNDArray α} {default : α}
    {m n : Nat} {rest : List Nat} (hshape : x.shape = m :: n :: rest) :
    (x.swapAxes01WithDefault default).shape = n :: m :: rest := by
  simp [swapAxes01WithDefault, hshape]

theorem RawNDArray.splitAxis0_length {α : Type} {x : RawNDArray α}
    {n : Nat} {inner : List Nat} (hshape : x.shape = n :: inner) :
    (x.splitAxis0).length = n := by
  simp [splitAxis0, hshape, List.length_ofFn]

private theorem List.getD_map {α β : Type} (f : α → β)
    (xs : List α) (i : Nat) (default : α) :
    (xs.map f).getD i (f default) = f (xs.getD i default) := by
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD]
  cases h : xs[i]? <;> simp [h]

theorem RawNDArray.swapAxes01Data_map {α β : Type} (f : α → β)
    (m n innerSize : Nat) (data : List α) (default : α) :
    (RawNDArray.swapAxes01Data m n innerSize data default).map f =
      RawNDArray.swapAxes01Data m n innerSize (data.map f) (f default) := by
  unfold RawNDArray.swapAxes01Data
  rw [List.map_ofFn]
  congr 1
  funext idx
  simp only [Function.comp_apply]
  rw [List.getD_map]

theorem RawNDArray.swapAxes01WithDefault_map {α β : Type} (f : α → β)
    (x : RawNDArray α) (default : α) :
    (x.map f).swapAxes01WithDefault (f default) =
      (x.swapAxes01WithDefault default).map f := by
  cases x with
  | mk sh data =>
      cases sh with
      | nil => rfl
      | cons m rest =>
          cases rest with
          | nil => rfl
          | cons n rest' =>
              simp [RawNDArray.map, RawNDArray.swapAxes01WithDefault,
                RawNDArray.swapAxes01Data_map]

theorem RawNDArray.swapAxes01WithDefault_eq_of_valid_rank2
    {α : Type} {x : RawNDArray α} {m n : Nat}
    (hvalid : x.Valid) (hshape : x.shape = [m, n])
    (default₁ default₂ : α) :
    x.swapAxes01WithDefault default₁ =
      x.swapAxes01WithDefault default₂ := by
  cases x with
  | mk shape data =>
      cases hshape
      simp only [RawNDArray.swapAxes01WithDefault]
      have hdata_len : data.length = m * n := by
        change data.length = [m, n].natProd at hvalid
        simpa [List.natProd, Nat.mul_one] using hvalid
      apply congrArg
        (fun data' => ({ shape := [n, m], data := data' } : RawNDArray α))
      apply List.ext_getElem
      · simp [RawNDArray.swapAxes01Data, List.length_ofFn, List.natProd]
      · intro i hi₁ hi₂
        have hi : i < n * m := by
          simpa [RawNDArray.swapAxes01Data, List.length_ofFn, List.natProd]
            using hi₁
        simp only [RawNDArray.swapAxes01Data, List.natProd, Nat.mul_one,
          Nat.div_one, Nat.mod_one, List.getElem_ofFn]
        have hm_pos : 0 < m := by
          by_contra hm
          have hm0 : m = 0 := Nat.eq_zero_of_not_pos hm
          rw [hm0, Nat.mul_zero] at hi
          exact Nat.not_lt_zero _ hi
        have hmod : i % m < m := Nat.mod_lt i hm_pos
        have hdiv : i / m < n := by
          exact Nat.div_lt_of_lt_mul (by simpa [Nat.mul_comm] using hi)
        have hidx : i % m * n + i / m < data.length := by
          have hstep : i % m * n + i / m < i % m * n + n :=
            Nat.add_lt_add_left hdiv _
          have hceil : (i % m + 1) * n ≤ m * n :=
            Nat.mul_le_mul_right n (Nat.succ_le_of_lt hmod)
          have hstep' : i % m * n + i / m < (i % m + 1) * n := by
            simpa [Nat.add_mul, Nat.one_mul, Nat.add_comm, Nat.add_left_comm,
              Nat.add_assoc] using hstep
          have hlt : i % m * n + i / m < m * n :=
            lt_of_lt_of_le hstep' hceil
          simpa [hdata_len] using hlt
        change data.getD (i % m * n + i / m) default₁ =
          data.getD (i % m * n + i / m) default₂
        rw [List.getD_eq_getElem data default₁ hidx,
          List.getD_eq_getElem data default₂ hidx]

theorem RawNDArray.descaleInt64ToFloat64_swapAxes01WithDefault
    (x : RawNDArray Int64) (default : Int64) (k : Nat) :
    RawNDArray.descaleInt64ToFloat64
        (x.swapAxes01WithDefault default) k =
      (RawNDArray.descaleInt64ToFloat64 x k).swapAxes01WithDefault
        (Int64.toFloat default * ScalarPrim.pow2NegNat k) := by
  rw [RawNDArray.descaleInt64ToFloat64_eq_map,
    RawNDArray.descaleInt64ToFloat64_eq_map]
  exact (RawNDArray.swapAxes01WithDefault_map
    (fun v : Int64 => Int64.toFloat v * ScalarPrim.pow2NegNat k)
    x default).symm

theorem RawNDArray.descaleInt64ToFloat64_swapAxes01
    (x : RawNDArray Int64) (k : Nat) {m n : Nat}
    (hvalid : x.Valid) (hshape : x.shape = [m, n]) :
    RawNDArray.descaleInt64ToFloat64 (x.swapAxes01) k =
      (RawNDArray.descaleInt64ToFloat64 x k).swapAxes01 := by
  unfold RawNDArray.swapAxes01
  rw [RawNDArray.descaleInt64ToFloat64_swapAxes01WithDefault]
  exact (RawNDArray.swapAxes01WithDefault_eq_of_valid_rank2
    (RawNDArray.descaleInt64ToFloat64_valid hvalid)
    (by rw [RawNDArray.descaleInt64ToFloat64_shape, hshape])
    (Int64.toFloat (default : Int64) * ScalarPrim.pow2NegNat k)
    (default : Float))

/-- swapAxes01 preserves Valid. -/
theorem RawNDArray.swapAxes01_valid {α : Type} {x : RawNDArray α} {default : α}
    (h : x.Valid) : (x.swapAxes01WithDefault default).Valid := by
  unfold swapAxes01WithDefault Valid
  cases hsh : x.shape with
  | nil => exact h
  | cons m rest =>
      cases rest with
      | nil => exact h
      | cons n rest' =>
          show (List.ofFn _).length = (n :: m :: rest').natProd
          rw [List.length_ofFn]
          show n * m * rest'.natProd = (n :: m :: rest').natProd
          simp [List.natProd_cons, Nat.mul_assoc]

/-- swapAxes01 swaps the two outermost shape dimensions. -/
theorem RawNDArray.swapAxes01_shape_swap {α : Type} {x : RawNDArray α} {default : α}
    {m n : Nat} {rest : List Nat} (h : x.shape = m :: n :: rest) :
    (x.swapAxes01WithDefault default).shape = n :: m :: rest := by
  unfold swapAxes01WithDefault; rw [h]

theorem RawNDArray.swapAxes01_valid_public {α : Type} [Inhabited α]
    {x : RawNDArray α} (h : x.Valid) : x.swapAxes01.Valid := by
  exact RawNDArray.swapAxes01_valid h

theorem RawNDArray.swapAxes01_shape_swap_public {α : Type} [Inhabited α]
    {x : RawNDArray α} {m n : Nat} {rest : List Nat}
    (h : x.shape = m :: n :: rest) :
    x.swapAxes01.shape = n :: m :: rest := by
  exact RawNDArray.swapAxes01_shape_swap h


/-! ### sumList helpers + sumList_cell_natAbs_le (Item 17 final cleanup) -/

/-- Helper: folding `zipWith f` over a list of rows of uniform length
    `L = init.length` preserves the accumulator length. -/
theorem List.foldl_zipWith_length_preserve {α : Type}
    (f : α → α → α) (init : List α) (rows : List (List α))
    (hrows : ∀ row ∈ rows, row.length = init.length) :
    (rows.foldl (fun acc row => acc.zipWith f row) init).length = init.length := by
  induction rows generalizing init with
  | nil => simp
  | cons h t ih =>
    simp only [List.foldl]
    have hh : h.length = init.length := hrows h (by simp)
    have hlen : (init.zipWith f h).length = init.length := by
      rw [List.length_zipWith, hh, Nat.min_self]
    rw [ih (init.zipWith f h)]
    · exact hlen
    · intro row hrow
      rw [hlen]
      exact hrows row (by simp [hrow])

/-- Existential extraction for `x ∈ List.zipWith f as bs`. -/
private theorem List.exists_of_mem_zipWith_add {α β γ : Type _} {f : α → β → γ} :
    ∀ {as : List α} {bs : List β} {x : γ},
      x ∈ List.zipWith f as bs → ∃ a ∈ as, ∃ b ∈ bs, f a b = x
  | [], _, _, h => by simp at h
  | _ :: _, [], _, h => by simp at h
  | a :: as, b :: bs, x, h => by
      rw [List.zipWith_cons_cons, List.mem_cons] at h
      rcases h with rfl | h
      · exact ⟨a, List.mem_cons_self .., b, List.mem_cons_self .., rfl⟩
      · obtain ⟨a', ha, b', hb, hx⟩ := exists_of_mem_zipWith_add h
        exact ⟨a', List.mem_cons_of_mem _ ha, b', List.mem_cons_of_mem _ hb, hx⟩

/-- Foldl + zipWith (+) cell-wise natAbs bound: each output cell of
    an Int-foldl is bounded by
    the init's bound plus row-count times the per-row cell bound. -/
private theorem List.foldl_zipWith_add_cell_natAbs_le
    {xs : List (List Int)} {init : List Int} {L : Nat}
    (hInitLen : init.length = L)
    (hRowsLen : ∀ row ∈ xs, row.length = L)
    (BInit BRow : Nat)
    (hInit : ∀ c ∈ init, c.natAbs ≤ BInit)
    (hRows : ∀ row ∈ xs, ∀ c ∈ row, c.natAbs ≤ BRow) :
    ∀ c ∈ xs.foldl (fun acc row => acc.zipWith (· + ·) row) init,
        c.natAbs ≤ BInit + xs.length * BRow := by
  induction xs generalizing init BInit with
  | nil =>
    intro c hc
    have := hInit c hc
    simp; omega
  | cons head tail ih =>
    intro c hc
    simp only [List.foldl] at hc
    have hHeadLen : head.length = L := hRowsLen head (by simp)
    have hHeadCells : ∀ b ∈ head, b.natAbs ≤ BRow := hRows head (by simp)
    have hZipLen : (init.zipWith (· + ·) head).length = L := by
      rw [List.length_zipWith, hInitLen, hHeadLen, Nat.min_self]
    have hZipCells : ∀ d ∈ init.zipWith (· + ·) head, d.natAbs ≤ BInit + BRow := by
      intro d hd
      obtain ⟨a, ha, b, hb, rfl⟩ := List.exists_of_mem_zipWith_add hd
      have hA := hInit a ha
      have hB := hHeadCells b hb
      have : (a + b).natAbs ≤ a.natAbs + b.natAbs := Int.natAbs_add_le a b
      omega
    have hTailRows : ∀ row ∈ tail, row.length = L :=
      fun row hrow => hRowsLen row (by simp [hrow])
    have hTailCells : ∀ row ∈ tail, ∀ c ∈ row, c.natAbs ≤ BRow :=
      fun row hrow c hc => hRows row (by simp [hrow]) c hc
    have hStep := ih (init := init.zipWith (· + ·) head)
                     (BInit := BInit + BRow) hZipLen hTailRows
                     hZipCells hTailCells c hc
    simp only [List.length_cons]
    -- hStep : c.natAbs ≤ (BInit + BRow) + tail.length * BRow
    -- Goal: c.natAbs ≤ BInit + (tail.length + 1) * BRow
    --     = BInit + tail.length * BRow + BRow
    have hMul : (tail.length + 1) * BRow = tail.length * BRow + BRow := by
      rw [Nat.add_mul, Nat.one_mul]
    omega

/-- Cell-wise Linf bound for `RawNDArray.sumList` (math view): if every
    input row has cells bounded by `B`, the column-sum output's cells
    are bounded by `xs.length * B`. -/
theorem RawNDArray.sumList_cell_natAbs_le
    (xs : List (RawNDArray Int)) (shape : List Nat)
    (hLen : ∀ x ∈ xs, x.data.length = shape.natProd)
    (B : Nat)
    (hCells : ∀ x ∈ xs, ∀ c ∈ x.data, c.natAbs ≤ B) :
    ∀ c ∈ (RawNDArray.sumList xs shape).data, c.natAbs ≤ xs.length * B := by
  intro c hc
  show c.natAbs ≤ xs.length * B
  -- Bridge: sumList's foldl over xs equals foldl over xs.map .data.
  have hBridge : (RawNDArray.sumList xs shape).data =
      (xs.map RawNDArray.data).foldl
        (fun acc row => acc.zipWith (· + ·) row)
        (List.replicate shape.natProd 0) := by
    show xs.foldl (fun acc x => acc.zipWith (· + ·) x.data)
            (List.replicate shape.natProd 0) = _
    rw [List.foldl_map]
  rw [hBridge] at hc
  have hInitCells : ∀ d ∈ (List.replicate shape.natProd (0 : Int)),
      d.natAbs ≤ 0 := by
    intro d hd
    rw [List.mem_replicate] at hd
    rcases hd with ⟨_, rfl⟩
    simp
  have hMapLen : ∀ row ∈ xs.map RawNDArray.data, row.length = shape.natProd := by
    intro row hrow
    rw [List.mem_map] at hrow
    obtain ⟨x, hx, rfl⟩ := hrow
    exact hLen x hx
  have hMapCells : ∀ row ∈ xs.map RawNDArray.data, ∀ d ∈ row, d.natAbs ≤ B := by
    intro row hrow d hd
    rw [List.mem_map] at hrow
    obtain ⟨x, hx, rfl⟩ := hrow
    exact hCells x hx d hd
  have := List.foldl_zipWith_add_cell_natAbs_le
            (xs := xs.map RawNDArray.data)
            (init := List.replicate shape.natProd 0)
            (L := shape.natProd)
            (List.length_replicate)
            hMapLen 0 B hInitCells hMapCells c hc
  rw [List.length_map] at this
  omega

/-! ### splitAxis0_row_data_length + sumColumnsInt64_valid (Item 17 final cleanup) -/

/-- Each `splitAxis0` row of a valid rank-`≥1` ndarray has `.data` of
    length `inner.natProd`. -/
theorem RawNDArray.splitAxis0_row_data_length {α : Type} {x : RawNDArray α}
    {n : Nat} {inner : List Nat} (hshape : x.shape = n :: inner)
    (h : x.Valid) :
    ∀ row ∈ x.splitAxis0, row.data.length = inner.natProd := by
  intro row hrow
  unfold splitAxis0 at hrow
  rw [hshape] at hrow
  simp only at hrow
  rw [List.mem_ofFn] at hrow
  obtain ⟨i, hi⟩ := hrow
  rw [← hi]
  show ((x.data.drop (i.val * inner.natProd)).take inner.natProd).length =
    inner.natProd
  rw [List.length_take, List.length_drop]
  have hData : x.data.length = n * inner.natProd := by
    show x.data.length = (n :: inner).natProd
    rw [← hshape]; exact h
  rw [hData]
  have : i.val * inner.natProd + inner.natProd ≤ n * inner.natProd := by
    rw [← Nat.succ_mul]
    exact Nat.mul_le_mul_right _ i.isLt
  omega

theorem RawNDArray.sumColumnsInt64_valid {x : RawNDArray Int64}
    (h : x.Valid) : (RawNDArray.sumColumnsInt64 x).Valid := by
  show (RawNDArray.sumColumnsInt64 x).data.length =
    (RawNDArray.sumColumnsInt64 x).shape.natProd
  unfold sumColumnsInt64 sumColumnsInt64Model
  cases hshape : x.shape with
  | nil =>
    show ([0] : List Int64).length = ([] : List Nat).natProd
    simp [List.natProd]
  | cons n inner =>
    show ((x.splitAxis0.map RawNDArray.data).foldl
            (fun acc rowData => acc.zipWith (· + ·) rowData)
            (List.replicate inner.natProd 0)).length =
         inner.natProd
    rw [List.foldl_zipWith_length_preserve
          (f := (· + ·))
          (init := List.replicate inner.natProd 0)
          (rows := x.splitAxis0.map RawNDArray.data)]
    · exact List.length_replicate
    · intro rowData hrow
      rw [List.mem_map] at hrow
      obtain ⟨row, hrow_in, hrow_eq⟩ := hrow
      have := RawNDArray.splitAxis0_row_data_length hshape h row hrow_in
      rw [← hrow_eq, this, List.length_replicate]



/-! ### Int64 zipWith bridge (Item 17 final cleanup) -/

theorem List.zipWith_Int64_add_map_toInt_of_in_range
    (acc row : List Int64)
    (h_in_range : ∀ i (h₁ : i < acc.length) (h₂ : i < row.length),
        Int64.minValue.toInt ≤ (acc.get ⟨i, h₁⟩).toInt + (row.get ⟨i, h₂⟩).toInt ∧
        (acc.get ⟨i, h₁⟩).toInt + (row.get ⟨i, h₂⟩).toInt ≤ Int64.maxValue.toInt) :
    (acc.zipWith (· + ·) row).map Int64.toInt =
      (acc.map Int64.toInt).zipWith (· + ·) (row.map Int64.toInt) := by
  induction acc generalizing row with
  | nil => simp
  | cons a as ih =>
    cases row with
    | nil => simp
    | cons b bs =>
      simp only [List.zipWith_cons_cons, List.map_cons]
      have h0 := h_in_range 0 (by simp) (by simp)
      have h_add : (a + b).toInt = a.toInt + b.toInt :=
        Int64.toInt_add_of_in_range h0.1 h0.2
      rw [h_add]
      congr 1
      apply ih
      intro i h₁ h₂
      have := h_in_range (i + 1) (by simp; omega) (by simp; omega)
      simpa [List.get_cons_succ] using this

/-- Helper: `|z| ≤ Int64.max.natAbs` implies `z` is within Int64 range
    (in `Int` form). Used to convert per-cell natAbs bounds into the
    `Int64.minValue.toInt ≤ z ≤ Int64.maxValue.toInt` form expected by
    `Int64.toInt_add_of_in_range`. -/
private theorem int64_range_of_natAbs_le_top {z : ℤ}
    (h : z.natAbs ≤ Int64.maxValue.toInt.natAbs) :
    Int64.minValue.toInt ≤ z ∧ z ≤ Int64.maxValue.toInt := by
  have hmax : Int64.maxValue.toInt = 2 ^ 63 - 1 := Int64.toInt_maxValue
  have hmin : Int64.minValue.toInt = -2 ^ 63 := Int64.toInt_minValue
  have hmaxAbs : Int64.maxValue.toInt.natAbs = 2 ^ 63 - 1 := by rw [hmax]; decide
  rw [hmaxAbs] at h
  refine ⟨?_, ?_⟩
  · rw [hmin]; omega
  · rw [hmax]; omega

/-- Public form of the fixed-width range conversion used by rule proofs:
    a mathematical integer whose absolute value is bounded by
    `Int64.maxValue` lies in the signed Int64 range. -/
theorem Int64.toInt_range_of_natAbs_le_maxValue {z : ℤ}
    (h : z.natAbs ≤ Int64.maxValue.toInt.natAbs) :
    Int64.minValue.toInt ≤ z ∧ z ≤ Int64.maxValue.toInt :=
  int64_range_of_natAbs_le_top h

private theorem RawNDArray.subScaledInt64Public_cell_natAbs_le
    {v : Int64} {e : ℤ} {k C E : Nat}
    (hv : v.toInt.natAbs ≤ C) (he : e.natAbs ≤ E) :
    (((2 : ℤ) ^ k) * v.toInt - e).natAbs ≤ (2 ^ k) * C + E := by
  have htri :
      (((2 : ℤ) ^ k) * v.toInt - e).natAbs ≤
        (((2 : ℤ) ^ k) * v.toInt).natAbs + e.natAbs := by
    simpa [sub_eq_add_neg, Int.natAbs_neg] using
      Int.natAbs_add_le (((2 : ℤ) ^ k) * v.toInt) (-e)
  have hscale : (((2 : ℤ) ^ k) * v.toInt).natAbs =
      (2 ^ k) * v.toInt.natAbs := by
    rw [Int.natAbs_mul]
    norm_num
  rw [hscale] at htri
  exact Nat.le_trans htri (Nat.add_le_add (Nat.mul_le_mul_left (2 ^ k) hv) he)

private theorem RawNDArray.subScaledInt64Public_toInt_data_eq_aux
    {k C E : Nat}
    (hfit : (2 ^ k) * C + E ≤ Int64.maxValue.toInt.natAbs) :
    ∀ (data : List Int64) (estimate : List ℤ),
      (∀ v ∈ data, v.toInt.natAbs ≤ C) →
      (∀ e ∈ estimate, e.natAbs ≤ E) →
      (List.zipWith (· - ·)
          (data.map (fun v => Int64.ofInt (v.toInt * ((2 : Int) ^ k))))
          (estimate.map Int64.ofInt)).map Int64.toInt =
        List.zipWith (fun v e => ((2 : ℤ) ^ k) * v.toInt - e)
          data estimate
  | [], _, _, _ => by simp
  | _ :: _, [], _, _ => by simp
  | v :: vs, e :: es, hdata, hest => by
      have hv : v.toInt.natAbs ≤ C := hdata v (by simp)
      have he : e.natAbs ≤ E := hest e (by simp)
      have htailData : ∀ v ∈ vs, v.toInt.natAbs ≤ C :=
        fun v hvMem => hdata v (by simp [hvMem])
      have htailEst : ∀ e ∈ es, e.natAbs ≤ E :=
        fun e heMem => hest e (by simp [heMem])
      have hscaledBound :
          (v.toInt * ((2 : Int) ^ k)).natAbs ≤
            Int64.maxValue.toInt.natAbs := by
        calc
          (v.toInt * ((2 : Int) ^ k)).natAbs =
              (2 ^ k) * v.toInt.natAbs := by
            rw [Int.natAbs_mul]
            norm_num [Nat.mul_comm]
          _ ≤ (2 ^ k) * C := Nat.mul_le_mul_left (2 ^ k) hv
          _ ≤ (2 ^ k) * C + E := by omega
          _ ≤ Int64.maxValue.toInt.natAbs := hfit
      have hestimateBound : e.natAbs ≤ Int64.maxValue.toInt.natAbs := by
        omega
      have hscaledRound :
          (Int64.ofInt (v.toInt * ((2 : Int) ^ k))).toInt =
            v.toInt * ((2 : Int) ^ k) :=
        Int64.toInt_ofInt_of_natAbs_le hscaledBound
      have hestimateRound : (Int64.ofInt e).toInt = e :=
        Int64.toInt_ofInt_of_natAbs_le hestimateBound
      have hcell :
          (((2 : ℤ) ^ k) * v.toInt - e).natAbs ≤
            Int64.maxValue.toInt.natAbs :=
        Nat.le_trans
          (RawNDArray.subScaledInt64Public_cell_natAbs_le hv he)
          hfit
      have hrange := Int64.toInt_range_of_natAbs_le_maxValue hcell
      have hsubRound :
          (Int64.ofInt (v.toInt * ((2 : Int) ^ k)) - Int64.ofInt e).toInt =
            ((2 : Int) ^ k) * v.toInt - e := by
        have hlo : Int64.minValue.toInt ≤
            (Int64.ofInt (v.toInt * ((2 : Int) ^ k))).toInt -
              (Int64.ofInt e).toInt := by
          rw [hscaledRound, hestimateRound, Int.mul_comm]
          exact hrange.1
        have hhi :
            (Int64.ofInt (v.toInt * ((2 : Int) ^ k))).toInt -
                (Int64.ofInt e).toInt ≤ Int64.maxValue.toInt := by
          rw [hscaledRound, hestimateRound, Int.mul_comm]
          exact hrange.2
        calc
          (Int64.ofInt (v.toInt * ((2 : Int) ^ k)) - Int64.ofInt e).toInt =
              (Int64.ofInt (v.toInt * ((2 : Int) ^ k))).toInt -
                (Int64.ofInt e).toInt :=
            Int64.toInt_sub_of_in_range hlo hhi
          _ = ((2 : Int) ^ k) * v.toInt - e := by
            rw [hscaledRound, hestimateRound, Int.mul_comm]
      simp only [List.map_cons, List.zipWith_cons_cons]
      rw [hsubRound,
        RawNDArray.subScaledInt64Public_toInt_data_eq_aux hfit vs es
          htailData htailEst]

theorem RawNDArray.subScaledInt64Public_toInt_data_eq
    {x : RawNDArray Int64} {k C E : Nat} {estimate : List ℤ}
    (hlinf : RawNDArray.checkLinfLe C x)
    (hestimate : ∀ e ∈ estimate, e.natAbs ≤ E)
    (hfit : (2 ^ k) * C + E ≤ Int64.maxValue.toInt.natAbs) :
    (RawNDArray.subScaledInt64Public x k estimate).data.map Int64.toInt =
      x.data.zipWith (fun v e => ((2 : ℤ) ^ k) * v.toInt - e)
        estimate := by
  unfold RawNDArray.subScaledInt64Public RawNDArray.mulScalarIntInt64
    NDArrayListPrim.int64FromIntList RawNDArray.reshape
    RawNDArray.subElementwiseInt64
  exact RawNDArray.subScaledInt64Public_toInt_data_eq_aux hfit
    x.data estimate hlinf hestimate

/-- Foldl-zipWith bridge: under a running `Binit + rows.length * B` Int64
    overflow guard, the math view of `foldl (zipWith +)` over Int64 rows
    equals `foldl (zipWith +)` after lifting each row via `Int64.toInt`.
    This is Item 5.A's core bridge: instantiating with
    `init = replicate inner.natProd 0`, `Binit = 0`, `B = C + 1` derives
    `sumColumnsInt64_intView_eq`. -/
theorem List.foldl_zipWith_Int64_add_map_toInt_aux
    (init : List Int64) (rows : List (List Int64)) (Binit B : Nat)
    (h_init_bound : ∀ c ∈ init, c.toInt.natAbs ≤ Binit)
    (h_rows_len : ∀ row ∈ rows, row.length = init.length)
    (h_row_bound : ∀ row ∈ rows, ∀ c ∈ row, c.toInt.natAbs ≤ B)
    (h_total : Binit + rows.length * B ≤ Int64.maxValue.toInt.natAbs) :
    (rows.foldl (fun acc row => acc.zipWith (· + ·) row) init).map Int64.toInt =
      rows.foldl (fun acc row => acc.zipWith (· + ·) (row.map Int64.toInt))
        (init.map Int64.toInt) := by
  induction rows generalizing init Binit with
  | nil => simp
  | cons hrow trows ih =>
    have hrow_len : hrow.length = init.length := h_rows_len _ (by simp)
    have h_zip_len : (init.zipWith (· + ·) hrow).length = init.length := by
      rw [List.length_zipWith, hrow_len, Nat.min_self]
    -- Step bound: Binit + B ≤ Int64.maxValue.toInt.natAbs
    have h_step_max : Binit + B ≤ Int64.maxValue.toInt.natAbs := by
      have hlen : (hrow :: trows).length = trows.length + 1 := by simp
      have hT : Binit + (trows.length + 1) * B ≤ Int64.maxValue.toInt.natAbs := by
        rw [hlen] at h_total; exact h_total
      have heq : Binit + (trows.length + 1) * B = (Binit + B) + trows.length * B := by ring
      omega
    -- Per-cell range check for zipWith bridge
    have h_step_in_range : ∀ i (h₁ : i < init.length) (h₂ : i < hrow.length),
        Int64.minValue.toInt ≤ (init.get ⟨i, h₁⟩).toInt + (hrow.get ⟨i, h₂⟩).toInt ∧
        (init.get ⟨i, h₁⟩).toInt + (hrow.get ⟨i, h₂⟩).toInt ≤ Int64.maxValue.toInt := by
      intro i h₁ h₂
      show Int64.minValue.toInt ≤ (init[i]'h₁).toInt + (hrow[i]'h₂).toInt ∧
           (init[i]'h₁).toInt + (hrow[i]'h₂).toInt ≤ Int64.maxValue.toInt
      have ha : (init[i]'h₁).toInt.natAbs ≤ Binit :=
        h_init_bound _ (List.getElem_mem _)
      have hb : (hrow[i]'h₂).toInt.natAbs ≤ B :=
        h_row_bound hrow (by simp) _ (List.getElem_mem _)
      have h_sum_abs :
          ((init[i]'h₁).toInt + (hrow[i]'h₂).toInt).natAbs ≤ Binit + B := by
        calc ((init[i]'h₁).toInt + (hrow[i]'h₂).toInt).natAbs
            ≤ (init[i]'h₁).toInt.natAbs + (hrow[i]'h₂).toInt.natAbs :=
              Int.natAbs_add_le _ _
          _ ≤ Binit + B := by omega
      exact int64_range_of_natAbs_le_top (Nat.le_trans h_sum_abs h_step_max)
    -- Bridge step: zipWith bridge applies under in-range guard
    simp only [List.foldl_cons]
    have h_zip_bridge :
        (init.zipWith (· + ·) hrow).map Int64.toInt =
          (init.map Int64.toInt).zipWith (· + ·) (hrow.map Int64.toInt) :=
      List.zipWith_Int64_add_map_toInt_of_in_range init hrow h_step_in_range
    rw [← h_zip_bridge]
    apply ih (init.zipWith (· + ·) hrow) (Binit + B)
    · -- new init's per-cell bound: natAbs ≤ Binit + B
      intro c hc
      rw [List.mem_iff_getElem] at hc
      obtain ⟨i, hi, hc_eq⟩ := hc
      have hi_init : i < init.length := by
        have := hi
        rw [List.length_zipWith, hrow_len, Nat.min_self] at this; exact this
      have hi_row : i < hrow.length := hrow_len ▸ hi_init
      have h_get_zip : (init.zipWith (· + ·) hrow)[i]'hi = init[i] + hrow[i] := by
        rw [List.getElem_zipWith]
      have h_range := h_step_in_range i hi_init hi_row
      rw [← hc_eq, h_get_zip]
      have h_add_eq : (init[i] + hrow[i]).toInt = (init[i]).toInt + (hrow[i]).toInt :=
        Int64.toInt_add_of_in_range h_range.1 h_range.2
      rw [h_add_eq]
      have ha : (init[i]'hi_init).toInt.natAbs ≤ Binit :=
        h_init_bound _ (List.getElem_mem _)
      have hb : (hrow[i]'hi_row).toInt.natAbs ≤ B :=
        h_row_bound hrow (by simp) _ (List.getElem_mem _)
      calc ((init[i]'hi_init).toInt + (hrow[i]'hi_row).toInt).natAbs
          ≤ (init[i]'hi_init).toInt.natAbs + (hrow[i]'hi_row).toInt.natAbs :=
            Int.natAbs_add_le _ _
        _ ≤ Binit + B := by omega
    · -- trows row lengths align with new init
      intro row hrow_in
      have h_row_init : row.length = init.length := h_rows_len row (by simp [hrow_in])
      rw [h_row_init, ← h_zip_len]
    · -- trows row bound unchanged
      intro row hrow_in c hc
      exact h_row_bound row (by simp [hrow_in]) c hc
    · -- updated total budget for IH: (Binit+B) + trows.length * B
      have hlen : (hrow :: trows).length = trows.length + 1 := by simp
      have hrows_total : Binit + (trows.length + 1) * B ≤ Int64.maxValue.toInt.natAbs := by
        rw [hlen] at h_total; exact h_total
      have heq : Binit + (trows.length + 1) * B = (Binit + B) + trows.length * B := by ring
      omega

/-! ### ofFn_getD_natAbs helpers -/

theorem ofFn_getD_natAbs (xs : List ℤ) :
    List.ofFn (n := xs.length) (fun i => (xs.getD i.val 0).natAbs)
      = xs.map Int.natAbs := by
  have hOf : List.ofFn (fun i : Fin xs.length => xs[i.val]) = xs := List.ofFn_getElem
  conv_rhs => rw [← hOf, List.map_ofFn]
  congr 1; funext i
  show (xs.getD i.val 0).natAbs = (xs[i.val]).natAbs
  rw [← List.getElem_eq_getD]

/-- Squared form of `ofFn_getD_natAbs` (Item 5.C): the Fin-indexed
    fold of squared-natAbs equals the list mapped through `(·.natAbs ^ 2)`. -/
theorem ofFn_getD_natAbs_sq (xs : List ℤ) :
    List.ofFn (n := xs.length) (fun i => (xs.getD i.val 0).natAbs ^ 2)
      = xs.map (fun v => v.natAbs ^ 2) := by
  have hOf : List.ofFn (fun i : Fin xs.length => xs[i.val]) = xs := List.ofFn_getElem
  conv_rhs => rw [← hOf, List.map_ofFn]
  congr 1; funext i
  show (xs.getD i.val 0).natAbs ^ 2 = (xs[i.val]).natAbs ^ 2
  rw [← List.getElem_eq_getD]


/-! ### L1 sensitivity chain (Item 17 final cleanup) -/

/-! ### sumList helpers and sensitivity

These provide the L1 Lipschitz bound for `sumList ∘ (List.map f)` under
`Metric.l1IntList`: if every output of `f` has L1 norm at most `C`, then
the sumList's L1 distance is at most `lcsDist (input lists) * C`.

This is the analog of `Metric.tensorIntL1_sumList_map_dist_le` for raw
ndarrays. The proof goes through:
1. Element-wise computation of `(sumList xs shape).data`.
2. Translation of `Metric.l1IntList.dist` between two `ofFn`-based buffers
   into a sum of natAbs differences.
3. EditStep / EditPath induction over LCS edit paths.
-/

private theorem zipWith_add_getD (a b : List ℤ) (i : Nat)
    (h : i < a.length) (hL : a.length = b.length) :
    (List.zipWith (· + ·) a b).getD i 0 = a.getD i 0 + b.getD i 0 := by
  have hi₁ : i < a.length := h
  have hi₂ : i < b.length := hL ▸ h
  have hLen : (List.zipWith (· + ·) a b).length = a.length := by
    rw [List.length_zipWith, ← hL]; simp
  have hi₃ : i < (List.zipWith (· + ·) a b).length := hLen ▸ h
  rw [← List.getElem_eq_getD (h := hi₃)]
  rw [← List.getElem_eq_getD (h := hi₁)]
  rw [← List.getElem_eq_getD (h := hi₂)]
  rw [List.getElem_zipWith]

private theorem zipWith_add_length (a b : List ℤ) (hL : a.length = b.length) :
    (List.zipWith (· + ·) a b).length = a.length := by
  rw [List.length_zipWith, ← hL]; simp

/-- Element-wise formula for sumList's data buffer. -/
theorem RawNDArray.sumList_data_getD (xs : List (RawNDArray Int)) (shape : List Nat)
    (hxs : ∀ x ∈ xs, x.data.length = shape.natProd)
    (i : Nat) (hi : i < shape.natProd) :
    (RawNDArray.sumList xs shape).data.getD i 0
      = (xs.map (fun x => x.data.getD i 0)).sum := by
  show (xs.foldl (fun acc x => List.zipWith (· + ·) acc x.data)
        (List.replicate shape.natProd 0)).getD i 0 = _
  have hinit_len : (List.replicate shape.natProd (0 : ℤ)).length = shape.natProd := by simp
  have hinit_get : (List.replicate shape.natProd (0 : ℤ)).getD i 0 = 0 := by
    rw [← List.getElem_eq_getD (h := by rw [hinit_len]; exact hi)]
    simp
  -- Generalize and induct on xs
  have hGen : ∀ (init : List ℤ),
      init.length = shape.natProd →
      (xs.foldl (fun acc x => List.zipWith (· + ·) acc x.data) init).getD i 0
        = init.getD i 0 + (xs.map (fun x => x.data.getD i 0)).sum := by
    induction xs with
    | nil => intro init _; simp
    | cons hd tl ih =>
        intro init hinit
        have h1 : hd.data.length = shape.natProd :=
          hxs _ (List.mem_cons_self ..)
        have hzipL : (List.zipWith (· + ·) init hd.data).length = init.length :=
          zipWith_add_length init hd.data (by rw [hinit, h1])
        have hzipL' : (List.zipWith (· + ·) init hd.data).length = shape.natProd := by
          rw [hzipL, hinit]
        simp only [List.foldl_cons, List.map_cons, List.sum_cons]
        rw [ih (fun x hx => hxs x (List.mem_cons_of_mem _ hx))
              (List.zipWith (· + ·) init hd.data) hzipL']
        rw [zipWith_add_getD init hd.data i (hinit ▸ hi) (by rw [hinit, h1])]
        omega
  rw [hGen _ hinit_len, hinit_get]
  simp

/-- Compute `(xs.map (·.data.getD i 0)).sum` when xs has an element inserted
    between pre and suf. -/
private theorem map_getD_sum_append_cons (pre : List (RawNDArray Int))
    (x : RawNDArray Int) (suf : List (RawNDArray Int)) (i : Nat) :
    ((pre ++ x :: suf).map (fun y => y.data.getD i 0)).sum
      = (pre.map (fun y => y.data.getD i 0)).sum
        + (x.data.getD i 0
        + (suf.map (fun y => y.data.getD i 0)).sum) := by
  rw [List.map_append, List.map_cons, List.sum_append, List.sum_cons]

private theorem map_getD_sum_append (pre suf : List (RawNDArray Int)) (i : Nat) :
    ((pre ++ suf).map (fun y => y.data.getD i 0)).sum
      = (pre.map (fun y => y.data.getD i 0)).sum
        + (suf.map (fun y => y.data.getD i 0)).sum := by
  rw [List.map_append, List.sum_append]

/-- sumList preserves buffer length when all inputs are correct length. -/
theorem RawNDArray.sumList_data_length (xs : List (RawNDArray Int)) (shape : List Nat)
    (hxs : ∀ x ∈ xs, x.data.length = shape.natProd) :
    (RawNDArray.sumList xs shape).data.length = shape.natProd := by
  show (xs.foldl (fun acc x => List.zipWith (· + ·) acc x.data)
        (List.replicate shape.natProd 0)).length = _
  have hinit_len : (List.replicate shape.natProd (0 : ℤ)).length = shape.natProd := by simp
  have hGen : ∀ (l : List (RawNDArray Int)) (init : List ℤ),
      init.length = shape.natProd →
      (∀ x ∈ l, x.data.length = shape.natProd) →
      (l.foldl (fun acc x => List.zipWith (· + ·) acc x.data) init).length
        = shape.natProd := by
    intro l
    induction l with
    | nil => intro init hinit _; exact hinit
    | cons hd tl ih =>
        intro init hinit hAll
        simp only [List.foldl_cons]
        have h1 : hd.data.length = shape.natProd := hAll _ (List.mem_cons_self ..)
        have hzipL : (List.zipWith (· + ·) init hd.data).length = shape.natProd := by
          rw [List.length_zipWith, hinit, h1]; simp
        exact ih _ hzipL (fun x hx => hAll x (List.mem_cons_of_mem _ hx))
  exact hGen xs _ hinit_len hxs

/-- For two arrays of the same length, the zipWith-natAbs-diff sum equals the
    sum of pointwise absolute differences (alias for ListIntL1 conversion). -/
private theorem dist_via_zipWith_natAbs (a b : List ℤ) (hL : a.length = b.length) :
    Metric.l1IntList.dist a b
      = (List.zipWith (fun x y => (x - y).natAbs) a b).sum :=
  ListIntL1.dist_eq_zipWith_natAbs_sub a b hL

/-- The zipWith natAbs-diff of two ofFn-computed lists equals an ofFn of
    pointwise natAbs differences. -/
private theorem zipWith_ofFn_natAbs_sub (n : ℕ) (f g : Fin n → ℤ) :
    List.zipWith (fun x y => (x - y).natAbs) (List.ofFn f) (List.ofFn g)
      = List.ofFn (fun i => (f i - g i).natAbs) := by
  induction n with
  | zero => simp
  | succ n ih =>
      rw [List.ofFn_succ, List.ofFn_succ, List.ofFn_succ, List.zipWith_cons_cons]
      rw [ih (fun i => f i.succ) (fun i => g i.succ)]

/-- Express two same-length lists' l1IntList dist via Fin-indexed sum of natAbs. -/
private theorem dist_eq_ofFn_natAbs_sub_sum (a b : List ℤ) (hL : a.length = b.length) :
    Metric.l1IntList.dist a b
      = (List.ofFn (n := a.length) fun i =>
          (a.getD i.val 0 - b.getD i.val 0).natAbs).sum := by
  rw [dist_via_zipWith_natAbs a b hL]
  -- Build a Fin-indexed function over a.length and use ext_getElem.
  have hLenZip : (List.zipWith (fun x y => (x - y).natAbs) a b).length = a.length := by
    rw [List.length_zipWith, ← hL]; simp
  have hLenOf : (List.ofFn (n := a.length) fun i =>
        (a.getD i.val 0 - b.getD i.val 0).natAbs).length = a.length := by
    rw [List.length_ofFn]
  apply congrArg List.sum
  apply List.ext_getElem (by rw [hLenZip, hLenOf])
  intro i hi₁ _
  rw [List.getElem_ofFn, List.getElem_zipWith]
  congr 1
  rw [List.getElem_eq_getD (h := by rw [hLenZip] at hi₁; exact hi₁),
      List.getElem_eq_getD (h := by rw [hLenZip] at hi₁; rw [← hL]; exact hi₁)]

/-- For EditStep insertion: l₁ = pre ++ suf, l₂ = pre ++ x :: suf. The
    pointwise difference of sumList outputs equals -(f x).data (signed). -/
theorem sumList_ins_diff_signed_eq {α : Type} (shape : List Nat)
    (f : α → RawNDArray Int)
    (hShape : ∀ z, (f z).data.length = shape.natProd)
    (pre suf : List α) (x : α) (i : Nat) (hi : i < shape.natProd) :
    (RawNDArray.sumList ((pre ++ suf).map f) shape).data.getD i 0
     - (RawNDArray.sumList ((pre ++ x :: suf).map f) shape).data.getD i 0
    = -((f x).data.getD i 0) := by
  have hAll₁ : ∀ y ∈ (pre ++ suf).map f, y.data.length = shape.natProd := by
    intro y hy; rcases List.mem_map.1 hy with ⟨z, _, rfl⟩; exact hShape z
  have hAll₂ : ∀ y ∈ (pre ++ x :: suf).map f, y.data.length = shape.natProd := by
    intro y hy; rcases List.mem_map.1 hy with ⟨z, _, rfl⟩; exact hShape z
  rw [RawNDArray.sumList_data_getD _ _ hAll₁ i hi,
      RawNDArray.sumList_data_getD _ _ hAll₂ i hi]
  rw [List.map_append, List.map_append, List.map_append, List.map_append]
  rw [List.map_cons, List.map_cons]
  rw [List.sum_append, List.sum_append, List.sum_cons]
  generalize hP : ((pre.map f).map (fun y => y.data.getD i 0)).sum = P
  generalize hS : ((suf.map f).map (fun y => y.data.getD i 0)).sum = S
  generalize hX : (f x).data.getD i 0 = X
  show P + S - (P + (X + S)) = -X
  omega

/-- natAbs corollary of `sumList_ins_diff_signed_eq`. -/
theorem sumList_ins_diff_natAbs_eq {α : Type} (shape : List Nat)
    (f : α → RawNDArray Int)
    (hShape : ∀ z, (f z).data.length = shape.natProd)
    (pre suf : List α) (x : α) (i : Nat) (hi : i < shape.natProd) :
    ((RawNDArray.sumList ((pre ++ suf).map f) shape).data.getD i 0
     - (RawNDArray.sumList ((pre ++ x :: suf).map f) shape).data.getD i 0).natAbs
    = ((f x).data.getD i 0).natAbs := by
  rw [sumList_ins_diff_signed_eq shape f hShape pre suf x i hi, Int.natAbs_neg]

/-- Signed form for deletion: `(sumList (pre ++ x :: suf)) - (sumList (pre ++ suf)) = +(f x)`. -/
theorem sumList_del_diff_signed_eq {α : Type} (shape : List Nat)
    (f : α → RawNDArray Int)
    (hShape : ∀ z, (f z).data.length = shape.natProd)
    (pre suf : List α) (x : α) (i : Nat) (hi : i < shape.natProd) :
    (RawNDArray.sumList ((pre ++ x :: suf).map f) shape).data.getD i 0
     - (RawNDArray.sumList ((pre ++ suf).map f) shape).data.getD i 0
    = (f x).data.getD i 0 := by
  have h := sumList_ins_diff_signed_eq shape f hShape pre suf x i hi
  omega

/-- Symmetric form for deletion. -/
theorem sumList_del_diff_natAbs_eq {α : Type} (shape : List Nat)
    (f : α → RawNDArray Int)
    (hShape : ∀ z, (f z).data.length = shape.natProd)
    (pre suf : List α) (x : α) (i : Nat) (hi : i < shape.natProd) :
    ((RawNDArray.sumList ((pre ++ x :: suf).map f) shape).data.getD i 0
     - (RawNDArray.sumList ((pre ++ suf).map f) shape).data.getD i 0).natAbs
    = ((f x).data.getD i 0).natAbs := by
  rw [sumList_del_diff_signed_eq shape f hShape pre suf x i hi]

/-- Sensitivity of `sumList ∘ List.map f` under a single EditStep. -/
private theorem sumList_dist_editStep_le {α : Type} (shape : List Nat)
    (f : α → RawNDArray Int)
    (hShape : ∀ z, (f z).data.length = shape.natProd)
    (C : Nat) (hC : ∀ z, (f z).l1Norm ≤ C)
    {l₁ l₂ : List α} (hstep : EditStep l₁ l₂) :
    Metric.l1IntList.dist
      (RawNDArray.sumList (l₁.map f) shape).data
      (RawNDArray.sumList (l₂.map f) shape).data ≤ C := by
  -- Both data lists have length shape.natProd.
  have hValid₁ : ∀ y ∈ l₁.map f, y.data.length = shape.natProd := by
    intro y hy; rcases List.mem_map.1 hy with ⟨z, _, rfl⟩; exact hShape z
  have hValid₂ : ∀ y ∈ l₂.map f, y.data.length = shape.natProd := by
    intro y hy; rcases List.mem_map.1 hy with ⟨z, _, rfl⟩; exact hShape z
  have hLen₁ := RawNDArray.sumList_data_length (l₁.map f) shape hValid₁
  have hLen₂ := RawNDArray.sumList_data_length (l₂.map f) shape hValid₂
  have hLEq : (RawNDArray.sumList (l₁.map f) shape).data.length
            = (RawNDArray.sumList (l₂.map f) shape).data.length := by
    rw [hLen₁, hLen₂]
  rw [dist_eq_ofFn_natAbs_sub_sum _ _ hLEq, hLen₁]
  -- Now sum is over i : Fin shape.natProd of natAbs diff. Apply ins/del.
  cases hstep with
  | ins pre x suf =>
      -- l₁ = pre ++ suf, l₂ = pre ++ x :: suf (after singleton_append simp)
      have hRewrite :
          (List.ofFn (n := shape.natProd) fun i =>
            ((RawNDArray.sumList ((pre ++ suf).map f) shape).data.getD i.val 0
            - (RawNDArray.sumList ((pre ++ [x] ++ suf).map f) shape).data.getD i.val 0
              ).natAbs)
          = List.ofFn (n := shape.natProd) fun i =>
              ((f x).data.getD i.val 0).natAbs := by
        apply congrArg List.ofFn; funext i
        have hi : i.val < shape.natProd := i.isLt
        have h := sumList_ins_diff_natAbs_eq shape f hShape pre suf x i.val hi
        rw [show pre ++ [x] ++ suf = pre ++ (x :: suf) by simp]
        exact h
      -- Now LHS = (List.ofFn fun i => ((f x).data.getD i.val 0).natAbs).sum
      -- This equals (f x).l1Norm via l1Norm_eq_sum_map_natAbs + ofFn_getD_natAbs
      rw [hRewrite]
      rw [show (List.ofFn (n := shape.natProd) fun i =>
              ((f x).data.getD i.val 0).natAbs)
            = (f x).data.map Int.natAbs by
          rw [← hShape x]; exact ofFn_getD_natAbs _]
      rw [← RawNDArray.l1Norm_eq_sum_map_natAbs]
      exact hC x
  | del pre x suf =>
      have hRewrite :
          (List.ofFn (n := shape.natProd) fun i =>
            ((RawNDArray.sumList ((pre ++ [x] ++ suf).map f) shape).data.getD i.val 0
            - (RawNDArray.sumList ((pre ++ suf).map f) shape).data.getD i.val 0
              ).natAbs)
          = List.ofFn (n := shape.natProd) fun i =>
              ((f x).data.getD i.val 0).natAbs := by
        apply congrArg List.ofFn; funext i
        have hi : i.val < shape.natProd := i.isLt
        have h := sumList_del_diff_natAbs_eq shape f hShape pre suf x i.val hi
        rw [show pre ++ [x] ++ suf = pre ++ (x :: suf) by simp]
        exact h
      rw [hRewrite]
      rw [show (List.ofFn (n := shape.natProd) fun i =>
              ((f x).data.getD i.val 0).natAbs)
            = (f x).data.map Int.natAbs by
          rw [← hShape x]; exact ofFn_getD_natAbs _]
      rw [← RawNDArray.l1Norm_eq_sum_map_natAbs]
      exact hC x

/-- Sensitivity of `sumList ∘ List.map f` under an EditPath. -/
private theorem sumList_dist_editPath_le {α : Type} (shape : List Nat)
    (f : α → RawNDArray Int)
    (hShape : ∀ z, (f z).data.length = shape.natProd)
    (C : Nat) (hC : ∀ z, (f z).l1Norm ≤ C)
    {l₁ l₂ : List α} {n : ℕ} (hpath : EditPath l₁ l₂ n) :
    Metric.l1IntList.dist
      (RawNDArray.sumList (l₁.map f) shape).data
      (RawNDArray.sumList (l₂.map f) shape).data ≤ n * C := by
  induction hpath with
  | refl => simp [Metric.l1IntList.dist_self]
  | @step l₁' l_mid l₂' n' hstep _hpath ih =>
      calc Metric.l1IntList.dist
              (RawNDArray.sumList (l₁'.map f) shape).data
              (RawNDArray.sumList (l₂'.map f) shape).data
          ≤ Metric.l1IntList.dist
              (RawNDArray.sumList (l₁'.map f) shape).data
              (RawNDArray.sumList (l_mid.map f) shape).data
          + Metric.l1IntList.dist
              (RawNDArray.sumList (l_mid.map f) shape).data
              (RawNDArray.sumList (l₂'.map f) shape).data :=
              Metric.l1IntList.dist_triangle _ _ _
        _ ≤ C + n' * C := Nat.add_le_add
              (sumList_dist_editStep_le shape f hShape C hC hstep) ih
        _ = (n' + 1) * C := by rw [Nat.add_mul]; omega

/-- Main sensitivity theorem: L1 distance of sumList outputs is bounded by
    LCS distance of the input lists times the per-row L1 bound. -/
theorem RawNDArray.sumList_dist_le_lcsDist {α : Type} (shape : List Nat)
    (f : α → RawNDArray Int)
    (hShape : ∀ z, (f z).data.length = shape.natProd)
    (C : Nat) (hC : ∀ z, (f z).l1Norm ≤ C)
    (l₁ l₂ : List α) :
    Metric.l1IntList.dist
      (RawNDArray.sumList (l₁.map f) shape).data
      (RawNDArray.sumList (l₂.map f) shape).data ≤ lcsDist l₁ l₂ * C :=
  sumList_dist_editPath_le shape f hShape C hC (lcsDist_spec l₁ l₂)

/-! ### L2 sensitivity chain -/

/-! ### L2-squared sensitivity

L2-squared distance between sumList outputs under a single EditStep is
bounded by `C * C` where `C * C` is the per-row L2-squared bound. The
proof mirrors `sumList_dist_editStep_le`: the per-coord diff is exactly
`±(f x).getD i 0`, so the squared sum is `(f x).l2NormSq ≤ C * C`. -/

private theorem sumList_l2Sq_dist_editStep_le {α : Type} (shape : List Nat)
    (f : α → RawNDArray Int)
    (hShape : ∀ z, (f z).data.length = shape.natProd)
    (C : Nat) (hC : ∀ z, (f z).l2NormSq ≤ C * C)
    {l₁ l₂ : List α} (hstep : EditStep l₁ l₂) :
    ListIntSqL2.dist
      (RawNDArray.sumList (l₁.map f) shape).data
      (RawNDArray.sumList (l₂.map f) shape).data ≤ C * C := by
  have hValid₁ : ∀ y ∈ l₁.map f, y.data.length = shape.natProd := by
    intro y hy; rcases List.mem_map.1 hy with ⟨z, _, rfl⟩; exact hShape z
  have hValid₂ : ∀ y ∈ l₂.map f, y.data.length = shape.natProd := by
    intro y hy; rcases List.mem_map.1 hy with ⟨z, _, rfl⟩; exact hShape z
  have hLen₁ := RawNDArray.sumList_data_length (l₁.map f) shape hValid₁
  have hLen₂ := RawNDArray.sumList_data_length (l₂.map f) shape hValid₂
  have hLEq : (RawNDArray.sumList (l₁.map f) shape).data.length
            = (RawNDArray.sumList (l₂.map f) shape).data.length := by
    rw [hLen₁, hLen₂]
  -- Convert ListIntSqL2.dist to the indexed sum form.
  rw [ListIntSqL2.dist_eq_sum_zipWith_sq _ _ hLEq]
  -- Rewrite zipWith over same-length lists as an ofFn-indexed sum.
  have hRewriteZip :
      List.zipWith (fun x y => (x - y).natAbs ^ 2)
          (RawNDArray.sumList (l₁.map f) shape).data
          (RawNDArray.sumList (l₂.map f) shape).data
        = List.ofFn (n := shape.natProd) fun i =>
            ((RawNDArray.sumList (l₁.map f) shape).data.getD i.val 0
             - (RawNDArray.sumList (l₂.map f) shape).data.getD i.val 0).natAbs ^ 2 := by
    apply List.ext_getElem
    · rw [List.length_zipWith, hLen₁, hLen₂, Nat.min_self, List.length_ofFn]
    · intro i hi₁ _
      rw [List.getElem_zipWith, List.getElem_ofFn]
      congr 1
      have hi : i < shape.natProd := by
        rw [List.length_zipWith, hLen₁, hLen₂, Nat.min_self] at hi₁; exact hi₁
      have h1 : i < (RawNDArray.sumList (l₁.map f) shape).data.length := by rw [hLen₁]; exact hi
      have h2 : i < (RawNDArray.sumList (l₂.map f) shape).data.length := by rw [hLen₂]; exact hi
      rw [List.getElem_eq_getD (h := h1), List.getElem_eq_getD (h := h2)]
  rw [hRewriteZip]
  -- Now sum is over i : Fin shape.natProd of squared natAbs diff.
  -- Apply the per-step ins/del per-coord identity.
  cases hstep with
  | ins pre x suf =>
      have hRewrite :
          (List.ofFn (n := shape.natProd) fun i =>
            ((RawNDArray.sumList ((pre ++ suf).map f) shape).data.getD i.val 0
            - (RawNDArray.sumList ((pre ++ [x] ++ suf).map f) shape).data.getD i.val 0
              ).natAbs ^ 2)
          = List.ofFn (n := shape.natProd) fun i =>
              ((f x).data.getD i.val 0).natAbs ^ 2 := by
        apply congrArg List.ofFn; funext i
        have hi : i.val < shape.natProd := i.isLt
        have h := sumList_ins_diff_natAbs_eq shape f hShape pre suf x i.val hi
        rw [show pre ++ [x] ++ suf = pre ++ (x :: suf) by simp]
        rw [h]
      rw [hRewrite]
      rw [show (List.ofFn (n := shape.natProd) fun i =>
              ((f x).data.getD i.val 0).natAbs ^ 2)
            = (f x).data.map (fun v => v.natAbs ^ 2) by
          rw [← hShape x]; exact ofFn_getD_natAbs_sq _]
      -- Convert (f x).data.map (·.natAbs^2).sum to (f x).l2NormSq.
      have h_l2 : ((f x).data.map (fun v => v.natAbs ^ 2)).sum = (f x).l2NormSq := by
        rw [RawNDArray.l2NormSq_eq_sum]
        congr 1
        apply List.map_congr_left
        intro a _; rw [sq]
      rw [h_l2]
      exact hC x
  | del pre x suf =>
      have hRewrite :
          (List.ofFn (n := shape.natProd) fun i =>
            ((RawNDArray.sumList ((pre ++ [x] ++ suf).map f) shape).data.getD i.val 0
            - (RawNDArray.sumList ((pre ++ suf).map f) shape).data.getD i.val 0
              ).natAbs ^ 2)
          = List.ofFn (n := shape.natProd) fun i =>
              ((f x).data.getD i.val 0).natAbs ^ 2 := by
        apply congrArg List.ofFn; funext i
        have hi : i.val < shape.natProd := i.isLt
        have h := sumList_del_diff_natAbs_eq shape f hShape pre suf x i.val hi
        rw [show pre ++ [x] ++ suf = pre ++ (x :: suf) by simp]
        rw [h]
      rw [hRewrite]
      rw [show (List.ofFn (n := shape.natProd) fun i =>
              ((f x).data.getD i.val 0).natAbs ^ 2)
            = (f x).data.map (fun v => v.natAbs ^ 2) by
          rw [← hShape x]; exact ofFn_getD_natAbs_sq _]
      have h_l2 : ((f x).data.map (fun v => v.natAbs ^ 2)).sum = (f x).l2NormSq := by
        rw [RawNDArray.l2NormSq_eq_sum]
        congr 1
        apply List.map_congr_left
        intro a _; rw [sq]
      rw [h_l2]
      exact hC x

/-! ### L2 EditPath sensitivity (witness construction)

The L2-squared distance has no triangle inequality (squared L2 is not a
metric), so simple inductive composition fails. Instead, we extract an
**explicit list of signed diff rows** witnessing the cumulative
difference between `sumList l₁` and `sumList l₂` over an EditPath of
length `n`. Each step contributes one row:
- `ins x` adds `f x` to `sumList l₂`, so the row is `-(f x)`
- `del x` removes `f x`, so the row is `+(f x)`

The squared L2 norm of each row equals `(f x).l2NormSq ≤ C * C`. The
final bound follows by coordinate-wise Cauchy-Schwarz on `n` terms.

This file defines the helpers; the witness extraction (`editPath_l2`)
and the closing bound (`sumList_l2Sq_dist_editPath_le`) live below the
negation helper section. -/

/-! ### Negation helper for Int-typed `RawNDArray`

`negNDArrayInt` is the cell-wise negation; used by the L2 EditPath
witness list (`ins` step contributes `-(f x)` as a row whose squared L2
norm equals `(f x).l2NormSq`). -/

/-- Cell-wise negation of an integer `RawNDArray`. -/
private def RawNDArray.negNDArrayInt (x : RawNDArray Int) : RawNDArray Int :=
  ⟨x.shape, x.data.map Neg.neg⟩

private theorem RawNDArray.negNDArrayInt_data_length (x : RawNDArray Int) :
    (RawNDArray.negNDArrayInt x).data.length = x.data.length := by
  show (x.data.map _).length = _; rw [List.length_map]

private theorem RawNDArray.negNDArrayInt_l2NormSq (x : RawNDArray Int) :
    (RawNDArray.negNDArrayInt x).l2NormSq = x.l2NormSq := by
  rw [RawNDArray.l2NormSq_eq_sum, RawNDArray.l2NormSq_eq_sum]
  show ((x.data.map Neg.neg).map (fun v => v.natAbs * v.natAbs)).sum
       = (x.data.map (fun v => v.natAbs * v.natAbs)).sum
  rw [List.map_map]
  congr 1
  apply List.map_congr_left
  intro a _
  show (-a).natAbs * (-a).natAbs = a.natAbs * a.natAbs
  rw [Int.natAbs_neg]

private theorem RawNDArray.negNDArrayInt_data_getD (x : RawNDArray Int) (i : Nat) :
    (RawNDArray.negNDArrayInt x).data.getD i 0 = -(x.data.getD i 0) := by
  show (x.data.map Neg.neg).getD i 0 = _
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD]
  rw [List.getElem?_map]
  cases x.data[i]? with
  | none => simp
  | some v => simp

/-- EditPath witness: for any `EditPath l₁ l₂ n`, there exists a list
    of `n` signed diff rows `vs` such that:
    1. each row has length `shape.natProd`;
    2. each row's `l2NormSq` equals `(f z).l2NormSq` for some element `z`;
    3. coordinate-wise, `(sumList l₁) - (sumList l₂)` equals
       `Σⱼ vs[j].data.getD i 0`.
    Proven by induction on the EditPath; each `ins`/`del` step prepends
    `negNDArrayInt (f x)` / `f x` to the rest. -/
private theorem editPath_l2_witness {α : Type} (shape : List Nat) (f : α → RawNDArray Int)
    (hShape : ∀ z, (f z).data.length = shape.natProd)
    {l₁ l₂ : List α} {n : Nat} (hpath : EditPath l₁ l₂ n) :
    ∃ vs : List (RawNDArray Int),
      vs.length = n ∧
      (∀ v ∈ vs, v.data.length = shape.natProd) ∧
      (∀ v ∈ vs, ∃ z : α, v.l2NormSq = (f z).l2NormSq) ∧
      ∀ i, i < shape.natProd →
        (RawNDArray.sumList (l₁.map f) shape).data.getD i 0
          - (RawNDArray.sumList (l₂.map f) shape).data.getD i 0
        = (vs.map (fun v => v.data.getD i 0)).sum := by
  induction hpath with
  | refl =>
      refine ⟨[], rfl, ?_, ?_, ?_⟩
      · intros _ h; cases h
      · intros _ h; cases h
      · intro i _; simp
  | step hstep _hrest ih =>
      obtain ⟨vs_rest, hLen, hDataLen, hL2, hSum⟩ := ih
      cases hstep with
      | ins pre x suf =>
          refine ⟨RawNDArray.negNDArrayInt (f x) :: vs_rest, ?_, ?_, ?_, ?_⟩
          · simp [hLen]
          · intros v hv
            rcases List.mem_cons.mp hv with rfl | hmem
            · rw [RawNDArray.negNDArrayInt_data_length]; exact hShape x
            · exact hDataLen v hmem
          · intros v hv
            rcases List.mem_cons.mp hv with rfl | hmem
            · exact ⟨x, RawNDArray.negNDArrayInt_l2NormSq _⟩
            · exact hL2 v hmem
          · intro i hi
            have h_step :
                (RawNDArray.sumList ((pre ++ suf).map f) shape).data.getD i 0
                  - (RawNDArray.sumList ((pre ++ [x] ++ suf).map f) shape).data.getD i 0
                  = -((f x).data.getD i 0) := by
              have h := sumList_ins_diff_signed_eq shape f hShape pre suf x i hi
              rw [show pre ++ [x] ++ suf = pre ++ (x :: suf) from by simp]
              exact h
            have h_rest := hSum i hi
            simp only [List.map_cons, List.sum_cons]
            rw [RawNDArray.negNDArrayInt_data_getD]
            linarith [h_step, h_rest]
      | del pre x suf =>
          refine ⟨f x :: vs_rest, ?_, ?_, ?_, ?_⟩
          · simp [hLen]
          · intros v hv
            rcases List.mem_cons.mp hv with rfl | hmem
            · exact hShape x
            · exact hDataLen v hmem
          · intros v hv
            rcases List.mem_cons.mp hv with rfl | hmem
            · exact ⟨x, rfl⟩
            · exact hL2 v hmem
          · intro i hi
            have h_step :
                (RawNDArray.sumList ((pre ++ [x] ++ suf).map f) shape).data.getD i 0
                  - (RawNDArray.sumList ((pre ++ suf).map f) shape).data.getD i 0
                  = (f x).data.getD i 0 := by
              have h := sumList_del_diff_signed_eq shape f hShape pre suf x i hi
              rw [show pre ++ [x] ++ suf = pre ++ (x :: suf) from by simp]
              exact h
            have h_rest := hSum i hi
            simp only [List.map_cons, List.sum_cons]
            linarith [h_step, h_rest]

/-! ### Aggregate Cauchy-Schwarz on `sumList`'s L2-squared norm

Per-coord ℕ Cauchy + Fubini sum-swap. -/

open Finset BigOperators in
private theorem RawNDArray.sumList_l2NormSq_le_card_mul_sum
    (shape : List Nat) (vs : List (RawNDArray Int))
    (hShape : ∀ v ∈ vs, v.data.length = shape.natProd) :
    (RawNDArray.sumList vs shape).l2NormSq
      ≤ vs.length * (vs.map RawNDArray.l2NormSq).sum := by
  have hLen : (RawNDArray.sumList vs shape).data.length = shape.natProd :=
    RawNDArray.sumList_data_length _ _ hShape
  have hDataOfFn :
      (RawNDArray.sumList vs shape).data
        = List.ofFn (n := shape.natProd) fun i : Fin shape.natProd =>
            (vs.map (fun (x : RawNDArray Int) => x.data.getD i.val 0)).sum := by
    apply List.ext_getElem (by rw [hLen, List.length_ofFn])
    intros i hi₁ _
    have hi : i < shape.natProd := by rw [hLen] at hi₁; exact hi₁
    rw [List.getElem_ofFn, List.getElem_eq_getD (h := by rw [hLen]; exact hi)]
    exact RawNDArray.sumList_data_getD vs shape hShape i hi
  rw [RawNDArray.l2NormSq_eq_sum, hDataOfFn, List.map_ofFn, List.sum_ofFn]
  have h_per_coord : ∀ i : Fin shape.natProd,
      ((vs.map (fun (x : RawNDArray Int) => x.data.getD i.val 0)).sum).natAbs *
      ((vs.map (fun (x : RawNDArray Int) => x.data.getD i.val 0)).sum).natAbs
      ≤ vs.length *
          (vs.map (fun (x : RawNDArray Int) =>
              (x.data.getD i.val 0).natAbs * (x.data.getD i.val 0).natAbs)).sum := by
    intro i
    -- natAbs triangle: (Σ xⱼ).natAbs ≤ Σ xⱼ.natAbs
    have h_tri :
        ((vs.map (fun (x : RawNDArray Int) => x.data.getD i.val 0)).sum).natAbs
          ≤ (vs.map (fun (x : RawNDArray Int) => (x.data.getD i.val 0).natAbs)).sum := by
      clear hShape hLen hDataOfFn
      induction vs with
      | nil => simp
      | cons hd tl ih =>
          simp only [List.map_cons, List.sum_cons]
          calc ((hd.data.getD i.val 0) + (tl.map (fun (x : RawNDArray Int) => x.data.getD i.val 0)).sum).natAbs
              ≤ (hd.data.getD i.val 0).natAbs +
                ((tl.map (fun (x : RawNDArray Int) => x.data.getD i.val 0)).sum).natAbs :=
                Int.natAbs_add_le _ _
            _ ≤ (hd.data.getD i.val 0).natAbs +
                (tl.map (fun (x : RawNDArray Int) => (x.data.getD i.val 0).natAbs)).sum := by
                  apply Nat.add_le_add_left
                  exact ih
    have h_sq : (((vs.map (fun (x : RawNDArray Int) => x.data.getD i.val 0)).sum).natAbs) ^ 2
                ≤ ((vs.map (fun (x : RawNDArray Int) => (x.data.getD i.val 0).natAbs)).sum) ^ 2 :=
      Nat.pow_le_pow_left h_tri 2
    have h_cauchy :=
      ListIntSqL2.sq_sum_le_length_mul_sum_sq_nat
        (vs.map (fun (x : RawNDArray Int) => (x.data.getD i.val 0).natAbs))
    rw [List.length_map, List.map_map] at h_cauchy
    have h_combined :
        ((vs.map (fun (x : RawNDArray Int) => x.data.getD i.val 0)).sum).natAbs ^ 2
          ≤ vs.length *
              (vs.map ((· ^ 2) ∘ fun (x : RawNDArray Int) =>
                  (x.data.getD i.val 0).natAbs)).sum := h_sq.trans h_cauchy
    rw [show ((vs.map (fun (x : RawNDArray Int) => x.data.getD i.val 0)).sum).natAbs *
              ((vs.map (fun (x : RawNDArray Int) => x.data.getD i.val 0)).sum).natAbs
            = ((vs.map (fun (x : RawNDArray Int) => x.data.getD i.val 0)).sum).natAbs ^ 2
            from by rw [sq]]
    rw [show vs.length *
              (vs.map (fun (x : RawNDArray Int) =>
                  (x.data.getD i.val 0).natAbs * (x.data.getD i.val 0).natAbs)).sum
            = vs.length *
              (vs.map ((· ^ 2) ∘ fun (x : RawNDArray Int) => (x.data.getD i.val 0).natAbs)).sum
            from by
            congr 1
            rw [show ((· ^ 2) ∘ fun (x : RawNDArray Int) => (x.data.getD i.val 0).natAbs)
                  = fun (x : RawNDArray Int) =>
                      (x.data.getD i.val 0).natAbs * (x.data.getD i.val 0).natAbs from by
                funext x; rw [Function.comp_apply, sq]]]
    exact h_combined
  calc ∑ i : Fin shape.natProd,
          ((vs.map (fun (x : RawNDArray Int) => x.data.getD i.val 0)).sum).natAbs *
          ((vs.map (fun (x : RawNDArray Int) => x.data.getD i.val 0)).sum).natAbs
      ≤ ∑ i : Fin shape.natProd,
          vs.length *
            (vs.map (fun (x : RawNDArray Int) =>
                (x.data.getD i.val 0).natAbs * (x.data.getD i.val 0).natAbs)).sum := by
          apply Finset.sum_le_sum; intros i _; exact h_per_coord i
    _ = vs.length *
          ∑ i : Fin shape.natProd,
            (vs.map (fun (x : RawNDArray Int) =>
                (x.data.getD i.val 0).natAbs * (x.data.getD i.val 0).natAbs)).sum := by
          rw [← Finset.mul_sum]
    _ = vs.length * (vs.map RawNDArray.l2NormSq).sum := by
          congr 1
          have h_outer :
              (vs.map RawNDArray.l2NormSq).sum
                = ∑ j : Fin vs.length, (vs.get j).l2NormSq := by
            conv_lhs =>
              rw [show vs = List.ofFn vs.get from (List.ofFn_get vs).symm,
                  List.map_ofFn]
            rw [List.sum_ofFn]
            rfl
          have h_inner : ∀ i : Fin shape.natProd,
              (vs.map (fun (x : RawNDArray Int) =>
                  (x.data.getD i.val 0).natAbs * (x.data.getD i.val 0).natAbs)).sum
                = ∑ j : Fin vs.length,
                    ((vs.get j).data.getD i.val 0).natAbs *
                    ((vs.get j).data.getD i.val 0).natAbs := by
            intro i
            conv_lhs =>
              rw [show vs = List.ofFn vs.get from (List.ofFn_get vs).symm,
                  List.map_ofFn]
            rw [List.sum_ofFn]
            rfl
          rw [h_outer]
          conv_lhs =>
            rw [show (fun i : Fin shape.natProd =>
                    (vs.map (fun (x : RawNDArray Int) =>
                        (x.data.getD i.val 0).natAbs * (x.data.getD i.val 0).natAbs)).sum)
                  = fun i : Fin shape.natProd =>
                    ∑ j : Fin vs.length,
                      ((vs.get j).data.getD i.val 0).natAbs *
                      ((vs.get j).data.getD i.val 0).natAbs from by
                  funext i; exact h_inner i]
          rw [Finset.sum_comm]
          apply Finset.sum_congr rfl
          intros j _
          rw [RawNDArray.l2NormSq_eq_sum]
          have hData_j : (vs.get j).data.length = shape.natProd :=
            hShape (vs.get j) (List.get_mem _ _)
          rw [show ((vs.get j).data.map (fun v => v.natAbs * v.natAbs))
                = List.ofFn (n := shape.natProd) (fun i : Fin shape.natProd =>
                    ((vs.get j).data.getD i.val 0).natAbs *
                    ((vs.get j).data.getD i.val 0).natAbs) from by
                rw [← hData_j]
                rw [show (fun i : Fin (vs.get j).data.length =>
                      ((vs.get j).data.getD i.val 0).natAbs *
                      ((vs.get j).data.getD i.val 0).natAbs)
                    = fun i => ((vs.get j).data.getD i.val 0).natAbs ^ 2 from by
                      funext i; rw [sq]]
                rw [ofFn_getD_natAbs_sq]
                apply List.map_congr_left
                intros a _; rw [sq]]
          rw [List.sum_ofFn]

/-! ### L2 EditPath sensitivity (the closing theorem)

Combine `editPath_l2_witness` with `sumList_l2NormSq_le_card_mul_sum`:
the witness's `vs` of length `n` (each with `l2NormSq ≤ C²`) produces
the cumulative diff between `sumList l₁` and `sumList l₂`; the aggregate
Cauchy bounds the diff's squared L2 norm by `n · Σⱼ ‖vⱼ‖² ≤ n · n · C²`.

The `ListIntSqL2.dist (sumList l₁).data (sumList l₂).data` equals
`l2NormSq (sumList of diffs)` via the witness's coord identity. -/

theorem RawNDArray.sumList_l2Sq_dist_editPath_le {α : Type}
    (shape : List Nat) (f : α → RawNDArray Int)
    (hShape : ∀ z, (f z).data.length = shape.natProd)
    (C : Nat) (hC : ∀ z, (f z).l2NormSq ≤ C * C)
    {l₁ l₂ : List α} {n : Nat} (hpath : EditPath l₁ l₂ n) :
    ListIntSqL2.dist
      (RawNDArray.sumList (l₁.map f) shape).data
      (RawNDArray.sumList (l₂.map f) shape).data
    ≤ (n * C) * (n * C) := by
  obtain ⟨vs, hLen, hDataLen, hL2, hSum⟩ := editPath_l2_witness shape f hShape hpath
  -- Step 1: convert ListIntSqL2.dist to `(sumList of signed diffs).l2NormSq`.
  -- Both sumList outputs have the same length (= shape.natProd).
  have hLen1 : (RawNDArray.sumList (l₁.map f) shape).data.length = shape.natProd := by
    apply RawNDArray.sumList_data_length
    intros y hy; rcases List.mem_map.1 hy with ⟨z, _, rfl⟩; exact hShape z
  have hLen2 : (RawNDArray.sumList (l₂.map f) shape).data.length = shape.natProd := by
    apply RawNDArray.sumList_data_length
    intros y hy; rcases List.mem_map.1 hy with ⟨z, _, rfl⟩; exact hShape z
  -- ListIntSqL2.dist via the equal-length zipWith form, then ofFn form, then
  -- swap to (sumList vs).l2NormSq using the witness's coord identity hSum.
  rw [ListIntSqL2.dist_eq_sum_zipWith_sq _ _ (by rw [hLen1, hLen2])]
  -- The zipWith equals an ofFn over Fin shape.natProd of squared diffs.
  -- Each coord diff equals (vs.map (·.data.getD i 0)).sum.
  have h_zipWith_eq :
      List.zipWith (fun x y => (x - y).natAbs ^ 2)
          (RawNDArray.sumList (l₁.map f) shape).data
          (RawNDArray.sumList (l₂.map f) shape).data
        = List.ofFn (n := shape.natProd) fun i : Fin shape.natProd =>
            ((vs.map (fun (v : RawNDArray Int) => v.data.getD i.val 0)).sum).natAbs ^ 2 := by
    apply List.ext_getElem
    · rw [List.length_zipWith, hLen1, hLen2, Nat.min_self, List.length_ofFn]
    · intros i hi₁ _
      rw [List.getElem_zipWith, List.getElem_ofFn]
      have hi : i < shape.natProd := by
        rw [List.length_zipWith, hLen1, hLen2, Nat.min_self] at hi₁; exact hi₁
      have h1 : i < (RawNDArray.sumList (l₁.map f) shape).data.length := by rw [hLen1]; exact hi
      have h2 : i < (RawNDArray.sumList (l₂.map f) shape).data.length := by rw [hLen2]; exact hi
      rw [List.getElem_eq_getD (h := h1), List.getElem_eq_getD (h := h2)]
      have h_step := hSum i hi
      rw [h_step]
  rw [h_zipWith_eq]
  have h_lhs_as_l2 :
      (List.ofFn (n := shape.natProd) fun i : Fin shape.natProd =>
          ((vs.map (fun (v : RawNDArray Int) => v.data.getD i.val 0)).sum).natAbs ^ 2).sum
        = (RawNDArray.sumList vs shape).l2NormSq := by
    rw [RawNDArray.l2NormSq_eq_sum]
    have hLen_vs : (RawNDArray.sumList vs shape).data.length = shape.natProd :=
      RawNDArray.sumList_data_length _ _ hDataLen
    have hDataOfFn :
        (RawNDArray.sumList vs shape).data
          = List.ofFn (n := shape.natProd) fun i : Fin shape.natProd =>
              (vs.map (fun (v : RawNDArray Int) => v.data.getD i.val 0)).sum := by
      apply List.ext_getElem (by rw [hLen_vs, List.length_ofFn])
      intros i hi₁ _
      have hi : i < shape.natProd := by rw [hLen_vs] at hi₁; exact hi₁
      rw [List.getElem_ofFn, List.getElem_eq_getD (h := by rw [hLen_vs]; exact hi)]
      exact RawNDArray.sumList_data_getD vs shape hDataLen i hi
    rw [hDataOfFn, List.map_ofFn]
    rw [show ((fun (v : Int) => v.natAbs * v.natAbs) ∘ fun i : Fin shape.natProd =>
              (vs.map (fun (v : RawNDArray Int) => v.data.getD i.val 0)).sum)
          = fun i : Fin shape.natProd =>
              ((vs.map (fun (v : RawNDArray Int) => v.data.getD i.val 0)).sum).natAbs ^ 2 from by
          funext i; rw [Function.comp_apply, sq]]
  rw [h_lhs_as_l2]
  -- Goal: (sumList vs shape).l2NormSq ≤ (n * C) * (n * C)
  -- Apply aggregate Cauchy: l2NormSq ≤ vs.length * Σ ‖vⱼ‖²
  have h_agg :=
    RawNDArray.sumList_l2NormSq_le_card_mul_sum shape vs hDataLen
  -- Then bound Σ ‖vⱼ‖² ≤ vs.length * (C * C) using hL2.
  have h_sum_bound :
      (vs.map RawNDArray.l2NormSq).sum ≤ vs.length * (C * C) := by
    -- Each vⱼ.l2NormSq = (f z).l2NormSq ≤ C * C for some z.
    have h_each : ∀ v ∈ vs, v.l2NormSq ≤ C * C := by
      intros v hv
      obtain ⟨z, hz⟩ := hL2 v hv
      rw [hz]; exact hC z
    calc (vs.map RawNDArray.l2NormSq).sum
        ≤ (vs.map (fun (_ : RawNDArray Int) => C * C)).sum := by
            apply List.sum_le_sum
            intros v hv
            exact h_each v hv
      _ = vs.length * (C * C) := by
          rw [List.map_const', List.sum_replicate, smul_eq_mul]
  calc (RawNDArray.sumList vs shape).l2NormSq
      ≤ vs.length * (vs.map RawNDArray.l2NormSq).sum := h_agg
    _ ≤ vs.length * (vs.length * (C * C)) := by
          apply Nat.mul_le_mul_left; exact h_sum_bound
    _ = (vs.length * C) * (vs.length * C) := by ring
    _ = (n * C) * (n * C) := by rw [hLen]

/-- LCS-distance form of `sumList_l2Sq_dist_editPath_le`. -/
theorem RawNDArray.sumList_l2Sq_dist_le_lcsDist {α : Type}
    (shape : List Nat) (f : α → RawNDArray Int)
    (hShape : ∀ z, (f z).data.length = shape.natProd)
    (C : Nat) (hC : ∀ z, (f z).l2NormSq ≤ C * C)
    (l₁ l₂ : List α) :
    ListIntSqL2.dist
      (RawNDArray.sumList (l₁.map f) shape).data
      (RawNDArray.sumList (l₂.map f) shape).data
    ≤ (lcsDist l₁ l₂ * C) * (lcsDist l₁ l₂ * C) :=
  RawNDArray.sumList_l2Sq_dist_editPath_le shape f hShape C hC (lcsDist_spec l₁ l₂)

/-! ### Outer-product per-record norm witness helpers

These lemmas are the structural bridge for private-private matmul
aggregate soundness. They keep the runtime question out of scope:
the helper is a pure flattened row-major outer-product spec. Both the
L1 and squared-L2 norms factor exactly across the two input records. -/

private theorem outerProduct_abs_row_sum_int64 (a : Int64) (ys : List Int64) :
    ((ys.map fun y => a.toInt * y.toInt).map Int.natAbs).sum =
      a.toInt.natAbs * (ys.map fun y => y.toInt.natAbs).sum := by
  induction ys with
  | nil => simp
  | cons y ys ih =>
      simp only [List.map_cons, List.sum_cons]
      rw [ih, Int.natAbs_mul]
      ring

private theorem outerProduct_abs_sum_int64 (xs ys : List Int64) :
    (((xs.flatMap fun x => ys.map fun y => x.toInt * y.toInt).map
        Int.natAbs).sum) =
      (xs.map fun x => x.toInt.natAbs).sum *
        (ys.map fun y => y.toInt.natAbs).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
      simp only [List.flatMap_cons, List.map_append, List.sum_append,
        List.map_cons, List.sum_cons]
      rw [outerProduct_abs_row_sum_int64 x ys, ih]
      ring

theorem RawNDArray.outerProductInt64AsInt_l1Norm_eq
    (D M : Nat) (x y : RawNDArray Int64) :
    (RawNDArray.outerProductInt64AsInt D M x y).l1Norm =
      (x.map Int64.toInt).l1Norm * (y.map Int64.toInt).l1Norm := by
  rw [RawNDArray.l1Norm_eq_sum_map_natAbs,
    RawNDArray.l1Norm_eq_sum_map_natAbs,
    RawNDArray.l1Norm_eq_sum_map_natAbs]
  unfold RawNDArray.outerProductInt64AsInt RawNDArray.map
  simpa [List.map_flatMap, List.map_map, Function.comp_def] using
    outerProduct_abs_sum_int64 x.data y.data

theorem RawNDArray.outerProductInt64AsInt_l1Norm_le
    {D M Cx Cy : Nat} {x y : RawNDArray Int64}
    (_hxLen : x.data.length = D)
    (_hyLen : y.data.length = M)
    (hx : RawNDArray.checkL1Le Cx x)
    (hy : RawNDArray.checkL1Le Cy y) :
    (RawNDArray.outerProductInt64AsInt D M x y).l1Norm ≤ Cx * Cy := by
  rw [RawNDArray.outerProductInt64AsInt_l1Norm_eq]
  exact Nat.mul_le_mul hx hy

theorem RawNDArray.outerProductInt64AsInt_data_length_and_l1Norm_le
    {D M Cx Cy : Nat} {x y : RawNDArray Int64}
    (hxLen : x.data.length = D)
    (hyLen : y.data.length = M)
    (hx : RawNDArray.checkL1Le Cx x)
    (hy : RawNDArray.checkL1Le Cy y) :
    (RawNDArray.outerProductInt64AsInt D M x y).data.length = [D, M].natProd ∧
      (RawNDArray.outerProductInt64AsInt D M x y).l1Norm ≤ Cx * Cy := by
  constructor
  · rw [RawNDArray.outerProductInt64AsInt_data_length hxLen hyLen]
    simp [List.natProd]
  · exact RawNDArray.outerProductInt64AsInt_l1Norm_le hxLen hyLen hx hy

private theorem outerProduct_sq_row_sum (a : Int) (ys : List Int) :
    ((ys.map fun y => a * y).map (fun v => v.natAbs * v.natAbs)).sum =
      (a.natAbs * a.natAbs) *
        (ys.map (fun y => y.natAbs * y.natAbs)).sum := by
  induction ys with
  | nil => simp
  | cons y ys ih =>
      simp only [List.map_cons, List.sum_cons]
      rw [ih, Int.natAbs_mul]
      ring

private theorem outerProduct_sq_sum (xs ys : List Int) :
    (((xs.flatMap fun x => ys.map fun y => x * y).map
        (fun v => v.natAbs * v.natAbs)).sum) =
      (xs.map (fun x => x.natAbs * x.natAbs)).sum *
        (ys.map (fun y => y.natAbs * y.natAbs)).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
      simp only [List.flatMap_cons, List.map_append, List.sum_append,
        List.map_cons, List.sum_cons]
      rw [outerProduct_sq_row_sum x ys, ih]
      ring

private theorem outerProduct_sq_row_sum_int64 (a : Int64) (ys : List Int64) :
    ((ys.map fun y => a.toInt * y.toInt).map
        (fun v => v.natAbs * v.natAbs)).sum =
      (a.toInt.natAbs * a.toInt.natAbs) *
        (ys.map (fun y => y.toInt.natAbs * y.toInt.natAbs)).sum := by
  simpa [List.map_map, Function.comp_def] using
    outerProduct_sq_row_sum a.toInt (ys.map Int64.toInt)

private theorem outerProduct_sq_sum_int64 (xs ys : List Int64) :
    (((xs.flatMap fun x => ys.map fun y => x.toInt * y.toInt).map
        (fun v => v.natAbs * v.natAbs)).sum) =
      (xs.map (fun x => x.toInt.natAbs * x.toInt.natAbs)).sum *
        (ys.map (fun y => y.toInt.natAbs * y.toInt.natAbs)).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
      simp only [List.flatMap_cons, List.map_append, List.sum_append,
        List.map_cons, List.sum_cons]
      rw [outerProduct_sq_row_sum_int64 x ys, ih]
      ring

theorem RawNDArray.outerProductInt64AsInt_l2NormSq_eq
    (D M : Nat) (x y : RawNDArray Int64) :
    (RawNDArray.outerProductInt64AsInt D M x y).l2NormSq =
      (x.map Int64.toInt).l2NormSq * (y.map Int64.toInt).l2NormSq := by
  rw [RawNDArray.l2NormSq_eq_sum, RawNDArray.l2NormSq_eq_sum,
    RawNDArray.l2NormSq_eq_sum]
  unfold RawNDArray.outerProductInt64AsInt RawNDArray.map
  simpa [List.map_flatMap, List.map_map, Function.comp_def] using
    outerProduct_sq_sum_int64 x.data y.data

theorem RawNDArray.outerProductInt64AsInt_l2NormSq_le
    {D M Cx Cy : Nat} {x y : RawNDArray Int64}
    (_hxLen : x.data.length = D)
    (_hyLen : y.data.length = M)
    (hx : RawNDArray.checkL2SqLe Cx x)
    (hy : RawNDArray.checkL2SqLe Cy y) :
    (RawNDArray.outerProductInt64AsInt D M x y).l2NormSq
      ≤ (Cx * Cy) * (Cx * Cy) := by
  rw [RawNDArray.outerProductInt64AsInt_l2NormSq_eq]
  calc (x.map Int64.toInt).l2NormSq * (y.map Int64.toInt).l2NormSq
      ≤ (Cx * Cx) * (Cy * Cy) := Nat.mul_le_mul hx hy
    _ = (Cx * Cy) * (Cx * Cy) := by ring

theorem RawNDArray.outerProductInt64AsInt_data_length_and_l2NormSq_le
    {D M Cx Cy : Nat} {x y : RawNDArray Int64}
    (hxLen : x.data.length = D)
    (hyLen : y.data.length = M)
    (hx : RawNDArray.checkL2SqLe Cx x)
    (hy : RawNDArray.checkL2SqLe Cy y) :
    (RawNDArray.outerProductInt64AsInt D M x y).data.length = [D, M].natProd ∧
      (RawNDArray.outerProductInt64AsInt D M x y).l2NormSq
        ≤ (Cx * Cy) * (Cx * Cy) := by
  constructor
  · rw [RawNDArray.outerProductInt64AsInt_data_length hxLen hyLen]
    simp [List.natProd]
  · exact RawNDArray.outerProductInt64AsInt_l2NormSq_le hxLen hyLen hx hy

/-- A zero-filled Int64 raw array satisfies every squared-L2 bound.
    This is useful for proof-only default wrappers used outside a
    shared-source support. -/
theorem RawNDArray.checkL2SqLe_zero_replicate
    (shape : List Nat) (n C : Nat) :
    RawNDArray.checkL2SqLe C
      ({ shape := shape, data := List.replicate n 0 } : RawNDArray Int64) := by
  unfold RawNDArray.checkL2SqLe RawNDArray.l2NormSq RawNDArray.map
  simp only [List.map_replicate]
  change List.foldl (fun (acc : Nat) (v : Int) => acc + v.natAbs * v.natAbs) 0
      (List.replicate n 0) ≤ C * C
  have hzero :
      List.foldl (fun (acc : Nat) (v : Int) => acc + v.natAbs * v.natAbs) 0
        (List.replicate n 0) = 0 := by
    induction n with
    | zero => simp
    | succ n ih => simp [List.replicate, ih]
  rw [hzero]
  exact Nat.zero_le _

/-- A zero-filled Int64 raw array satisfies every L1 bound. -/
theorem RawNDArray.checkL1Le_zero_replicate
    (shape : List Nat) (n C : Nat) :
    RawNDArray.checkL1Le C
      ({ shape := shape, data := List.replicate n 0 } : RawNDArray Int64) := by
  unfold RawNDArray.checkL1Le RawNDArray.l1Norm RawNDArray.map
  simp only [List.map_replicate]
  change List.foldl (fun (acc : Nat) (v : Int) => acc + v.natAbs) 0
      (List.replicate n 0) ≤ C
  have hzero :
      List.foldl (fun (acc : Nat) (v : Int) => acc + v.natAbs) 0
        (List.replicate n 0) = 0 := by
    induction n with
    | zero => simp
    | succ n ih => simp [List.replicate, ih]
  rw [hzero]
  exact Nat.zero_le _

theorem RawNDArray.sumList_outerProductInt64AsInt_l2Sq_dist_le_lcsDist
    {α : Type} {D M Cx Cy : Nat}
    (fx fy : α → RawNDArray Int64)
    (hLenX : ∀ z, (fx z).data.length = D)
    (hLenY : ∀ z, (fy z).data.length = M)
    (hL2X : ∀ z, RawNDArray.checkL2SqLe Cx (fx z))
    (hL2Y : ∀ z, RawNDArray.checkL2SqLe Cy (fy z))
    (xs ys : List α) :
    ListIntSqL2.dist
      (RawNDArray.sumList
        (xs.map fun z => RawNDArray.outerProductInt64AsInt D M (fx z) (fy z))
        [D, M]).data
      (RawNDArray.sumList
        (ys.map fun z => RawNDArray.outerProductInt64AsInt D M (fx z) (fy z))
        [D, M]).data
      ≤ (lcsDist xs ys * (Cx * Cy)) * (lcsDist xs ys * (Cx * Cy)) := by
  let f : α → RawNDArray Int :=
    fun z => RawNDArray.outerProductInt64AsInt D M (fx z) (fy z)
  exact
    RawNDArray.sumList_l2Sq_dist_le_lcsDist
      [D, M] f
      (fun z => by
        change (RawNDArray.outerProductInt64AsInt D M (fx z) (fy z)).data.length =
          [D, M].natProd
        exact (RawNDArray.outerProductInt64AsInt_data_length_and_l2NormSq_le
          (hLenX z) (hLenY z) (hL2X z) (hL2Y z)).1)
      (Cx * Cy)
      (fun z => by
        change (RawNDArray.outerProductInt64AsInt D M (fx z) (fy z)).l2NormSq ≤
          (Cx * Cy) * (Cx * Cy)
        exact (RawNDArray.outerProductInt64AsInt_data_length_and_l2NormSq_le
          (hLenX z) (hLenY z) (hL2X z) (hL2Y z)).2)
      xs ys

theorem RawNDArray.sumList_outerProductInt64AsInt_l1_dist_le_lcsDist
    {α : Type} {D M Cx Cy : Nat}
    (fx fy : α → RawNDArray Int64)
    (hLenX : ∀ z, (fx z).data.length = D)
    (hLenY : ∀ z, (fy z).data.length = M)
    (hL1X : ∀ z, RawNDArray.checkL1Le Cx (fx z))
    (hL1Y : ∀ z, RawNDArray.checkL1Le Cy (fy z))
    (xs ys : List α) :
    Metric.l1IntList.dist
      (RawNDArray.sumList
        (xs.map fun z => RawNDArray.outerProductInt64AsInt D M (fx z) (fy z))
        [D, M]).data
      (RawNDArray.sumList
        (ys.map fun z => RawNDArray.outerProductInt64AsInt D M (fx z) (fy z))
        [D, M]).data
      ≤ lcsDist xs ys * (Cx * Cy) := by
  let f : α → RawNDArray Int :=
    fun z => RawNDArray.outerProductInt64AsInt D M (fx z) (fy z)
  exact
    RawNDArray.sumList_dist_le_lcsDist
      [D, M] f
      (fun z => by
        change (RawNDArray.outerProductInt64AsInt D M (fx z) (fy z)).data.length =
          [D, M].natProd
        exact (RawNDArray.outerProductInt64AsInt_data_length_and_l1Norm_le
          (hLenX z) (hLenY z) (hL1X z) (hL1Y z)).1)
      (Cx * Cy)
      (fun z => by
        change (RawNDArray.outerProductInt64AsInt D M (fx z) (fy z)).l1Norm ≤
          Cx * Cy
        exact (RawNDArray.outerProductInt64AsInt_data_length_and_l1Norm_le
          (hLenX z) (hLenY z) (hL1X z) (hL1Y z)).2)
      xs ys


/-! ### sumColumnsInt64 heavy theorems (Item 17 final cleanup) -/

/-- Item 5.A bridge: the Int64 `sumColumnsInt64` (axis-0 reduction)
    agrees with the math-view `sumList` over the same `intView`-lifted
    rows, provided every per-cell value is bounded by `B` and
    `splitAxis0.length * B` fits in `Int64.maxValue.toInt.natAbs`.
    This bridges the fixed-width Int64 reduction to the math spec used
    by `sumList_dist_le_lcsDist`, giving the L1 bound at the rule
    layer. -/
theorem RawNDArray.sumColumnsInt64_intView_data_eq
    {x : RawNDArray Int64} {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner)
    (h_valid : x.Valid)
    (B : Nat)
    (h_perCell : ∀ row ∈ x.splitAxis0, ∀ c ∈ row.data, c.toInt.natAbs ≤ B)
    (h_overflow : x.splitAxis0.length * B ≤ Int64.maxValue.toInt.natAbs) :
    (RawNDArray.sumColumnsInt64 x).data.map Int64.toInt =
      (RawNDArray.sumList (x.splitAxis0.map RawNDArray.intView) inner).data := by
  -- Unfold sumColumnsInt64 with the shape decomposition.
  show ((RawNDArray.sumColumnsInt64 x).data).map Int64.toInt = _
  unfold RawNDArray.sumColumnsInt64 RawNDArray.sumColumnsInt64Model
  rw [hshape]
  -- Apply the foldl aux bridge to commute toInt past the Int64 foldl.
  rw [List.foldl_zipWith_Int64_add_map_toInt_aux
        (init := List.replicate inner.natProd 0)
        (rows := x.splitAxis0.map RawNDArray.data)
        (Binit := 0) (B := B)]
  · -- After the bridge, normalize `(replicate _ 0).map toInt = replicate _ 0`
    -- and push both sides into `foldl` over `x.splitAxis0` via `List.foldl_map`.
    have h_replicate_map :
        (List.replicate inner.natProd (0 : Int64)).map Int64.toInt =
          List.replicate inner.natProd (0 : Int) := by
      rw [List.map_replicate]; rfl
    rw [h_replicate_map]
    -- LHS becomes foldl over x.splitAxis0 via List.foldl_map applied to splitAxis0.map data.
    rw [show (x.splitAxis0.map RawNDArray.data).foldl
          (fun acc row => acc.zipWith (· + ·) (row.map Int64.toInt))
          (List.replicate inner.natProd (0 : Int)) =
        x.splitAxis0.foldl
          (fun acc (r : RawNDArray Int64) =>
            acc.zipWith (· + ·) (r.data.map Int64.toInt))
          (List.replicate inner.natProd (0 : Int)) from List.foldl_map]
    -- RHS sumList unfolds to foldl over splitAxis0.map intView, then foldl_map again.
    show _ = ((x.splitAxis0.map RawNDArray.intView).foldl
              (fun acc r => acc.zipWith (· + ·) r.data)
              (List.replicate inner.natProd (0 : Int)) : List Int)
    rw [show (x.splitAxis0.map RawNDArray.intView).foldl
          (fun acc r => acc.zipWith (· + ·) r.data)
          (List.replicate inner.natProd (0 : Int)) =
        x.splitAxis0.foldl
          (fun acc (r : RawNDArray Int64) =>
            acc.zipWith (· + ·) (RawNDArray.intView r).data)
          (List.replicate inner.natProd (0 : Int)) from List.foldl_map]
    -- (intView r).data = r.data.map Int64.toInt by definition of map.
    rfl
  · -- h_init_bound: init = replicate 0, each cell has natAbs = 0 ≤ 0
    intro c hc
    rw [List.mem_replicate] at hc
    rcases hc with ⟨_, rfl⟩
    simp
  · -- h_rows_len: every row of splitAxis0 has data.length = inner.natProd = init.length
    intro row hrow_in
    rw [List.mem_map] at hrow_in
    obtain ⟨row0, hrow0, rfl⟩ := hrow_in
    rw [List.length_replicate]
    exact RawNDArray.splitAxis0_row_data_length hshape h_valid row0 hrow0
  · -- h_row_bound: each cell of each row.data has natAbs ≤ B (from h_perCell)
    intro row hrow_in c hc
    rw [List.mem_map] at hrow_in
    obtain ⟨row0, hrow0, rfl⟩ := hrow_in
    exact h_perCell row0 hrow0 c hc
  · -- h_total: 0 + (splitAxis0.map data).length * B ≤ Int64.max.natAbs
    rw [List.length_map]; omega

/-- Cell-wise Linf bound for `sumColumnsInt64`: if every input row
    cell has `|cell.toInt| ≤ B`, the output column-sums have
    `|cell.toInt| ≤ splitAxis0.length * B`. Bridges through the
    Int math view via `sumColumnsInt64_intView_data_eq`. -/
theorem RawNDArray.sumColumnsInt64_cell_natAbs_le
    {x : RawNDArray Int64} {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner)
    (h_valid : x.Valid)
    (B : Nat)
    (h_perCell : ∀ row ∈ x.splitAxis0, ∀ c ∈ row.data, c.toInt.natAbs ≤ B)
    (h_overflow : x.splitAxis0.length * B ≤ Int64.maxValue.toInt.natAbs) :
    ∀ c ∈ (RawNDArray.sumColumnsInt64 x).data,
        c.toInt.natAbs ≤ x.splitAxis0.length * B := by
  intro c hc
  -- Bridge to math view: (sumColumnsInt64 x).data.map .toInt = (sumList ...).data
  have hBridge := RawNDArray.sumColumnsInt64_intView_data_eq
                    hshape h_valid B h_perCell h_overflow
  -- The mapped cell `c.toInt` is in (sumColumnsInt64 x).data.map .toInt
  have hcMapped : c.toInt ∈ (RawNDArray.sumColumnsInt64 x).data.map Int64.toInt := by
    rw [List.mem_map]
    exact ⟨c, hc, rfl⟩
  rw [hBridge] at hcMapped
  -- Now use the math-view sumList lemma.
  have hIntViewLen : ∀ x_iv ∈ x.splitAxis0.map RawNDArray.intView,
      x_iv.data.length = inner.natProd := by
    intro x_iv h_iv
    rw [List.mem_map] at h_iv
    obtain ⟨row, hrow, rfl⟩ := h_iv
    rw [RawNDArray.intView_data_length]
    exact RawNDArray.splitAxis0_row_data_length hshape h_valid row hrow
  have hIntViewCells : ∀ x_iv ∈ x.splitAxis0.map RawNDArray.intView,
      ∀ d ∈ x_iv.data, d.natAbs ≤ B := by
    intro x_iv h_iv d hd
    rw [List.mem_map] at h_iv
    obtain ⟨row, hrow, rfl⟩ := h_iv
    -- (intView row).data = row.data.map Int64.toInt
    show d.natAbs ≤ B
    have : d ∈ row.data.map Int64.toInt := hd
    rw [List.mem_map] at this
    obtain ⟨cell, hcell, rfl⟩ := this
    exact h_perCell row hrow cell hcell
  have hLin := RawNDArray.sumList_cell_natAbs_le
                  (xs := x.splitAxis0.map RawNDArray.intView) (shape := inner)
                  hIntViewLen B hIntViewCells c.toInt hcMapped
  rw [List.length_map] at hLin
  exact hLin

/-! ### L1/L2 ClipInt64 native↔math equivalence + clip companions (Item 17 final cleanup) -/

/-! ### Native ⇔ math-view equivalence

Step 1 of the equivalence chain — `sumIntCells (absInt64 x)` equals
`(intView.l1Norm x : Int)` under the per-cell guard
`∀ v ∈ x.data, v.toInt.natAbs < 2^63` (i.e. no `Int64.minValue`).
The proof reduces both sides to a single foldl over `x.data` via
`List.foldl_map`, then equates summands cell-by-cell using
`Int64.toInt_ofInt_of_in_range` on the bounded `natAbs` value.

Steps 2 (per-cell `Int.tdiv` ≡ nonneg `//` composition) and 3 (branch
consistency feeding into the full `l1ClipInt64 = l1ClipInt64Native`
equality) remain follow-up work. -/

private theorem RawNDArray.cell_roundtrip_natAbs
    {v : Int64} (h : v.toInt.natAbs < 2 ^ 63) :
    (Int64.ofInt (v.toInt.natAbs : Int)).toInt = (v.toInt.natAbs : Int) := by
  apply Int64.toInt_ofInt_of_in_range
  · -- minValue.toInt ≤ natAbs (since natAbs ≥ 0 ≥ -2^63)
    have hmin : Int64.minValue.toInt = -2 ^ 63 := Int64.toInt_minValue
    rw [hmin]
    have hpos : (0 : Int) ≤ (v.toInt.natAbs : Int) := Int.natCast_nonneg _
    have hp : (-2 ^ 63 : Int) ≤ 0 := by decide
    omega
  · -- natAbs ≤ maxValue.toInt = 2^63 - 1
    have hmax : Int64.maxValue.toInt = 2 ^ 63 - 1 := Int64.toInt_maxValue
    rw [hmax]
    have hh : v.toInt.natAbs ≤ 2 ^ 63 - 1 := Nat.le_sub_one_of_lt h
    have : ((v.toInt.natAbs : Int)) ≤ ((2 ^ 63 - 1 : Nat) : Int) :=
      Int.ofNat_le.mpr hh
    have hpow : ((2 ^ 63 - 1 : Nat) : Int) = (2 ^ 63 : Int) - 1 := by decide
    rw [hpow] at this
    exact this

theorem RawNDArray.sumIntCells_absInt64_eq_intView_l1Norm
    (x : RawNDArray Int64)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63) :
    RawNDArray.sumIntCells (RawNDArray.absInt64 x)
      = (x.intView.l1Norm : Int) := by
  -- Reduce both sides to foldls over x.data via List.foldl_map.
  show ((x.data.map (fun v => Int64.ofInt (v.toInt.natAbs : Int))).foldl
          (fun acc v => acc + v.toInt) 0 : Int)
    = (((x.data.map Int64.toInt).foldl (fun acc v => acc + v.natAbs) 0 : Nat) : Int)
  rw [List.foldl_map, List.foldl_map]
  -- Goal: foldl (fun acc v => acc + (Int64.ofInt v.toInt.natAbs).toInt) 0 x.data
  --     = (foldl (fun acc v => acc + (Int64.toInt v).natAbs) 0 x.data : Int)
  suffices h : ∀ (xs : List Int64) (acc0 : Nat),
      (∀ v ∈ xs, v.toInt.natAbs < 2 ^ 63) →
      List.foldl (fun acc v => acc + (Int64.ofInt (v.toInt.natAbs : Int)).toInt)
          (acc0 : Int) xs
        = ((List.foldl (fun acc v => acc + v.toInt.natAbs) acc0 xs : Nat) : Int) by
    exact h x.data 0 hStrict
  intro xs
  induction xs with
  | nil => intros; simp
  | cons head tail ih =>
      intro acc0 hAll
      have hHead : head.toInt.natAbs < 2 ^ 63 := hAll head (by simp)
      have hTail : ∀ v ∈ tail, v.toInt.natAbs < 2 ^ 63 := fun v hv =>
        hAll v (by simp [hv])
      simp only [List.foldl_cons]
      rw [RawNDArray.cell_roundtrip_natAbs hHead]
      -- New accumulator on LHS: (acc0 : Int) + (head.toInt.natAbs : Int)
      --   = ((acc0 + head.toInt.natAbs : Nat) : Int)
      have hAccCast : ((acc0 : Int) + (head.toInt.natAbs : Int))
                    = ((acc0 + head.toInt.natAbs : Nat) : Int) := by
        push_cast; ring
      rw [hAccCast]
      exact ih (acc0 + head.toInt.natAbs) hTail

/-- Step 2 of the Native ⇔ math-view equivalence: per-cell, the math
    formula `Int.tdiv (v.toInt * C) norm` agrees with the sign-restored
    nonneg floor division `sign(v) * Int.tdiv (v.toInt.natAbs * C) norm`
    when `C ≥ 0` (rule guard provides this implicitly via `C : Nat`).
    Truncation toward zero respects sign, so the signed/unsigned split
    matches buffer-by-buffer.

    The `sign` here is the Int sign as encoded by the `signInt64` raw
    primitive (`+1`/`0`/`-1` as Int64 mirroring `np.sign`). -/
private theorem RawNDArray.cell_tdiv_sign_decomp
    (v : Int64) (C : Nat) (norm : Int) :
    Int.tdiv (v.toInt * (C : Int)) norm =
      (if v.toInt > 0 then (1 : Int)
       else if v.toInt < 0 then (-1 : Int)
       else 0)
      * Int.tdiv ((v.toInt.natAbs : Int) * (C : Int)) norm := by
  set vi : Int := v.toInt with hvi
  -- Cache the magnitude as a separate Int term so substitutions don't
  -- duplicate `.natAbs` re-application.
  set mag : Int := (v.toInt.natAbs : Int) with hmag
  rcases lt_trichotomy vi 0 with hneg | hzero | hpos
  · -- negative: tdiv(v * C, norm) = -tdiv(|v| * C, norm), and sign = -1
    have hsign : ¬(vi > 0) ∧ vi < 0 := ⟨not_lt_of_gt hneg, hneg⟩
    rw [if_neg hsign.1, if_pos hsign.2]
    -- vi = -mag for negative vi
    have hv_eq : vi = -mag := by
      have habs : mag = -vi := by
        rw [hmag, hvi]
        rw [show v.toInt = (v.toInt : Int) from rfl]
        have : (v.toInt.natAbs : Int) = -v.toInt :=
          (Int.abs_eq_natAbs v.toInt) ▸ abs_of_neg (by exact hneg)
        exact this
      omega
    rw [hv_eq]
    rw [show ((-mag) * (C : Int)) = -(mag * (C : Int)) from by ring]
    rw [Int.neg_tdiv]
    ring
  · -- zero: both sides = 0
    have hnz1 : ¬(vi > 0) := by omega
    have hnz2 : ¬(vi < 0) := by omega
    rw [if_neg hnz1, if_neg hnz2]
    rw [hzero]
    simp
  · -- positive: tdiv(v * C, norm) directly, sign = 1
    rw [if_pos hpos]
    -- vi = mag for positive vi
    have hv_eq : vi = mag := by
      have : (v.toInt.natAbs : Int) = v.toInt :=
        Int.natAbs_of_nonneg (le_of_lt (hvi ▸ hpos))
      rw [hvi, hmag]
      exact this.symm
    rw [hv_eq]
    ring

/-! ### Then-branch case of the full equivalence

When the math L1 norm fits inside `C` (no scaling needed), the
`l1ClipInt64` reduces structurally to `x` because the `Int64.ofInt ∘
Int64.toInt` round-trip on each cell is identity (Lean core's
`Int64.ofInt_toInt`). -/

/-- Then-branch closure: under `intView.l1Norm ≤ C`, `l1ClipInt64`
    returns its argument unchanged. After Target 2 step 3 boundary
    retirement, the composition body's `if norm ≤ C then x else _`
    branch realizes this directly; the proof reuses Lemma 1 to bridge
    `sumIntCells (absInt64 x)` and `intView.l1Norm`. -/
theorem RawNDArray.l1ClipInt64_eq_of_norm_le {C : Nat} (x : RawNDArray Int64)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (h : x.intView.l1Norm ≤ C) : x.l1ClipInt64 C = x := by
  show (let absX := RawNDArray.absInt64 x
        let norm := RawNDArray.sumIntCells absX
        if norm ≤ (C : Int) then x else _) = x
  have hSum := RawNDArray.sumIntCells_absInt64_eq_intView_l1Norm x hStrict
  simp only [hSum]
  rw [if_pos (by exact_mod_cast h : (x.intView.l1Norm : Int) ≤ (C : Int))]

/-- Then-branch of the intView-level equivalence: under
    `intView.l1Norm ≤ C`, `(l1ClipInt64Native C x).intView = x.intView`,
    which equals `x.intView.l1Clip C` since `l1Clip` returns its input
    when the norm fits. -/
theorem RawNDArray.l1ClipInt64Native_intView_eq_of_norm_le
    {C : Nat} (x : RawNDArray Int64)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (h : x.intView.l1Norm ≤ C) :
    (x.l1ClipInt64Native C).intView = x.intView.l1Clip C := by
  -- Sum/norm equality from Lemma 1
  have hSum : RawNDArray.sumIntCells (RawNDArray.absInt64 x)
            = (x.intView.l1Norm : Int) :=
    RawNDArray.sumIntCells_absInt64_eq_intView_l1Norm x hStrict
  -- The native form reduces to `x` in the then-branch
  have hNative : x.l1ClipInt64Native C = x := by
    show (let absX := RawNDArray.absInt64 x
          let norm := RawNDArray.sumIntCells absX
          if norm ≤ (C : Int) then x else _) = x
    simp only [hSum]
    rw [if_pos (by exact_mod_cast h : (x.intView.l1Norm : Int) ≤ (C : Int))]
  rw [hNative]
  -- Goal: x.intView = x.intView.l1Clip C
  unfold RawNDArray.l1Clip
  rw [if_pos h]

/-- The math view of `absInt64 x` is the cell-wise `v.toInt.natAbs`
    list, provided no cell is `Int64.minValue` (`hStrict`). The
    `Int64.ofInt`/`Int64.toInt` round-trip on bounded `natAbs` values
    is identity per `cell_roundtrip_natAbs`. -/
theorem RawNDArray.absInt64_intView_data (x : RawNDArray Int64)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63) :
    (RawNDArray.absInt64 x).intView.data
      = x.data.map (fun v => (v.toInt.natAbs : Int)) := by
  show ((x.data.map (fun v => Int64.ofInt (v.toInt.natAbs : Int))).map
          Int64.toInt)
       = x.data.map (fun v => (v.toInt.natAbs : Int))
  rw [List.map_map]
  apply List.map_congr_left
  intro v hv
  exact RawNDArray.cell_roundtrip_natAbs (hStrict v hv)

/-- Per-cell `Int64.ofInt`/`toInt` round-trip for the
    `v.toInt.natAbs * C` intermediate, under the B·C overflow guard.
    Used to thread the `mulScalarIntInt64` step through the intView
    in the else-branch per-cell match. -/
private theorem RawNDArray.cell_roundtrip_natAbs_mul
    {v : Int64} {C : Nat}
    (hBC : v.toInt.natAbs * C < 2 ^ 63) :
    (Int64.ofInt ((v.toInt.natAbs : Int) * (C : Int))).toInt
      = (v.toInt.natAbs : Int) * (C : Int) := by
  apply Int64.toInt_ofInt_of_in_range
  · -- minValue.toInt ≤ natAbs * C
    have hmin : Int64.minValue.toInt = -2 ^ 63 := Int64.toInt_minValue
    rw [hmin]
    have h_prod_nonneg : (0 : Int) ≤ (v.toInt.natAbs : Int) * (C : Int) := by
      have h_nat : (0 : Nat) ≤ v.toInt.natAbs * C := Nat.zero_le _
      have : ((v.toInt.natAbs * C : Nat) : Int) = (v.toInt.natAbs : Int) * (C : Int) := by
        push_cast; ring
      rw [← this]
      exact Int.natCast_nonneg _
    have hp : (-2 ^ 63 : Int) ≤ 0 := by decide
    omega
  · -- natAbs * C ≤ maxValue.toInt = 2^63 - 1
    have hmax : Int64.maxValue.toInt = 2 ^ 63 - 1 := Int64.toInt_maxValue
    rw [hmax]
    have h_prod_bound : v.toInt.natAbs * C ≤ 2 ^ 63 - 1 :=
      Nat.le_sub_one_of_lt hBC
    have hcast : ((v.toInt.natAbs * C : Nat) : Int) ≤ ((2 ^ 63 - 1 : Nat) : Int) :=
      Int.ofNat_le.mpr h_prod_bound
    have hexp : ((v.toInt.natAbs * C : Nat) : Int)
              = (v.toInt.natAbs : Int) * (C : Int) := by push_cast; ring
    have hpow : ((2 ^ 63 - 1 : Nat) : Int) = (2 ^ 63 : Int) - 1 := by decide
    rw [hexp, hpow] at hcast
    exact hcast

/-- Combined per-cell simplification: the inner
    `Int64.ofInt ((Int64.ofInt v.toInt.natAbs).toInt * C)` round-trips
    to `Int64.ofInt (v.toInt.natAbs * C)` under both round-trip guards
    (`hStrict` for the abs step, `hBC` for the multiply step). -/
theorem RawNDArray.cell_inner_natAbs_mul_simp
    {v : Int64} {C : Nat}
    (hStrict : v.toInt.natAbs < 2 ^ 63)
    (hBC : v.toInt.natAbs * C < 2 ^ 63) :
    (Int64.ofInt ((Int64.ofInt (v.toInt.natAbs : Int)).toInt * (C : Int))).toInt
      = (v.toInt.natAbs : Int) * (C : Int) := by
  rw [RawNDArray.cell_roundtrip_natAbs hStrict]
  exact RawNDArray.cell_roundtrip_natAbs_mul hBC

/-- Int64-level form of the inner simplification: under `hStrict`, the
    composition reduces to a direct `Int64.ofInt (natAbs * C)` (without
    the nested round-trip). Useful as a structural rewrite before
    further reasoning. -/
theorem RawNDArray.cell_inner_natAbs_mul_int64
    {v : Int64} {C : Nat}
    (hStrict : v.toInt.natAbs < 2 ^ 63) :
    Int64.ofInt ((Int64.ofInt (v.toInt.natAbs : Int)).toInt * (C : Int))
      = Int64.ofInt ((v.toInt.natAbs : Int) * (C : Int)) := by
  rw [RawNDArray.cell_roundtrip_natAbs hStrict]

/-- Int.tdiv on nonneg Nat-cast operands equals the Nat-cast of Nat
    division. Used to lift the Nat-level `cell_natDiv_le_C` bound to
    the Int-level statement needed by the Int64 round-trip. -/
theorem RawNDArray.tdiv_natCast_natCast (a b : Nat) :
    Int.tdiv (a : Int) (b : Int) = ((a / b : Nat) : Int) := by
  -- For nonneg numerator, Int.tdiv = Int.ediv. And Int.natCast_ediv gives the ofNat lift.
  rcases Nat.eq_zero_or_pos b with hb | hb
  · subst hb; simp [Int.tdiv_zero, Nat.div_zero]
  · -- For nonneg numerator and pos divisor, Int.tdiv = Int.ediv
    have hNN : (0 : Int) ≤ (a : Int) := Int.natCast_nonneg _
    rw [Int.tdiv_eq_ediv_of_nonneg hNN]
    exact_mod_cast (rfl : a / b = a / b)

/-- The floor-div quotient is nonneg (both numerator and denominator
    are nonneg in our use case). Combined with `cell_tdiv_le_C_int`,
    this gives `0 ≤ q ≤ C` for the Int64 round-trip range. -/
theorem RawNDArray.cell_tdiv_nonneg
    (v : Int64) (C : Nat) (norm : Nat) :
    (0 : Int) ≤ Int.tdiv ((v.toInt.natAbs : Int) * (C : Int)) (norm : Int) := by
  -- Both operands are nonneg Nat-cast values; tdiv = ediv ≥ 0
  rcases Nat.eq_zero_or_pos norm with hN | hN
  · subst hN
    show (0 : Int) ≤ Int.tdiv _ ((0 : Nat) : Int)
    simp [Int.tdiv_zero]
  · have hNN : (0 : Int) ≤ ((v.toInt.natAbs : Int) * (C : Int)) := by
      have : (0 : Int) ≤ ((v.toInt.natAbs * C : Nat) : Int) := Int.natCast_nonneg _
      have heq : ((v.toInt.natAbs * C : Nat) : Int) = (v.toInt.natAbs : Int) * (C : Int) := by
        push_cast; ring
      omega
    rw [Int.tdiv_eq_ediv_of_nonneg hNN]
    exact Int.ediv_nonneg hNN (by exact_mod_cast Nat.zero_le _)

/-- Element-≤-sum for Nat lists (local copy; the file-private
    `nat_single_le_sum` is defined later in the file). -/
private theorem RawNDArray.nat_mem_le_sum
    (n : Nat) : ∀ (xs : List Nat), n ∈ xs → n ≤ xs.sum
  | [], h => (List.not_mem_nil h).elim
  | hd :: tl, h => by
      rw [List.sum_cons]
      rcases List.mem_cons.mp h with rfl | hMem'
      · omega
      · have := RawNDArray.nat_mem_le_sum n tl hMem'; omega

/-- Each cell's `natAbs` is bounded by the array's L1 norm.
    Follows from `l1Norm_eq_sum_map_natAbs` plus `nat_mem_le_sum`. -/
theorem RawNDArray.cell_natAbs_le_intView_l1Norm
    (x : RawNDArray Int64) (v : Int64) (hv : v ∈ x.data) :
    v.toInt.natAbs ≤ x.intView.l1Norm := by
  rw [RawNDArray.l1Norm_eq_sum_map_natAbs]
  apply RawNDArray.nat_mem_le_sum
  -- Show v.toInt.natAbs ∈ (intView.data.map natAbs)
  show v.toInt.natAbs ∈
      ((x.data.map Int64.toInt).map (fun z => z.natAbs))
  refine List.mem_map.mpr ⟨v.toInt, ?_, rfl⟩
  exact List.mem_map.mpr ⟨v, hv, rfl⟩

/-- The inner floor-div quotient at the Nat level:
    `(v.toInt.natAbs * C) / l1Norm ≤ C` via `Nat.div_le_div_right`
    using `cell_natAbs_le_intView_l1Norm` for monotonicity. -/
theorem RawNDArray.cell_natDiv_le_C
    (x : RawNDArray Int64) (C : Nat) (v : Int64) (hv : v ∈ x.data)
    (hNormPos : 0 < x.intView.l1Norm) :
    v.toInt.natAbs * C / x.intView.l1Norm ≤ C := by
  have hcell : v.toInt.natAbs ≤ x.intView.l1Norm :=
    RawNDArray.cell_natAbs_le_intView_l1Norm x v hv
  have hMul : v.toInt.natAbs * C ≤ x.intView.l1Norm * C :=
    Nat.mul_le_mul_right C hcell
  calc v.toInt.natAbs * C / x.intView.l1Norm
      ≤ x.intView.l1Norm * C / x.intView.l1Norm :=
        Nat.div_le_div_right hMul
    _ = C := Nat.mul_div_cancel_left _ hNormPos

/-- Int-level lift of `cell_natDiv_le_C`: the floor-div quotient is
    bounded by `C` as an Int. Combines the Nat-level bound with the
    `tdiv_natCast_natCast` cast lemma. -/
theorem RawNDArray.cell_tdiv_le_C_int
    (x : RawNDArray Int64) (C : Nat) (v : Int64) (hv : v ∈ x.data)
    (hNormPos : 0 < x.intView.l1Norm) :
    Int.tdiv ((v.toInt.natAbs : Int) * (C : Int)) (x.intView.l1Norm : Int)
      ≤ (C : Int) := by
  have hNat : v.toInt.natAbs * C / x.intView.l1Norm ≤ C :=
    RawNDArray.cell_natDiv_le_C x C v hv hNormPos
  have hMulCast : ((v.toInt.natAbs : Int) * (C : Int))
                = ((v.toInt.natAbs * C : Nat) : Int) := by push_cast; ring
  rw [hMulCast]
  rw [RawNDArray.tdiv_natCast_natCast]
  exact_mod_cast hNat

/-- Range proof: the inner floor-div quotient
    `Int.tdiv (v.toInt.natAbs * C) intView.l1Norm` is in
    `[Int64.minValue.toInt, Int64.maxValue.toInt]` under
    `hC : C ≤ Int64.maxValue.toInt.natAbs` and `0 < intView.l1Norm`.
    Used to apply `Int64.toInt_ofInt_of_in_range` on the round-trip. -/
theorem RawNDArray.cell_tdiv_in_int64_range
    (x : RawNDArray Int64) (C : Nat) (v : Int64) (hv : v ∈ x.data)
    (hC : C ≤ Int64.maxValue.toInt.natAbs)
    (hNormPos : 0 < x.intView.l1Norm) :
    Int64.minValue.toInt
      ≤ Int.tdiv ((v.toInt.natAbs : Int) * (C : Int)) (x.intView.l1Norm : Int)
    ∧ Int.tdiv ((v.toInt.natAbs : Int) * (C : Int)) (x.intView.l1Norm : Int)
      ≤ Int64.maxValue.toInt := by
  refine ⟨?_, ?_⟩
  · -- lower bound: -2^63 ≤ tdiv (nonneg from cell_tdiv_nonneg)
    have hnn : (0 : Int) ≤
        Int.tdiv ((v.toInt.natAbs : Int) * (C : Int)) (x.intView.l1Norm : Int) :=
      RawNDArray.cell_tdiv_nonneg v C x.intView.l1Norm
    have hmin : Int64.minValue.toInt = -2 ^ 63 := Int64.toInt_minValue
    have hp : (-2 ^ 63 : Int) ≤ 0 := by decide
    omega
  · -- upper bound: tdiv ≤ C ≤ Int64.maxValue.toInt
    have hle : Int.tdiv ((v.toInt.natAbs : Int) * (C : Int)) (x.intView.l1Norm : Int)
             ≤ (C : Int) :=
      RawNDArray.cell_tdiv_le_C_int x C v hv hNormPos
    -- C ≤ maxValue.toInt.natAbs → (C : Int) ≤ maxValue.toInt
    have hCcast : (C : Int) ≤ (Int64.maxValue.toInt.natAbs : Int) := by
      exact_mod_cast hC
    have hcasted : (Int64.maxValue.toInt.natAbs : Int) = Int64.maxValue.toInt := by
      have hmax : Int64.maxValue.toInt = 2 ^ 63 - 1 := Int64.toInt_maxValue
      rw [hmax]
      decide
    have hCcast' : (C : Int) ≤ Int64.maxValue.toInt := hcasted ▸ hCcast
    omega

/-- Int64.ofInt round-trip on the bounded inner floor-div quotient:
    `(Int64.ofInt (Int.tdiv (natAbs*C) l1Norm)).toInt = Int.tdiv ...`.
    Directly applies `Int64.toInt_ofInt_of_in_range` with the range
    given by `cell_tdiv_in_int64_range`. -/
theorem RawNDArray.cell_quot_roundtrip
    (x : RawNDArray Int64) (C : Nat) (v : Int64) (hv : v ∈ x.data)
    (hC : C ≤ Int64.maxValue.toInt.natAbs)
    (hNormPos : 0 < x.intView.l1Norm) :
    (Int64.ofInt (Int.tdiv ((v.toInt.natAbs : Int) * (C : Int))
                            (x.intView.l1Norm : Int))).toInt
      = Int.tdiv ((v.toInt.natAbs : Int) * (C : Int)) (x.intView.l1Norm : Int) := by
  obtain ⟨hlo, hhi⟩ := RawNDArray.cell_tdiv_in_int64_range x C v hv hC hNormPos
  exact Int64.toInt_ofInt_of_in_range hlo hhi

/-- Int64 sign-multiplication identities used in the else-branch
    per-cell match: multiplying by the `+1`/`0`/`-1` literal value
    yields the trivial identity / zero / negation cases. -/
theorem RawNDArray.signInt64_mul_one (y : Int64) : (1 : Int64) * y = y := by
  simp

theorem RawNDArray.signInt64_mul_zero (y : Int64) : (0 : Int64) * y = 0 := by
  simp

/-- Literal `.toInt` reductions for the `signInt64` cell values, used
    by the per-cell intView equivalence to bridge the Int64 sign
    multiplication with the Int sign function. -/
theorem RawNDArray.toInt_int64_one : (1 : Int64).toInt = 1 := by decide

theorem RawNDArray.toInt_int64_zero : (0 : Int64).toInt = 0 := by decide

theorem RawNDArray.toInt_int64_neg_one : (-1 : Int64).toInt = -1 := by decide

/-- Shape preservation for the intView of the native form: the
    `.intView` and `.l1Clip` operations both preserve shape, so the
    intView-level equivalence target has matching shapes
    unconditionally. -/
theorem RawNDArray.l1ClipInt64Native_intView_shape
    (C : Nat) (x : RawNDArray Int64) :
    (RawNDArray.l1ClipInt64Native C x).intView.shape = x.shape := by
  show (RawNDArray.l1ClipInt64Native C x).shape = x.shape
  exact RawNDArray.l1ClipInt64Native_shape C x

/-- The RHS of the intView equivalence: math `l1Clip` on `intView`
    preserves shape too. -/
theorem RawNDArray.intView_l1Clip_shape
    (C : Nat) (x : RawNDArray Int64) :
    (x.intView.l1Clip C).shape = x.shape := by
  rw [RawNDArray.l1Clip_shape]
  exact RawNDArray.intView_shape x

/-- `signInt64` per-cell value's `.toInt` matches the Int trichotomy
    sign function `+1`/`0`/`-1`. Used in the intView-level equivalence
    proof to bridge Int64 sign and Int sign. -/
theorem RawNDArray.signInt64_cell_toInt (v : Int64) :
    (if v.toInt > 0 then (1 : Int64)
     else if v.toInt < 0 then (-1 : Int64)
     else 0).toInt
      = (if v.toInt > 0 then (1 : Int)
         else if v.toInt < 0 then -1
         else 0) := by
  by_cases h1 : v.toInt > 0
  · rw [if_pos h1, if_pos h1]
    decide
  · rw [if_neg h1, if_neg h1]
    by_cases h2 : v.toInt < 0
    · rw [if_pos h2, if_pos h2]
      decide
    · rw [if_neg h2, if_neg h2]
      decide

/-- The signed product `s * q` is in Int64 range when `s ∈ {-1, 0, 1}`
    and `q` is nonneg + in Int64 range. The nonneg hypothesis is needed
    because, for q at the boundary `Int64.minValue.toInt = -2^63`, the
    negation `-q = 2^63` would overflow. Floor-div quotients in our use
    are nonneg, so the constraint is harmless. -/
private theorem RawNDArray.sign_mul_quot_in_int64_range
    (s q : Int)
    (hs : s = 1 ∨ s = 0 ∨ s = -1)
    (hqnn : 0 ≤ q)
    (hqhi : q ≤ Int64.maxValue.toInt) :
    Int64.minValue.toInt ≤ s * q ∧ s * q ≤ Int64.maxValue.toInt := by
  have hmin : Int64.minValue.toInt = -2 ^ 63 := Int64.toInt_minValue
  have hmax : Int64.maxValue.toInt = 2 ^ 63 - 1 := Int64.toInt_maxValue
  rw [hmax] at hqhi
  rw [hmin, hmax]
  rcases hs with h1 | h0 | hm1
  all_goals subst_vars
  · -- s = 1
    have hSimp : (1 : Int) * q = q := one_mul q
    refine ⟨?_, ?_⟩
    · rw [hSimp]; omega
    · rw [hSimp]; omega
  · -- s = 0
    have hSimp : (0 : Int) * q = 0 := zero_mul q
    refine ⟨?_, ?_⟩
    · rw [hSimp]; omega
    · rw [hSimp]; omega
  · -- s = -1: -q is nonpositive since q ≥ 0
    have hSimp : (-1 : Int) * q = -q := neg_one_mul q
    refine ⟨?_, ?_⟩
    · rw [hSimp]; omega
    · rw [hSimp]; omega

/-- Per-cell intView equality for the else-branch: under all four guards
    (hStrict / hBC / hC / hNormPos), the per-cell intView value of the
    native form matches the math-view's truncating-division formula.

    Combines all the building blocks: cell_inner_natAbs_mul_simp,
    Int64.toInt_mul, signInt64_cell_toInt, cell_quot_roundtrip,
    cell_tdiv_in_int64_range + sign_mul_quot_in_int64_range
    (for bmod = id), and finally Lemma 2 (cell_tdiv_sign_decomp). -/
theorem RawNDArray.l1ClipInt64Native_cell_intView_eq_else
    {C : Nat} (x : RawNDArray Int64) (v : Int64)
    (hv : v ∈ x.data)
    (hStrict : v.toInt.natAbs < 2 ^ 63)
    (hBC : v.toInt.natAbs * C < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs)
    (hNormPos : 0 < x.intView.l1Norm) :
    ((if v.toInt > 0 then (1 : Int64)
       else if v.toInt < 0 then (-1 : Int64) else 0) *
      Int64.ofInt (Int.fdiv
        (Int64.ofInt ((Int64.ofInt (v.toInt.natAbs : Int)).toInt * (C : Int))).toInt
        (x.intView.l1Norm : Int))).toInt
    = Int.tdiv (v.toInt * (C : Int)) (x.intView.l1Norm : Int) := by
  -- Step 1: simplify the inner via cell_inner_natAbs_mul_simp
  rw [RawNDArray.cell_inner_natAbs_mul_simp hStrict hBC]
  rw [Int.fdiv_eq_tdiv_of_nonneg (by positivity)
    (by exact_mod_cast Nat.zero_le x.intView.l1Norm)]
  -- Step 2: expand the mul via Int64.toInt_mul
  rw [Int64.toInt_mul]
  -- Step 3: simplify the sign's toInt
  rw [RawNDArray.signInt64_cell_toInt]
  -- Step 4: round-trip the inner quotient
  rw [RawNDArray.cell_quot_roundtrip x C v hv hC hNormPos]
  -- Step 5: bmod 2^64 = id under range; need to show sign * quot is in range
  have hSign : (if v.toInt > 0 then (1 : Int)
                 else if v.toInt < 0 then -1 else 0) = 1
             ∨ (if v.toInt > 0 then (1 : Int)
                 else if v.toInt < 0 then -1 else 0) = 0
             ∨ (if v.toInt > 0 then (1 : Int)
                 else if v.toInt < 0 then -1 else 0) = -1 := by
    by_cases h1 : v.toInt > 0
    · left; rw [if_pos h1]
    · by_cases h2 : v.toInt < 0
      · right; right; rw [if_neg h1, if_pos h2]
      · right; left; rw [if_neg h1, if_neg h2]
  obtain ⟨_hQlo, hQhi⟩ :=
    RawNDArray.cell_tdiv_in_int64_range x C v hv hC hNormPos
  have hQnn : (0 : Int) ≤
      Int.tdiv ((v.toInt.natAbs : Int) * (C : Int)) (x.intView.l1Norm : Int) :=
    RawNDArray.cell_tdiv_nonneg v C x.intView.l1Norm
  obtain ⟨hMulLo, hMulHi⟩ :=
    RawNDArray.sign_mul_quot_in_int64_range _ _ hSign hQnn hQhi
  have hmin : Int64.minValue.toInt = -2 ^ 63 := Int64.toInt_minValue
  have hmax : Int64.maxValue.toInt = 2 ^ 63 - 1 := Int64.toInt_maxValue
  rw [hmin] at hMulLo
  rw [hmax] at hMulHi
  have hBmodEq : ((if v.toInt > 0 then (1 : Int) else if v.toInt < 0 then -1 else 0) *
                  Int.tdiv ((v.toInt.natAbs : Int) * (C : Int))
                    (x.intView.l1Norm : Int)).bmod (2 ^ 64)
               = (if v.toInt > 0 then (1 : Int) else if v.toInt < 0 then -1 else 0) *
                  Int.tdiv ((v.toInt.natAbs : Int) * (C : Int))
                    (x.intView.l1Norm : Int) := by
    apply Int.bmod_eq_of_le
    · -- -((2^64 : Nat) : Int) / 2 ≤ product; goal pattern uses `-(2^64) / 2`
      -- Use hMulLo : -2^63 ≤ product, with the bound -((2^64 : Nat) : Int) / 2 = -2^63
      have hPow : -((2 ^ 64 : Nat) : Int) / 2 = -2 ^ 63 := by decide
      omega
    · -- product < (2^64 + 1) / 2; (2^64 + 1) / 2 = 2^63
      have hPow : (((2 ^ 64 : Nat) : Int) + 1) / 2 = 2 ^ 63 := by decide
      omega
  rw [hBmodEq]
  -- Step 6: apply Lemma 2 (cell_tdiv_sign_decomp) in reverse direction
  exact (RawNDArray.cell_tdiv_sign_decomp v C (x.intView.l1Norm : Int)).symm

/-! ### Else-branch data structure (generic over `norm`)

Structural normal form: the native form's else-branch `data` is a
single `map` over `x.data` of the composed per-cell formula. Proven
via `List.zipWith_map` and `List.zipWith_self` on the underlying lists.
This is a purely structural rewrite (no overflow guards yet); the
overflow-guard-using per-cell match is in the dependent lemma.

**Reused by both L1 and L2** clip decompositions: the `norm : Int`
parameter generalizes over any divisor (L1 uses `intView.l1Norm`, L2
uses `ceilSqrt intView.l2NormSq`). Codex 2026-06-18 review noted to
keep the L1-prefixed name with this comment rather than renaming. -/

theorem RawNDArray.l1ClipInt64Native_data_zipWith_collapse
    (C : Int) (x : RawNDArray Int64) (norm : Int) :
    (RawNDArray.mulElementwiseInt64
        (RawNDArray.signInt64 x)
        (RawNDArray.floorDivScalarIntInt64
          (RawNDArray.mulScalarIntInt64 C (RawNDArray.absInt64 x))
          norm)).data
      = x.data.map (fun v =>
          (if v.toInt > 0 then (1 : Int64)
           else if v.toInt < 0 then (-1 : Int64)
           else 0)
          * Int64.ofInt (Int.fdiv
              (Int64.ofInt ((Int64.ofInt (v.toInt.natAbs : Int)).toInt * C)).toInt
              norm)) := by
  -- All the per-cell maps unfold to `x.data.map (...)`. The
  -- mulElementwise.data is a zipWith of two such maps, which collapses
  -- via List.zipWith_map + List.zipWith_self.
  unfold RawNDArray.mulElementwiseInt64 RawNDArray.signInt64
    RawNDArray.floorDivScalarIntInt64 RawNDArray.mulScalarIntInt64
    RawNDArray.absInt64
  -- Goal data: zipWith ... (x.data.map sign_fn) (... .map ... .map ...)
  -- Compose the right-side .map chain into one.
  rw [List.map_map, List.map_map]
  -- Apply zipWith of two maps over the same list.
  rw [List.zipWith_map, List.zipWith_self]
  -- The remaining goal differs only in associativity of function
  -- composition for the per-cell formula; rfl after both sides
  -- normalize.
  rfl

/-- List-level lift of the per-cell intView equality: the native
    form's `.intView.data` (in the else-branch) equals the math
    view's `l1Clip C .data`. Under the four guards + hNormPos. -/
theorem RawNDArray.l1ClipInt64Native_else_intView_data_eq
    (x : RawNDArray Int64) (C : Nat)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs)
    (hNormPos : 0 < x.intView.l1Norm) :
    (RawNDArray.mulElementwiseInt64
        (RawNDArray.signInt64 x)
        (RawNDArray.floorDivScalarIntInt64
          (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x))
          (RawNDArray.sumIntCells (RawNDArray.absInt64 x)))).intView.data
    = x.data.map (fun v => Int.tdiv (v.toInt * (C : Int)) (x.intView.l1Norm : Int)) := by
  -- Step 1: replace sumIntCells (absInt64 x) by (intView.l1Norm : Int) via Lemma 1
  rw [RawNDArray.sumIntCells_absInt64_eq_intView_l1Norm x hStrict]
  -- Step 2: use zipWith_collapse to express the data as a single map
  show ((RawNDArray.mulElementwiseInt64 _ _).data.map Int64.toInt) = _
  rw [RawNDArray.l1ClipInt64Native_data_zipWith_collapse (C : Int) x
        (x.intView.l1Norm : Int)]
  rw [List.map_map]
  -- Step 3: apply per-cell theorem for each cell via List.map_congr_left
  apply List.map_congr_left
  intro v hv
  exact RawNDArray.l1ClipInt64Native_cell_intView_eq_else x v hv
    (hStrict v hv) (hBC v hv) hC hNormPos

/-- **Full intView-level equivalence**: under the standard overflow
    guards, `(l1ClipInt64Native C x).intView = x.intView.l1Clip C`.

    Combines the then-branch closure (`_eq_of_norm_le`) and the
    else-branch list-level lift (`_else_intView_data_eq`) via case
    analysis on whether `x.intView.l1Norm ≤ C`. -/
theorem RawNDArray.l1ClipInt64Native_intView_eq
    (x : RawNDArray Int64) (C : Nat)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    (x.l1ClipInt64Native C).intView = x.intView.l1Clip C := by
  by_cases hLe : x.intView.l1Norm ≤ C
  · -- Then-branch: reuse existing theorem
    exact RawNDArray.l1ClipInt64Native_intView_eq_of_norm_le x hStrict hLe
  · -- Else-branch: combine zipWith_collapse + list-level cell match
    have hGt : C < x.intView.l1Norm := Nat.not_le.mp hLe
    have hNormPos : 0 < x.intView.l1Norm := Nat.lt_of_le_of_lt (Nat.zero_le _) hGt
    -- Native form reduces to the mulElementwise expression in else-branch
    have hNorm : RawNDArray.sumIntCells (RawNDArray.absInt64 x)
               = (x.intView.l1Norm : Int) :=
      RawNDArray.sumIntCells_absInt64_eq_intView_l1Norm x hStrict
    have hNativeElse : x.l1ClipInt64Native C =
        RawNDArray.mulElementwiseInt64
          (RawNDArray.signInt64 x)
          (RawNDArray.floorDivScalarIntInt64
            (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x))
            (RawNDArray.sumIntCells (RawNDArray.absInt64 x))) := by
      show (let absX := RawNDArray.absInt64 x
            let norm := RawNDArray.sumIntCells absX
            if norm ≤ (C : Int) then x else _) = _
      simp only [hNorm]
      have hIntGt : ¬ (x.intView.l1Norm : Int) ≤ (C : Int) := by
        intro h
        have : x.intView.l1Norm ≤ C := by exact_mod_cast h
        exact absurd this hLe
      rw [if_neg hIntGt]
    rw [hNativeElse]
    -- Math view in else-branch
    have hMathElse : x.intView.l1Clip C =
        ⟨x.intView.shape,
         x.intView.data.map (fun v => Int.tdiv (v * (C : Int)) (x.intView.l1Norm : Int))⟩ := by
      unfold RawNDArray.l1Clip
      rw [if_neg hLe]
    rw [hMathElse]
    -- Now both sides are records ⟨shape, data⟩; use congr to split.
    -- The LHS .intView unfolds to ⟨shape, data⟩ via the map def.
    have hData : (RawNDArray.mulElementwiseInt64
        (RawNDArray.signInt64 x)
        (RawNDArray.floorDivScalarIntInt64
          (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x))
          (RawNDArray.sumIntCells (RawNDArray.absInt64 x)))).intView.data
        = x.intView.data.map (fun v => Int.tdiv (v * (C : Int)) (x.intView.l1Norm : Int)) := by
      rw [RawNDArray.l1ClipInt64Native_else_intView_data_eq x C hStrict hBC hC hNormPos]
      show x.data.map (fun v => Int.tdiv (v.toInt * (C : Int)) (x.intView.l1Norm : Int))
         = (x.data.map Int64.toInt).map (fun v => Int.tdiv (v * (C : Int))
                                                            (x.intView.l1Norm : Int))
      rw [List.map_map]
      rfl
    -- Use congr to split shape + data
    cases hShapeEq : (RawNDArray.mulElementwiseInt64
        (RawNDArray.signInt64 x)
        (RawNDArray.floorDivScalarIntInt64
          (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x))
          (RawNDArray.sumIntCells (RawNDArray.absInt64 x)))).intView with
    | mk lhsShape lhsData =>
      simp only at hData
      show (⟨lhsShape, lhsData⟩ : RawNDArray Int) = _
      -- shape: lhsShape = x.intView.shape (from intView.shape = .shape preservation)
      have : lhsShape = x.intView.shape := by
        have := congrArg RawNDArray.shape hShapeEq.symm
        simp at this
        exact this
      rw [this]
      -- data: lhsData = x.intView.data.map ... via hData
      have hDataLhs : lhsData = (RawNDArray.mulElementwiseInt64
          (RawNDArray.signInt64 x)
          (RawNDArray.floorDivScalarIntInt64
            (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x))
            (RawNDArray.sumIntCells (RawNDArray.absInt64 x)))).intView.data := by
        have := congrArg RawNDArray.data hShapeEq.symm
        simp at this
        exact this
      rw [hDataLhs, hData]

theorem RawNDArray.l1ClipRowsInt64_eq_mapRows
    (C : Nat) {x : RawNDArray Int64} (hvalid : x.Valid) :
    x.l1ClipRowsInt64 C = x.mapRows (RawNDArray.l1ClipInt64 C) := by
  cases x with
  | mk shape data =>
      cases shape with
      | nil => rfl
      | cons n inner =>
          simp only [RawNDArray.Valid, List.natProd_cons] at hvalid
          rw [RawNDArray.mk.injEq]
          constructor
          · rfl
          · dsimp [RawNDArray.l1ClipRowsInt64, RawNDArray.mapRows,
              RawNDArray.rowL1NormsInt64,
              RawNDArray.floorDivByRowsInt64, RawNDArray.mulElementwiseRowsInt64,
              RawNDArray.whereRowsLeConstInt64, RawNDArray.maxConstRowsInt,
              RawNDArray.reshapeRowsLikeInt64, RawNDArray.floorDivBroadcastPositiveInt64,
              RawNDArray.leConstRowsInt, RawNDArray.reshapeBoolRowsLikeInt64,
              RawNDArray.whereBroadcastInt64, RawNDArray.map]
            apply congrArg (fun rows : List (RawNDArray Int64) =>
                rows.flatMap (fun x => x.data))
            apply List.ext_getElem
            · simp
            · intro i hiL hiR
              simp [List.getElem_ofFn]
              have hi : i < n := by
                simpa [List.length_ofFn] using hiR
              let rowNorm : Nat → Int := fun k =>
                ({ shape := inner,
                   data := List.take inner.natProd
                     (List.drop (k * inner.natProd) data) } :
                  RawNDArray Int64).absInt64.sumIntCells
              have hnormSome :
                  (({ shape := n :: inner, data := data } :
                      RawNDArray Int64).flattenRows).absInt64.sumRowsInt64.data[i]? =
                    some (rowNorm i) := by
                dsimp [rowNorm, RawNDArray.flattenRows, RawNDArray.reshape, RawNDArray.absInt64,
                  RawNDArray.sumRowsInt64, RawNDArray.sumIntCells]
                simp [hi, List.getElem_ofFn, List.natProd]
              by_cases hnorm : rowNorm i ≤ (C : Int)
              · simp [RawNDArray.l1ClipInt64, hnormSome, hnorm, rowNorm]
              ·
                let reshaped : RawNDArray Int64 :=
                  ({ shape := n :: inner, data := data } : RawNDArray Int64).flattenRows
                let absRows : RawNDArray Int64 := reshaped.absInt64
                have hnorm' :
                    ¬({ shape := inner,
                        data := List.take inner.natProd
                          (List.drop (i * inner.natProd)
                          (List.map (fun v => Int64.ofInt |v.toInt|) data)) } :
                        RawNDArray Int64).sumIntCells ≤ (C : Int) := by
                  simpa [rowNorm, RawNDArray.absInt64, List.map_take, List.map_drop] using hnorm
                simp [RawNDArray.l1ClipInt64, hnorm',
                  RawNDArray.absInt64, RawNDArray.signInt64,
                  RawNDArray.mulScalarIntInt64,
                  RawNDArray.floorDivScalarIntInt64,
                  RawNDArray.mulElementwiseInt64,
                  List.map_take, List.map_drop]
                let quotRows : Fin n → RawNDArray Int64 := fun j =>
                  { shape := inner,
                    data := List.take inner.natProd
                        (List.drop (j.val * inner.natProd)
                        (List.map
                          ((fun v =>
                              Int64.ofInt
                                (v.toInt.fdiv
                                  ((Option.map (fun v => max v 1)
                                    ((absRows.sumRowsInt64).data[j.val]?)).getD 1))) ∘
                          (fun v => v * Int64.ofInt (C : Int)) ∘
                            fun v => Int64.ofInt |v.toInt|)
                            data)) }
                have hquotRowsLen : ∀ j : Fin n, (quotRows j).data.length = inner.natProd := by
                  intro j
                  dsimp [quotRows]
                  rw [List.length_take, List.length_drop, List.length_map]
                  rw [hvalid]
                  apply Nat.min_eq_left
                  apply Nat.le_sub_of_add_le
                  have hle := Nat.mul_le_mul_right inner.natProd (Nat.succ_le_of_lt j.isLt)
                  rw [Nat.succ_mul] at hle
                  simpa [Nat.add_comm] using hle
                have hquotSliceLen (j : Fin n) :
                        (List.take inner.natProd
                          (List.drop (j.val * inner.natProd)
                            (List.flatMap (fun x => x.data) (List.ofFn quotRows)))).length =
                      inner.natProd := by
                    rw [flatten_ofFn_block_extract
                      (blockSize := inner.natProd) (rows := quotRows)
                      (hlen := hquotRowsLen) (i := j.val) (hi := j.isLt)]
                    exact hquotRowsLen j
                let outerRows : Fin n → RawNDArray Int64 := fun j =>
                  { shape := inner,
                    data := List.zipWith (fun x1 x2 => x1 * x2)
                        (List.take inner.natProd
                          (List.drop (j.val * inner.natProd)
                            (List.map (fun v => if 0 < v.toInt then 1 else if v.toInt < 0 then -1 else 0) data)))
                        (List.take inner.natProd
                          (List.drop (j.val * inner.natProd)
                            (List.flatMap (fun x => x.data) (List.ofFn quotRows)))) }
                have houterRowsLen : ∀ j : Fin n, (outerRows j).data.length = inner.natProd := by
                  intro j
                  change (List.zipWith (fun x1 x2 => x1 * x2)
                      (List.take inner.natProd
                        (List.drop (j.val * inner.natProd)
                          (List.map (fun v => if 0 < v.toInt then 1 else if v.toInt < 0 then -1 else 0) data)))
                      (List.take inner.natProd
                        (List.drop (j.val * inner.natProd)
                          (List.flatMap (fun x => x.data) (List.ofFn quotRows))))).length =
                    inner.natProd
                  rw [List.length_zipWith]
                  have hsign :
                        (List.take inner.natProd
                          (List.drop (j.val * inner.natProd)
                            (List.map (fun v => if 0 < v.toInt then 1 else if v.toInt < 0 then -1 else 0) data))).length =
                        inner.natProd := by
                      rw [List.length_take, List.length_drop, List.length_map]
                      rw [hvalid]
                      apply Nat.min_eq_left
                      apply Nat.le_sub_of_add_le
                      have hle := Nat.mul_le_mul_right inner.natProd (Nat.succ_le_of_lt j.isLt)
                      rw [Nat.succ_mul] at hle
                      simpa [Nat.add_comm] using hle
                  have hquot :
                        (List.take inner.natProd
                          (List.drop (j.val * inner.natProd)
                            (List.flatMap (fun x => x.data) (List.ofFn quotRows)))).length =
                        inner.natProd := hquotSliceLen j
                  have hmin :=
                    (congrArg₂ Nat.min hsign hquot).trans (Nat.min_self inner.natProd)
                  simpa [List.flatMap] using hmin
                have hcondDirect :
                    ¬List.foldl (fun acc v => acc + v.toInt) 0
                        (List.take inner.natProd
                          (List.drop (i * inner.natProd)
                            (List.map (fun v => Int64.ofInt |v.toInt|) data))) ≤
                      (C : Int) := by
                  simpa [rowNorm, RawNDArray.absInt64, RawNDArray.sumIntCells,
                    List.map_take, List.map_drop] using hnorm
                have hcondRows :
                    (absRows.sumRowsInt64).data[i]?.getD 0 =
                      List.foldl (fun acc v => acc + v.toInt) 0
                        (List.take inner.natProd
                          (List.drop (i * inner.natProd)
                            (List.map (fun v => Int64.ofInt |v.toInt|) data))) := by
                  dsimp [absRows, reshaped, RawNDArray.flattenRows, RawNDArray.reshape,
                    RawNDArray.absInt64, RawNDArray.sumRowsInt64, RawNDArray.sumIntCells]
                  simp [hi, List.getElem_ofFn, List.natProd]
                have hdenomRows :
                    (absRows.sumRowsInt64).data[i]?.getD 1 =
                      ({ shape := inner,
                         data := List.take inner.natProd
                           (List.drop (i * inner.natProd)
                             (List.map (fun v => Int64.ofInt |v.toInt|) data)) } :
                        RawNDArray Int64).sumIntCells := by
                  dsimp [absRows, reshaped, RawNDArray.flattenRows, RawNDArray.reshape,
                    RawNDArray.absInt64, RawNDArray.sumRowsInt64, RawNDArray.sumIntCells]
                  simp [hi, List.getElem_ofFn, List.natProd]
                have hcondRowsExp :
                    ({ shape := (({ shape := n :: inner, data := data } :
                          RawNDArray Int64).flattenRows).shape,
                        data := List.map (fun v => Int64.ofInt |v.toInt|)
                          (({ shape := n :: inner, data := data } :
                            RawNDArray Int64).flattenRows).data } : RawNDArray Int64).sumRowsInt64.data[i]?.getD 0 =
                      List.foldl (fun acc v => acc + v.toInt) 0
                        (List.take inner.natProd
                          (List.drop (i * inner.natProd)
                            (List.map (fun v => Int64.ofInt |v.toInt|) data))) := by
                  simpa [absRows, reshaped, RawNDArray.absInt64] using hcondRows
                have hdenomRowsExp :
                    ({ shape := (({ shape := n :: inner, data := data } :
                          RawNDArray Int64).flattenRows).shape,
                        data := List.map (fun v => Int64.ofInt |v.toInt|)
                          (({ shape := n :: inner, data := data } :
                            RawNDArray Int64).flattenRows).data } : RawNDArray Int64).sumRowsInt64.data[i]?.getD 1 =
                      ({ shape := inner,
                         data := List.take inner.natProd
                           (List.drop (i * inner.natProd)
                             (List.map (fun v => Int64.ofInt |v.toInt|) data)) } :
                        RawNDArray Int64).sumIntCells := by
                  simpa [absRows, reshaped, RawNDArray.absInt64] using hdenomRows
                have hsExp :
                    ({ shape := (({ shape := n :: inner, data := data } :
                          RawNDArray Int64).flattenRows).shape,
                        data := List.map (fun v => Int64.ofInt |v.toInt|)
                          (({ shape := n :: inner, data := data } :
                            RawNDArray Int64).flattenRows).data } : RawNDArray Int64).sumRowsInt64.data[i]? =
                      some (rowNorm i) := by
                  simpa [absRows, reshaped, RawNDArray.absInt64] using hnormSome
                have hrowGe1 : (1 : Int) ≤ rowNorm i := by
                  have hCnonneg : (0 : Int) ≤ (C : Int) := by exact_mod_cast Nat.zero_le C
                  omega
                have hcondFalse :
                    (Option.map (fun v => decide (v ≤ (C : Int)))
                        ({ shape := (({ shape := n :: inner, data := data } :
                              RawNDArray Int64).flattenRows).shape,
                            data := List.map (fun v => Int64.ofInt |v.toInt|)
                              (({ shape := n :: inner, data := data } :
                                RawNDArray Int64).flattenRows).data } :
                            RawNDArray Int64).sumRowsInt64.data[i]?).getD false = false := by
                  rw [hsExp]
                  simp [hnorm]
                have hdenomRowsMaxExp :
                    (Option.map (fun v => max v 1)
                        ({ shape := (({ shape := n :: inner, data := data } :
                              RawNDArray Int64).flattenRows).shape,
                            data := List.map (fun v => Int64.ofInt |v.toInt|)
                              (({ shape := n :: inner, data := data } :
                                RawNDArray Int64).flattenRows).data } :
                            RawNDArray Int64).sumRowsInt64.data[i]?).getD 1 =
                      ({ shape := inner,
                         data := List.take inner.natProd
                           (List.drop (i * inner.natProd)
                             (List.map (fun v => Int64.ofInt |v.toInt|) data)) } :
                        RawNDArray Int64).sumIntCells := by
                  rw [hsExp]
                  simp only [Option.map_some, Option.getD_some]
                  rw [max_eq_left hrowGe1]
                  simp [rowNorm, RawNDArray.absInt64, List.map_take, List.map_drop]
                rw [hcondFalse]
                rw [RawNDArray.mk.injEq]
                constructor
                · rfl
                · have hsAbs : absRows.sumRowsInt64.data[i]? = some (rowNorm i) := by
                    simpa [absRows, reshaped] using hnormSome
                  have hdenomRowsMaxAbs :
                        (Option.map (fun v => max v 1)
                          absRows.sumRowsInt64.data[i]?).getD 1 =
                        ({ shape := inner,
                           data := List.take inner.natProd
                             (List.drop (i * inner.natProd)
                               (List.map (fun v => Int64.ofInt |v.toInt|) data)) } :
                          RawNDArray Int64).sumIntCells := by
                    rw [hsAbs]
                    simp only [Option.map_some, Option.getD_some]
                    rw [max_eq_left hrowGe1]
                    simp [rowNorm, RawNDArray.absInt64, List.map_take, List.map_drop]
                  have houterAtI :=
                    flatten_ofFn_block_extract
                      (blockSize := inner.natProd) (rows := outerRows)
                      (hlen := houterRowsLen) (i := i) (hi := hi)
                  dsimp [outerRows] at houterAtI
                  rw [flatten_ofFn_block_extract
                    (blockSize := inner.natProd) (rows := quotRows)
                    (hlen := hquotRowsLen) (i := i) (hi := hi)] at houterAtI
                  dsimp [quotRows] at houterAtI
                  rw [hdenomRowsMaxAbs] at houterAtI
                  simpa [outerRows, quotRows, absRows, reshaped, RawNDArray.absInt64] using houterAtI

theorem RawNDArray.l1ClipRowsInt64_shape (C : Nat) (x : RawNDArray Int64) :
    (x.l1ClipRowsInt64 C).shape = x.shape := by
  cases x with
  | mk shape data =>
      cases shape <;> rfl

-- Dtype-specialized `swapAxes01Int64?` / `swapAxes01Float64?` helpers
-- live in `PrivJail/Raw/Numpy/Derived.lean` and lower through the
-- dtype-polymorphic `RawNDArray.swapAxes01` operation.

/-! ## Float64 quantize chain raw units

Per-API numpy raw units for the NDArray quantize pipeline, mirroring
the Series float-view prims: `×2^k` → int64 cast → ℤ-clamp.
Spec bodies are per-cell `map`s over the flat buffer
(shape untouched), so `quantizeChainInt64_eq_map` collapses the
composition into a single per-cell map and the generic map-rule
lemmas (`map_valid`, `liftMap…`) carry the soundness proof. -/

@[simp] theorem RawNDArray.map_map {α β γ : Type} (f : α → β) (g : β → γ)
    (x : RawNDArray α) :
    (x.map f).map g = x.map (fun v => g (f v)) := by
  cases x with | mk shape data =>
  simp [RawNDArray.map, List.map_map]

-- Quantize-chain raw primitives (`mulScalarFloatToInt64`,
-- `clipInt64Cells`) live in `PrivJail/Raw/Numpy/Primitive.lean` and are
-- re-exported via the file's `import` chain.

/-- The composed quantize chain (fused `×2^k`/int64 cast → clamp) is one
    per-cell map. -/
theorem RawNDArray.quantizeChainInt64_eq_map (k : Nat)
    (qlo qhi : Int64) (x : RawNDArray Float) :
    RawNDArray.clipInt64Cells qlo qhi
      (RawNDArray.mulScalarFloatToInt64 x
        (ScalarPrim.natToFloat (2 ^ k))) =
    x.map (fun v =>
      let q := Float.toInt64 (v * ScalarPrim.natToFloat (2 ^ k))
      if q < qlo then qlo else if qhi < q then qhi else q) := by
  cases x with | mk shape data =>
  simp only [RawNDArray.clipInt64Cells, RawNDArray.mulScalarFloatToInt64,
    RawNDArray.map]
  simp [List.map_map]

theorem RawNDArray.l1ClipInt64_shape (C : Nat) (x : RawNDArray Int64) :
    (x.l1ClipInt64 C).shape = x.shape := by
  unfold RawNDArray.l1ClipInt64
  by_cases h : RawNDArray.sumIntCells (RawNDArray.absInt64 x) ≤ (C : Int)
  · rw [if_pos h]
  · rw [if_neg h]
    rfl

theorem RawNDArray.l1ClipInt64_data_length (C : Nat) (x : RawNDArray Int64) :
    (x.l1ClipInt64 C).data.length = x.data.length := by
  unfold RawNDArray.l1ClipInt64
  by_cases h : RawNDArray.sumIntCells (RawNDArray.absInt64 x) ≤ (C : Int)
  · rw [if_pos h]
  · rw [if_neg h]
    rw [RawNDArray.mulElementwiseInt64_data_length_of_eq
          (by rw [RawNDArray.signInt64_data_length,
                  RawNDArray.floorDivScalarIntInt64_data_length,
                  RawNDArray.mulScalarIntInt64_data_length,
                  RawNDArray.absInt64_data_length]),
        RawNDArray.signInt64_data_length]

theorem RawNDArray.l1ClipRowsInt64_valid {C : Nat} {x : RawNDArray Int64}
    (h : x.Valid) : (x.l1ClipRowsInt64 C).Valid :=
  by
  rw [RawNDArray.l1ClipRowsInt64_eq_mapRows C h]
  exact RawNDArray.mapRows_valid h
    (fun s d => RawNDArray.l1ClipInt64_data_length C ⟨s, d⟩)

theorem RawNDArray.l1ClipInt64_valid {C : Nat} {x : RawNDArray Int64}
    (h : x.Valid) : (x.l1ClipInt64 C).Valid := by
  show (x.l1ClipInt64 C).data.length = (x.l1ClipInt64 C).shape.natProd
  rw [l1ClipInt64_shape, l1ClipInt64_data_length]; exact h

/-! ### Int64 L1 bridge correctness

The key lemma `l1ClipInt64_intView_eq` says: under the guard
`C ≤ Int64.maxValue.toInt.natAbs`, the math view of the fixed-width
clip equals the math clip. From this `l1NormInt64_l1ClipInt64_le`
follows by reusing the existing `Int`-typed bound. Rules then have a
clean Int64 → Int delegation pattern for their bound proofs. -/

private theorem int64_range_of_natAbs_le {z : ℤ}
    (h : z.natAbs ≤ Int64.maxValue.toInt.natAbs) :
    Int64.minValue.toInt ≤ z ∧ z ≤ Int64.maxValue.toInt := by
  have hmax : Int64.maxValue.toInt = 2 ^ 63 - 1 := Int64.toInt_maxValue
  have hmin : Int64.minValue.toInt = -2 ^ 63 := Int64.toInt_minValue
  have hmaxAbs : Int64.maxValue.toInt.natAbs = 2 ^ 63 - 1 := by rw [hmax]; decide
  rw [hmaxAbs] at h
  refine ⟨?_, ?_⟩
  · rw [hmin]; omega
  · rw [hmax]; omega

private theorem int64_range_of_int64_toInt (v : Int64) :
    Int64.minValue.toInt ≤ v.toInt ∧ v.toInt ≤ Int64.maxValue.toInt :=
  ⟨Int64.minValue_le_toInt v, Int64.toInt_le v⟩

theorem nat_single_le_sum (n : ℕ) (xs : List ℕ) (h : n ∈ xs) : n ≤ xs.sum := by
  induction xs with
  | nil => cases h
  | cons hd tl ih =>
      rw [List.sum_cons]
      rcases List.mem_cons.mp h with rfl | h
      · omega
      · have := ih h; omega

private theorem RawNDArray.cell_roundtrip_mul_nat
    {v : Int64} {R C : Nat}
    (hR : R ≤ C)
    (hBC : v.toInt.natAbs * C < 2 ^ 63) :
    (Int64.ofInt (v.toInt * (R : Int))).toInt =
      v.toInt * (R : Int) := by
  have hAbs :
      (v.toInt * (R : Int)).natAbs ≤ Int64.maxValue.toInt.natAbs := by
    have hMulAbs :
        (v.toInt * (R : Int)).natAbs = v.toInt.natAbs * R := by
      rw [Int.natAbs_mul, Int.natAbs_natCast]
    rw [hMulAbs]
    have hle : v.toInt.natAbs * R ≤ v.toInt.natAbs * C :=
      Nat.mul_le_mul_left _ hR
    have hlt : v.toInt.natAbs * R < 2 ^ 63 :=
      Nat.lt_of_le_of_lt hle hBC
    have hmaxAbs : Int64.maxValue.toInt.natAbs = 2 ^ 63 - 1 := by
      rw [Int64.toInt_maxValue]
      decide
    rw [hmaxAbs]
    exact Nat.le_sub_one_of_lt hlt
  have hrange := Int64.toInt_range_of_natAbs_le_maxValue hAbs
  exact Int64.toInt_ofInt_of_in_range hrange.1 hrange.2

private theorem RawNDArray.floorDivScalarPositiveFloorInt64_mulScalar_intView_data_eq
    (x : RawNDArray Int64) {R C denom : Nat}
    (hR : R ≤ C)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hFloorBound :
      listIntL2Sq (x.data.map (fun v => (v.toInt * (R : Int)) / (denom : Int))) ≤
        C * C)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    (RawNDArray.floorDivScalarPositiveFloorInt64
        (RawNDArray.mulScalarIntInt64 (R : Int) x) denom).intView.data =
      x.data.map (fun v => (v.toInt * (R : Int)) / (denom : Int)) := by
  unfold RawNDArray.floorDivScalarPositiveFloorInt64
    RawNDArray.mulScalarIntInt64 RawNDArray.intView RawNDArray.map
  rw [List.map_map, List.map_map]
  apply List.map_congr_left
  intro v hv
  let q : Int := v.toInt * (R : Int) / (denom : Int)
  have hMul :
      (Int64.ofInt (v.toInt * (R : Int))).toInt =
        v.toInt * (R : Int) :=
    RawNDArray.cell_roundtrip_mul_nat hR (hBC v hv)
  have hqMem :
      q ∈ x.data.map (fun v => v.toInt * (R : Int) / (denom : Int)) :=
    List.mem_map.mpr ⟨v, hv, rfl⟩
  have hqSq :
      q.natAbs * q.natAbs ≤
        listIntL2Sq (x.data.map (fun v => v.toInt * (R : Int) / (denom : Int))) := by
    rw [listIntL2Sq]
    exact nat_single_le_sum _ _
      (List.mem_map.mpr ⟨q, hqMem, rfl⟩)
  have hqAbs : q.natAbs ≤ C :=
    nat_le_of_sq_le_sq (Nat.le_trans hqSq hFloorBound)
  have hqRange :=
    Int64.toInt_range_of_natAbs_le_maxValue (Nat.le_trans hqAbs hC)
  dsimp [q] at hqRange ⊢
  rw [hMul]
  exact Int64.toInt_ofInt_of_in_range hqRange.1 hqRange.2

/-- L1 variant of the floor-division round-trip bridge. The caller
    supplies an aggregate L1 bound on the floor-scaled row; each cell is
    then individually within the Int64 public `C` range. -/
private theorem RawNDArray.floorDivScalarPositiveFloorInt64_mulScalar_intView_data_eq_l1
    (x : RawNDArray Int64) {R C denom : Nat}
    (hR : R ≤ C)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hFloorBound :
      listIntAbsSum (x.data.map (fun v => (v.toInt * (R : Int)) / (denom : Int))) ≤
        C)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    (RawNDArray.floorDivScalarPositiveFloorInt64
        (RawNDArray.mulScalarIntInt64 (R : Int) x) denom).intView.data =
      x.data.map (fun v => (v.toInt * (R : Int)) / (denom : Int)) := by
  unfold RawNDArray.floorDivScalarPositiveFloorInt64
    RawNDArray.mulScalarIntInt64 RawNDArray.intView RawNDArray.map
  rw [List.map_map, List.map_map]
  apply List.map_congr_left
  intro v hv
  let q : Int := v.toInt * (R : Int) / (denom : Int)
  have hMul :
      (Int64.ofInt (v.toInt * (R : Int))).toInt =
        v.toInt * (R : Int) :=
    RawNDArray.cell_roundtrip_mul_nat hR (hBC v hv)
  have hqMem :
      q ∈ x.data.map (fun v => v.toInt * (R : Int) / (denom : Int)) :=
    List.mem_map.mpr ⟨v, hv, rfl⟩
  have hqAbs :
      q.natAbs ≤
        listIntAbsSum (x.data.map (fun v => v.toInt * (R : Int) / (denom : Int))) := by
    rw [listIntAbsSum]
    exact nat_single_le_sum _ _
      (List.mem_map.mpr ⟨q, hqMem, rfl⟩)
  have hqRange :=
    Int64.toInt_range_of_natAbs_le_maxValue
      (Nat.le_trans (Nat.le_trans hqAbs hFloorBound) hC)
  dsimp [q] at hqRange ⊢
  rw [hMul]
  exact Int64.toInt_ofInt_of_in_range hqRange.1 hqRange.2

/-- Proof-only scalar row view of the floor-division plus row-width-slack
    L1 clip. The executable row-wise raw definition below bridges to this
    spec one row at a time. -/
def RawNDArray.l1ClipInt64FloorSlack
    (C rowWidth : Nat) (x : RawNDArray Int64) : RawNDArray Int64 :=
  let norm := RawNDArray.sumIntCells (RawNDArray.absInt64 x)
  if norm ≤ (C : Int) then x else
    let denom := norm.toNat
    let internalC := C - rowWidth
    RawNDArray.floorDivScalarPositiveFloorInt64
      (RawNDArray.mulScalarIntInt64 (internalC : Int) x) denom

theorem RawNDArray.l1ClipInt64FloorSlack_shape
    (C rowWidth : Nat) (x : RawNDArray Int64) :
    (x.l1ClipInt64FloorSlack C rowWidth).shape = x.shape := by
  unfold RawNDArray.l1ClipInt64FloorSlack
  by_cases h : RawNDArray.sumIntCells (RawNDArray.absInt64 x) ≤ (C : Int)
  · rw [if_pos h]
  · rw [if_neg h]
    rw [RawNDArray.floorDivScalarPositiveFloorInt64_shape,
      RawNDArray.mulScalarIntInt64_shape]

theorem RawNDArray.l1ClipInt64FloorSlack_data_length
    (C rowWidth : Nat) (x : RawNDArray Int64) :
    (x.l1ClipInt64FloorSlack C rowWidth).data.length = x.data.length := by
  unfold RawNDArray.l1ClipInt64FloorSlack
  by_cases h : RawNDArray.sumIntCells (RawNDArray.absInt64 x) ≤ (C : Int)
  · rw [if_pos h]
  · rw [if_neg h]
    rw [RawNDArray.floorDivScalarPositiveFloorInt64_data_length,
      RawNDArray.mulScalarIntInt64_data_length]

/-- Proof-only scalar row view of the floor-division plus radius-slack
    L2 clip. The vectorized runtime definition below is bridged to this
    row spec by row-slice lemmas; this scalar form keeps the soundness
    proof focused on the exact integer arithmetic. -/
def RawNDArray.l2ClipInt64FloorSlack
    (C rowWidth : Nat) (x : RawNDArray Int64) : RawNDArray Int64 :=
  let sqSum := RawNDArray.sumIntCells (RawNDArray.squareInt64 x)
  if sqSum ≤ (C : Int) * (C : Int) then
    x
  else
    let sqSumNat := sqSum.toNat
    let root := ScalarPrim.natIsqrt sqSumNat
    let denom :=
      if (root : Int) * (root : Int) < sqSum then root + 1 else root
    let internalC := C - ceilSqrt rowWidth
    RawNDArray.floorDivScalarPositiveFloorInt64
      (RawNDArray.mulScalarIntInt64 (internalC : Int) x) denom

theorem RawNDArray.l2ClipInt64FloorSlack_shape
    (C rowWidth : Nat) (x : RawNDArray Int64) :
    (x.l2ClipInt64FloorSlack C rowWidth).shape = x.shape := by
  unfold RawNDArray.l2ClipInt64FloorSlack
  by_cases h : RawNDArray.sumIntCells (RawNDArray.squareInt64 x) ≤
      ((C : Int) * (C : Int))
  · rw [if_pos h]
  · rw [if_neg h]
    rw [RawNDArray.floorDivScalarPositiveFloorInt64_shape,
      RawNDArray.mulScalarIntInt64_shape]

theorem RawNDArray.l2ClipInt64FloorSlack_data_length
    (C rowWidth : Nat) (x : RawNDArray Int64) :
    (x.l2ClipInt64FloorSlack C rowWidth).data.length = x.data.length := by
  unfold RawNDArray.l2ClipInt64FloorSlack
  by_cases h : RawNDArray.sumIntCells (RawNDArray.squareInt64 x) ≤
      ((C : Int) * (C : Int))
  · rw [if_pos h]
  · rw [if_neg h]
    rw [RawNDArray.floorDivScalarPositiveFloorInt64_data_length,
      RawNDArray.mulScalarIntInt64_data_length]

theorem RawNDArray.l1Clip_cells_in_int64_range {C : Nat} (x : RawNDArray Int64)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    ∀ z ∈ (x.intView.l1Clip C).data,
      Int64.minValue.toInt ≤ z ∧ z ≤ Int64.maxValue.toInt := by
  intro z hz
  unfold l1Clip at hz
  split_ifs at hz with h
  · -- unscaled: cells are intView's cells = Int64.toInt of original
    have : z ∈ x.intView.data := hz
    obtain ⟨v, _, hv⟩ := List.mem_map.mp this
    subst hv; exact int64_range_of_int64_toInt v
  · -- scaled branch: cells have natAbs ≤ C
    obtain ⟨v, hv_mem, hv_eq⟩ := List.mem_map.mp hz
    subst hv_eq
    -- v ∈ x.intView.data, so v = w.toInt for some w : Int64
    obtain ⟨w, hw_mem, hw⟩ := List.mem_map.mp hv_mem
    subst hw
    push Not at h
    have hN : 0 < x.intView.l1Norm := Nat.lt_of_le_of_lt (Nat.zero_le _) h
    have hbound : (Int.tdiv (w.toInt * (C : Int)) (x.intView.l1Norm : Int)).natAbs ≤ C := by
      rw [Int.natAbs_tdiv]
      rw [Int.natAbs_mul, Int.natAbs_natCast, Int.natAbs_natCast]
      have hsingle : w.toInt.natAbs ≤ x.intView.l1Norm := by
        rw [l1Norm_eq_sum_map_natAbs]
        apply nat_single_le_sum
        refine List.mem_map.mpr ⟨w.toInt, ?_, rfl⟩
        exact List.mem_map.mpr ⟨w, hw_mem, rfl⟩
      calc (w.toInt.natAbs * C) / x.intView.l1Norm
          ≤ (x.intView.l1Norm * C) / x.intView.l1Norm :=
            Nat.div_le_div_right (Nat.mul_le_mul_right C hsingle)
        _ = C := Nat.mul_div_cancel_left _ hN
    exact int64_range_of_natAbs_le (Nat.le_trans hbound hC)

/-- Bridge correctness: under the per-cell strict guard
    (`v.toInt.natAbs < 2^63` so no `Int64.minValue`), the B·C overflow
    guard, and `C ≤ Int64.maxValue.toInt.natAbs`, the compositional
    `l1ClipInt64` equals the math view `l1Clip`. Delegates to the
    Native-flavored equivalence; the two defs share the same body
    after Target 2 step 3 boundary retirement. -/
theorem RawNDArray.l1ClipInt64_intView_eq (C : Nat) (x : RawNDArray Int64)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    (x.l1ClipInt64 C).intView = x.intView.l1Clip C :=
  RawNDArray.l1ClipInt64Native_intView_eq x C hStrict hBC hC

/-- Output L1 norm bound, under the standard overflow guards. -/
theorem RawNDArray.l1NormInt64_l1ClipInt64_le (C : Nat) (x : RawNDArray Int64)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    (x.l1ClipInt64 C).l1NormInt64 ≤ C := by
  rw [l1NormInt64_eq, l1ClipInt64_intView_eq C x hStrict hBC hC]
  exact l1Norm_l1Clip_le C x.intView

/-- **Equivalence theorem** `l1ClipInt64 C x = l1ClipInt64Native C x`
    holds *unconditionally* after the Target 2 step 3 boundary
    retirement: both defs share the same composition body, so the
    equality is definitional. -/
theorem RawNDArray.l1ClipInt64_eq_l1ClipInt64Native
    (x : RawNDArray Int64) (C : Nat) :
    x.l1ClipInt64 C = x.l1ClipInt64Native C := rfl

/-- Every output cell of the math L1 clip has magnitude ≤ C: the
    unscaled branch bounds a cell by the whole L1 norm (≤ C), the
    scaled branch by the scaling calculation. Feeds the clip rules'
    proven `linf` output fact. -/
theorem RawNDArray.l1Clip_cells_natAbs_le (C : Nat) (x : RawNDArray Int) :
    ∀ z ∈ (x.l1Clip C).data, z.natAbs ≤ C := by
  intro z hz
  unfold l1Clip at hz
  split_ifs at hz with h
  · calc z.natAbs
        ≤ x.l1Norm := by
          rw [l1Norm_eq_sum_map_natAbs]
          exact nat_single_le_sum _ _ (List.mem_map.mpr ⟨z, hz, rfl⟩)
      _ ≤ C := h
  · obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hz
    push Not at h
    have hN : 0 < x.l1Norm := Nat.lt_of_le_of_lt (Nat.zero_le _) h
    rw [Int.natAbs_tdiv, Int.natAbs_mul, Int.natAbs_natCast, Int.natAbs_natCast]
    calc v.natAbs * C / x.l1Norm
        ≤ x.l1Norm * C / x.l1Norm :=
          Nat.div_le_div_right (Nat.mul_le_mul_right C (by
            rw [l1Norm_eq_sum_map_natAbs]
            exact nat_single_le_sum _ _ (List.mem_map.mpr ⟨v, hv, rfl⟩)))
      _ = C := Nat.mul_div_cancel_left _ hN

theorem RawNDArray.checkLinfLe_l1ClipInt64 (C : Nat) (x : RawNDArray Int64)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkLinfLe C (x.l1ClipInt64 C) := by
  intro c hc
  have hmem : c.toInt ∈ (x.l1ClipInt64 C).intView.data :=
    List.mem_map.mpr ⟨c, hc, rfl⟩
  rw [l1ClipInt64_intView_eq C x hStrict hBC hC] at hmem
  exact l1Clip_cells_natAbs_le C x.intView c.toInt hmem

theorem RawNDArray.checkL1Le_l1ClipInt64FloorSlack
    (C rowWidth : Nat) (x : RawNDArray Int64)
    (hWidth : x.data.length = rowWidth)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    (x.l1ClipInt64FloorSlack C rowWidth).l1NormInt64 ≤ C := by
  show (x.l1ClipInt64FloorSlack C rowWidth).intView.l1Norm ≤ C
  unfold RawNDArray.l1ClipInt64FloorSlack
  let norm := RawNDArray.sumIntCells (RawNDArray.absInt64 x)
  have hNorm : norm = (x.intView.l1Norm : Int) := by
    dsimp [norm]
    exact RawNDArray.sumIntCells_absInt64_eq_intView_l1Norm x hStrict
  by_cases hLe : norm ≤ (C : Int)
  · rw [if_pos hLe]
    have hCast : (x.intView.l1Norm : Int) ≤ (C : Int) := by
      simpa [hNorm] using hLe
    exact Int.ofNat_le.mp hCast
  · rw [if_neg hLe]
    let denom := norm.toNat
    let R := C - rowWidth
    let xs := x.data.map Int64.toInt
    change
      ((RawNDArray.floorDivScalarPositiveFloorInt64
          (RawNDArray.mulScalarIntInt64 (R : Int) x) denom).intView).l1Norm ≤ C
    have hNormGt : C < x.intView.l1Norm := by
      push Not at hLe
      have hCast : (C : Int) < (x.intView.l1Norm : Int) := by
        calc
          (C : Int) < norm := hLe
          _ = (x.intView.l1Norm : Int) := hNorm
      exact Int.ofNat_lt.mp hCast
    have hDenEq : denom = x.intView.l1Norm := by
      dsimp [denom]
      rw [hNorm]
      exact Int.toNat_natCast _
    have hDenPos : 0 < denom := by
      rw [hDenEq]
      exact Nat.lt_of_le_of_lt (Nat.zero_le _) hNormGt
    have hRleC : R ≤ C := by
      dsimp [R]
      exact Nat.sub_le _ _
    have htrunc :
        listIntAbsSum (xs.map (fun v => Int.tdiv (v * (R : Int)) (denom : Int))) ≤ R := by
      have hclip := RawNDArray.l1Norm_l1Clip_le R x.intView
      have hnotR : ¬ x.intView.l1Norm ≤ R := by
        intro hRnorm
        exact Nat.not_lt_of_ge (Nat.le_trans hRnorm hRleC) hNormGt
      unfold RawNDArray.l1Clip at hclip
      rw [if_neg hnotR] at hclip
      rw [RawNDArray.l1Norm_eq_sum_map_natAbs] at hclip
      simpa [xs, listIntAbsSum, RawNDArray.intView, RawNDArray.map, hDenEq,
        List.map_map] using hclip
    have hfloor :
        listIntAbsSum (xs.map (fun v => (v * (R : Int)) / (denom : Int))) ≤ C := by
      by_cases hSlack : rowWidth ≤ C
      · have hRS : R + xs.length ≤ C := by
          dsimp [R, xs]
          rw [List.length_map, hWidth]
          exact (Nat.sub_add_cancel hSlack).le
        exact listIntAbsSum_floor_div_le_radius
          (xs := xs) (R := R) (C := C) (denom := denom) hDenPos htrunc hRS
      · have hCWidth : C ≤ rowWidth := Nat.le_of_not_ge hSlack
        have hR0 : R = 0 := by
          dsimp [R]
          exact Nat.sub_eq_zero_of_le hCWidth
        have hzero :
            xs.map (fun v => (v * (R : Int)) / (denom : Int)) =
              xs.map (fun _ => (0 : Int)) := by
          apply List.map_congr_left
          intro v _
          rw [hR0]
          simp
        rw [hzero]
        simp [listIntAbsSum]
    have hData :=
      RawNDArray.floorDivScalarPositiveFloorInt64_mulScalar_intView_data_eq_l1
        (x := x) (R := R) (C := C) (denom := denom) hRleC hBC
        (by simpa [xs] using hfloor) hC
    rw [RawNDArray.l1Norm_eq_sum_map_natAbs]
    rw [hData]
    simpa [xs, listIntAbsSum] using hfloor

theorem RawNDArray.checkLinfLe_l1ClipInt64FloorSlack
    (C rowWidth : Nat) (x : RawNDArray Int64)
    (hWidth : x.data.length = rowWidth)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkLinfLe C (x.l1ClipInt64FloorSlack C rowWidth) := by
  intro c hc
  have hcell :
      c.toInt.natAbs ≤ (x.l1ClipInt64FloorSlack C rowWidth).l1NormInt64 := by
    rw [RawNDArray.l1NormInt64_eq, RawNDArray.l1Norm_eq_sum_map_natAbs]
    exact nat_single_le_sum _ _ (List.mem_map.mpr ⟨c.toInt,
      List.mem_map.mpr ⟨c, hc, rfl⟩, rfl⟩)
  exact Nat.le_trans hcell
    (RawNDArray.checkL1Le_l1ClipInt64FloorSlack
      C rowWidth x hWidth hStrict hBC hC)

/-! ### Int64-side L2 machinery

Token-for-token mirror of the Int64 L1 bridge above: the math clip
lives on `intView`, the fixed-width op maps back through
`Int64.ofInt`, and the round-trip is exact under the same
`C ≤ Int64.maxValue.toInt.natAbs` guard (each scaled cell has
`|cell| ≤ C` since the ceiling-sqrt divisor dominates every single
cell's magnitude). -/

/-- Per-cell square round-trip: `(v * v).toInt = (v.toInt.natAbs²)` as
    an Int, under the per-cell B² overflow guard. Used as the inductive
    base for L2's Lemma 1 (sum of squares equality). -/
private theorem RawNDArray.cell_roundtrip_square
    {v : Int64} (hSq : v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63) :
    (v * v).toInt = ((v.toInt.natAbs * v.toInt.natAbs : Nat) : Int) := by
  rw [Int64.toInt_mul]
  -- (v.toInt * v.toInt).bmod 2^64 = bmod is identity under range
  -- v.toInt² = (v.toInt.natAbs : Int)² since x² = |x|²
  have hSqInt : v.toInt * v.toInt = ((v.toInt.natAbs * v.toInt.natAbs : Nat) : Int) := by
    -- Use n² = |n|² and |n| = (n.natAbs : Int)
    have hAbsNat : |v.toInt| = (v.toInt.natAbs : Int) := Int.abs_eq_natAbs v.toInt
    have hSqAbs : v.toInt * v.toInt = |v.toInt| * |v.toInt| := by
      rcases lt_or_ge v.toInt 0 with hneg | hnn
      · have habs : |v.toInt| = -v.toInt := abs_of_neg hneg
        rw [habs]; ring
      · have habs : |v.toInt| = v.toInt := abs_of_nonneg hnn
        rw [habs]
    rw [hSqAbs, hAbsNat]
    push_cast; ring
  rw [hSqInt]
  apply Int.bmod_eq_of_le
  · -- -(2^64)/2 ≤ natAbs² (nonneg since natAbs ≥ 0)
    have hPow : -((2 ^ 64 : Nat) : Int) / 2 = -2 ^ 63 := by decide
    have hnn : (0 : Int) ≤ ((v.toInt.natAbs * v.toInt.natAbs : Nat) : Int) :=
      Int.natCast_nonneg _
    omega
  · -- natAbs² < (2^64 + 1) / 2 = 2^63 (from hSq)
    have hPow : (((2 ^ 64 : Nat) : Int) + 1) / 2 = 2 ^ 63 := by decide
    have hSqInt : ((v.toInt.natAbs * v.toInt.natAbs : Nat) : Int) < (2 ^ 63 : Int) :=
      by exact_mod_cast hSq
    omega

/-- The native form's ceiling-sqrt expression
    `if natIsqrt m * natIsqrt m < m then natIsqrt m + 1 else natIsqrt m`
    equals the math `ceilSqrt m`. Used to bridge the native and math
    L2 clip divisors. ceilSqrt uses `= m` discriminator while the
    native uses `< m`, but they're equivalent: Nat.sqrt always gives
    sqrt² ≤ m, so the only two cases are sqrt² = m or sqrt² < m. -/
theorem RawNDArray.natIsqrt_ceiling_eq_ceilSqrt (m : Nat) :
    (if (ScalarPrim.natIsqrt m) * (ScalarPrim.natIsqrt m) < m then
       ScalarPrim.natIsqrt m + 1
     else
       ScalarPrim.natIsqrt m)
    = ceilSqrt m := by
  by_cases h : m.sqrt * m.sqrt < m
  · -- LHS: floor + 1, RHS: also floor + 1 (since sqrt²<m → ¬sqrt²=m)
    have hne : ¬ m.sqrt * m.sqrt = m := Nat.ne_of_lt h
    simp [ScalarPrim.natIsqrt, ceilSqrt, h, hne]
  · -- LHS: floor, RHS: floor (since ¬<m and ≤m together give =m)
    have hle : m.sqrt * m.sqrt ≤ m := Nat.sqrt_le m
    have heq : m.sqrt * m.sqrt = m := by omega
    simp [ScalarPrim.natIsqrt, ceilSqrt, heq]

private theorem RawNDArray.ceilBumpInt_eq_if (r : Nat) (m : Int) :
    ((r : Int) + if (r : Int) * (r : Int) < m then 1 else 0) =
      if (r : Int) * (r : Int) < m then (r : Int) + 1 else (r : Int) := by
  by_cases h : (r : Int) * (r : Int) < m <;> simp [h]

private theorem RawNDArray.rowCeilSqrtInt_getD_of_getElem?
    {rows : RawNDArray Int} {i : Nat} {m : Int}
    (h : rows.data[i]? = some m) :
    (rows.rowCeilSqrtInt.data[i]?).getD 1 =
      if (ScalarPrim.natIsqrt m.toNat : Int) *
          (ScalarPrim.natIsqrt m.toNat : Int) < m then
        (ScalarPrim.natIsqrt m.toNat : Int) + 1
      else
        (ScalarPrim.natIsqrt m.toNat : Int) := by
  dsimp [RawNDArray.rowCeilSqrtInt, RawNDArray.rowFloorSqrtInt,
    RawNDArray.mulRowsInt, RawNDArray.ltRowsInt, RawNDArray.boolToIntRows,
    RawNDArray.addRowsInt, RawNDArray.map]
  simp [List.getElem?_zipWith, h, RawNDArray.ceilBumpInt_eq_if]

def RawNDArray.isqrtStepNat (n : Nat) (state : Nat × Nat) : Nat × Nat :=
  let lo := state.1
  let hi := state.2
  let mid := (lo + hi + 1) / 2
  if mid ≤ n / mid then (mid, hi) else (lo, mid - 1)

def RawNDArray.isqrtLoopNat (n : Nat) : Nat → Nat × Nat → Nat × Nat
  | 0, st => st
  | k + 1, st => RawNDArray.isqrtLoopNat n k (RawNDArray.isqrtStepNat n st)

def RawNDArray.isqrtWidth (state : Nat × Nat) : Nat :=
  state.2 - state.1

theorem RawNDArray.isqrtStepOk_iff {n mid : Nat} (hmid : 0 < mid) :
    mid ≤ n / mid ↔ mid * mid ≤ n := by
  exact Nat.le_div_iff_mul_le hmid

theorem RawNDArray.isqrtStep_preserves (n lo hi : Nat)
    (hlo : lo ≤ Nat.sqrt n) (hhi : Nat.sqrt n ≤ hi)
    (hlohi : lo < hi) :
    let st' := RawNDArray.isqrtStepNat n (lo, hi)
    st'.1 ≤ Nat.sqrt n ∧ Nat.sqrt n ≤ st'.2 := by
  dsimp [RawNDArray.isqrtStepNat]
  let mid := (lo + hi + 1) / 2
  have hmid_pos : 0 < mid := by
    dsimp [mid]
    have hge2 : 2 ≤ lo + hi + 1 := by omega
    exact Nat.div_pos hge2 (by decide)
  by_cases hok : mid ≤ n / mid
  · rw [if_pos hok]
    have hmidsq : mid * mid ≤ n := (RawNDArray.isqrtStepOk_iff hmid_pos).mp hok
    exact ⟨(Nat.le_sqrt).mpr hmidsq, hhi⟩
  · rw [if_neg hok]
    have hmidsq_not : ¬ mid * mid ≤ n := by
      intro h
      exact hok ((RawNDArray.isqrtStepOk_iff hmid_pos).mpr h)
    have hslt : Nat.sqrt n < mid := by
      by_contra hnot
      have hle : mid ≤ Nat.sqrt n := Nat.le_of_not_gt hnot
      have hsq : mid * mid ≤ n := (Nat.le_sqrt).mp hle
      exact hmidsq_not hsq
    exact ⟨hlo, Nat.le_pred_of_lt hslt⟩

theorem RawNDArray.isqrtStep_preserves_le (n lo hi : Nat)
    (hlo : lo ≤ Nat.sqrt n) (hhi : Nat.sqrt n ≤ hi) :
    let st' := RawNDArray.isqrtStepNat n (lo, hi)
    st'.1 ≤ Nat.sqrt n ∧ Nat.sqrt n ≤ st'.2 := by
  by_cases hlt : lo < hi
  · exact RawNDArray.isqrtStep_preserves n lo hi hlo hhi hlt
  · have hle : hi ≤ lo := Nat.le_of_not_gt hlt
    have heq : lo = Nat.sqrt n ∧ hi = Nat.sqrt n := by omega
    rcases heq with ⟨rfl, rfl⟩
    dsimp [RawNDArray.isqrtStepNat]
    have hmid : (Nat.sqrt n + Nat.sqrt n + 1) / 2 = Nat.sqrt n := by omega
    rw [hmid]
    have hok : Nat.sqrt n ≤ n / Nat.sqrt n := by
      by_cases hz : Nat.sqrt n = 0
      · rw [hz]; exact Nat.zero_le _
      · have hpos : 0 < Nat.sqrt n := Nat.pos_of_ne_zero hz
        exact (RawNDArray.isqrtStepOk_iff hpos).mpr ((Nat.le_sqrt).mp le_rfl)
    rw [if_pos hok]
    exact ⟨le_rfl, le_rfl⟩

theorem RawNDArray.isqrtStep_width_halves (n lo hi : Nat)
    (hlo : lo ≤ Nat.sqrt n) (hhi : Nat.sqrt n ≤ hi) :
    RawNDArray.isqrtWidth (RawNDArray.isqrtStepNat n (lo, hi)) ≤
      (hi - lo) / 2 := by
  dsimp [RawNDArray.isqrtStepNat, RawNDArray.isqrtWidth]
  let mid := (lo + hi + 1) / 2
  have hmidle : mid ≤ hi := by
    dsimp [mid]
    have hle : lo ≤ hi := Nat.le_trans hlo hhi
    have hlt : lo + hi + 1 < (hi + 1) * 2 := by omega
    have hdivlt : (lo + hi + 1) / 2 < hi + 1 :=
      (Nat.div_lt_iff_lt_mul (by decide : 0 < 2)).mpr hlt
    exact Nat.le_of_lt_succ hdivlt
  by_cases hok : mid ≤ n / mid
  · rw [if_pos hok]
    dsimp
    omega
  · rw [if_neg hok]
    dsimp
    have hmid_pos : 0 < mid := by
      dsimp [mid]
      by_cases hz : lo + hi + 1 < 2
      · have hlo0 : lo = 0 := by omega
        have hhi0 : hi = 0 := by omega
        subst lo; subst hi
        dsimp [mid] at hok
        simp at hok
      · exact Nat.div_pos (Nat.le_of_not_gt hz) (by decide)
    have hmidsq_not : ¬ mid * mid ≤ n := by
      intro h
      exact hok ((RawNDArray.isqrtStepOk_iff hmid_pos).mpr h)
    have hslt : Nat.sqrt n < mid := by
      by_contra hnot
      have hle : mid ≤ Nat.sqrt n := Nat.le_of_not_gt hnot
      have hsq : mid * mid ≤ n := (Nat.le_sqrt).mp hle
      exact hmidsq_not hsq
    have hlomid : lo ≤ mid - 1 := Nat.le_pred_of_lt (Nat.lt_of_le_of_lt hlo hslt)
    omega

theorem RawNDArray.isqrtLoop_preserves (n fuel : Nat) (st : Nat × Nat)
    (hlo : st.1 ≤ Nat.sqrt n) (hhi : Nat.sqrt n ≤ st.2) :
    let out := RawNDArray.isqrtLoopNat n fuel st
    out.1 ≤ Nat.sqrt n ∧ Nat.sqrt n ≤ out.2 := by
  induction fuel generalizing st with
  | zero => exact ⟨hlo, hhi⟩
  | succ fuel ih =>
      dsimp [RawNDArray.isqrtLoopNat]
      have hs := RawNDArray.isqrtStep_preserves_le n st.1 st.2 hlo hhi
      exact ih (RawNDArray.isqrtStepNat n st) hs.1 hs.2

theorem RawNDArray.isqrtLoop_width_bound (n fuel : Nat) (st : Nat × Nat)
    (hlo : st.1 ≤ Nat.sqrt n) (hhi : Nat.sqrt n ≤ st.2) :
    RawNDArray.isqrtWidth (RawNDArray.isqrtLoopNat n fuel st) ≤
      RawNDArray.isqrtWidth st / 2 ^ fuel := by
  induction fuel generalizing st with
  | zero => simp [RawNDArray.isqrtLoopNat, RawNDArray.isqrtWidth]
  | succ fuel ih =>
      dsimp [RawNDArray.isqrtLoopNat]
      have hs := RawNDArray.isqrtStep_preserves_le n st.1 st.2 hlo hhi
      have hstep := RawNDArray.isqrtStep_width_halves n st.1 st.2 hlo hhi
      have hind := ih (RawNDArray.isqrtStepNat n st) hs.1 hs.2
      calc RawNDArray.isqrtWidth
              (RawNDArray.isqrtLoopNat n fuel (RawNDArray.isqrtStepNat n st))
          ≤ RawNDArray.isqrtWidth (RawNDArray.isqrtStepNat n st) / 2 ^ fuel := hind
        _ ≤ (RawNDArray.isqrtWidth st / 2) / 2 ^ fuel :=
            Nat.div_le_div_right hstep
        _ = RawNDArray.isqrtWidth st / 2 ^ (fuel + 1) := by
            rw [Nat.div_div_eq_div_mul, pow_succ]
            ring_nf

theorem RawNDArray.isqrtLoop32_eq_sqrt {n hi : Nat}
    (hhi : Nat.sqrt n ≤ hi) (hwidth : hi / 2 ^ 32 = 0) :
    (RawNDArray.isqrtLoopNat n 32 (0, hi)).1 = Nat.sqrt n := by
  have hp := RawNDArray.isqrtLoop_preserves n 32 (0, hi) (Nat.zero_le _) hhi
  have hw := RawNDArray.isqrtLoop_width_bound n 32 (0, hi) (Nat.zero_le _) hhi
  have hw' :
      RawNDArray.isqrtWidth (RawNDArray.isqrtLoopNat n 32 (0, hi)) ≤
        hi / 2 ^ 32 := by
    change RawNDArray.isqrtWidth (RawNDArray.isqrtLoopNat n 32 (0, hi)) ≤
      hi / 2 ^ 32 at hw
    exact hw
  have hw0 : RawNDArray.isqrtWidth (RawNDArray.isqrtLoopNat n 32 (0, hi)) = 0 := by
    rw [hwidth] at hw'
    exact Nat.eq_zero_of_le_zero hw'
  have hle :
      (RawNDArray.isqrtLoopNat n 32 (0, hi)).1 ≤
        (RawNDArray.isqrtLoopNat n 32 (0, hi)).2 :=
    Nat.le_trans hp.1 hp.2
  have heq :
      (RawNDArray.isqrtLoopNat n 32 (0, hi)).2 =
        (RawNDArray.isqrtLoopNat n 32 (0, hi)).1 := by
    have hle' :
        (RawNDArray.isqrtLoopNat n 32 (0, hi)).2 ≤
          (RawNDArray.isqrtLoopNat n 32 (0, hi)).1 :=
      (Nat.sub_eq_zero_iff_le).mp hw0
    omega
  omega

theorem RawNDArray.sqrt_le_4294967295 {n : Nat}
    (hn : n ≤ 9223372036854775807) :
    Nat.sqrt n ≤ 4294967295 := by
  have hlt : n < 3037000500 * 3037000500 := by omega
  have hslt : Nat.sqrt n < 3037000500 := (Nat.sqrt_lt).mpr hlt
  omega

theorem RawNDArray.isqrtLoop32_4294967295_eq_sqrt {n : Nat}
    (hn : n ≤ 9223372036854775807) :
    (RawNDArray.isqrtLoopNat n 32 (0, 4294967295)).1 = Nat.sqrt n := by
  apply RawNDArray.isqrtLoop32_eq_sqrt
  · exact RawNDArray.sqrt_le_4294967295 hn
  · norm_num

def RawNDArray.isqrtStepInt (n lo hi : Int) : Int × Int :=
  let mid := Int.fdiv (lo + hi + 1) 2
  if mid ≤ Int.fdiv n mid then (mid, hi) else (lo, mid - 1)

def RawNDArray.isqrtLoopInt (n : Int) :
    Nat → Int → Int → Int × Int
  | 0, lo, hi => (lo, hi)
  | k + 1, lo, hi =>
      let p := RawNDArray.isqrtStepInt n lo hi
      RawNDArray.isqrtLoopInt n k p.1 p.2

theorem RawNDArray.isqrtStepInt_eq_nat (n lo hi : Nat) :
    RawNDArray.isqrtStepInt (n : Int) (lo : Int) (hi : Int) =
      let p := RawNDArray.isqrtStepNat n (lo, hi); ((p.1 : Int), (p.2 : Int)) := by
  dsimp [RawNDArray.isqrtStepInt, RawNDArray.isqrtStepNat]
  have hmid :
      Int.fdiv ((lo : Int) + (hi : Int) + 1) 2 =
        (((lo + hi + 1) / 2 : Nat) : Int) := by
    rw [Int.fdiv_eq_ediv_of_nonneg _ (by norm_num : (0 : Int) ≤ 2)]
    calc
      ((lo : Int) + (hi : Int) + 1) / (2 : Int)
          = ((lo + hi + 1 : Nat) : Int) / ((2 : Nat) : Int) := by norm_num
      _ = (((lo + hi + 1) / 2 : Nat) : Int) := by rw [← Int.natCast_ediv]
  rw [hmid]
  have hok :
      (((lo + hi + 1) / 2 : Nat) : Int) ≤
          Int.fdiv (n : Int) (((lo + hi + 1) / 2 : Nat) : Int) ↔
        (lo + hi + 1) / 2 ≤ n / ((lo + hi + 1) / 2) := by
    rw [Int.fdiv_eq_ediv_of_nonneg _ (by positivity)]
    have hcast :
        ((n : Int) / (((lo + hi + 1) / 2 : Nat) : Int)) =
          ((n / ((lo + hi + 1) / 2) : Nat) : Int) := by
      rw [← Int.natCast_ediv]
    rw [hcast]
    exact Int.ofNat_le
  by_cases h : (lo + hi + 1) / 2 ≤ n / ((lo + hi + 1) / 2)
  · rw [if_pos h, if_pos (hok.mpr h)]
  · rw [if_neg h, if_neg (mt hok.mp h)]
    have hpos : 0 < (lo + hi + 1) / 2 := by
      by_contra hzpos
      have hz : (lo + hi + 1) / 2 = 0 := Nat.eq_zero_of_not_pos hzpos
      rw [hz] at h
      omega
    apply Prod.ext <;> simp
    omega

theorem RawNDArray.isqrtLoopInt_eq_nat (n fuel lo hi : Nat) :
    RawNDArray.isqrtLoopInt (n : Int) fuel (lo : Int) (hi : Int) =
      let p := RawNDArray.isqrtLoopNat n fuel (lo, hi); ((p.1 : Int), (p.2 : Int)) := by
  induction fuel generalizing n lo hi with
  | zero => simp [RawNDArray.isqrtLoopInt, RawNDArray.isqrtLoopNat]
  | succ fuel ih =>
      dsimp [RawNDArray.isqrtLoopInt, RawNDArray.isqrtLoopNat]
      rw [RawNDArray.isqrtStepInt_eq_nat]
      exact ih n (RawNDArray.isqrtStepNat n (lo, hi)).1 (RawNDArray.isqrtStepNat n (lo, hi)).2

theorem RawNDArray.isqrtLoopInt32_eq_natIsqrt {n : Int}
    (hnonneg : 0 ≤ n) (hbound : n.toNat ≤ 9223372036854775807) :
    (RawNDArray.isqrtLoopInt n 32 0 4294967295).1 =
      (ScalarPrim.natIsqrt n.toNat : Int) := by
  have hncast : (n.toNat : Int) = n := Int.toNat_of_nonneg hnonneg
  rw [← hncast]
  have h := RawNDArray.isqrtLoopInt_eq_nat n.toNat 32 0 4294967295
  change (RawNDArray.isqrtLoopInt (↑n.toNat) 32 (↑(0 : Nat)) (↑(4294967295 : Nat))).1 = _
  rw [h]
  have hmax : max n 0 = n := max_eq_left hnonneg
  simp [RawNDArray.isqrtLoop32_4294967295_eq_sqrt hbound, ScalarPrim.natIsqrt, hmax]

def RawNDArray.rowFloorSqrtIntExecLoop (rows : RawNDArray Int) :
    Nat → RawNDArray Int → RawNDArray Int → RawNDArray Int × RawNDArray Int
  | 0, lo, hi => (lo, hi)
  | k + 1, lo, hi =>
      RawNDArray.rowFloorSqrtIntExecLoop rows k
        (RawNDArray.rowFloorSqrtIntExecStepLo rows lo hi)
        (RawNDArray.rowFloorSqrtIntExecStepHi rows lo hi)

theorem RawNDArray.rowFloorSqrtIntExecFallback_eq_loop (rows : RawNDArray Int) :
    rows.rowFloorSqrtIntExecFallback =
      (RawNDArray.rowFloorSqrtIntExecLoop rows 32
        (RawNDArray.constLikeRowsInt rows 0)
        (RawNDArray.constLikeRowsInt rows 4294967295)).1 := by
  rfl

private theorem List.getElem?_zip_of_eq_some {α β} {as : List α} {bs : List β}
    {i : Nat} {a : α} {b : β}
    (ha : as[i]? = some a) (hb : bs[i]? = some b) :
    (as.zip bs)[i]? = some (a, b) := by
  rw [List.getElem?_eq_some_iff] at ha hb ⊢
  obtain ⟨hia, ha⟩ := ha
  obtain ⟨hib, hb⟩ := hb
  have hiz : i < (as.zip bs).length := by
    simp [List.length_zip]
    exact ⟨hia, hib⟩
  refine ⟨hiz, ?_⟩
  rw [List.getElem_zip]
  simp [ha, hb]

theorem RawNDArray.rowFloorSqrtIntExecStepLo_getElem?
    (rows lo hi : RawNDArray Int) (i : Nat) :
    (RawNDArray.rowFloorSqrtIntExecStepLo rows lo hi).data[i]? =
      match rows.data[i]?, lo.data[i]?, hi.data[i]? with
      | some n, some l, some h => some (RawNDArray.isqrtStepInt n l h).1
      | _, _, _ => none := by
  simp [RawNDArray.rowFloorSqrtIntExecStepLo, RawNDArray.rowFloorSqrtIntExecStepOk,
    RawNDArray.rowFloorSqrtIntExecStepMid, RawNDArray.whereRowsInt,
    RawNDArray.leRowsInt, RawNDArray.floorDivConstRowsInt,
    RawNDArray.map, RawNDArray.addConstRowsInt,
    List.getElem?_zipWith, RawNDArray.isqrtStepInt]
  cases hrow : rows.data[i]? with
  | none => simp
  | some n =>
      cases hlo : lo.data[i]? with
      | none => simp
      | some l =>
          cases hhi : hi.data[i]? with
          | none => simp
          | some h =>
              simp
              have hz := List.getElem?_zip_of_eq_some
                (as := List.zipWith (fun x y => (x + y + 1).fdiv 2) lo.data hi.data)
                (bs := lo.data)
                (i := i)
                (a := (l + h + 1).fdiv 2) (b := l)
                (by simp [List.getElem?_zipWith, hlo, hhi]) hlo
              by_cases hok : (l + h + 1).fdiv 2 ≤ n.fdiv ((l + h + 1).fdiv 2)
              · simp [hz, hok]
              · simp [hz, hok]

theorem RawNDArray.rowFloorSqrtIntExecStepHi_getElem?
    (rows lo hi : RawNDArray Int) (i : Nat) :
    (RawNDArray.rowFloorSqrtIntExecStepHi rows lo hi).data[i]? =
      match rows.data[i]?, lo.data[i]?, hi.data[i]? with
      | some n, some l, some h => some (RawNDArray.isqrtStepInt n l h).2
      | _, _, _ => none := by
  simp [RawNDArray.rowFloorSqrtIntExecStepHi, RawNDArray.rowFloorSqrtIntExecStepOk,
    RawNDArray.rowFloorSqrtIntExecStepMid, RawNDArray.whereRowsInt,
    RawNDArray.leRowsInt, RawNDArray.subConstRowsInt,
    RawNDArray.floorDivConstRowsInt, RawNDArray.map, RawNDArray.addConstRowsInt,
    List.getElem?_zipWith, RawNDArray.isqrtStepInt]
  cases hrow : rows.data[i]? with
  | none => simp
  | some n =>
      cases hlo : lo.data[i]? with
      | none => simp
      | some l =>
          cases hhi : hi.data[i]? with
          | none => simp
          | some h =>
              simp
              have hz := List.getElem?_zip_of_eq_some
                (as := hi.data)
                (bs := List.zipWith (fun x y => (x + y + 1).fdiv 2 - 1) lo.data hi.data)
                (i := i)
                (a := h) (b := (l + h + 1).fdiv 2 - 1)
                hhi (by simp [List.getElem?_zipWith, hlo, hhi])
              by_cases hok : (l + h + 1).fdiv 2 ≤ n.fdiv ((l + h + 1).fdiv 2)
              · simp [hz, hok]
              · simp [hz, hok]

theorem RawNDArray.rowFloorSqrtIntExecStepLo_length
    (rows lo hi : RawNDArray Int)
    (hlo : lo.data.length = rows.data.length)
    (hhi : hi.data.length = rows.data.length) :
    (RawNDArray.rowFloorSqrtIntExecStepLo rows lo hi).data.length =
      rows.data.length := by
  simp [RawNDArray.rowFloorSqrtIntExecStepLo, RawNDArray.rowFloorSqrtIntExecStepOk,
    RawNDArray.rowFloorSqrtIntExecStepMid, RawNDArray.whereRowsInt,
    RawNDArray.leRowsInt, RawNDArray.floorDivConstRowsInt,
    RawNDArray.map, RawNDArray.addConstRowsInt,
    List.length_zipWith, List.length_zip, hlo, hhi]

theorem RawNDArray.rowFloorSqrtIntExecStepHi_length
    (rows lo hi : RawNDArray Int)
    (hlo : lo.data.length = rows.data.length)
    (hhi : hi.data.length = rows.data.length) :
    (RawNDArray.rowFloorSqrtIntExecStepHi rows lo hi).data.length =
      rows.data.length := by
  simp [RawNDArray.rowFloorSqrtIntExecStepHi, RawNDArray.rowFloorSqrtIntExecStepOk,
    RawNDArray.rowFloorSqrtIntExecStepMid, RawNDArray.whereRowsInt,
    RawNDArray.leRowsInt, RawNDArray.subConstRowsInt,
    RawNDArray.floorDivConstRowsInt, RawNDArray.map, RawNDArray.addConstRowsInt,
    List.length_zipWith, List.length_zip, hlo, hhi]

theorem RawNDArray.rowFloorSqrtIntExecLoop_getElem?
    (fuel : Nat) (rows lo hi : RawNDArray Int) (i : Nat)
    (hloLen : lo.data.length = rows.data.length)
    (hhiLen : hi.data.length = rows.data.length) :
    (((RawNDArray.rowFloorSqrtIntExecLoop rows fuel lo hi).1).data[i]? =
        match rows.data[i]?, lo.data[i]?, hi.data[i]? with
        | some n, some l, some h => some (RawNDArray.isqrtLoopInt n fuel l h).1
        | _, _, _ => none) ∧
    (((RawNDArray.rowFloorSqrtIntExecLoop rows fuel lo hi).2).data[i]? =
        match rows.data[i]?, lo.data[i]?, hi.data[i]? with
        | some n, some l, some h => some (RawNDArray.isqrtLoopInt n fuel l h).2
        | _, _, _ => none) := by
  induction fuel generalizing lo hi with
  | zero =>
      simp [RawNDArray.rowFloorSqrtIntExecLoop, RawNDArray.isqrtLoopInt]
      cases hrow : rows.data[i]? with
      | none =>
          have hrowLen : rows.data.length ≤ i :=
            (List.getElem?_eq_none_iff).mp hrow
          have hloNone : lo.data[i]? = none := by
            rw [List.getElem?_eq_none_iff, hloLen]
            exact hrowLen
          have hhiNone : hi.data[i]? = none := by
            rw [List.getElem?_eq_none_iff, hhiLen]
            exact hrowLen
          simp [hloNone, hhiNone]
      | some n =>
          rw [List.getElem?_eq_some_iff] at hrow
          obtain ⟨hiRows, _⟩ := hrow
          have hiLo : i < lo.data.length := by simpa [hloLen] using hiRows
          have hiHi : i < hi.data.length := by simpa [hhiLen] using hiRows
          rw [List.getElem?_eq_getElem hiLo, List.getElem?_eq_getElem hiHi]
          simp
  | succ fuel ih =>
      dsimp [RawNDArray.rowFloorSqrtIntExecLoop, RawNDArray.isqrtLoopInt]
      have hstepLo := RawNDArray.rowFloorSqrtIntExecStepLo_getElem? rows lo hi i
      have hstepHi := RawNDArray.rowFloorSqrtIntExecStepHi_getElem? rows lo hi i
      have ih' := ih
        (RawNDArray.rowFloorSqrtIntExecStepLo rows lo hi)
        (RawNDArray.rowFloorSqrtIntExecStepHi rows lo hi)
        (RawNDArray.rowFloorSqrtIntExecStepLo_length rows lo hi hloLen hhiLen)
        (RawNDArray.rowFloorSqrtIntExecStepHi_length rows lo hi hloLen hhiLen)
      constructor
      · rw [ih'.1]
        rw [hstepLo, hstepHi]
        cases rows.data[i]? <;> cases lo.data[i]? <;> cases hi.data[i]? <;> simp
      · rw [ih'.2]
        rw [hstepLo, hstepHi]
        cases rows.data[i]? <;> cases lo.data[i]? <;> cases hi.data[i]? <;> simp

theorem RawNDArray.rowFloorSqrtIntExecFallback_shape (rows : RawNDArray Int) :
    rows.rowFloorSqrtIntExecFallback.shape = rows.shape := by
  cases rows; rfl

theorem RawNDArray.rowFloorSqrtIntExecFallback_data_eq
    (rows : RawNDArray Int)
    (hbound : ∀ n ∈ rows.data, 0 ≤ n ∧ n.toNat ≤ 9223372036854775807) :
    rows.rowFloorSqrtIntExecFallback.data = rows.rowFloorSqrtInt.data := by
  apply List.ext_getElem?
  intro i
  rw [RawNDArray.rowFloorSqrtIntExecFallback_eq_loop]
  have hloop := (RawNDArray.rowFloorSqrtIntExecLoop_getElem? 32 rows
    (RawNDArray.constLikeRowsInt rows 0) (RawNDArray.constLikeRowsInt rows 4294967295) i
    (by simp [RawNDArray.constLikeRowsInt])
    (by simp [RawNDArray.constLikeRowsInt])).1
  rw [hloop]
  simp [RawNDArray.rowFloorSqrtInt, RawNDArray.map, RawNDArray.constLikeRowsInt,
    List.getElem?_map, List.getElem?_replicate]
  cases hrow : rows.data[i]? with
  | none =>
      have hge : rows.data.length ≤ i := (List.getElem?_eq_none_iff).mp hrow
      simp
  | some n =>
      obtain ⟨hi, hget⟩ := (List.getElem?_eq_some_iff.mp hrow)
      have hmem : n ∈ rows.data := by
        rw [← hget]
        exact List.getElem_mem hi
      have hn := hbound n hmem
      simp [hi]
      exact RawNDArray.isqrtLoopInt32_eq_natIsqrt hn.1 hn.2

theorem RawNDArray.rowFloorSqrtIntExecFallback_eq_rowFloorSqrtInt
    (rows : RawNDArray Int)
    (hbound : ∀ n ∈ rows.data, 0 ≤ n ∧ n.toNat ≤ 9223372036854775807) :
    rows.rowFloorSqrtIntExecFallback = rows.rowFloorSqrtInt := by
  cases rows with
  | mk shape data =>
      rw [RawNDArray.mk.injEq]
      exact ⟨RawNDArray.rowFloorSqrtIntExecFallback_shape ⟨shape, data⟩,
        RawNDArray.rowFloorSqrtIntExecFallback_data_eq ⟨shape, data⟩ hbound⟩

private theorem RawNDArray.floor_sqrt_candidate_ok
    {n c : Int} (hn : 0 ≤ n) (hc : 0 ≤ c)
    (hlower : c ≤ Int.fdiv n (max c 1))
    (hupper : Int.fdiv n (c + 1) < c + 1) :
    c = (ScalarPrim.natIsqrt n.toNat : Int) := by
  have hc_sq_le : c.toNat * c.toNat ≤ n.toNat := by
    by_cases hcz : c = 0
    · simp [hcz]
    · have hcpos : 0 < c := by omega
      have hmax : max c 1 = c := max_eq_left (by omega)
      rw [hmax] at hlower
      rw [Int.fdiv_eq_ediv_of_nonneg _ (by omega)] at hlower
      have hdiv : n / c = ((n.toNat / c.toNat : Nat) : Int) := by
        calc
          n / c = ((n.toNat : Int) / (c.toNat : Int)) := by
            rw [Int.toNat_of_nonneg hn, Int.toNat_of_nonneg (le_of_lt hcpos)]
          _ = ((n.toNat / c.toNat : Nat) : Int) := by
            rw [← Int.natCast_ediv]
      rw [hdiv] at hlower
      have hlowerNat : c.toNat ≤ n.toNat / c.toNat := by
        rw [← Int.ofNat_le]
        rwa [Int.toNat_of_nonneg hc]
      exact (Nat.le_div_iff_mul_le (by omega : 0 < c.toNat)).mp hlowerNat
  have hsucc_sq_gt : n.toNat < (c.toNat + 1) * (c.toNat + 1) := by
    rw [Int.fdiv_eq_ediv_of_nonneg _ (by omega)] at hupper
    have hc1nonneg : 0 ≤ c + 1 := by omega
    have hc1Nat : (c + 1).toNat = c.toNat + 1 := by omega
    have hdiv : n / (c + 1) = ((n.toNat / (c.toNat + 1) : Nat) : Int) := by
      calc
        n / (c + 1) = ((n.toNat : Int) / (((c + 1).toNat : Nat) : Int)) := by
          rw [Int.toNat_of_nonneg hn, Int.toNat_of_nonneg hc1nonneg]
        _ = ((n.toNat : Int) / ((c.toNat + 1 : Nat) : Int)) := by
          rw [hc1Nat]
        _ = ((n.toNat / (c.toNat + 1) : Nat) : Int) := by
          rw [← Int.natCast_ediv]
    rw [hdiv] at hupper
    have hright : c + 1 = ((c.toNat + 1 : Nat) : Int) := by
      rw [← hc1Nat, Int.toNat_of_nonneg hc1nonneg]
    rw [hright] at hupper
    have hupperNat : n.toNat / (c.toNat + 1) < c.toNat + 1 := by
      exact Int.ofNat_lt.mp hupper
    exact (Nat.div_lt_iff_lt_mul (by omega : 0 < c.toNat + 1)).mp hupperNat
  have hs_eq : c.toNat = Nat.sqrt n.toNat := by
    rw [Nat.eq_sqrt]
    exact ⟨hc_sq_le, hsucc_sq_gt⟩
  rw [ScalarPrim.natIsqrt]
  rw [← hs_eq]
  exact (Int.toNat_of_nonneg hc).symm

private theorem RawNDArray.rowFloorSqrtIntCandidateOk_getElem?
    (rows cand : RawNDArray Int) (i : Nat) :
    (RawNDArray.rowFloorSqrtIntCandidateOk rows cand).data[i]? =
      match rows.data[i]?, cand.data[i]? with
      | some n, some c =>
          some ((decide (0 ≤ c)) &&
            ((decide (c ≤ Int.fdiv n (max c 1))) &&
              (decide (Int.fdiv n (c + 1) < c + 1))))
      | _, _ => none := by
  simp [RawNDArray.rowFloorSqrtIntCandidateOk, RawNDArray.andRowsBool,
    RawNDArray.maxConstRowsInt, RawNDArray.addConstRowsInt,
    RawNDArray.constLikeRowsInt, RawNDArray.map, List.getElem?_zipWith,
    List.getElem?_map, List.getElem?_replicate]
  cases hrow : rows.data[i]? <;> cases hcand : cand.data[i]? <;> simp
  case some.some n c =>
    have hiCand : i < cand.data.length := (List.getElem?_eq_some_iff.mp hcand).1
    simp [hiCand]

private theorem RawNDArray.rowFloorSqrtIntCandidateOk_true
    {rows cand : RawNDArray Int} {i : Nat} {n c : Int}
    (hrow : rows.data[i]? = some n) (hcand : cand.data[i]? = some c)
    (hok : (RawNDArray.rowFloorSqrtIntCandidateOk rows cand).data[i]? = some true)
    (hn : 0 ≤ n) :
    c = (ScalarPrim.natIsqrt n.toNat : Int) := by
  rw [RawNDArray.rowFloorSqrtIntCandidateOk_getElem?, hrow, hcand] at hok
  simp only [Option.some.injEq, Bool.and_eq_true, decide_eq_true_eq] at hok
  exact RawNDArray.floor_sqrt_candidate_ok hn hok.1 hok.2.1 hok.2.2

private theorem RawNDArray.orRowsBool_getElem?
    (a b : RawNDArray Bool) (i : Nat) :
    (RawNDArray.orRowsBool a b).data[i]? =
      match a.data[i]?, b.data[i]? with
      | some x, some y => some (x || y)
      | _, _ => none := by
  cases ha : a.data[i]? <;> cases hb : b.data[i]? <;>
    simp [List.getElem?_zipWith, ha, hb]

private theorem RawNDArray.allRowsBool_getElem_true
    {rows : RawNDArray Bool} {i : Nat} {b : Bool}
    (hall : RawNDArray.allRowsBool rows = true)
    (hget : rows.data[i]? = some b) :
    b = true := by
  dsimp [RawNDArray.allRowsBool] at hall
  rw [List.all_eq_true] at hall
  obtain ⟨hi, hget'⟩ := List.getElem?_eq_some_iff.mp hget
  have hmem : b ∈ rows.data := by
    rw [← hget']
    exact List.getElem_mem hi
  exact hall b hmem

private theorem RawNDArray.rowFloorSqrtIntExecTry_data_eq
    (rows cand fallback : RawNDArray Int)
    (hcandLen : cand.data.length = rows.data.length)
    (hfb : fallback.data = rows.rowFloorSqrtInt.data)
    (hbound : ∀ n ∈ rows.data, 0 ≤ n ∧ n.toNat ≤ 9223372036854775807) :
    (RawNDArray.rowFloorSqrtIntExecTry rows cand fallback).data =
      rows.rowFloorSqrtInt.data := by
  apply List.ext_getElem?
  intro i
  cases hrow : rows.data[i]? with
  | none =>
      have hge : rows.data.length ≤ i := (List.getElem?_eq_none_iff).mp hrow
      have hcandNone : cand.data[i]? = none := by
        rw [List.getElem?_eq_none_iff, hcandLen]
        exact hge
      have hrootNone : rows.rowFloorSqrtInt.data[i]? = none := by
        simp [RawNDArray.rowFloorSqrtInt, RawNDArray.map, List.getElem?_map, hrow]
      have hcondNone :
          (RawNDArray.rowFloorSqrtIntCandidateOk rows cand).data[i]? = none := by
        rw [RawNDArray.rowFloorSqrtIntCandidateOk_getElem?, hrow, hcandNone]
      simp [RawNDArray.rowFloorSqrtIntExecTry, RawNDArray.whereRowsInt,
        List.getElem?_zipWith, hfb, hcondNone, hrootNone]
  | some n =>
      obtain ⟨hi, hget⟩ := List.getElem?_eq_some_iff.mp hrow
      have hmem : n ∈ rows.data := by
        rw [← hget]
        exact List.getElem_mem hi
      have hn := (hbound n hmem).1
      have hrootSome :
          rows.rowFloorSqrtInt.data[i]? =
            some (ScalarPrim.natIsqrt n.toNat : Int) := by
        simp [RawNDArray.rowFloorSqrtInt, RawNDArray.map, List.getElem?_map, hrow]
      cases hcand : cand.data[i]? with
      | none =>
          have hgeCand : cand.data.length ≤ i := (List.getElem?_eq_none_iff).mp hcand
          have : False := by omega
          contradiction
      | some c =>
          let ok :=
            ((decide (0 ≤ c)) &&
              ((decide (c ≤ Int.fdiv n (max c 1))) &&
                (decide (Int.fdiv n (c + 1) < c + 1))))
          have hcond :
              (RawNDArray.rowFloorSqrtIntCandidateOk rows cand).data[i]? =
                some ok := by
            dsimp [ok]
            rw [RawNDArray.rowFloorSqrtIntCandidateOk_getElem?, hrow, hcand]
          have hzip :
              (cand.data.zip rows.rowFloorSqrtInt.data)[i]? =
                some (c, (ScalarPrim.natIsqrt n.toNat : Int)) :=
            List.getElem?_zip_of_eq_some hcand hrootSome
          simp [RawNDArray.rowFloorSqrtIntExecTry, RawNDArray.whereRowsInt,
            List.getElem?_zipWith, hfb, hcond, hzip]
          by_cases hok : ok = true
          · have hcondTrue :
                (RawNDArray.rowFloorSqrtIntCandidateOk rows cand).data[i]? =
                  some true := by
              simpa [hok] using hcond
            have hcEq := RawNDArray.rowFloorSqrtIntCandidateOk_true
              hrow hcand hcondTrue hn
            simp [hok, hcEq, hrootSome]
          · have hokFalse : ok = false := by
              simpa only [Bool.not_eq_true] using hok
            simp [hokFalse, hrootSome]

private theorem RawNDArray.whereRowsInt_getElem?
    (cond : RawNDArray Bool) (thenRows elseRows : RawNDArray Int) (i : Nat) :
    (RawNDArray.whereRowsInt cond thenRows elseRows).data[i]? =
      match cond.data[i]?, (thenRows.data.zip elseRows.data)[i]? with
      | some c, some pair => some (if c then pair.1 else pair.2)
      | _, _ => none := by
  cases hc : cond.data[i]? <;>
    cases hp : (thenRows.data.zip elseRows.data)[i]? <;>
      simp [List.getElem?_zipWith, hc, hp]

private theorem RawNDArray.rowFloorSqrtIntExecFast_data_eq
    (rows cand0 cand1 cand2 : RawNDArray Int)
    (h0Len : cand0.data.length = rows.data.length)
    (h1Len : cand1.data.length = rows.data.length)
    (h2Len : cand2.data.length = rows.data.length)
    (hcov :
      RawNDArray.allRowsBool
        (RawNDArray.orRowsBool
          (RawNDArray.rowFloorSqrtIntCandidateOk rows cand0)
          (RawNDArray.orRowsBool
            (RawNDArray.rowFloorSqrtIntCandidateOk rows cand1)
            (RawNDArray.rowFloorSqrtIntCandidateOk rows cand2))) = true)
    (hbound : ∀ n ∈ rows.data, 0 ≤ n ∧ n.toNat ≤ 9223372036854775807) :
    (RawNDArray.whereRowsInt
      (RawNDArray.rowFloorSqrtIntCandidateOk rows cand0) cand0
      (RawNDArray.whereRowsInt
        (RawNDArray.rowFloorSqrtIntCandidateOk rows cand1) cand1 cand2)).data =
      rows.rowFloorSqrtInt.data := by
  apply List.ext_getElem?
  intro i
  cases hrow : rows.data[i]? with
  | none =>
      have hge : rows.data.length ≤ i := (List.getElem?_eq_none_iff).mp hrow
      have h0None : cand0.data[i]? = none := by
        rw [List.getElem?_eq_none_iff, h0Len]
        exact hge
      have h1None : cand1.data[i]? = none := by
        rw [List.getElem?_eq_none_iff, h1Len]
        exact hge
      have hrootNone : rows.rowFloorSqrtInt.data[i]? = none := by
        simp [RawNDArray.rowFloorSqrtInt, RawNDArray.map, List.getElem?_map, hrow]
      have hok0None :
          (RawNDArray.rowFloorSqrtIntCandidateOk rows cand0).data[i]? = none := by
        rw [RawNDArray.rowFloorSqrtIntCandidateOk_getElem?, hrow, h0None]
      have hok1None :
          (RawNDArray.rowFloorSqrtIntCandidateOk rows cand1).data[i]? = none := by
        rw [RawNDArray.rowFloorSqrtIntCandidateOk_getElem?, hrow, h1None]
      have hinnerNone :
          (RawNDArray.whereRowsInt
            (RawNDArray.rowFloorSqrtIntCandidateOk rows cand1) cand1 cand2).data[i]? =
              none := by
        simp [List.getElem?_zipWith, hok1None]
      simp [List.getElem?_zipWith, hok0None, hrootNone]
  | some n =>
      obtain ⟨hi, hget⟩ := List.getElem?_eq_some_iff.mp hrow
      have hmem : n ∈ rows.data := by
        rw [← hget]
        exact List.getElem_mem hi
      have hn := (hbound n hmem).1
      have hrootSome :
          rows.rowFloorSqrtInt.data[i]? =
            some (ScalarPrim.natIsqrt n.toNat : Int) := by
        simp [RawNDArray.rowFloorSqrtInt, RawNDArray.map, List.getElem?_map, hrow]
      have hi0 : i < cand0.data.length := by omega
      have hi1 : i < cand1.data.length := by omega
      have hi2 : i < cand2.data.length := by omega
      let c0 := cand0.data[i]'hi0
      let c1 := cand1.data[i]'hi1
      let c2 := cand2.data[i]'hi2
      have hc0 : cand0.data[i]? = some c0 :=
        List.getElem?_eq_some_iff.mpr ⟨hi0, rfl⟩
      have hc1 : cand1.data[i]? = some c1 :=
        List.getElem?_eq_some_iff.mpr ⟨hi1, rfl⟩
      have hc2 : cand2.data[i]? = some c2 :=
        List.getElem?_eq_some_iff.mpr ⟨hi2, rfl⟩
      let b0 :=
        ((decide (0 ≤ c0)) &&
          ((decide (c0 ≤ Int.fdiv n (max c0 1))) &&
            (decide (Int.fdiv n (c0 + 1) < c0 + 1))))
      let b1 :=
        ((decide (0 ≤ c1)) &&
          ((decide (c1 ≤ Int.fdiv n (max c1 1))) &&
            (decide (Int.fdiv n (c1 + 1) < c1 + 1))))
      let b2 :=
        ((decide (0 ≤ c2)) &&
          ((decide (c2 ≤ Int.fdiv n (max c2 1))) &&
            (decide (Int.fdiv n (c2 + 1) < c2 + 1))))
      have hok0 :
          (RawNDArray.rowFloorSqrtIntCandidateOk rows cand0).data[i]? =
            some b0 := by
        dsimp [b0]
        rw [RawNDArray.rowFloorSqrtIntCandidateOk_getElem?, hrow, hc0]
      have hok1 :
          (RawNDArray.rowFloorSqrtIntCandidateOk rows cand1).data[i]? =
            some b1 := by
        dsimp [b1]
        rw [RawNDArray.rowFloorSqrtIntCandidateOk_getElem?, hrow, hc1]
      have hok2 :
          (RawNDArray.rowFloorSqrtIntCandidateOk rows cand2).data[i]? =
            some b2 := by
        dsimp [b2]
        rw [RawNDArray.rowFloorSqrtIntCandidateOk_getElem?, hrow, hc2]
      have hok12 :
          (RawNDArray.orRowsBool
            (RawNDArray.rowFloorSqrtIntCandidateOk rows cand1)
            (RawNDArray.rowFloorSqrtIntCandidateOk rows cand2)).data[i]? =
              some (b1 || b2) := by
        rw [RawNDArray.orRowsBool_getElem?, hok1, hok2]
      have hokAny :
          (RawNDArray.orRowsBool
            (RawNDArray.rowFloorSqrtIntCandidateOk rows cand0)
            (RawNDArray.orRowsBool
              (RawNDArray.rowFloorSqrtIntCandidateOk rows cand1)
              (RawNDArray.rowFloorSqrtIntCandidateOk rows cand2))).data[i]? =
              some (b0 || (b1 || b2)) := by
        rw [RawNDArray.orRowsBool_getElem?, hok0, hok12]
      have hcovered' := RawNDArray.allRowsBool_getElem_true hcov hokAny
      have hcovered : b0 || (b1 || b2) = true := by
        simpa using hcovered'
      have hzip12 : (cand1.data.zip cand2.data)[i]? = some (c1, c2) :=
        List.getElem?_zip_of_eq_some hc1 hc2
      by_cases hb0 : b0 = true
      · have hcEq := RawNDArray.rowFloorSqrtIntCandidateOk_true
          hrow hc0 (by simpa [hb0] using hok0) hn
        have hinnerSome :
            (RawNDArray.whereRowsInt
              (RawNDArray.rowFloorSqrtIntCandidateOk rows cand1) cand1 cand2).data[i]? =
                some (if b1 then c1 else c2) := by
          rw [RawNDArray.whereRowsInt_getElem?, hok1, hzip12]
        have hzip :
            (cand0.data.zip
              (RawNDArray.whereRowsInt
                (RawNDArray.rowFloorSqrtIntCandidateOk rows cand1) cand1 cand2).data)[i]? =
              some (c0, if b1 then c1 else c2) :=
          List.getElem?_zip_of_eq_some hc0 hinnerSome
        rw [RawNDArray.whereRowsInt_getElem?, hok0, hzip]
        simp [hb0, hcEq, hrootSome]
      · have hb0False : b0 = false := by
          simpa only [Bool.not_eq_true] using hb0
        by_cases hb1 : b1 = true
        · have hcEq := RawNDArray.rowFloorSqrtIntCandidateOk_true
            hrow hc1 (by simpa [hb1] using hok1) hn
          have hinnerSome :
              (RawNDArray.whereRowsInt
                (RawNDArray.rowFloorSqrtIntCandidateOk rows cand1) cand1 cand2).data[i]? =
                  some c1 := by
            rw [RawNDArray.whereRowsInt_getElem?, hok1, hzip12]
            simp [hb1]
          have hzip :
              (cand0.data.zip
                (RawNDArray.whereRowsInt
                  (RawNDArray.rowFloorSqrtIntCandidateOk rows cand1) cand1 cand2).data)[i]? =
                some (c0, c1) :=
            List.getElem?_zip_of_eq_some hc0 hinnerSome
          rw [RawNDArray.whereRowsInt_getElem?, hok0, hzip]
          simp [hb0False, hcEq, hrootSome]
        · have hb1False : b1 = false := by
            simpa only [Bool.not_eq_true] using hb1
          have hb2 : b2 = true := by
            simpa [hb0False, hb1False] using hcovered
          have hcEq := RawNDArray.rowFloorSqrtIntCandidateOk_true
            hrow hc2 (by simpa [hb2] using hok2) hn
          have hinnerSome :
              (RawNDArray.whereRowsInt
                (RawNDArray.rowFloorSqrtIntCandidateOk rows cand1) cand1 cand2).data[i]? =
                  some c2 := by
            rw [RawNDArray.whereRowsInt_getElem?, hok1, hzip12]
            simp [hb1False]
          have hzip :
              (cand0.data.zip
                (RawNDArray.whereRowsInt
                  (RawNDArray.rowFloorSqrtIntCandidateOk rows cand1) cand1 cand2).data)[i]? =
                some (c0, c2) :=
            List.getElem?_zip_of_eq_some hc0 hinnerSome
          rw [RawNDArray.whereRowsInt_getElem?, hok0, hzip]
          simp [hb0False, hcEq, hrootSome]

private theorem RawNDArray.rowFloorSqrtIntSeed_shape (rows : RawNDArray Int) :
    rows.rowFloorSqrtIntSeed.shape = rows.shape := by
  cases rows
  rfl

private theorem RawNDArray.rowFloorSqrtIntExec_shape (rows : RawNDArray Int) :
    rows.rowFloorSqrtIntExec.shape = rows.shape := by
  dsimp [RawNDArray.rowFloorSqrtIntExec]
  let seed := RawNDArray.rowFloorSqrtIntSeed rows
  let base := RawNDArray.maxConstRowsInt (RawNDArray.subConstRowsInt seed 1) 0
  let cand0 := base
  let cand1 := RawNDArray.addConstRowsInt base 1
  let cand2 := RawNDArray.addConstRowsInt base 2
  let ok0 := RawNDArray.rowFloorSqrtIntCandidateOk rows cand0
  let ok1 := RawNDArray.rowFloorSqrtIntCandidateOk rows cand1
  let ok2 := RawNDArray.rowFloorSqrtIntCandidateOk rows cand2
  let okAny := RawNDArray.orRowsBool ok0 (RawNDArray.orRowsBool ok1 ok2)
  by_cases hcov : RawNDArray.allRowsBool okAny = true
  · rw [hcov]
    simp [RawNDArray.whereRowsInt, RawNDArray.rowFloorSqrtIntSeed,
      RawNDArray.maxConstRowsInt, RawNDArray.subConstRowsInt,
      RawNDArray.addConstRowsInt, RawNDArray.castRowsIntToFloat,
      RawNDArray.castRowsFloatToInt, RawNDArray.floorFloat,
      RawNDArray.sqrtRowsFloat, RawNDArray.map]
  · have hcovFalse : RawNDArray.allRowsBool okAny = false := by
      simpa only [Bool.not_eq_true] using hcov
    rw [hcovFalse]
    simp [RawNDArray.whereRowsInt, RawNDArray.rowFloorSqrtIntSeed,
      RawNDArray.maxConstRowsInt, RawNDArray.subConstRowsInt,
      RawNDArray.addConstRowsInt, RawNDArray.castRowsIntToFloat,
      RawNDArray.castRowsFloatToInt, RawNDArray.floorFloat,
      RawNDArray.sqrtRowsFloat, RawNDArray.map]

private theorem RawNDArray.rowFloorSqrtIntExec_data_eq
    (rows : RawNDArray Int)
    (hbound : ∀ n ∈ rows.data, 0 ≤ n ∧ n.toNat ≤ 9223372036854775807) :
    rows.rowFloorSqrtIntExec.data = rows.rowFloorSqrtInt.data := by
  dsimp [RawNDArray.rowFloorSqrtIntExec]
  let seed := RawNDArray.rowFloorSqrtIntSeed rows
  let base := RawNDArray.maxConstRowsInt (RawNDArray.subConstRowsInt seed 1) 0
  let cand0 := base
  let cand1 := RawNDArray.addConstRowsInt base 1
  let cand2 := RawNDArray.addConstRowsInt base 2
  let ok0 := RawNDArray.rowFloorSqrtIntCandidateOk rows cand0
  let ok1 := RawNDArray.rowFloorSqrtIntCandidateOk rows cand1
  let ok2 := RawNDArray.rowFloorSqrtIntCandidateOk rows cand2
  let okAny := RawNDArray.orRowsBool ok0 (RawNDArray.orRowsBool ok1 ok2)
  let fallback := RawNDArray.rowFloorSqrtIntExecFallback rows
  have hfb : fallback.data = rows.rowFloorSqrtInt.data := by
    dsimp [fallback]
    exact RawNDArray.rowFloorSqrtIntExecFallback_data_eq rows hbound
  have hseedLen : seed.data.length = rows.data.length := by
    dsimp [seed]
    simp [RawNDArray.rowFloorSqrtIntSeed, RawNDArray.maxConstRowsInt,
      RawNDArray.castRowsIntToFloat, RawNDArray.castRowsFloatToInt,
      RawNDArray.floorFloat, RawNDArray.sqrtRowsFloat, RawNDArray.map]
  have hbaseLen : base.data.length = rows.data.length := by
    dsimp [base]
    simp [RawNDArray.maxConstRowsInt, RawNDArray.subConstRowsInt,
      RawNDArray.map, hseedLen]
  have h0Len : cand0.data.length = rows.data.length := by
    simpa [cand0] using hbaseLen
  have h1Len : cand1.data.length = rows.data.length := by
    dsimp [cand1]
    simp [RawNDArray.addConstRowsInt, RawNDArray.map, hbaseLen]
  have h2Len : cand2.data.length = rows.data.length := by
    dsimp [cand2]
    simp [RawNDArray.addConstRowsInt, RawNDArray.map, hbaseLen]
  by_cases hcov : RawNDArray.allRowsBool okAny = true
  · rw [hcov]
    exact RawNDArray.rowFloorSqrtIntExecFast_data_eq rows cand0 cand1 cand2
      h0Len h1Len h2Len (by simpa [okAny, ok0, ok1, ok2] using hcov) hbound
  · have hcovFalse : RawNDArray.allRowsBool okAny = false := by
      simpa only [Bool.not_eq_true] using hcov
    rw [hcovFalse]
    have hout2 : (RawNDArray.rowFloorSqrtIntExecTry rows cand2 fallback).data =
        rows.rowFloorSqrtInt.data :=
      RawNDArray.rowFloorSqrtIntExecTry_data_eq rows cand2 fallback h2Len hfb hbound
    have hout1 : (RawNDArray.rowFloorSqrtIntExecTry rows cand1
        (RawNDArray.rowFloorSqrtIntExecTry rows cand2 fallback)).data =
        rows.rowFloorSqrtInt.data :=
      RawNDArray.rowFloorSqrtIntExecTry_data_eq rows cand1
        (RawNDArray.rowFloorSqrtIntExecTry rows cand2 fallback) h1Len hout2 hbound
    exact RawNDArray.rowFloorSqrtIntExecTry_data_eq rows cand0
      (RawNDArray.rowFloorSqrtIntExecTry rows cand1
        (RawNDArray.rowFloorSqrtIntExecTry rows cand2 fallback)) h0Len hout1 hbound

theorem RawNDArray.rowFloorSqrtIntExec_eq_rowFloorSqrtInt
    (rows : RawNDArray Int)
    (hbound : ∀ n ∈ rows.data, 0 ≤ n ∧ n.toNat ≤ 9223372036854775807) :
    rows.rowFloorSqrtIntExec = rows.rowFloorSqrtInt := by
  cases rows with
  | mk shape data =>
      rw [RawNDArray.mk.injEq]
      exact ⟨RawNDArray.rowFloorSqrtIntExec_shape ⟨shape, data⟩,
        RawNDArray.rowFloorSqrtIntExec_data_eq ⟨shape, data⟩ hbound⟩

theorem RawNDArray.intView_l2NormSq_le_length_mul_linf_sq
    (x : RawNDArray Int64) (B : Nat)
    (hLinf : ∀ v ∈ x.data, v.toInt.natAbs ≤ B) :
    x.intView.l2NormSq ≤ x.data.length * B * B := by
  unfold RawNDArray.l2NormSq RawNDArray.intView RawNDArray.map
  show ((x.data.map Int64.toInt).foldl
      (fun acc v => acc + v.natAbs * v.natAbs) 0 : Nat) ≤
    x.data.length * B * B
  have hFoldlEq :
      ((x.data.map Int64.toInt).foldl
          (fun acc v => acc + v.natAbs * v.natAbs) 0 : Nat) =
        (x.data.map (fun v => v.toInt.natAbs * v.toInt.natAbs)).sum := by
    rw [List.foldl_map]
    suffices h : ∀ (acc : Nat) (xs : List Int64),
        List.foldl (fun acc v => acc + v.toInt.natAbs * v.toInt.natAbs) acc xs =
          acc + (xs.map (fun v => v.toInt.natAbs * v.toInt.natAbs)).sum by
      simpa using h 0 x.data
    intro acc xs
    induction xs generalizing acc with
    | nil => simp
    | cons hd tl ih =>
        simp only [List.foldl_cons, List.map_cons, List.sum_cons]
        rw [ih]
        omega
  rw [hFoldlEq]
  suffices hSum :
      (x.data.map (fun v => v.toInt.natAbs * v.toInt.natAbs)).sum ≤
        x.data.length * (B * B) by
    nlinarith
  suffices hList : ∀ xs : List Int64,
      (∀ v ∈ xs, v.toInt.natAbs ≤ B) →
      (xs.map (fun v => v.toInt.natAbs * v.toInt.natAbs)).sum ≤
        xs.length * (B * B) by
    exact hList x.data hLinf
  intro xs hxs
  induction xs with
  | nil => simp
  | cons hd tl ih =>
      have hhdBound : hd.toInt.natAbs ≤ B :=
        hxs hd List.mem_cons_self
      have hhd : hd.toInt.natAbs * hd.toInt.natAbs ≤ B * B :=
        Nat.mul_le_mul hhdBound hhdBound
      have htl : ∀ v ∈ tl, v.toInt.natAbs ≤ B := by
        intro v hv
        exact hxs v (List.mem_cons_of_mem _ hv)
      have iht := ih htl
      simp only [List.map_cons, List.sum_cons, List.length_cons]
      calc hd.toInt.natAbs * hd.toInt.natAbs +
            (tl.map (fun v => v.toInt.natAbs * v.toInt.natAbs)).sum
          ≤ B * B + tl.length * (B * B) := Nat.add_le_add hhd iht
        _ = (tl.length + 1) * (B * B) := by ring

/-- Each cell's `natAbs²` is bounded by the array's L2 norm-squared.
    L2 counterpart to `cell_natAbs_le_intView_l1Norm`. Used to derive
    the Int64 range bound on the inner quotient in the L2 per-cell
    intView equality. -/
theorem RawNDArray.cell_natAbs_sq_le_intView_l2NormSq
    (x : RawNDArray Int64) (v : Int64) (hv : v ∈ x.data) :
    v.toInt.natAbs * v.toInt.natAbs ≤ x.intView.l2NormSq := by
  show v.toInt.natAbs * v.toInt.natAbs
       ≤ (x.intView.data.foldl (fun acc w => acc + w.natAbs * w.natAbs) 0 : Nat)
  -- Convert foldl to sum-of-map then apply nat_mem_le_sum
  have hFoldlEq : (x.intView.data.foldl (fun acc w => acc + w.natAbs * w.natAbs) 0 : Nat)
                = (x.intView.data.map (fun w => w.natAbs * w.natAbs)).sum := by
    -- Standard foldl ↔ map+sum bridge. Use List.foldl_map_eq_sum or unfold.
    show (List.foldl (fun acc w => acc + w.natAbs * w.natAbs) 0 x.intView.data : Nat) = _
    -- Use induction on the list
    suffices h : ∀ (acc : Nat) (xs : List Int),
        List.foldl (fun acc w => acc + w.natAbs * w.natAbs) acc xs
          = acc + (xs.map (fun w => w.natAbs * w.natAbs)).sum by
      have := h 0 x.intView.data
      simpa using this
    intro acc xs
    induction xs generalizing acc with
    | nil => simp
    | cons hd tl ih =>
        simp only [List.foldl_cons, List.map_cons, List.sum_cons]
        rw [ih]
        omega
  rw [hFoldlEq]
  apply RawNDArray.nat_mem_le_sum
  show v.toInt.natAbs * v.toInt.natAbs ∈ x.intView.data.map (fun w => w.natAbs * w.natAbs)
  refine List.mem_map.mpr ⟨v.toInt, ?_, rfl⟩
  exact List.mem_map.mpr ⟨v, hv, rfl⟩

/-- L2 cell magnitude bound: each cell's natAbs is ≤ `ceilSqrt l2NormSq`.
    Derived from natAbs² ≤ l2NormSq ≤ ceilSqrt² (via `ceilSqrt_spec`),
    then Nat sqrt monotonicity in the form: if a² ≤ b² then a ≤ b
    (for Nat, via Nat.le_of_mul_self_le_mul_self / omega-friendly form). -/
theorem RawNDArray.cell_natAbs_le_ceilSqrt_l2NormSq
    (x : RawNDArray Int64) (v : Int64) (hv : v ∈ x.data) :
    v.toInt.natAbs ≤ ceilSqrt x.intView.l2NormSq := by
  have hSq : v.toInt.natAbs * v.toInt.natAbs ≤ x.intView.l2NormSq :=
    RawNDArray.cell_natAbs_sq_le_intView_l2NormSq x v hv
  have hSpec : x.intView.l2NormSq ≤ ceilSqrt x.intView.l2NormSq * ceilSqrt x.intView.l2NormSq :=
    ceilSqrt_spec x.intView.l2NormSq
  -- Combine: natAbs² ≤ l2NormSq ≤ ceilSqrt², so natAbs ≤ ceilSqrt
  have hSqLe : v.toInt.natAbs * v.toInt.natAbs ≤
               ceilSqrt x.intView.l2NormSq * ceilSqrt x.intView.l2NormSq :=
    Nat.le_trans hSq hSpec
  -- From a*a ≤ b*b conclude a ≤ b for Nat (via contrapositive)
  by_contra hContra
  push Not at hContra
  -- hContra : ceilSqrt < natAbs; show ceilSqrt² < natAbs² and contradict hSqLe
  set a := ceilSqrt x.intView.l2NormSq with hA
  set b := v.toInt.natAbs with hB
  have hStrict : a * a < b * b := by
    -- a < b → a² < b² when b > 0 (which holds since b > a ≥ 0)
    have hbPos : 0 < b := Nat.lt_of_le_of_lt (Nat.zero_le _) hContra
    calc a * a
        ≤ a * b := Nat.mul_le_mul_left a (Nat.le_of_lt hContra)
      _ < b * b := (Nat.mul_lt_mul_right hbPos).mpr hContra
  omega

/-- Per-cell magnitude bound from a squared-L2 cap: if
    `row.intView.l2NormSq ≤ B²`, every
    cell of `row` has `|cell.toInt| ≤ B`. The cell² ≤ l2NormSq ≤ B²
    chain implies `cell ≤ B` for non-negative Nat. -/
theorem RawNDArray.cell_natAbs_le_of_l2NormSq_le_sq
    (row : RawNDArray Int64) (B : Nat)
    (h : row.intView.l2NormSq ≤ B * B)
    (c : Int64) (hc : c ∈ row.data) :
    c.toInt.natAbs ≤ B := by
  have hSq : c.toInt.natAbs * c.toInt.natAbs ≤ row.intView.l2NormSq :=
    RawNDArray.cell_natAbs_sq_le_intView_l2NormSq row c hc
  have hSqBound : c.toInt.natAbs * c.toInt.natAbs ≤ B * B :=
    Nat.le_trans hSq h
  by_contra hContra
  push Not at hContra
  -- hContra : B < c.toInt.natAbs; show B² < c.toInt.natAbs² and contradict.
  have hcPos : 0 < c.toInt.natAbs :=
    Nat.lt_of_le_of_lt (Nat.zero_le _) hContra
  have hStrict : B * B < c.toInt.natAbs * c.toInt.natAbs := by
    calc B * B
        ≤ B * c.toInt.natAbs :=
          Nat.mul_le_mul_left B (Nat.le_of_lt hContra)
      _ < c.toInt.natAbs * c.toInt.natAbs :=
          (Nat.mul_lt_mul_right hcPos).mpr hContra
  omega

/-- Per-cell magnitude bound from a squared-L2 cap for an `Int` raw
    ndarray. This is the `RawNDArray Int` analogue of
    `cell_natAbs_le_of_l2NormSq_le_sq`, used by proof-only outer-product
    specs whose cells are exact `Int` products. -/
theorem RawNDArray.int_cell_natAbs_le_of_l2NormSq_le_sq
    (row : RawNDArray Int) (B : Nat)
    (h : row.l2NormSq ≤ B * B)
    (c : Int) (hc : c ∈ row.data) :
    c.natAbs ≤ B := by
  have hSq : c.natAbs * c.natAbs ≤ row.l2NormSq := by
    rw [RawNDArray.l2NormSq_eq_sum]
    exact List.le_sum_of_mem (List.mem_map.mpr ⟨c, hc, rfl⟩)
  have hSqBound : c.natAbs * c.natAbs ≤ B * B := Nat.le_trans hSq h
  by_contra hContra
  push Not at hContra
  have hStrict : B * B < c.natAbs * c.natAbs := by
    have hleSucc : B + 1 ≤ c.natAbs := Nat.succ_le_of_lt hContra
    nlinarith
  omega

/-- L2 quotient Nat-level bound: `natAbs * C / ceilSqrt l2NormSq ≤ C`.
    Mirrors L1's `cell_natDiv_le_C`. Provided `ceilSqrt l2NormSq > 0`
    (true when l2NormSq > 0). -/
theorem RawNDArray.cell_natDiv_le_C_L2
    (x : RawNDArray Int64) (C : Nat) (v : Int64) (hv : v ∈ x.data)
    (hCeilPos : 0 < ceilSqrt x.intView.l2NormSq) :
    v.toInt.natAbs * C / ceilSqrt x.intView.l2NormSq ≤ C := by
  have hcell : v.toInt.natAbs ≤ ceilSqrt x.intView.l2NormSq :=
    RawNDArray.cell_natAbs_le_ceilSqrt_l2NormSq x v hv
  have hMul : v.toInt.natAbs * C ≤ ceilSqrt x.intView.l2NormSq * C :=
    Nat.mul_le_mul_right C hcell
  calc v.toInt.natAbs * C / ceilSqrt x.intView.l2NormSq
      ≤ ceilSqrt x.intView.l2NormSq * C / ceilSqrt x.intView.l2NormSq :=
        Nat.div_le_div_right hMul
    _ = C := Nat.mul_div_cancel_left _ hCeilPos

/-- Int-level lift of `cell_natDiv_le_C_L2`. Mirror of `cell_tdiv_le_C_int`. -/
theorem RawNDArray.cell_tdiv_le_C_int_L2
    (x : RawNDArray Int64) (C : Nat) (v : Int64) (hv : v ∈ x.data)
    (hCeilPos : 0 < ceilSqrt x.intView.l2NormSq) :
    Int.tdiv ((v.toInt.natAbs : Int) * (C : Int)) (ceilSqrt x.intView.l2NormSq : Int)
      ≤ (C : Int) := by
  have hNat : v.toInt.natAbs * C / ceilSqrt x.intView.l2NormSq ≤ C :=
    RawNDArray.cell_natDiv_le_C_L2 x C v hv hCeilPos
  have hMulCast : ((v.toInt.natAbs : Int) * (C : Int))
                = ((v.toInt.natAbs * C : Nat) : Int) := by push_cast; ring
  rw [hMulCast]
  rw [RawNDArray.tdiv_natCast_natCast]
  exact_mod_cast hNat

/-- L2 range proof: the inner floor-div quotient is in Int64 range
    under `hC` + `hCeilPos`. Mirror of `cell_tdiv_in_int64_range`. -/
theorem RawNDArray.cell_tdiv_in_int64_range_L2
    (x : RawNDArray Int64) (C : Nat) (v : Int64) (hv : v ∈ x.data)
    (hC : C ≤ Int64.maxValue.toInt.natAbs)
    (hCeilPos : 0 < ceilSqrt x.intView.l2NormSq) :
    Int64.minValue.toInt
      ≤ Int.tdiv ((v.toInt.natAbs : Int) * (C : Int))
          (ceilSqrt x.intView.l2NormSq : Int)
    ∧ Int.tdiv ((v.toInt.natAbs : Int) * (C : Int))
          (ceilSqrt x.intView.l2NormSq : Int) ≤ Int64.maxValue.toInt := by
  refine ⟨?_, ?_⟩
  · have hnn : (0 : Int) ≤
        Int.tdiv ((v.toInt.natAbs : Int) * (C : Int))
          (ceilSqrt x.intView.l2NormSq : Int) :=
      RawNDArray.cell_tdiv_nonneg v C (ceilSqrt x.intView.l2NormSq)
    have hmin : Int64.minValue.toInt = -2 ^ 63 := Int64.toInt_minValue
    have hp : (-2 ^ 63 : Int) ≤ 0 := by decide
    omega
  · have hle : Int.tdiv ((v.toInt.natAbs : Int) * (C : Int))
                  (ceilSqrt x.intView.l2NormSq : Int)
             ≤ (C : Int) :=
      RawNDArray.cell_tdiv_le_C_int_L2 x C v hv hCeilPos
    have hCcast : (C : Int) ≤ (Int64.maxValue.toInt.natAbs : Int) := by
      exact_mod_cast hC
    have hcasted : (Int64.maxValue.toInt.natAbs : Int) = Int64.maxValue.toInt := by
      have hmax : Int64.maxValue.toInt = 2 ^ 63 - 1 := Int64.toInt_maxValue
      rw [hmax]; decide
    have hCcast' : (C : Int) ≤ Int64.maxValue.toInt := hcasted ▸ hCcast
    omega

/-- L2 quotient round-trip. Mirror of `cell_quot_roundtrip`. -/
theorem RawNDArray.cell_quot_roundtrip_L2
    (x : RawNDArray Int64) (C : Nat) (v : Int64) (hv : v ∈ x.data)
    (hC : C ≤ Int64.maxValue.toInt.natAbs)
    (hCeilPos : 0 < ceilSqrt x.intView.l2NormSq) :
    (Int64.ofInt (Int.tdiv ((v.toInt.natAbs : Int) * (C : Int))
                            (ceilSqrt x.intView.l2NormSq : Int))).toInt
      = Int.tdiv ((v.toInt.natAbs : Int) * (C : Int))
                 (ceilSqrt x.intView.l2NormSq : Int) := by
  obtain ⟨hlo, hhi⟩ := RawNDArray.cell_tdiv_in_int64_range_L2 x C v hv hC hCeilPos
  exact Int64.toInt_ofInt_of_in_range hlo hhi

/-- **L2 per-cell intView equality (else-branch)**: under all four guards
    (hStrict / hBC / hC / hCeilPos), the per-cell intView value of the
    L2 native form matches the math-view's truncating-division formula
    with ceilSqrt divisor. Mirrors L1 b486248 with the divisor
    replaced by `(ceilSqrt intView.l2NormSq : Int)`. -/
theorem RawNDArray.l2ClipInt64Native_cell_intView_eq_else
    {C : Nat} (x : RawNDArray Int64) (v : Int64)
    (hv : v ∈ x.data)
    (hStrict : v.toInt.natAbs < 2 ^ 63)
    (hBC : v.toInt.natAbs * C < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs)
    (hCeilPos : 0 < ceilSqrt x.intView.l2NormSq) :
    ((if v.toInt > 0 then (1 : Int64)
       else if v.toInt < 0 then (-1 : Int64) else 0) *
      Int64.ofInt (Int.fdiv
        (Int64.ofInt ((Int64.ofInt (v.toInt.natAbs : Int)).toInt * (C : Int))).toInt
        (ceilSqrt x.intView.l2NormSq : Int))).toInt
    = Int.tdiv (v.toInt * (C : Int)) (ceilSqrt x.intView.l2NormSq : Int) := by
  -- Step 1: simplify the inner via cell_inner_natAbs_mul_simp
  rw [RawNDArray.cell_inner_natAbs_mul_simp hStrict hBC]
  rw [Int.fdiv_eq_tdiv_of_nonneg (by positivity)
    (by exact_mod_cast Nat.zero_le (ceilSqrt x.intView.l2NormSq))]
  -- Step 2: expand the mul via Int64.toInt_mul
  rw [Int64.toInt_mul]
  -- Step 3: simplify the sign's toInt
  rw [RawNDArray.signInt64_cell_toInt]
  -- Step 4: round-trip the inner quotient (L2 version)
  rw [RawNDArray.cell_quot_roundtrip_L2 x C v hv hC hCeilPos]
  -- Step 5: bmod 2^64 = id under range; need to show sign * quot is in range
  have hSign : (if v.toInt > 0 then (1 : Int)
                 else if v.toInt < 0 then -1 else 0) = 1
             ∨ (if v.toInt > 0 then (1 : Int)
                 else if v.toInt < 0 then -1 else 0) = 0
             ∨ (if v.toInt > 0 then (1 : Int)
                 else if v.toInt < 0 then -1 else 0) = -1 := by
    by_cases h1 : v.toInt > 0
    · left; rw [if_pos h1]
    · by_cases h2 : v.toInt < 0
      · right; right; rw [if_neg h1, if_pos h2]
      · right; left; rw [if_neg h1, if_neg h2]
  obtain ⟨_hQlo, hQhi⟩ :=
    RawNDArray.cell_tdiv_in_int64_range_L2 x C v hv hC hCeilPos
  have hQnn : (0 : Int) ≤
      Int.tdiv ((v.toInt.natAbs : Int) * (C : Int))
        (ceilSqrt x.intView.l2NormSq : Int) :=
    RawNDArray.cell_tdiv_nonneg v C (ceilSqrt x.intView.l2NormSq)
  obtain ⟨hMulLo, hMulHi⟩ :=
    RawNDArray.sign_mul_quot_in_int64_range _ _ hSign hQnn hQhi
  have hmin : Int64.minValue.toInt = -2 ^ 63 := Int64.toInt_minValue
  have hmax : Int64.maxValue.toInt = 2 ^ 63 - 1 := Int64.toInt_maxValue
  rw [hmin] at hMulLo
  rw [hmax] at hMulHi
  have hBmodEq : ((if v.toInt > 0 then (1 : Int) else if v.toInt < 0 then -1 else 0) *
                  Int.tdiv ((v.toInt.natAbs : Int) * (C : Int))
                    (ceilSqrt x.intView.l2NormSq : Int)).bmod (2 ^ 64)
               = (if v.toInt > 0 then (1 : Int) else if v.toInt < 0 then -1 else 0) *
                  Int.tdiv ((v.toInt.natAbs : Int) * (C : Int))
                    (ceilSqrt x.intView.l2NormSq : Int) := by
    apply Int.bmod_eq_of_le
    · have hPow : -((2 ^ 64 : Nat) : Int) / 2 = -2 ^ 63 := by decide
      omega
    · have hPow : (((2 ^ 64 : Nat) : Int) + 1) / 2 = 2 ^ 63 := by decide
      omega
  rw [hBmodEq]
  -- Step 6: apply Lemma 2 (cell_tdiv_sign_decomp) in reverse direction
  exact (RawNDArray.cell_tdiv_sign_decomp v C (ceilSqrt x.intView.l2NormSq : Int)).symm

/-- **L2 Lemma 1**: `sumIntCells (squareInt64 x) = (intView.l2NormSq x : Int)`
    under the per-cell B² overflow guard. Mirrors L1's
    `sumIntCells_absInt64_eq_intView_l1Norm`. -/
theorem RawNDArray.sumIntCells_squareInt64_eq_intView_l2NormSq
    (x : RawNDArray Int64)
    (hSqStrict : ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63) :
    RawNDArray.sumIntCells (RawNDArray.squareInt64 x)
      = (x.intView.l2NormSq : Int) := by
  -- Reduce both sides to foldl over x.data via List.foldl_map
  show ((x.data.map (fun v => v * v)).foldl
          (fun acc v => acc + v.toInt) 0 : Int)
    = (((x.data.map Int64.toInt).foldl (fun acc v => acc + v.natAbs * v.natAbs) 0
         : Nat) : Int)
  rw [List.foldl_map, List.foldl_map]
  -- Per-cell: (v*v).toInt = (v.toInt.natAbs * v.toInt.natAbs : Int)
  -- Induction over x.data + cell_roundtrip_square at the head
  suffices h : ∀ (xs : List Int64) (acc0 : Nat),
      (∀ v ∈ xs, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63) →
      List.foldl (fun acc v => acc + (v * v).toInt) (acc0 : Int) xs
        = ((List.foldl (fun acc v => acc + v.toInt.natAbs * v.toInt.natAbs) acc0 xs
             : Nat) : Int) by
    have := h x.data 0 hSqStrict
    convert this using 2
  intro xs
  induction xs with
  | nil => intros; simp
  | cons head tail ih =>
      intro acc0 hAll
      have hHead : head.toInt.natAbs * head.toInt.natAbs < 2 ^ 63 :=
        hAll head (by simp)
      have hTail : ∀ v ∈ tail, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63 := fun v hv =>
        hAll v (by simp [hv])
      simp only [List.foldl_cons]
      rw [RawNDArray.cell_roundtrip_square hHead]
      have hAccCast : ((acc0 : Int) + ((head.toInt.natAbs * head.toInt.natAbs : Nat) : Int))
                    = ((acc0 + head.toInt.natAbs * head.toInt.natAbs : Nat) : Int) := by
        push_cast; ring
      rw [hAccCast]
      exact ih (acc0 + head.toInt.natAbs * head.toInt.natAbs) hTail


/-- **L2 list-level lift**: native form's else-branch `.intView.data`
    equals math view's `l2Clip C .data`. Mirrors L1 db95ab2.

    The proof first rewrites the native form's complex divisor
    expression (natIsqrt + ceiling) to `(ceilSqrt l2NormSq : Int)`
    using the native-to-math bridge (L2 Lemma 1 +
    natIsqrt_ceiling_eq_ceilSqrt), then applies zipWith_collapse +
    List.map_congr_left + the per-cell L2 theorem. -/
theorem RawNDArray.l2ClipInt64Native_else_intView_data_eq
    (x : RawNDArray Int64) (C : Nat)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hSqStrict : ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs)
    (hCeilPos : 0 < ceilSqrt x.intView.l2NormSq) :
    -- LHS: the native form's else-branch result with the natIsqrt+ceiling divisor
    (RawNDArray.mulElementwiseInt64
        (RawNDArray.signInt64 x)
        (RawNDArray.floorDivScalarIntInt64
          (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x))
          (((let sqSumNat :=
                (RawNDArray.sumIntCells (RawNDArray.squareInt64 x)).toNat
             let nFloor := ScalarPrim.natIsqrt sqSumNat
             if nFloor * nFloor < sqSumNat then nFloor + 1 else nFloor) : Nat) :
              Int))).intView.data
    = x.data.map (fun v => Int.tdiv (v.toInt * (C : Int))
                                     (ceilSqrt x.intView.l2NormSq : Int)) := by
  -- Step A: convert the native form's divisor to (ceilSqrt l2NormSq : Int)
  have hSqSum : RawNDArray.sumIntCells (RawNDArray.squareInt64 x)
              = (x.intView.l2NormSq : Int) :=
    RawNDArray.sumIntCells_squareInt64_eq_intView_l2NormSq x hSqStrict
  have hSqSumNat : (RawNDArray.sumIntCells (RawNDArray.squareInt64 x)).toNat
                 = x.intView.l2NormSq := by
    rw [hSqSum]
    exact Int.toNat_natCast _
  -- The native ceiling-sqrt divisor equals ceilSqrt l2NormSq (Nat)
  have hDiv : (let sqSumNat :=
                  (RawNDArray.sumIntCells (RawNDArray.squareInt64 x)).toNat
                let nFloor := ScalarPrim.natIsqrt sqSumNat
                (if nFloor * nFloor < sqSumNat then nFloor + 1 else nFloor : Nat))
            = ceilSqrt x.intView.l2NormSq := by
    simp only [hSqSumNat]
    exact RawNDArray.natIsqrt_ceiling_eq_ceilSqrt _
  rw [hDiv]
  -- Step B: use zipWith_collapse to express the data as a single map
  show ((RawNDArray.mulElementwiseInt64 _ _).data.map Int64.toInt) = _
  rw [RawNDArray.l1ClipInt64Native_data_zipWith_collapse (C : Int) x
        ((ceilSqrt x.intView.l2NormSq : Nat) : Int)]
  rw [List.map_map]
  -- Step C: apply per-cell L2 theorem via List.map_congr_left
  apply List.map_congr_left
  intro v hv
  exact RawNDArray.l2ClipInt64Native_cell_intView_eq_else x v hv
    (hStrict v hv) (hBC v hv) hC hCeilPos

theorem RawNDArray.scaleRowsToRadiusWithDivisorsInt64_shape
    (C : Nat) (x : RawNDArray Int64) (divisors : RawNDArray Int) :
    (RawNDArray.scaleRowsToRadiusWithDivisorsInt64 C x divisors).shape = x.shape := by
  cases x with
  | mk shape data =>
      cases shape <;> rfl

theorem RawNDArray.l1ScaleRowsToRadiusInt64_shape
    (C : Nat) (x : RawNDArray Int64) :
    (x.l1ScaleRowsToRadiusInt64 C).shape = x.shape := by
  cases x with
  | mk shape data =>
      cases shape <;> rfl

theorem RawNDArray.l2ScaleRowsToRadiusInt64_shape
    (C : Nat) (x : RawNDArray Int64) :
    (x.l2ScaleRowsToRadiusInt64 C).shape = x.shape := by
  cases x with
  | mk shape data =>
      cases shape <;> rfl

theorem RawNDArray.l2ClipRowsInt64_eq_mapRows
    (C : Nat) {x : RawNDArray Int64} (hvalid : x.Valid)
    (hsqBound : ∀ n ∈ (RawNDArray.rowL2SqSumsInt64 x).data,
      0 ≤ n ∧ n.toNat ≤ 9223372036854775807) :
    x.l2ClipRowsInt64 C = x.mapRows (RawNDArray.l2ClipInt64 C) := by
  cases x with
  | mk shape data =>
      cases shape with
      | nil => rfl
      | cons n inner =>
          simp only [RawNDArray.Valid, List.natProd_cons] at hvalid
          rw [RawNDArray.mk.injEq]
          constructor
          · rfl
          · dsimp [RawNDArray.l2ClipRowsInt64, RawNDArray.mapRows,
                RawNDArray.rowL2SqSumsInt64, RawNDArray.rowCeilSqrtInt,
                RawNDArray.mulRowsInt,
                RawNDArray.ltRowsInt, RawNDArray.boolToIntRows,
                RawNDArray.addRowsInt, RawNDArray.map,
                RawNDArray.floorDivByRowsInt64,
                RawNDArray.mulElementwiseRowsInt64,
                RawNDArray.whereRowsLeConstInt64, RawNDArray.maxConstRowsInt,
                RawNDArray.reshapeRowsLikeInt64, RawNDArray.floorDivBroadcastPositiveInt64,
                RawNDArray.leConstRowsInt, RawNDArray.reshapeBoolRowsLikeInt64,
                RawNDArray.whereBroadcastInt64, RawNDArray.map]
            rw [RawNDArray.rowFloorSqrtIntExec_eq_rowFloorSqrtInt
              (({ shape := n :: inner, data := data } :
                RawNDArray Int64).flattenRows).squareInt64.sumRowsInt64
              (by simpa [RawNDArray.rowL2SqSumsInt64] using hsqBound)]
            dsimp [RawNDArray.rowFloorSqrtInt, RawNDArray.map]
            apply congrArg (fun rows : List (RawNDArray Int64) =>
              rows.flatMap (fun x => x.data))
            apply List.ext_getElem
            · simp
            · intro i hiL hiR
              simp [List.getElem_ofFn]
              have hi : i < n := by
                simpa [List.length_ofFn] using hiR
              let sqRows : RawNDArray Int :=
                (({ shape := n :: inner, data := data } :
                  RawNDArray Int64).flattenRows).squareInt64.sumRowsInt64
              let rowSq : Nat → Int := fun k =>
                ({ shape := inner,
                   data := List.take inner.natProd
                     (List.drop (k * inner.natProd) data) } :
                  RawNDArray Int64).squareInt64.sumIntCells
              have hsqSome :
                  sqRows.data[i]? =
                    some (rowSq i) := by
                dsimp [sqRows, rowSq, RawNDArray.reshape, RawNDArray.squareInt64,
                  RawNDArray.flattenRows, RawNDArray.squareInt64,
                  RawNDArray.sumRowsInt64, RawNDArray.sumIntCells]
                simp [hi, List.getElem_ofFn, List.natProd]
              have hsqSomeRec :
                  (⟨(({ shape := n :: inner, data := data } :
                        RawNDArray Int64).flattenRows).shape,
                    List.map (fun v => v * v)
                      (({ shape := n :: inner, data := data } :
                        RawNDArray Int64).flattenRows).data⟩ : RawNDArray Int64).sumRowsInt64.data[i]? =
                    some (rowSq i) := by
                dsimp [rowSq, RawNDArray.flattenRows, RawNDArray.reshape,
                  RawNDArray.squareInt64, RawNDArray.sumRowsInt64, RawNDArray.sumIntCells]
                simp [hi, List.getElem_ofFn, List.natProd]
              have hcondRows :
                  (sqRows.data[i]?).getD 0 =
                    rowSq i := by
                rw [hsqSome]
                rfl
              have hcondRowsRec :
                    (⟨(({ shape := n :: inner, data := data } :
                          RawNDArray Int64).flattenRows).shape,
                      List.map (fun v => v * v)
                        (({ shape := n :: inner, data := data } :
                          RawNDArray Int64).flattenRows).data⟩ : RawNDArray Int64).sumRowsInt64.data[i]?.getD 0 =
                    rowSq i := by
                rw [hsqSomeRec]
                rfl
              let ceilRows : RawNDArray Int := RawNDArray.rowCeilSqrtInt sqRows
              by_cases hnorm : rowSq i ≤ (C : Int) * (C : Int)
              ·
                have hcond :
                    (⟨inner,
                      List.take inner.natProd
                      (List.drop (i * inner.natProd)
                          data)⟩ :
                      RawNDArray Int64).squareInt64.sumIntCells ≤
                    (C : Int) * (C : Int) := by
                      simpa [rowSq]
                        using hnorm
                have hcondTrue :
                    (Option.map (fun v => decide (v ≤ (C : Int) * (C : Int)))
                        sqRows.data[i]?).getD false = true := by
                  rw [hsqSome]
                  simp [hnorm]
                have hcondTrueRec :
                    (Option.map (fun v => decide (v ≤ (C : Int) * (C : Int)))
                        (⟨(({ shape := n :: inner, data := data } :
                          RawNDArray Int64).flattenRows).shape,
                          List.map (fun v => v * v)
                            (({ shape := n :: inner, data := data } :
                              RawNDArray Int64).flattenRows).data⟩ :
                          RawNDArray Int64).sumRowsInt64.data[i]?).getD false = true := by
                  rw [hsqSomeRec]
                  simp [hnorm]
                rw [hcondTrue]
                simp [RawNDArray.l2ClipInt64, hcond]
              ·
                simp [RawNDArray.l2ClipInt64, RawNDArray.absInt64,
                  RawNDArray.signInt64, RawNDArray.mulScalarIntInt64,
                  RawNDArray.floorDivScalarIntInt64,
                  RawNDArray.mulElementwiseInt64, RawNDArray.squareInt64,
                  List.map_take, List.map_drop]
                let quotRows : Fin n → RawNDArray Int64 := fun j =>
                  let d :=
                    ((List.zipWith (fun x y => max (x + y) 1)
                        (List.map (fun v =>
                          (ScalarPrim.natIsqrt v.toNat : Int)) sqRows.data)
                        (List.zipWith (fun x y => if x < y then 1 else 0)
                          (List.map (((fun a => a * a) ∘ fun v =>
                            (ScalarPrim.natIsqrt v.toNat : Int))) sqRows.data)
                          sqRows.data))[j.val]?).getD 1
                  { shape := inner,
                    data := List.take inner.natProd
                      (List.drop (j.val * inner.natProd)
                        (List.map
                          ((fun v => Int64.ofInt (v.toInt.fdiv d)) ∘
                            (fun v => v * Int64.ofInt (C : Int)) ∘
                            fun v => Int64.ofInt |v.toInt|)
                          data)) }
                have hquotRowsLen : ∀ j : Fin n, (quotRows j).data.length = inner.natProd := by
                  intro j
                  dsimp [quotRows]
                  rw [List.length_take, List.length_drop, List.length_map]
                  rw [hvalid]
                  apply Nat.min_eq_left
                  apply Nat.le_sub_of_add_le
                  have hle := Nat.mul_le_mul_right inner.natProd (Nat.succ_le_of_lt j.isLt)
                  rw [Nat.succ_mul] at hle
                  simpa [Nat.add_comm] using hle
                have hquotSliceLen (j : Fin n) :
                    (List.take inner.natProd
                          (List.drop (j.val * inner.natProd)
                            (List.flatMap (fun x => x.data) (List.ofFn quotRows)))).length =
                      inner.natProd := by
                  rw [flatten_ofFn_block_extract
                    (blockSize := inner.natProd) (rows := quotRows)
                    (hlen := hquotRowsLen) (i := j.val) (hi := j.isLt)]
                  exact hquotRowsLen j
                let outerRows : Fin n → RawNDArray Int64 := fun j =>
                  { shape := inner,
                    data := List.zipWith (fun x1 x2 => x1 * x2)
                      (List.take inner.natProd
                        (List.drop (j.val * inner.natProd)
                          (List.map (fun v => if 0 < v.toInt then 1 else if v.toInt < 0 then -1 else 0) data)))
                      (List.take inner.natProd
                        (List.drop (j.val * inner.natProd)
                          (List.flatMap (fun x => x.data) (List.ofFn quotRows)))) }
                have houterRowsLen : ∀ j : Fin n, (outerRows j).data.length = inner.natProd := by
                  intro j
                  change (List.zipWith (fun x1 x2 => x1 * x2)
                      (List.take inner.natProd
                        (List.drop (j.val * inner.natProd)
                          (List.map (fun v => if 0 < v.toInt then 1 else if v.toInt < 0 then -1 else 0) data)))
                      (List.take inner.natProd
                        (List.drop (j.val * inner.natProd)
                          (List.flatMap (fun x => x.data) (List.ofFn quotRows))))).length =
                    inner.natProd
                  rw [List.length_zipWith]
                  have hsign :
                      (List.take inner.natProd
                        (List.drop (j.val * inner.natProd)
                          (List.map (fun v => if 0 < v.toInt then 1 else if v.toInt < 0 then -1 else 0) data))).length =
                        inner.natProd := by
                      rw [List.length_take, List.length_drop, List.length_map]
                      rw [hvalid]
                      apply Nat.min_eq_left
                      apply Nat.le_sub_of_add_le
                      have hle := Nat.mul_le_mul_right inner.natProd (Nat.succ_le_of_lt j.isLt)
                      rw [Nat.succ_mul] at hle
                      simpa [Nat.add_comm] using hle
                  have hquot :
                      (List.take inner.natProd
                        (List.drop (j.val * inner.natProd)
                          (List.flatMap (fun x => x.data) (List.ofFn quotRows)))).length =
                        inner.natProd := hquotSliceLen j
                  change min
                      (List.take inner.natProd
                        (List.drop (j.val * inner.natProd)
                          (List.map (fun v => if 0 < v.toInt then 1 else if v.toInt < 0 then -1 else 0) data))).length
                      (List.take inner.natProd
                        (List.drop (j.val * inner.natProd)
                          (List.flatMap (fun x => x.data) (List.ofFn quotRows)))).length =
                        inner.natProd
                  simpa [List.flatMap] using
                    (congrArg₂ Nat.min hsign hquot).trans (Nat.min_self inner.natProd)
                have hcond :
                    ¬((⟨inner,
                      List.take inner.natProd
                      (List.drop (i * inner.natProd)
                        (List.map (fun v => v * v) data))⟩ :
                      RawNDArray Int64).sumIntCells ≤
                    (C : Int) * (C : Int)) := by
                  simpa [rowSq, RawNDArray.squareInt64, List.map_take, List.map_drop]
                    using hnorm
                have hceilRows :
                    (ceilRows.data[i]?).getD 1 =
                      (if
                        (ScalarPrim.natIsqrt (rowSq i).toNat : Int) *
                          (ScalarPrim.natIsqrt (rowSq i).toNat : Int) < rowSq i then
                        (ScalarPrim.natIsqrt (rowSq i).toNat : Int) + 1
                      else
                        (ScalarPrim.natIsqrt (rowSq i).toNat : Int)) := by
                  exact RawNDArray.rowCeilSqrtInt_getD_of_getElem?
                    (rows := sqRows) (i := i) hsqSome
                have hrowSqPos : (0 : Int) < rowSq i := by
                  have hCnonneg : (0 : Int) ≤ (C : Int) * (C : Int) := by
                    nlinarith [show (0 : Int) ≤ (C : Int) by exact_mod_cast Nat.zero_le C]
                  omega
                have hceilGeOne :
                    (1 : Int) ≤
                      (if
                        (ScalarPrim.natIsqrt (rowSq i).toNat : Int) *
                          (ScalarPrim.natIsqrt (rowSq i).toNat : Int) < rowSq i then
                        (ScalarPrim.natIsqrt (rowSq i).toNat : Int) + 1
                      else
                        (ScalarPrim.natIsqrt (rowSq i).toNat : Int)) := by
                  let r : Int := (ScalarPrim.natIsqrt (rowSq i).toNat : Int)
                  have hrNonneg : (0 : Int) ≤ r := by
                    dsimp [r]
                    exact_mod_cast Nat.zero_le (ScalarPrim.natIsqrt (rowSq i).toNat)
                  by_cases hr : r * r < rowSq i
                  · simp [r, hr]
                  · have hrPos : (1 : Int) ≤ r := by
                      by_contra hnot
                      have hrle : r ≤ 0 := by omega
                      have hr0 : r = 0 := by omega
                      have : r * r < rowSq i := by
                        rw [hr0]
                        simpa using hrowSqPos
                      exact hr this
                    simpa [r, hr] using hrPos
                have hceilRowsMax :
                    (Option.map (fun v => max v 1) (ceilRows.data[i]?)).getD 1 =
                      (if
                        (ScalarPrim.natIsqrt (rowSq i).toNat : Int) *
                          (ScalarPrim.natIsqrt (rowSq i).toNat : Int) < rowSq i then
                        (ScalarPrim.natIsqrt (rowSq i).toNat : Int) + 1
                      else
                        (ScalarPrim.natIsqrt (rowSq i).toNat : Int)) := by
                  cases hopt : ceilRows.data[i]? with
                  | none =>
                      rw [hopt] at hceilRows
                      simpa using hceilRows
                  | some d =>
                      rw [hopt] at hceilRows
                      simp only [Option.getD_some] at hceilRows
                      simp only [Option.map_some, Option.getD_some]
                      rw [hceilRows]
                      exact max_eq_left hceilGeOne
                have hceilRowsMaxDirect :
                    ((List.zipWith (fun x y => max (x + y) 1)
                        (List.map (fun v =>
                          (ScalarPrim.natIsqrt v.toNat : Int)) sqRows.data)
                        (List.zipWith (fun x y => if x < y then 1 else 0)
                          (List.map (((fun a => a * a) ∘ fun v =>
                            (ScalarPrim.natIsqrt v.toNat : Int))) sqRows.data)
                          sqRows.data))[i]?).getD 1 =
                      (if
                        (ScalarPrim.natIsqrt (rowSq i).toNat : Int) *
                          (ScalarPrim.natIsqrt (rowSq i).toNat : Int) < rowSq i then
                        (ScalarPrim.natIsqrt (rowSq i).toNat : Int) + 1
                      else
                        (ScalarPrim.natIsqrt (rowSq i).toNat : Int)) := by
                  simp [List.getElem?_zipWith, List.getElem?_map, hsqSome,
                    RawNDArray.ceilBumpInt_eq_if, max_eq_left hceilGeOne]
                have hcondFalse :
                    (Option.map (fun v => decide (v ≤ (C : Int) * (C : Int)))
                        sqRows.data[i]?).getD false = false := by
                  rw [hsqSome]
                  simp [hnorm]
                have hcondFalseRec :
                    (Option.map (fun v => decide (v ≤ (C : Int) * (C : Int)))
                        (⟨(({ shape := n :: inner, data := data } :
                          RawNDArray Int64).flattenRows).shape,
                          List.map (fun v => v * v)
                            (({ shape := n :: inner, data := data } :
                              RawNDArray Int64).flattenRows).data⟩ :
                          RawNDArray Int64).sumRowsInt64.data[i]?).getD false = false := by
                  rw [hsqSomeRec]
                  simp [hnorm]
                rw [hcondFalseRec, if_neg hcond]
                simp only [Bool.false_eq_true, if_false]
                rw [RawNDArray.mk.injEq]
                constructor
                · rfl
                · have houterAtI :=
                    flatten_ofFn_block_extract
                      (blockSize := inner.natProd) (rows := outerRows)
                      (hlen := houterRowsLen) (i := i) (hi := hi)
                  dsimp [outerRows] at houterAtI
                  rw [flatten_ofFn_block_extract
                    (blockSize := inner.natProd) (rows := quotRows)
                    (hlen := hquotRowsLen) (i := i) (hi := hi)] at houterAtI
                  dsimp [quotRows] at houterAtI
                  rw [hceilRowsMaxDirect] at houterAtI
                  simpa [outerRows, quotRows, ceilRows, sqRows, RawNDArray.rowCeilSqrtInt,
                    RawNDArray.mulRowsInt, RawNDArray.ltRowsInt, RawNDArray.boolToIntRows,
                    RawNDArray.addRowsInt, RawNDArray.rowFloorSqrtInt, RawNDArray.squareInt64,
                    RawNDArray.map, rowSq, RawNDArray.sumIntCells,
                    RawNDArray.ceilBumpInt_eq_if] using houterAtI

theorem RawNDArray.l2ClipRowsInt64_shape (C : Nat) (x : RawNDArray Int64) :
    (x.l2ClipRowsInt64 C).shape = x.shape := by
  cases x with
  | mk shape data =>
      cases shape <;> rfl

theorem RawNDArray.l1ClipRowsInt64FloorSlack_shape (C : Nat) (x : RawNDArray Int64) :
    (x.l1ClipRowsInt64FloorSlack C).shape = x.shape := by
  cases x with
  | mk shape data =>
      cases shape <;> rfl

theorem RawNDArray.l2ClipRowsInt64FloorSlack_shape (C : Nat) (x : RawNDArray Int64) :
    (x.l2ClipRowsInt64FloorSlack C).shape = x.shape := by
  cases x with
  | mk shape data =>
      cases shape <;> rfl

theorem RawNDArray.floorDivByRowsInt64_data_length_of_valid
    (x : RawNDArray Int64) (rows : RawNDArray Int) (h : x.Valid) :
    (RawNDArray.floorDivByRowsInt64 x rows).data.length = x.data.length := by
  cases x with
  | mk shape data =>
      cases shape with
      | nil => rfl
      | cons n inner =>
          simp only [RawNDArray.Valid, List.natProd_cons] at h
          let outRows : Fin n → RawNDArray Int64 := fun i =>
            let d := ((RawNDArray.maxConstRowsInt rows 1).data[i.val]?).getD 1
            RawNDArray.floorDivScalarIntInt64
              ⟨inner, data.drop (i.val * inner.natProd) |>.take inner.natProd⟩ d
          dsimp [RawNDArray.floorDivByRowsInt64, RawNDArray.maxConstRowsInt,
            RawNDArray.reshapeRowsLikeInt64, RawNDArray.floorDivBroadcastPositiveInt64]
          change ((List.ofFn outRows).flatMap (fun x => x.data)).length = data.length
          rw [flatMap_ofFn_data_length outRows]
          · exact h.symm
          · intro i
            dsimp [outRows]
            rw [RawNDArray.floorDivScalarIntInt64_data_length]
            exact take_drop_block_length h i.isLt

theorem RawNDArray.floorDivByRowsInt64_row_slice
    (x : RawNDArray Int64) (rows : RawNDArray Int)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner) (hvalid : x.Valid) (i : Fin n) :
    List.take inner.natProd
        (List.drop (i.val * inner.natProd)
          (RawNDArray.floorDivByRowsInt64 x rows).data) =
      (RawNDArray.floorDivScalarIntInt64
        ⟨inner, List.take inner.natProd
          (List.drop (i.val * inner.natProd) x.data)⟩
        (((RawNDArray.maxConstRowsInt rows 1).data[i.val]?).getD 1)).data := by
  cases x with
  | mk shape data =>
      simp only at hshape
      subst shape
      simp only [RawNDArray.Valid, List.natProd_cons] at hvalid
      let outRows : Fin n → RawNDArray Int64 := fun j =>
        let d := ((RawNDArray.maxConstRowsInt rows 1).data[j.val]?).getD 1
        RawNDArray.floorDivScalarIntInt64
          ⟨inner, data.drop (j.val * inner.natProd) |>.take inner.natProd⟩ d
      have hlen : ∀ j : Fin n, (outRows j).data.length = inner.natProd := by
        intro j
        dsimp [outRows]
        rw [RawNDArray.floorDivScalarIntInt64_data_length]
        exact take_drop_block_length hvalid j.isLt
      dsimp [RawNDArray.floorDivByRowsInt64, RawNDArray.reshapeRowsLikeInt64,
        RawNDArray.floorDivBroadcastPositiveInt64]
      change List.take inner.natProd
          (List.drop (i.val * inner.natProd)
            ((List.ofFn outRows).flatMap (fun x => x.data))) =
        (outRows i).data
      exact flatten_ofFn_block_extract
        (blockSize := inner.natProd) (rows := outRows)
        (hlen := hlen) (i := i.val) (hi := i.isLt)

theorem RawNDArray.floorDivByRowsPositiveFloorWhereInt64_data_length_of_valid
    (cond : RawNDArray Bool) (x : RawNDArray Int64) (rows : RawNDArray Int)
    (h : x.Valid) :
    (RawNDArray.floorDivByRowsPositiveFloorWhereInt64 cond x rows).data.length =
      x.data.length := by
  cases x with
  | mk shape data =>
      cases shape with
      | nil => rfl
      | cons n inner =>
          simp only [RawNDArray.Valid, List.natProd_cons] at h
          let outRows : Fin n → RawNDArray Int64 := fun i =>
            let active := (cond.data[i.val]?).getD false
            let d := (rows.data[i.val]?).getD 0
            if active then
              ⟨inner, List.take inner.natProd
                (List.drop (i.val * inner.natProd)
                  (data.map (fun v =>
                    Int64.ofInt (Int.fdiv v.toInt (max d 0)))))⟩
            else
              ⟨inner, List.replicate inner.natProd 0⟩
          dsimp [RawNDArray.floorDivByRowsPositiveFloorWhereInt64,
            RawNDArray.reshapeRowsLikeInt64,
            RawNDArray.floorDivBroadcastPositiveFloorWhereInt64]
          change ((List.ofFn outRows).flatMap (fun x => x.data)).length = data.length
          rw [flatMap_ofFn_data_length outRows]
          · exact h.symm
          · intro i
            dsimp [outRows]
            split
            · apply take_drop_block_length
                (n := n) (blockSize := inner.natProd) (i := i.val)
                (by rw [List.length_map, h]) i.isLt
            · simp

theorem RawNDArray.floorDivByRowsPositiveFloorWhereInt64_row_slice
    (cond : RawNDArray Bool) (x : RawNDArray Int64) (rows : RawNDArray Int)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner) (hvalid : x.Valid) (i : Fin n) :
    List.take inner.natProd
        (List.drop (i.val * inner.natProd)
          (RawNDArray.floorDivByRowsPositiveFloorWhereInt64 cond x rows).data) =
      (if (cond.data[i.val]?).getD false then
        (RawNDArray.floorDivScalarPositiveFloorInt64
          ⟨inner, List.take inner.natProd
            (List.drop (i.val * inner.natProd) x.data)⟩
          ((rows.data[i.val]?).getD 0).toNat).data
      else
        List.replicate inner.natProd 0) := by
  cases x with
  | mk shape data =>
      simp only at hshape
      subst shape
      simp only [RawNDArray.Valid, List.natProd_cons] at hvalid
      let outRows : Fin n → RawNDArray Int64 := fun j =>
        if (cond.data[j.val]?).getD false = true then
          ⟨inner, List.take inner.natProd
            (List.drop (j.val * inner.natProd)
              (data.map (fun v =>
                  Int64.ofInt
                  (Int.fdiv v.toInt
                    (max ((rows.data[j.val]?).getD 0) 0)))))⟩
        else
          ⟨inner, List.replicate inner.natProd 0⟩
      have hlen : ∀ j : Fin n, (outRows j).data.length = inner.natProd := by
        intro j
        dsimp [outRows]
        split
        · apply take_drop_block_length
            (n := n) (blockSize := inner.natProd) (i := j.val)
            (by rw [List.length_map, hvalid]) j.isLt
        · simp
      dsimp [RawNDArray.floorDivByRowsPositiveFloorWhereInt64,
        RawNDArray.reshapeRowsLikeInt64,
        RawNDArray.floorDivBroadcastPositiveFloorWhereInt64]
      have hblock :
          List.take inner.natProd
              (List.drop (i.val * inner.natProd)
                ((List.ofFn outRows).flatMap (fun x => x.data))) =
            (outRows i).data := by
        rw [flatten_ofFn_block_extract
          (blockSize := inner.natProd) (rows := outRows)
          (hlen := hlen) (i := i.val) (hi := i.isLt)]
      by_cases hactive : (cond.data[i.val]?).getD false = true
      · have hdiv (v : Int64) :
            Int.fdiv v.toInt (max ((rows.data[i.val]?).getD 0) 0) =
              v.toInt / max ((rows.data[i.val]?).getD 0) 0 := by
          rw [Int.fdiv_eq_ediv_of_nonneg _ (le_max_right _ _)]
        simpa [outRows, hactive, RawNDArray.floorDivScalarPositiveFloorInt64,
            List.map_take, List.map_drop, hdiv] using hblock
      · simpa [outRows, hactive] using hblock

theorem RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64_shape
    (cond : RawNDArray Bool) (x : RawNDArray Int64) (rows : RawNDArray Int)
    (elseX : RawNDArray Int64) (hElse : elseX.shape = x.shape) :
    (RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64 cond x rows elseX).shape =
      x.shape := by
  cases x with
  | mk shape data =>
      cases shape with
      | nil =>
          simpa [RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64,
            RawNDArray.reshapeRowsLikeInt64,
            RawNDArray.floorDivBroadcastPositiveFloorWhereElseInt64] using hElse
      | cons n inner =>
          rfl

theorem RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64_data_length_of_valid
    (cond : RawNDArray Bool) (x : RawNDArray Int64) (rows : RawNDArray Int)
    (elseX : RawNDArray Int64) (h : x.Valid)
    (hElse : elseX.data.length = x.data.length) :
    (RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64 cond x rows elseX).data.length =
      x.data.length := by
  cases x with
  | mk shape data =>
      cases shape with
      | nil => simpa [RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64,
          RawNDArray.reshapeRowsLikeInt64,
          RawNDArray.floorDivBroadcastPositiveFloorWhereElseInt64] using hElse
      | cons n inner =>
          simp only [RawNDArray.Valid, List.natProd_cons] at h
          have hElse' : elseX.data.length = n * inner.natProd := by
            rw [hElse, h]
          let outRows : Fin n → RawNDArray Int64 := fun i =>
            let active := (cond.data[i.val]?).getD false
            let d := (rows.data[i.val]?).getD 0
            if active then
              ⟨inner, List.take inner.natProd
                (List.drop (i.val * inner.natProd)
                  (data.map (fun v =>
                    Int64.ofInt (Int.fdiv v.toInt (max d 0)))))⟩
            else
              ⟨inner, elseX.data.drop (i.val * inner.natProd) |>.take inner.natProd⟩
          dsimp [RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64,
            RawNDArray.reshapeRowsLikeInt64,
            RawNDArray.floorDivBroadcastPositiveFloorWhereElseInt64]
          change ((List.ofFn outRows).flatMap (fun x => x.data)).length = data.length
          rw [flatMap_ofFn_data_length outRows]
          · exact h.symm
          · intro i
            dsimp [outRows]
            split
            · apply take_drop_block_length
                (n := n) (blockSize := inner.natProd) (i := i.val)
                (by rw [List.length_map, h]) i.isLt
            · exact take_drop_block_length hElse' i.isLt

theorem RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64_row_slice
    (cond : RawNDArray Bool) (x : RawNDArray Int64) (rows : RawNDArray Int)
    (elseX : RawNDArray Int64)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner) (hvalid : x.Valid)
    (hElse : elseX.data.length = x.data.length) (i : Fin n) :
    List.take inner.natProd
        (List.drop (i.val * inner.natProd)
          (RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64 cond x rows elseX).data) =
      (if (cond.data[i.val]?).getD false then
        (RawNDArray.floorDivScalarPositiveFloorInt64
          ⟨inner, List.take inner.natProd
            (List.drop (i.val * inner.natProd) x.data)⟩
          ((rows.data[i.val]?).getD 0).toNat).data
      else
        List.take inner.natProd
          (List.drop (i.val * inner.natProd) elseX.data)) := by
  cases x with
  | mk shape data =>
      simp only at hshape
      subst shape
      simp only [RawNDArray.Valid, List.natProd_cons] at hvalid
      have hElse' : elseX.data.length = n * inner.natProd := by
        rw [hElse, hvalid]
      let outRows : Fin n → RawNDArray Int64 := fun j =>
        if (cond.data[j.val]?).getD false = true then
          ⟨inner, List.take inner.natProd
            (List.drop (j.val * inner.natProd)
              (data.map (fun v =>
                  Int64.ofInt
                  (Int.fdiv v.toInt
                    (max ((rows.data[j.val]?).getD 0) 0)))))⟩
        else
          ⟨inner, List.take inner.natProd
            (List.drop (j.val * inner.natProd) elseX.data)⟩
      have hlen : ∀ j : Fin n, (outRows j).data.length = inner.natProd := by
        intro j
        dsimp [outRows]
        split
        · apply take_drop_block_length
            (n := n) (blockSize := inner.natProd) (i := j.val)
            (by rw [List.length_map, hvalid]) j.isLt
        · exact take_drop_block_length hElse' j.isLt
      dsimp [RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64,
        RawNDArray.reshapeRowsLikeInt64,
        RawNDArray.floorDivBroadcastPositiveFloorWhereElseInt64]
      have hblock :
          List.take inner.natProd
              (List.drop (i.val * inner.natProd)
                ((List.ofFn outRows).flatMap (fun x => x.data))) =
            (outRows i).data := by
        rw [flatten_ofFn_block_extract
          (blockSize := inner.natProd) (rows := outRows)
          (hlen := hlen) (i := i.val) (hi := i.isLt)]
      by_cases hactive : (cond.data[i.val]?).getD false = true
      · have hdiv (v : Int64) :
            Int.fdiv v.toInt (max ((rows.data[i.val]?).getD 0) 0) =
              v.toInt / max ((rows.data[i.val]?).getD 0) 0 := by
          rw [Int.fdiv_eq_ediv_of_nonneg _ (le_max_right _ _)]
        simpa [outRows, hactive, RawNDArray.floorDivScalarPositiveFloorInt64,
            List.map_take, List.map_drop, hdiv] using hblock
      · simpa [outRows, hactive] using hblock

theorem RawNDArray.l2ClipRowsInt64FloorSlack_row_denom_eq
    (x : RawNDArray Int64)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner)
    (hsqBound : ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 x).data,
      0 ≤ m ∧ m.toNat ≤ 9223372036854775807)
    (i : Fin n) :
    let sqSums := RawNDArray.rowL2SqSumsInt64 x
    let roots := RawNDArray.rowFloorSqrtIntExec sqSums
    let rootsSq := RawNDArray.mulRowsInt roots roots
    let needs := RawNDArray.ltRowsInt rootsSq sqSums
    let bumps := RawNDArray.boolToIntRows needs
    let divisors := RawNDArray.addRowsInt roots bumps
    let row : RawNDArray Int64 :=
      ⟨inner, List.take inner.natProd
        (List.drop (i.val * inner.natProd) x.data)⟩
    let sqSum := RawNDArray.sumIntCells (RawNDArray.squareInt64 row)
    let root := ScalarPrim.natIsqrt sqSum.toNat
    ((divisors.data[i.val]?).getD 0).toNat =
      if (root : Int) * (root : Int) < sqSum then root + 1 else root := by
  cases x with
  | mk shape data =>
      simp only at hshape
      subst shape
      dsimp
      let sqRows : RawNDArray Int :=
        (({ shape := n :: inner, data := data } :
          RawNDArray Int64).flattenRows).squareInt64.sumRowsInt64
      let rowSq : Nat → Int := fun k =>
        ({ shape := inner,
           data := List.take inner.natProd
             (List.drop (k * inner.natProd) data) } :
          RawNDArray Int64).squareInt64.sumIntCells
      have hsqSome :
          sqRows.data[i.val]? = some (rowSq i.val) := by
        dsimp [sqRows, rowSq, RawNDArray.reshape, RawNDArray.squareInt64,
          RawNDArray.flattenRows, RawNDArray.sumRowsInt64, RawNDArray.sumIntCells]
        simp [i.isLt, List.getElem_ofFn, List.natProd]
      have hExec :
          (RawNDArray.rowFloorSqrtIntExec sqRows) =
            RawNDArray.rowFloorSqrtInt sqRows := by
        exact RawNDArray.rowFloorSqrtIntExec_eq_rowFloorSqrtInt sqRows
          (by
            intro m hm
            exact hsqBound m (by simpa [RawNDArray.rowL2SqSumsInt64, sqRows] using hm))
      change (((RawNDArray.addRowsInt (RawNDArray.rowFloorSqrtIntExec sqRows)
              (RawNDArray.boolToIntRows
                (RawNDArray.ltRowsInt
                  (RawNDArray.mulRowsInt (RawNDArray.rowFloorSqrtIntExec sqRows)
                    (RawNDArray.rowFloorSqrtIntExec sqRows)) sqRows))).data[i.val]?).getD 0).toNat =
        if (ScalarPrim.natIsqrt (rowSq i.val).toNat : Int) *
            (ScalarPrim.natIsqrt (rowSq i.val).toNat : Int) < rowSq i.val then
          ScalarPrim.natIsqrt (rowSq i.val).toNat + 1
        else
          ScalarPrim.natIsqrt (rowSq i.val).toNat
      rw [hExec]
      dsimp [RawNDArray.rowFloorSqrtInt, RawNDArray.mulRowsInt,
        RawNDArray.ltRowsInt, RawNDArray.boolToIntRows,
        RawNDArray.addRowsInt, RawNDArray.map]
      simp [List.getElem?_zipWith, List.getElem?_map, hsqSome,
        RawNDArray.ceilBumpInt_eq_if]
      by_cases hlt :
          (ScalarPrim.natIsqrt (rowSq i.val).toNat : Int) *
            (ScalarPrim.natIsqrt (rowSq i.val).toNat : Int) < rowSq i.val
      · simp [hlt]
      · simp [hlt]

theorem RawNDArray.whereRowsLeConstInt64_row_slice
    (rows : RawNDArray Int) (C : Int) (thenX elseX : RawNDArray Int64)
    {n : Nat} {inner : List Nat}
    (hshape : thenX.shape = n :: inner) (hvalid : thenX.Valid)
    (hElse : elseX.data.length = thenX.data.length) (i : Fin n) :
    List.take inner.natProd
        (List.drop (i.val * inner.natProd)
          (RawNDArray.whereRowsLeConstInt64 rows C thenX elseX).data) =
      (if ((RawNDArray.leConstRowsInt rows C).data[i.val]?).getD false then
        List.take inner.natProd
          (List.drop (i.val * inner.natProd) thenX.data)
      else
        List.take inner.natProd
          (List.drop (i.val * inner.natProd) elseX.data)) := by
  cases thenX with
  | mk shape data =>
      simp only at hshape
      subst shape
      simp only [RawNDArray.Valid, List.natProd_cons] at hvalid
      have hElse' : elseX.data.length = n * inner.natProd := by
        rw [hElse, hvalid]
      let outRows : Fin n → RawNDArray Int64 := fun j =>
        if ((RawNDArray.leConstRowsInt rows C).data[j.val]?).getD false = true then
          ⟨inner, List.take inner.natProd
            (List.drop (j.val * inner.natProd) data)⟩
        else
          ⟨inner, List.take inner.natProd
            (List.drop (j.val * inner.natProd) elseX.data)⟩
      have hlen : ∀ j : Fin n, (outRows j).data.length = inner.natProd := by
        intro j
        dsimp [outRows]
        by_cases hcond :
            ((RawNDArray.leConstRowsInt rows C).data[j.val]?).getD false = true
        · rw [if_pos hcond]
          exact take_drop_block_length hvalid j.isLt
        · rw [if_neg hcond]
          exact take_drop_block_length hElse' j.isLt
      dsimp [RawNDArray.whereRowsLeConstInt64, RawNDArray.reshapeBoolRowsLikeInt64,
        RawNDArray.whereBroadcastInt64]
      have hblock :
          List.take inner.natProd
              (List.drop (i.val * inner.natProd)
                ((List.ofFn outRows).flatMap (fun x => x.data))) =
            (outRows i).data := by
        rw [flatten_ofFn_block_extract
          (blockSize := inner.natProd) (rows := outRows)
          (hlen := hlen) (i := i.val) (hi := i.isLt)]
      by_cases hcond :
          ((RawNDArray.leConstRowsInt rows C).data[i.val]?).getD false = true
      · simpa [outRows, hcond] using hblock
      · simpa [outRows, hcond] using hblock

theorem RawNDArray.l1ClipRowsInt64FloorSlack_row_slice
    (C : Nat) (x : RawNDArray Int64)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner) (hvalid : x.Valid)
    (i : Fin n) :
    List.take inner.natProd
        (List.drop (i.val * inner.natProd)
          (RawNDArray.l1ClipRowsInt64FloorSlack C x).data) =
      (RawNDArray.l1ClipInt64FloorSlack C inner.natProd
        ⟨inner, List.take inner.natProd
          (List.drop (i.val * inner.natProd) x.data)⟩).data := by
  let norms := RawNDArray.rowL1NormsInt64 x
  let rowWidth := x.shape.tail.natProd
  let internalC := C - rowWidth
  let numerator := RawNDArray.mulScalarIntInt64 (internalC : Int) x
  let activeRows := RawNDArray.gtConstRowsInt norms (C : Int)
  let active := RawNDArray.reshapeBoolRowsLikeInt64 activeRows numerator
  let scaled := RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64 active numerator norms x
  let row : RawNDArray Int64 :=
    ⟨inner, List.take inner.natProd
      (List.drop (i.val * inner.natProd) x.data)⟩
  let norm := RawNDArray.sumIntCells (RawNDArray.absInt64 row)
  have hTail : x.shape.tail.natProd = inner.natProd := by
    rw [hshape]
    rfl
  have hNumShape : numerator.shape = n :: inner := by
    dsimp [numerator, internalC, rowWidth]
    rw [RawNDArray.mulScalarIntInt64_shape, hshape]
  have hNumValid : numerator.Valid := by
    dsimp [numerator, internalC, rowWidth]
    show (RawNDArray.mulScalarIntInt64 (↑(C - x.shape.tail.natProd)) x).data.length =
      (RawNDArray.mulScalarIntInt64 (↑(C - x.shape.tail.natProd)) x).shape.natProd
    rw [RawNDArray.mulScalarIntInt64_data_length,
      RawNDArray.mulScalarIntInt64_shape]
    exact hvalid
  have hScaled := RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64_row_slice
    active numerator norms x hNumShape hNumValid
    (by rw [RawNDArray.mulScalarIntInt64_data_length]) i
  have hNumRow :
      ({ shape := inner,
         data := List.take inner.natProd
           (List.drop (i.val * inner.natProd) numerator.data) } :
        RawNDArray Int64) =
        RawNDArray.mulScalarIntInt64 (internalC : Int) row := by
    rw [RawNDArray.mk.injEq]
    constructor
    · dsimp [numerator, row, internalC, rowWidth]
      rw [RawNDArray.mulScalarIntInt64_shape]
    · dsimp [numerator, row, internalC, rowWidth]
      simp [RawNDArray.mulScalarIntInt64, List.map_take, List.map_drop]
  have hNormSome :
      norms.data[i.val]? = some norm := by
    cases x with
    | mk shape data =>
        simp only at hshape
        subst shape
        dsimp [norms, norm, row, RawNDArray.rowL1NormsInt64,
          RawNDArray.flattenRows, RawNDArray.reshape,
          RawNDArray.absInt64, RawNDArray.sumRowsInt64,
          RawNDArray.sumIntCells]
        simp [i.isLt, List.getElem_ofFn, List.natProd]
  dsimp [RawNDArray.l1ClipRowsInt64FloorSlack]
  dsimp [norms, rowWidth, internalC, numerator, activeRows, active, scaled]
    at hScaled hNumRow hNormSome
  rw [hScaled]
  unfold RawNDArray.l1ClipInt64FloorSlack
  dsimp [row, norm]
  by_cases hLe : norm ≤ (C : Int)
  · have hActive :
        ((RawNDArray.reshapeBoolRowsLikeInt64
          (RawNDArray.gtConstRowsInt (RawNDArray.rowL1NormsInt64 x) (C : Int))
          (RawNDArray.mulScalarIntInt64 (↑(C - x.shape.tail.natProd)) x)).data[i.val]?).getD false =
          false := by
      dsimp [RawNDArray.reshapeBoolRowsLikeInt64, RawNDArray.reshape,
        RawNDArray.gtConstRowsInt, RawNDArray.map]
      simp [hNormSome]
      omega
    rw [if_pos hLe]
    simp [hActive]
  · have hActive :
        ((RawNDArray.reshapeBoolRowsLikeInt64
          (RawNDArray.gtConstRowsInt (RawNDArray.rowL1NormsInt64 x) (C : Int))
          (RawNDArray.mulScalarIntInt64 (↑(C - x.shape.tail.natProd)) x)).data[i.val]?).getD false =
          true := by
      dsimp [RawNDArray.reshapeBoolRowsLikeInt64, RawNDArray.reshape,
        RawNDArray.gtConstRowsInt, RawNDArray.map]
      simp [hNormSome]
      omega
    rw [if_neg hLe]
    rw [hActive]
    rw [hNumRow]
    rw [hNormSome]
    simp [hTail, row, norm]

theorem RawNDArray.l1ClipRowsInt64FloorSlack_splitAxis0_eq_map
    (C : Nat) (x : RawNDArray Int64)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner) (hvalid : x.Valid) :
    (x.l1ClipRowsInt64FloorSlack C).splitAxis0 =
      x.splitAxis0.map
        (RawNDArray.l1ClipInt64FloorSlack C inner.natProd) := by
  cases x with
  | mk shape data =>
      simp only at hshape
      subst shape
      simp only [RawNDArray.splitAxis0,
        RawNDArray.l1ClipRowsInt64FloorSlack_shape, List.map_ofFn]
      apply List.ext_getElem
      · simp
      · intro i hi₁ hi₂
        rw [List.getElem_ofFn, List.getElem_ofFn]
        let row : RawNDArray Int64 :=
          ⟨inner, List.take inner.natProd
            (List.drop (i * inner.natProd) data)⟩
        have hslice := RawNDArray.l1ClipRowsInt64FloorSlack_row_slice
          C ({ shape := n :: inner, data := data } : RawNDArray Int64)
          (by rfl) hvalid ⟨i, by simpa using hi₁⟩
        rw [RawNDArray.mk.injEq]
        constructor
        · exact (RawNDArray.l1ClipInt64FloorSlack_shape C inner.natProd row).symm
        · simpa [row] using hslice

theorem RawNDArray.l2ClipRowsInt64FloorSlack_row_slice
    (C : Nat) (x : RawNDArray Int64)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner) (hvalid : x.Valid)
    (hsqBound : ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 x).data,
      0 ≤ m ∧ m.toNat ≤ 9223372036854775807)
    (i : Fin n) :
    List.take inner.natProd
        (List.drop (i.val * inner.natProd)
          (RawNDArray.l2ClipRowsInt64FloorSlack C x).data) =
      (RawNDArray.l2ClipInt64FloorSlack C inner.natProd
        ⟨inner, List.take inner.natProd
          (List.drop (i.val * inner.natProd) x.data)⟩).data := by
  let sqSums := RawNDArray.rowL2SqSumsInt64 x
  let roots := RawNDArray.rowFloorSqrtIntExec sqSums
  let rootsSq := RawNDArray.mulRowsInt roots roots
  let needs := RawNDArray.ltRowsInt rootsSq sqSums
  let bumps := RawNDArray.boolToIntRows needs
  let divisors := RawNDArray.addRowsInt roots bumps
  let rowWidth := x.shape.tail.natProd
  let slack := ceilSqrt rowWidth
  let internalC := C - slack
  let numerator := RawNDArray.mulScalarIntInt64 (internalC : Int) x
  let activeRows := RawNDArray.gtConstRowsInt sqSums ((C : Int) * (C : Int))
  let active := RawNDArray.reshapeBoolRowsLikeInt64 activeRows numerator
  let scaled := RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64 active numerator divisors x
  let row : RawNDArray Int64 :=
    ⟨inner, List.take inner.natProd
      (List.drop (i.val * inner.natProd) x.data)⟩
  let sqSum := RawNDArray.sumIntCells (RawNDArray.squareInt64 row)
  let root := ScalarPrim.natIsqrt sqSum.toNat
  let denom := if (root : Int) * (root : Int) < sqSum then root + 1 else root
  have hTail : x.shape.tail.natProd = inner.natProd := by
    rw [hshape]
    rfl
  have hNumShape : numerator.shape = n :: inner := by
    dsimp [numerator, internalC, slack, rowWidth]
    rw [RawNDArray.mulScalarIntInt64_shape, hshape]
  have hNumValid : numerator.Valid := by
    dsimp [numerator, internalC, slack, rowWidth]
    show (RawNDArray.mulScalarIntInt64 (↑(C - ceilSqrt x.shape.tail.natProd)) x).data.length =
      (RawNDArray.mulScalarIntInt64 (↑(C - ceilSqrt x.shape.tail.natProd)) x).shape.natProd
    rw [RawNDArray.mulScalarIntInt64_data_length,
      RawNDArray.mulScalarIntInt64_shape]
    exact hvalid
  have hScaled := RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64_row_slice
    active numerator divisors x hNumShape hNumValid
    (by rw [RawNDArray.mulScalarIntInt64_data_length]) i
  have hDenom := RawNDArray.l2ClipRowsInt64FloorSlack_row_denom_eq
    x hshape hsqBound i
  have hNumRow :
      ({ shape := inner,
         data := List.take inner.natProd
           (List.drop (i.val * inner.natProd) numerator.data) } :
        RawNDArray Int64) =
        RawNDArray.mulScalarIntInt64 (internalC : Int) row := by
    rw [RawNDArray.mk.injEq]
    constructor
    · dsimp [numerator, row, internalC, slack, rowWidth]
      rw [RawNDArray.mulScalarIntInt64_shape]
    · dsimp [numerator, row, internalC, slack, rowWidth]
      simp [RawNDArray.mulScalarIntInt64, List.map_take, List.map_drop]
  have hSqSome :
      sqSums.data[i.val]? = some sqSum := by
    cases x with
    | mk shape data =>
        simp only at hshape
        subst shape
        dsimp [sqSums, sqSum, row, RawNDArray.rowL2SqSumsInt64,
          RawNDArray.flattenRows, RawNDArray.reshape,
          RawNDArray.squareInt64, RawNDArray.sumRowsInt64,
          RawNDArray.sumRowsInt64Model,
          RawNDArray.sumIntCells]
        change (RawNDArray.sumRowsInt64Model
          (({ shape := [n, inner.natProd], data := data } : RawNDArray Int64).squareInt64)).data[i.val]? = _
        simp [RawNDArray.squareInt64, RawNDArray.sumRowsInt64Model,
          RawNDArray.sumIntCellsModel,
          i.isLt, List.getElem_ofFn, List.natProd]
  dsimp [RawNDArray.l2ClipRowsInt64FloorSlack]
  dsimp [sqSums, roots, rootsSq, needs, bumps, divisors, rowWidth, slack,
    internalC, numerator, activeRows, active, scaled] at hScaled hDenom hNumRow hSqSome
  rw [hScaled]
  unfold RawNDArray.l2ClipInt64FloorSlack
  dsimp [row, sqSum, root, denom]
  by_cases hLe : sqSum ≤ (C : Int) * (C : Int)
  · have hActive :
        ((RawNDArray.reshapeBoolRowsLikeInt64
          (RawNDArray.gtConstRowsInt (RawNDArray.rowL2SqSumsInt64 x)
            ((C : Int) * (C : Int)))
          (RawNDArray.mulScalarIntInt64
            (↑(C - ceilSqrt x.shape.tail.natProd)) x)).data[i.val]?).getD false = false := by
      dsimp [RawNDArray.reshapeBoolRowsLikeInt64, RawNDArray.reshape,
        RawNDArray.gtConstRowsInt, RawNDArray.map]
      simp [hSqSome]
      omega
    rw [if_pos hLe]
    simp [hActive]
  · have hActive :
        ((RawNDArray.reshapeBoolRowsLikeInt64
          (RawNDArray.gtConstRowsInt (RawNDArray.rowL2SqSumsInt64 x)
            ((C : Int) * (C : Int)))
          (RawNDArray.mulScalarIntInt64
            (↑(C - ceilSqrt x.shape.tail.natProd)) x)).data[i.val]?).getD false = true := by
      dsimp [RawNDArray.reshapeBoolRowsLikeInt64, RawNDArray.reshape,
        RawNDArray.gtConstRowsInt, RawNDArray.map]
      simp [hSqSome]
      omega
    rw [if_neg hLe]
    rw [hActive]
    rw [hDenom]
    rw [hNumRow]
    simp [hTail, row]

theorem RawNDArray.l2ClipRowsInt64FloorSlack_splitAxis0_eq_map
    (C : Nat) (x : RawNDArray Int64)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner) (hvalid : x.Valid)
    (hsqBound : ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 x).data,
      0 ≤ m ∧ m.toNat ≤ 9223372036854775807) :
    (x.l2ClipRowsInt64FloorSlack C).splitAxis0 =
      x.splitAxis0.map
        (RawNDArray.l2ClipInt64FloorSlack C inner.natProd) := by
  cases x with
  | mk shape data =>
      simp only at hshape
      subst shape
      simp only [RawNDArray.splitAxis0,
        RawNDArray.l2ClipRowsInt64FloorSlack_shape, List.map_ofFn]
      apply List.ext_getElem
      · simp
      · intro i hi₁ hi₂
        rw [List.getElem_ofFn, List.getElem_ofFn]
        let row : RawNDArray Int64 :=
          ⟨inner, List.take inner.natProd
            (List.drop (i * inner.natProd) data)⟩
        have hslice := RawNDArray.l2ClipRowsInt64FloorSlack_row_slice
          C ({ shape := n :: inner, data := data } : RawNDArray Int64)
          (by rfl) hvalid
          (by
            intro m hm
            exact hsqBound m (by simpa using hm))
          ⟨i, by simpa using hi₁⟩
        rw [RawNDArray.mk.injEq]
        constructor
        · exact (RawNDArray.l2ClipInt64FloorSlack_shape C inner.natProd row).symm
        · simpa [row] using hslice

theorem RawNDArray.mulElementwiseRowsInt64_data_length_of_lengths
    (a b : RawNDArray Int64) (ha : a.Valid)
    (hb : b.data.length = a.data.length) :
    (RawNDArray.mulElementwiseRowsInt64 a b).data.length = a.data.length := by
  cases a with
  | mk shape data =>
      cases shape with
      | nil => rfl
      | cons n inner =>
          simp only [RawNDArray.Valid, List.natProd_cons] at ha
          have hb' : b.data.length = n * inner.natProd := by rw [hb, ha]
          let outRows : Fin n → RawNDArray Int64 := fun i =>
            RawNDArray.mulElementwiseInt64
              ⟨inner, data.drop (i.val * inner.natProd) |>.take inner.natProd⟩
              ⟨inner, b.data.drop (i.val * inner.natProd) |>.take inner.natProd⟩
          change ((List.ofFn outRows).flatMap (fun x => x.data)).length = data.length
          rw [flatMap_ofFn_data_length outRows]
          · exact ha.symm
          · intro i
            dsimp [outRows]
            have hrowEq :
                (List.take inner.natProd
                    (List.drop (i.val * inner.natProd) data)).length =
                  (List.take inner.natProd
                    (List.drop (i.val * inner.natProd) b.data)).length := by
              rw [take_drop_block_length ha i.isLt,
                take_drop_block_length hb' i.isLt]
            rw [RawNDArray.mulElementwiseInt64_data_length_of_eq hrowEq]
            exact take_drop_block_length ha i.isLt

theorem RawNDArray.mulElementwiseRowsInt64_row_slice
    (a b : RawNDArray Int64)
    {n : Nat} {inner : List Nat}
    (hshape : a.shape = n :: inner) (ha : a.Valid)
    (hb : b.data.length = a.data.length) (i : Fin n) :
    List.take inner.natProd
        (List.drop (i.val * inner.natProd)
          (RawNDArray.mulElementwiseRowsInt64 a b).data) =
      (RawNDArray.mulElementwiseInt64
        ⟨inner, List.take inner.natProd
          (List.drop (i.val * inner.natProd) a.data)⟩
        ⟨inner, List.take inner.natProd
          (List.drop (i.val * inner.natProd) b.data)⟩).data := by
  cases a with
  | mk shape data =>
      simp only at hshape
      subst shape
      simp only [RawNDArray.Valid, List.natProd_cons] at ha
      have hb' : b.data.length = n * inner.natProd := by rw [hb, ha]
      let outRows : Fin n → RawNDArray Int64 := fun j =>
        RawNDArray.mulElementwiseInt64
          ⟨inner, data.drop (j.val * inner.natProd) |>.take inner.natProd⟩
          ⟨inner, b.data.drop (j.val * inner.natProd) |>.take inner.natProd⟩
      have hlen : ∀ j : Fin n, (outRows j).data.length = inner.natProd := by
        intro j
        dsimp [outRows]
        have hrowEq :
            (List.take inner.natProd
                (List.drop (j.val * inner.natProd) data)).length =
              (List.take inner.natProd
                (List.drop (j.val * inner.natProd) b.data)).length := by
          rw [take_drop_block_length ha j.isLt,
            take_drop_block_length hb' j.isLt]
        rw [RawNDArray.mulElementwiseInt64_data_length_of_eq hrowEq]
        exact take_drop_block_length ha j.isLt
      dsimp [RawNDArray.mulElementwiseRowsInt64]
      change List.take inner.natProd
          (List.drop (i.val * inner.natProd)
            ((List.ofFn outRows).flatMap (fun x => x.data))) =
        (outRows i).data
      exact flatten_ofFn_block_extract
        (blockSize := inner.natProd) (rows := outRows)
        (hlen := hlen) (i := i.val) (hi := i.isLt)

theorem RawNDArray.whereRowsLeConstInt64_valid_of_data_length
    (rows : RawNDArray Int) (C : Int) (thenX elseX : RawNDArray Int64)
    (hThen : thenX.Valid)
    (hElse : elseX.data.length = thenX.data.length) :
    (RawNDArray.whereRowsLeConstInt64 rows C thenX elseX).Valid := by
  cases thenX with
  | mk shape data =>
      cases shape with
      | nil => exact hThen
      | cons n inner =>
          simp only [RawNDArray.Valid, List.natProd_cons] at hThen ⊢
          have hElse' : elseX.data.length = n * inner.natProd := by
            rw [hElse, hThen]
          let outRows : Fin n → RawNDArray Int64 := fun i =>
            if ((rows.leConstRowsInt C).data[i.val]?).getD false then
              (⟨inner, data.drop (i.val * inner.natProd) |>.take inner.natProd⟩ :
                RawNDArray Int64)
            else
              (⟨inner, elseX.data.drop (i.val * inner.natProd) |>.take inner.natProd⟩ :
                RawNDArray Int64)
          dsimp [RawNDArray.whereRowsLeConstInt64, RawNDArray.leConstRowsInt,
            RawNDArray.reshapeBoolRowsLikeInt64, RawNDArray.whereBroadcastInt64]
          change ((List.ofFn outRows).flatMap (fun x => x.data)).length =
            n * inner.natProd
          rw [flatMap_ofFn_data_length outRows]
          intro i
          dsimp [outRows]
          by_cases hcond : ((rows.leConstRowsInt C).data[i.val]?).getD false = true
          · rw [if_pos hcond]
            exact take_drop_block_length hThen i.isLt
          · rw [if_neg hcond]
            exact take_drop_block_length hElse' i.isLt

theorem RawNDArray.l2Clip_shape (C : Nat) (x : RawNDArray Int) :
    (x.l2Clip C).shape = x.shape := by
  unfold l2Clip; split <;> rfl

theorem RawNDArray.l2Clip_data_length (C : Nat) (x : RawNDArray Int) :
    (x.l2Clip C).data.length = x.data.length := by
  unfold l2Clip; split
  · rfl
  · exact List.length_map ..

theorem RawNDArray.l2ClipInt64_shape (C : Nat) (x : RawNDArray Int64) :
    (x.l2ClipInt64 C).shape = x.shape := by
  unfold RawNDArray.l2ClipInt64
  by_cases h : RawNDArray.sumIntCells (RawNDArray.squareInt64 x) ≤ ((C : Int) * (C : Int))
  · rw [if_pos h]
  · rw [if_neg h]
    rfl

theorem RawNDArray.l2ClipInt64_data_length (C : Nat) (x : RawNDArray Int64) :
    (x.l2ClipInt64 C).data.length = x.data.length := by
  unfold RawNDArray.l2ClipInt64
  by_cases h : RawNDArray.sumIntCells (RawNDArray.squareInt64 x) ≤ ((C : Int) * (C : Int))
  · rw [if_pos h]
  · rw [if_neg h]
    rw [RawNDArray.mulElementwiseInt64_data_length_of_eq
          (by rw [RawNDArray.signInt64_data_length,
                  RawNDArray.floorDivScalarIntInt64_data_length,
                  RawNDArray.mulScalarIntInt64_data_length,
                  RawNDArray.absInt64_data_length]),
        RawNDArray.signInt64_data_length]

theorem RawNDArray.scaleRowsToRadiusWithDivisorsInt64_data_length_of_valid
    (C : Nat) (divisors : RawNDArray Int) {x : RawNDArray Int64} (h : x.Valid) :
    (RawNDArray.scaleRowsToRadiusWithDivisorsInt64 C x divisors).data.length =
      x.data.length := by
  unfold RawNDArray.scaleRowsToRadiusWithDivisorsInt64
  let numerator := RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x)
  let quot := RawNDArray.floorDivByRowsInt64 numerator divisors
  have hnumValid : numerator.Valid := by
    dsimp [numerator]
    show (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x)).data.length =
      (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x)).shape.natProd
    rw [RawNDArray.mulScalarIntInt64_data_length,
      RawNDArray.mulScalarIntInt64_shape,
      RawNDArray.absInt64_data_length,
      RawNDArray.absInt64_shape]
    exact h
  have hquotLen : quot.data.length = numerator.data.length := by
    dsimp [quot]
    exact RawNDArray.floorDivByRowsInt64_data_length_of_valid numerator divisors hnumValid
  have hsignValid : (RawNDArray.signInt64 x).Valid := by
    show (RawNDArray.signInt64 x).data.length = (RawNDArray.signInt64 x).shape.natProd
    rw [RawNDArray.signInt64_data_length, RawNDArray.signInt64_shape]
    exact h
  have hquotSignLen : quot.data.length = (RawNDArray.signInt64 x).data.length := by
    rw [hquotLen]
    dsimp [numerator]
    rw [RawNDArray.mulScalarIntInt64_data_length,
      RawNDArray.absInt64_data_length,
      RawNDArray.signInt64_data_length]
  rw [RawNDArray.mulElementwiseRowsInt64_data_length_of_lengths
    (RawNDArray.signInt64 x) quot hsignValid hquotSignLen,
    RawNDArray.signInt64_data_length]

theorem RawNDArray.l1ScaleRowsToRadiusInt64_data_length_of_valid
    (C : Nat) {x : RawNDArray Int64} (h : x.Valid) :
    (x.l1ScaleRowsToRadiusInt64 C).data.length = x.data.length := by
  let norms := RawNDArray.rowL1NormsInt64 x
  change (RawNDArray.scaleRowsToRadiusWithDivisorsInt64 C x norms).data.length =
    x.data.length
  exact RawNDArray.scaleRowsToRadiusWithDivisorsInt64_data_length_of_valid
    C norms h

theorem RawNDArray.l2ScaleRowsToRadiusInt64_data_length_of_valid
    (C : Nat) {x : RawNDArray Int64} (h : x.Valid) :
    (x.l2ScaleRowsToRadiusInt64 C).data.length = x.data.length := by
  let sqSums := RawNDArray.rowL2SqSumsInt64 x
  let roots := RawNDArray.rowFloorSqrtIntExec sqSums
  let rootsSq := RawNDArray.mulRowsInt roots roots
  let needs := RawNDArray.ltRowsInt rootsSq sqSums
  let bumps := RawNDArray.boolToIntRows needs
  let divisors := RawNDArray.addRowsInt roots bumps
  change (RawNDArray.scaleRowsToRadiusWithDivisorsInt64 C x divisors).data.length =
    x.data.length
  exact RawNDArray.scaleRowsToRadiusWithDivisorsInt64_data_length_of_valid
    C divisors h

theorem RawNDArray.l1ScaleRowsToRadiusInt64_valid
    {C : Nat} {x : RawNDArray Int64} (h : x.Valid) :
    (x.l1ScaleRowsToRadiusInt64 C).Valid := by
  show (x.l1ScaleRowsToRadiusInt64 C).data.length =
    (x.l1ScaleRowsToRadiusInt64 C).shape.natProd
  rw [RawNDArray.l1ScaleRowsToRadiusInt64_shape,
    RawNDArray.l1ScaleRowsToRadiusInt64_data_length_of_valid C h]
  exact h

theorem RawNDArray.l2ScaleRowsToRadiusInt64_valid
    {C : Nat} {x : RawNDArray Int64} (h : x.Valid) :
    (x.l2ScaleRowsToRadiusInt64 C).Valid := by
  show (x.l2ScaleRowsToRadiusInt64 C).data.length =
    (x.l2ScaleRowsToRadiusInt64 C).shape.natProd
  rw [RawNDArray.l2ScaleRowsToRadiusInt64_shape,
    RawNDArray.l2ScaleRowsToRadiusInt64_data_length_of_valid C h]
  exact h

theorem RawNDArray.l2ClipRowsInt64_valid {C : Nat} {x : RawNDArray Int64}
    (h : x.Valid) :
    (x.l2ClipRowsInt64 C).Valid :=
  by
  unfold RawNDArray.l2ClipRowsInt64
  let sqSums := RawNDArray.rowL2SqSumsInt64 x
  let roots := RawNDArray.rowFloorSqrtIntExec sqSums
  let rootsSq := RawNDArray.mulRowsInt roots roots
  let needs := RawNDArray.ltRowsInt rootsSq sqSums
  let bumps := RawNDArray.boolToIntRows needs
  let divisors := RawNDArray.addRowsInt roots bumps
  let numerator := RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x)
  let quot := RawNDArray.floorDivByRowsInt64 numerator divisors
  let scaled := RawNDArray.mulElementwiseRowsInt64 (RawNDArray.signInt64 x) quot
  apply RawNDArray.whereRowsLeConstInt64_valid_of_data_length sqSums
    ((C : Int) * (C : Int)) x scaled h
  have hnumValid : numerator.Valid := by
    dsimp [numerator]
    show (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x)).data.length =
      (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x)).shape.natProd
    rw [RawNDArray.mulScalarIntInt64_data_length,
      RawNDArray.mulScalarIntInt64_shape,
      RawNDArray.absInt64_data_length,
      RawNDArray.absInt64_shape]
    exact h
  have hquotLen : quot.data.length = numerator.data.length := by
    dsimp [quot]
    exact RawNDArray.floorDivByRowsInt64_data_length_of_valid numerator divisors hnumValid
  have hsignValid : (RawNDArray.signInt64 x).Valid := by
    show (RawNDArray.signInt64 x).data.length = (RawNDArray.signInt64 x).shape.natProd
    rw [RawNDArray.signInt64_data_length, RawNDArray.signInt64_shape]
    exact h
  have hquotSignLen : quot.data.length = (RawNDArray.signInt64 x).data.length := by
    rw [hquotLen]
    dsimp [numerator]
    rw [RawNDArray.mulScalarIntInt64_data_length,
      RawNDArray.absInt64_data_length,
      RawNDArray.signInt64_data_length]
  dsimp [scaled]
  rw [RawNDArray.mulElementwiseRowsInt64_data_length_of_lengths
    (RawNDArray.signInt64 x) quot hsignValid hquotSignLen,
    RawNDArray.signInt64_data_length]

theorem RawNDArray.l1ClipRowsInt64FloorSlack_valid {C : Nat} {x : RawNDArray Int64}
    (h : x.Valid) :
    (x.l1ClipRowsInt64FloorSlack C).Valid := by
  unfold RawNDArray.l1ClipRowsInt64FloorSlack
  let norms := RawNDArray.rowL1NormsInt64 x
  let rowWidth := x.shape.tail.natProd
  let internalC := C - rowWidth
  let numerator := RawNDArray.mulScalarIntInt64 (internalC : Int) x
  let activeRows := RawNDArray.gtConstRowsInt norms (C : Int)
  let active := RawNDArray.reshapeBoolRowsLikeInt64 activeRows numerator
  have hnumValid : numerator.Valid := by
    dsimp [numerator]
    show (RawNDArray.mulScalarIntInt64 (↑internalC) x).data.length =
      (RawNDArray.mulScalarIntInt64 (↑internalC) x).shape.natProd
    rw [RawNDArray.mulScalarIntInt64_data_length,
      RawNDArray.mulScalarIntInt64_shape]
    exact h
  show (RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64
      active numerator norms x).data.length =
    (RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64
      active numerator norms x).shape.natProd
  rw [RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64_data_length_of_valid
    active numerator norms x hnumValid
    (by rw [RawNDArray.mulScalarIntInt64_data_length])]
  rw [RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64_shape
    active numerator norms x
    (by rw [RawNDArray.mulScalarIntInt64_shape])]
  exact hnumValid

theorem RawNDArray.l2ClipRowsInt64FloorSlack_valid {C : Nat} {x : RawNDArray Int64}
    (h : x.Valid) :
    (x.l2ClipRowsInt64FloorSlack C).Valid := by
  unfold RawNDArray.l2ClipRowsInt64FloorSlack
  let sqSums := RawNDArray.rowL2SqSumsInt64 x
  let roots := RawNDArray.rowFloorSqrtIntExec sqSums
  let rootsSq := RawNDArray.mulRowsInt roots roots
  let needs := RawNDArray.ltRowsInt rootsSq sqSums
  let bumps := RawNDArray.boolToIntRows needs
  let divisors := RawNDArray.addRowsInt roots bumps
  let rowWidth := x.shape.tail.natProd
  let slack := ceilSqrt rowWidth
  let internalC := C - slack
  let numerator := RawNDArray.mulScalarIntInt64 (internalC : Int) x
  let activeRows := RawNDArray.gtConstRowsInt sqSums ((C : Int) * (C : Int))
  let active := RawNDArray.reshapeBoolRowsLikeInt64 activeRows numerator
  have hnumValid : numerator.Valid := by
    dsimp [numerator]
    show (RawNDArray.mulScalarIntInt64 (↑internalC) x).data.length =
      (RawNDArray.mulScalarIntInt64 (↑internalC) x).shape.natProd
    rw [RawNDArray.mulScalarIntInt64_data_length,
      RawNDArray.mulScalarIntInt64_shape]
    exact h
  show (RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64
      active numerator divisors x).data.length =
    (RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64
      active numerator divisors x).shape.natProd
  rw [RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64_data_length_of_valid
    active numerator divisors x hnumValid
    (by rw [RawNDArray.mulScalarIntInt64_data_length])]
  rw [RawNDArray.floorDivByRowsPositiveFloorWhereElseInt64_shape
    active numerator divisors x
    (by rw [RawNDArray.mulScalarIntInt64_shape])]
  exact hnumValid

theorem RawNDArray.l2NormalizeRowsInt64_shape (C : Nat) (x : RawNDArray Int64) :
    (x.l2NormalizeRowsInt64 C).shape = x.shape := by
  rw [RawNDArray.l2NormalizeRowsInt64, RawNDArray.l2ClipRowsInt64FloorSlack_shape,
    RawNDArray.l2ScaleRowsToRadiusInt64_shape]

theorem RawNDArray.l2NormalizeRowsInt64_valid {C : Nat} {x : RawNDArray Int64}
    (h : x.Valid) :
    (x.l2NormalizeRowsInt64 C).Valid := by
  rw [RawNDArray.l2NormalizeRowsInt64]
  exact RawNDArray.l2ClipRowsInt64FloorSlack_valid
    (RawNDArray.l2ScaleRowsToRadiusInt64_valid h)

theorem RawNDArray.l2ClipInt64_valid {C : Nat} {x : RawNDArray Int64}
    (h : x.Valid) : (x.l2ClipInt64 C).Valid := by
  show (x.l2ClipInt64 C).data.length = (x.l2ClipInt64 C).shape.natProd
  rw [l2ClipInt64_shape, l2ClipInt64_data_length]; exact h

private theorem le_of_sq_le_sq {a n : Nat} (h : a * a ≤ n * n) : a ≤ n := by
  by_contra hlt
  push Not at hlt
  exact absurd h (Nat.not_le.mpr (Nat.mul_self_lt_mul_self hlt))

theorem RawNDArray.l2Clip_cells_in_int64_range {C : Nat} (x : RawNDArray Int64)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    ∀ z ∈ (x.intView.l2Clip C).data,
      Int64.minValue.toInt ≤ z ∧ z ≤ Int64.maxValue.toInt := by
  intro z hz
  unfold l2Clip at hz
  split_ifs at hz with h
  · -- unscaled: cells are intView's cells = Int64.toInt of original
    have : z ∈ x.intView.data := hz
    obtain ⟨v, _, hv⟩ := List.mem_map.mp this
    subst hv; exact int64_range_of_int64_toInt v
  · -- scaled branch: cells have natAbs ≤ C
    obtain ⟨v, hv_mem, hv_eq⟩ := List.mem_map.mp hz
    subst hv_eq
    obtain ⟨w, hw_mem, hw⟩ := List.mem_map.mp hv_mem
    subst hw
    push Not at h
    have hNSq : 0 < x.intView.l2NormSq := Nat.lt_of_le_of_lt (Nat.zero_le _) h
    have hn : 0 < ceilSqrt x.intView.l2NormSq := ceilSqrt_pos hNSq
    have hbound : (Int.tdiv (w.toInt * (C : Int))
        ((ceilSqrt x.intView.l2NormSq : Nat) : Int)).natAbs ≤ C := by
      rw [Int.natAbs_tdiv]
      rw [Int.natAbs_mul, Int.natAbs_natCast, Int.natAbs_natCast]
      -- single cell magnitude ≤ ceilSqrt(normSq): square both sides
      have hsq_mem : w.toInt.natAbs * w.toInt.natAbs
          ≤ x.intView.l2NormSq := by
        rw [l2NormSq_eq_sum]
        apply nat_single_le_sum
        refine List.mem_map.mpr ⟨w.toInt, ?_, rfl⟩
        exact List.mem_map.mpr ⟨w, hw_mem, rfl⟩
      have hsingle : w.toInt.natAbs ≤ ceilSqrt x.intView.l2NormSq :=
        le_of_sq_le_sq (Nat.le_trans hsq_mem (ceilSqrt_spec _))
      calc (w.toInt.natAbs * C) / ceilSqrt x.intView.l2NormSq
          ≤ (ceilSqrt x.intView.l2NormSq * C) / ceilSqrt x.intView.l2NormSq :=
            Nat.div_le_div_right (Nat.mul_le_mul_right C hsingle)
        _ = C := Nat.mul_div_cancel_left _ hn
    exact int64_range_of_natAbs_le (Nat.le_trans hbound hC)

/-- **Full L2 intView-level equivalence**: under the standard overflow
    guards, `(l2ClipInt64Native C x).intView = x.intView.l2Clip C`.

    Mirror of L1 6428c51. Combines the then-branch
    (sqSum ≤ C²) with the else-branch list-level lift (5ccbda1) via
    case analysis on the L2 condition. -/
theorem RawNDArray.l2ClipInt64Native_intView_eq
    (x : RawNDArray Int64) (C : Nat)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hSqStrict : ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    (x.l2ClipInt64Native C).intView = x.intView.l2Clip C := by
  -- Lemma 1 L2 to convert native's sqSum to (intView.l2NormSq : Int)
  have hSqSum : RawNDArray.sumIntCells (RawNDArray.squareInt64 x)
              = (x.intView.l2NormSq : Int) :=
    RawNDArray.sumIntCells_squareInt64_eq_intView_l2NormSq x hSqStrict
  by_cases hLe : x.intView.l2NormSq ≤ C * C
  · -- Then-branch: both reduce to x.intView
    have hLeInt : (x.intView.l2NormSq : Int) ≤ ((C : Int) * (C : Int)) := by
      have : x.intView.l2NormSq ≤ C * C := hLe
      exact_mod_cast this
    have hNativeThen : x.l2ClipInt64Native C = x := by
      show (let absX := RawNDArray.absInt64 x
            let sqSum := RawNDArray.sumIntCells (RawNDArray.squareInt64 x)
            if sqSum ≤ ((C : Int) * (C : Int)) then x else _) = x
      simp only [hSqSum]
      rw [if_pos hLeInt]
    rw [hNativeThen]
    -- Math view in then-branch: l2Clip = intView
    unfold RawNDArray.l2Clip
    rw [if_pos hLe]
  · -- Else-branch: combine list-level + structural shape
    have hGt : C * C < x.intView.l2NormSq := Nat.not_le.mp hLe
    have hCeilPos : 0 < ceilSqrt x.intView.l2NormSq := by
      apply ceilSqrt_pos
      exact Nat.lt_of_le_of_lt (Nat.zero_le _) hGt
    have hNativeElse : x.l2ClipInt64Native C =
        RawNDArray.mulElementwiseInt64
          (RawNDArray.signInt64 x)
          (RawNDArray.floorDivScalarIntInt64
            (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x))
            (((let sqSumNat :=
                  (RawNDArray.sumIntCells (RawNDArray.squareInt64 x)).toNat
               let nFloor := ScalarPrim.natIsqrt sqSumNat
               if nFloor * nFloor < sqSumNat then nFloor + 1 else nFloor) : Nat) :
                Int)) := by
      show (let absX := RawNDArray.absInt64 x
            let sqSum := RawNDArray.sumIntCells (RawNDArray.squareInt64 x)
            if sqSum ≤ ((C : Int) * (C : Int)) then x else _) = _
      have hIntGt : ¬ (x.intView.l2NormSq : Int) ≤ ((C : Int) * (C : Int)) := by
        intro hLeFromInt
        have : x.intView.l2NormSq ≤ C * C := by exact_mod_cast hLeFromInt
        exact absurd this hLe
      simp only [hSqSum]
      rw [if_neg hIntGt]
    rw [hNativeElse]
    have hMathElse : x.intView.l2Clip C =
        ⟨x.intView.shape,
         x.intView.data.map (fun v => Int.tdiv (v * (C : Int))
                                                (ceilSqrt x.intView.l2NormSq : Int))⟩ := by
      unfold RawNDArray.l2Clip
      rw [if_neg hLe]
    rw [hMathElse]
    -- Build shape and data equalities, then construct the record equality
    have hData : (RawNDArray.mulElementwiseInt64
        (RawNDArray.signInt64 x)
        (RawNDArray.floorDivScalarIntInt64
          (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x))
          (((let sqSumNat :=
                (RawNDArray.sumIntCells (RawNDArray.squareInt64 x)).toNat
             let nFloor := ScalarPrim.natIsqrt sqSumNat
             if nFloor * nFloor < sqSumNat then nFloor + 1 else nFloor) : Nat) :
              Int))).intView.data
        = x.intView.data.map (fun v => Int.tdiv (v * (C : Int))
                                                  (ceilSqrt x.intView.l2NormSq : Int)) := by
      rw [RawNDArray.l2ClipInt64Native_else_intView_data_eq x C
            hStrict hBC hSqStrict hC hCeilPos]
      show x.data.map (fun v => Int.tdiv (v.toInt * (C : Int))
                                          (ceilSqrt x.intView.l2NormSq : Int))
         = (x.data.map Int64.toInt).map (fun v => Int.tdiv (v * (C : Int))
                                                            (ceilSqrt x.intView.l2NormSq : Int))
      rw [List.map_map]
      rfl
    -- shape: intView preserves shape, native form preserves shape
    have hShape : (RawNDArray.mulElementwiseInt64
        (RawNDArray.signInt64 x)
        (RawNDArray.floorDivScalarIntInt64
          (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x))
          (((let sqSumNat :=
                (RawNDArray.sumIntCells (RawNDArray.squareInt64 x)).toNat
             let nFloor := ScalarPrim.natIsqrt sqSumNat
             if nFloor * nFloor < sqSumNat then nFloor + 1 else nFloor) : Nat) :
              Int))).intView.shape = x.intView.shape := rfl
    -- Reconstruct via shape + data via RawNDArray.mk extensionality
    refine RawNDArray.mk.injEq _ _ _ _ |>.mpr ⟨?_, ?_⟩
    · exact hShape
    · exact hData

/-- **L2 equivalence theorem** `l2ClipInt64 C x = l2ClipInt64Native C x`
    holds unconditionally after Target 2 step 3 boundary retirement:
    both defs share the same composition body, so the equality is
    definitional. -/
theorem RawNDArray.l2ClipInt64_eq_l2ClipInt64Native
    (x : RawNDArray Int64) (C : Nat) :
    x.l2ClipInt64 C = x.l2ClipInt64Native C := rfl

/-- Bridge correctness for L2: under the per-cell strict guards and
    the standard range guard, the compositional `l2ClipInt64` equals
    the math view `l2Clip`. Delegates to the Native-flavored
    equivalence; the two defs share the same body after Target 2 step
    3 boundary retirement. -/
theorem RawNDArray.l2ClipInt64_intView_eq (C : Nat) (x : RawNDArray Int64)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hSqStrict : ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    (x.l2ClipInt64 C).intView = x.intView.l2Clip C :=
  RawNDArray.l2ClipInt64Native_intView_eq x C hStrict hBC hSqStrict hC

/-- Output squared L2 norm bound, under the standard overflow guards. -/
theorem RawNDArray.checkL2SqLe_l2ClipInt64 (C : Nat) (x : RawNDArray Int64)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hSqStrict : ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkL2SqLe C (x.l2ClipInt64 C) := by
  show ((x.l2ClipInt64 C).map Int64.toInt).l2NormSq ≤ C * C
  show (x.l2ClipInt64 C).intView.l2NormSq ≤ C * C
  rw [l2ClipInt64_intView_eq C x hStrict hBC hSqStrict hC]
  exact l2NormSq_l2Clip_le C x.intView

theorem RawNDArray.checkL2SqLe_l2ClipInt64FloorSlack
    (C rowWidth : Nat) (x : RawNDArray Int64)
    (hWidth : x.data.length = rowWidth)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hSqStrict : ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkL2SqLe C (x.l2ClipInt64FloorSlack C rowWidth) := by
  show (x.l2ClipInt64FloorSlack C rowWidth).intView.l2NormSq ≤ C * C
  unfold RawNDArray.l2ClipInt64FloorSlack
  let sqSum := RawNDArray.sumIntCells (RawNDArray.squareInt64 x)
  have hSqSum : sqSum = (x.intView.l2NormSq : Int) := by
    dsimp [sqSum]
    exact RawNDArray.sumIntCells_squareInt64_eq_intView_l2NormSq x hSqStrict
  by_cases hLe : sqSum ≤ (C : Int) * (C : Int)
  · rw [if_pos hLe]
    have hCast : (x.intView.l2NormSq : Int) ≤ ((C * C : Nat) : Int) := by
      calc
        (x.intView.l2NormSq : Int) = sqSum := hSqSum.symm
        _ ≤ (C : Int) * (C : Int) := hLe
        _ = ((C * C : Nat) : Int) := by
          push_cast
          ring
    exact Int.ofNat_le.mp hCast
  · rw [if_neg hLe]
    let sqSumNat := sqSum.toNat
    let root := ScalarPrim.natIsqrt sqSumNat
    let denom :=
      if (root : Int) * (root : Int) < sqSum then root + 1 else root
    let slack := ceilSqrt rowWidth
    let R := C - slack
    let xs := x.data.map Int64.toInt
    change
      ((RawNDArray.floorDivScalarPositiveFloorInt64
          (RawNDArray.mulScalarIntInt64 (R : Int) x) denom).intView).l2NormSq ≤ C * C
    have hSqSumNat : sqSumNat = x.intView.l2NormSq := by
      dsimp [sqSumNat]
      rw [hSqSum]
      exact Int.toNat_natCast _
    have hdenSq : denom = ceilSqrt sqSumNat := by
      dsimp [denom, root]
      rw [hSqSum]
      have hNat := RawNDArray.natIsqrt_ceiling_eq_ceilSqrt sqSumNat
      by_cases hlt : ScalarPrim.natIsqrt sqSumNat *
          ScalarPrim.natIsqrt sqSumNat < sqSumNat
      · have hltInt :
            ((ScalarPrim.natIsqrt sqSumNat : Int) *
                (ScalarPrim.natIsqrt sqSumNat : Int) <
              (x.intView.l2NormSq : Int)) := by
          have hlt' : ScalarPrim.natIsqrt sqSumNat *
              ScalarPrim.natIsqrt sqSumNat < x.intView.l2NormSq := by
            simpa [hSqSumNat] using hlt
          exact_mod_cast hlt'
        rw [if_pos hltInt]
        simpa [hlt] using hNat
      · have hnotInt :
            ¬ ((ScalarPrim.natIsqrt sqSumNat : Int) *
                (ScalarPrim.natIsqrt sqSumNat : Int) <
              (x.intView.l2NormSq : Int)) := by
          intro h
          have hnat : ScalarPrim.natIsqrt sqSumNat *
              ScalarPrim.natIsqrt sqSumNat < x.intView.l2NormSq := by
            exact_mod_cast h
          exact hlt (by simpa [hSqSumNat] using hnat)
        rw [if_neg hnotInt]
        simpa [hlt] using hNat
    have hdenEq : denom = ceilSqrt x.intView.l2NormSq := by
      rw [hdenSq, hSqSumNat]
    have hNormGt : C * C < x.intView.l2NormSq := by
      push Not at hLe
      have hCast : ((C * C : Nat) : Int) < (x.intView.l2NormSq : Int) := by
        calc
          ((C * C : Nat) : Int) = (C : Int) * (C : Int) := by
            push_cast
            ring
          _ < sqSum := hLe
          _ = (x.intView.l2NormSq : Int) := hSqSum
      exact Int.ofNat_lt.mp hCast
    have hdenPos : 0 < denom := by
      rw [hdenEq]
      exact ceilSqrt_pos (Nat.lt_of_le_of_lt (Nat.zero_le _) hNormGt)
    have hRleC : R ≤ C := by
      dsimp [R]
      exact Nat.sub_le _ _
    have htrunc :
        listIntL2Sq (xs.map (fun v => Int.tdiv (v * (R : Int)) (denom : Int))) ≤
          R * R := by
      have hclip := RawNDArray.l2NormSq_l2Clip_le R x.intView
      have hnotR : ¬ x.intView.l2NormSq ≤ R * R := by
        intro hRnorm
        have hRRCC : R * R ≤ C * C := Nat.mul_le_mul hRleC hRleC
        exact Nat.not_lt_of_ge (Nat.le_trans hRnorm hRRCC) hNormGt
      unfold RawNDArray.l2Clip at hclip
      rw [if_neg hnotR] at hclip
      rw [RawNDArray.l2NormSq_eq_sum] at hclip
      simpa [xs, listIntL2Sq, RawNDArray.intView, RawNDArray.map, hdenEq,
        List.map_map]
        using hclip
    have hfloor :
        listIntL2Sq (xs.map (fun v => (v * (R : Int)) / (denom : Int))) ≤
          C * C := by
      by_cases hSlack : slack ≤ C
      · have hRS : R + ceilSqrt xs.length ≤ C := by
          dsimp [R, slack, xs]
          rw [List.length_map, hWidth]
          exact (Nat.sub_add_cancel hSlack).le
        exact listIntL2Sq_floor_div_le_radius
          (xs := xs) (R := R) (C := C) (denom := denom) hdenPos htrunc hRS
      · have hCslack : C ≤ slack := Nat.le_of_not_ge hSlack
        have hR0 : R = 0 := by
          dsimp [R]
          exact Nat.sub_eq_zero_of_le hCslack
        have hzero :
            xs.map (fun v => (v * (R : Int)) / (denom : Int)) =
              xs.map (fun _ => (0 : Int)) := by
          apply List.map_congr_left
          intro v _
          rw [hR0]
          simp
        rw [hzero]
        simp [listIntL2Sq]
    have hData :=
      RawNDArray.floorDivScalarPositiveFloorInt64_mulScalar_intView_data_eq
        (x := x) (R := R) (C := C) (denom := denom) hRleC hBC
        (by simpa [xs] using hfloor) hC
    rw [RawNDArray.l2NormSq_eq_sum]
    rw [hData]
    simpa [xs, listIntL2Sq]
      using hfloor

theorem RawNDArray.checkLinfLe_l2ClipInt64FloorSlack
    (C rowWidth : Nat) (x : RawNDArray Int64)
    (hWidth : x.data.length = rowWidth)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hSqStrict : ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkLinfLe C (x.l2ClipInt64FloorSlack C rowWidth) := by
  intro c hc
  exact RawNDArray.cell_natAbs_le_of_l2NormSq_le_sq
    (x.l2ClipInt64FloorSlack C rowWidth) C
    (RawNDArray.checkL2SqLe_l2ClipInt64FloorSlack
      C rowWidth x hWidth hBC hSqStrict hC)
    c hc

theorem RawNDArray.checkL2SqLe_l2ClipRowsInt64FloorSlack
    (C : Nat) {x : RawNDArray Int64} {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner)
    (hvalid : x.Valid)
    (hsqBound : ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 x).data,
      0 ≤ m ∧ m.toNat ≤ 9223372036854775807)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hSqStrict : ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs)
    {row : RawNDArray Int64}
    (hrow : row ∈ (x.l2ClipRowsInt64FloorSlack C).splitAxis0) :
    RawNDArray.checkL2SqLe C row := by
  rw [RawNDArray.l2ClipRowsInt64FloorSlack_splitAxis0_eq_map
    C x hshape hvalid hsqBound] at hrow
  obtain ⟨rowIn, hrowIn, hrowEq⟩ := List.mem_map.mp hrow
  subst hrowEq
  have hWidth : rowIn.data.length = inner.natProd :=
    RawNDArray.splitAxis0_row_data_length hshape hvalid rowIn hrowIn
  have hBCRow : ∀ v ∈ rowIn.data, v.toInt.natAbs * C < 2 ^ 63 := by
    intro v hv
    exact hBC v (by
      cases x with
      | mk shape data =>
          simp only [RawNDArray.splitAxis0] at hrowIn
          cases shape with
          | nil => cases hrowIn
          | cons n' inner' =>
              obtain ⟨i, hi⟩ := List.mem_ofFn.mp hrowIn
              subst hi
              exact List.mem_of_mem_drop (List.mem_of_mem_take hv))
  have hSqStrictRow :
      ∀ v ∈ rowIn.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63 := by
    intro v hv
    exact hSqStrict v (by
      cases x with
      | mk shape data =>
          simp only [RawNDArray.splitAxis0] at hrowIn
          cases shape with
          | nil => cases hrowIn
          | cons n' inner' =>
              obtain ⟨i, hi⟩ := List.mem_ofFn.mp hrowIn
              subst hi
              exact List.mem_of_mem_drop (List.mem_of_mem_take hv))
  exact RawNDArray.checkL2SqLe_l2ClipInt64FloorSlack
    C inner.natProd rowIn hWidth hBCRow hSqStrictRow hC

/-- Every output cell of the math L2 clip has magnitude ≤ C: the
    unscaled branch via `|z|² ≤ ‖·‖₂² ≤ C²`, the scaled branch via
    the ceiling-sqrt scaling calculation. -/
theorem RawNDArray.l2Clip_cells_natAbs_le (C : Nat) (x : RawNDArray Int) :
    ∀ z ∈ (x.l2Clip C).data, z.natAbs ≤ C := by
  intro z hz
  unfold l2Clip at hz
  split_ifs at hz with h
  · refine le_of_sq_le_sq (Nat.le_trans ?_ h)
    rw [l2NormSq_eq_sum]
    exact nat_single_le_sum _ _ (List.mem_map.mpr ⟨z, hz, rfl⟩)
  · obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hz
    push Not at h
    have hNSq : 0 < x.l2NormSq := Nat.lt_of_le_of_lt (Nat.zero_le _) h
    have hn : 0 < ceilSqrt x.l2NormSq := ceilSqrt_pos hNSq
    rw [Int.natAbs_tdiv, Int.natAbs_mul, Int.natAbs_natCast, Int.natAbs_natCast]
    have hsingle : v.natAbs ≤ ceilSqrt x.l2NormSq := by
      refine le_of_sq_le_sq (Nat.le_trans ?_ (ceilSqrt_spec _))
      rw [l2NormSq_eq_sum]
      exact nat_single_le_sum _ _ (List.mem_map.mpr ⟨v, hv, rfl⟩)
    calc v.natAbs * C / ceilSqrt x.l2NormSq
        ≤ ceilSqrt x.l2NormSq * C / ceilSqrt x.l2NormSq :=
          Nat.div_le_div_right (Nat.mul_le_mul_right C hsingle)
      _ = C := Nat.mul_div_cancel_left _ hn

theorem RawNDArray.checkLinfLe_l2ClipInt64 (C : Nat) (x : RawNDArray Int64)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hSqStrict : ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkLinfLe C (x.l2ClipInt64 C) := by
  intro c hc
  have hmem : c.toInt ∈ (x.l2ClipInt64 C).intView.data :=
    List.mem_map.mpr ⟨c, hc, rfl⟩
  rw [l2ClipInt64_intView_eq C x hStrict hBC hSqStrict hC] at hmem
  exact l2Clip_cells_natAbs_le C x.intView c.toInt hmem

theorem RawNDArray.strict_of_checkLinfLe {C : Nat} {x : RawNDArray Int64}
    (h : RawNDArray.checkLinfLe C x)
    (hC : C < 2 ^ 63) :
    ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63 := by
  intro v hv
  exact Nat.lt_of_le_of_lt (h v hv) hC

theorem RawNDArray.mul_bound_of_checkLinfLe {C : Nat} {x : RawNDArray Int64}
    (h : RawNDArray.checkLinfLe C x)
    (hCC : C * C < 2 ^ 63) :
    ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63 := by
  intro v hv
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right C (h v hv)) hCC

theorem RawNDArray.square_bound_of_checkLinfLe {C : Nat} {x : RawNDArray Int64}
    (h : RawNDArray.checkLinfLe C x)
    (hCC : C * C < 2 ^ 63) :
    ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63 := by
  intro v hv
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul (h v hv) (h v hv)) hCC

/-- Proof-only scalar row scaler whose denominator is supplied by the
    surrounding row-vector pipeline. This matches the vectorized runtime
    structure more directly than recomputing the row denominator inside
    the scalar helper. -/
def RawNDArray.scaleToRadiusWithDenomInt64
    (C : Nat) (denom : Int) (x : RawNDArray Int64) : RawNDArray Int64 :=
  RawNDArray.mulElementwiseInt64 (RawNDArray.signInt64 x)
    (RawNDArray.floorDivScalarIntInt64
      (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x)) denom)

theorem RawNDArray.scaleToRadiusWithDenomInt64_shape
    (C : Nat) (denom : Int) (x : RawNDArray Int64) :
    (x.scaleToRadiusWithDenomInt64 C denom).shape = x.shape := by
  unfold RawNDArray.scaleToRadiusWithDenomInt64
  rw [RawNDArray.mulElementwiseInt64_shape, RawNDArray.signInt64_shape]

theorem RawNDArray.scaleToRadiusWithDenomInt64_data_length
    (C : Nat) (denom : Int) (x : RawNDArray Int64) :
    (x.scaleToRadiusWithDenomInt64 C denom).data.length = x.data.length := by
  unfold RawNDArray.scaleToRadiusWithDenomInt64
  rw [RawNDArray.mulElementwiseInt64_data_length_of_eq]
  · rw [RawNDArray.signInt64_data_length]
  · rw [RawNDArray.signInt64_data_length,
      RawNDArray.floorDivScalarIntInt64_data_length,
      RawNDArray.mulScalarIntInt64_data_length,
      RawNDArray.absInt64_data_length]

theorem RawNDArray.scaleRowsToRadiusWithDivisorsInt64_row_slice
    (C : Nat) (x : RawNDArray Int64) (divisors : RawNDArray Int)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner) (hvalid : x.Valid) (i : Fin n) :
    let denom := (((RawNDArray.maxConstRowsInt divisors 1).data[i.val]?).getD 1)
    List.take inner.natProd
        (List.drop (i.val * inner.natProd)
          (RawNDArray.scaleRowsToRadiusWithDivisorsInt64 C x divisors).data) =
      (RawNDArray.scaleToRadiusWithDenomInt64 C denom
        ⟨inner, List.take inner.natProd
          (List.drop (i.val * inner.natProd) x.data)⟩).data := by
  dsimp
  let numerator := RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x)
  let quot := RawNDArray.floorDivByRowsInt64 numerator divisors
  have hSignShape : (RawNDArray.signInt64 x).shape = n :: inner := by
    rw [RawNDArray.signInt64_shape, hshape]
  have hSignValid : (RawNDArray.signInt64 x).Valid := by
    show (RawNDArray.signInt64 x).data.length =
      (RawNDArray.signInt64 x).shape.natProd
    rw [RawNDArray.signInt64_data_length, RawNDArray.signInt64_shape]
    exact hvalid
  have hNumShape : numerator.shape = n :: inner := by
    dsimp [numerator]
    rw [RawNDArray.mulScalarIntInt64_shape, RawNDArray.absInt64_shape, hshape]
  have hNumValid : numerator.Valid := by
    dsimp [numerator]
    show (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x)).data.length =
      (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x)).shape.natProd
    rw [RawNDArray.mulScalarIntInt64_data_length,
      RawNDArray.mulScalarIntInt64_shape,
      RawNDArray.absInt64_data_length,
      RawNDArray.absInt64_shape]
    exact hvalid
  have hQuotLen : quot.data.length = (RawNDArray.signInt64 x).data.length := by
    dsimp [quot]
    rw [RawNDArray.floorDivByRowsInt64_data_length_of_valid numerator divisors hNumValid]
    dsimp [numerator]
    rw [RawNDArray.mulScalarIntInt64_data_length,
      RawNDArray.absInt64_data_length,
      RawNDArray.signInt64_data_length]
  have hMulSlice := RawNDArray.mulElementwiseRowsInt64_row_slice
    (RawNDArray.signInt64 x) quot hSignShape hSignValid hQuotLen i
  have hQuotSlice := RawNDArray.floorDivByRowsInt64_row_slice
    numerator divisors hNumShape hNumValid i
  have hSignRow :
      ({ shape := inner,
         data := List.take inner.natProd
           (List.drop (i.val * inner.natProd) (RawNDArray.signInt64 x).data) } :
        RawNDArray Int64) =
        RawNDArray.signInt64
          ⟨inner, List.take inner.natProd
            (List.drop (i.val * inner.natProd) x.data)⟩ := by
    rw [RawNDArray.mk.injEq]
    constructor
    · rfl
    · simp [RawNDArray.signInt64, List.map_take, List.map_drop]
  have hNumRow :
      ({ shape := inner,
         data := List.take inner.natProd
           (List.drop (i.val * inner.natProd) numerator.data) } :
        RawNDArray Int64) =
        RawNDArray.mulScalarIntInt64 (C : Int)
          (RawNDArray.absInt64
            ⟨inner, List.take inner.natProd
              (List.drop (i.val * inner.natProd) x.data)⟩) := by
    rw [RawNDArray.mk.injEq]
    constructor
    · rfl
    · dsimp [numerator]
      simp [RawNDArray.mulScalarIntInt64, RawNDArray.absInt64,
        List.map_take, List.map_drop]
  have hFloorRow :
      let row : RawNDArray Int64 :=
        ⟨inner, List.take inner.natProd
          (List.drop (i.val * inner.natProd) x.data)⟩
      let denom :=
        (((RawNDArray.maxConstRowsInt divisors 1).data[i.val]?).getD 1)
      ({ shape := inner,
         data :=
          (RawNDArray.floorDivScalarIntInt64
            (RawNDArray.mulScalarIntInt64 (C : Int)
              (RawNDArray.absInt64 row)) denom).data } :
        RawNDArray Int64) =
        RawNDArray.floorDivScalarIntInt64
          (RawNDArray.mulScalarIntInt64 (C : Int)
            (RawNDArray.absInt64 row)) denom := by
    dsimp
    rw [RawNDArray.mk.injEq]
    constructor
    · rw [RawNDArray.floorDivScalarIntInt64_shape,
        RawNDArray.mulScalarIntInt64_shape,
        RawNDArray.absInt64_shape]
    · rfl
  unfold RawNDArray.scaleRowsToRadiusWithDivisorsInt64
  dsimp [numerator, quot] at hMulSlice hQuotSlice
  rw [hMulSlice, hQuotSlice]
  unfold RawNDArray.scaleToRadiusWithDenomInt64
  rw [hSignRow, hNumRow, hFloorRow]

theorem RawNDArray.l2ScaleRowsToRadiusInt64_row_slice_with_denom
    (C : Nat) (x : RawNDArray Int64)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner) (hvalid : x.Valid) (i : Fin n) :
    let sqSums := RawNDArray.rowL2SqSumsInt64 x
    let roots := RawNDArray.rowFloorSqrtIntExec sqSums
    let rootsSq := RawNDArray.mulRowsInt roots roots
    let needs := RawNDArray.ltRowsInt rootsSq sqSums
    let bumps := RawNDArray.boolToIntRows needs
    let divisors := RawNDArray.addRowsInt roots bumps
    let denom := (((RawNDArray.maxConstRowsInt divisors 1).data[i.val]?).getD 1)
    List.take inner.natProd
        (List.drop (i.val * inner.natProd)
          (RawNDArray.l2ScaleRowsToRadiusInt64 C x).data) =
      (RawNDArray.scaleToRadiusWithDenomInt64 C denom
        ⟨inner, List.take inner.natProd
          (List.drop (i.val * inner.natProd) x.data)⟩).data := by
  dsimp
  exact RawNDArray.scaleRowsToRadiusWithDivisorsInt64_row_slice
    C x _ hshape hvalid i

/-- Proof-only scalar row view of L1 scale-to-radius. The denominator is the
    native row L1 sum, protected by the same `max _ 1` used by the vectorized
    floor-division composition. -/
def RawNDArray.l1ScaleToRadiusInt64NativeDenom
    (C : Nat) (x : RawNDArray Int64) : RawNDArray Int64 :=
  let norm := RawNDArray.sumIntCells (RawNDArray.absInt64 x)
  RawNDArray.scaleToRadiusWithDenomInt64 C (max norm 1) x

theorem RawNDArray.l1ScaleToRadiusInt64NativeDenom_shape
    (C : Nat) (x : RawNDArray Int64) :
    (x.l1ScaleToRadiusInt64NativeDenom C).shape = x.shape := by
  unfold RawNDArray.l1ScaleToRadiusInt64NativeDenom
  exact RawNDArray.scaleToRadiusWithDenomInt64_shape C _ x

theorem RawNDArray.l1ScaleToRadiusInt64NativeDenom_data_length
    (C : Nat) (x : RawNDArray Int64) :
    (x.l1ScaleToRadiusInt64NativeDenom C).data.length = x.data.length := by
  unfold RawNDArray.l1ScaleToRadiusInt64NativeDenom
  exact RawNDArray.scaleToRadiusWithDenomInt64_data_length C _ x

theorem RawNDArray.l1ScaleRowsToRadiusInt64_row_denom_eq_native
    (x : RawNDArray Int64)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner) (i : Fin n) :
    let norms := RawNDArray.rowL1NormsInt64 x
    let row : RawNDArray Int64 :=
      ⟨inner, List.take inner.natProd
        (List.drop (i.val * inner.natProd) x.data)⟩
    (((RawNDArray.maxConstRowsInt norms 1).data[i.val]?).getD 1) =
      max (RawNDArray.sumIntCells (RawNDArray.absInt64 row)) 1 := by
  cases x with
  | mk shape data =>
      simp only at hshape
      subst shape
      dsimp [RawNDArray.rowL1NormsInt64, RawNDArray.flattenRows,
        RawNDArray.reshape, RawNDArray.absInt64, RawNDArray.sumRowsInt64,
        RawNDArray.sumIntCells, RawNDArray.maxConstRowsInt, RawNDArray.map]
      simp [i.isLt, List.getElem_ofFn, List.natProd]

theorem RawNDArray.l1ScaleRowsToRadiusInt64_row_slice_native_denom
    (C : Nat) (x : RawNDArray Int64)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner) (hvalid : x.Valid) (i : Fin n) :
    List.take inner.natProd
        (List.drop (i.val * inner.natProd)
          (RawNDArray.l1ScaleRowsToRadiusInt64 C x).data) =
      (RawNDArray.l1ScaleToRadiusInt64NativeDenom C
        ⟨inner, List.take inner.natProd
          (List.drop (i.val * inner.natProd) x.data)⟩).data := by
  let norms := RawNDArray.rowL1NormsInt64 x
  have hSlice := RawNDArray.scaleRowsToRadiusWithDivisorsInt64_row_slice
    C x norms hshape hvalid i
  have hDenom := RawNDArray.l1ScaleRowsToRadiusInt64_row_denom_eq_native
    x hshape i
  dsimp [norms] at hSlice hDenom ⊢
  change List.take inner.natProd
      (List.drop (i.val * inner.natProd)
        (RawNDArray.scaleRowsToRadiusWithDivisorsInt64 C x
          (RawNDArray.rowL1NormsInt64 x)).data) = _
  rw [hSlice]
  unfold RawNDArray.l1ScaleToRadiusInt64NativeDenom
  rw [hDenom]

theorem RawNDArray.l1ScaleRowsToRadiusInt64_splitAxis0_eq_map_native
    (C : Nat) (x : RawNDArray Int64)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner) (hvalid : x.Valid) :
    (x.l1ScaleRowsToRadiusInt64 C).splitAxis0 =
      x.splitAxis0.map (RawNDArray.l1ScaleToRadiusInt64NativeDenom C) := by
  cases x with
  | mk shape data =>
      simp only at hshape
      subst shape
      simp only [RawNDArray.splitAxis0, RawNDArray.l1ScaleRowsToRadiusInt64_shape,
        List.map_ofFn]
      apply List.ext_getElem
      · simp
      · intro i hi₁ hi₂
        rw [List.getElem_ofFn, List.getElem_ofFn]
        have hslice := RawNDArray.l1ScaleRowsToRadiusInt64_row_slice_native_denom
          C (⟨n :: inner, data⟩ : RawNDArray Int64) (by rfl) hvalid
          ⟨i, by simpa using hi₁⟩
        rw [RawNDArray.mk.injEq]
        constructor
        · exact (RawNDArray.l1ScaleToRadiusInt64NativeDenom_shape C
            ((fun i : Fin n =>
              { shape := inner,
                data := List.take inner.natProd
                  (List.drop (i.val * inner.natProd) data) } :
              Fin n → RawNDArray Int64) ⟨i, by simpa using hi₁⟩)).symm
        · simpa using hslice

theorem RawNDArray.cell_toInt_eq_zero_of_l1Norm_zero
    (x : RawNDArray Int64) (v : Int64) (hv : v ∈ x.data)
    (hzero : x.intView.l1Norm = 0) :
    v.toInt = 0 := by
  have hAbs : v.toInt.natAbs ≤ x.intView.l1Norm :=
    RawNDArray.cell_natAbs_le_intView_l1Norm x v hv
  rw [hzero] at hAbs
  exact Int.natAbs_eq_zero.mp (Nat.eq_zero_of_le_zero hAbs)

theorem RawNDArray.checkLinfLe_l1ScaleToRadiusInt64NativeDenom
    (C : Nat) (x : RawNDArray Int64)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkLinfLe C (x.l1ScaleToRadiusInt64NativeDenom C) := by
  have hNorm : RawNDArray.sumIntCells (RawNDArray.absInt64 x) =
      (x.intView.l1Norm : Int) :=
    RawNDArray.sumIntCells_absInt64_eq_intView_l1Norm x hStrict
  by_cases hzero : x.intView.l1Norm = 0
  · intro c hc
    have hmem : c.toInt ∈ (x.l1ScaleToRadiusInt64NativeDenom C).intView.data :=
      List.mem_map.mpr ⟨c, hc, rfl⟩
    unfold RawNDArray.l1ScaleToRadiusInt64NativeDenom at hmem
    rw [hNorm, hzero] at hmem
    change c.toInt ∈
        (RawNDArray.mulElementwiseInt64 (RawNDArray.signInt64 x)
          (RawNDArray.floorDivScalarIntInt64
            (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x))
            1)).data.map Int64.toInt at hmem
    rw [RawNDArray.l1ClipInt64Native_data_zipWith_collapse (C : Int) x 1,
      List.map_map] at hmem
    obtain ⟨v, hv, hvEq⟩ := List.mem_map.mp hmem
    have hvZero : v.toInt = 0 :=
      RawNDArray.cell_toInt_eq_zero_of_l1Norm_zero x v hv hzero
    rw [← hvEq]
    simp [hvZero]
  · have hNormPos : 0 < x.intView.l1Norm := Nat.pos_of_ne_zero hzero
    intro c hc
    have hmem : c.toInt ∈ (x.l1ScaleToRadiusInt64NativeDenom C).intView.data :=
      List.mem_map.mpr ⟨c, hc, rfl⟩
    unfold RawNDArray.l1ScaleToRadiusInt64NativeDenom at hmem
    have hDenom : max (RawNDArray.sumIntCells (RawNDArray.absInt64 x)) 1 =
        (x.intView.l1Norm : Int) := by
      rw [hNorm]
      exact max_eq_left (by exact_mod_cast hNormPos)
    change c.toInt ∈
      (RawNDArray.scaleToRadiusWithDenomInt64 C
        (max (RawNDArray.sumIntCells (RawNDArray.absInt64 x)) 1) x).intView.data
      at hmem
    rw [hDenom] at hmem
    change c.toInt ∈
        (RawNDArray.mulElementwiseInt64 (RawNDArray.signInt64 x)
          (RawNDArray.floorDivScalarIntInt64
            (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x))
            (x.intView.l1Norm : Int))).data.map Int64.toInt at hmem
    rw [RawNDArray.l1ClipInt64Native_data_zipWith_collapse
      (C : Int) x (x.intView.l1Norm : Int), List.map_map] at hmem
    obtain ⟨v, hv, hvEq⟩ := List.mem_map.mp hmem
    rw [← hvEq]
    change (((if v.toInt > 0 then (1 : Int64)
       else if v.toInt < 0 then (-1 : Int64) else 0) *
      Int64.ofInt (Int.fdiv
        (Int64.ofInt ((Int64.ofInt (v.toInt.natAbs : Int)).toInt * (C : Int))).toInt
        (x.intView.l1Norm : Int))).toInt).natAbs ≤ C
    rw [RawNDArray.l1ClipInt64Native_cell_intView_eq_else
      x v hv (hStrict v hv) (hBC v hv) hC hNormPos]
    rw [Int.natAbs_tdiv, Int.natAbs_mul, Int.natAbs_natCast,
      Int.natAbs_natCast]
    exact RawNDArray.cell_natDiv_le_C x C v hv hNormPos

/-- Scaling an Int64 row by its exact L1 norm establishes the requested L1
    radius directly. Truncating each nonnegative quotient can only decrease
    their sum; a zero-norm row remains zero. -/
theorem RawNDArray.checkL1Le_l1ScaleToRadiusInt64NativeDenom
    (C : Nat) (x : RawNDArray Int64)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkL1Le C (x.l1ScaleToRadiusInt64NativeDenom C) := by
  have hNorm : RawNDArray.sumIntCells (RawNDArray.absInt64 x) =
      (x.intView.l1Norm : Int) :=
    RawNDArray.sumIntCells_absInt64_eq_intView_l1Norm x hStrict
  unfold RawNDArray.checkL1Le
  by_cases hzero : x.intView.l1Norm = 0
  · have hData :
        (x.l1ScaleToRadiusInt64NativeDenom C).intView.data =
          x.data.map (fun _ => (0 : Int)) := by
      unfold RawNDArray.l1ScaleToRadiusInt64NativeDenom
      rw [hNorm, hzero]
      change
        (RawNDArray.mulElementwiseInt64 (RawNDArray.signInt64 x)
          (RawNDArray.floorDivScalarIntInt64
            (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x))
            1)).data.map Int64.toInt = _
      rw [RawNDArray.l1ClipInt64Native_data_zipWith_collapse (C : Int) x 1,
        List.map_map]
      apply List.map_congr_left
      intro v hv
      have hvZero : v.toInt = 0 :=
        RawNDArray.cell_toInt_eq_zero_of_l1Norm_zero x v hv hzero
      simp [hvZero]
    rw [RawNDArray.l1Norm_eq_sum_map_natAbs, hData]
    simp
  · have hNormPos : 0 < x.intView.l1Norm := Nat.pos_of_ne_zero hzero
    have hDenom : max (RawNDArray.sumIntCells (RawNDArray.absInt64 x)) 1 =
        (x.intView.l1Norm : Int) := by
      rw [hNorm]
      exact max_eq_left (by exact_mod_cast hNormPos)
    have hData :
        (x.l1ScaleToRadiusInt64NativeDenom C).intView.data =
          x.intView.data.map
            (fun v => Int.tdiv (v * (C : Int)) (x.intView.l1Norm : Int)) := by
      unfold RawNDArray.l1ScaleToRadiusInt64NativeDenom
      dsimp only
      rw [hDenom]
      have hScaled := RawNDArray.l1ClipInt64Native_else_intView_data_eq
        x C hStrict hBC hC hNormPos
      rw [hNorm] at hScaled
      unfold RawNDArray.scaleToRadiusWithDenomInt64
      rw [hScaled]
      show x.data.map
          (fun v => Int.tdiv (v.toInt * (C : Int)) (x.intView.l1Norm : Int)) =
        (x.data.map Int64.toInt).map
          (fun v => Int.tdiv (v * (C : Int)) (x.intView.l1Norm : Int))
      rw [List.map_map]
      rfl
    rw [RawNDArray.l1Norm_eq_sum_map_natAbs, hData]
    have hBound := RawNDArray.l1Norm_scaleToRadius_le C x.intView hNormPos
    rw [RawNDArray.l1Norm_eq_sum_map_natAbs] at hBound
    exact hBound

theorem RawNDArray.l2ScaleRowsToRadiusInt64_row_denom_eq_native
    (x : RawNDArray Int64)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner)
    (hsqBound : ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 x).data,
      0 ≤ m ∧ m.toNat ≤ 9223372036854775807)
    (i : Fin n) :
    let sqSums := RawNDArray.rowL2SqSumsInt64 x
    let roots := RawNDArray.rowFloorSqrtIntExec sqSums
    let rootsSq := RawNDArray.mulRowsInt roots roots
    let needs := RawNDArray.ltRowsInt rootsSq sqSums
    let bumps := RawNDArray.boolToIntRows needs
    let divisors := RawNDArray.addRowsInt roots bumps
    let row : RawNDArray Int64 :=
      ⟨inner, List.take inner.natProd
        (List.drop (i.val * inner.natProd) x.data)⟩
    let sqSum := RawNDArray.sumIntCells (RawNDArray.squareInt64 row)
    let root := ScalarPrim.natIsqrt sqSum.toNat
    let ceilRoot : Int :=
      if (root : Int) * (root : Int) < sqSum then
        (root : Int) + 1
      else
        (root : Int)
    (((RawNDArray.maxConstRowsInt divisors 1).data[i.val]?).getD 1) =
      max ceilRoot 1 := by
  cases x with
  | mk shape data =>
      simp only at hshape
      subst shape
      dsimp
      let sqRows : RawNDArray Int :=
        (({ shape := n :: inner, data := data } :
          RawNDArray Int64).flattenRows).squareInt64.sumRowsInt64
      let rowSq : Nat → Int := fun k =>
        ({ shape := inner,
           data := List.take inner.natProd
             (List.drop (k * inner.natProd) data) } :
          RawNDArray Int64).squareInt64.sumIntCells
      have hsqSome :
          sqRows.data[i.val]? = some (rowSq i.val) := by
        dsimp [sqRows, rowSq, RawNDArray.reshape, RawNDArray.squareInt64,
          RawNDArray.flattenRows, RawNDArray.sumRowsInt64, RawNDArray.sumIntCells]
        simp [i.isLt, List.getElem_ofFn, List.natProd]
      have hExec :
          (RawNDArray.rowFloorSqrtIntExec sqRows) =
            RawNDArray.rowFloorSqrtInt sqRows := by
        exact RawNDArray.rowFloorSqrtIntExec_eq_rowFloorSqrtInt sqRows
          (by
            intro m hm
            exact hsqBound m (by simpa [RawNDArray.rowL2SqSumsInt64, sqRows] using hm))
      change (((RawNDArray.maxConstRowsInt
            (RawNDArray.addRowsInt (RawNDArray.rowFloorSqrtIntExec sqRows)
              (RawNDArray.boolToIntRows
                (RawNDArray.ltRowsInt
                  (RawNDArray.mulRowsInt (RawNDArray.rowFloorSqrtIntExec sqRows)
                    (RawNDArray.rowFloorSqrtIntExec sqRows)) sqRows))) 1).data[i.val]?).getD 1) =
        max
          (if (ScalarPrim.natIsqrt (rowSq i.val).toNat : Int) *
              (ScalarPrim.natIsqrt (rowSq i.val).toNat : Int) < rowSq i.val then
            (ScalarPrim.natIsqrt (rowSq i.val).toNat : Int) + 1
          else
            (ScalarPrim.natIsqrt (rowSq i.val).toNat : Int)) 1
      rw [hExec]
      dsimp [RawNDArray.rowFloorSqrtInt, RawNDArray.maxConstRowsInt,
        RawNDArray.mulRowsInt, RawNDArray.ltRowsInt, RawNDArray.boolToIntRows,
        RawNDArray.addRowsInt, RawNDArray.map]
      simp [List.getElem?_zipWith, List.getElem?_map, hsqSome,
        RawNDArray.ceilBumpInt_eq_if]

/-- Proof-only scalar row scaler with the same native denominator shape
    used by `l2ScaleRowsToRadiusInt64`: `natIsqrt` plus the one-cell
    ceiling bump, then the existing safe `max _ 1`. This is not a new
    raw primitive; it exists only to bridge the vectorized row pipeline
    to a scalar row proof view. -/
def RawNDArray.l2ScaleToRadiusInt64NativeDenom
    (C : Nat) (x : RawNDArray Int64) : RawNDArray Int64 :=
  let sqSum := RawNDArray.sumIntCells (RawNDArray.squareInt64 x)
  let root := ScalarPrim.natIsqrt sqSum.toNat
  let ceilRoot : Int :=
    if (root : Int) * (root : Int) < sqSum then
      (root : Int) + 1
    else
      (root : Int)
  let denom : Int := max ceilRoot 1
  RawNDArray.mulElementwiseInt64 (RawNDArray.signInt64 x)
    (RawNDArray.floorDivScalarIntInt64
      (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x)) denom)

theorem RawNDArray.l2ScaleToRadiusInt64NativeDenom_shape
    (C : Nat) (x : RawNDArray Int64) :
    (x.l2ScaleToRadiusInt64NativeDenom C).shape = x.shape := by
  unfold RawNDArray.l2ScaleToRadiusInt64NativeDenom
  rw [RawNDArray.mulElementwiseInt64_shape, RawNDArray.signInt64_shape]

theorem RawNDArray.l2ScaleToRadiusInt64NativeDenom_data_length
    (C : Nat) (x : RawNDArray Int64) :
    (x.l2ScaleToRadiusInt64NativeDenom C).data.length = x.data.length := by
  unfold RawNDArray.l2ScaleToRadiusInt64NativeDenom
  rw [RawNDArray.mulElementwiseInt64_data_length_of_eq]
  · rw [RawNDArray.signInt64_data_length]
  · rw [RawNDArray.signInt64_data_length,
      RawNDArray.floorDivScalarIntInt64_data_length,
      RawNDArray.mulScalarIntInt64_data_length,
      RawNDArray.absInt64_data_length]

theorem RawNDArray.l2ScaleRowsToRadiusInt64_row_slice_native_denom
    (C : Nat) (x : RawNDArray Int64)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner) (hvalid : x.Valid)
    (hsqBound : ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 x).data,
      0 ≤ m ∧ m.toNat ≤ 9223372036854775807)
    (i : Fin n) :
    List.take inner.natProd
        (List.drop (i.val * inner.natProd)
          (RawNDArray.l2ScaleRowsToRadiusInt64 C x).data) =
      (RawNDArray.l2ScaleToRadiusInt64NativeDenom C
        ⟨inner, List.take inner.natProd
          (List.drop (i.val * inner.natProd) x.data)⟩).data := by
  let sqSums := RawNDArray.rowL2SqSumsInt64 x
  let roots := RawNDArray.rowFloorSqrtIntExec sqSums
  let rootsSq := RawNDArray.mulRowsInt roots roots
  let needs := RawNDArray.ltRowsInt rootsSq sqSums
  let bumps := RawNDArray.boolToIntRows needs
  let divisors := RawNDArray.addRowsInt roots bumps
  let denom := (((RawNDArray.maxConstRowsInt divisors 1).data[i.val]?).getD 1)
  let row : RawNDArray Int64 :=
    ⟨inner, List.take inner.natProd
      (List.drop (i.val * inner.natProd) x.data)⟩
  have hSlice := RawNDArray.l2ScaleRowsToRadiusInt64_row_slice_with_denom
    C x hshape hvalid i
  have hDenom := RawNDArray.l2ScaleRowsToRadiusInt64_row_denom_eq_native
    x hshape hsqBound i
  dsimp [sqSums, roots, rootsSq, needs, bumps, divisors, denom, row] at hSlice hDenom ⊢
  rw [hSlice]
  unfold RawNDArray.scaleToRadiusWithDenomInt64
  unfold RawNDArray.l2ScaleToRadiusInt64NativeDenom
  rw [hDenom]

theorem RawNDArray.l2ScaleRowsToRadiusInt64_splitAxis0_eq_map_native
    (C : Nat) (x : RawNDArray Int64)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner) (hvalid : x.Valid)
    (hsqBound : ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 x).data,
      0 ≤ m ∧ m.toNat ≤ 9223372036854775807) :
    (x.l2ScaleRowsToRadiusInt64 C).splitAxis0 =
      x.splitAxis0.map (RawNDArray.l2ScaleToRadiusInt64NativeDenom C) := by
  cases x with
  | mk shape data =>
      simp only at hshape
      subst shape
      simp only [RawNDArray.splitAxis0, RawNDArray.l2ScaleRowsToRadiusInt64_shape]
      simp only [List.map_ofFn]
      apply List.ext_getElem
      · simp
      · intro i hi₁ hi₂
        rw [List.getElem_ofFn, List.getElem_ofFn]
        have hslice := RawNDArray.l2ScaleRowsToRadiusInt64_row_slice_native_denom
          C (⟨n :: inner, data⟩ : RawNDArray Int64) (by rfl) hvalid hsqBound
          ⟨i, by simpa using hi₁⟩
        rw [RawNDArray.mk.injEq]
        constructor
        · exact (RawNDArray.l2ScaleToRadiusInt64NativeDenom_shape C
            ((fun i : Fin n =>
              { shape := inner,
                data := List.take inner.natProd
                  (List.drop (i.val * inner.natProd) data) } :
              Fin n → RawNDArray Int64) ⟨i, by simpa using hi₁⟩)).symm
        · simpa using hslice

theorem RawNDArray.l2NormalizeRowsInt64_splitAxis0_eq_map
    (C : Nat) (x : RawNDArray Int64)
    {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner) (hvalid : x.Valid)
    (hsqBound : ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 x).data,
      0 ≤ m ∧ m.toNat ≤ 9223372036854775807)
    (hsqBoundScale : ∀ m ∈
      (RawNDArray.rowL2SqSumsInt64 (x.l2ScaleRowsToRadiusInt64 C)).data,
        0 ≤ m ∧ m.toNat ≤ 9223372036854775807) :
    (x.l2NormalizeRowsInt64 C).splitAxis0 =
      x.splitAxis0.map
        (fun row =>
          (row.l2ScaleToRadiusInt64NativeDenom C).l2ClipInt64FloorSlack C inner.natProd) := by
  rw [RawNDArray.l2NormalizeRowsInt64,
      RawNDArray.l2ClipRowsInt64FloorSlack_splitAxis0_eq_map C
        (x.l2ScaleRowsToRadiusInt64 C)
        (by rw [RawNDArray.l2ScaleRowsToRadiusInt64_shape, hshape])
        (RawNDArray.l2ScaleRowsToRadiusInt64_valid hvalid) hsqBoundScale,
      RawNDArray.l2ScaleRowsToRadiusInt64_splitAxis0_eq_map_native
        C x hshape hvalid hsqBound,
      List.map_map]
  rfl

/-- Proof-only scalar row scaler used to reason about the vectorized
    `l2ScaleRowsToRadiusInt64` body. It is intentionally not a new raw
    Python primitive; row extraction/bridge theorems connect the
    vectorized runtime expression to this scalar spec. -/
def RawNDArray.l2ScaleToRadiusInt64 (C : Nat) (x : RawNDArray Int64) :
    RawNDArray Int64 :=
  let denom : Int := max ((ceilSqrt x.intView.l2NormSq : Nat) : Int) 1
  RawNDArray.mulElementwiseInt64 (RawNDArray.signInt64 x)
    (RawNDArray.floorDivScalarIntInt64
      (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x)) denom)

theorem RawNDArray.l2ScaleToRadiusInt64_shape (C : Nat) (x : RawNDArray Int64) :
    (x.l2ScaleToRadiusInt64 C).shape = x.shape := by
  unfold RawNDArray.l2ScaleToRadiusInt64
  rw [RawNDArray.mulElementwiseInt64_shape, RawNDArray.signInt64_shape]

theorem RawNDArray.l2ScaleToRadiusInt64_data_length
    (C : Nat) (x : RawNDArray Int64) :
    (x.l2ScaleToRadiusInt64 C).data.length = x.data.length := by
  unfold RawNDArray.l2ScaleToRadiusInt64
  rw [RawNDArray.mulElementwiseInt64_data_length_of_eq]
  · rw [RawNDArray.signInt64_data_length]
  · rw [RawNDArray.signInt64_data_length,
      RawNDArray.floorDivScalarIntInt64_data_length,
      RawNDArray.mulScalarIntInt64_data_length,
      RawNDArray.absInt64_data_length]

theorem RawNDArray.scaleToRadiusWithDenomInt64_eq_l2ScaleToRadiusInt64
    (C : Nat) (denom : Int) (x : RawNDArray Int64)
    (hdenom : denom = max ((ceilSqrt x.intView.l2NormSq : Nat) : Int) 1) :
    x.scaleToRadiusWithDenomInt64 C denom = x.l2ScaleToRadiusInt64 C := by
  unfold RawNDArray.scaleToRadiusWithDenomInt64
  unfold RawNDArray.l2ScaleToRadiusInt64
  rw [hdenom]

theorem RawNDArray.l2ScaleToRadiusInt64NativeDenom_eq_l2ScaleToRadiusInt64
    (C : Nat) (x : RawNDArray Int64)
    (hSqStrict : ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63) :
    x.l2ScaleToRadiusInt64NativeDenom C = x.l2ScaleToRadiusInt64 C := by
  unfold RawNDArray.l2ScaleToRadiusInt64NativeDenom
  unfold RawNDArray.l2ScaleToRadiusInt64
  have hSqSum : RawNDArray.sumIntCells (RawNDArray.squareInt64 x)
              = (x.intView.l2NormSq : Int) :=
    RawNDArray.sumIntCells_squareInt64_eq_intView_l2NormSq x hSqStrict
  have hSqSumNat : (RawNDArray.sumIntCells (RawNDArray.squareInt64 x)).toNat
                 = x.intView.l2NormSq := by
    rw [hSqSum]
    exact Int.toNat_natCast _
  have hDiv :
      (if
        ((ScalarPrim.natIsqrt
            (RawNDArray.sumIntCells (RawNDArray.squareInt64 x)).toNat : Int) *
          (ScalarPrim.natIsqrt
            (RawNDArray.sumIntCells (RawNDArray.squareInt64 x)).toNat : Int) <
            RawNDArray.sumIntCells (RawNDArray.squareInt64 x)) then
        (ScalarPrim.natIsqrt
          (RawNDArray.sumIntCells (RawNDArray.squareInt64 x)).toNat : Int) + 1
      else
        (ScalarPrim.natIsqrt
          (RawNDArray.sumIntCells (RawNDArray.squareInt64 x)).toNat : Int))
        = ((ceilSqrt x.intView.l2NormSq : Nat) : Int) := by
    rw [hSqSum]
    have hNat := RawNDArray.natIsqrt_ceiling_eq_ceilSqrt x.intView.l2NormSq
    exact_mod_cast hNat
  change RawNDArray.mulElementwiseInt64 (RawNDArray.signInt64 x)
      (RawNDArray.floorDivScalarIntInt64
        (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x))
        (max
          (if
            (ScalarPrim.natIsqrt
              (RawNDArray.sumIntCells (RawNDArray.squareInt64 x)).toNat : Int) *
              (ScalarPrim.natIsqrt
                (RawNDArray.sumIntCells (RawNDArray.squareInt64 x)).toNat : Int) <
                RawNDArray.sumIntCells (RawNDArray.squareInt64 x) then
            (ScalarPrim.natIsqrt
              (RawNDArray.sumIntCells (RawNDArray.squareInt64 x)).toNat : Int) + 1
          else
            (ScalarPrim.natIsqrt
              (RawNDArray.sumIntCells (RawNDArray.squareInt64 x)).toNat : Int))
          1)) =
    RawNDArray.mulElementwiseInt64 (RawNDArray.signInt64 x)
      (RawNDArray.floorDivScalarIntInt64
        (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x))
        (max ((ceilSqrt x.intView.l2NormSq : Nat) : Int) 1))
  rw [hDiv]

theorem RawNDArray.checkLinfLe_l2ScaleToRadiusInt64_of_pos
    (C : Nat) (x : RawNDArray Int64)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs)
    (hCeilPos : 0 < ceilSqrt x.intView.l2NormSq) :
    RawNDArray.checkLinfLe C (x.l2ScaleToRadiusInt64 C) := by
  intro c hc
  have hmem : c.toInt ∈ (x.l2ScaleToRadiusInt64 C).intView.data :=
    List.mem_map.mpr ⟨c, hc, rfl⟩
  unfold RawNDArray.l2ScaleToRadiusInt64 at hmem
  have hDenom :
      max (((ceilSqrt x.intView.l2NormSq : Nat) : Int)) 1 =
        ((ceilSqrt x.intView.l2NormSq : Nat) : Int) := by
    exact max_eq_left (by exact_mod_cast hCeilPos)
  rw [hDenom] at hmem
  change c.toInt ∈
      (RawNDArray.mulElementwiseInt64 (RawNDArray.signInt64 x)
        (RawNDArray.floorDivScalarIntInt64
          (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x))
          (((ceilSqrt x.intView.l2NormSq : Nat) : Int)))).data.map Int64.toInt at hmem
  show c.toInt.natAbs ≤ C
  rw [RawNDArray.l1ClipInt64Native_data_zipWith_collapse
    (C : Int) x (((ceilSqrt x.intView.l2NormSq : Nat) : Int))] at hmem
  rw [List.map_map] at hmem
  obtain ⟨v, hv, hvEq⟩ := List.mem_map.mp hmem
  rw [← hvEq]
  change (((if v.toInt > 0 then (1 : Int64)
       else if v.toInt < 0 then (-1 : Int64) else 0) *
      Int64.ofInt (Int.fdiv
        (Int64.ofInt ((Int64.ofInt (v.toInt.natAbs : Int)).toInt * (C : Int))).toInt
        (ceilSqrt x.intView.l2NormSq : Int))).toInt).natAbs ≤ C
  rw [RawNDArray.l2ClipInt64Native_cell_intView_eq_else
    x v hv (hStrict v hv) (hBC v hv) hC hCeilPos]
  rw [Int.natAbs_tdiv, Int.natAbs_mul, Int.natAbs_natCast]
  have hNat :
      v.toInt.natAbs * C / ceilSqrt x.intView.l2NormSq ≤ C :=
    RawNDArray.cell_natDiv_le_C_L2 x C v hv hCeilPos
  simpa using hNat

theorem RawNDArray.cell_toInt_eq_zero_of_l2NormSq_zero
    (x : RawNDArray Int64) (v : Int64) (hv : v ∈ x.data)
    (hzero : x.intView.l2NormSq = 0) :
    v.toInt = 0 := by
  have hSq : v.toInt.natAbs * v.toInt.natAbs ≤ x.intView.l2NormSq :=
    RawNDArray.cell_natAbs_sq_le_intView_l2NormSq x v hv
  rw [hzero] at hSq
  have hAbs : v.toInt.natAbs = 0 := by
    by_contra hne
    have hpos : 0 < v.toInt.natAbs := Nat.pos_of_ne_zero hne
    have hmulPos : 0 < v.toInt.natAbs * v.toInt.natAbs :=
      Nat.mul_pos hpos hpos
    omega
  exact Int.natAbs_eq_zero.mp hAbs

theorem RawNDArray.checkLinfLe_l2ScaleToRadiusInt64_of_zero
    (C : Nat) (x : RawNDArray Int64)
    (hzero : x.intView.l2NormSq = 0) :
    RawNDArray.checkLinfLe C (x.l2ScaleToRadiusInt64 C) := by
  intro c hc
  have hmem : c.toInt ∈ (x.l2ScaleToRadiusInt64 C).intView.data :=
    List.mem_map.mpr ⟨c, hc, rfl⟩
  unfold RawNDArray.l2ScaleToRadiusInt64 at hmem
  have hDenom :
      max (((ceilSqrt x.intView.l2NormSq : Nat) : Int)) 1 = 1 := by
    rw [hzero]
    decide
  rw [hDenom] at hmem
  change c.toInt ∈
      (RawNDArray.mulElementwiseInt64 (RawNDArray.signInt64 x)
        (RawNDArray.floorDivScalarIntInt64
          (RawNDArray.mulScalarIntInt64 (C : Int) (RawNDArray.absInt64 x))
          1)).data.map Int64.toInt at hmem
  show c.toInt.natAbs ≤ C
  rw [RawNDArray.l1ClipInt64Native_data_zipWith_collapse
    (C : Int) x 1] at hmem
  rw [List.map_map] at hmem
  obtain ⟨v, hv, hvEq⟩ := List.mem_map.mp hmem
  have hvZero : v.toInt = 0 :=
    RawNDArray.cell_toInt_eq_zero_of_l2NormSq_zero x v hv hzero
  rw [← hvEq]
  simp [hvZero]

theorem RawNDArray.checkLinfLe_l2ScaleToRadiusInt64
    (C : Nat) (x : RawNDArray Int64)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkLinfLe C (x.l2ScaleToRadiusInt64 C) := by
  by_cases hzero : x.intView.l2NormSq = 0
  · exact RawNDArray.checkLinfLe_l2ScaleToRadiusInt64_of_zero C x hzero
  · have hpos : 0 < ceilSqrt x.intView.l2NormSq := by
      have hNormPos : 0 < x.intView.l2NormSq := by omega
      by_contra hnot
      push Not at hnot
      have hceilZero : ceilSqrt x.intView.l2NormSq = 0 := by omega
      have hSpec := ceilSqrt_spec x.intView.l2NormSq
      rw [hceilZero] at hSpec
      omega
    exact RawNDArray.checkLinfLe_l2ScaleToRadiusInt64_of_pos
      C x hStrict hBC hC hpos

theorem RawNDArray.checkLinfLe_scaleToRadiusWithDenomInt64_l2
    (C : Nat) (denom : Int) (x : RawNDArray Int64)
    (hdenom : denom = max ((ceilSqrt x.intView.l2NormSq : Nat) : Int) 1)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkLinfLe C (x.scaleToRadiusWithDenomInt64 C denom) := by
  rw [RawNDArray.scaleToRadiusWithDenomInt64_eq_l2ScaleToRadiusInt64
    C denom x hdenom]
  exact RawNDArray.checkLinfLe_l2ScaleToRadiusInt64 C x hStrict hBC hC

theorem RawNDArray.checkLinfLe_l2ScaleToRadiusInt64NativeDenom
    (C : Nat) (x : RawNDArray Int64)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hSqStrict : ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkLinfLe C (x.l2ScaleToRadiusInt64NativeDenom C) := by
  rw [RawNDArray.l2ScaleToRadiusInt64NativeDenom_eq_l2ScaleToRadiusInt64
    C x hSqStrict]
  exact RawNDArray.checkLinfLe_l2ScaleToRadiusInt64 C x hStrict hBC hC

theorem RawNDArray.checkLinfLe_l2ScaleRowsToRadiusInt64
    (C : Nat) {x : RawNDArray Int64} {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner)
    (hvalid : x.Valid)
    (hsqBound : ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 x).data,
      0 ≤ m ∧ m.toNat ≤ 9223372036854775807)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hSqStrict : ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkLinfLe C (x.l2ScaleRowsToRadiusInt64 C) := by
  intro c hc
  cases x with
  | mk shape data =>
      simp only at hshape
      subst shape
      simp only [RawNDArray.Valid, List.natProd_cons] at hvalid
      unfold RawNDArray.l2ScaleRowsToRadiusInt64 at hc
      let sqSums : RawNDArray Int :=
        RawNDArray.rowL2SqSumsInt64 ({ shape := n :: inner, data := data } :
          RawNDArray Int64)
      let roots : RawNDArray Int := RawNDArray.rowFloorSqrtIntExec sqSums
      let rootsSq : RawNDArray Int := RawNDArray.mulRowsInt roots roots
      let needs : RawNDArray Bool := RawNDArray.ltRowsInt rootsSq sqSums
      let bumps : RawNDArray Int := RawNDArray.boolToIntRows needs
      let divisors : RawNDArray Int := RawNDArray.addRowsInt roots bumps
      let numerator : RawNDArray Int64 :=
        RawNDArray.mulScalarIntInt64 (C : Int)
          (RawNDArray.absInt64 ({ shape := n :: inner, data := data } :
            RawNDArray Int64))
      let quot : RawNDArray Int64 := RawNDArray.floorDivByRowsInt64 numerator divisors
      let outRows : Fin n → RawNDArray Int64 := fun i =>
        RawNDArray.mulElementwiseInt64
          ⟨inner,
            (RawNDArray.signInt64 ({ shape := n :: inner, data := data } :
              RawNDArray Int64)).data.drop (i.val * inner.natProd) |>.take inner.natProd⟩
          ⟨inner, quot.data.drop (i.val * inner.natProd) |>.take inner.natProd⟩
      change c ∈ ((List.ofFn outRows).flatMap (fun x => x.data)) at hc
      obtain ⟨rowOut, hrowOut, hcRow⟩ := List.mem_flatMap.mp hc
      obtain ⟨i, hrowEq⟩ := List.mem_ofFn.mp hrowOut
      subst hrowEq
      let rowIn : RawNDArray Int64 :=
        ⟨inner, List.take inner.natProd
          (List.drop (i.val * inner.natProd) data)⟩
      have hStrictRow : ∀ v ∈ rowIn.data, v.toInt.natAbs < 2 ^ 63 := by
        intro v hv
        exact hStrict v (List.mem_of_mem_drop (List.mem_of_mem_take hv))
      have hBCRow : ∀ v ∈ rowIn.data, v.toInt.natAbs * C < 2 ^ 63 := by
        intro v hv
        exact hBC v (List.mem_of_mem_drop (List.mem_of_mem_take hv))
      have hSqStrictRow :
          ∀ v ∈ rowIn.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63 := by
        intro v hv
        exact hSqStrict v (List.mem_of_mem_drop (List.mem_of_mem_take hv))
      have hNumValid : numerator.Valid := by
        dsimp [numerator]
        show (RawNDArray.mulScalarIntInt64 (C : Int)
            (RawNDArray.absInt64 ({ shape := n :: inner, data := data } :
              RawNDArray Int64))).data.length =
          (RawNDArray.mulScalarIntInt64 (C : Int)
            (RawNDArray.absInt64 ({ shape := n :: inner, data := data } :
              RawNDArray Int64))).shape.natProd
        rw [RawNDArray.mulScalarIntInt64_data_length,
          RawNDArray.mulScalarIntInt64_shape,
          RawNDArray.absInt64_data_length,
          RawNDArray.absInt64_shape]
        exact hvalid
      have hQuotLen : quot.data.length =
          (RawNDArray.signInt64 ({ shape := n :: inner, data := data } :
            RawNDArray Int64)).data.length := by
        dsimp [quot]
        rw [RawNDArray.floorDivByRowsInt64_data_length_of_valid numerator divisors hNumValid]
        dsimp [numerator]
        rw [RawNDArray.mulScalarIntInt64_data_length,
          RawNDArray.absInt64_data_length,
          RawNDArray.signInt64_data_length]
      have hOutRowsLen : ∀ j : Fin n, (outRows j).data.length = inner.natProd := by
        intro j
        dsimp [outRows]
        have hrowEq :
            (List.take inner.natProd
                (List.drop (j.val * inner.natProd)
                  (RawNDArray.signInt64 ({ shape := n :: inner, data := data } :
                    RawNDArray Int64)).data)).length =
              (List.take inner.natProd
                (List.drop (j.val * inner.natProd) quot.data)).length := by
          rw [take_drop_block_length (by
              rw [RawNDArray.signInt64_data_length]
              exact hvalid) j.isLt,
            take_drop_block_length (by
              rw [hQuotLen, RawNDArray.signInt64_data_length]
              exact hvalid) j.isLt]
        rw [RawNDArray.mulElementwiseInt64_data_length_of_eq hrowEq]
        exact take_drop_block_length (by
          rw [RawNDArray.signInt64_data_length]
          exact hvalid) j.isLt
      have hOutSlice :
          List.take inner.natProd
            (List.drop (i.val * inner.natProd)
              (RawNDArray.l2ScaleRowsToRadiusInt64 C
                ({ shape := n :: inner, data := data } : RawNDArray Int64)).data) =
            (outRows i).data := by
        unfold RawNDArray.l2ScaleRowsToRadiusInt64
        dsimp [outRows, quot, numerator, divisors, bumps, needs,
          rootsSq, roots, sqSums]
        change List.take inner.natProd
            (List.drop (i.val * inner.natProd)
              ((List.ofFn outRows).flatMap (fun x => x.data))) =
          (outRows i).data
        exact flatten_ofFn_block_extract
          (blockSize := inner.natProd) (rows := outRows)
          (hlen := hOutRowsLen) (i := i.val) (hi := i.isLt)
      have hNativeSlice := RawNDArray.l2ScaleRowsToRadiusInt64_row_slice_native_denom
        C ({ shape := n :: inner, data := data } : RawNDArray Int64)
        (by rfl) (by simpa [RawNDArray.Valid, List.natProd_cons] using hvalid)
        (by
          intro m hm
          exact hsqBound m (by simpa [RawNDArray.rowL2SqSumsInt64] using hm))
        i
      have hRowNative :
          (outRows i).data =
            (RawNDArray.l2ScaleToRadiusInt64NativeDenom C rowIn).data := by
        rw [← hOutSlice, hNativeSlice]
      rw [hRowNative] at hcRow
      exact RawNDArray.checkLinfLe_l2ScaleToRadiusInt64NativeDenom
        C rowIn hStrictRow hBCRow hSqStrictRow hC c hcRow

/-- Every cell of an axis-0 slice comes from the original flat buffer. -/
theorem RawNDArray.mem_data_of_mem_splitAxis0
    {T : Type} {x : RawNDArray T} {row : RawNDArray T} {v : T}
    (hrow : row ∈ x.splitAxis0) (hv : v ∈ row.data) : v ∈ x.data := by
  cases x with
  | mk shape data =>
      simp only [RawNDArray.splitAxis0] at hrow
      cases shape with
      | nil => cases hrow
      | cons n inner =>
          obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hrow
          exact List.mem_of_mem_drop (List.mem_of_mem_take hv)

/-- A whole-array L∞ fact restricts to every `splitAxis0` row. -/
theorem RawNDArray.checkLinfLe_rows_of_splitAxis0
    {B : Nat} {x : RawNDArray Int64}
    (hLinf : RawNDArray.checkLinfLe B x) :
    ∀ row ∈ x.splitAxis0, ∀ v ∈ row.data, v.toInt.natAbs ≤ B := by
  intro row hrow v hv
  exact hLinf v (by
    cases x with
    | mk shape data =>
        simp only [RawNDArray.splitAxis0] at hrow
        cases shape with
        | nil => cases hrow
        | cons n inner =>
            obtain ⟨i, hi⟩ := List.mem_ofFn.mp hrow
            subst hi
            exact List.mem_of_mem_drop (List.mem_of_mem_take hv))

theorem RawNDArray.checkLinfLe_of_rows_splitAxis0
    {B : Nat} {x : RawNDArray Int64} {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner) (hvalid : x.Valid)
    (hrows : ∀ row ∈ x.splitAxis0, ∀ v ∈ row.data, v.toInt.natAbs ≤ B) :
    RawNDArray.checkLinfLe B x := by
  intro v hv
  cases x with
  | mk shape data =>
      simp only at hshape
      subst shape
      have hlen : data.length = n * inner.natProd := hvalid
      have hidx : ∃ i : Fin n, v ∈
          (List.take inner.natProd
            (List.drop (i.val * inner.natProd) data)) := by
        by_cases hinner : inner.natProd = 0
        · rw [hinner, Nat.mul_zero] at hlen
          have hnil : data = [] := List.eq_nil_of_length_eq_zero hlen
          simp [hnil] at hv
        · have hinnerPos : 0 < inner.natProd := Nat.pos_of_ne_zero hinner
          obtain ⟨idx, hget⟩ := List.get_of_mem hv
          have hidxLt : idx.val < n * inner.natProd := by
            rw [← hlen]
            exact idx.isLt
          let iNat := idx.val / inner.natProd
          have hiNat : iNat < n := by
            dsimp [iNat]
            exact Nat.div_lt_of_lt_mul (by simpa [Nat.mul_comm] using hidxLt)
          refine ⟨⟨iNat, hiNat⟩, ?_⟩
          have hrem : idx.val = iNat * inner.natProd + idx.val % inner.natProd := by
            dsimp [iNat]
            simpa [Nat.mul_comm] using (Nat.div_add_mod idx.val inner.natProd).symm
          have hmod : idx.val % inner.natProd < inner.natProd :=
            Nat.mod_lt _ hinnerPos
          rw [← hget]
          have hjLen : idx.val % inner.natProd <
              (List.take inner.natProd
                (List.drop (iNat * inner.natProd) data)).length := by
              have hdropLen :
                  (List.drop (iNat * inner.natProd) data).length =
                    n * inner.natProd - iNat * inner.natProd := by
                rw [List.length_drop, hlen]
              rw [List.length_take, hdropLen]
              have hblock : iNat * inner.natProd + inner.natProd ≤
                  n * inner.natProd := by
                rw [← Nat.succ_mul]
                exact Nat.mul_le_mul_right inner.natProd
                  (Nat.succ_le_of_lt hiNat)
              have hle : inner.natProd ≤
                  n * inner.natProd - iNat * inner.natProd :=
                Nat.le_sub_of_add_le (by simpa [Nat.add_comm] using hblock)
              rw [Nat.min_eq_left hle]
              exact hmod
          have hmemBlock := List.getElem_mem
            (l := List.take inner.natProd
              (List.drop (iNat * inner.natProd) data))
            (n := idx.val % inner.natProd) hjLen
          rw [List.getElem_take, List.getElem_drop] at hmemBlock
          have hidxVal : iNat * inner.natProd + idx.val % inner.natProd = idx.val :=
            hrem.symm
          simpa [hidxVal] using hmemBlock
      obtain ⟨i, hi⟩ := hidx
      exact hrows
        ⟨inner, List.take inner.natProd
          (List.drop (i.val * inner.natProd) data)⟩
        (by
          unfold RawNDArray.splitAxis0
          exact List.mem_ofFn.mpr ⟨i, rfl⟩)
        v hi

theorem RawNDArray.checkLinfLe_l1ScaleRowsToRadiusInt64
    (C : Nat) {x : RawNDArray Int64} {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner)
    (hvalid : x.Valid)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkLinfLe C (x.l1ScaleRowsToRadiusInt64 C) := by
  apply RawNDArray.checkLinfLe_of_rows_splitAxis0
    (by rw [RawNDArray.l1ScaleRowsToRadiusInt64_shape, hshape])
    (RawNDArray.l1ScaleRowsToRadiusInt64_valid hvalid)
  intro row hrow v hv
  rw [RawNDArray.l1ScaleRowsToRadiusInt64_splitAxis0_eq_map_native
    C x hshape hvalid] at hrow
  obtain ⟨src, hsrc, rfl⟩ := List.mem_map.mp hrow
  exact RawNDArray.checkLinfLe_l1ScaleToRadiusInt64NativeDenom
    C src
    (fun z hz => hStrict z (RawNDArray.mem_data_of_mem_splitAxis0 hsrc hz))
    (fun z hz => hBC z (RawNDArray.mem_data_of_mem_splitAxis0 hsrc hz))
    hC v hv

/-- Every row produced by exact-L1 scaling carries the requested L1 bound. -/
theorem RawNDArray.checkL1Le_rows_l1ScaleRowsToRadiusInt64
    (C : Nat) {x : RawNDArray Int64} {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner)
    (hvalid : x.Valid)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    ∀ row ∈ (x.l1ScaleRowsToRadiusInt64 C).splitAxis0,
      RawNDArray.checkL1Le C row := by
  intro row hrow
  rw [RawNDArray.l1ScaleRowsToRadiusInt64_splitAxis0_eq_map_native
    C x hshape hvalid] at hrow
  obtain ⟨src, hsrc, rfl⟩ := List.mem_map.mp hrow
  exact RawNDArray.checkL1Le_l1ScaleToRadiusInt64NativeDenom
    C src
    (fun z hz => hStrict z (RawNDArray.mem_data_of_mem_splitAxis0 hsrc hz))
    (fun z hz => hBC z (RawNDArray.mem_data_of_mem_splitAxis0 hsrc hz))
    hC

theorem RawNDArray.checkLinfLe_l2ClipRowsInt64FloorSlack
    (C : Nat) {x : RawNDArray Int64} {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner)
    (hvalid : x.Valid)
    (hsqBound : ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 x).data,
      0 ≤ m ∧ m.toNat ≤ 9223372036854775807)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hSqStrict : ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkLinfLe C (x.l2ClipRowsInt64FloorSlack C) := by
  apply RawNDArray.checkLinfLe_of_rows_splitAxis0
    (by rw [RawNDArray.l2ClipRowsInt64FloorSlack_shape, hshape])
    (RawNDArray.l2ClipRowsInt64FloorSlack_valid hvalid)
  intro row hrow v hv
  exact RawNDArray.cell_natAbs_le_of_l2NormSq_le_sq row C
    (RawNDArray.checkL2SqLe_l2ClipRowsInt64FloorSlack
      C hshape hvalid hsqBound hBC hSqStrict hC hrow)
    v hv

/-- Raw rank-2 row squared-norm sums are Int64-safe when every axis-0
    row has a per-cell `B` bound and `D * B * B` fits in Int64. This is
    the raw-layer version of the rule-local helper used by row L2 clip. -/
theorem RawNDArray.rowL2SqSumsInt64_bound_of_split_linf_rank2
    (raw : RawNDArray Int64) {n D B : Nat}
    (hshape : raw.shape = [n, D])
    (hvalid : raw.Valid)
    (hLinfRows : ∀ row ∈ raw.splitAxis0,
      ∀ v ∈ row.data, v.toInt.natAbs ≤ B)
    (hguard : D * B * B ≤ Int64.maxValue.toInt.natAbs) :
    ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 raw).data,
      0 ≤ m ∧ m.toNat ≤ 9223372036854775807 := by
  cases raw with
  | mk shape data =>
      simp only at hshape
      subst shape
      simp only [RawNDArray.Valid, List.natProd] at hvalid
      intro z hz
      simp [RawNDArray.rowL2SqSumsInt64] at hz
      obtain ⟨i, hi⟩ := List.mem_ofFn.mp hz
      rw [← hi]
      let block : Nat := ([D]).natProd
      let row : RawNDArray Int64 :=
        { shape := [D],
          data := List.take block (List.drop (i.val * block) data) }
      have hrowLen : row.data.length = D := by
        dsimp [row]
        simpa [block, List.natProd] using take_drop_block_length hvalid i.isLt
      have hLinf : ∀ v ∈ row.data, v.toInt.natAbs ≤ B :=
        hLinfRows row (by
          unfold RawNDArray.splitAxis0
          exact List.mem_ofFn.mpr ⟨i, by dsimp [row, block]⟩)
      have hMaxAbs : Int64.maxValue.toInt.natAbs = 9223372036854775807 := by
        decide
      have h63 : 9223372036854775807 < 2 ^ 63 := by decide
      have hSqStrict :
          ∀ v ∈ row.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63 := by
        intro v hv
        have hCell : v.toInt.natAbs ≤ B := hLinf v hv
        have hDPos : 1 ≤ D := by
          rw [← hrowLen]
          exact List.length_pos_of_mem hv
        have hsq : v.toInt.natAbs * v.toInt.natAbs ≤ B * B :=
          Nat.mul_le_mul hCell hCell
        have hBB : B * B ≤ D * B * B := Nat.mul_le_mul_right _
          (Nat.le_mul_of_pos_left _ hDPos)
        have hDBB := hguard
        rw [hMaxAbs] at hDBB
        exact Nat.lt_of_le_of_lt
          (Nat.le_trans hsq (Nat.le_trans hBB hDBB)) h63
      have hSqSum :
          RawNDArray.sumIntCells (RawNDArray.squareInt64 row) =
            (row.intView.l2NormSq : Int) :=
        RawNDArray.sumIntCells_squareInt64_eq_intView_l2NormSq row hSqStrict
      have hNormBound : row.intView.l2NormSq ≤ D * B * B := by
        have h :=
          RawNDArray.intView_l2NormSq_le_length_mul_linf_sq row B hLinf
        rw [hrowLen] at h
        exact h
      have hRowSq :
          (⟨[([D].natProd)],
              List.take [([D].natProd)].natProd
                (List.drop (i.val * [([D].natProd)].natProd)
                  (({ shape := [n, D], data := data } :
                      RawNDArray Int64).flattenRows.squareInt64).data)⟩ :
            RawNDArray Int64).sumIntCells =
            row.squareInt64.sumIntCells := by
        dsimp [row, block, RawNDArray.flattenRows, RawNDArray.reshape,
          RawNDArray.squareInt64]
        simp [List.natProd, List.map_take, List.map_drop]
      have hRowSqModel :
          (⟨[([D].natProd)],
              List.take [([D].natProd)].natProd
                (List.drop (i.val * [([D].natProd)].natProd)
                  (({ shape := [n, D], data := data } :
                      RawNDArray Int64).flattenRows.squareInt64).data)⟩ :
            RawNDArray Int64).sumIntCellsModel =
            row.squareInt64.sumIntCells := hRowSq
      constructor
      · rw [hRowSqModel, hSqSum]
        exact Int.natCast_nonneg _
      · rw [hRowSqModel, hSqSum, Int.toNat_natCast]
        have hDBB := hguard
        rw [hMaxAbs] at hDBB
        exact Nat.le_trans hNormBound hDBB

/-- Row-wise L2 clipping establishes a per-cell L∞ bound, provided the
    input rows satisfy the same overflow guards required by the flat
    `l2ClipInt64` proof and the vectorized row-norm calculation is in
    range. This packages the `mapRows` bridge so rule proofs do not need
    to reason about row extraction directly. -/
theorem RawNDArray.checkLinfLe_l2ClipRowsInt64
    (C : Nat) {x : RawNDArray Int64} {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner)
    (hvalid : x.Valid)
    (hsqBound : ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 x).data,
      0 ≤ m ∧ m.toNat ≤ 9223372036854775807)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hSqStrict : ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkLinfLe C (x.l2ClipRowsInt64 C) := by
  intro c hc
  rw [RawNDArray.l2ClipRowsInt64_eq_mapRows C hvalid hsqBound] at hc
  cases x with
  | mk shape data =>
      simp only at hshape
      subst shape
      simp only [RawNDArray.mapRows] at hc
      obtain ⟨rowOut, hrowOut, hcRow⟩ := List.mem_flatMap.mp hc
      obtain ⟨i, hrowEq⟩ := List.mem_ofFn.mp hrowOut
      subst hrowEq
      let rowIn : RawNDArray Int64 :=
        ⟨inner, List.take inner.natProd
          (List.drop (i.val * inner.natProd) data)⟩
      have hStrictRow : ∀ v ∈ rowIn.data, v.toInt.natAbs < 2 ^ 63 := by
        intro v hv
        exact hStrict v (List.mem_of_mem_drop (List.mem_of_mem_take hv))
      have hBCRow : ∀ v ∈ rowIn.data, v.toInt.natAbs * C < 2 ^ 63 := by
        intro v hv
        exact hBC v (List.mem_of_mem_drop (List.mem_of_mem_take hv))
      have hSqStrictRow :
          ∀ v ∈ rowIn.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63 := by
        intro v hv
        exact hSqStrict v (List.mem_of_mem_drop (List.mem_of_mem_take hv))
      exact RawNDArray.checkLinfLe_l2ClipInt64 C rowIn
        hStrictRow hBCRow hSqStrictRow hC c hcRow

/-- Row-wise L2 clipping establishes the squared-L2 row bound, under the
    same overflow/range preconditions as `checkLinfLe_l2ClipRowsInt64`.
    The statement is deliberately row-shaped so later rules can apply it
    to intermediate lattice arrays without duplicating the row bridge. -/
theorem RawNDArray.checkL2SqLe_l2ClipRowsInt64
    (C : Nat) {x : RawNDArray Int64} {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner)
    (hvalid : x.Valid)
    (hsqBound : ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 x).data,
      0 ≤ m ∧ m.toNat ≤ 9223372036854775807)
    (hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63)
    (hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63)
    (hSqStrict : ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs)
    {row : RawNDArray Int64}
    (hrow : row ∈ (x.l2ClipRowsInt64 C).splitAxis0) :
    RawNDArray.checkL2SqLe C row := by
  rw [RawNDArray.l2ClipRowsInt64_eq_mapRows C hvalid hsqBound] at hrow
  rw [RawNDArray.splitAxis0_mapRows_eq
    (RawNDArray.l2ClipInt64 C) x hvalid
    (fun r => RawNDArray.l2ClipInt64_shape C r)
    (fun shape data => RawNDArray.l2ClipInt64_data_length C ⟨shape, data⟩)] at hrow
  obtain ⟨rowIn, hrowIn, hrowEq⟩ := List.mem_map.mp hrow
  subst hrowEq
  have hStrictRow : ∀ v ∈ rowIn.data, v.toInt.natAbs < 2 ^ 63 := by
    intro v hv
    exact hStrict v (by
      cases x with
      | mk shape data =>
          simp only [RawNDArray.splitAxis0] at hrowIn
          cases shape with
          | nil => cases hrowIn
          | cons n' inner' =>
              obtain ⟨i, hi⟩ := List.mem_ofFn.mp hrowIn
              subst hi
              exact List.mem_of_mem_drop (List.mem_of_mem_take hv))
  have hBCRow : ∀ v ∈ rowIn.data, v.toInt.natAbs * C < 2 ^ 63 := by
    intro v hv
    exact hBC v (by
      cases x with
      | mk shape data =>
          simp only [RawNDArray.splitAxis0] at hrowIn
          cases shape with
          | nil => cases hrowIn
          | cons n' inner' =>
              obtain ⟨i, hi⟩ := List.mem_ofFn.mp hrowIn
              subst hi
              exact List.mem_of_mem_drop (List.mem_of_mem_take hv))
  have hSqStrictRow :
      ∀ v ∈ rowIn.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63 := by
    intro v hv
    exact hSqStrict v (by
      cases x with
      | mk shape data =>
          simp only [RawNDArray.splitAxis0] at hrowIn
          cases shape with
          | nil => cases hrowIn
          | cons n' inner' =>
              obtain ⟨i, hi⟩ := List.mem_ofFn.mp hrowIn
              subst hi
              exact List.mem_of_mem_drop (List.mem_of_mem_take hv))
  exact RawNDArray.checkL2SqLe_l2ClipInt64 C rowIn
    hStrictRow hBCRow hSqStrictRow hC

/-- Direct L∞ fact for the lattice normalize pipeline. The scaler's
    public range facts are premises; the final bound is discharged by
    the existing row-wise L2 clip proof. -/
theorem RawNDArray.checkLinfLe_l2NormalizeRowsInt64
    (C : Nat) {x : RawNDArray Int64} {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner)
    (hvalid : x.Valid)
    (hsqBound : ∀ m ∈
      (RawNDArray.rowL2SqSumsInt64 (x.l2ScaleRowsToRadiusInt64 C)).data,
        0 ≤ m ∧ m.toNat ≤ 9223372036854775807)
    (hBC : ∀ v ∈ (x.l2ScaleRowsToRadiusInt64 C).data,
      v.toInt.natAbs * C < 2 ^ 63)
    (hSqStrict : ∀ v ∈ (x.l2ScaleRowsToRadiusInt64 C).data,
      v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkLinfLe C (x.l2NormalizeRowsInt64 C) := by
  rw [RawNDArray.l2NormalizeRowsInt64]
  apply RawNDArray.checkLinfLe_l2ClipRowsInt64FloorSlack C
    (x := x.l2ScaleRowsToRadiusInt64 C) (n := n) (inner := inner)
  · rw [RawNDArray.l2ScaleRowsToRadiusInt64_shape, hshape]
  · exact RawNDArray.l2ScaleRowsToRadiusInt64_valid hvalid
  · exact hsqBound
  · exact hBC
  · exact hSqStrict
  · exact hC

/-- Direct row L2 fact for the lattice normalize pipeline, stated over
    raw `splitAxis0` rows. Privacy-term record bridges can connect
    `recordsAlongBottom` to this raw theorem without reopening the row
    extraction proof. -/
theorem RawNDArray.checkL2SqLe_l2NormalizeRowsInt64
    (C : Nat) {x : RawNDArray Int64} {n : Nat} {inner : List Nat}
    (hshape : x.shape = n :: inner)
    (hvalid : x.Valid)
    (hsqBound : ∀ m ∈
      (RawNDArray.rowL2SqSumsInt64 (x.l2ScaleRowsToRadiusInt64 C)).data,
        0 ≤ m ∧ m.toNat ≤ 9223372036854775807)
    (hBC : ∀ v ∈ (x.l2ScaleRowsToRadiusInt64 C).data,
      v.toInt.natAbs * C < 2 ^ 63)
    (hSqStrict : ∀ v ∈ (x.l2ScaleRowsToRadiusInt64 C).data,
      v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63)
    (hC : C ≤ Int64.maxValue.toInt.natAbs)
    {row : RawNDArray Int64}
    (hrow : row ∈ (x.l2NormalizeRowsInt64 C).splitAxis0) :
    RawNDArray.checkL2SqLe C row := by
  rw [RawNDArray.l2NormalizeRowsInt64] at hrow
  exact RawNDArray.checkL2SqLe_l2ClipRowsInt64FloorSlack C
    (x := x.l2ScaleRowsToRadiusInt64 C) (n := n) (inner := inner)
    (by rw [RawNDArray.l2ScaleRowsToRadiusInt64_shape, hshape])
    (RawNDArray.l2ScaleRowsToRadiusInt64_valid hvalid)
    hsqBound hBC hSqStrict hC hrow

private theorem RawNDArray.rank2_axis1_pos_of_mem
    {x : RawNDArray Int64} {n D : Nat}
    (hshape : x.shape = [n, D]) (hvalid : x.Valid)
    {v : Int64} (hv : v ∈ x.data) : 0 < D := by
  have hlen : x.data.length = n * D := by
    simpa [RawNDArray.Valid, hshape, List.natProd] using hvalid
  have hlenPos : 0 < x.data.length := List.length_pos_of_mem hv
  have hprodPos : 0 < n * D := by
    simpa [hlen] using hlenPos
  cases D with
  | zero =>
      simp at hprodPos
  | succ D =>
      exact Nat.succ_pos D

/-- Packaged L∞ fact for rank-2 integer-lattice normalize from an input
    whole-array L∞ declaration and public overflow guards. -/
theorem RawNDArray.checkLinfLe_l2NormalizeRowsInt64_of_rank2_linf
    (C B n D : Nat) {x : RawNDArray Int64}
    (hshape : x.shape = [n, D])
    (hvalid : x.Valid)
    (hLinf : RawNDArray.checkLinfLe B x)
    (hDBB : D * B * B ≤ Int64.maxValue.toInt.natAbs)
    (hBCGuard : B * C ≤ Int64.maxValue.toInt.natAbs)
    (hDCC : D * C * C ≤ Int64.maxValue.toInt.natAbs)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    RawNDArray.checkLinfLe C (x.l2NormalizeRowsInt64 C) := by
  have hMaxLt : Int64.maxValue.toInt.natAbs < 2 ^ 63 := by decide
  have hshapeCons : x.shape = n :: [D] := by simpa using hshape
  have hInputRows :
      ∀ row ∈ x.splitAxis0, ∀ v ∈ row.data, v.toInt.natAbs ≤ B :=
    RawNDArray.checkLinfLe_rows_of_splitAxis0 hLinf
  have hSqBound :
      ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 x).data,
        0 ≤ m ∧ m.toNat ≤ 9223372036854775807 :=
    RawNDArray.rowL2SqSumsInt64_bound_of_split_linf_rank2
      x hshape hvalid hInputRows hDBB
  have hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63 := by
    intro v hv
    have hcell : v.toInt.natAbs ≤ B := hLinf v hv
    by_cases hB : B = 0
    · rw [hB] at hcell
      exact Nat.lt_of_le_of_lt hcell (by norm_num)
    · have hBpos : 1 ≤ B := Nat.succ_le_of_lt (Nat.pos_of_ne_zero hB)
      have hDpos : 1 ≤ D :=
        RawNDArray.rank2_axis1_pos_of_mem hshape hvalid hv
      have hB_le_BB : B ≤ B * B := by
        nth_rewrite 1 [← Nat.mul_one B]
        exact Nat.mul_le_mul_left B hBpos
      have hBB_le_DBB : B * B ≤ D * B * B := by
        exact Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_left _ hDpos)
      exact Nat.lt_of_le_of_lt
        (Nat.le_trans hcell (Nat.le_trans hB_le_BB
          (Nat.le_trans hBB_le_DBB hDBB))) hMaxLt
  have hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63 := by
    intro v hv
    exact Nat.lt_of_le_of_lt
      (Nat.le_trans (Nat.mul_le_mul_right C (hLinf v hv)) hBCGuard)
      hMaxLt
  have hSqStrict :
      ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63 := by
    intro v hv
    have hcell : v.toInt.natAbs ≤ B := hLinf v hv
    have hDpos : 1 ≤ D :=
      RawNDArray.rank2_axis1_pos_of_mem hshape hvalid hv
    have hsq : v.toInt.natAbs * v.toInt.natAbs ≤ B * B :=
      Nat.mul_le_mul hcell hcell
    have hBB_le_DBB : B * B ≤ D * B * B := by
      exact Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_left _ hDpos)
    exact Nat.lt_of_le_of_lt
      (Nat.le_trans hsq (Nat.le_trans hBB_le_DBB hDBB)) hMaxLt
  have hScaleLinf : RawNDArray.checkLinfLe C (x.l2ScaleRowsToRadiusInt64 C) :=
    RawNDArray.checkLinfLe_l2ScaleRowsToRadiusInt64
      C hshapeCons hvalid hSqBound hStrict hBC hSqStrict hC
  have hScaleShape : (x.l2ScaleRowsToRadiusInt64 C).shape = [n, D] := by
    rw [RawNDArray.l2ScaleRowsToRadiusInt64_shape, hshape]
  have hScaleValid : (x.l2ScaleRowsToRadiusInt64 C).Valid :=
    RawNDArray.l2ScaleRowsToRadiusInt64_valid hvalid
  have hScaleRows :
      ∀ row ∈ (x.l2ScaleRowsToRadiusInt64 C).splitAxis0,
        ∀ v ∈ row.data, v.toInt.natAbs ≤ C :=
    RawNDArray.checkLinfLe_rows_of_splitAxis0 hScaleLinf
  have hSqBoundScale :
      ∀ m ∈
        (RawNDArray.rowL2SqSumsInt64 (x.l2ScaleRowsToRadiusInt64 C)).data,
          0 ≤ m ∧ m.toNat ≤ 9223372036854775807 :=
    RawNDArray.rowL2SqSumsInt64_bound_of_split_linf_rank2
      (x.l2ScaleRowsToRadiusInt64 C) hScaleShape hScaleValid
      hScaleRows hDCC
  have hBCScale :
      ∀ v ∈ (x.l2ScaleRowsToRadiusInt64 C).data,
        v.toInt.natAbs * C < 2 ^ 63 := by
    intro v hv
    have hcell : v.toInt.natAbs ≤ C := hScaleLinf v hv
    have hDpos : 1 ≤ D :=
      RawNDArray.rank2_axis1_pos_of_mem hScaleShape hScaleValid hv
    have hcc : v.toInt.natAbs * C ≤ C * C :=
      Nat.mul_le_mul_right C hcell
    have hCC_le_DCC : C * C ≤ D * C * C := by
      exact Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_left _ hDpos)
    exact Nat.lt_of_le_of_lt
      (Nat.le_trans hcc (Nat.le_trans hCC_le_DCC hDCC)) hMaxLt
  have hSqStrictScale :
      ∀ v ∈ (x.l2ScaleRowsToRadiusInt64 C).data,
        v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63 := by
    intro v hv
    have hcell : v.toInt.natAbs ≤ C := hScaleLinf v hv
    have hDpos : 1 ≤ D :=
      RawNDArray.rank2_axis1_pos_of_mem hScaleShape hScaleValid hv
    have hsq : v.toInt.natAbs * v.toInt.natAbs ≤ C * C :=
      Nat.mul_le_mul hcell hcell
    have hCC_le_DCC : C * C ≤ D * C * C := by
      exact Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_left _ hDpos)
    exact Nat.lt_of_le_of_lt
      (Nat.le_trans hsq (Nat.le_trans hCC_le_DCC hDCC)) hMaxLt
  exact RawNDArray.checkLinfLe_l2NormalizeRowsInt64
    C hshapeCons hvalid hSqBoundScale hBCScale hSqStrictScale hC

theorem RawNDArray.l2NormalizeRowsInt64_splitAxis0_eq_map_of_rank2_linf
    (C B n D : Nat) {x : RawNDArray Int64}
    (hshape : x.shape = [n, D])
    (hvalid : x.Valid)
    (hLinf : RawNDArray.checkLinfLe B x)
    (hDBB : D * B * B ≤ Int64.maxValue.toInt.natAbs)
    (hBCGuard : B * C ≤ Int64.maxValue.toInt.natAbs)
    (hDCC : D * C * C ≤ Int64.maxValue.toInt.natAbs)
    (hC : C ≤ Int64.maxValue.toInt.natAbs) :
    (x.l2NormalizeRowsInt64 C).splitAxis0 =
      x.splitAxis0.map
        (fun row =>
          (row.l2ScaleToRadiusInt64NativeDenom C).l2ClipInt64FloorSlack C [D].natProd) := by
  have hMaxLt : Int64.maxValue.toInt.natAbs < 2 ^ 63 := by decide
  have hshapeCons : x.shape = n :: [D] := by simpa using hshape
  have hInputRows :
      ∀ row ∈ x.splitAxis0, ∀ v ∈ row.data, v.toInt.natAbs ≤ B :=
    RawNDArray.checkLinfLe_rows_of_splitAxis0 hLinf
  have hSqBound :
      ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 x).data,
        0 ≤ m ∧ m.toNat ≤ 9223372036854775807 :=
    RawNDArray.rowL2SqSumsInt64_bound_of_split_linf_rank2
      x hshape hvalid hInputRows hDBB
  have hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63 := by
    intro v hv
    have hcell : v.toInt.natAbs ≤ B := hLinf v hv
    by_cases hB : B = 0
    · rw [hB] at hcell
      exact Nat.lt_of_le_of_lt hcell (by norm_num)
    · have hBpos : 1 ≤ B := Nat.succ_le_of_lt (Nat.pos_of_ne_zero hB)
      have hDpos : 1 ≤ D :=
        RawNDArray.rank2_axis1_pos_of_mem hshape hvalid hv
      have hB_le_BB : B ≤ B * B := by
        nth_rewrite 1 [← Nat.mul_one B]
        exact Nat.mul_le_mul_left B hBpos
      have hBB_le_DBB : B * B ≤ D * B * B := by
        exact Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_left _ hDpos)
      exact Nat.lt_of_le_of_lt
        (Nat.le_trans hcell (Nat.le_trans hB_le_BB
          (Nat.le_trans hBB_le_DBB hDBB))) hMaxLt
  have hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63 := by
    intro v hv
    exact Nat.lt_of_le_of_lt
      (Nat.le_trans (Nat.mul_le_mul_right C (hLinf v hv)) hBCGuard)
      hMaxLt
  have hSqStrict :
      ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63 := by
    intro v hv
    have hcell : v.toInt.natAbs ≤ B := hLinf v hv
    have hDpos : 1 ≤ D :=
      RawNDArray.rank2_axis1_pos_of_mem hshape hvalid hv
    have hsq : v.toInt.natAbs * v.toInt.natAbs ≤ B * B :=
      Nat.mul_le_mul hcell hcell
    have hBB_le_DBB : B * B ≤ D * B * B := by
      exact Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_left _ hDpos)
    exact Nat.lt_of_le_of_lt
      (Nat.le_trans hsq (Nat.le_trans hBB_le_DBB hDBB)) hMaxLt
  have hScaleLinf : RawNDArray.checkLinfLe C (x.l2ScaleRowsToRadiusInt64 C) :=
    RawNDArray.checkLinfLe_l2ScaleRowsToRadiusInt64
      C hshapeCons hvalid hSqBound hStrict hBC hSqStrict hC
  have hScaleShape : (x.l2ScaleRowsToRadiusInt64 C).shape = [n, D] := by
    rw [RawNDArray.l2ScaleRowsToRadiusInt64_shape, hshape]
  have hScaleValid : (x.l2ScaleRowsToRadiusInt64 C).Valid :=
    RawNDArray.l2ScaleRowsToRadiusInt64_valid hvalid
  have hScaleRows :
      ∀ row ∈ (x.l2ScaleRowsToRadiusInt64 C).splitAxis0,
        ∀ v ∈ row.data, v.toInt.natAbs ≤ C :=
    RawNDArray.checkLinfLe_rows_of_splitAxis0 hScaleLinf
  have hSqBoundScale :
      ∀ m ∈
        (RawNDArray.rowL2SqSumsInt64 (x.l2ScaleRowsToRadiusInt64 C)).data,
          0 ≤ m ∧ m.toNat ≤ 9223372036854775807 :=
    RawNDArray.rowL2SqSumsInt64_bound_of_split_linf_rank2
      (x.l2ScaleRowsToRadiusInt64 C) hScaleShape hScaleValid
      hScaleRows hDCC
  exact RawNDArray.l2NormalizeRowsInt64_splitAxis0_eq_map
    C x hshapeCons hvalid hSqBound hSqBoundScale

/-- Packaged row-L2 fact for rank-2 integer-lattice normalize from an
    input whole-array L∞ declaration and public overflow guards. -/
theorem RawNDArray.checkL2SqLe_l2NormalizeRowsInt64_of_rank2_linf
    (C B n D : Nat) {x : RawNDArray Int64}
    (hshape : x.shape = [n, D])
    (hvalid : x.Valid)
    (hLinf : RawNDArray.checkLinfLe B x)
    (hDBB : D * B * B ≤ Int64.maxValue.toInt.natAbs)
    (hBCGuard : B * C ≤ Int64.maxValue.toInt.natAbs)
    (hDCC : D * C * C ≤ Int64.maxValue.toInt.natAbs)
    (hC : C ≤ Int64.maxValue.toInt.natAbs)
    {row : RawNDArray Int64}
    (hrow : row ∈ (x.l2NormalizeRowsInt64 C).splitAxis0) :
    RawNDArray.checkL2SqLe C row := by
  have hMaxLt : Int64.maxValue.toInt.natAbs < 2 ^ 63 := by decide
  have hshapeCons : x.shape = n :: [D] := by simpa using hshape
  have hInputRows :
      ∀ row ∈ x.splitAxis0, ∀ v ∈ row.data, v.toInt.natAbs ≤ B :=
    RawNDArray.checkLinfLe_rows_of_splitAxis0 hLinf
  have hSqBound :
      ∀ m ∈ (RawNDArray.rowL2SqSumsInt64 x).data,
        0 ≤ m ∧ m.toNat ≤ 9223372036854775807 :=
    RawNDArray.rowL2SqSumsInt64_bound_of_split_linf_rank2
      x hshape hvalid hInputRows hDBB
  have hStrict : ∀ v ∈ x.data, v.toInt.natAbs < 2 ^ 63 := by
    intro v hv
    have hcell : v.toInt.natAbs ≤ B := hLinf v hv
    by_cases hB : B = 0
    · rw [hB] at hcell
      exact Nat.lt_of_le_of_lt hcell (by norm_num)
    · have hBpos : 1 ≤ B := Nat.succ_le_of_lt (Nat.pos_of_ne_zero hB)
      have hDpos : 1 ≤ D :=
        RawNDArray.rank2_axis1_pos_of_mem hshape hvalid hv
      have hB_le_BB : B ≤ B * B := by
        nth_rewrite 1 [← Nat.mul_one B]
        exact Nat.mul_le_mul_left B hBpos
      have hBB_le_DBB : B * B ≤ D * B * B := by
        exact Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_left _ hDpos)
      exact Nat.lt_of_le_of_lt
        (Nat.le_trans hcell (Nat.le_trans hB_le_BB
          (Nat.le_trans hBB_le_DBB hDBB))) hMaxLt
  have hBC : ∀ v ∈ x.data, v.toInt.natAbs * C < 2 ^ 63 := by
    intro v hv
    exact Nat.lt_of_le_of_lt
      (Nat.le_trans (Nat.mul_le_mul_right C (hLinf v hv)) hBCGuard)
      hMaxLt
  have hSqStrict :
      ∀ v ∈ x.data, v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63 := by
    intro v hv
    have hcell : v.toInt.natAbs ≤ B := hLinf v hv
    have hDpos : 1 ≤ D :=
      RawNDArray.rank2_axis1_pos_of_mem hshape hvalid hv
    have hsq : v.toInt.natAbs * v.toInt.natAbs ≤ B * B :=
      Nat.mul_le_mul hcell hcell
    have hBB_le_DBB : B * B ≤ D * B * B := by
      exact Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_left _ hDpos)
    exact Nat.lt_of_le_of_lt
      (Nat.le_trans hsq (Nat.le_trans hBB_le_DBB hDBB)) hMaxLt
  have hScaleLinf : RawNDArray.checkLinfLe C (x.l2ScaleRowsToRadiusInt64 C) :=
    RawNDArray.checkLinfLe_l2ScaleRowsToRadiusInt64
      C hshapeCons hvalid hSqBound hStrict hBC hSqStrict hC
  have hScaleShape : (x.l2ScaleRowsToRadiusInt64 C).shape = [n, D] := by
    rw [RawNDArray.l2ScaleRowsToRadiusInt64_shape, hshape]
  have hScaleValid : (x.l2ScaleRowsToRadiusInt64 C).Valid :=
    RawNDArray.l2ScaleRowsToRadiusInt64_valid hvalid
  have hScaleRows :
      ∀ row ∈ (x.l2ScaleRowsToRadiusInt64 C).splitAxis0,
        ∀ v ∈ row.data, v.toInt.natAbs ≤ C :=
    RawNDArray.checkLinfLe_rows_of_splitAxis0 hScaleLinf
  have hSqBoundScale :
      ∀ m ∈
        (RawNDArray.rowL2SqSumsInt64 (x.l2ScaleRowsToRadiusInt64 C)).data,
          0 ≤ m ∧ m.toNat ≤ 9223372036854775807 :=
    RawNDArray.rowL2SqSumsInt64_bound_of_split_linf_rank2
      (x.l2ScaleRowsToRadiusInt64 C) hScaleShape hScaleValid
      hScaleRows hDCC
  have hBCScale :
      ∀ v ∈ (x.l2ScaleRowsToRadiusInt64 C).data,
        v.toInt.natAbs * C < 2 ^ 63 := by
    intro v hv
    have hcell : v.toInt.natAbs ≤ C := hScaleLinf v hv
    have hDpos : 1 ≤ D :=
      RawNDArray.rank2_axis1_pos_of_mem hScaleShape hScaleValid hv
    have hcc : v.toInt.natAbs * C ≤ C * C :=
      Nat.mul_le_mul_right C hcell
    have hCC_le_DCC : C * C ≤ D * C * C := by
      exact Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_left _ hDpos)
    exact Nat.lt_of_le_of_lt
      (Nat.le_trans hcc (Nat.le_trans hCC_le_DCC hDCC)) hMaxLt
  have hSqStrictScale :
      ∀ v ∈ (x.l2ScaleRowsToRadiusInt64 C).data,
        v.toInt.natAbs * v.toInt.natAbs < 2 ^ 63 := by
    intro v hv
    have hcell : v.toInt.natAbs ≤ C := hScaleLinf v hv
    have hDpos : 1 ≤ D :=
      RawNDArray.rank2_axis1_pos_of_mem hScaleShape hScaleValid hv
    have hsq : v.toInt.natAbs * v.toInt.natAbs ≤ C * C :=
      Nat.mul_le_mul hcell hcell
    have hCC_le_DCC : C * C ≤ D * C * C := by
      exact Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_left _ hDpos)
    exact Nat.lt_of_le_of_lt
      (Nat.le_trans hsq (Nat.le_trans hCC_le_DCC hDCC)) hMaxLt
  exact RawNDArray.checkL2SqLe_l2NormalizeRowsInt64
    C hshapeCons hvalid hSqBoundScale hBCScale hSqStrictScale hC hrow

end PrivJail
