module

public import ML2BCOLean.ConvexBall
public import ML2BCOLean.Channel
public import Mathlib.Analysis.InnerProductSpace.Orthogonal
public import Mathlib.Analysis.InnerProductSpace.PiL2

@[expose] public section

/-!
# Orthogonal Sign-Row Frame, Truncated Dual Cap & Block Losses

Formalizes Section 3.1.1–3.1.2 (Eqs. (10)–(15) and Lemma 7 Geometry):
- Consecutive balanced block schedule `blockOf` of lengths `⌊T/m⌋` or `⌈T/m⌉`
- Recursive deterministic orthonormal frame `frameAxis`, `frameBasis`, `frameProj` from sign rows
  `σ : SignRows d m`, preserving exact prefix-only dependence
- Single comparator `comparatorPoint` `x_* ∈ UnitBall d` and tail projections `xTail`
- Truncated dual ball `dualCap` and its support function `capSupport`
- Normalized actual loss `actualNormLoss` `F_i` and null loss `nullNormLoss` `F_i^0`
- Lemma 7 (Geometry): convexity, `2/α_i`-Lipschitzness, range `[0, 2/α_i]`, `F_i(x_*) = 0`,
  discrepancy characterization `eq:switch` and `eq:margin`, and radial masking at `5 α_i`
- Truncated feature map `featureVec` `v_i` with `‖v_i‖ ≤ 5`, `eq:affine`, and `eq:localflip`
- Realized loss sequences `realizedLoss`: convex, `[0, 1]`-valued, `1/8`-Lipschitz, common
  minimizer `x_*`, and exact realized regret formula
-/

namespace ML2BCO

open MeasureTheory Set

section BlockSchedule

/-- Consecutive balanced assignment of rounds `t ∈ Fin T` to `m` blocks (`1 ≤ m ≤ T`),
with the first `T % m` blocks having length `T / m + 1` and the rest having length `T / m`. -/
def blockOf (m T : ℕ) (hm : 1 ≤ m) (hmT : m ≤ T) (t : Fin T) : Fin m :=
  let q := T / m
  let r := T % m
  if h : t.1 < r * (q + 1) then
    ⟨t.1 / (q + 1), by
      have hr : r < m := Nat.mod_lt T (by omega)
      have hdiv : t.1 / (q + 1) < r := Nat.div_lt_of_lt_mul (by rwa [mul_comm])
      exact lt_trans hdiv hr⟩
  else
    ⟨r + (t.1 - r * (q + 1)) / q, by
      have hq : 0 < q := Nat.div_pos hmT (by omega)
      have hdiv_mod : m * q + r = T := Nat.div_add_mod T m
      have hr_le : r ≤ m := le_of_lt (Nat.mod_lt T (by omega))
      have hsub : t.1 - r * (q + 1) < q * (m - r) := by
        have ht : t.1 < T := t.2
        have hge : r * (q + 1) ≤ t.1 := Nat.le_of_not_lt h
        have hmul : r * (q + 1) + (m - r) * q = T := by
          have : r * q + (m - r) * q = m * q := by
            rw [← Nat.add_mul, Nat.add_sub_cancel' hr_le]
          linarith
        have hmul' : r * (q + 1) + q * (m - r) = T := by rw [mul_comm q (m - r)]; exact hmul
        omega
      have hdiv : (t.1 - r * (q + 1)) / q < m - r := Nat.div_lt_of_lt_mul hsub
      omega⟩

/-- The block assignment `blockOf` is monotone (consecutive blocks). -/
lemma blockOf_mono (m T : ℕ) (hm : 1 ≤ m) (hmT : m ≤ T) {t₁ t₂ : Fin T} (h : t₁ ≤ t₂) :
    blockOf m T hm hmT t₁ ≤ blockOf m T hm hmT t₂ := by
  change (blockOf m T hm hmT t₁).1 ≤ (blockOf m T hm hmT t₂).1
  unfold blockOf
  dsimp only
  set q := T / m
  set r := T % m
  have h12 : t₁.1 ≤ t₂.1 := h
  split_ifs with h1 h2 h2
  · exact Nat.div_le_div_right h12
  · have hr_lt : t₁.1 / (q + 1) < r := Nat.div_lt_of_lt_mul (by rwa [mul_comm])
    exact le_of_lt (lt_of_lt_of_le hr_lt (Nat.le_add_right r _))
  · exfalso; omega
  · exact Nat.add_le_add_left (Nat.div_le_div_right (Nat.sub_le_sub_right h12 _)) r

/-- Every block `i` has at most `T / m + 1` rounds, and in particular at most `2 * T / m`
when `m ≤ T`. -/
lemma card_rounds_in_block_le (m T : ℕ) (hm : 1 ≤ m) (hmT : m ≤ T) (i : Fin m) :
    ((Finset.univ.filter fun t : Fin T => blockOf m T hm hmT t = i).card : ℝ) ≤
      2 * (T : ℝ) / (m : ℝ) := by
  set q := T / m
  set r := T % m
  have hq_pos : 1 ≤ q := Nat.div_pos hmT (by omega)
  have hcard_nat : (Finset.univ.filter fun t : Fin T => blockOf m T hm hmT t = i).card ≤ q + 1 := by
    by_cases hi : i.1 < r
    · have hsub : (Finset.univ.filter fun t : Fin T => blockOf m T hm hmT t = i).image Fin.val ⊆
          Finset.Ico (i.1 * (q + 1)) ((i.1 + 1) * (q + 1)) := by
        intro x hx
        rcases Finset.mem_image.mp hx with ⟨t, ht, rfl⟩
        have hbl : blockOf m T hm hmT t = i := (Finset.mem_filter.mp ht).2
        have hbl_val : (blockOf m T hm hmT t).1 = i.1 := congrArg Fin.val hbl
        unfold blockOf at hbl_val
        dsimp only at hbl_val
        split_ifs at hbl_val with hlt
        · dsimp only at hbl_val
          change t.1 / (q + 1) = i.1 at hbl_val
          rw [Finset.mem_Ico]
          have hq1 : 0 < q + 1 := Nat.succ_pos _
          constructor
          · rw [← hbl_val]; exact Nat.div_mul_le_self t.1 (q + 1)
          · have hlt2 : t.1 < (t.1 / (q + 1) + 1) * (q + 1) := by
              have := Nat.lt_div_mul_add (a := t.1) (b := q + 1) hq1
              linarith
            rwa [hbl_val] at hlt2
        · dsimp only at hbl_val
          change r + (t.1 - r * (q + 1)) / q = i.1 at hbl_val
          have : r ≤ i.1 := by rw [← hbl_val]; exact Nat.le_add_right _ _
          omega
      have hcard_eq : (Finset.univ.filter fun t : Fin T => blockOf m T hm hmT t = i).card =
          ((Finset.univ.filter fun t : Fin T => blockOf m T hm hmT t = i).image Fin.val).card :=
        (Finset.card_image_of_injective _ Fin.val_injective).symm
      rw [hcard_eq]
      calc ((Finset.univ.filter fun t : Fin T => blockOf m T hm hmT t = i).image Fin.val).card
          ≤ (Finset.Ico (i.1 * (q + 1)) ((i.1 + 1) * (q + 1))).card := Finset.card_le_card hsub
        _ = (i.1 + 1) * (q + 1) - i.1 * (q + 1) := Nat.card_Ico _ _
        _ = q + 1 := by rw [Nat.succ_mul, Nat.add_sub_cancel_left]
    · have hge_r : r ≤ i.1 := Nat.le_of_not_lt hi
      have hsub : (Finset.univ.filter fun t : Fin T => blockOf m T hm hmT t = i).image Fin.val ⊆
          Finset.Ico (r * (q + 1) + (i.1 - r) * q) (r * (q + 1) + (i.1 - r + 1) * q) := by
        intro x hx
        rcases Finset.mem_image.mp hx with ⟨t, ht, rfl⟩
        have hbl : blockOf m T hm hmT t = i := (Finset.mem_filter.mp ht).2
        have hbl_val : (blockOf m T hm hmT t).1 = i.1 := congrArg Fin.val hbl
        unfold blockOf at hbl_val
        dsimp only at hbl_val
        split_ifs at hbl_val with hlt
        · dsimp only at hbl_val
          change t.1 / (q + 1) = i.1 at hbl_val
          have : t.1 / (q + 1) < r := Nat.div_lt_of_lt_mul (by rwa [mul_comm])
          omega
        · dsimp only at hbl_val
          change r + (t.1 - r * (q + 1)) / q = i.1 at hbl_val
          rw [Finset.mem_Ico]
          have hge : r * (q + 1) ≤ t.1 := Nat.le_of_not_lt hlt
          have hdiv_eq : (t.1 - r * (q + 1)) / q = i.1 - r := by omega
          constructor
          · have h1 := Nat.div_mul_le_self (t.1 - r * (q + 1)) q
            rw [hdiv_eq] at h1
            omega
          · have h2 := Nat.lt_div_mul_add (a := t.1 - r * (q + 1)) (b := q) (by omega)
            rw [hdiv_eq] at h2
            have : (i.1 - r + 1) * q = (i.1 - r) * q + q := by ring
            omega
      have hcard_eq : (Finset.univ.filter fun t : Fin T => blockOf m T hm hmT t = i).card =
          ((Finset.univ.filter fun t : Fin T => blockOf m T hm hmT t = i).image Fin.val).card :=
        (Finset.card_image_of_injective _ Fin.val_injective).symm
      rw [hcard_eq]
      calc ((Finset.univ.filter fun t : Fin T => blockOf m T hm hmT t = i).image Fin.val).card
          ≤ (Finset.Ico (r * (q + 1) + (i.1 - r) * q)
              (r * (q + 1) + (i.1 - r + 1) * q)).card := Finset.card_le_card hsub
        _ = (r * (q + 1) + (i.1 - r + 1) * q) - (r * (q + 1) + (i.1 - r) * q) := Nat.card_Ico _ _
        _ = q := by
            have : (i.1 - r + 1) * q = (i.1 - r) * q + q := by ring
            omega
        _ ≤ q + 1 := Nat.le_succ q
  have h2q : q + 1 ≤ 2 * q := by omega
  have hqm : m * q ≤ T := Nat.mul_div_le T m
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 0 < m)
  rw [le_div_iff₀ hm_pos]
  have hnat : (Finset.univ.filter fun t : Fin T => blockOf m T hm hmT t = i).card * m ≤ 2 * T := by
    calc (Finset.univ.filter fun t : Fin T => blockOf m T hm hmT t = i).card * m
        ≤ (2 * q) * m := Nat.mul_le_mul_right m (le_trans hcard_nat h2q)
      _ = 2 * (m * q) := by ring
      _ ≤ 2 * T := Nat.mul_le_mul_left 2 hqm
  exact_mod_cast hnat

end BlockSchedule

section SignFrame

/-- Squared norm of a linear combination of orthonormal vectors equals sum of squared coefficients. -/
lemma orthonormal_norm_sq_sum {d : ℕ} {ι : Type*} [Fintype ι]
    {v : ι → EuclideanSpace ℝ (Fin d)} (hv : Orthonormal ℝ v) (c : ι → ℝ) :
    ‖∑ i : ι, c i • v i‖ ^ 2 = ∑ i : ι, c i ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, sum_inner]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [inner_sum, Finset.sum_eq_single i]
  · rw [real_inner_smul_left, real_inner_smul_right, real_inner_self_eq_norm_sq,
      hv.1 i, one_pow, mul_one, sq]
  · intro j _ hne
    rw [real_inner_smul_left, real_inner_smul_right, hv.2 hne.symm, mul_zero, mul_zero]
  · intro hi; exact absurd (Finset.mem_univ i) hi

/-- The finite type of sign rows `σ_i ∈ {-1, +1}^{d - i}` for `i ∈ Fin m`. -/
abbrev SignRows (d m : ℕ) : Type :=
  ∀ i : Fin m, Fin (d - i.1) → Bool

/-- Convert a Boolean sign to `±1 ∈ ℝ`. -/
def signVal (b : Bool) : ℝ := if b then 1 else -1

lemma signVal_sq (b : Bool) : signVal b ^ 2 = 1 := by
  cases b <;> norm_num [signVal]

lemma abs_signVal (b : Bool) : |signVal b| = 1 := by
  cases b <;> norm_num [signVal]

lemma signVal_not (b : Bool) : signVal (!b) = -signVal b := by
  cases b <;> norm_num [signVal]

lemma signVal_sub_not (b : Bool) : signVal b - signVal (!b) = 2 * signVal b := by
  cases b <;> norm_num [signVal]

/-- Flip coordinate `l` of sign row `i`. -/
def flipSignRow {d m : ℕ} (σ : SignRows d m) (i : Fin m) (l : Fin (d - i.1)) : SignRows d m :=
  fun j k =>
    if h : j = i then
      let k' : Fin (d - i.1) := h ▸ k
      if k' = l then !(σ j k) else σ j k
    else
      σ j k

lemma flipSignRow_involutive {d m : ℕ} (σ : SignRows d m) (i : Fin m) (l : Fin (d - i.1)) :
    flipSignRow (flipSignRow σ i l) i l = σ := by
  funext j k
  unfold flipSignRow
  by_cases h : j = i
  · subst h
    simp only [↓reduceDIte]
    split_ifs <;> simp
  · simp [h]

lemma flipSignRow_ne {d m : ℕ} (σ : SignRows d m) (i : Fin m) (l : Fin (d - i.1))
    {j : Fin m} (hj : j ≠ i) : flipSignRow σ i l j = σ j := by
  funext k
  unfold flipSignRow
  simp [hj]

lemma flipSignRow_same_eq {d m : ℕ} (σ : SignRows d m) (i : Fin m) (l : Fin (d - i.1)) :
    flipSignRow σ i l i l = !(σ i l) := by
  unfold flipSignRow
  simp

lemma flipSignRow_same_ne {d m : ℕ} (σ : SignRows d m) (i : Fin m) (l k : Fin (d - i.1))
    (hk : k ≠ l) : flipSignRow σ i l i k = σ i k := by
  unfold flipSignRow
  simp [hk]

lemma orthoComplement_finrank {d k : ℕ} (hk : k ≤ d)
    {v : Fin k → EuclideanSpace ℝ (Fin d)} (hv : Orthonormal ℝ v) :
    Module.finrank ℝ (Submodule.span ℝ (Set.range v))ᗮ = d - k := by
  have hfin_S : Module.finrank ℝ (Submodule.span ℝ (Set.range v)) = k := by
    rw [finrank_span_eq_card hv.linearIndependent, Fintype.card_fin]
  have hadd := Submodule.finrank_add_finrank_orthogonal (Submodule.span ℝ (Set.range v))
  have htot : Module.finrank ℝ (EuclideanSpace ℝ (Fin d)) = d := by simp
  omega

/-- Deterministic orthonormal basis of `span(range v)ᗮ` indexed by `Fin (d - k)`. -/
noncomputable def orthoComplementONB {d k : ℕ} (hk : k ≤ d)
    (v : Fin k → EuclideanSpace ℝ (Fin d)) (hv : Orthonormal ℝ v) :
    OrthonormalBasis (Fin (d - k)) ℝ (Submodule.span ℝ (Set.range v))ᗮ :=
  (stdOrthonormalBasis ℝ (Submodule.span ℝ (Set.range v))ᗮ).reindex
    (finCongr (orthoComplement_finrank hk hv))

/-- Coerced vectors of `orthoComplementONB` in `EuclideanSpace ℝ (Fin d)`. -/
noncomputable def orthoComplementBasis {d k : ℕ} (hk : k ≤ d)
    (v : Fin k → EuclideanSpace ℝ (Fin d)) (hv : Orthonormal ℝ v) :
    Fin (d - k) → EuclideanSpace ℝ (Fin d) :=
  fun l => ((orthoComplementONB hk v hv) l : EuclideanSpace ℝ (Fin d))

lemma orthoComplementBasis_orthonormal {d k : ℕ} (hk : k ≤ d)
    (v : Fin k → EuclideanSpace ℝ (Fin d)) (hv : Orthonormal ℝ v) :
    Orthonormal ℝ (orthoComplementBasis hk v hv) := by
  unfold orthoComplementBasis
  constructor
  · intro l
    exact (orthoComplementONB hk v hv).orthonormal.1 l
  · intro l₁ l₂ hne
    exact (orthoComplementONB hk v hv).orthonormal.2 hne

lemma orthoComplementBasis_mem_orth {d k : ℕ} (hk : k ≤ d)
    (v : Fin k → EuclideanSpace ℝ (Fin d)) (hv : Orthonormal ℝ v)
    (l : Fin (d - k)) (j : Fin k) :
    inner ℝ (v j) (orthoComplementBasis hk v hv l) = 0 := by
  have hmem := ((orthoComplementONB hk v hv) l).2
  rw [Submodule.mem_orthogonal] at hmem
  exact hmem (v j) (Submodule.subset_span ⟨j, rfl⟩)

lemma orthoComplementBasis_parseval {d k : ℕ} (hk : k ≤ d)
    (v : Fin k → EuclideanSpace ℝ (Fin d)) (hv : Orthonormal ℝ v)
    (y : EuclideanSpace ℝ (Fin d)) :
    y - (∑ j : Fin k, inner ℝ (v j) y • v j) =
      ∑ l : Fin (d - k), inner ℝ (orthoComplementBasis hk v hv l) y •
        orthoComplementBasis hk v hv l := by
  set S : Submodule ℝ (EuclideanSpace ℝ (Fin d)) := Submodule.span ℝ (Set.range v)
  set b := orthoComplementONB hk v hv
  set w : EuclideanSpace ℝ (Fin d) := y - ∑ j : Fin k, inner ℝ (v j) y • v j
  have hw_mem : w ∈ Sᗮ := by
    rw [Submodule.mem_orthogonal]
    intro u hu
    refine Submodule.span_induction ?_ ?_ ?_ ?_ hu
    · rintro _ ⟨j, rfl⟩
      dsimp [w]
      rw [inner_sub_right, inner_sum]
      have hsum : ∑ j' : Fin k, inner ℝ (v j) (inner ℝ (v j') y • v j') = inner ℝ (v j) y := by
        rw [Finset.sum_eq_single j]
        · rw [real_inner_smul_right, real_inner_self_eq_norm_sq, hv.1 j, one_pow, mul_one]
        · intro j' _ hne
          rw [real_inner_smul_right, hv.2 hne.symm, mul_zero]
        · intro hj; exact absurd (Finset.mem_univ j) hj
      rw [hsum, sub_self]
    · simp
    · intro x₁ x₂ _ _ h₁ h₂; rw [inner_add_left, h₁, h₂, add_zero]
    · intro c x _ hx; rw [real_inner_smul_left, hx, mul_zero]
  have hrepr := b.sum_repr ⟨w, hw_mem⟩
  have hcoe : w = ∑ l : Fin (d - k), inner ℝ (b l : EuclideanSpace ℝ (Fin d)) w •
      (b l : EuclideanSpace ℝ (Fin d)) := by
    have h1 := congrArg Subtype.val hrepr
    simpa [b.repr_apply_apply, AddSubmonoidClass.coe_finsetSum] using h1.symm
  rw [hcoe]
  refine Finset.sum_congr rfl fun l _ => ?_
  have horth : inner ℝ (b l : EuclideanSpace ℝ (Fin d)) (∑ j : Fin k, inner ℝ (v j) y • v j) = 0 := by
    rw [inner_sum]
    apply Finset.sum_eq_zero
    intro j _
    rw [real_inner_smul_right, real_inner_comm (v j) (b l : EuclideanSpace ℝ (Fin d))]
    have hm := (b l).2
    rw [Submodule.mem_orthogonal] at hm
    rw [hm (v j) (Submodule.subset_span ⟨j, rfl⟩), mul_zero]
  have hinner : inner ℝ (b l : EuclideanSpace ℝ (Fin d)) w =
      inner ℝ (b l : EuclideanSpace ℝ (Fin d)) y := by
    dsimp [w]
    rw [inner_sub_right, horth, sub_zero]
  rw [hinner]
  rfl

/-- Recursive construction of the prefix of `k` orthonormal axes `h_0, ..., h_{k-1}` from sign rows
`σ : SignRows d m`, bundled with its orthonormality proof. -/
noncomputable def framePrefix {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) :
    ∀ k : ℕ, k ≤ m → { v : Fin k → EuclideanSpace ℝ (Fin d) // Orthonormal ℝ v }
  | 0, _ => ⟨fun i => Fin.elim0 i, by
      constructor
      · intro i; exact Fin.elim0 i
      · intro i; exact Fin.elim0 i⟩
  | k + 1, hk =>
    let prev := framePrefix hm σ k (Nat.le_of_succ_le hk)
    let hk_d : k ≤ d := le_trans (Nat.le_of_succ_le hk) hm
    let B := orthoComplementBasis hk_d prev.1 prev.2
    let p : ℕ := d - k
    have hp : 0 < p := by omega
    let i : Fin m := ⟨k, hk⟩
    let h_new : EuclideanSpace ℝ (Fin d) :=
      ∑ l : Fin p, (signVal (σ i l) / Real.sqrt (p : ℝ)) • B l
    have hB_orth : Orthonormal ℝ B := orthoComplementBasis_orthonormal hk_d prev.1 prev.2
    have h_new_norm : ‖h_new‖ = 1 := by
      have hsq : ‖h_new‖ ^ 2 = 1 := by
        dsimp [h_new]
        rw [orthonormal_norm_sq_sum hB_orth]
        have hp_pos : (0 : ℝ) < (p : ℝ) := by exact_mod_cast hp
        have hterm : ∀ l : Fin p, (signVal (σ i l) / Real.sqrt (p : ℝ)) ^ 2 = (p : ℝ)⁻¹ := by
          intro l
          rw [div_pow, signVal_sq, Real.sq_sqrt hp_pos.le, one_div]
        simp_rw [hterm]
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_inv_cancel₀ hp_pos.ne']
      nlinarith [norm_nonneg h_new]
    have h_new_orth : ∀ j : Fin k, inner ℝ (prev.1 j) h_new = 0 := by
      intro j
      dsimp [h_new]
      rw [inner_sum]
      apply Finset.sum_eq_zero
      intro l _
      rw [real_inner_smul_right, orthoComplementBasis_mem_orth hk_d prev.1 prev.2 l j, mul_zero]
    ⟨fun j => if hj : j.1 < k then prev.1 ⟨j.1, hj⟩ else h_new, by
      constructor
      · intro j
        by_cases hj : j.1 < k
        · simp only [dite_eq_left hj]; exact prev.2.1 ⟨j.1, hj⟩
        · simp only [dite_eq_right hj]; exact h_new_norm
      · intro j₁ j₂ hne
        by_cases h1 : j₁.1 < k <;> by_cases h2 : j₂.1 < k
        · simp only [dite_eq_left h1, dite_eq_left h2]
          exact prev.2.2 (by
            intro heq
            apply hne
            exact Fin.ext (congrArg (fun x : Fin k => x.1) heq))
        · simp only [dite_eq_left h1, dite_eq_right h2]
          exact h_new_orth ⟨j₁.1, h1⟩
        · simp only [dite_eq_right h1, dite_eq_left h2]
          rw [real_inner_comm]
          exact h_new_orth ⟨j₂.1, h2⟩
        · exfalso
          apply hne
          apply Fin.ext
          omega⟩

lemma framePrefix_eq_of_lt {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) :
    ∀ (k₁ k₂ : ℕ) (h12 : k₁ ≤ k₂) (h2 : k₂ ≤ m) (j : Fin k₁),
      (framePrefix hm σ k₂ h2).1 ⟨j.1, Nat.lt_of_lt_of_le j.2 h12⟩ =
      (framePrefix hm σ k₁ (le_trans h12 h2)).1 j := by
  intro k₁ k₂ h12
  induction k₂ with
  | zero =>
    intro h2 j
    have hk1 : k₁ = 0 := Nat.le_zero.mp h12
    subst hk1; exact Fin.elim0 j
  | succ k₂ ih =>
    intro h2 j
    by_cases heq : k₁ = k₂ + 1
    · subst heq; rfl
    · have hk1 : k₁ ≤ k₂ := Nat.le_of_lt_succ (lt_of_le_of_ne h12 heq)
      have hj : j.1 < k₂ := lt_of_lt_of_le j.2 hk1
      simp only [framePrefix, dite_eq_left hj]
      exact ih hk1 (Nat.le_of_succ_le h2) j

/-- `framePrefix` up to `k` depends only on sign rows strictly before `k`. -/
lemma framePrefix_congr_lt {d m : ℕ} (hm : m ≤ d) {σ₁ σ₂ : SignRows d m} :
    ∀ (k : ℕ) (hk : k ≤ m),
      (∀ i : Fin m, i.1 < k → σ₁ i = σ₂ i) →
      (framePrefix hm σ₁ k hk).1 = (framePrefix hm σ₂ k hk).1 := by
  intro k
  induction k with
  | zero =>
    intro hk _
    funext j; exact Fin.elim0 j
  | succ k ih =>
    intro hk hcongr
    have hprev : (framePrefix hm σ₁ k (Nat.le_of_succ_le hk)).1 =
        (framePrefix hm σ₂ k (Nat.le_of_succ_le hk)).1 :=
      ih (Nat.le_of_succ_le hk) (fun i hi => hcongr i (Nat.lt_succ_of_lt hi))
    have hcur : σ₁ ⟨k, hk⟩ = σ₂ ⟨k, hk⟩ := hcongr ⟨k, hk⟩ (Nat.lt_succ_self k)
    funext j
    simp only [framePrefix]
    split_ifs with hj
    · exact congrFun hprev ⟨j.1, hj⟩
    · refine Finset.sum_congr rfl fun l _ => ?_
      have hB : orthoComplementBasis (le_trans (Nat.le_of_succ_le hk) hm)
          (framePrefix hm σ₁ k (Nat.le_of_succ_le hk)).1
          (framePrefix hm σ₁ k (Nat.le_of_succ_le hk)).2 =
        orthoComplementBasis (le_trans (Nat.le_of_succ_le hk) hm)
          (framePrefix hm σ₂ k (Nat.le_of_succ_le hk)).1
          (framePrefix hm σ₂ k (Nat.le_of_succ_le hk)).2 := by
        congr 1
      rw [hB, hcur]

/-- The `i`-th orthonormal axis `h_i` (`i ∈ Fin m`). -/
noncomputable def frameAxis {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (i : Fin m) :
    EuclideanSpace ℝ (Fin d) :=
  (framePrefix hm σ m le_rfl).1 i

lemma frameAxis_orthonormal {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) :
    Orthonormal ℝ (frameAxis hm σ) :=
  (framePrefix hm σ m le_rfl).2

/-- The orthonormal basis `B_i` of `{h_0, ..., h_{i-1}}ᗮ` (`Fin (d - i) → ℝ^d`). -/
noncomputable def frameBasis {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (i : Fin m) :
    Fin (d - i.1) → EuclideanSpace ℝ (Fin d) :=
  orthoComplementBasis (le_trans (Nat.le_of_lt i.2) hm)
    (framePrefix hm σ i.1 (Nat.le_of_lt i.2)).1
    (framePrefix hm σ i.1 (Nat.le_of_lt i.2)).2

lemma frameBasis_orthonormal {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (i : Fin m) :
    Orthonormal ℝ (frameBasis hm σ i) :=
  orthoComplementBasis_orthonormal _ _ _

lemma frameAxis_eq_sum_basis {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (i : Fin m) :
    frameAxis hm σ i =
      ∑ l : Fin (d - i.1), (signVal (σ i l) / Real.sqrt ((d - i.1 : ℕ) : ℝ)) •
        frameBasis hm σ i l := by
  unfold frameAxis
  have h := framePrefix_eq_of_lt hm σ (i.1 + 1) m i.2 le_rfl ⟨i.1, Nat.lt_succ_self _⟩
  rw [h]
  simp [framePrefix, frameBasis]

lemma frameBasis_congr_lt {d m : ℕ} (hm : m ≤ d) {σ₁ σ₂ : SignRows d m} (i : Fin m)
    (h : ∀ j : Fin m, j.1 < i.1 → σ₁ j = σ₂ j) :
    frameBasis hm σ₁ i = frameBasis hm σ₂ i := by
  unfold frameBasis
  have hp := framePrefix_congr_lt hm i.1 (Nat.le_of_lt i.2) h
  congr 1

lemma frameAxis_congr_le {d m : ℕ} (hm : m ≤ d) {σ₁ σ₂ : SignRows d m} (i : Fin m)
    (h : ∀ j : Fin m, j.1 ≤ i.1 → σ₁ j = σ₂ j) :
    frameAxis hm σ₁ i = frameAxis hm σ₂ i := by
  rw [frameAxis_eq_sum_basis, frameAxis_eq_sum_basis,
    frameBasis_congr_lt hm i (fun j hj => h j hj.le), h i le_rfl]

/-- Orthogonal projector `P_i y = y - ∑_{j < i} ⟨h_j, y⟩ h_j` onto `span{h_0, ..., h_{i-1}}ᗮ`. -/
noncomputable def frameProj {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (i : Fin m)
    (y : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  y - ∑ j : Fin i.1, inner ℝ (frameAxis hm σ ⟨j.1, lt_trans j.2 i.2⟩) y •
    frameAxis hm σ ⟨j.1, lt_trans j.2 i.2⟩

lemma frameProj_eq_sum_basis {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (i : Fin m)
    (y : EuclideanSpace ℝ (Fin d)) :
    frameProj hm σ i y =
      ∑ l : Fin (d - i.1), inner ℝ (frameBasis hm σ i l) y • frameBasis hm σ i l := by
  have hpref : ∀ j : Fin i.1, frameAxis hm σ ⟨j.1, lt_trans j.2 i.2⟩ =
      (framePrefix hm σ i.1 (Nat.le_of_lt i.2)).1 j := fun j =>
    framePrefix_eq_of_lt hm σ i.1 m (Nat.le_of_lt i.2) le_rfl j
  unfold frameProj
  simp_rw [hpref]
  exact orthoComplementBasis_parseval (le_trans (Nat.le_of_lt i.2) hm)
    (framePrefix hm σ i.1 (Nat.le_of_lt i.2)).1
    (framePrefix hm σ i.1 (Nat.le_of_lt i.2)).2 y

lemma frameProj_congr_lt {d m : ℕ} (hm : m ≤ d) {σ₁ σ₂ : SignRows d m} (i : Fin m)
    (h : ∀ j : Fin m, j.1 < i.1 → σ₁ j = σ₂ j) (y : EuclideanSpace ℝ (Fin d)) :
    frameProj hm σ₁ i y = frameProj hm σ₂ i y := by
  rw [frameProj_eq_sum_basis, frameProj_eq_sum_basis, frameBasis_congr_lt hm i h]

lemma frameProj_linear_add {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (i : Fin m)
    (x y : EuclideanSpace ℝ (Fin d)) :
    frameProj hm σ i (x + y) = frameProj hm σ i x + frameProj hm σ i y := by
  simp only [frameProj_eq_sum_basis, inner_add_right, add_smul, Finset.sum_add_distrib]

lemma frameProj_linear_smul {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (i : Fin m)
    (c : ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    frameProj hm σ i (c • x) = c • frameProj hm σ i x := by
  simp only [frameProj_eq_sum_basis, real_inner_smul_right, smul_smul, Finset.smul_sum]

lemma frameProj_linear_sub {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (i : Fin m)
    (x y : EuclideanSpace ℝ (Fin d)) :
    frameProj hm σ i (x - y) = frameProj hm σ i x - frameProj hm σ i y := by
  rw [sub_eq_add_neg, frameProj_linear_add, ← neg_one_smul ℝ y, frameProj_linear_smul,
    neg_one_smul, ← sub_eq_add_neg]

lemma norm_frameProj_sq {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (i : Fin m)
    (y : EuclideanSpace ℝ (Fin d)) :
    ‖frameProj hm σ i y‖ ^ 2 = ∑ l : Fin (d - i.1), (inner ℝ (frameBasis hm σ i l) y) ^ 2 := by
  rw [frameProj_eq_sum_basis, orthonormal_norm_sq_sum (frameBasis_orthonormal hm σ i)]

lemma norm_frameProj_le {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (i : Fin m)
    (y : EuclideanSpace ℝ (Fin d)) :
    ‖frameProj hm σ i y‖ ≤ ‖y‖ := by
  have hsq : ‖frameProj hm σ i y‖ ^ 2 ≤ ‖y‖ ^ 2 := by
    have horth : inner ℝ (frameProj hm σ i y) (y - frameProj hm σ i y) = 0 := by
      have hdiff : y - frameProj hm σ i y =
          ∑ j : Fin i.1, inner ℝ (frameAxis hm σ ⟨j.1, lt_trans j.2 i.2⟩) y •
            frameAxis hm σ ⟨j.1, lt_trans j.2 i.2⟩ := by
        unfold frameProj; abel
      rw [hdiff, frameProj_eq_sum_basis, inner_sum]
      apply Finset.sum_eq_zero
      intro j _
      rw [real_inner_smul_right, sum_inner]
      have h0 : ∑ l : Fin (d - i.1), inner ℝ (inner ℝ (frameBasis hm σ i l) y •
          frameBasis hm σ i l) (frameAxis hm σ ⟨j.1, lt_trans j.2 i.2⟩) = 0 := by
        apply Finset.sum_eq_zero
        intro l _
        rw [real_inner_smul_left, real_inner_comm (frameAxis hm σ ⟨j.1, lt_trans j.2 i.2⟩) (frameBasis hm σ i l)]
        have hp : frameAxis hm σ ⟨j.1, lt_trans j.2 i.2⟩ =
            (framePrefix hm σ i.1 (Nat.le_of_lt i.2)).1 j :=
          framePrefix_eq_of_lt hm σ i.1 m (Nat.le_of_lt i.2) le_rfl j
        rw [hp]
        unfold frameBasis
        rw [orthoComplementBasis_mem_orth _ _ _ l j, mul_zero]
      rw [h0, mul_zero]
    have hpyth : ‖y‖ ^ 2 = ‖frameProj hm σ i y‖ ^ 2 + ‖y - frameProj hm σ i y‖ ^ 2 := by
      have hy : y = frameProj hm σ i y + (y - frameProj hm σ i y) := by abel
      conv_lhs => rw [hy]
      rw [norm_add_sq_real, horth]
      ring
    nlinarith [sq_nonneg ‖y - frameProj hm σ i y‖]
  nlinarith [norm_nonneg (frameProj hm σ i y), norm_nonneg y]

lemma inner_frameAxis_eq_sum {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (i : Fin m)
    (y : EuclideanSpace ℝ (Fin d)) :
    inner ℝ (frameAxis hm σ i) y =
      ∑ l : Fin (d - i.1), (signVal (σ i l) / Real.sqrt ((d - i.1 : ℕ) : ℝ)) *
        inner ℝ (frameBasis hm σ i l) y := by
  rw [frameAxis_eq_sum_basis, sum_inner]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [real_inner_smul_left]

lemma abs_inner_frameAxis_le_norm_proj {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (i : Fin m)
    (y : EuclideanSpace ℝ (Fin d)) :
    |inner ℝ (frameAxis hm σ i) y| ≤ ‖frameProj hm σ i y‖ := by
  have heq : inner ℝ (frameAxis hm σ i) y = inner ℝ (frameAxis hm σ i) (frameProj hm σ i y) := by
    unfold frameProj
    rw [inner_sub_right, inner_sum]
    have h0 : ∑ j : Fin i.1, inner ℝ (frameAxis hm σ i)
        (inner ℝ (frameAxis hm σ ⟨j.1, lt_trans j.2 i.2⟩) y •
          frameAxis hm σ ⟨j.1, lt_trans j.2 i.2⟩) = 0 := by
      apply Finset.sum_eq_zero
      intro j _
      rw [real_inner_smul_right]
      have hne : i ≠ ⟨j.1, lt_trans j.2 i.2⟩ := by
        intro h; have := congrArg Fin.val h; dsimp at this; omega
      rw [(frameAxis_orthonormal hm σ).2 hne, mul_zero]
    rw [h0, sub_zero]
  rw [heq]
  calc |inner ℝ (frameAxis hm σ i) (frameProj hm σ i y)|
      ≤ ‖frameAxis hm σ i‖ * ‖frameProj hm σ i y‖ := abs_real_inner_le_norm _ _
    _ = ‖frameProj hm σ i y‖ := by rw [(frameAxis_orthonormal hm σ).1 i, one_mul]

/-- The single common comparator `x_* = ∑_j α_j h_j`. -/
noncomputable def comparatorPoint {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (α : Fin m → ℝ) :
    EuclideanSpace ℝ (Fin d) :=
  ∑ j : Fin m, α j • frameAxis hm σ j

/-- Tail projection `x_i = P_i x_* = ∑_{j ≥ i} α_j h_j`. -/
noncomputable def comparatorTail {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (α : Fin m → ℝ)
    (i : Fin m) : EuclideanSpace ℝ (Fin d) :=
  ∑ j : Fin m, if i.1 ≤ j.1 then α j • frameAxis hm σ j else 0

/-- Strict future tail `∑_{j > i} α_j h_j`. -/
noncomputable def comparatorFuture {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (α : Fin m → ℝ)
    (i : Fin m) : EuclideanSpace ℝ (Fin d) :=
  ∑ j : Fin m, if i.1 < j.1 then α j • frameAxis hm σ j else 0

lemma norm_sq_comparatorPoint {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) (α : Fin m → ℝ) :
    ‖comparatorPoint hm σ α‖ ^ 2 = ∑ j : Fin m, α j ^ 2 := by
  unfold comparatorPoint
  exact orthonormal_norm_sq_sum (frameAxis_orthonormal hm σ) α

lemma comparatorPoint_mem_unitBall {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m) {α : Fin m → ℝ}
    (hsum : ∑ j : Fin m, α j ^ 2 ≤ 1) :
    comparatorPoint hm σ α ∈ UnitBall d := by
  rw [mem_unitBall_iff]
  have hsq : ‖comparatorPoint hm σ α‖ ^ 2 ≤ 1 := by
    rw [norm_sq_comparatorPoint]; exact hsum
  nlinarith [norm_nonneg (comparatorPoint hm σ α)]

lemma inner_frameAxis_comparatorPoint {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m)
    (α : Fin m → ℝ) (i : Fin m) :
    inner ℝ (frameAxis hm σ i) (comparatorPoint hm σ α) = α i := by
  unfold comparatorPoint
  rw [inner_sum, Finset.sum_eq_single i]
  · rw [real_inner_smul_right, real_inner_self_eq_norm_sq, (frameAxis_orthonormal hm σ).1 i,
      one_pow, mul_one]
  · intro j _ hne
    rw [real_inner_smul_right, (frameAxis_orthonormal hm σ).2 hne.symm, mul_zero]
  · intro hi; exact absurd (Finset.mem_univ i) hi

lemma frameProj_comparatorPoint {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m)
    (α : Fin m → ℝ) (i : Fin m) :
    frameProj hm σ i (comparatorPoint hm σ α) = comparatorTail hm σ α i := by
  unfold frameProj comparatorTail comparatorPoint
  have hinner : ∀ j : Fin i.1, inner ℝ (frameAxis hm σ ⟨j.1, lt_trans j.2 i.2⟩)
      (∑ k : Fin m, α k • frameAxis hm σ k) = α ⟨j.1, lt_trans j.2 i.2⟩ :=
    fun j => inner_frameAxis_comparatorPoint hm σ α ⟨j.1, lt_trans j.2 i.2⟩
  simp_rw [hinner]
  rw [sub_eq_iff_eq_add]
  have hsplit : ∑ k : Fin m, α k • frameAxis hm σ k =
      (∑ k : Fin m, if i.1 ≤ k.1 then α k • frameAxis hm σ k else 0) +
      (∑ k : Fin m, if k.1 < i.1 then α k • frameAxis hm σ k else 0) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    by_cases hk : i.1 ≤ k.1
    · have hnot : ¬(k.1 < i.1) := by omega
      simp [hk, hnot]
    · have hlt : k.1 < i.1 := by omega
      simp [hk, hlt]
  rw [hsplit]
  congr 1
  rw [← Finset.sum_filter]
  refine (Finset.sum_nbij (fun j : Fin i.1 => (⟨j.1, lt_trans j.2 i.2⟩ : Fin m))
    (fun j _ => Finset.mem_filter.mpr ⟨Finset.mem_univ _, j.2⟩)
    (fun j₁ _ j₂ _ h => Fin.ext (congrArg (fun x : Fin m => x.1) h))
    (fun k hk => ⟨⟨k.1, (Finset.mem_filter.mp hk).2⟩, Finset.mem_univ _, rfl⟩)
    (fun _ _ => rfl)).symm

lemma comparatorTail_eq_add_future {d m : ℕ} (hm : m ≤ d) (σ : SignRows d m)
    (α : Fin m → ℝ) (i : Fin m) :
    comparatorTail hm σ α i = α i • frameAxis hm σ i + comparatorFuture hm σ α i := by
  unfold comparatorTail comparatorFuture
  have hsplit : ∑ j : Fin m, (if i.1 ≤ j.1 then α j • frameAxis hm σ j else 0) =
      (∑ j : Fin m, if j = i then α j • frameAxis hm σ j else 0) +
      (∑ j : Fin m, if i.1 < j.1 then α j • frameAxis hm σ j else 0) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases hji : j = i
    · subst hji; simp
    · by_cases hlt : i.1 < j.1
      · have hle : i.1 ≤ j.1 := le_of_lt hlt
        simp [hji, hlt, hle]
      · have hnle : ¬(i.1 ≤ j.1) := by
          intro hle
          apply hji
          exact Fin.ext (by omega)
        simp [hji, hlt, hnle]
  rw [hsplit, Finset.sum_ite_eq' Finset.univ i]
  simp

end SignFrame

section TruncatedDualAndGeometry

variable {d m : ℕ}

/-- Truncated dual ball `𝒞_i = {u : ‖u‖ ≤ 1, ⟨u, x_i⟩ ≤ 2 α_i}`. -/
def dualCap (xTail : EuclideanSpace ℝ (Fin d)) (αi : ℝ) : Set (EuclideanSpace ℝ (Fin d)) :=
  {u | ‖u‖ ≤ 1 ∧ inner ℝ u xTail ≤ 2 * αi}

/-- Support function `S_i(w) = sup_{u ∈ 𝒞_i} ⟨u, w⟩`. -/
noncomputable def capSupport (xTail : EuclideanSpace ℝ (Fin d)) (αi : ℝ)
    (w : EuclideanSpace ℝ (Fin d)) : ℝ :=
  sSup ((fun u => inner ℝ u w) '' dualCap xTail αi)

lemma zero_mem_dualCap {xTail : EuclideanSpace ℝ (Fin d)} {αi : ℝ} (hα : 0 < αi) :
    (0 : EuclideanSpace ℝ (Fin d)) ∈ dualCap xTail αi := by
  refine ⟨by simp, ?_⟩
  simp; linarith

lemma capSupport_bddAbove (xTail : EuclideanSpace ℝ (Fin d)) (αi : ℝ)
    (w : EuclideanSpace ℝ (Fin d)) :
    BddAbove ((fun u => inner ℝ u w) '' dualCap xTail αi) := by
  refine ⟨‖w‖, ?_⟩
  rintro _ ⟨u, hu, rfl⟩
  calc inner ℝ u w ≤ ‖u‖ * ‖w‖ := real_inner_le_norm u w
    _ ≤ 1 * ‖w‖ := mul_le_mul_of_nonneg_right hu.1 (norm_nonneg w)
    _ = ‖w‖ := one_mul _

lemma capSupport_bounds {xTail : EuclideanSpace ℝ (Fin d)} {αi : ℝ} (hα : 0 < αi)
    (w : EuclideanSpace ℝ (Fin d)) :
    0 ≤ capSupport xTail αi w ∧ capSupport xTail αi w ≤ ‖w‖ := by
  have hne : ((fun u => inner ℝ u w) '' dualCap xTail αi).Nonempty :=
    ⟨0, ⟨0, zero_mem_dualCap hα, by simp⟩⟩
  have hbdd := capSupport_bddAbove xTail αi w
  constructor
  · exact le_csSup hbdd ⟨0, zero_mem_dualCap hα, by simp⟩
  · refine csSup_le hne ?_
    rintro _ ⟨u, hu, rfl⟩
    calc inner ℝ u w ≤ ‖u‖ * ‖w‖ := real_inner_le_norm u w
      _ ≤ 1 * ‖w‖ := mul_le_mul_of_nonneg_right hu.1 (norm_nonneg w)
      _ = ‖w‖ := one_mul _

lemma capSupport_convex {xTail : EuclideanSpace ℝ (Fin d)} {αi : ℝ} (hα : 0 < αi) :
    ConvexOn ℝ Set.univ (capSupport xTail αi) := by
  refine ⟨convex_univ, ?_⟩
  intro x _ y _ a b ha hb _
  have hne : ((fun u => inner ℝ u (a • x + b • y)) '' dualCap xTail αi).Nonempty :=
    ⟨0, ⟨0, zero_mem_dualCap hα, by simp⟩⟩
  refine csSup_le hne ?_
  rintro _ ⟨u, hu, rfl⟩
  dsimp only
  rw [inner_add_right, real_inner_smul_right, real_inner_smul_right]
  have hx : inner ℝ u x ≤ capSupport xTail αi x :=
    le_csSup (capSupport_bddAbove xTail αi x) ⟨u, hu, rfl⟩
  have hy : inner ℝ u y ≤ capSupport xTail αi y :=
    le_csSup (capSupport_bddAbove xTail αi y) ⟨u, hu, rfl⟩
  simp only [smul_eq_mul]
  nlinarith

lemma capSupport_lipschitz {xTail : EuclideanSpace ℝ (Fin d)} {αi : ℝ} (hα : 0 < αi)
    (x y : EuclideanSpace ℝ (Fin d)) :
    |capSupport xTail αi x - capSupport xTail αi y| ≤ ‖x - y‖ := by
  have hhalf : ∀ w₁ w₂ : EuclideanSpace ℝ (Fin d),
      capSupport xTail αi w₁ - capSupport xTail αi w₂ ≤ ‖w₁ - w₂‖ := by
    intro w₁ w₂
    have hne : ((fun u => inner ℝ u w₁) '' dualCap xTail αi).Nonempty :=
      ⟨0, ⟨0, zero_mem_dualCap hα, by simp⟩⟩
    rw [sub_le_iff_le_add]
    refine csSup_le hne ?_
    rintro _ ⟨u, hu, rfl⟩
    have h2 : inner ℝ u w₂ ≤ capSupport xTail αi w₂ :=
      le_csSup (capSupport_bddAbove xTail αi w₂) ⟨u, hu, rfl⟩
    have hdiff : inner ℝ u w₁ - inner ℝ u w₂ = inner ℝ u (w₁ - w₂) :=
      (inner_sub_right u w₁ w₂).symm
    have hcs : inner ℝ u (w₁ - w₂) ≤ ‖w₁ - w₂‖ := by
      calc inner ℝ u (w₁ - w₂) ≤ ‖u‖ * ‖w₁ - w₂‖ := real_inner_le_norm _ _
        _ ≤ 1 * ‖w₁ - w₂‖ := mul_le_mul_of_nonneg_right hu.1 (norm_nonneg _)
        _ = ‖w₁ - w₂‖ := one_mul _
    linarith
  rw [abs_le]
  constructor
  · have h := hhalf y x; rw [norm_sub_rev] at h; linarith
  · exact hhalf x y

lemma capSupport_eq_norm_of_le {xTail : EuclideanSpace ℝ (Fin d)} {αi : ℝ} (hα : 0 < αi)
    {w : EuclideanSpace ℝ (Fin d)}
    (h : w = 0 ∨ (w ≠ 0 ∧ inner ℝ ((‖w‖⁻¹ : ℝ) • w) xTail ≤ 2 * αi)) :
    capSupport xTail αi w = ‖w‖ := by
  rcases h with rfl | ⟨hw, hcap⟩
  · have hb := capSupport_bounds hα (0 : EuclideanSpace ℝ (Fin d)) (xTail := xTail)
    simp at hb ⊢
    linarith
  · apply le_antisymm (capSupport_bounds hα w).2
    have hpos : 0 < ‖w‖ := norm_pos_iff.mpr hw
    have hu_mem : ((‖w‖⁻¹ : ℝ) • w) ∈ dualCap xTail αi := by
      refine ⟨?_, hcap⟩
      rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hpos.le), inv_mul_cancel₀ hpos.ne']
    have hval : inner ℝ ((‖w‖⁻¹ : ℝ) • w) w = ‖w‖ := by
      rw [real_inner_smul_left, real_inner_self_eq_norm_sq]
      field_simp [hpos.ne']
    rw [← hval]
    exact le_csSup (capSupport_bddAbove xTail αi w) ⟨_, hu_mem, rfl⟩

lemma capSupport_self {xTail : EuclideanSpace ℝ (Fin d)} {αi : ℝ} (hα : 0 < αi) :
    capSupport xTail αi xTail ≤ 2 * αi := by
  have hne : ((fun u => inner ℝ u xTail) '' dualCap xTail αi).Nonempty :=
    ⟨0, ⟨0, zero_mem_dualCap hα, by simp⟩⟩
  refine csSup_le hne ?_
  rintro _ ⟨u, hu, rfl⟩
  exact hu.2

/-- Normalized actual block loss `F_i(y)` (Eq. (13)). -/
noncomputable def actualNormLoss (hm : m ≤ d) (σ : SignRows d m) (α : Fin m → ℝ) (i : Fin m)
    (y : EuclideanSpace ℝ (Fin d)) : ℝ :=
  max 0 (max (1 - inner ℝ (frameAxis hm σ i) y / α i)
    (2 * capSupport (comparatorTail hm σ α i) (α i) (frameProj hm σ i y) / α i - 4))

/-- Normalized null block loss `F_i^0(y)` (Eq. (14)). -/
noncomputable def nullNormLoss (hm : m ≤ d) (σ : SignRows d m) (α : Fin m → ℝ) (i : Fin m)
    (y : EuclideanSpace ℝ (Fin d)) : ℝ :=
  max 0 (max (1 - inner ℝ (frameAxis hm σ i) y / α i)
    (2 * ‖frameProj hm σ i y‖ / α i - 4))

/-- `nullNormLoss` at block `i` depends only on sign rows `≤ i`. -/
lemma nullNormLoss_congr_le (hm : m ≤ d) {σ₁ σ₂ : SignRows d m} (α : Fin m → ℝ) (i : Fin m)
    (h : ∀ j : Fin m, j.1 ≤ i.1 → σ₁ j = σ₂ j) (y : EuclideanSpace ℝ (Fin d)) :
    nullNormLoss hm σ₁ α i y = nullNormLoss hm σ₂ α i y := by
  unfold nullNormLoss
  rw [frameAxis_congr_le hm i h, frameProj_congr_lt hm i (fun j hj => h j hj.le)]

/-- Lemma 7 (Geometry): range, comparison `0 ≤ F_i ≤ F_i^0 ≤ 2/α_i`, and `F_i(x_*) = 0`. -/
lemma actualNormLoss_le_nullNormLoss_le (hm : m ≤ d) (σ : SignRows d m) {α : Fin m → ℝ}
    (hα_pos : ∀ j, 0 < α j) (hα_le : ∀ j, α j ≤ 1) (i : Fin m)
    {y : EuclideanSpace ℝ (Fin d)} (hy : y ∈ UnitBall d) :
    0 ≤ actualNormLoss hm σ α i y ∧
    actualNormLoss hm σ α i y ≤ nullNormLoss hm σ α i y ∧
    nullNormLoss hm σ α i y ≤ 2 / α i := by
  have hα := hα_pos i
  have hα1 := hα_le i
  have hcap := capSupport_bounds hα (frameProj hm σ i y) (xTail := comparatorTail hm σ α i)
  have hproj_le : ‖frameProj hm σ i y‖ ≤ 1 :=
    le_trans (norm_frameProj_le hm σ i y) (mem_unitBall_iff.mp hy)
  have hinner_le : |inner ℝ (frameAxis hm σ i) y| ≤ 1 :=
    le_trans (abs_inner_frameAxis_le_norm_proj hm σ i y) hproj_le
  refine ⟨le_max_left _ _, ?_, ?_⟩
  · unfold actualNormLoss nullNormLoss
    gcongr
    exact hcap.2
  · unfold nullNormLoss
    apply max_le (div_nonneg (by norm_num) hα.le)
    apply max_le
    · have h1 : -inner ℝ (frameAxis hm σ i) y ≤ 1 := by linarith [(abs_le.mp hinner_le).1]
      have hdiv : -(inner ℝ (frameAxis hm σ i) y / α i) ≤ 1 / α i := by
        rw [← neg_div]; exact div_le_div_of_nonneg_right h1 hα.le
      have h3 : (1 : ℝ) ≤ 1 / α i := (one_le_div hα).mpr hα1
      have h2sum : 1 / α i + 1 / α i = 2 / α i := by ring
      linarith
    · have h4 : 2 * ‖frameProj hm σ i y‖ / α i ≤ 2 / α i :=
        div_le_div_of_nonneg_right (by linarith) hα.le
      linarith

lemma actualNormLoss_comparatorPoint (hm : m ≤ d) (σ : SignRows d m) {α : Fin m → ℝ}
    (hα_pos : ∀ j, 0 < α j) (i : Fin m) :
    actualNormLoss hm σ α i (comparatorPoint hm σ α) = 0 := by
  unfold actualNormLoss
  rw [inner_frameAxis_comparatorPoint, frameProj_comparatorPoint, div_self (hα_pos i).ne', sub_self]
  have hcap := capSupport_self (xTail := comparatorTail hm σ α i) (hα_pos i)
  have hrad : 2 * capSupport (comparatorTail hm σ α i) (α i) (comparatorTail hm σ α i) / α i - 4 ≤ 0 := by
    have hdiv : 2 * capSupport (comparatorTail hm σ α i) (α i) (comparatorTail hm σ α i) / α i ≤ 4 := by
      rw [div_le_iff₀ (hα_pos i)]
      linarith
    linarith
  simp [max_eq_left hrad]

lemma actualNormLoss_convexOn (hm : m ≤ d) (σ : SignRows d m) {α : Fin m → ℝ}
    (hα_pos : ∀ j, 0 < α j) (i : Fin m) :
    ConvexOn ℝ Set.univ (actualNormLoss hm σ α i) := by
  have hα := hα_pos i
  have h0 : ConvexOn ℝ Set.univ (fun _ : EuclideanSpace ℝ (Fin d) => (0 : ℝ)) :=
    convexOn_const 0 convex_univ
  have h1 : ConvexOn ℝ Set.univ (fun y : EuclideanSpace ℝ (Fin d) =>
      1 - inner ℝ (frameAxis hm σ i) y / α i) := by
    refine ⟨convex_univ, fun x _ y _ a b _ _ hab => ?_⟩
    dsimp only
    simp only [smul_eq_mul, inner_add_right, real_inner_smul_right]
    have hlin : 1 - (a * inner ℝ (frameAxis hm σ i) x + b * inner ℝ (frameAxis hm σ i) y) / α i =
        a * (1 - inner ℝ (frameAxis hm σ i) x / α i) +
        b * (1 - inner ℝ (frameAxis hm σ i) y / α i) := by
      field_simp [hα.ne']; nlinarith
    linarith
  have h2 : ConvexOn ℝ Set.univ (fun y : EuclideanSpace ℝ (Fin d) =>
      2 * capSupport (comparatorTail hm σ α i) (α i) (frameProj hm σ i y) / α i - 4) := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    dsimp only
    rw [frameProj_linear_add, frameProj_linear_smul, frameProj_linear_smul]
    have hc := (capSupport_convex (xTail := comparatorTail hm σ α i) hα).2
      (Set.mem_univ (frameProj hm σ i x)) (Set.mem_univ (frameProj hm σ i y)) ha hb hab
    simp only [smul_eq_mul] at hc ⊢
    have hmul := mul_le_mul_of_nonneg_left hc (div_nonneg (by norm_num : (0 : ℝ) ≤ 2) hα.le)
    have h4 : (4 : ℝ) = a * 4 + b * 4 := by linarith
    have hdiv : ∀ r : ℝ, 2 * r / α i = (2 / α i) * r := fun r => by ring
    simp_rw [hdiv]
    linarith
  exact h0.sup (h1.sup h2)

lemma actualNormLoss_lipschitz (hm : m ≤ d) (σ : SignRows d m) {α : Fin m → ℝ}
    (hα_pos : ∀ j, 0 < α j) (i : Fin m) (x y : EuclideanSpace ℝ (Fin d)) :
    |actualNormLoss hm σ α i x - actualNormLoss hm σ α i y| ≤ (2 / α i) * ‖x - y‖ := by
  have hα := hα_pos i
  have hmax_lip : ∀ a₁ a₂ b₁ b₂ : ℝ, |max a₁ b₁ - max a₂ b₂| ≤ max |a₁ - a₂| |b₁ - b₂| := by
    intro a₁ a₂ b₁ b₂
    rw [abs_le]
    constructor
    · have : max a₂ b₂ ≤ max a₁ b₁ + max |a₁ - a₂| |b₁ - b₂| := by
        apply max_le
        · linarith [le_max_left |a₁ - a₂| |b₁ - b₂|, neg_abs_le (a₁ - a₂), le_max_left a₁ b₁]
        · linarith [le_max_right |a₁ - a₂| |b₁ - b₂|, neg_abs_le (b₁ - b₂), le_max_right a₁ b₁]
      linarith
    · have : max a₁ b₁ ≤ max a₂ b₂ + max |a₁ - a₂| |b₁ - b₂| := by
        apply max_le
        · linarith [le_max_left |a₁ - a₂| |b₁ - b₂|, le_abs_self (a₁ - a₂), le_max_left a₂ b₂]
        · linarith [le_max_right |a₁ - a₂| |b₁ - b₂|, le_abs_self (b₁ - b₂), le_max_right a₂ b₂]
      linarith
  have h1 : |(1 - inner ℝ (frameAxis hm σ i) x / α i) -
      (1 - inner ℝ (frameAxis hm σ i) y / α i)| ≤ (2 / α i) * ‖x - y‖ := by
    have hsub : (1 - inner ℝ (frameAxis hm σ i) x / α i) -
        (1 - inner ℝ (frameAxis hm σ i) y / α i) =
        inner ℝ (frameAxis hm σ i) (y - x) / α i := by
      rw [inner_sub_right]; ring
    rw [hsub, abs_div, abs_of_pos hα]
    have hcs : |inner ℝ (frameAxis hm σ i) (y - x)| ≤ ‖x - y‖ := by
      calc |inner ℝ (frameAxis hm σ i) (y - x)|
          ≤ ‖frameAxis hm σ i‖ * ‖y - x‖ := abs_real_inner_le_norm _ _
        _ = ‖x - y‖ := by rw [(frameAxis_orthonormal hm σ).1 i, one_mul, norm_sub_rev]
    rw [div_le_iff₀ hα]
    have : (2 / α i) * ‖x - y‖ * α i = 2 * ‖x - y‖ := by field_simp [hα.ne']
    linarith [norm_nonneg (x - y)]
  have h2 : |(2 * capSupport (comparatorTail hm σ α i) (α i) (frameProj hm σ i x) / α i - 4) -
      (2 * capSupport (comparatorTail hm σ α i) (α i) (frameProj hm σ i y) / α i - 4)| ≤
      (2 / α i) * ‖x - y‖ := by
    have hsub : (2 * capSupport (comparatorTail hm σ α i) (α i) (frameProj hm σ i x) / α i - 4) -
        (2 * capSupport (comparatorTail hm σ α i) (α i) (frameProj hm σ i y) / α i - 4) =
        (2 / α i) * (capSupport (comparatorTail hm σ α i) (α i) (frameProj hm σ i x) -
          capSupport (comparatorTail hm σ α i) (α i) (frameProj hm σ i y)) := by ring
    rw [hsub, abs_mul, abs_of_pos (div_pos (by norm_num) hα)]
    have hlip := capSupport_lipschitz (xTail := comparatorTail hm σ α i) hα
      (frameProj hm σ i x) (frameProj hm σ i y)
    rw [← frameProj_linear_sub] at hlip
    have hproj := norm_frameProj_le hm σ i (x - y)
    exact mul_le_mul_of_nonneg_left (le_trans hlip hproj) (div_nonneg (by norm_num) hα.le)
  unfold actualNormLoss
  calc |max 0 (max _ _) - max 0 (max _ _)|
      ≤ max |(0 : ℝ) - 0| |max _ _ - max _ _| := hmax_lip _ _ _ _
    _ ≤ max 0 (max _ _) := by
        simp only [sub_self, abs_zero]
        exact max_le_max_left 0 (hmax_lip _ _ _ _)
    _ ≤ (2 / α i) * ‖x - y‖ := by
        apply max_le (mul_nonneg (div_nonneg (by norm_num) hα.le) (norm_nonneg _))
        exact max_le h1 h2

lemma continuous_actualNormLoss (hm : m ≤ d) (σ : SignRows d m) {α : Fin m → ℝ}
    (hα_pos : ∀ j, 0 < α j) (i : Fin m) :
    Continuous (actualNormLoss hm σ α i) := by
  rw [Metric.continuous_iff]
  intro x ε hε
  have hL : 0 < 2 / α i := div_pos (by norm_num) (hα_pos i)
  refine ⟨ε / (2 / α i), div_pos hε hL, fun y hy => ?_⟩
  rw [Real.dist_eq]
  rw [dist_eq_norm] at hy
  calc |actualNormLoss hm σ α i y - actualNormLoss hm σ α i x|
      ≤ (2 / α i) * ‖y - x‖ := actualNormLoss_lipschitz hm σ hα_pos i y x
    _ < (2 / α i) * (ε / (2 / α i)) := mul_lt_mul_of_pos_left hy hL
    _ = ε := mul_div_cancel₀ ε hL.ne'

lemma continuous_nullNormLoss (hm : m ≤ d) (σ : SignRows d m) {α : Fin m → ℝ}
    (i : Fin m) :
    Continuous (nullNormLoss hm σ α i) := by
  have hproj_cont : Continuous (frameProj hm σ i) := by
    have : frameProj hm σ i = fun y => ∑ l : Fin (d - i.1),
        inner ℝ (frameBasis hm σ i l) y • frameBasis hm σ i l := by
      funext y; exact frameProj_eq_sum_basis hm σ i y
    rw [this]
    fun_prop
  unfold nullNormLoss
  fun_prop

/-- Lemma 7 (Eqs. (15) and (27)): if `F_i(y) ≠ F_i^0(y)`, then `P_i y ≠ 0` and the future tail
margin exceeds `α_i`. -/
lemma discrepancy_implies_future_margin (hm : m ≤ d) (σ : SignRows d m) {α : Fin m → ℝ}
    (hα_pos : ∀ j, 0 < α j) (i : Fin m) {y : EuclideanSpace ℝ (Fin d)}
    (hne : actualNormLoss hm σ α i y ≠ nullNormLoss hm σ α i y) :
    frameProj hm σ i y ≠ 0 ∧
    α i < inner ℝ ((‖frameProj hm σ i y‖⁻¹ : ℝ) • frameProj hm σ i y)
      (comparatorFuture hm σ α i) := by
  set w := frameProj hm σ i y
  have hcap_ne : capSupport (comparatorTail hm σ α i) (α i) w ≠ ‖w‖ := by
    intro heq
    apply hne
    unfold actualNormLoss nullNormLoss
    rw [heq]
  have hw_ne : w ≠ 0 := by
    intro hw0
    apply hcap_ne
    exact capSupport_eq_norm_of_le (hα_pos i) (Or.inl hw0)
  have hcap_gt : 2 * α i < inner ℝ ((‖w‖⁻¹ : ℝ) • w) (comparatorTail hm σ α i) := by
    by_contra hle
    push Not at hle
    exact hcap_ne (capSupport_eq_norm_of_le (hα_pos i) (Or.inr ⟨hw_ne, hle⟩))
  refine ⟨hw_ne, ?_⟩
  rw [comparatorTail_eq_add_future, inner_add_right, real_inner_smul_right] at hcap_gt
  have hunit : ‖(‖w‖⁻¹ : ℝ) • w‖ = 1 := by
    have hpos : 0 < ‖w‖ := norm_pos_iff.mpr hw_ne
    rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hpos.le), inv_mul_cancel₀ hpos.ne']
  have hcur : inner ℝ ((‖w‖⁻¹ : ℝ) • w) (frameAxis hm σ i) ≤ 1 := by
    calc inner ℝ ((‖w‖⁻¹ : ℝ) • w) (frameAxis hm σ i)
        ≤ ‖(‖w‖⁻¹ : ℝ) • w‖ * ‖frameAxis hm σ i‖ := real_inner_le_norm _ _
      _ = 1 := by rw [hunit, (frameAxis_orthonormal hm σ).1 i, mul_one]
  nlinarith [hα_pos i]

/-- Lemma 7 (radial masking): for `‖P_i y‖ ≥ 5 α_i`, `F_i^0(y) = 2 ‖P_i y‖ / α_i - 4`. -/
lemma nullNormLoss_eq_radial_of_ge (hm : m ≤ d) (σ : SignRows d m) {α : Fin m → ℝ}
    (hα_pos : ∀ j, 0 < α j) (i : Fin m) {y : EuclideanSpace ℝ (Fin d)}
    (hr : 5 * α i ≤ ‖frameProj hm σ i y‖) :
    nullNormLoss hm σ α i y = 2 * ‖frameProj hm σ i y‖ / α i - 4 := by
  have hα := hα_pos i
  set r := ‖frameProj hm σ i y‖ / α i
  have hr5 : 5 ≤ r := (le_div_iff₀ hα).mpr hr
  have hinner : |inner ℝ (frameAxis hm σ i) y| ≤ ‖frameProj hm σ i y‖ :=
    abs_inner_frameAxis_le_norm_proj hm σ i y
  have haff : 1 - inner ℝ (frameAxis hm σ i) y / α i ≤ 1 + r := by
    have hneg : -inner ℝ (frameAxis hm σ i) y ≤ ‖frameProj hm σ i y‖ := by
      linarith [(abs_le.mp hinner).1]
    have hdiv : -(inner ℝ (frameAxis hm σ i) y / α i) ≤ ‖frameProj hm σ i y‖ / α i := by
      rw [← neg_div]; exact div_le_div_of_nonneg_right hneg hα.le
    dsimp [r]
    linarith
  have hrad_ge_aff : 1 - inner ℝ (frameAxis hm σ i) y / α i ≤ 2 * r - 4 := by linarith
  have hrad_nonneg : 0 ≤ 2 * r - 4 := by linarith
  have hr_eq : 2 * ‖frameProj hm σ i y‖ / α i - 4 = 2 * r - 4 := by dsimp [r]; ring
  unfold nullNormLoss
  rw [hr_eq, max_eq_right hrad_ge_aff, max_eq_right hrad_nonneg]

/-- Truncated feature vector `v_i(y) ∈ ℝ^{d - i}` (Eq. (24)). -/
noncomputable def featureVec (hm : m ≤ d) (σ : SignRows d m) (α : Fin m → ℝ) (i : Fin m)
    (y : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin (d - i.1)) :=
  WithLp.toLp 2 fun l : Fin (d - i.1) =>
    if ‖frameProj hm σ i y‖ ≤ 5 * α i then inner ℝ (frameBasis hm σ i l) y / α i else 0

lemma featureVec_congr_lt (hm : m ≤ d) {σ₁ σ₂ : SignRows d m} (α : Fin m → ℝ) (i : Fin m)
    (h : ∀ j : Fin m, j.1 < i.1 → σ₁ j = σ₂ j) (y : EuclideanSpace ℝ (Fin d)) :
    featureVec hm σ₁ α i y = featureVec hm σ₂ α i y := by
  unfold featureVec
  rw [frameProj_congr_lt hm i h, frameBasis_congr_lt hm i h]

lemma norm_featureVec_le (hm : m ≤ d) (σ : SignRows d m) {α : Fin m → ℝ}
    (hα_pos : ∀ j, 0 < α j) (i : Fin m) (y : EuclideanSpace ℝ (Fin d)) :
    ‖featureVec hm σ α i y‖ ≤ 5 := by
  have hα := hα_pos i
  have hsq : ‖featureVec hm σ α i y‖ ^ 2 ≤ 25 := by
    rw [EuclideanSpace.norm_sq_eq]
    unfold featureVec
    split_ifs with h
    · have hsum : ∑ l : Fin (d - i.1), ‖inner ℝ (frameBasis hm σ i l) y / α i‖ ^ 2 =
          ‖frameProj hm σ i y‖ ^ 2 / α i ^ 2 := by
        rw [norm_frameProj_sq, Finset.sum_div]
        refine Finset.sum_congr rfl fun l _ => ?_
        rw [Real.norm_eq_abs, sq_abs, div_pow]
      change ∑ l : Fin (d - i.1), ‖inner ℝ (frameBasis hm σ i l) y / α i‖ ^ 2 ≤ 25
      rw [hsum, div_le_iff₀ (pow_pos hα 2)]
      nlinarith [norm_nonneg (frameProj hm σ i y)]
    · simp
  nlinarith [norm_nonneg (featureVec hm σ α i y)]

/-- Eq. (25): `F_i^0(y) ≥ 1 - ⟨σ_i / √p_i, v_i(y)⟩`. -/
lemma nullNormLoss_ge_one_sub_feature (hm : m ≤ d) (σ : SignRows d m) {α : Fin m → ℝ}
    (hα_pos : ∀ j, 0 < α j) (i : Fin m) (y : EuclideanSpace ℝ (Fin d)) :
    1 - (∑ l : Fin (d - i.1),
        (signVal (σ i l) / Real.sqrt ((d - i.1 : ℕ) : ℝ)) * featureVec hm σ α i y l) ≤
      nullNormLoss hm σ α i y := by
  have hα := hα_pos i
  by_cases h : ‖frameProj hm σ i y‖ ≤ 5 * α i
  · have hsum : ∑ l : Fin (d - i.1),
        (signVal (σ i l) / Real.sqrt ((d - i.1 : ℕ) : ℝ)) * featureVec hm σ α i y l =
        inner ℝ (frameAxis hm σ i) y / α i := by
      rw [inner_frameAxis_eq_sum, Finset.sum_div]
      refine Finset.sum_congr rfl fun l _ => ?_
      simp [featureVec, h]
      ring
    rw [hsum]
    unfold nullNormLoss
    exact le_trans (le_max_left _ _) (le_max_right _ _)
  · push Not at h
    have hsum : ∑ l : Fin (d - i.1),
        (signVal (σ i l) / Real.sqrt ((d - i.1 : ℕ) : ℝ)) * featureVec hm σ α i y l = 0 := by
      apply Finset.sum_eq_zero
      intro l _
      simp [featureVec, not_le.mpr h]
    rw [hsum, sub_zero, nullNormLoss_eq_radial_of_ge hm σ hα_pos i h.le]
    have hdiv : 5 ≤ ‖frameProj hm σ i y‖ / α i := (le_div_iff₀ hα).mpr h.le
    have : 2 * ‖frameProj hm σ i y‖ / α i = 2 * (‖frameProj hm σ i y‖ / α i) := by ring
    linarith

/-- Eq. (26): `|γ F^0_{i, σ}(y) - γ F^0_{i, σ^{(l)}}(y)| ≤ (2γ / √p_i) |v_{i,l}(y)|`. -/
lemma abs_nullNormLoss_flip_le (hm : m ≤ d) (σ : SignRows d m) {α : Fin m → ℝ}
    (hα_pos : ∀ j, 0 < α j) {γ : ℝ} (hγ : 0 ≤ γ) (i : Fin m) (l : Fin (d - i.1))
    (y : EuclideanSpace ℝ (Fin d)) :
    |γ * nullNormLoss hm σ α i y - γ * nullNormLoss hm (flipSignRow σ i l) α i y| ≤
      (2 * γ / Real.sqrt ((d - i.1 : ℕ) : ℝ)) * |featureVec hm σ α i y l| := by
  have hα := hα_pos i
  have hlt_eq : ∀ j : Fin m, j.1 < i.1 → flipSignRow σ i l j = σ j := fun j hj =>
    flipSignRow_ne σ i l (by intro heq; subst heq; omega)
  have hproj_eq : frameProj hm (flipSignRow σ i l) i y = frameProj hm σ i y :=
    frameProj_congr_lt hm i hlt_eq y
  have hbasis_eq : frameBasis hm (flipSignRow σ i l) i = frameBasis hm σ i :=
    frameBasis_congr_lt hm i hlt_eq
  by_cases h : ‖frameProj hm σ i y‖ ≤ 5 * α i
  · have hmax_lip : ∀ a₁ a₂ b : ℝ, |max 0 (max a₁ b) - max 0 (max a₂ b)| ≤ |a₁ - a₂| := by
      intro a₁ a₂ b
      have h1 : |max a₁ b - max a₂ b| ≤ |a₁ - a₂| := by
        rw [abs_le]
        constructor
        · have : max a₂ b ≤ max a₁ b + |a₁ - a₂| := by
            apply max_le
            · linarith [neg_abs_le (a₁ - a₂), le_max_left a₁ b]
            · linarith [abs_nonneg (a₁ - a₂), le_max_right a₁ b]
          linarith
        · have : max a₁ b ≤ max a₂ b + |a₁ - a₂| := by
            apply max_le
            · linarith [le_abs_self (a₁ - a₂), le_max_left a₂ b]
            · linarith [abs_nonneg (a₁ - a₂), le_max_right a₂ b]
          linarith
      have h2 : |max 0 (max a₁ b) - max 0 (max a₂ b)| ≤ |max a₁ b - max a₂ b| := by
        rw [abs_le]
        constructor
        · have : max 0 (max a₂ b) ≤ max 0 (max a₁ b) + |max a₁ b - max a₂ b| := by
            apply max_le
            · linarith [abs_nonneg (max a₁ b - max a₂ b), le_max_left 0 (max a₁ b)]
            · linarith [neg_abs_le (max a₁ b - max a₂ b), le_max_right 0 (max a₁ b)]
          linarith
        · have : max 0 (max a₁ b) ≤ max 0 (max a₂ b) + |max a₁ b - max a₂ b| := by
            apply max_le
            · linarith [abs_nonneg (max a₁ b - max a₂ b), le_max_left 0 (max a₂ b)]
            · linarith [le_abs_self (max a₁ b - max a₂ b), le_max_right 0 (max a₂ b)]
          linarith
      exact le_trans h2 h1
    have hdiff_inner : inner ℝ (frameAxis hm σ i) y -
        inner ℝ (frameAxis hm (flipSignRow σ i l) i) y =
        (2 * signVal (σ i l) / Real.sqrt ((d - i.1 : ℕ) : ℝ)) *
          inner ℝ (frameBasis hm σ i l) y := by
      rw [inner_frameAxis_eq_sum, inner_frameAxis_eq_sum, hbasis_eq, ← Finset.sum_sub_distrib,
        Finset.sum_eq_single l]
      · rw [flipSignRow_same_eq, ← sub_mul, ← sub_div, signVal_sub_not]
      · intro k _ hk
        rw [flipSignRow_same_ne σ i l k hk, sub_self]
      · intro hl; exact absurd (Finset.mem_univ l) hl
    have hsub : γ * nullNormLoss hm σ α i y - γ * nullNormLoss hm (flipSignRow σ i l) α i y =
        γ * (nullNormLoss hm σ α i y - nullNormLoss hm (flipSignRow σ i l) α i y) := by ring
    rw [hsub, abs_mul, abs_of_nonneg hγ]
    unfold nullNormLoss
    rw [hproj_eq]
    have hstep := hmax_lip (1 - inner ℝ (frameAxis hm σ i) y / α i)
      (1 - inner ℝ (frameAxis hm (flipSignRow σ i l) i) y / α i)
      (2 * ‖frameProj hm σ i y‖ / α i - 4)
    have hdiff_aff : |(1 - inner ℝ (frameAxis hm σ i) y / α i) -
        (1 - inner ℝ (frameAxis hm (flipSignRow σ i l) i) y / α i)| =
        (2 / Real.sqrt ((d - i.1 : ℕ) : ℝ)) * |featureVec hm σ α i y l| := by
      have haeq : (1 - inner ℝ (frameAxis hm σ i) y / α i) -
          (1 - inner ℝ (frameAxis hm (flipSignRow σ i l) i) y / α i) =
          -(inner ℝ (frameAxis hm σ i) y -
            inner ℝ (frameAxis hm (flipSignRow σ i l) i) y) / α i := by ring
      rw [haeq, hdiff_inner, abs_div, abs_neg, abs_mul, abs_div, abs_mul,
        abs_of_pos (by norm_num : (0 : ℝ) < 2),
        abs_signVal, mul_one, abs_of_nonneg (Real.sqrt_nonneg _), abs_of_pos hα]
      simp only [featureVec, h, ↓reduceIte, abs_div, abs_of_pos hα]
      ring
    calc γ * |max 0 (max _ _) - max 0 (max _ _)|
        ≤ γ * ((2 / Real.sqrt ((d - i.1 : ℕ) : ℝ)) * |featureVec hm σ α i y l|) := by
          rw [← hdiff_aff]; exact mul_le_mul_of_nonneg_left hstep hγ
      _ = (2 * γ / Real.sqrt ((d - i.1 : ℕ) : ℝ)) * |featureVec hm σ α i y l| := by ring
  · push Not at h
    rw [nullNormLoss_eq_radial_of_ge hm σ hα_pos i h.le,
      nullNormLoss_eq_radial_of_ge hm (flipSignRow σ i l) hα_pos i (by rw [hproj_eq]; exact h.le),
      hproj_eq, sub_self, abs_zero]
    positivity

end TruncatedDualAndGeometry

section RealizedLosses

variable {d m T : ℕ}

/-- Realized loss sequence `f_t(y) = g_{γ F_{i(t)}(y)}(U_t)` (Eq. (15)). -/
noncomputable def realizedLoss (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd : m ≤ d)
    (σ : SignRows d m) (α : Fin m → ℝ) (γ : ℝ) (u : Fin T → ℝ)
    (t : Fin T) (y : EuclideanSpace ℝ (Fin d)) : ℝ :=
  channelMap (γ * actualNormLoss hmd σ α (blockOf m T hm1 hmT t) y) (u t)

/-- Every realization `(σ, u)` with `u_t ∈ [0, 1]` and `0 ≤ γ ≤ (min_i α_i) / 4` yields a valid
restricted oblivious loss sequence (convex, `[0, 1]`-valued, `1/8`-Lipschitz, common minimizer
`x_*`). -/
lemma realizedLoss_isRestricted (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd : m ≤ d)
    (σ : SignRows d m) {α : Fin m → ℝ} {γ : ℝ} {u : Fin T → ℝ}
    (hα_pos : ∀ i, 0 < α i) (hα_sum : ∑ i : Fin m, α i ^ 2 ≤ 1)
    (hγ0 : 0 ≤ γ) (hγ_le : ∀ i, γ ≤ α i / 4)
    (hu : ∀ t, u t ∈ Icc (0 : ℝ) 1) :
    IsRestrictedObliviousSeq (realizedLoss hm1 hmT hmd σ α γ u) := by
  have hα_le1 : ∀ i, α i ≤ 1 := fun i => by
    have hsq : α i ^ 2 ≤ 1 :=
      le_trans (Finset.single_le_sum (fun j _ => sq_nonneg (α j)) (Finset.mem_univ i)) hα_sum
    nlinarith [hα_pos i]
  have hu_prod : ∀ t, 0 ≤ u t * (1 - u t) ∧ u t * (1 - u t) ≤ 1 / 4 := fun t => by
    have h := hu t
    constructor
    · exact mul_nonneg h.1 (by linarith [h.2])
    · nlinarith [sq_nonneg (u t - 1 / 2)]
  refine ⟨fun t => ?_, fun t => ?_, ?_⟩
  · set i := blockOf m T hm1 hmT t
    refine ⟨?_, ?_, ?_⟩
    · unfold realizedLoss channelMap
      exact (continuous_const.add
        (((continuous_const.mul (continuous_actualNormLoss hmd σ hα_pos i)).mul continuous_const).mul
          continuous_const)).measurable
    · refine ⟨convex_unitBall, fun x _ y _ a b ha hb hab => ?_⟩
      unfold realizedLoss channelMap
      have hc := (actualNormLoss_convexOn hmd σ hα_pos i).2
        (Set.mem_univ x) (Set.mem_univ y) ha hb hab
      simp only [smul_eq_mul] at hc ⊢
      have hcoeff : 0 ≤ γ * u t * (1 - u t) := by
        have heq : γ * u t * (1 - u t) = γ * (u t * (1 - u t)) := by ring
        rw [heq]; exact mul_nonneg hγ0 (hu_prod t).1
      have hmul := mul_le_mul_of_nonneg_left hc hcoeff
      have hu_eq : u t = a * u t + b * u t := by rw [← add_mul, hab, one_mul]
      nlinarith
    · intro x hx
      unfold realizedLoss
      have hF := actualNormLoss_le_nullNormLoss_le hmd σ hα_pos hα_le1 i hx
      have hs0 : 0 ≤ γ * actualNormLoss hmd σ α i x := mul_nonneg hγ0 hF.1
      have hs1 : γ * actualNormLoss hmd σ α i x ≤ 1 / 2 := by
        have hF2 : actualNormLoss hmd σ α i x ≤ 2 / α i := le_trans hF.2.1 hF.2.2
        calc γ * actualNormLoss hmd σ α i x
            ≤ (α i / 4) * (2 / α i) :=
              mul_le_mul (hγ_le i) hF2 hF.1 (div_nonneg (hα_pos i).le (by norm_num))
          _ = 1 / 2 := by field_simp [(hα_pos i).ne']; ring
      exact channelMap_mem_Icc hs0 hs1 (hu t).1 (hu t).2
  · intro x _ y _
    set i := blockOf m T hm1 hmT t
    unfold realizedLoss channelMap
    have hdiff : (u t + γ * actualNormLoss hmd σ α i x * u t * (1 - u t)) -
        (u t + γ * actualNormLoss hmd σ α i y * u t * (1 - u t)) =
        (γ * (u t * (1 - u t))) * (actualNormLoss hmd σ α i x - actualNormLoss hmd σ α i y) := by
      ring
    rw [hdiff, abs_mul, abs_of_nonneg (mul_nonneg hγ0 (hu_prod t).1)]
    have hlip := actualNormLoss_lipschitz hmd σ hα_pos i x y
    have hcoef : γ * (u t * (1 - u t)) * (2 / α i) ≤ 1 / 8 := by
      have h1 : γ * (u t * (1 - u t)) ≤ (α i / 4) * (1 / 4) :=
        mul_le_mul (hγ_le i) (hu_prod t).2 (hu_prod t).1 (div_nonneg (hα_pos i).le (by norm_num))
      have h2 := mul_le_mul_of_nonneg_right h1 (div_nonneg (by norm_num : (0 : ℝ) ≤ 2) (hα_pos i).le)
      have h3 : (α i / 4) * (1 / 4) * (2 / α i) = 1 / 8 := by field_simp [(hα_pos i).ne']; ring
      linarith
    calc γ * (u t * (1 - u t)) * |actualNormLoss hmd σ α i x - actualNormLoss hmd σ α i y|
        ≤ γ * (u t * (1 - u t)) * ((2 / α i) * ‖x - y‖) :=
          mul_le_mul_of_nonneg_left hlip (mul_nonneg hγ0 (hu_prod t).1)
      _ = (γ * (u t * (1 - u t)) * (2 / α i)) * ‖x - y‖ := by ring
      _ ≤ (1 / 8 : ℝ) * ‖x - y‖ := mul_le_mul_of_nonneg_right hcoef (norm_nonneg _)
  · refine ⟨comparatorPoint hmd σ α, comparatorPoint_mem_unitBall hmd σ hα_sum, fun t x hx => ?_⟩
    set i := blockOf m T hm1 hmT t
    unfold realizedLoss channelMap
    rw [actualNormLoss_comparatorPoint hmd σ hα_pos i]
    have hF0 : 0 ≤ actualNormLoss hmd σ α i x :=
      (actualNormLoss_le_nullNormLoss_le hmd σ hα_pos hα_le1 i hx).1
    have hprod : 0 ≤ u t * (1 - u t) := (hu_prod t).1
    have : 0 ≤ γ * actualNormLoss hmd σ α i x * u t * (1 - u t) := by
      have : γ * actualNormLoss hmd σ α i x * u t * (1 - u t) =
          (γ * actualNormLoss hmd σ α i x) * (u t * (1 - u t)) := by ring
      rw [this]; exact mul_nonneg (mul_nonneg hγ0 hF0) hprod
    linarith

/-- Exact realized static regret formula for `realizedLoss`:
`R_T = γ * ∑_t u_t (1 - u_t) F_{i(t)}(Y_t)`. -/
lemma staticRegret_realizedLoss (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd : m ≤ d)
    (σ : SignRows d m) {α : Fin m → ℝ} {γ : ℝ} {u : Fin T → ℝ}
    (hα_pos : ∀ i, 0 < α i) (hα_sum : ∑ i : Fin m, α i ^ 2 ≤ 1)
    (hγ0 : 0 ≤ γ) (hu : ∀ t, u t ∈ Icc (0 : ℝ) 1)
    (Y : Fin T → EuclideanSpace ℝ (Fin d)) :
    staticRegret (realizedLoss hm1 hmT hmd σ α γ u) Y =
      γ * ∑ t : Fin T, u t * (1 - u t) *
        actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (Y t) := by
  have hα_le1 : ∀ i, α i ≤ 1 := fun i => by
    have hsq : α i ^ 2 ≤ 1 :=
      le_trans (Finset.single_le_sum (fun j _ => sq_nonneg (α j)) (Finset.mem_univ i)) hα_sum
    nlinarith [hα_pos i]
  have hinf : (⨅ x : UnitBall d, ∑ t : Fin T, realizedLoss hm1 hmT hmd σ α γ u t x.1) =
      ∑ t : Fin T, u t := by
    have : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
    have hge : ∀ x : UnitBall d, ∑ t : Fin T, u t ≤
        ∑ t : Fin T, realizedLoss hm1 hmT hmd σ α γ u t x.1 := by
      intro x
      apply Finset.sum_le_sum
      intro t _
      unfold realizedLoss channelMap
      have hF0 : 0 ≤ actualNormLoss hmd σ α (blockOf m T hm1 hmT t) x.1 :=
        (actualNormLoss_le_nullNormLoss_le hmd σ hα_pos hα_le1 _ x.2).1
      have hprod : 0 ≤ u t * (1 - u t) := mul_nonneg (hu t).1 (by linarith [(hu t).2])
      have : 0 ≤ γ * actualNormLoss hmd σ α (blockOf m T hm1 hmT t) x.1 * u t * (1 - u t) := by
        have : γ * actualNormLoss hmd σ α (blockOf m T hm1 hmT t) x.1 * u t * (1 - u t) =
            (γ * actualNormLoss hmd σ α (blockOf m T hm1 hmT t) x.1) * (u t * (1 - u t)) := by ring
        rw [this]; exact mul_nonneg (mul_nonneg hγ0 hF0) hprod
      linarith
    have hbdd : BddBelow (Set.range fun x : UnitBall d =>
        ∑ t : Fin T, realizedLoss hm1 hmT hmd σ α γ u t x.1) := by
      refine ⟨∑ t : Fin T, u t, ?_⟩
      rintro _ ⟨x, rfl⟩; exact hge x
    apply le_antisymm
    · have hstar := ciInf_le hbdd ⟨comparatorPoint hmd σ α, comparatorPoint_mem_unitBall hmd σ hα_sum⟩
      have hval : ∑ t : Fin T, realizedLoss hm1 hmT hmd σ α γ u t (comparatorPoint hmd σ α) =
          ∑ t : Fin T, u t := by
        refine Finset.sum_congr rfl fun t _ => ?_
        unfold realizedLoss channelMap
        rw [actualNormLoss_comparatorPoint hmd σ hα_pos]
        ring
      rwa [hval] at hstar
    · exact le_ciInf hge
  unfold staticRegret
  rw [hinf, ← Finset.sum_sub_distrib, Finset.mul_sum]
  refine Finset.sum_congr rfl fun t _ => ?_
  unfold realizedLoss channelMap
  ring

end RealizedLosses

end ML2BCO
