module

public import ML2BCOLean.TranscriptDensity

/-!
# Weighted-Block Adversarial Lower Bound (Proposition 6 & Lemma 10)

This module proves Section 3.3–3.4 of `main.tex`:
- Elementary subgaussian bound `cosh z ≤ exp (z^2 / 2)`.
- Null cost lower bound (Eq. (27) / `eq:nullcost`): `E_Q[F^0_{i(t)}(Y_t)] ≥ 3 / 4`.
- Lemma 10 (`rare_cap_prob`, `eq:rare`): `Q(F_i(Y_t) ≠ F_i^0(Y_t)) ≤ δ_i`.
- Joint KL bound (`joint_kl_le`, `eq:joint`): `KL(Q || P) ≤ 216 γ^2 T δ / a^2`.
- Transfer (`eq:transfer`) and Proposition 6 (`prop_weighted_blocks_law`,
  `prop_weighted_blocks_minimax`): a single probability law on restricted oblivious
  loss sequences (`1/8`-Lipschitz, `[0,1]`-valued, convex, common minimizer) forces
  expected static regret at least `(10^-4 / 12) min(a T, d √(m T))` against every policy.
-/

@[expose] public section

open MeasureTheory Set Filter Topology
open scoped BigOperators ENNReal NNReal

namespace ML2BCO

section Helpers

/-- Elementary product monotonicity on `ℝ` for nonnegative factors. -/
lemma finset_prod_le_prod_of_nonneg {ι : Type*} (s : Finset ι) {f g : ι → ℝ}
    (hf0 : ∀ i ∈ s, 0 ≤ f i) (hfg : ∀ i ∈ s, f i ≤ g i) :
    ∏ i ∈ s, f i ≤ ∏ i ∈ s, g i := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    rw [Finset.prod_insert ha, Finset.prod_insert ha]
    have hfa0 : 0 ≤ f a := hf0 a (Finset.mem_insert_self a s)
    have hfa : f a ≤ g a := hfg a (Finset.mem_insert_self a s)
    have hga0 : 0 ≤ g a := le_trans hfa0 hfa
    have hfs0 : 0 ≤ ∏ i ∈ s, f i :=
      Finset.prod_nonneg fun i hi => hf0 i (Finset.mem_insert_of_mem hi)
    have hih := ih
      (fun i hi => hf0 i (Finset.mem_insert_of_mem hi))
      (fun i hi => hfg i (Finset.mem_insert_of_mem hi))
    exact mul_le_mul hfa hih hfs0 hga0

/-- Subgaussian hyperbolic cosine inequality: `cosh z ≤ exp (z^2 / 2)` for all `z : ℝ`. -/
lemma cosh_le_exp_half_sq (z : ℝ) : Real.cosh z ≤ Real.exp (z ^ 2 / 2) := by
  suffices hnonneg : ∀ t : ℝ, 0 ≤ t → Real.cosh t ≤ Real.exp (t ^ 2 / 2) by
    rcases le_total 0 z with hz | hz
    · exact hnonneg z hz
    · have := hnonneg (-z) (neg_nonneg.mpr hz)
      simpa [Real.cosh_neg, neg_sq] using this
  intro t ht
  have hd_sinh : ∀ u : ℝ, HasDerivAt Real.sinh (Real.cosh u) u := fun u => by
    have heq : Real.sinh = fun x => (Real.exp x - Real.exp (-x)) / 2 := funext Real.sinh_eq
    rw [heq, Real.cosh_eq]
    have h1 := Real.hasDerivAt_exp u
    have h2 : HasDerivAt (fun x : ℝ => Real.exp (-x)) (Real.exp (-u) * (-1)) u :=
      (hasDerivAt_id u).neg.exp
    convert (h1.sub h2).div_const 2 using 1
    ring
  have hd_cosh : ∀ u : ℝ, HasDerivAt Real.cosh (Real.sinh u) u := fun u => by
    have heq : Real.cosh = fun x => (Real.exp x + Real.exp (-x)) / 2 := funext Real.cosh_eq
    rw [heq, Real.sinh_eq]
    have h1 := Real.hasDerivAt_exp u
    have h2 : HasDerivAt (fun x : ℝ => Real.exp (-x)) (Real.exp (-u) * (-1)) u :=
      (hasDerivAt_id u).neg.exp
    convert (h1.add h2).div_const 2 using 1
    ring
  -- Step 1: `q(u) = sinh u - u * cosh u ≤ 0` for `u ≥ 0`.
  let q : ℝ → ℝ := fun u => Real.sinh u - u * Real.cosh u
  have hq_deriv : ∀ u : ℝ, HasDerivAt q (-u * Real.sinh u) u := fun u => by
    have h1 := hd_sinh u
    have h2 := (hasDerivAt_id u).mul (hd_cosh u)
    exact (h1.sub h2).congr_deriv (by simp)
  have hq_anti : AntitoneOn q (Ici 0) := by
    apply antitoneOn_of_deriv_nonpos (convex_Ici (0 : ℝ))
    · exact fun u _ => (hq_deriv u).continuousAt.continuousWithinAt
    · exact fun u _ => (hq_deriv u).differentiableAt.differentiableWithinAt
    · intro u hu
      rw [interior_Ici] at hu
      rw [(hq_deriv u).deriv]
      have hu0 : 0 ≤ u := le_of_lt hu
      have hsh : 0 ≤ Real.sinh u := by
        rw [Real.sinh_eq]
        have : Real.exp (-u) ≤ Real.exp u := Real.exp_le_exp.mpr (by linarith)
        linarith
      nlinarith
  have hq_le : ∀ u : ℝ, 0 ≤ u → q u ≤ 0 := fun u hu => by
    have := hq_anti (Set.mem_Ici.mpr le_rfl) hu hu
    simpa [q] using this
  -- Step 2: `f(u) = exp (-u^2 / 2) * cosh u ≤ 1` for `u ≥ 0`.
  let f : ℝ → ℝ := fun u => Real.exp (-(u ^ 2) / 2) * Real.cosh u
  have hf_deriv : ∀ u : ℝ, HasDerivAt f (Real.exp (-(u ^ 2) / 2) * q u) u := fun u => by
    have hsq : HasDerivAt (fun x : ℝ => -(x ^ 2) / 2) (-u) u := by
      have hpow : HasDerivAt (fun x : ℝ => x ^ 2) (2 * u) u := by
        simpa using hasDerivAt_pow 2 u
      convert (hpow.neg.div_const 2) using 1
      ring
    have hexp : HasDerivAt (fun x : ℝ => Real.exp (-(x ^ 2) / 2))
        (Real.exp (-(u ^ 2) / 2) * (-u)) u := hsq.exp
    convert hexp.mul (hd_cosh u) using 1
    dsimp [q]; ring
  have hf_anti : AntitoneOn f (Ici 0) := by
    apply antitoneOn_of_deriv_nonpos (convex_Ici (0 : ℝ))
    · exact fun u _ => (hf_deriv u).continuousAt.continuousWithinAt
    · exact fun u _ => (hf_deriv u).differentiableAt.differentiableWithinAt
    · intro u hu
      rw [interior_Ici] at hu
      rw [(hf_deriv u).deriv]
      exact mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos _).le (hq_le u (le_of_lt hu))
  have hf_le : f t ≤ f 0 := hf_anti (Set.mem_Ici.mpr le_rfl) ht ht
  have hf0 : f 0 = 1 := by simp [f]
  rw [hf0] at hf_le
  have hmul := mul_le_mul_of_nonneg_left hf_le (Real.exp_pos (t ^ 2 / 2)).le
  have hcancel : Real.exp (t ^ 2 / 2) * f t = Real.cosh t := by
    dsimp [f]
    rw [← mul_assoc, ← Real.exp_add]
    have hzero : t ^ 2 / 2 + -(t ^ 2) / 2 = 0 := by ring
    rw [hzero, Real.exp_zero, one_mul]
  linarith

/-- One-row Rademacher subgaussian MGF bound:
`av_τ exp(∑_l τ_l c_l) ≤ exp((∑_l c_l^2) / 2)`. -/
lemma avgBoolProd_exp_le {p : ℕ} (c : Fin p → ℝ) :
    (Fintype.card (Fin p → Bool) : ℝ)⁻¹ *
        ∑ τ : Fin p → Bool, Real.exp (∑ l : Fin p, signVal (τ l) * c l) ≤
      Real.exp ((∑ l : Fin p, c l ^ 2) / 2) := by
  have hsum_eq :
      ∑ τ : Fin p → Bool, Real.exp (∑ l : Fin p, signVal (τ l) * c l) =
        ∏ l : Fin p, (2 * Real.cosh (c l)) := by
    calc ∑ τ : Fin p → Bool, Real.exp (∑ l : Fin p, signVal (τ l) * c l)
        = ∑ τ : Fin p → Bool, ∏ l : Fin p, Real.exp (signVal (τ l) * c l) := by
            refine Finset.sum_congr rfl fun τ _ => Real.exp_sum _ _
      _ = ∏ l : Fin p, ∑ b : Bool, Real.exp (signVal b * c l) :=
            (Fintype.prod_sum fun l b => Real.exp (signVal b * c l)).symm
      _ = ∏ l : Fin p, (2 * Real.cosh (c l)) := by
            refine Finset.prod_congr rfl fun l _ => ?_
            simp only [Fintype.sum_bool, signVal, ↓reduceIte, Bool.false_eq_true, one_mul,
              neg_one_mul, Real.cosh_eq]
            ring
  have hcard : (Fintype.card (Fin p → Bool) : ℝ) = (2 : ℝ) ^ p := by
    simp [Fintype.card_bool, Fintype.card_fin]
  have hprod_two : ∏ l : Fin p, (2 * Real.cosh (c l)) = (2 : ℝ) ^ p * ∏ l : Fin p, Real.cosh (c l) := by
    rw [Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  rw [hsum_eq, hcard, hprod_two, ← mul_assoc, inv_mul_cancel₀ (by positivity), one_mul]
  calc ∏ l : Fin p, Real.cosh (c l)
      ≤ ∏ l : Fin p, Real.exp (c l ^ 2 / 2) :=
        finset_prod_le_prod_of_nonneg Finset.univ
          (fun l _ => (Real.cosh_pos _).le)
          (fun l _ => cosh_le_exp_half_sq (c l))
    _ = Real.exp (∑ l : Fin p, c l ^ 2 / 2) := (Real.exp_sum _ _).symm
    _ = Real.exp ((∑ l : Fin p, c l ^ 2) / 2) := by rw [← Finset.sum_div]

/-- Uniform average over all sign-row configurations `SignRows d m`. -/
noncomputable def avgSignRows {d m : ℕ} (F : SignRows d m → ℝ) : ℝ :=
  (Fintype.card (SignRows d m) : ℝ)⁻¹ * ∑ σ : SignRows d m, F σ

lemma avgSignRows_const {d m : ℕ} (c : ℝ) : avgSignRows (d := d) (m := m) (fun _ => c) = c := by
  unfold avgSignRows
  have hpos : (0 : ℝ) < (Fintype.card (SignRows d m) : ℝ) := by
    have : 0 < Fintype.card (SignRows d m) := Fintype.card_pos
    exact_mod_cast this
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← mul_assoc,
    inv_mul_cancel₀ hpos.ne', one_mul]

lemma avgSignRows_add {d m : ℕ} (F G : SignRows d m → ℝ) :
    avgSignRows (fun σ => F σ + G σ) = avgSignRows F + avgSignRows G := by
  unfold avgSignRows
  rw [Finset.sum_add_distrib, mul_add]

lemma avgSignRows_sub {d m : ℕ} (F G : SignRows d m → ℝ) :
    avgSignRows (fun σ => F σ - G σ) = avgSignRows F - avgSignRows G := by
  unfold avgSignRows
  rw [Finset.sum_sub_distrib, mul_sub]

lemma avgSignRows_const_mul {d m : ℕ} (c : ℝ) (F : SignRows d m → ℝ) :
    avgSignRows (fun σ => c * F σ) = c * avgSignRows F := by
  unfold avgSignRows
  rw [← Finset.mul_sum]
  ring

lemma avgSignRows_mono {d m : ℕ} {F G : SignRows d m → ℝ} (h : ∀ σ, F σ ≤ G σ) :
    avgSignRows F ≤ avgSignRows G := by
  unfold avgSignRows
  exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun σ _ => h σ) (by positivity)

lemma avgSignRows_sum {d m : ℕ} {ι : Type*} (s : Finset ι) (F : ι → SignRows d m → ℝ) :
    avgSignRows (fun σ => ∑ i ∈ s, F i σ) = ∑ i ∈ s, avgSignRows (F i) := by
  unfold avgSignRows
  rw [Finset.sum_comm, Finset.mul_sum]

/-- Splitting out row `i` via the swap involution `(σ, τ) ↦ (Function.update σ i τ, σ i)`. -/
lemma avgSignRows_eq_avg_updateRow {d m : ℕ} (i : Fin m) (F : SignRows d m → ℝ) :
    avgSignRows F =
      avgSignRows (fun σ =>
        (Fintype.card (Fin (d - i.1) → Bool) : ℝ)⁻¹ *
          ∑ τ : Fin (d - i.1) → Bool, F (Function.update σ i τ)) := by
  classical
  let e : SignRows d m × (Fin (d - i.1) → Bool) ≃ SignRows d m × (Fin (d - i.1) → Bool) :=
    { toFun := fun p => (Function.update p.1 i p.2, p.1 i)
      invFun := fun p => (Function.update p.1 i p.2, p.1 i)
      left_inv := fun p => Prod.ext
        (funext fun j => by by_cases h : j = i <;> simp [h])
        (by simp)
      right_inv := fun p => Prod.ext
        (funext fun j => by by_cases h : j = i <;> simp [h])
        (by simp) }
  have hsum :
      ∑ σ : SignRows d m, ∑ τ : Fin (d - i.1) → Bool, F (Function.update σ i τ) =
        (Fintype.card (Fin (d - i.1) → Bool) : ℝ) * ∑ σ : SignRows d m, F σ := by
    have h1 :
        ∑ p : SignRows d m × (Fin (d - i.1) → Bool), F (Function.update p.1 i p.2) =
          ∑ p : SignRows d m × (Fin (d - i.1) → Bool), F p.1 := by
      simpa [e] using Equiv.sum_comp e (fun p : SignRows d m × (Fin (d - i.1) → Bool) => F p.1)
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type] at h1
    rw [h1]
    simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← Finset.mul_sum]
  have hcard_pos : (0 : ℝ) < (Fintype.card (Fin (d - i.1) → Bool) : ℝ) := by
    have : 0 < Fintype.card (Fin (d - i.1) → Bool) := Fintype.card_pos
    exact_mod_cast this
  unfold avgSignRows
  rw [← Finset.mul_sum, hsum]
  field_simp [hcard_pos.ne']

/-- Uniform probability measure on `SignRows d m`. -/
noncomputable def unifSignMeasure (d m : ℕ) : Measure (SignRows d m) :=
  ((Fintype.card (SignRows d m) : ℝ≥0∞)⁻¹) • Measure.count

instance isProbabilityMeasure_unifSignMeasure (d m : ℕ) :
    IsProbabilityMeasure (unifSignMeasure d m) := by
  constructor
  unfold unifSignMeasure
  rw [Measure.smul_apply, smul_eq_mul, Measure.count_univ, ENat.card_eq_coe_fintype_card, ENat.toENNReal_coe]
  have hpos : (Fintype.card (SignRows d m) : ℝ≥0∞) ≠ 0 := by
    have : 0 < Fintype.card (SignRows d m) := Fintype.card_pos
    exact_mod_cast this.ne'
  exact ENNReal.inv_mul_cancel hpos (ENNReal.natCast_ne_top _)

lemma integral_unifSignMeasure {d m : ℕ} (F : SignRows d m → ℝ) :
    ∫ σ, F σ ∂(unifSignMeasure d m) = avgSignRows F := by
  unfold unifSignMeasure avgSignRows
  rw [integral_smul_measure]
  have hcount : ∫ σ, F σ ∂(Measure.count : Measure (SignRows d m)) = ∑ σ : SignRows d m, F σ := by
    rw [integral_fintype (Integrable.of_finite)]
    simp
  rw [hcount, smul_eq_mul]
  congr 1
  rw [ENNReal.toReal_inv, ENNReal.toReal_natCast]

/-- Clamp a real number to `[0, 1]`. -/
def clamp01 (x : ℝ) : ℝ := max 0 (min 1 x)

lemma clamp01_mem_Icc (x : ℝ) : clamp01 x ∈ Icc (0 : ℝ) 1 := by
  unfold clamp01
  exact ⟨le_max_left _ _, max_le (by norm_num) (min_le_left _ _)⟩

lemma clamp01_eq_of_mem {x : ℝ} (hx : x ∈ Icc (0 : ℝ) 1) : clamp01 x = x := by
  unfold clamp01
  rw [min_eq_right hx.2, max_eq_right hx.1]

lemma continuous_clamp01 : Continuous clamp01 :=
  continuous_const.max (continuous_const.min continuous_id)

/-- Measurability helper for functions on `SignRows d m × X` via finite sum decomposition. -/
lemma measurable_signRows_prod {d m : ℕ} {X : Type*} [MeasurableSpace X]
    (f : SignRows d m → X → ℝ) (hf : ∀ σ, Measurable (f σ)) :
    Measurable (fun p : SignRows d m × X => f p.1 p.2) := by
  classical
  have heq : (fun p : SignRows d m × X => f p.1 p.2) =
      fun p => ∑ σ : SignRows d m, if p.1 = σ then f σ p.2 else 0 := by
    ext p
    rw [Finset.sum_eq_single p.1]
    · simp
    · intro σ _ hne; simp [hne.symm]
    · intro h; exact absurd (Finset.mem_univ _) h
  rw [heq]
  refine Finset.measurable_fun_sum Finset.univ fun σ _ => ?_
  have hset : MeasurableSet {p : SignRows d m × X | p.1 = σ} := by
    change MeasurableSet (Prod.fst ⁻¹' {σ})
    exact measurable_fst (DiscreteMeasurableSpace.forall_measurableSet {σ})
  exact Measurable.ite hset ((hf σ).comp measurable_snd) measurable_const

end Helpers

section WeightedBlocksCore

variable {d m T : ℕ}

/-- Tail squared weight `R_i^2 = ∑_{j > i} α_j^2` (Eq. (9)). -/
def tailSq (α : Fin m → ℝ) (i : Fin m) : ℝ :=
  ∑ j : Fin m, if i.1 < j.1 then α j ^ 2 else 0

lemma tailSq_nonneg (α : Fin m → ℝ) (i : Fin m) : 0 ≤ tailSq α i :=
  Finset.sum_nonneg fun j _ => by split_ifs <;> positivity

/-- Block cap failure bound `δ_i` (Eq. (10)). -/
noncomputable def blockDelta (d m : ℕ) (α : Fin m → ℝ) (i : Fin m) : ℝ :=
  if 0 < tailSq α i then
    Real.exp (-((d - m + 1 : ℕ) : ℝ) * α i ^ 2 / (2 * tailSq α i))
  else 0

lemma blockDelta_nonneg (d m : ℕ) (α : Fin m → ℝ) (i : Fin m) : 0 ≤ blockDelta d m α i := by
  unfold blockDelta
  split_ifs
  · exact (Real.exp_pos _).le
  · exact le_rfl

/-- Null feedback parameter `s_t^0(y) = γ F_{i(t)}^0(y)`. -/
noncomputable def nullParam (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd : m ≤ d)
    (σ : SignRows d m) (α : Fin m → ℝ) (γ : ℝ) :
    Fin T → EuclideanSpace ℝ (Fin d) → ℝ :=
  fun t y => γ * nullNormLoss hmd σ α (blockOf m T hm1 hmT t) y

/-- Actual feedback parameter `s_t(y) = γ F_{i(t)}(y)`. -/
noncomputable def actualParam (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd : m ≤ d)
    (σ : SignRows d m) (α : Fin m → ℝ) (γ : ℝ) :
    Fin T → EuclideanSpace ℝ (Fin d) → ℝ :=
  fun t y => γ * actualNormLoss hmd σ α (blockOf m T hm1 hmT t) y

lemma measurable_nullParam (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd : m ≤ d)
    (σ : SignRows d m) {α : Fin m → ℝ} (_hα_pos : ∀ i, 0 < α i) (γ : ℝ) (t : Fin T) :
    Measurable (nullParam hm1 hmT hmd σ α γ t) :=
  measurable_const.mul (continuous_nullNormLoss hmd σ (α := α) (blockOf m T hm1 hmT t)).measurable

lemma measurable_actualParam (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd : m ≤ d)
    (σ : SignRows d m) {α : Fin m → ℝ} (hα_pos : ∀ i, 0 < α i) (γ : ℝ) (t : Fin T) :
    Measurable (actualParam hm1 hmT hmd σ α γ t) :=
  measurable_const.mul (continuous_actualNormLoss hmd σ hα_pos (blockOf m T hm1 hmT t)).measurable

lemma nullParam_range (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd : m ≤ d)
    (σ : SignRows d m) {α : Fin m → ℝ} {γ : ℝ}
    (hα_pos : ∀ i, 0 < α i) (hα_sum : ∑ i : Fin m, α i ^ 2 ≤ 1)
    (hγ0 : 0 ≤ γ) (hγ_le : ∀ i, γ ≤ α i / 4)
    (t : Fin T) {y : EuclideanSpace ℝ (Fin d)} (hy : y ∈ UnitBall d) :
    nullParam hm1 hmT hmd σ α γ t y ∈ Icc (0 : ℝ) (1 / 2) := by
  have hα_le1 : ∀ i, α i ≤ 1 := fun i => by
    have hsq : α i ^ 2 ≤ 1 :=
      le_trans (Finset.single_le_sum (fun j _ => sq_nonneg (α j)) (Finset.mem_univ i)) hα_sum
    nlinarith [hα_pos i]
  set i := blockOf m T hm1 hmT t
  have hF := actualNormLoss_le_nullNormLoss_le hmd σ hα_pos hα_le1 i hy
  have hF0 : 0 ≤ nullNormLoss hmd σ α i y := le_trans hF.1 hF.2.1
  refine ⟨mul_nonneg hγ0 hF0, ?_⟩
  calc γ * nullNormLoss hmd σ α i y
      ≤ (α i / 4) * (2 / α i) :=
        mul_le_mul (hγ_le i) hF.2.2 hF0 (div_nonneg (hα_pos i).le (by norm_num))
    _ = 1 / 2 := by field_simp [(hα_pos i).ne']; ring

lemma actualParam_range (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd : m ≤ d)
    (σ : SignRows d m) {α : Fin m → ℝ} {γ : ℝ}
    (hα_pos : ∀ i, 0 < α i) (hα_sum : ∑ i : Fin m, α i ^ 2 ≤ 1)
    (hγ0 : 0 ≤ γ) (hγ_le : ∀ i, γ ≤ α i / 4)
    (t : Fin T) {y : EuclideanSpace ℝ (Fin d)} (hy : y ∈ UnitBall d) :
    actualParam hm1 hmT hmd σ α γ t y ∈ Icc (0 : ℝ) (1 / 2) := by
  have hα_le1 : ∀ i, α i ≤ 1 := fun i => by
    have hsq : α i ^ 2 ≤ 1 :=
      le_trans (Finset.single_le_sum (fun j _ => sq_nonneg (α j)) (Finset.mem_univ i)) hα_sum
    nlinarith [hα_pos i]
  set i := blockOf m T hm1 hmT t
  have hF := actualNormLoss_le_nullNormLoss_le hmd σ hα_pos hα_le1 i hy
  refine ⟨mul_nonneg hγ0 hF.1, ?_⟩
  calc γ * actualNormLoss hmd σ α i y
      ≤ (α i / 4) * (2 / α i) :=
        mul_le_mul (hγ_le i) (le_trans hF.2.1 hF.2.2) hF.1
          (div_nonneg (hα_pos i).le (by norm_num))
    _ = 1 / 2 := by field_simp [(hα_pos i).ne']; ring

/-- Continuity of `frameProj` in `y`. -/
lemma continuous_frameProj (hmd : m ≤ d) (σ : SignRows d m) (i : Fin m) :
    Continuous (frameProj hmd σ i) := by
  have heq : frameProj hmd σ i =
      fun y => ∑ l : Fin (d - i.1), inner ℝ (frameBasis hmd σ i l) y • frameBasis hmd σ i l :=
    funext (frameProj_eq_sum_basis hmd σ i)
  rw [heq]
  fun_prop

/-- Measurability of the truncated feature vector `featureVec` in `y`. -/
lemma measurable_featureVec (hmd : m ≤ d) (σ : SignRows d m) (α : Fin m → ℝ) (i : Fin m) :
    Measurable (featureVec hmd σ α i) := by
  have heq : featureVec hmd σ α i =
      fun y => if ‖frameProj hmd σ i y‖ ≤ 5 * α i then
        WithLp.toLp 2 (fun l : Fin (d - i.1) => inner ℝ (frameBasis hmd σ i l) y / α i)
      else 0 := by
    ext y l
    by_cases h : ‖frameProj hmd σ i y‖ ≤ 5 * α i <;> simp [featureVec, h]
  rw [heq]
  have hset : MeasurableSet {y : EuclideanSpace ℝ (Fin d) | ‖frameProj hmd σ i y‖ ≤ 5 * α i} :=
    isClosed_le (continuous_frameProj hmd σ i).norm continuous_const |>.measurableSet
  have hcont : Continuous (fun y : EuclideanSpace ℝ (Fin d) =>
      WithLp.toLp 2 (fun l : Fin (d - i.1) => inner ℝ (frameBasis hmd σ i l) y / α i)) := by
    refine (PiLp.continuous_toLp 2 (fun _ : Fin (d - i.1) => ℝ)).comp ?_
    exact continuous_pi fun l => (continuous_const.inner continuous_id).div_const (α i)
  exact Measurable.ite hset hcont.measurable measurable_const

/-- Marginalization for `seqDensityPos` on the product space `π.seedLaw.prod (unifCube T)`. -/
lemma integral_mul_seqDensityPos_marginal (π : Policy d T)
    (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hparam_meas : ∀ t, Measurable (param t))
    (hparam_range : ∀ t, ∀ y ∈ UnitBall d, param t y ∈ Icc (0 : ℝ) (1 / 2))
    {k : ℕ} (hk : k ≤ T) {Φ : π.Seed × (Fin T → ℝ) → ℝ}
    (hΦ_meas : letI := π.measSeed; Measurable Φ)
    (hΦ_bdd : ∃ C, ∀ s z, (∀ t, z t ∈ Icc (0 : ℝ) 1) → |Φ (s, z)| ≤ C)
    (hΦ_lt : ∀ s z₁ z₂, (∀ t : Fin T, t.1 < k → z₁ t = z₂ t) → Φ (s, z₁) = Φ (s, z₂)) :
    letI := π.measSeed
    letI := π.isProb
    let μ := π.seedLaw.prod (unifCube T)
    ∫ q, Φ q * seqDensityPos π param T q ∂μ =
      ∫ q, Φ q * seqDensityPos π param k q ∂μ := by
  let _ := π.measSeed
  let _ := π.isProb
  let μ := π.seedLaw.prod (unifCube T)
  have _ : IsProbabilityMeasure μ := inferInstance
  obtain ⟨C, hC⟩ := hΦ_bdd
  have hC0 : 0 ≤ max C 0 := le_max_right _ _
  have hint : ∀ n : ℕ, n ≤ T →
      Integrable (fun q : π.Seed × (Fin T → ℝ) => Φ q * seqDensityPos π param n q) μ := by
    intro n _
    refine Integrable.mono' (integrable_const (max C 0 * (2 : ℝ) ^ T)) ?_ ?_
    · exact (hΦ_meas.mul (measurable_seqDensityPos π param hparam_meas n)).aestronglyMeasurable
    · filter_upwards [Measure.quasiMeasurePreserving_snd.ae (ae_mem_Icc_unifCube T)] with q hq
      have hbd := seqDensityPos_bounds π param hparam_range n q
      rw [Real.norm_eq_abs, abs_mul, abs_of_pos (seqDensityPos_pos π param hparam_range n q)]
      exact mul_le_mul (le_trans (hC q.1 q.2 hq) (le_max_left _ _)) hbd.2
        (seqDensityPos_pos π param hparam_range n q).le hC0
  dsimp only
  rw [MeasureTheory.integral_prod _ (hint T le_rfl),
      MeasureTheory.integral_prod _ (hint k hk)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun s => ?_)
  have haeT : (fun z => Φ (s, z) * seqDensityPos π param T (s, z)) =ᵐ[unifCube T]
      (fun z => Φ (s, z) * seqDensity π param s z T) := by
    filter_upwards [ae_mem_Icc_unifCube T] with z hz
    simp [seqDensityPos, hz]
  have haek : (fun z => Φ (s, z) * seqDensityPos π param k (s, z)) =ᵐ[unifCube T]
      (fun z => Φ (s, z) * seqDensity π param s z k) := by
    filter_upwards [ae_mem_Icc_unifCube T] with z hz
    simp [seqDensityPos, hz]
  dsimp only
  rw [integral_congr_ae haeT, integral_congr_ae haek]
  have hΦ_s : Measurable (fun z : Fin T → ℝ => Φ (s, z)) :=
    @Measurable.of_uncurry_left π.Seed (Fin T → ℝ) ℝ π.measSeed _ _ (fun s' z => Φ (s', z)) hΦ_meas s
  exact integral_mul_seqDensity_marginal π param hparam_meas hparam_range s hk hΦ_s
    ⟨C, fun z hz => hC s z hz⟩ (fun z₁ z₂ h => hΦ_lt s z₁ z₂ h)

/-- Null cost lower bound (`eq:nullcost`): for every round `t`,
`av_σ E_{Q_σ}[F_{i(t)}^0(Y_t)] ≥ 3 / 4`. -/
lemma null_cost_ge_three_fourths (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd2 : 2 * m ≤ d)
    (hd : 4096 ≤ d)
    (π : Policy d T) {α : Fin m → ℝ} {γ : ℝ}
    (hα_pos : ∀ i, 0 < α i) (hα_sum : ∑ i : Fin m, α i ^ 2 ≤ 1)
    (hγ0 : 0 ≤ γ) (hγ_le : ∀ i, γ ≤ α i / 4)
    (hγ_scale : γ ≤ (1 / 10000 : ℝ) * (d : ℝ) * Real.sqrt ((m : ℝ) / (T : ℝ)))
    (t : Fin T) :
    letI := π.measSeed
    letI := π.isProb
    let μ := π.seedLaw.prod (unifCube T)
    (3 / 4 : ℝ) ≤ avgSignRows (fun σ : SignRows d m =>
      ∫ q, nullNormLoss (by omega : m ≤ d) σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t) *
        seqDensityPos π (nullParam hm1 hmT (by omega) σ α γ) T q ∂μ) := by
  let _ := π.measSeed
  let _ := π.isProb
  let μ := π.seedLaw.prod (unifCube T)
  have _ : IsProbabilityMeasure μ := inferInstance
  have hmd : m ≤ d := by omega
  have hα_le1 : ∀ j, α j ≤ 1 := fun j => by
    have hsq : α j ^ 2 ≤ 1 :=
      le_trans (Finset.single_le_sum (fun r _ => sq_nonneg (α r)) (Finset.mem_univ j)) hα_sum
    nlinarith [hα_pos j]
  set i := blockOf m T hm1 hmT t
  have hp_ge : d / 2 ≤ d - i.1 := by omega
  have hp_pos_nat : 0 < d - i.1 := by omega
  have hp_pos : (0 : ℝ) < ((d - i.1 : ℕ) : ℝ) := by exact_mod_cast hp_pos_nat
  have hp_half : (d : ℝ) / 2 ≤ ((d - i.1 : ℕ) : ℝ) := by
    have h2 : d ≤ 2 * (d - i.1) := by omega
    have h2r : (d : ℝ) ≤ 2 * ((d - i.1 : ℕ) : ℝ) := by exact_mod_cast h2
    linarith
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 0 < m)
  have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast (by omega : 0 < T)
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
  -- Step 1: Marginalize from `T` down to `t.1`.
  have hmarg : ∀ σ : SignRows d m,
      ∫ q, nullNormLoss hmd σ α i (histAction π q.1 q.2 t) *
        seqDensityPos π (nullParam hm1 hmT hmd σ α γ) T q ∂μ =
      ∫ q, nullNormLoss hmd σ α i (histAction π q.1 q.2 t) *
        seqDensityPos π (nullParam hm1 hmT hmd σ α γ) t.1 q ∂μ := fun σ => by
    have hΦ_meas : Measurable (fun q : π.Seed × (Fin T → ℝ) =>
        nullNormLoss hmd σ α i (histAction π q.1 q.2 t)) :=
      (continuous_nullNormLoss hmd σ (α := α) i).measurable.comp (measurable_histAction π t)
    have hΦ_bdd : ∃ C, ∀ s z, (∀ r, z r ∈ Icc (0 : ℝ) 1) →
        |nullNormLoss hmd σ α i (histAction π s z t)| ≤ C := by
      refine ⟨2 / α i, fun s z _ => ?_⟩
      have hF := actualNormLoss_le_nullNormLoss_le hmd σ hα_pos hα_le1 i (histAction_mem π s z t)
      rw [abs_of_nonneg (le_trans hF.1 hF.2.1)]
      exact hF.2.2
    have hΦ_lt : ∀ s z₁ z₂, (∀ r : Fin T, r.1 < t.1 → z₁ r = z₂ r) →
        nullNormLoss hmd σ α i (histAction π s z₁ t) =
          nullNormLoss hmd σ α i (histAction π s z₂ t) := fun s z₁ z₂ h => by
      rw [histAction_congr_lt π s t h]
    exact integral_mul_seqDensityPos_marginal π (nullParam hm1 hmT hmd σ α γ)
      (measurable_nullParam hm1 hmT hmd σ hα_pos γ)
      (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy)
      t.isLt.le hΦ_meas hΦ_bdd hΦ_lt
  dsimp only
  rw [congrArg avgSignRows (funext hmarg)]
  -- Step 2: Split out row `i` using `avgSignRows_eq_avg_updateRow`.
  rw [avgSignRows_eq_avg_updateRow i]
  rw [← avgSignRows_const (3 / 4 : ℝ)]
  refine avgSignRows_mono fun σ₀ => ?_
  -- Fix prefix `σ₀`, vary row `τ : Fin (d - i.1) → Bool`.
  let p := d - i.1
  let param_τ : (Fin p → Bool) → Fin T → EuclideanSpace ℝ (Fin d) → ℝ :=
    fun τ => nullParam hm1 hmT hmd (Function.update σ₀ i τ) α γ
  let Active : Finset (Fin T) := Finset.univ.filter fun s : Fin T => s.1 < t.1 ∧ blockOf m T hm1 hmT s = i
  let v : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin p) := featureVec hmd σ₀ α i
  let W : π.Seed → (Fin T → ℝ) → EuclideanSpace ℝ (Fin p) := fun s z => v (histAction π s z t)
  have hActive_card : (Active.card : ℝ) ≤ 2 * (T : ℝ) / (m : ℝ) := by
    have hsub : Active ⊆ Finset.univ.filter (fun s : Fin T => blockOf m T hm1 hmT s = i) := by
      intro s hs
      simp only [Active, Finset.mem_filter, Finset.mem_univ, true_and] at hs ⊢
      exact hs.2
    have hc1 : (Active.card : ℝ) ≤ ((Finset.univ.filter (fun s : Fin T => blockOf m T hm1 hmT s = i)).card : ℝ) := by
      exact_mod_cast Finset.card_le_card hsub
    exact le_trans hc1 (card_rounds_in_block_le m T hm1 hmT i)
  have hparam_meas : ∀ τ r, Measurable (param_τ τ r) := fun τ r =>
    measurable_nullParam hm1 hmT hmd (Function.update σ₀ i τ) hα_pos γ r
  have hparam_range : ∀ τ r, ∀ y ∈ UnitBall d, param_τ τ r y ∈ Icc (0 : ℝ) (1 / 2) := fun τ r y hy =>
    nullParam_range hm1 hmT hmd (Function.update σ₀ i τ) hα_pos hα_sum hγ0 hγ_le r hy
  have hparam_indep : ∀ τ₁ τ₂ (r : Fin T), r.1 < t.1 → r ∉ Active → param_τ τ₁ r = param_τ τ₂ r := by
    intro τ₁ τ₂ r hr hrnot
    have hne_i : blockOf m T hm1 hmT r ≠ i := by
      intro heq
      exact hrnot (Finset.mem_filter.mpr ⟨Finset.mem_univ r, hr, heq⟩)
    have hle_i : blockOf m T hm1 hmT r ≤ i := blockOf_mono m T hm1 hmT hr.le
    have hlt_i : (blockOf m T hm1 hmT r).1 < i.1 := by
      have : blockOf m T hm1 hmT r < i := lt_of_le_of_ne hle_i hne_i
      exact this
    ext y
    dsimp [param_τ, nullParam]
    congr 1
    refine nullNormLoss_congr_le hmd α (blockOf m T hm1 hmT r) ?_ y
    intro j hj
    have hji : j ≠ i := fun h => by subst h; omega
    simp [Function.update_of_ne hji]
  have hupd_flip : ∀ (τ : Fin p → Bool) (l : Fin p),
      Function.update σ₀ i (flipVec τ l) = flipSignRow (Function.update σ₀ i τ) i l := by
    intro τ l
    ext j k
    by_cases hj : j = i
    · subst hj
      by_cases hk : k = l
      · subst hk; simp [flipSignRow, flipVec]
      · simp [flipSignRow, flipVec, hk]
    · simp [flipSignRow, hj]
  have hv_congr : ∀ (τ : Fin p → Bool) (y : EuclideanSpace ℝ (Fin d)),
      featureVec hmd (Function.update σ₀ i τ) α i y = v y := fun τ y =>
    featureVec_congr_lt hmd α i (fun j hj => by
      have hne : j ≠ i := fun h => by subst h; omega
      simp [Function.update_of_ne hne]) y
  have hflip : ∀ τ (l : Fin p) (r : Fin T), r ∈ Active → ∀ y ∈ UnitBall d,
      |param_τ τ r y - param_τ (flipVec τ l) r y| ≤
        (2 * γ / Real.sqrt (p : ℝ)) * |v y l| := by
    intro τ l r hr y _
    have hbr : blockOf m T hm1 hmT r = i := (Finset.mem_filter.mp hr).2.2
    dsimp [param_τ, nullParam]
    rw [hbr, hupd_flip τ l, ← hv_congr τ y]
    exact abs_nullNormLoss_flip_le hmd (Function.update σ₀ i τ) hα_pos hγ0 i l y
  have hW_meas : Measurable (Function.uncurry W) :=
    (measurable_featureVec hmd σ₀ α i).comp (measurable_histAction π t)
  have hW_norm : ∀ s z, ‖W s z‖ ≤ 5 := fun s z =>
    norm_featureVec_le hmd σ₀ hα_pos i (histAction π s z t)
  have hase := adaptive_sign_estimation hp_pos_nat π t.1 t.isLt.le Active param_τ v W
    (by linarith : 0 ≤ 2 * γ) (by norm_num : (0 : ℝ) ≤ 5) (by norm_num : (0 : ℝ) ≤ 5)
    hparam_meas hparam_range hparam_indep
    (fun y _ => norm_featureVec_le hmd σ₀ hα_pos i y)
    hflip hW_meas hW_norm
  -- Bound the RHS of Lemma 9 by `1 / 4`.
  have hrhs_le : Real.sqrt 54 * (2 * γ) * 5 * 5 * Real.sqrt (Active.card : ℝ) / (p : ℝ) ≤ 1 / 4 := by
    have hsqrt_act : Real.sqrt (Active.card : ℝ) ≤ Real.sqrt (2 * (T : ℝ) / (m : ℝ)) :=
      Real.sqrt_le_sqrt hActive_card
    have hprod_sqrt : Real.sqrt ((m : ℝ) / (T : ℝ)) * Real.sqrt (2 * (T : ℝ) / (m : ℝ)) = Real.sqrt 2 := by
      rw [← Real.sqrt_mul (by positivity)]
      congr 1
      field_simp [hm_pos.ne', hT_pos.ne']
    have hnum_le : Real.sqrt 54 * (2 * γ) * 5 * 5 * Real.sqrt (Active.card : ℝ) ≤
        50 * Real.sqrt 54 * ((1 / 10000 : ℝ) * (d : ℝ) * Real.sqrt ((m : ℝ) / (T : ℝ))) *
          Real.sqrt (2 * (T : ℝ) / (m : ℝ)) := by
      have h1 : Real.sqrt 54 * (2 * γ) * 5 * 5 = 50 * Real.sqrt 54 * γ := by ring
      rw [h1]
      gcongr
    have hnum_simp :
        50 * Real.sqrt 54 * ((1 / 10000 : ℝ) * (d : ℝ) * Real.sqrt ((m : ℝ) / (T : ℝ))) *
            Real.sqrt (2 * (T : ℝ) / (m : ℝ)) =
          50 * (1 / 10000 : ℝ) * (d : ℝ) * Real.sqrt 108 := by
      have h108 : Real.sqrt 54 * Real.sqrt 2 = Real.sqrt 108 := by
        rw [← Real.sqrt_mul (by norm_num)]; norm_num
      calc 50 * Real.sqrt 54 * ((1 / 10000 : ℝ) * (d : ℝ) * Real.sqrt ((m : ℝ) / (T : ℝ))) *
              Real.sqrt (2 * (T : ℝ) / (m : ℝ))
          = 50 * (1 / 10000 : ℝ) * (d : ℝ) * Real.sqrt 54 *
              (Real.sqrt ((m : ℝ) / (T : ℝ)) * Real.sqrt (2 * (T : ℝ) / (m : ℝ))) := by ring
        _ = 50 * (1 / 10000 : ℝ) * (d : ℝ) * (Real.sqrt 54 * Real.sqrt 2) := by
              rw [hprod_sqrt]; ring
        _ = 50 * (1 / 10000 : ℝ) * (d : ℝ) * Real.sqrt 108 := by rw [h108]
    have hdiv_le : Real.sqrt 54 * (2 * γ) * 5 * 5 * Real.sqrt (Active.card : ℝ) / (p : ℝ) ≤
        (50 * (1 / 10000 : ℝ) * (d : ℝ) * Real.sqrt 108) / ((d : ℝ) / 2) := by
      exact div_le_div₀ (by positivity) (hnum_le.trans_eq hnum_simp) (by positivity) hp_half
    have hfrac : (50 * (1 / 10000 : ℝ) * (d : ℝ) * Real.sqrt 108) / ((d : ℝ) / 2) =
        (1 / 100 : ℝ) * Real.sqrt 108 := by
      field_simp [hd_pos.ne']; ring
    have h108_lt : (1 / 100 : ℝ) * Real.sqrt 108 ≤ 1 / 4 := by
      have hsq : Real.sqrt 108 ^ 2 = 108 := Real.sq_sqrt (by norm_num)
      nlinarith [Real.sqrt_nonneg 108]
    linarith
  -- Step 3: Compare `nullNormLoss ≥ 1 - ⟨τ/√p, W⟩` under `seqDensityPos` and average over `τ`.
  have htau_lb : ∀ τ : Fin p → Bool,
      1 - ∫ q, (∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l) *
          seqDensity π (param_τ τ) q.1 q.2 t.1 ∂μ ≤
        ∫ q, nullNormLoss hmd (Function.update σ₀ i τ) α i (histAction π q.1 q.2 t) *
          seqDensityPos π (param_τ τ) t.1 q ∂μ := by
    intro τ
    have hae_corr :
        (fun q : π.Seed × (Fin T → ℝ) =>
            (∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l) *
              seqDensity π (param_τ τ) q.1 q.2 t.1) =ᵐ[μ]
        (fun q =>
            (∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l) *
              seqDensityPos π (param_τ τ) t.1 q) := by
      filter_upwards [seqDensityPos_ae π (param_τ τ) t.1] with q hq
      rw [hq]
    rw [integral_congr_ae hae_corr]
    have hQone : ∫ q, seqDensityPos π (param_τ τ) t.1 q ∂μ = 1 :=
      integral_seqDensityPos_one π (param_τ τ) (hparam_meas τ) (hparam_range τ) t.1 t.isLt.le
    have hQint : Integrable (seqDensityPos π (param_τ τ) t.1) μ :=
      integrable_seqDensityPos π (param_τ τ) (hparam_meas τ) (hparam_range τ) t.1
    have hcorr_int : Integrable (fun q : π.Seed × (Fin T → ℝ) =>
        (∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l) *
          seqDensityPos π (param_τ τ) t.1 q) μ := by
      refine Integrable.mono' (integrable_const ((p : ℝ) * 5 * (2 : ℝ) ^ T)) ?_ ?_
      · have hm1 : Measurable (fun q : π.Seed × (Fin T → ℝ) =>
            ∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l) := by
          refine Finset.measurable_fun_sum Finset.univ fun l _ => measurable_const.mul ?_
          exact (EuclideanSpace.proj l).continuous.measurable.comp hW_meas
        exact (hm1.mul (measurable_seqDensityPos π (param_τ τ) (hparam_meas τ) t.1)).aestronglyMeasurable
      · filter_upwards with q
        have hbd := seqDensityPos_bounds π (param_τ τ) (hparam_range τ) t.1 q
        have hpos := seqDensityPos_pos π (param_τ τ) (hparam_range τ) t.1 q
        have hsum_abs : |∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l| ≤ (p : ℝ) * 5 := by
          calc |∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l|
              ≤ ∑ l : Fin p, |(signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l| :=
                Finset.abs_sum_le_sum_abs _ _
            _ ≤ ∑ _l : Fin p, (5 : ℝ) := by
                refine Finset.sum_le_sum fun l _ => ?_
                rw [abs_mul, abs_div, abs_signVal, abs_of_pos (Real.sqrt_pos.mpr hp_pos)]
                have h1 : (1 : ℝ) / Real.sqrt (p : ℝ) ≤ 1 := by
                  have hp1 : (1 : ℝ) ≤ (p : ℝ) := by exact_mod_cast hp_pos_nat
                  have hsp1 : (1 : ℝ) ≤ Real.sqrt (p : ℝ) := by
                    rw [← Real.sqrt_one]; exact Real.sqrt_le_sqrt hp1
                  exact div_le_one_of_le₀ hsp1 (by positivity)
                have hWl : |W q.1 q.2 l| ≤ 5 := le_trans (by
                  simpa [Real.norm_eq_abs] using PiLp.norm_apply_le (W q.1 q.2) l) (hW_norm q.1 q.2)
                calc 1 / Real.sqrt (p : ℝ) * |W q.1 q.2 l|
                    ≤ 1 * 5 := mul_le_mul h1 hWl (abs_nonneg _) zero_le_one
                  _ = 5 := one_mul 5
            _ = (p : ℝ) * 5 := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        rw [Real.norm_eq_abs, abs_mul, abs_of_pos hpos]
        exact mul_le_mul hsum_abs hbd.2 hpos.le (by positivity)
    have hloss_int : Integrable (fun q : π.Seed × (Fin T → ℝ) =>
        nullNormLoss hmd (Function.update σ₀ i τ) α i (histAction π q.1 q.2 t) *
          seqDensityPos π (param_τ τ) t.1 q) μ := by
      refine Integrable.mono' (integrable_const ((2 / α i) * (2 : ℝ) ^ T)) ?_ ?_
      · exact (((continuous_nullNormLoss hmd (Function.update σ₀ i τ) (α := α) i).measurable.comp
          (measurable_histAction π t)).mul
          (measurable_seqDensityPos π (param_τ τ) (hparam_meas τ) t.1)).aestronglyMeasurable
      · filter_upwards with q
        have hF := actualNormLoss_le_nullNormLoss_le hmd (Function.update σ₀ i τ) hα_pos hα_le1 i
          (histAction_mem π q.1 q.2 t)
        have hbd := seqDensityPos_bounds π (param_τ τ) (hparam_range τ) t.1 q
        have hpos := seqDensityPos_pos π (param_τ τ) (hparam_range τ) t.1 q
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (le_trans hF.1 hF.2.1), abs_of_pos hpos]
        exact mul_le_mul hF.2.2 hbd.2 hpos.le (div_nonneg (by norm_num) (hα_pos i).le)
    rw [← hQone, ← integral_sub hQint hcorr_int]
    refine integral_mono (hQint.sub hcorr_int) hloss_int fun q => ?_
    have hpos := seqDensityPos_pos π (param_τ τ) (hparam_range τ) t.1 q
    have hge := nullNormLoss_ge_one_sub_feature hmd (Function.update σ₀ i τ) hα_pos i (histAction π q.1 q.2 t)
    simp only [Function.update_self, hv_congr τ] at hge
    have hlhs : seqDensityPos π (param_τ τ) t.1 q -
        (∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l) *
          seqDensityPos π (param_τ τ) t.1 q =
        (1 - ∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l) *
          seqDensityPos π (param_τ τ) t.1 q := by ring
    rw [hlhs]
    exact mul_le_mul_of_nonneg_right hge hpos.le
  -- Average `htau_lb` over `τ : Fin p → Bool`.
  have hcard_pos : (0 : ℝ) < (Fintype.card (Fin p → Bool) : ℝ) := by
    have : 0 < Fintype.card (Fin p → Bool) := Fintype.card_pos
    exact_mod_cast this
  have havg_lb :
      1 - (Fintype.card (Fin p → Bool) : ℝ)⁻¹ * ∑ τ : Fin p → Bool,
          ∫ q, (∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l) *
            seqDensity π (param_τ τ) q.1 q.2 t.1 ∂μ ≤
        (Fintype.card (Fin p → Bool) : ℝ)⁻¹ * ∑ τ : Fin p → Bool,
          ∫ q, nullNormLoss hmd (Function.update σ₀ i τ) α i (histAction π q.1 q.2 t) *
            seqDensityPos π (param_τ τ) t.1 q ∂μ := by
    have h1 := mul_le_mul_of_nonneg_left (Finset.sum_le_sum (s := (Finset.univ : Finset (Fin p → Bool))) fun τ _ => htau_lb τ) (inv_nonneg.mpr hcard_pos.le)
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one, mul_sub,
      inv_mul_cancel₀ hcard_pos.ne'] at h1
    exact h1
  have habs_le : (Fintype.card (Fin p → Bool) : ℝ)⁻¹ * ∑ τ : Fin p → Bool,
        ∫ q, (∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l) *
          seqDensity π (param_τ τ) q.1 q.2 t.1 ∂μ ≤ 1 / 4 :=
    le_trans (le_abs_self _) (le_trans hase hrhs_le)
  linarith

/-- Backward-induction subgaussian MGF bound over future sign rows `j > i` (for Lemma 10). -/
lemma avgSignRows_future_mgf_le (hmd : m ≤ d) (α : Fin m → ℝ) (i : Fin m)
    (H : SignRows d m → ℝ) (u : SignRows d m → EuclideanSpace ℝ (Fin d))
    (hH_nn : ∀ σ, 0 ≤ H σ)
    (hH_le : ∀ σ₁ σ₂, (∀ j : Fin m, j.1 ≤ i.1 → σ₁ j = σ₂ j) → H σ₁ = H σ₂)
    (hu_le : ∀ σ₁ σ₂, (∀ j : Fin m, j.1 ≤ i.1 → σ₁ j = σ₂ j) → u σ₁ = u σ₂)
    (hu_norm : ∀ σ, ‖u σ‖ ≤ 1)
    {s : ℝ} :
    avgSignRows (fun σ => H σ * Real.exp (s * inner ℝ (u σ) (comparatorFuture hmd σ α i))) ≤
      Real.exp (s ^ 2 * tailSq α i / (2 * ((d - m + 1 : ℕ) : ℝ))) * avgSignRows H := by
  have hpstar_pos : (0 : ℝ) < ((d - m + 1 : ℕ) : ℝ) := by positivity
  -- Generalize to prefix `k` with `i.1 + 1 ≤ k ≤ m`.
  let partSum : ℕ → SignRows d m → ℝ := fun k σ =>
    ∑ j : Fin m, if i.1 < j.1 ∧ j.1 < k then α j * inner ℝ (u σ) (frameAxis hmd σ j) else 0
  let partSq : ℕ → ℝ := fun k =>
    ∑ j : Fin m, if i.1 < j.1 ∧ j.1 < k then α j ^ 2 else 0
  have hind : ∀ k : ℕ, k ≤ m →
      avgSignRows (fun σ => H σ * Real.exp (s * partSum k σ)) ≤
        Real.exp (s ^ 2 * partSq k / (2 * ((d - m + 1 : ℕ) : ℝ))) * avgSignRows H := by
    intro k
    induction k with
    | zero =>
      intro _
      have hps0 : ∀ σ, partSum 0 σ = 0 := fun σ => Finset.sum_eq_zero fun j _ => by simp
      have hsq0 : partSq 0 = 0 := Finset.sum_eq_zero fun j _ => by simp
      simp [hps0, hsq0]
    | succ k ih =>
      intro hk
      by_cases hki : i.1 < k
      · let j0 : Fin m := ⟨k, hk⟩
        have hj0_pos_nat : 0 < d - j0.1 := by omega
        have hj0_ge : ((d - m + 1 : ℕ) : ℝ) ≤ ((d - j0.1 : ℕ) : ℝ) := by
          have : d - m + 1 ≤ d - j0.1 := by omega
          exact_mod_cast this
        have hsplit_sum : ∀ σ, partSum (k + 1) σ =
            partSum k σ + α j0 * inner ℝ (u σ) (frameAxis hmd σ j0) := by
          intro σ
          dsimp [partSum]
          have hadd :
              (∑ j : Fin m, if i.1 < j.1 ∧ j.1 < k + 1 then α j * inner ℝ (u σ) (frameAxis hmd σ j) else 0) =
              (∑ j : Fin m, if i.1 < j.1 ∧ j.1 < k then α j * inner ℝ (u σ) (frameAxis hmd σ j) else 0) +
              (∑ j : Fin m, if j = j0 then α j * inner ℝ (u σ) (frameAxis hmd σ j) else 0) := by
            rw [← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun j _ => ?_
            by_cases hlt : j.1 < k
            · have hne : j ≠ j0 := fun h => by subst h; simp [j0] at hlt
              have hlt1 : j.1 < k + 1 := Nat.lt_succ_of_lt hlt
              simp [hlt, hlt1, hne]
            · by_cases heq : j = j0
              · subst heq; simp [j0, hki]
              · have hnlt : ¬(j.1 < k + 1) := by
                  intro h1; apply heq
                  exact Fin.ext (Nat.eq_of_le_of_lt_succ (Nat.le_of_not_lt hlt) h1)
                simp [hlt, heq, hnlt]
          rw [hadd, Finset.sum_ite_eq' Finset.univ j0]
          simp
        have hsplit_sq : partSq (k + 1) = partSq k + α j0 ^ 2 := by
          dsimp [partSq]
          have hadd :
              (∑ j : Fin m, if i.1 < j.1 ∧ j.1 < k + 1 then α j ^ 2 else 0) =
              (∑ j : Fin m, if i.1 < j.1 ∧ j.1 < k then α j ^ 2 else 0) +
              (∑ j : Fin m, if j = j0 then α j ^ 2 else 0) := by
            rw [← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun j _ => ?_
            by_cases hlt : j.1 < k
            · have hne : j ≠ j0 := fun h => by subst h; simp [j0] at hlt
              have hlt1 : j.1 < k + 1 := Nat.lt_succ_of_lt hlt
              simp [hlt, hlt1, hne]
            · by_cases heq : j = j0
              · subst heq; simp [j0, hki]
              · have hnlt : ¬(j.1 < k + 1) := by
                  intro h1; apply heq
                  exact Fin.ext (Nat.eq_of_le_of_lt_succ (Nat.le_of_not_lt hlt) h1)
                simp [hlt, heq, hnlt]
          rw [hadd, Finset.sum_ite_eq' Finset.univ j0]
          simp
        rw [avgSignRows_eq_avg_updateRow j0]
        have hstep_le : ∀ σ : SignRows d m,
            (Fintype.card (Fin (d - j0.1) → Bool) : ℝ)⁻¹ *
              ∑ τ : Fin (d - j0.1) → Bool,
                H (Function.update σ j0 τ) * Real.exp (s * partSum (k + 1) (Function.update σ j0 τ)) ≤
            Real.exp (s ^ 2 * α j0 ^ 2 / (2 * ((d - m + 1 : ℕ) : ℝ))) *
              (H σ * Real.exp (s * partSum k σ)) := by
          intro σ
          have hpre_eq : ∀ τ : Fin (d - j0.1) → Bool, ∀ j : Fin m, j.1 < k →
              Function.update σ j0 τ j = σ j := fun τ j hj =>
            Function.update_of_ne (fun h => by subst h; simp [j0] at hj) _ _
          have hH_inv : ∀ τ, H (Function.update σ j0 τ) = H σ := fun τ =>
            hH_le _ _ fun j hj => hpre_eq τ j (lt_of_le_of_lt hj hki)
          have hu_inv : ∀ τ, u (Function.update σ j0 τ) = u σ := fun τ =>
            hu_le _ _ fun j hj => hpre_eq τ j (lt_of_le_of_lt hj hki)
          have hps_inv : ∀ τ, partSum k (Function.update σ j0 τ) = partSum k σ := fun τ => by
            dsimp [partSum]
            refine Finset.sum_congr rfl fun j _ => ?_
            split_ifs with hj
            · rw [hu_inv τ, frameAxis_congr_le hmd j (fun r hr => hpre_eq τ r (lt_of_le_of_lt hr hj.2))]
            · rfl
          have hbasis_inv : ∀ τ, frameBasis hmd (Function.update σ j0 τ) j0 = frameBasis hmd σ j0 := fun τ =>
            frameBasis_congr_lt hmd j0 (fun r hr => hpre_eq τ r hr)
          let c : Fin (d - j0.1) → ℝ := fun l =>
            s * α j0 * inner ℝ (u σ) (frameBasis hmd σ j0 l) / Real.sqrt ((d - j0.1 : ℕ) : ℝ)
          have hterm_eq : ∀ τ : Fin (d - j0.1) → Bool,
              H (Function.update σ j0 τ) * Real.exp (s * partSum (k + 1) (Function.update σ j0 τ)) =
                (H σ * Real.exp (s * partSum k σ)) *
                  Real.exp (∑ l : Fin (d - j0.1), signVal (τ l) * c l) := by
            intro τ
            rw [hH_inv τ, hsplit_sum, hps_inv τ, hu_inv τ, mul_add, Real.exp_add]
            have hinner : s * (α j0 * inner ℝ (u σ) (frameAxis hmd (Function.update σ j0 τ) j0)) =
                ∑ l : Fin (d - j0.1), signVal (τ l) * c l := by
              rw [real_inner_comm, inner_frameAxis_eq_sum hmd (Function.update σ j0 τ) j0]
              simp only [Function.update_self, hbasis_inv τ, Finset.mul_sum]
              refine Finset.sum_congr rfl fun l _ => ?_
              dsimp [c]
              rw [real_inner_comm]
              ring
            rw [hinner]
            ring
          simp_rw [hterm_eq]
          rw [← Finset.mul_sum]
          have hrearr :
              (Fintype.card (Fin (d - j0.1) → Bool) : ℝ)⁻¹ *
                (H σ * Real.exp (s * partSum k σ) *
                  ∑ τ : Fin (d - j0.1) → Bool, Real.exp (∑ l : Fin (d - j0.1), signVal (τ l) * c l)) =
              (H σ * Real.exp (s * partSum k σ)) *
                ((Fintype.card (Fin (d - j0.1) → Bool) : ℝ)⁻¹ *
                  ∑ τ : Fin (d - j0.1) → Bool, Real.exp (∑ l : Fin (d - j0.1), signVal (τ l) * c l)) := by
            ring
          rw [hrearr]
          have hmgf := avgBoolProd_exp_le c
          have hcsq : (∑ l : Fin (d - j0.1), c l ^ 2) / 2 ≤
              s ^ 2 * α j0 ^ 2 / (2 * ((d - m + 1 : ℕ) : ℝ)) := by
            have hsum_c : ∑ l : Fin (d - j0.1), c l ^ 2 =
                (s ^ 2 * α j0 ^ 2 / ((d - j0.1 : ℕ) : ℝ)) * ‖frameProj hmd σ j0 (u σ)‖ ^ 2 := by
              rw [norm_frameProj_sq, Finset.mul_sum]
              refine Finset.sum_congr rfl fun l _ => ?_
              dsimp [c]
              have hdj_pos : (0 : ℝ) < ((d - j0.1 : ℕ) : ℝ) := by exact_mod_cast hj0_pos_nat
              rw [div_pow, Real.sq_sqrt hdj_pos.le, real_inner_comm]
              ring
            have hnorm_le : ‖frameProj hmd σ j0 (u σ)‖ ^ 2 ≤ 1 := by
              have h1 : ‖frameProj hmd σ j0 (u σ)‖ ≤ 1 :=
                le_trans (norm_frameProj_le hmd σ j0 (u σ)) (hu_norm σ)
              nlinarith [norm_nonneg (frameProj hmd σ j0 (u σ))]
            rw [hsum_c]
            have h1 : (s ^ 2 * α j0 ^ 2 / ((d - j0.1 : ℕ) : ℝ)) * ‖frameProj hmd σ j0 (u σ)‖ ^ 2 ≤
                s ^ 2 * α j0 ^ 2 / ((d - j0.1 : ℕ) : ℝ) := by
              have hnn : 0 ≤ s ^ 2 * α j0 ^ 2 / ((d - j0.1 : ℕ) : ℝ) := by positivity
              nlinarith
            have h2 : s ^ 2 * α j0 ^ 2 / ((d - j0.1 : ℕ) : ℝ) ≤
                s ^ 2 * α j0 ^ 2 / ((d - m + 1 : ℕ) : ℝ) :=
              div_le_div_of_nonneg_left (by positivity) hpstar_pos hj0_ge
            have h3 := le_trans h1 h2
            calc (s ^ 2 * α j0 ^ 2 / ((d - j0.1 : ℕ) : ℝ) * ‖frameProj hmd σ j0 (u σ)‖ ^ 2) / 2
                ≤ (s ^ 2 * α j0 ^ 2 / ((d - m + 1 : ℕ) : ℝ)) / 2 := by linarith
              _ = s ^ 2 * α j0 ^ 2 / (2 * ((d - m + 1 : ℕ) : ℝ)) := by ring
          have hexp_le := le_trans hmgf (Real.exp_le_exp.mpr hcsq)
          have hmul := mul_le_mul_of_nonneg_left hexp_le
            (mul_nonneg (hH_nn σ) (Real.exp_pos (s * partSum k σ)).le)
          linarith
        calc avgSignRows (fun σ => (Fintype.card (Fin (d - j0.1) → Bool) : ℝ)⁻¹ *
                ∑ τ : Fin (d - j0.1) → Bool,
                  H (Function.update σ j0 τ) * Real.exp (s * partSum (k + 1) (Function.update σ j0 τ)))
            ≤ avgSignRows (fun σ =>
                Real.exp (s ^ 2 * α j0 ^ 2 / (2 * ((d - m + 1 : ℕ) : ℝ))) *
                  (H σ * Real.exp (s * partSum k σ))) := avgSignRows_mono hstep_le
          _ = Real.exp (s ^ 2 * α j0 ^ 2 / (2 * ((d - m + 1 : ℕ) : ℝ))) *
                avgSignRows (fun σ => H σ * Real.exp (s * partSum k σ)) :=
              avgSignRows_const_mul _ _
          _ ≤ Real.exp (s ^ 2 * α j0 ^ 2 / (2 * ((d - m + 1 : ℕ) : ℝ))) *
                (Real.exp (s ^ 2 * partSq k / (2 * ((d - m + 1 : ℕ) : ℝ))) * avgSignRows H) :=
              mul_le_mul_of_nonneg_left (ih (Nat.le_of_succ_le hk)) (Real.exp_pos _).le
          _ = Real.exp (s ^ 2 * partSq (k + 1) / (2 * ((d - m + 1 : ℕ) : ℝ))) * avgSignRows H := by
              rw [← mul_assoc, ← Real.exp_add, hsplit_sq]
              congr 2; ring
      · -- `k ≤ i.1`: both `partSum (k + 1)` and `partSq (k + 1)` equal `0`.
        have hps0 : ∀ σ, partSum (k + 1) σ = 0 := fun σ => Finset.sum_eq_zero fun j _ => by
          have hnot : ¬(i.1 < j.1 ∧ j.1 < k + 1) := fun h => by omega
          simp only [hnot, ↓reduceIte]
        have hsq0 : partSq (k + 1) = 0 := Finset.sum_eq_zero fun j _ => by
          have hnot : ¬(i.1 < j.1 ∧ j.1 < k + 1) := fun h => by omega
          simp only [hnot, ↓reduceIte]
        simp [hps0, hsq0]
  -- Evaluate at `k = m`.
  have hfinal := hind m le_rfl
  have hpm : ∀ σ, partSum m σ = inner ℝ (u σ) (comparatorFuture hmd σ α i) := fun σ => by
    dsimp [partSum, comparatorFuture]
    rw [inner_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [j.isLt, and_true]
    split_ifs
    · rw [real_inner_smul_right]
    · simp
  have hsqm : partSq m = tailSq α i := by
    dsimp [partSq, tailSq]
    refine Finset.sum_congr rfl fun j _ => by simp [j.isLt]
  simpa [hpm, hsqm] using hfinal

/-- Lemma 10 (`eq:rare`): for every round `t` in block `i`,
`Q(F_i(Y_t) ≠ F_i^0(Y_t)) ≤ δ_i`. -/
lemma rare_cap_prob (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd : m ≤ d)
    (π : Policy d T) {α : Fin m → ℝ} {γ : ℝ}
    (hα_pos : ∀ i, 0 < α i) (hα_sum : ∑ i : Fin m, α i ^ 2 ≤ 1)
    (hγ0 : 0 ≤ γ) (hγ_le : ∀ i, γ ≤ α i / 4)
    (t : Fin T) :
    letI := π.measSeed
    letI := π.isProb
    let μ := π.seedLaw.prod (unifCube T)
    let i := blockOf m T hm1 hmT t
    avgSignRows (fun σ : SignRows d m =>
      ∫ q, (if actualNormLoss hmd σ α i (histAction π q.1 q.2 t) ≠
              nullNormLoss hmd σ α i (histAction π q.1 q.2 t) then (1 : ℝ) else 0) *
        seqDensityPos π (nullParam hm1 hmT hmd σ α γ) T q ∂μ) ≤
      blockDelta d m α i := by
  classical
  let _ := π.measSeed
  let _ := π.isProb
  let μ := π.seedLaw.prod (unifCube T)
  have _ : IsProbabilityMeasure μ := inferInstance
  set i := blockOf m T hm1 hmT t
  let ind : SignRows d m → π.Seed × (Fin T → ℝ) → ℝ := fun σ q =>
    if actualNormLoss hmd σ α i (histAction π q.1 q.2 t) ≠
        nullNormLoss hmd σ α i (histAction π q.1 q.2 t) then 1 else 0
  have hind_meas : ∀ σ, Measurable (ind σ) := fun σ => by
    have hset : MeasurableSet {q : π.Seed × (Fin T → ℝ) |
        actualNormLoss hmd σ α i (histAction π q.1 q.2 t) ≠
          nullNormLoss hmd σ α i (histAction π q.1 q.2 t)} :=
      (measurableSet_eq_fun
        ((continuous_actualNormLoss hmd σ hα_pos i).measurable.comp (measurable_histAction π t))
        ((continuous_nullNormLoss hmd σ (α := α) i).measurable.comp (measurable_histAction π t))).compl
    exact Measurable.ite hset measurable_const measurable_const
  -- Step 1: Marginalize from `T` down to `t.1`.
  have hmarg : ∀ σ : SignRows d m,
      ∫ q, ind σ q * seqDensityPos π (nullParam hm1 hmT hmd σ α γ) T q ∂μ =
      ∫ q, ind σ q * seqDensityPos π (nullParam hm1 hmT hmd σ α γ) t.1 q ∂μ := fun σ => by
    refine integral_mul_seqDensityPos_marginal π (nullParam hm1 hmT hmd σ α γ)
      (measurable_nullParam hm1 hmT hmd σ hα_pos γ)
      (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy)
      t.isLt.le (hind_meas σ) ⟨1, fun s z _ => by dsimp [ind]; split_ifs <;> norm_num⟩ ?_
    intro s z₁ z₂ h
    dsimp [ind]
    rw [histAction_congr_lt π s t h]
  dsimp only
  rw [congrArg avgSignRows (funext hmarg)]
  -- Step 2: Swap `avgSignRows` inside `∫ q, ... ∂μ`.
  have hint_ind : ∀ σ, Integrable (fun q => ind σ q * seqDensityPos π (nullParam hm1 hmT hmd σ α γ) t.1 q) μ := by
    intro σ
    refine Integrable.mono' (integrable_const ((2 : ℝ) ^ T)) ?_ ?_
    · exact ((hind_meas σ).mul (measurable_seqDensityPos π (nullParam hm1 hmT hmd σ α γ)
        (measurable_nullParam hm1 hmT hmd σ hα_pos γ) t.1)).aestronglyMeasurable
    · filter_upwards with q
      have hbd := seqDensityPos_bounds π (nullParam hm1 hmT hmd σ α γ)
        (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy) t.1 q
      have hpos := seqDensityPos_pos π (nullParam hm1 hmT hmd σ α γ)
        (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy) t.1 q
      dsimp [ind]
      by_cases heq : actualNormLoss hmd σ α i (histAction π q.1 q.2 t) =
          nullNormLoss hmd σ α i (histAction π q.1 q.2 t)
      · simp [heq]
      · simp [heq, abs_of_pos hpos, hbd.2]
  have hint_Q : ∀ σ, Integrable (seqDensityPos π (nullParam hm1 hmT hmd σ α γ) t.1) μ := fun σ =>
    integrable_seqDensityPos π (nullParam hm1 hmT hmd σ α γ)
      (measurable_nullParam hm1 hmT hmd σ hα_pos γ)
      (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy) t.1
  have hswap_lhs :
      avgSignRows (fun σ => ∫ q, ind σ q * seqDensityPos π (nullParam hm1 hmT hmd σ α γ) t.1 q ∂μ) =
        ∫ q, avgSignRows (fun σ => ind σ q * seqDensityPos π (nullParam hm1 hmT hmd σ α γ) t.1 q) ∂μ := by
    unfold avgSignRows
    rw [integral_const_mul, integral_finsetSum Finset.univ (fun σ _ => hint_ind σ)]
  have hswap_rhs :
      blockDelta d m α i =
        ∫ q, blockDelta d m α i *
          avgSignRows (fun σ => seqDensityPos π (nullParam hm1 hmT hmd σ α γ) t.1 q) ∂μ := by
    unfold avgSignRows
    rw [integral_const_mul, integral_const_mul, integral_finsetSum Finset.univ (fun σ _ => hint_Q σ)]
    have h1 : ∀ σ : SignRows d m, ∫ q, seqDensityPos π (nullParam hm1 hmT hmd σ α γ) t.1 q ∂μ = 1 :=
      fun σ => integral_seqDensityPos_one π (nullParam hm1 hmT hmd σ α γ)
        (measurable_nullParam hm1 hmT hmd σ hα_pos γ)
        (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy) t.1 t.isLt.le
    simp_rw [h1]
    have hcard_pos : (0 : ℝ) < (Fintype.card (SignRows d m) : ℝ) := by
      have : 0 < Fintype.card (SignRows d m) := Fintype.card_pos
      exact_mod_cast this
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one,
      inv_mul_cancel₀ hcard_pos.ne', mul_one]
  rw [hswap_lhs, hswap_rhs]
  refine integral_mono ?_ ?_ fun q => ?_
  · unfold avgSignRows
    exact (integrable_finsetSum Finset.univ fun σ _ => hint_ind σ).const_mul _
  · unfold avgSignRows
    exact ((integrable_finsetSum Finset.univ fun σ _ => hint_Q σ).const_mul _).const_mul _
  -- Step 3: Pointwise in `q`, apply `avgSignRows_future_mgf_le` + exponential Markov.
  set y := histAction π q.1 q.2 t
  let H : SignRows d m → ℝ := fun σ => seqDensityPos π (nullParam hm1 hmT hmd σ α γ) t.1 q
  let u : SignRows d m → EuclideanSpace ℝ (Fin d) := fun σ =>
    if frameProj hmd σ i y = 0 then 0 else (‖frameProj hmd σ i y‖⁻¹ : ℝ) • frameProj hmd σ i y
  have hH_nn : ∀ σ, 0 ≤ H σ := fun σ =>
    (seqDensityPos_pos π (nullParam hm1 hmT hmd σ α γ)
      (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy) t.1 q).le
  have hH_le : ∀ σ₁ σ₂, (∀ j : Fin m, j.1 ≤ i.1 → σ₁ j = σ₂ j) → H σ₁ = H σ₂ := by
    intro σ₁ σ₂ h
    dsimp [H, seqDensityPos]
    split_ifs
    · unfold seqDensity
      refine Finset.prod_congr rfl fun r _ => ?_
      split_ifs with hr
      · have hbr : (blockOf m T hm1 hmT r).1 ≤ i.1 := blockOf_mono m T hm1 hmT hr.le
        dsimp [nullParam]
        rw [nullNormLoss_congr_le hmd α (blockOf m T hm1 hmT r)
          (fun j hj => h j (le_trans hj hbr))]
      · rfl
    · rfl
  have hu_le : ∀ σ₁ σ₂, (∀ j : Fin m, j.1 ≤ i.1 → σ₁ j = σ₂ j) → u σ₁ = u σ₂ := by
    intro σ₁ σ₂ h
    dsimp [u]
    rw [frameProj_congr_lt hmd i (fun j hj => h j hj.le)]
  have hu_norm : ∀ σ, ‖u σ‖ ≤ 1 := by
    intro σ
    dsimp [u]
    split_ifs with hz
    · simp
    · have hpos : 0 < ‖frameProj hmd σ i y‖ := norm_pos_iff.mpr hz
      rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hpos.le), inv_mul_cancel₀ hpos.ne']
  by_cases hR : 0 < tailSq α i
  · set pstar : ℝ := ((d - m + 1 : ℕ) : ℝ)
    have hpstar_pos : 0 < pstar := by positivity
    set s : ℝ := pstar * α i / tailSq α i
    have hs_pos : 0 < s := div_pos (mul_pos hpstar_pos (hα_pos i)) hR
    have hpt : ∀ σ : SignRows d m,
        ind σ q * H σ ≤
          Real.exp (-s * α i) * (H σ * Real.exp (s * inner ℝ (u σ) (comparatorFuture hmd σ α i))) := by
      intro σ
      dsimp [ind]
      by_cases heq : actualNormLoss hmd σ α i (histAction π q.1 q.2 t) =
          nullNormLoss hmd σ α i (histAction π q.1 q.2 t)
      · simp only [heq, not_true_eq_false, ↓reduceIte, zero_mul]
        exact mul_nonneg (Real.exp_pos _).le (mul_nonneg (hH_nn σ) (Real.exp_pos _).le)
      · simp only [heq, not_false_eq_true, ↓reduceIte]
        have hdisc := discrepancy_implies_future_margin hmd σ hα_pos i heq
        have hu_eq : u σ = (‖frameProj hmd σ i y‖⁻¹ : ℝ) • frameProj hmd σ i y := by
          dsimp [u]; simp [y, hdisc.1]
        have hgt : α i < inner ℝ (u σ) (comparatorFuture hmd σ α i) := by
          rw [hu_eq]; exact hdisc.2
        have hexp_ge : 1 ≤ Real.exp (s * (inner ℝ (u σ) (comparatorFuture hmd σ α i) - α i)) := by
          rw [← Real.exp_zero]
          exact Real.exp_le_exp.mpr (mul_nonneg hs_pos.le (by linarith))
        have hprod : Real.exp (-s * α i) * Real.exp (s * inner ℝ (u σ) (comparatorFuture hmd σ α i)) =
            Real.exp (s * (inner ℝ (u σ) (comparatorFuture hmd σ α i) - α i)) := by
          rw [← Real.exp_add]; congr 1; ring
        have h1 : 1 * H σ ≤
            (Real.exp (-s * α i) * Real.exp (s * inner ℝ (u σ) (comparatorFuture hmd σ α i))) * H σ := by
          rw [hprod]
          exact mul_le_mul_of_nonneg_right hexp_ge (hH_nn σ)
        linarith
    have hmgf := avgSignRows_future_mgf_le hmd α i H u hH_nn hH_le hu_le hu_norm (s := s)
    calc avgSignRows (fun σ => ind σ q * H σ)
        ≤ avgSignRows (fun σ => Real.exp (-s * α i) *
            (H σ * Real.exp (s * inner ℝ (u σ) (comparatorFuture hmd σ α i)))) :=
          avgSignRows_mono hpt
      _ = Real.exp (-s * α i) *
            avgSignRows (fun σ => H σ * Real.exp (s * inner ℝ (u σ) (comparatorFuture hmd σ α i))) :=
          avgSignRows_const_mul _ _
      _ ≤ Real.exp (-s * α i) *
            (Real.exp (s ^ 2 * tailSq α i / (2 * pstar)) * avgSignRows H) :=
          mul_le_mul_of_nonneg_left hmgf (Real.exp_pos _).le
      _ = blockDelta d m α i * avgSignRows H := by
          rw [← mul_assoc, ← Real.exp_add]
          unfold blockDelta
          simp only [hR, ↓reduceIte]
          congr 2
          dsimp [s, pstar]
          field_simp [hR.ne', hpstar_pos.ne']
          ring
  · -- `tailSq α i = 0`, so every `α j = 0` for `j > i`, making `comparatorFuture = 0`, so `ind = 0`.
    have hR0 : tailSq α i = 0 := le_antisymm (not_lt.mp hR) (tailSq_nonneg α i)
    have hind0 : ∀ σ : SignRows d m, ind σ q = 0 := by
      intro σ
      dsimp [ind]
      by_cases hne : actualNormLoss hmd σ α i (histAction π q.1 q.2 t) ≠
          nullNormLoss hmd σ α i (histAction π q.1 q.2 t)
      · exfalso
        have hdisc := discrepancy_implies_future_margin hmd σ hα_pos i hne
        have hfut0 : comparatorFuture hmd σ α i = 0 := by
          unfold comparatorFuture
          refine Finset.sum_eq_zero fun j _ => ?_
          split_ifs with hj
          · have hsq0 : α j ^ 2 = 0 := by
              have hle : α j ^ 2 ≤ tailSq α i := by
                unfold tailSq
                have := Finset.single_le_sum
                  (f := fun r : Fin m => if i.1 < r.1 then α r ^ 2 else 0)
                  (fun r _ => by split_ifs <;> positivity) (Finset.mem_univ j)
                simpa [hj] using this
              linarith [sq_nonneg (α j)]
            have : α j = 0 := sq_eq_zero_iff.mp hsq0
            simp [this]
          · rfl
        rw [hfut0, inner_zero_right] at hdisc
        linarith [hα_pos i]
      · simp [hne]
    have hbd0 : blockDelta d m α i = 0 := by unfold blockDelta; simp only [hR, ↓reduceIte]
    simp [hind0, hbd0, avgSignRows_const]

/-- Joint KL bound (`eq:joint`):
`KL(Q_joint || P_joint) ≤ 216 γ^2 T δ / a^2`. -/
lemma joint_kl_le (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd : m ≤ d)
    (π : Policy d T) {α : Fin m → ℝ} {γ a δ : ℝ}
    (ha_pos : 0 < a) (ha_le : ∀ i, a ≤ α i)
    (hα_sum : ∑ i : Fin m, α i ^ 2 ≤ 1)
    (hγ0 : 0 ≤ γ) (hγ_le : ∀ i, γ ≤ α i / 4)
    (hδ_ge : ∀ i, blockDelta d m α i ≤ δ) :
    letI := π.measSeed
    letI := π.isProb
    let μ := π.seedLaw.prod (unifCube T)
    let μJ := (unifSignMeasure d m).prod μ
    let Q := fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
      seqDensityPos π (nullParam hm1 hmT hmd p.1 α γ) T p.2
    let P := fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
      seqDensityPos π (actualParam hm1 hmT hmd p.1 α γ) T p.2
    ∫ p, Q p * Real.log (Q p / P p) ∂μJ ≤ 216 * γ ^ 2 * (T : ℝ) * δ / a ^ 2 := by
  classical
  let _ := π.measSeed
  let _ := π.isProb
  let μ := π.seedLaw.prod (unifCube T)
  have _ : IsProbabilityMeasure μ := inferInstance
  let μJ := (unifSignMeasure d m).prod μ
  have _ : IsProbabilityMeasure μJ := inferInstance
  have hα_pos : ∀ i, 0 < α i := fun i => lt_of_lt_of_le ha_pos (ha_le i)
  have hα_le1 : ∀ i, α i ≤ 1 := fun i => by
    have hsq : α i ^ 2 ≤ 1 :=
      le_trans (Finset.single_le_sum (fun j _ => sq_nonneg (α j)) (Finset.mem_univ i)) hα_sum
    nlinarith [hα_pos i]
  let Q := fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
    seqDensityPos π (nullParam hm1 hmT hmd p.1 α γ) T p.2
  let P := fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
    seqDensityPos π (actualParam hm1 hmT hmd p.1 α γ) T p.2
  have hQ_meas : Measurable Q := measurable_signRows_prod
    (fun σ q => seqDensityPos π (nullParam hm1 hmT hmd σ α γ) T q) fun σ =>
    measurable_seqDensityPos π (nullParam hm1 hmT hmd σ α γ)
      (measurable_nullParam hm1 hmT hmd σ hα_pos γ) T
  have hP_meas : Measurable P := measurable_signRows_prod
    (fun σ q => seqDensityPos π (actualParam hm1 hmT hmd σ α γ) T q) fun σ =>
    measurable_seqDensityPos π (actualParam hm1 hmT hmd σ α γ)
      (measurable_actualParam hm1 hmT hmd σ hα_pos γ) T
  have hkl_int_J : Integrable (fun p => Q p * Real.log (Q p / P p)) μJ := by
    refine Integrable.mono' (integrable_const ((2 : ℝ) ^ T * ((T : ℝ) * Real.log 3))) ?_ ?_
    · exact (hQ_meas.mul ((hQ_meas.div hP_meas).log)).aestronglyMeasurable
    · filter_upwards with p
      have hb1 := seqDensityPos_bounds π (nullParam hm1 hmT hmd p.1 α γ)
        (fun r y hy => nullParam_range hm1 hmT hmd p.1 hα_pos hα_sum hγ0 hγ_le r hy) T p.2
      have hb2 := seqDensityPos_bounds π (actualParam hm1 hmT hmd p.1 α γ)
        (fun r y hy => actualParam_range hm1 hmT hmd p.1 hα_pos hα_sum hγ0 hγ_le r hy) T p.2
      have hp1 : 0 < Q p := seqDensityPos_pos π (nullParam hm1 hmT hmd p.1 α γ)
        (fun r y hy => nullParam_range hm1 hmT hmd p.1 hα_pos hα_sum hγ0 hγ_le r hy) T p.2
      have hp2 : 0 < P p := seqDensityPos_pos π (actualParam hm1 hmT hmd p.1 α γ)
        (fun r y hy => actualParam_range hm1 hmT hmd p.1 hα_pos hα_sum hγ0 hγ_le r hy) T p.2
      have hdiv_hi : Q p / P p ≤ (3 : ℝ) ^ T := by
        calc Q p / P p ≤ (2 : ℝ) ^ T / (2 / 3 : ℝ) ^ T :=
              div_le_div₀ (by positivity) hb1.2 (by positivity) hb2.1
          _ = (3 : ℝ) ^ T := by rw [← div_pow]; norm_num
      have hdiv_lo : ((3 : ℝ) ^ T)⁻¹ ≤ Q p / P p := by
        calc ((3 : ℝ) ^ T)⁻¹ = (2 / 3 : ℝ) ^ T / (2 : ℝ) ^ T := by
              rw [← div_pow, ← inv_pow]; norm_num
          _ ≤ Q p / P p := div_le_div₀ (by positivity) hb1.1 hp2 hb2.2
      have habs : |Real.log (Q p / P p)| ≤ (T : ℝ) * Real.log 3 := by
        rw [abs_le]
        constructor
        · have h1 := Real.log_le_log (by positivity) hdiv_lo
          rw [Real.log_inv, Real.log_pow] at h1; linarith
        · have h2 := Real.log_le_log (div_pos hp1 hp2) hdiv_hi
          rw [Real.log_pow] at h2; linarith
      rw [Real.norm_eq_abs, abs_mul, abs_of_pos hp1]
      exact mul_le_mul hb1.2 habs (abs_nonneg _) (by positivity)
  dsimp only
  rw [MeasureTheory.integral_prod _ hkl_int_J, integral_unifSignMeasure]
  -- Evaluate the inner integral for each `σ` via `kl_seqDensity_eq_sum`.
  have hper_sigma : ∀ σ : SignRows d m,
      ∫ q, Q (σ, q) * Real.log (Q (σ, q) / P (σ, q)) ∂μ ≤
        (216 * γ ^ 2 / a ^ 2) * ∑ t : Fin T,
          ∫ q, (if actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t) ≠
                  nullNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t)
                then (1 : ℝ) else 0) * Q (σ, q) ∂μ := by
    intro σ
    have hkl_int_σ : Integrable (fun q => Q (σ, q) * Real.log (Q (σ, q) / P (σ, q))) μ :=
      integrable_seqDensityPos_kl π (nullParam hm1 hmT hmd σ α γ) (actualParam hm1 hmT hmd σ α γ)
        (measurable_nullParam hm1 hmT hmd σ hα_pos γ) (measurable_actualParam hm1 hmT hmd σ hα_pos γ)
        (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy)
        (fun r y hy => actualParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy) T
    have hkl_chain :
        ∫ q, Q (σ, q) * Real.log (Q (σ, q) / P (σ, q)) ∂μ =
          ∑ t : Fin T, ∫ q, Q (σ, q) *
            channelKL (nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t))
              (actualParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t)) ∂μ := by
      have hterm_int : ∀ t : Fin T, Integrable (fun q : π.Seed × (Fin T → ℝ) =>
          Q (σ, q) * channelKL (nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t))
            (actualParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t))) μ := by
        intro t
        refine Integrable.mono' (integrable_const ((2 : ℝ) ^ T * 54)) ?_ ?_
        · have hkl_m : Measurable (fun q : π.Seed × (Fin T → ℝ) =>
              channelKL (nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t))
                (actualParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t))) := by
            have h1 : Measurable (fun p : (π.Seed × (Fin T → ℝ)) × ℝ =>
                nullParam hm1 hmT hmd σ α γ t (histAction π p.1.1 p.1.2 t)) :=
              (measurable_nullParam hm1 hmT hmd σ hα_pos γ t).comp
                ((measurable_histAction π t).comp measurable_fst)
            have h2 : Measurable (fun p : (π.Seed × (Fin T → ℝ)) × ℝ =>
                actualParam hm1 hmT hmd σ α γ t (histAction π p.1.1 p.1.2 t)) :=
              (measurable_actualParam hm1 hmT hmd σ hα_pos γ t).comp
                ((measurable_histAction π t).comp measurable_fst)
            have hcd1 : Measurable (fun p : (π.Seed × (Fin T → ℝ)) × ℝ =>
                channelDensity (nullParam hm1 hmT hmd σ α γ t (histAction π p.1.1 p.1.2 t)) p.2) := by
              unfold channelDensity channelDisc
              exact (((measurable_const.add h1).pow_const 2).sub
                ((measurable_const.mul h1).mul measurable_snd)).sqrt.inv
            have hcd2 : Measurable (fun p : (π.Seed × (Fin T → ℝ)) × ℝ =>
                channelDensity (actualParam hm1 hmT hmd σ α γ t (histAction π p.1.1 p.1.2 t)) p.2) := by
              unfold channelDensity channelDisc
              exact (((measurable_const.add h2).pow_const 2).sub
                ((measurable_const.mul h2).mul measurable_snd)).sqrt.inv
            have hjoint : Measurable (fun p : (π.Seed × (Fin T → ℝ)) × ℝ =>
                if p.2 ∈ Icc (0 : ℝ) 1 then
                  channelDensity (nullParam hm1 hmT hmd σ α γ t (histAction π p.1.1 p.1.2 t)) p.2 *
                    Real.log (channelDensity (nullParam hm1 hmT hmd σ α γ t (histAction π p.1.1 p.1.2 t)) p.2 /
                      channelDensity (actualParam hm1 hmT hmd σ α γ t (histAction π p.1.1 p.1.2 t)) p.2)
                else 0) :=
              Measurable.ite (measurable_snd measurableSet_Icc)
                (hcd1.mul ((hcd1.div hcd2).log)) measurable_const
            have hsm := hjoint.stronglyMeasurable.integral_prod_right' (ν := unif01)
            have heq : (fun q : π.Seed × (Fin T → ℝ) =>
                channelKL (nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t))
                  (actualParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t))) =
                (fun q => ∫ z, (if z ∈ Icc (0 : ℝ) 1 then
                  channelDensity (nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t)) z *
                    Real.log (channelDensity (nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t)) z /
                      channelDensity (actualParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t)) z)
                else 0) ∂unif01) := by
              ext q
              unfold channelKL unif01
              refine setIntegral_congr_fun measurableSet_Icc fun z hz => ?_
              simp [hz]
            rw [heq]; exact hsm.measurable
          exact ((measurable_seqDensityPos π (nullParam hm1 hmT hmd σ α γ)
            (measurable_nullParam hm1 hmT hmd σ hα_pos γ) T).mul hkl_m).aestronglyMeasurable
        · filter_upwards with q
          have hp1 := nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le t (histAction_mem π q.1 q.2 t)
          have hp2 := actualParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le t (histAction_mem π q.1 q.2 t)
          have hkl_nn := channelKL_nonneg hp1.1 hp1.2 hp2.1 hp2.2
          have hkl_ub := channelKL_le hp1.1 hp1.2 hp2.1 hp2.2
          have hdiff_sq : (nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t) -
              actualParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t)) ^ 2 ≤ 1 := by
            nlinarith [hp1.1, hp1.2, hp2.1, hp2.2]
          have hbd := seqDensityPos_bounds π (nullParam hm1 hmT hmd σ α γ)
            (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy) T q
          have hpos := seqDensityPos_pos π (nullParam hm1 hmT hmd σ α γ)
            (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy) T q
          rw [Real.norm_eq_abs, abs_mul, abs_of_pos hpos, abs_of_nonneg hkl_nn]
          exact mul_le_mul hbd.2 (by linarith) hkl_nn (by positivity)
      rw [MeasureTheory.integral_prod _ hkl_int_σ]
      have hterm_prod : ∀ t : Fin T,
          ∫ q, Q (σ, q) * channelKL (nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t))
            (actualParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t)) ∂μ =
          ∫ s, (∫ z, Q (σ, s, z) * channelKL (nullParam hm1 hmT hmd σ α γ t (histAction π s z t))
            (actualParam hm1 hmT hmd σ α γ t (histAction π s z t)) ∂(unifCube T)) ∂π.seedLaw :=
        fun t => MeasureTheory.integral_prod _ (hterm_int t)
      simp_rw [hterm_prod]
      rw [← integral_finsetSum Finset.univ (fun t _ => (hterm_int t).integral_prod_left)]
      refine integral_congr_ae (Filter.Eventually.of_forall fun s => ?_)
      have haeL : (fun z => Q (σ, s, z) * Real.log (Q (σ, s, z) / P (σ, s, z))) =ᵐ[unifCube T]
          (fun z => seqDensity π (nullParam hm1 hmT hmd σ α γ) s z T *
            Real.log (seqDensity π (nullParam hm1 hmT hmd σ α γ) s z T /
              seqDensity π (actualParam hm1 hmT hmd σ α γ) s z T)) := by
        filter_upwards [ae_mem_Icc_unifCube T] with z hz
        dsimp only [Q, P, seqDensityPos]; simp [hz]
      dsimp only
      rw [integral_congr_ae haeL, kl_seqDensity_eq_sum π
        (nullParam hm1 hmT hmd σ α γ) (actualParam hm1 hmT hmd σ α γ)
        (measurable_nullParam hm1 hmT hmd σ hα_pos γ) (measurable_actualParam hm1 hmT hmd σ hα_pos γ)
        (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy)
        (fun r y hy => actualParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy) s T le_rfl]
      refine Finset.sum_congr rfl fun t _ => ?_
      simp only [t.isLt, ↓reduceIte]
      refine integral_congr_ae ?_
      filter_upwards [ae_mem_Icc_unifCube T] with z hz
      dsimp only [Q, seqDensityPos]; simp [hz]
    rw [hkl_chain, Finset.mul_sum]
    refine Finset.sum_le_sum fun t _ => ?_
    set i := blockOf m T hm1 hmT t
    rw [← integral_const_mul]
    have hint_rhs : Integrable (fun q : π.Seed × (Fin T → ℝ) =>
        (216 * γ ^ 2 / a ^ 2) *
          ((if actualNormLoss hmd σ α i (histAction π q.1 q.2 t) ≠
              nullNormLoss hmd σ α i (histAction π q.1 q.2 t) then (1 : ℝ) else 0) * Q (σ, q))) μ := by
      refine Integrable.const_mul ?_ _
      refine Integrable.mono' (integrable_const ((2 : ℝ) ^ T)) ?_ ?_
      · have hset : MeasurableSet {q : π.Seed × (Fin T → ℝ) |
            actualNormLoss hmd σ α i (histAction π q.1 q.2 t) ≠
              nullNormLoss hmd σ α i (histAction π q.1 q.2 t)} :=
          (measurableSet_eq_fun
            ((continuous_actualNormLoss hmd σ hα_pos i).measurable.comp (measurable_histAction π t))
            ((continuous_nullNormLoss hmd σ (α := α) i).measurable.comp (measurable_histAction π t))).compl
        exact ((Measurable.ite hset measurable_const measurable_const).mul
          (measurable_seqDensityPos π (nullParam hm1 hmT hmd σ α γ)
            (measurable_nullParam hm1 hmT hmd σ hα_pos γ) T)).aestronglyMeasurable
      · filter_upwards with q
        have hbd := seqDensityPos_bounds π (nullParam hm1 hmT hmd σ α γ)
          (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy) T q
        have hpos := seqDensityPos_pos π (nullParam hm1 hmT hmd σ α γ)
          (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy) T q
        split_ifs
        · rw [one_mul, Real.norm_eq_abs, abs_of_pos hpos]; exact hbd.2
        · rw [zero_mul, norm_zero]; positivity
    have hint_lhs : Integrable (fun q : π.Seed × (Fin T → ℝ) =>
        Q (σ, q) * channelKL (nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t))
          (actualParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t))) μ := by
      refine Integrable.mono' (integrable_const ((2 : ℝ) ^ T * 54)) ?_ ?_
      · have h1 : Measurable (fun p : (π.Seed × (Fin T → ℝ)) × ℝ =>
            nullParam hm1 hmT hmd σ α γ t (histAction π p.1.1 p.1.2 t)) :=
          (measurable_nullParam hm1 hmT hmd σ hα_pos γ t).comp
            ((measurable_histAction π t).comp measurable_fst)
        have h2 : Measurable (fun p : (π.Seed × (Fin T → ℝ)) × ℝ =>
            actualParam hm1 hmT hmd σ α γ t (histAction π p.1.1 p.1.2 t)) :=
          (measurable_actualParam hm1 hmT hmd σ hα_pos γ t).comp
            ((measurable_histAction π t).comp measurable_fst)
        have hcd1 : Measurable (fun p : (π.Seed × (Fin T → ℝ)) × ℝ =>
            channelDensity (nullParam hm1 hmT hmd σ α γ t (histAction π p.1.1 p.1.2 t)) p.2) := by
          unfold channelDensity channelDisc
          exact (((measurable_const.add h1).pow_const 2).sub
            ((measurable_const.mul h1).mul measurable_snd)).sqrt.inv
        have hcd2 : Measurable (fun p : (π.Seed × (Fin T → ℝ)) × ℝ =>
            channelDensity (actualParam hm1 hmT hmd σ α γ t (histAction π p.1.1 p.1.2 t)) p.2) := by
          unfold channelDensity channelDisc
          exact (((measurable_const.add h2).pow_const 2).sub
            ((measurable_const.mul h2).mul measurable_snd)).sqrt.inv
        have hjoint : Measurable (fun p : (π.Seed × (Fin T → ℝ)) × ℝ =>
            if p.2 ∈ Icc (0 : ℝ) 1 then
              channelDensity (nullParam hm1 hmT hmd σ α γ t (histAction π p.1.1 p.1.2 t)) p.2 *
                Real.log (channelDensity (nullParam hm1 hmT hmd σ α γ t (histAction π p.1.1 p.1.2 t)) p.2 /
                  channelDensity (actualParam hm1 hmT hmd σ α γ t (histAction π p.1.1 p.1.2 t)) p.2)
            else 0) :=
          Measurable.ite (measurable_snd measurableSet_Icc)
            (hcd1.mul ((hcd1.div hcd2).log)) measurable_const
        have hsm := hjoint.stronglyMeasurable.integral_prod_right' (ν := unif01)
        have heq : (fun q : π.Seed × (Fin T → ℝ) =>
            channelKL (nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t))
              (actualParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t))) =
            (fun q => ∫ z, (if z ∈ Icc (0 : ℝ) 1 then
              channelDensity (nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t)) z *
                Real.log (channelDensity (nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t)) z /
                  channelDensity (actualParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t)) z)
            else 0) ∂unif01) := by
          ext q
          unfold channelKL unif01
          refine setIntegral_congr_fun measurableSet_Icc fun z hz => ?_
          simp [hz]
        have hkl_m : Measurable (fun q : π.Seed × (Fin T → ℝ) =>
            channelKL (nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t))
              (actualParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t))) := by
          rw [heq]; exact hsm.measurable
        exact ((measurable_seqDensityPos π (nullParam hm1 hmT hmd σ α γ)
          (measurable_nullParam hm1 hmT hmd σ hα_pos γ) T).mul hkl_m).aestronglyMeasurable
      · filter_upwards with q
        have hp1 := nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le t (histAction_mem π q.1 q.2 t)
        have hp2 := actualParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le t (histAction_mem π q.1 q.2 t)
        have hkl_nn := channelKL_nonneg hp1.1 hp1.2 hp2.1 hp2.2
        have hkl_ub := channelKL_le hp1.1 hp1.2 hp2.1 hp2.2
        have hdiff_sq : (nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t) -
            actualParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t)) ^ 2 ≤ 1 := by
          nlinarith [hp1.1, hp1.2, hp2.1, hp2.2]
        have hbd := seqDensityPos_bounds π (nullParam hm1 hmT hmd σ α γ)
          (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy) T q
        have hpos := seqDensityPos_pos π (nullParam hm1 hmT hmd σ α γ)
          (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy) T q
        rw [Real.norm_eq_abs, abs_mul, abs_of_pos hpos, abs_of_nonneg hkl_nn]
        exact mul_le_mul hbd.2 (by linarith) hkl_nn (by positivity)
    refine integral_mono hint_lhs hint_rhs fun q => ?_
    have hpos := seqDensityPos_pos π (nullParam hm1 hmT hmd σ α γ)
      (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy) T q
    have hp1 := nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le t (histAction_mem π q.1 q.2 t)
    have hp2 := actualParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le t (histAction_mem π q.1 q.2 t)
    split_ifs with hne
    · have hF := actualNormLoss_le_nullNormLoss_le hmd σ hα_pos hα_le1 i (histAction_mem π q.1 q.2 t)
      have hdiff : nullNormLoss hmd σ α i (histAction π q.1 q.2 t) -
          actualNormLoss hmd σ α i (histAction π q.1 q.2 t) ≤ 2 / a := by
        have h2a : 2 / α i ≤ 2 / a := div_le_div_of_nonneg_left (by norm_num) ha_pos (ha_le i)
        linarith [hF.1, hF.2.2]
      have hdiff_nn : 0 ≤ nullNormLoss hmd σ α i (histAction π q.1 q.2 t) -
          actualNormLoss hmd σ α i (histAction π q.1 q.2 t) := by linarith [hF.2.1]
      have hkl := channelKL_le hp1.1 hp1.2 hp2.1 hp2.2
      have hsq : (nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t) -
          actualParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t)) ^ 2 ≤
          4 * γ ^ 2 / a ^ 2 := by
        dsimp [nullParam, actualParam]
        have hfac : γ * nullNormLoss hmd σ α i (histAction π q.1 q.2 t) -
            γ * actualNormLoss hmd σ α i (histAction π q.1 q.2 t) =
            γ * (nullNormLoss hmd σ α i (histAction π q.1 q.2 t) -
              actualNormLoss hmd σ α i (histAction π q.1 q.2 t)) := by ring
        rw [hfac, mul_pow]
        have hsqF : (nullNormLoss hmd σ α i (histAction π q.1 q.2 t) -
            actualNormLoss hmd σ α i (histAction π q.1 q.2 t)) ^ 2 ≤ (2 / a) ^ 2 := by
          nlinarith [div_nonneg (by norm_num : (0 : ℝ) ≤ 2) ha_pos.le]
        have hmul := mul_le_mul_of_nonneg_left hsqF (sq_nonneg γ)
        have hrhs : γ ^ 2 * (2 / a) ^ 2 = 4 * γ ^ 2 / a ^ 2 := by ring
        linarith
      have hbound : channelKL (nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t))
          (actualParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t)) ≤ 216 * γ ^ 2 / a ^ 2 := by
        have h54 := mul_le_mul_of_nonneg_left hsq (by norm_num : (0 : ℝ) ≤ 54)
        have h216 : (54 : ℝ) * (4 * γ ^ 2 / a ^ 2) = 216 * γ ^ 2 / a ^ 2 := by ring
        linarith
      rw [one_mul]
      calc Q (σ, q) * channelKL _ _ ≤ Q (σ, q) * (216 * γ ^ 2 / a ^ 2) :=
            mul_le_mul_of_nonneg_left hbound hpos.le
        _ = 216 * γ ^ 2 / a ^ 2 * Q (σ, q) := mul_comm _ _
    · push Not at hne
      have heq_p : nullParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t) =
          actualParam hm1 hmT hmd σ α γ t (histAction π q.1 q.2 t) := by
        dsimp [nullParam, actualParam]; rw [hne]
      rw [heq_p, channelKL_self hp2.1 hp2.2, mul_zero, zero_mul, mul_zero]
  -- Average over `σ` and apply Lemma 10 (`rare_cap_prob`).
  calc avgSignRows (fun σ => ∫ q, Q (σ, q) * Real.log (Q (σ, q) / P (σ, q)) ∂μ)
      ≤ avgSignRows (fun σ => (216 * γ ^ 2 / a ^ 2) * ∑ t : Fin T,
          ∫ q, (if actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t) ≠
                  nullNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t)
                then (1 : ℝ) else 0) * Q (σ, q) ∂μ) :=
        avgSignRows_mono hper_sigma
    _ = (216 * γ ^ 2 / a ^ 2) * ∑ t : Fin T,
          avgSignRows (fun σ => ∫ q, (if actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t) ≠
                  nullNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t)
                then (1 : ℝ) else 0) * Q (σ, q) ∂μ) := by
        rw [avgSignRows_const_mul, avgSignRows_sum]
    _ ≤ (216 * γ ^ 2 / a ^ 2) * ∑ _t : Fin T, δ := by
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        refine Finset.sum_le_sum fun t _ => ?_
        exact le_trans (rare_cap_prob hm1 hmT hmd π hα_pos hα_sum hγ0 hγ_le t)
          (hδ_ge (blockOf m T hm1 hmT t))
    _ = 216 * γ ^ 2 * (T : ℝ) * δ / a ^ 2 := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring

/-- Clamped realized loss family (satisfies `IsRestrictedObliviousSeq` everywhere). -/
noncomputable def realizedLossClamped (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd : m ≤ d)
    (α : Fin m → ℝ) (γ : ℝ) (θ : SignRows d m × (Fin T → ℝ)) :
    Fin T → EuclideanSpace ℝ (Fin d) → ℝ :=
  realizedLoss hm1 hmT hmd θ.1 α γ (fun t => clamp01 (θ.2 t))

/-- Standalone numeric transfer inequalities for Proposition 6 (`2δ/a ≤ 1/8` and Pinsker term `≤ 1/8`). -/
lemma weighted_blocks_transfer_algebra {d m T : ℕ} (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd : m ≤ d)
    (hd : 4096 ≤ d) {a γ δ kl : ℝ}
    (ha_ge : (d : ℝ)⁻¹ ≤ a) (hγ0 : 0 ≤ γ)
    (hγ_scale : γ ≤ (1 / 10000 : ℝ) * (d : ℝ) * Real.sqrt ((m : ℝ) / (T : ℝ)))
    (hδ_nn : 0 ≤ δ) (hδ_le : δ ≤ ((2 * (d : ℝ)) ^ 16)⁻¹)
    (hkl_nn : 0 ≤ kl) (hkl_le : kl ≤ 216 * γ ^ 2 * (T : ℝ) * δ / a ^ 2) :
    2 * δ / a ≤ 1 / 8 ∧ (2 / a) * Real.sqrt (kl / 2) ≤ 1 / 8 := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 0 < m)
  have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast (by omega : 0 < T)
  have ha_pos : 0 < a := lt_of_lt_of_le (inv_pos.mpr hd_pos) ha_ge
  have ha_inv : a⁻¹ ≤ (d : ℝ) := (inv_le_comm₀ hd_pos ha_pos).mp ha_ge
  have hd_ge : (4096 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have h2d_pos : 0 < 2 * (d : ℝ) := by positivity
  constructor
  · have hpow_ge : (16 : ℝ) * (2 * (d : ℝ)) ≤ (2 * (d : ℝ)) ^ 16 := by
      have h1 : (2 * (d : ℝ)) ^ 16 = (2 * (d : ℝ)) * (2 * (d : ℝ)) ^ 15 := by ring
      have h2 : (16 : ℝ) ≤ (2 * (d : ℝ)) ^ 15 := by
        have hbase : (2 : ℝ) ≤ 2 * (d : ℝ) := by linarith
        have : (2 : ℝ) ^ 15 ≤ (2 * (d : ℝ)) ^ 15 := by gcongr
        norm_num at this; linarith
      nlinarith
    calc 2 * δ / a = 2 * δ * a⁻¹ := by rw [div_eq_mul_inv]
      _ ≤ 2 * ((2 * (d : ℝ)) ^ 16)⁻¹ * (d : ℝ) := by gcongr
      _ = (2 * (d : ℝ)) / (2 * (d : ℝ)) ^ 16 := by ring
      _ ≤ (2 * (d : ℝ)) / (16 * (2 * (d : ℝ))) :=
          div_le_div_of_nonneg_left h2d_pos.le (by positivity) hpow_ge
      _ = 1 / 16 := by field_simp [h2d_pos.ne']
      _ ≤ 1 / 8 := by norm_num
  · have hsq_rhs : ((2 / a) * Real.sqrt (kl / 2)) ^ 2 ≤ (1 / 8 : ℝ) ^ 2 := by
      rw [mul_pow, Real.sq_sqrt (by linarith)]
      have hkl_div : kl / 2 ≤ 108 * γ ^ 2 * (T : ℝ) * δ / a ^ 2 := by
        have hhalf : (216 * γ ^ 2 * (T : ℝ) * δ / a ^ 2) / 2 = 108 * γ ^ 2 * (T : ℝ) * δ / a ^ 2 := by ring
        linarith
      have hγ2T : γ ^ 2 * (T : ℝ) ≤ (1 / 10000 : ℝ) ^ 2 * (d : ℝ) ^ 3 := by
        have h1 : γ ^ 2 ≤ ((1 / 10000 : ℝ) * (d : ℝ) * Real.sqrt ((m : ℝ) / (T : ℝ))) ^ 2 := by
          nlinarith [hγ0, hγ_scale]
        have h2 : ((1 / 10000 : ℝ) * (d : ℝ) * Real.sqrt ((m : ℝ) / (T : ℝ))) ^ 2 * (T : ℝ) =
            (1 / 10000 : ℝ) ^ 2 * (d : ℝ) ^ 2 * (m : ℝ) := by
          rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity)]
          field_simp [hT_pos.ne']
        have hmd_r : (m : ℝ) ≤ (d : ℝ) := by exact_mod_cast hmd
        have h3 : γ ^ 2 * (T : ℝ) ≤ (1 / 10000 : ℝ) ^ 2 * (d : ℝ) ^ 2 * (m : ℝ) := by nlinarith [hT_pos]
        have h4 : (d : ℝ) ^ 2 * (m : ℝ) ≤ (d : ℝ) ^ 3 := by nlinarith [sq_nonneg (d : ℝ)]
        nlinarith
      have ha4 : (a ^ 4)⁻¹ ≤ (d : ℝ) ^ 4 := by
        calc (a ^ 4)⁻¹ = (a⁻¹) ^ 4 := (inv_pow a 4).symm
          _ ≤ (d : ℝ) ^ 4 := by gcongr
      have h2d16 : (65536 : ℝ) * (d : ℝ) ^ 7 ≤ (2 * (d : ℝ)) ^ 16 := by
        have hd9 : (1 : ℝ) ≤ (d : ℝ) ^ 9 := one_le_pow₀ (by linarith)
        have h2p16 : (2 * (d : ℝ)) ^ 16 = 65536 * (d : ℝ) ^ 7 * (d : ℝ) ^ 9 := by ring
        nlinarith [pow_nonneg hd_pos.le 7]
      calc (2 / a) ^ 2 * (kl / 2)
          ≤ (2 / a) ^ 2 * (108 * γ ^ 2 * (T : ℝ) * δ / a ^ 2) := by gcongr
        _ = 432 * (γ ^ 2 * (T : ℝ)) * δ * (a ^ 4)⁻¹ := by ring
        _ ≤ 432 * ((1 / 10000 : ℝ) ^ 2 * (d : ℝ) ^ 3) * ((2 * (d : ℝ)) ^ 16)⁻¹ * (d : ℝ) ^ 4 := by
            gcongr
        _ = (432 * (1 / 10000 : ℝ) ^ 2) * ((d : ℝ) ^ 7 / (2 * (d : ℝ)) ^ 16) := by ring
        _ ≤ (432 * (1 / 10000 : ℝ) ^ 2) * ((d : ℝ) ^ 7 / (65536 * (d : ℝ) ^ 7)) := by
            gcongr
        _ = (432 * (1 / 10000 : ℝ) ^ 2) / 65536 := by
            have h7 : (d : ℝ) ^ 7 ≠ 0 := by positivity
            field_simp [h7]
        _ ≤ (1 / 8 : ℝ) ^ 2 := by norm_num
    nlinarith [mul_nonneg (div_nonneg (by norm_num : (0 : ℝ) ≤ 2) ha_pos.le) (Real.sqrt_nonneg (kl / 2))]

/-- Joint measurability of `realizedLossClamped` in `((σ, u), y)`. -/
lemma measurable_realizedLossClamped (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd : m ≤ d)
    {α : Fin m → ℝ} (hα_pos : ∀ i, 0 < α i) (γ : ℝ) (t : Fin T) :
    Measurable (fun p : (SignRows d m × (Fin T → ℝ)) × EuclideanSpace ℝ (Fin d) =>
      realizedLossClamped hm1 hmT hmd α γ p.1 t p.2) := by
  classical
  have heq : (fun p : (SignRows d m × (Fin T → ℝ)) × EuclideanSpace ℝ (Fin d) =>
      realizedLossClamped hm1 hmT hmd α γ p.1 t p.2) =
      fun p => ∑ σ : SignRows d m, if p.1.1 = σ then
        channelMap (γ * actualNormLoss hmd σ α (blockOf m T hm1 hmT t) p.2) (clamp01 (p.1.2 t))
      else 0 := by
    ext p
    rw [Finset.sum_eq_single p.1.1]
    · simp [realizedLossClamped, realizedLoss]
    · intro σ _ hne; simp [hne.symm]
    · intro h; exact absurd (Finset.mem_univ _) h
  rw [heq]
  refine Finset.measurable_fun_sum Finset.univ fun σ _ => ?_
  have hset : MeasurableSet {p : (SignRows d m × (Fin T → ℝ)) × EuclideanSpace ℝ (Fin d) | p.1.1 = σ} := by
    change MeasurableSet ((Prod.fst ∘ Prod.fst) ⁻¹' {σ})
    exact (measurable_fst.comp measurable_fst) (DiscreteMeasurableSpace.forall_measurableSet {σ})
  refine Measurable.ite hset ?_ measurable_const
  unfold channelMap
  have hFm : Measurable (fun p : (SignRows d m × (Fin T → ℝ)) × EuclideanSpace ℝ (Fin d) =>
      γ * actualNormLoss hmd σ α (blockOf m T hm1 hmT t) p.2) :=
    measurable_const.mul ((continuous_actualNormLoss hmd σ hα_pos _).measurable.comp measurable_snd)
  have hum : Measurable (fun p : (SignRows d m × (Fin T → ℝ)) × EuclideanSpace ℝ (Fin d) =>
      clamp01 (p.1.2 t)) :=
    continuous_clamp01.measurable.comp ((measurable_pi_apply t).comp (measurable_snd.comp measurable_fst))
  exact hum.add ((hFm.mul hum).mul (measurable_const.sub hum))

/-- Transfer step (`eq:transfer`) for Proposition 6: `E_P[G] ≥ 1/2`. -/
lemma prop_weighted_blocks_EPG (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd2 : 2 * m ≤ d)
    (hd : 4096 ≤ d)
    (π : Policy d T) {α : Fin m → ℝ} {a δ : ℝ}
    (ha_ge : (d : ℝ)⁻¹ ≤ a) (ha_le : ∀ i, a ≤ α i)
    (hα_sum : ∑ i : Fin m, α i ^ 2 ≤ 1)
    (hδ_ge : ∀ i, blockDelta d m α i ≤ δ)
    (hδ_le : δ ≤ ((2 * (d : ℝ)) ^ 16)⁻¹) :
    letI := π.measSeed
    letI := π.isProb
    let hmd : m ≤ d := by omega
    let γ : ℝ := (1 / 10000 : ℝ) * min a ((d : ℝ) * Real.sqrt ((m : ℝ) / (T : ℝ)))
    let μ := π.seedLaw.prod (unifCube T)
    let μJ := (unifSignMeasure d m).prod μ
    let G := fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
      (T : ℝ)⁻¹ * ∑ t : Fin T, actualNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t)
    let P := fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
      seqDensityPos π (actualParam hm1 hmT hmd p.1 α γ) T p.2
    (1 / 2 : ℝ) ≤ ∫ p, G p * P p ∂μJ := by
  classical
  have hmd : m ≤ d := by omega
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 0 < m)
  have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast (by omega : 0 < T)
  have ha_pos : 0 < a := lt_of_lt_of_le (inv_pos.mpr hd_pos) ha_ge
  have hα_pos : ∀ i, 0 < α i := fun i => lt_of_lt_of_le ha_pos (ha_le i)
  have hα_le1 : ∀ i, α i ≤ 1 := fun i => by
    have hsq : α i ^ 2 ≤ 1 :=
      le_trans (Finset.single_le_sum (fun j _ => sq_nonneg (α j)) (Finset.mem_univ i)) hα_sum
    nlinarith [hα_pos i]
  have hδ_nn : 0 ≤ δ :=
    le_trans (blockDelta_nonneg d m α ⟨0, by omega⟩) (hδ_ge ⟨0, by omega⟩)
  let γ : ℝ := (1 / 10000 : ℝ) * min a ((d : ℝ) * Real.sqrt ((m : ℝ) / (T : ℝ)))
  have hγ0 : 0 ≤ γ := mul_nonneg (by norm_num) (le_min ha_pos.le (by positivity))
  have hγ_le_a : γ ≤ a / 4 := by
    have h1 : γ ≤ (1 / 10000 : ℝ) * a := mul_le_mul_of_nonneg_left (min_le_left _ _) (by norm_num)
    linarith
  have hγ_le : ∀ i, γ ≤ α i / 4 := fun i => le_trans hγ_le_a (by linarith [ha_le i])
  have hγ_scale : γ ≤ (1 / 10000 : ℝ) * (d : ℝ) * Real.sqrt ((m : ℝ) / (T : ℝ)) := by
    have h1 : γ ≤ (1 / 10000 : ℝ) * ((d : ℝ) * Real.sqrt ((m : ℝ) / (T : ℝ))) :=
      mul_le_mul_of_nonneg_left (min_le_right _ _) (by norm_num)
    linarith
  let _ := π.measSeed
  let _ := π.isProb
  let μ := π.seedLaw.prod (unifCube T)
  have _ : IsProbabilityMeasure μ := inferInstance
  let μJ := (unifSignMeasure d m).prod μ
  have _ : IsProbabilityMeasure μJ := inferInstance
  let Q := fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
    seqDensityPos π (nullParam hm1 hmT hmd p.1 α γ) T p.2
  let P := fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
    seqDensityPos π (actualParam hm1 hmT hmd p.1 α γ) T p.2
  let G := fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
    (T : ℝ)⁻¹ * ∑ t : Fin T, actualNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t)
  let G0 := fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
    (T : ℝ)⁻¹ * ∑ t : Fin T, nullNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t)
  -- Step A: `E_Q[G0] ≥ 3/4` from `null_cost_ge_three_fourths`.
  have hQ_meas : Measurable Q := measurable_signRows_prod
    (fun σ q => seqDensityPos π (nullParam hm1 hmT hmd σ α γ) T q) fun σ =>
    measurable_seqDensityPos π (nullParam hm1 hmT hmd σ α γ)
      (measurable_nullParam hm1 hmT hmd σ hα_pos γ) T
  have hP_meas : Measurable P := measurable_signRows_prod
    (fun σ q => seqDensityPos π (actualParam hm1 hmT hmd σ α γ) T q) fun σ =>
    measurable_seqDensityPos π (actualParam hm1 hmT hmd σ α γ)
      (measurable_actualParam hm1 hmT hmd σ hα_pos γ) T
  have hG_meas : Measurable G := measurable_signRows_prod
    (fun σ (q : π.Seed × (Fin T → ℝ)) =>
      (T : ℝ)⁻¹ * ∑ t : Fin T, actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t))
    fun σ => measurable_const.mul (Finset.measurable_fun_sum Finset.univ fun t _ =>
      (continuous_actualNormLoss hmd σ hα_pos _).measurable.comp (measurable_histAction π t))
  have hG0_meas : Measurable G0 := measurable_signRows_prod
    (fun σ (q : π.Seed × (Fin T → ℝ)) =>
      (T : ℝ)⁻¹ * ∑ t : Fin T, nullNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t))
    fun σ => measurable_const.mul (Finset.measurable_fun_sum Finset.univ fun t _ =>
      (continuous_nullNormLoss hmd σ (α := α) _).measurable.comp (measurable_histAction π t))
  have hG_bounds : ∀ p, 0 ≤ G p ∧ G p ≤ 2 / a := fun p => by
    dsimp [G]
    constructor
    · refine mul_nonneg (inv_nonneg.mpr hT_pos.le) (Finset.sum_nonneg fun t _ => ?_)
      exact (actualNormLoss_le_nullNormLoss_le hmd p.1 hα_pos hα_le1 _ (histAction_mem π p.2.1 p.2.2 t)).1
    · calc (T : ℝ)⁻¹ * ∑ t : Fin T, actualNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t)
          ≤ (T : ℝ)⁻¹ * ∑ _t : Fin T, (2 / a) := by
            refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun t _ => ?_) (inv_nonneg.mpr hT_pos.le)
            have hF := actualNormLoss_le_nullNormLoss_le hmd p.1 hα_pos hα_le1 (blockOf m T hm1 hmT t) (histAction_mem π p.2.1 p.2.2 t)
            exact le_trans (le_trans hF.2.1 hF.2.2) (div_le_div_of_nonneg_left (by norm_num) ha_pos (ha_le (blockOf m T hm1 hmT t)))
        _ = 2 / a := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
              ← mul_assoc, inv_mul_cancel₀ hT_pos.ne', one_mul]
  have hG0_bounds : ∀ p, 0 ≤ G0 p ∧ G0 p ≤ 2 / a := fun p => by
    dsimp [G0]
    constructor
    · refine mul_nonneg (inv_nonneg.mpr hT_pos.le) (Finset.sum_nonneg fun t _ => ?_)
      have hF := actualNormLoss_le_nullNormLoss_le hmd p.1 hα_pos hα_le1 (blockOf m T hm1 hmT t) (histAction_mem π p.2.1 p.2.2 t)
      exact le_trans hF.1 hF.2.1
    · calc (T : ℝ)⁻¹ * ∑ t : Fin T, nullNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t)
          ≤ (T : ℝ)⁻¹ * ∑ _t : Fin T, (2 / a) := by
            refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun t _ => ?_) (inv_nonneg.mpr hT_pos.le)
            have hF := actualNormLoss_le_nullNormLoss_le hmd p.1 hα_pos hα_le1 (blockOf m T hm1 hmT t) (histAction_mem π p.2.1 p.2.2 t)
            exact le_trans hF.2.2 (div_le_div_of_nonneg_left (by norm_num) ha_pos (ha_le (blockOf m T hm1 hmT t)))
        _ = 2 / a := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
              ← mul_assoc, inv_mul_cancel₀ hT_pos.ne', one_mul]
  have hQ_pos : ∀ p, 0 < Q p := fun p =>
    seqDensityPos_pos π (nullParam hm1 hmT hmd p.1 α γ)
      (fun r y hy => nullParam_range hm1 hmT hmd p.1 hα_pos hα_sum hγ0 hγ_le r hy) T p.2
  have hP_pos : ∀ p, 0 < P p := fun p =>
    seqDensityPos_pos π (actualParam hm1 hmT hmd p.1 α γ)
      (fun r y hy => actualParam_range hm1 hmT hmd p.1 hα_pos hα_sum hγ0 hγ_le r hy) T p.2
  have hQ_ub : ∀ p, Q p ≤ (2 : ℝ) ^ T := fun p =>
    (seqDensityPos_bounds π (nullParam hm1 hmT hmd p.1 α γ)
      (fun r y hy => nullParam_range hm1 hmT hmd p.1 hα_pos hα_sum hγ0 hγ_le r hy) T p.2).2
  have hP_ub : ∀ p, P p ≤ (2 : ℝ) ^ T := fun p =>
    (seqDensityPos_bounds π (actualParam hm1 hmT hmd p.1 α γ)
      (fun r y hy => actualParam_range hm1 hmT hmd p.1 hα_pos hα_sum hγ0 hγ_le r hy) T p.2).2
  have hQ_int : Integrable Q μJ :=
    Integrable.mono' (integrable_const ((2 : ℝ) ^ T)) hQ_meas.aestronglyMeasurable
      (Filter.Eventually.of_forall fun p => by rw [Real.norm_eq_abs, abs_of_pos (hQ_pos p)]; exact hQ_ub p)
  have hP_int : Integrable P μJ :=
    Integrable.mono' (integrable_const ((2 : ℝ) ^ T)) hP_meas.aestronglyMeasurable
      (Filter.Eventually.of_forall fun p => by rw [Real.norm_eq_abs, abs_of_pos (hP_pos p)]; exact hP_ub p)
  have hQ_one : ∫ p, Q p ∂μJ = 1 := by
    rw [MeasureTheory.integral_prod _ hQ_int, integral_unifSignMeasure]
    have h1 : ∀ σ, ∫ q, Q (σ, q) ∂μ = 1 := fun σ =>
      integral_seqDensityPos_one π (nullParam hm1 hmT hmd σ α γ)
        (measurable_nullParam hm1 hmT hmd σ hα_pos γ)
        (fun r y hy => nullParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy) T le_rfl
    simp_rw [h1]; exact avgSignRows_const 1
  have hP_one : ∫ p, P p ∂μJ = 1 := by
    rw [MeasureTheory.integral_prod _ hP_int, integral_unifSignMeasure]
    have h1 : ∀ σ, ∫ q, P (σ, q) ∂μ = 1 := fun σ =>
      integral_seqDensityPos_one π (actualParam hm1 hmT hmd σ α γ)
        (measurable_actualParam hm1 hmT hmd σ hα_pos γ)
        (fun r y hy => actualParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le r hy) T le_rfl
    simp_rw [h1]; exact avgSignRows_const 1
  have hGQ_int : Integrable (fun p => G p * Q p) μJ :=
    Integrable.mono' (integrable_const ((2 / a) * (2 : ℝ) ^ T)) (hG_meas.mul hQ_meas).aestronglyMeasurable
      (Filter.Eventually.of_forall fun p => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hG_bounds p).1, abs_of_pos (hQ_pos p)]
        exact mul_le_mul (hG_bounds p).2 (hQ_ub p) (hQ_pos p).le (by positivity))
  have hG0Q_int : Integrable (fun p => G0 p * Q p) μJ :=
    Integrable.mono' (integrable_const ((2 / a) * (2 : ℝ) ^ T)) (hG0_meas.mul hQ_meas).aestronglyMeasurable
      (Filter.Eventually.of_forall fun p => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hG0_bounds p).1, abs_of_pos (hQ_pos p)]
        exact mul_le_mul (hG0_bounds p).2 (hQ_ub p) (hQ_pos p).le (by positivity))
  have hGP_int : Integrable (fun p => G p * P p) μJ :=
    Integrable.mono' (integrable_const ((2 / a) * (2 : ℝ) ^ T)) (hG_meas.mul hP_meas).aestronglyMeasurable
      (Filter.Eventually.of_forall fun p => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hG_bounds p).1, abs_of_pos (hP_pos p)]
        exact mul_le_mul (hG_bounds p).2 (hP_ub p) (hP_pos p).le (by positivity))
  have hkl_int : Integrable (fun p => Q p * Real.log (Q p / P p)) μJ := by
    refine Integrable.mono' (integrable_const ((2 : ℝ) ^ T * ((T : ℝ) * Real.log 3))) ?_ ?_
    · exact (hQ_meas.mul ((hQ_meas.div hP_meas).log)).aestronglyMeasurable
    · filter_upwards with p
      have hb1 := seqDensityPos_bounds π (nullParam hm1 hmT hmd p.1 α γ)
        (fun r y hy => nullParam_range hm1 hmT hmd p.1 hα_pos hα_sum hγ0 hγ_le r hy) T p.2
      have hb2 := seqDensityPos_bounds π (actualParam hm1 hmT hmd p.1 α γ)
        (fun r y hy => actualParam_range hm1 hmT hmd p.1 hα_pos hα_sum hγ0 hγ_le r hy) T p.2
      have hdiv_hi : Q p / P p ≤ (3 : ℝ) ^ T := by
        calc Q p / P p ≤ (2 : ℝ) ^ T / (2 / 3 : ℝ) ^ T :=
              div_le_div₀ (by positivity) hb1.2 (by positivity) hb2.1
          _ = (3 : ℝ) ^ T := by rw [← div_pow]; norm_num
      have hdiv_lo : ((3 : ℝ) ^ T)⁻¹ ≤ Q p / P p := by
        calc ((3 : ℝ) ^ T)⁻¹ = (2 / 3 : ℝ) ^ T / (2 : ℝ) ^ T := by
              rw [← div_pow, ← inv_pow]; norm_num
          _ ≤ Q p / P p := div_le_div₀ (hQ_pos p).le hb1.1 (hP_pos p) hb2.2
      have habs : |Real.log (Q p / P p)| ≤ (T : ℝ) * Real.log 3 := by
        rw [abs_le]
        constructor
        · have h1 := Real.log_le_log (by positivity) hdiv_lo
          rw [Real.log_inv, Real.log_pow] at h1; linarith
        · have h2 := Real.log_le_log (div_pos (hQ_pos p) (hP_pos p)) hdiv_hi
          rw [Real.log_pow] at h2; linarith
      rw [Real.norm_eq_abs, abs_mul, abs_of_pos (hQ_pos p)]
      exact mul_le_mul hb1.2 habs (abs_nonneg _) (by positivity)
  have hEG0 : (3 / 4 : ℝ) ≤ ∫ p, G0 p * Q p ∂μJ := by
    rw [MeasureTheory.integral_prod _ hG0Q_int, integral_unifSignMeasure]
    have hrewrite : ∀ σ : SignRows d m,
        ∫ q, G0 (σ, q) * Q (σ, q) ∂μ =
          (T : ℝ)⁻¹ * ∑ t : Fin T,
            ∫ q, nullNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t) * Q (σ, q) ∂μ := by
      intro σ
      have hpull : (fun q => G0 (σ, q) * Q (σ, q)) =
          fun q => (T : ℝ)⁻¹ * ∑ t : Fin T,
            nullNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t) * Q (σ, q) := by
        ext q; dsimp [G0]; rw [mul_assoc, Finset.sum_mul]
      rw [hpull, integral_const_mul, integral_finsetSum Finset.univ]
      intro t _
      refine Integrable.mono' (integrable_const ((2 / a) * (2 : ℝ) ^ T)) ?_ ?_
      · exact (((continuous_nullNormLoss hmd σ (α := α) _).measurable.comp (measurable_histAction π t)).mul
          (measurable_seqDensityPos π (nullParam hm1 hmT hmd σ α γ)
            (measurable_nullParam hm1 hmT hmd σ hα_pos γ) T)).aestronglyMeasurable
      · filter_upwards with q
        have hF := actualNormLoss_le_nullNormLoss_le hmd σ hα_pos hα_le1 (blockOf m T hm1 hmT t) (histAction_mem π q.1 q.2 t)
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (le_trans hF.1 hF.2.1), abs_of_pos (hQ_pos (σ, q))]
        exact mul_le_mul (le_trans hF.2.2 (div_le_div_of_nonneg_left (by norm_num) ha_pos (ha_le (blockOf m T hm1 hmT t))))
          (hQ_ub (σ, q)) (hQ_pos (σ, q)).le (by positivity)
    simp_rw [hrewrite]
    rw [avgSignRows_const_mul, avgSignRows_sum]
    calc (3 / 4 : ℝ) = (T : ℝ)⁻¹ * ∑ _t : Fin T, (3 / 4 : ℝ) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
            ← mul_assoc, inv_mul_cancel₀ hT_pos.ne', one_mul]
      _ ≤ (T : ℝ)⁻¹ * ∑ t : Fin T, avgSignRows (fun σ =>
            ∫ q, nullNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t) * Q (σ, q) ∂μ) := by
          refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun t _ => ?_) (by positivity)
          exact null_cost_ge_three_fourths hm1 hmT hmd2 hd π hα_pos hα_sum hγ0 hγ_le hγ_scale t
  -- Step B: `E_Q[G0] - E_Q[G] ≤ 2 δ / a`.
  have hdiff_Q : ∫ p, G0 p * Q p ∂μJ - ∫ p, G p * Q p ∂μJ ≤ 2 * δ / a := by
    rw [← integral_sub hG0Q_int hGQ_int]
    have hpt_diff : ∀ p : SignRows d m × (π.Seed × (Fin T → ℝ)),
        G0 p * Q p - G p * Q p ≤
          (2 / a) * (T : ℝ)⁻¹ * ∑ t : Fin T,
            (if actualNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t) ≠
                nullNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t)
              then (1 : ℝ) else 0) * Q p := by
      intro p
      have hfac : G0 p * Q p - G p * Q p =
          (T : ℝ)⁻¹ * ∑ t : Fin T,
            (nullNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t) -
              actualNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t)) * Q p := by
        dsimp [G0, G]
        rw [← sub_mul, ← mul_sub, ← Finset.sum_sub_distrib, mul_assoc, Finset.sum_mul]
      rw [hfac, show (2 / a) * (T : ℝ)⁻¹ * ∑ t : Fin T,
          (if actualNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t) ≠
              nullNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t)
            then (1 : ℝ) else 0) * Q p =
          (T : ℝ)⁻¹ * ∑ t : Fin T, (2 / a) *
            ((if actualNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t) ≠
                nullNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t)
              then (1 : ℝ) else 0) * Q p) by rw [← Finset.mul_sum]; ring]
      refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun t _ => ?_) (by positivity)
      split_ifs with hne
      · rw [one_mul]
        refine mul_le_mul_of_nonneg_right ?_ (hQ_pos p).le
        have hF := actualNormLoss_le_nullNormLoss_le hmd p.1 hα_pos hα_le1 (blockOf m T hm1 hmT t) (histAction_mem π p.2.1 p.2.2 t)
        have h2a : 2 / α (blockOf m T hm1 hmT t) ≤ 2 / a :=
          div_le_div_of_nonneg_left (by norm_num) ha_pos (ha_le (blockOf m T hm1 hmT t))
        linarith [hF.1, hF.2.2]
      · push Not at hne
        simp [hne]
    have hrhs_int : Integrable (fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
        (2 / a) * (T : ℝ)⁻¹ * ∑ t : Fin T,
          (if actualNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t) ≠
              nullNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t)
            then (1 : ℝ) else 0) * Q p) μJ := by
      refine (integrable_finsetSum Finset.univ fun t _ => ?_).const_mul _
      refine Integrable.mono' (integrable_const ((2 : ℝ) ^ T)) ?_ ?_
      · refine ((measurable_signRows_prod (fun σ (q : π.Seed × (Fin T → ℝ)) =>
            if actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t) ≠
                nullNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t)
              then (1 : ℝ) else 0) fun σ => ?_).mul hQ_meas).aestronglyMeasurable
        have hset : MeasurableSet {q : π.Seed × (Fin T → ℝ) |
            actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t) ≠
              nullNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t)} :=
          (measurableSet_eq_fun
            ((continuous_actualNormLoss hmd σ hα_pos _).measurable.comp (measurable_histAction π t))
            ((continuous_nullNormLoss hmd σ (α := α) _).measurable.comp (measurable_histAction π t))).compl
        exact Measurable.ite hset measurable_const measurable_const
      · filter_upwards with p
        split_ifs
        · rw [one_mul, Real.norm_eq_abs, abs_of_pos (hQ_pos p)]; exact hQ_ub p
        · rw [zero_mul, norm_zero]; positivity
    calc ∫ p, (G0 p * Q p - G p * Q p) ∂μJ
        ≤ ∫ p, ((2 / a) * (T : ℝ)⁻¹ * ∑ t : Fin T,
            (if actualNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t) ≠
                nullNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t)
              then (1 : ℝ) else 0) * Q p) ∂μJ :=
          integral_mono (hG0Q_int.sub hGQ_int) hrhs_int hpt_diff
      _ = (2 / a) * (T : ℝ)⁻¹ * ∑ t : Fin T, avgSignRows (fun σ =>
            ∫ q, (if actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t) ≠
                    nullNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t)
                  then (1 : ℝ) else 0) * Q (σ, q) ∂μ) := by
          rw [MeasureTheory.integral_prod _ hrhs_int, integral_unifSignMeasure]
          have hpull : ∀ σ : SignRows d m,
              ∫ q, (2 / a) * (T : ℝ)⁻¹ * ∑ t : Fin T,
                (if actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t) ≠
                    nullNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t)
                  then (1 : ℝ) else 0) * Q (σ, q) ∂μ =
              (2 / a) * (T : ℝ)⁻¹ * ∑ t : Fin T,
                ∫ q, (if actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t) ≠
                        nullNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t)
                      then (1 : ℝ) else 0) * Q (σ, q) ∂μ := fun σ => by
            rw [integral_const_mul, integral_finsetSum Finset.univ]
            intro t _
            refine Integrable.mono' (integrable_const ((2 : ℝ) ^ T)) ?_ ?_
            · have hset : MeasurableSet {q : π.Seed × (Fin T → ℝ) |
                  actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t) ≠
                    nullNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t)} :=
                (measurableSet_eq_fun
                  ((continuous_actualNormLoss hmd σ hα_pos _).measurable.comp (measurable_histAction π t))
                  ((continuous_nullNormLoss hmd σ (α := α) _).measurable.comp (measurable_histAction π t))).compl
              exact ((Measurable.ite hset measurable_const measurable_const).mul
                (measurable_seqDensityPos π (nullParam hm1 hmT hmd σ α γ)
                  (measurable_nullParam hm1 hmT hmd σ hα_pos γ) T)).aestronglyMeasurable
            · filter_upwards with q
              split_ifs
              · rw [one_mul, Real.norm_eq_abs, abs_of_pos (hQ_pos (σ, q))]; exact hQ_ub (σ, q)
              · rw [zero_mul, norm_zero]; positivity
          simp_rw [hpull]
          rw [avgSignRows_const_mul, avgSignRows_sum]
      _ ≤ (2 / a) * (T : ℝ)⁻¹ * ∑ _t : Fin T, δ := by
          refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun t _ => ?_) (by positivity)
          exact le_trans (rare_cap_prob hm1 hmT hmd π hα_pos hα_sum hγ0 hγ_le t) (hδ_ge _)
      _ = 2 * δ / a := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          field_simp [hT_pos.ne', ha_pos.ne']
  -- Step C: Pinsker + joint KL bound (`eq:transfer`), proving `E_P[G] ≥ 1/2`.
  have hpinsker := pinsker_density (μ := μJ) (p := Q) (q := P) (V := G) (b := 2 / a)
    (by positivity) hQ_meas hP_meas hQ_pos hP_pos hQ_int hP_int hQ_one hP_one hkl_int hG_meas hG_bounds
  have hkl := joint_kl_le hm1 hmT hmd π ha_pos ha_le hα_sum hγ0 hγ_le hδ_ge
  have hkl_le : ∫ p, Q p * Real.log (Q p / P p) ∂μJ ≤ 216 * γ ^ 2 * (T : ℝ) * δ / a ^ 2 := hkl
  have hkl_nn : 0 ≤ ∫ p, Q p * Real.log (Q p / P p) ∂μJ := by
    have hpt : ∀ p, Q p - P p ≤ Q p * Real.log (Q p / P p) := fun p => by
      have hlog := Real.log_le_sub_one_of_pos (div_pos (hP_pos p) (hQ_pos p))
      rw [Real.log_div (hP_pos p).ne' (hQ_pos p).ne'] at hlog
      have hmul := mul_le_mul_of_nonneg_left hlog (hQ_pos p).le
      have hid : Q p * (P p / Q p - 1) = P p - Q p := by field_simp [(hQ_pos p).ne']
      rw [hid] at hmul
      rw [Real.log_div (hQ_pos p).ne' (hP_pos p).ne']; linarith
    have hsub_int : Integrable (fun p => Q p - P p) μJ := hQ_int.sub hP_int
    have hmono := integral_mono hsub_int hkl_int hpt
    rw [integral_sub hQ_int hP_int, hQ_one, hP_one, sub_self] at hmono
    exact hmono
  have ⟨hterm1, hterm2⟩ := weighted_blocks_transfer_algebra hm1 hmT hmd hd ha_ge hγ0 hγ_scale hδ_nn hδ_le hkl_nn hkl_le
  have hEPG : (1 / 2 : ℝ) ≤ ∫ p, G p * P p ∂μJ := by
    have habs := abs_sub_le_iff.mp hpinsker
    linarith [hEG0, hdiff_Q, hterm1, hterm2, habs.1]
  exact hEPG

/-- Generic integrability of `expectedObliviousRegret` over a measurable parameter family
(avoids unfolding concrete `Θ` inside `whnf`). -/
lemma integrable_expectedObliviousRegret {d T : ℕ}
    {Θ : Type*} [MeasurableSpace Θ] (μ : Measure Θ) [IsProbabilityMeasure μ]
    (π : Policy d T) (F : Θ → Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hF_obl : ∀ θ, IsObliviousSeq (F θ))
    (hF_meas : ∀ t, Measurable (fun p : Θ × EuclideanSpace ℝ (Fin d) => F p.1 t p.2)) :
    Integrable (fun θ => expectedObliviousRegret π (F θ)) μ := by
  let _ := π.measSeed
  let _ := π.isProb
  have hmeas_joint : Measurable (fun p : π.Seed × Θ =>
      staticRegret (F p.2) (playAction π (F p.2) p.1)) := by
    unfold staticRegret
    have hsum : Measurable (fun p : π.Seed × Θ =>
        ∑ t : Fin T, F p.2 t (playAction π (F p.2) p.1 t)) :=
      Finset.measurable_fun_sum Finset.univ fun t _ =>
        (hF_meas t).comp (measurable_snd.prodMk (measurable_playAction_joint π F hF_meas t))
    have hinf : Measurable (fun θ : Θ => ⨅ x : UnitBall d, ∑ t : Fin T, F θ t x.1) :=
      measurable_iInf_sum_loss F hF_meas
        (fun θ t => (hF_obl θ t).2.1) (fun θ t => (hF_obl θ t).2.2)
    exact hsum.sub (hinf.comp measurable_snd)
  have hint_joint : Integrable (fun p : π.Seed × Θ =>
      staticRegret (F p.2) (playAction π (F p.2) p.1)) (π.seedLaw.prod μ) := by
    refine Integrable.of_bound hmeas_joint.aestronglyMeasurable (T : ℝ) ?_
    filter_upwards with p
    rw [Real.norm_eq_abs, abs_le]
    exact staticRegret_bounds (fun t => (hF_obl p.2 t).2.2) (playAction_mem π (F p.2) p.1)
  exact hint_joint.integral_prod_right

/-- Generic integrability of swapped joint static regret on `Θ × π.Seed`. -/
lemma integrable_staticRegret_swap {d T : ℕ}
    {Θ : Type*} [MeasurableSpace Θ] (μ : Measure Θ) [IsProbabilityMeasure μ]
    (π : Policy d T) (F : Θ → Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hF_obl : ∀ θ, IsObliviousSeq (F θ))
    (hF_meas : ∀ t, Measurable (fun p : Θ × EuclideanSpace ℝ (Fin d) => F p.1 t p.2)) :
    letI := π.measSeed
    Integrable (fun p : Θ × π.Seed =>
      staticRegret (F p.1) (playAction π (F p.1) p.2)) (μ.prod π.seedLaw) := by
  let _ := π.measSeed
  let _ := π.isProb
  have hmeas_joint : Measurable (fun p : π.Seed × Θ =>
      staticRegret (F p.2) (playAction π (F p.2) p.1)) := by
    unfold staticRegret
    have hsum : Measurable (fun p : π.Seed × Θ =>
        ∑ t : Fin T, F p.2 t (playAction π (F p.2) p.1 t)) :=
      Finset.measurable_fun_sum Finset.univ fun t _ =>
        (hF_meas t).comp (measurable_snd.prodMk (measurable_playAction_joint π F hF_meas t))
    have hinf : Measurable (fun θ : Θ => ⨅ x : UnitBall d, ∑ t : Fin T, F θ t x.1) :=
      measurable_iInf_sum_loss F hF_meas
        (fun θ t => (hF_obl θ t).2.1) (fun θ t => (hF_obl θ t).2.2)
    exact hsum.sub (hinf.comp measurable_snd)
  refine Integrable.of_bound (hmeas_joint.comp measurable_swap).aestronglyMeasurable (T : ℝ) ?_
  filter_upwards with p
  rw [Real.norm_eq_abs, abs_le]
  exact staticRegret_bounds (fun t => (hF_obl p.1 t).2.2) (playAction_mem π (F p.1) p.2)

/-- Regret expectation identity for `realizedLossClamped` in Proposition 6. -/
lemma prop_weighted_blocks_regret_eq (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd : m ≤ d)
    (π : Policy d T) {α : Fin m → ℝ} {a γ : ℝ}
    (ha_pos : 0 < a) (ha_le : ∀ i, a ≤ α i)
    (hα_sum : ∑ i : Fin m, α i ^ 2 ≤ 1)
    (hγ0 : 0 ≤ γ) (hγ_le : ∀ i, γ ≤ α i / 4) :
    letI := π.measSeed
    letI := π.isProb
    let ν : Measure (SignRows d m × (Fin T → ℝ)) := (unifSignMeasure d m).prod (unifCube T)
    let μ := π.seedLaw.prod (unifCube T)
    let μJ := (unifSignMeasure d m).prod μ
    let F := realizedLossClamped hm1 hmT hmd α γ
    let G := fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
      (T : ℝ)⁻¹ * ∑ t : Fin T, actualNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t)
    let P := fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
      seqDensityPos π (actualParam hm1 hmT hmd p.1 α γ) T p.2
    ∫ θ, expectedObliviousRegret π (F θ) ∂ν = (γ * (T : ℝ) / 6) * ∫ p, G p * P p ∂μJ := by
  classical
  have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast (by omega : 0 < T)
  have hα_pos : ∀ i, 0 < α i := fun i => lt_of_lt_of_le ha_pos (ha_le i)
  have hα_le1 : ∀ i, α i ≤ 1 := fun i => by
    have hsq : α i ^ 2 ≤ 1 :=
      le_trans (Finset.single_le_sum (fun j _ => sq_nonneg (α j)) (Finset.mem_univ i)) hα_sum
    nlinarith [hα_pos i]
  let _ := π.measSeed
  let _ := π.isProb
  let ν : Measure (SignRows d m × (Fin T → ℝ)) := (unifSignMeasure d m).prod (unifCube T)
  have _ : IsProbabilityMeasure ν := inferInstance
  let μ := π.seedLaw.prod (unifCube T)
  have _ : IsProbabilityMeasure μ := inferInstance
  let μJ := (unifSignMeasure d m).prod μ
  have _ : IsProbabilityMeasure μJ := inferInstance
  let F := realizedLossClamped hm1 hmT hmd α γ
  let G := fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
    (T : ℝ)⁻¹ * ∑ t : Fin T, actualNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t)
  let P := fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
    seqDensityPos π (actualParam hm1 hmT hmd p.1 α γ) T p.2
  have hG_meas : Measurable G := measurable_signRows_prod
    (fun σ (q : π.Seed × (Fin T → ℝ)) =>
      (T : ℝ)⁻¹ * ∑ t : Fin T, actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π q.1 q.2 t))
    fun σ => measurable_const.mul (Finset.measurable_fun_sum Finset.univ fun t _ =>
      (continuous_actualNormLoss hmd σ hα_pos _).measurable.comp (measurable_histAction π t))
  have hP_meas : Measurable P := measurable_signRows_prod
    (fun σ q => seqDensityPos π (actualParam hm1 hmT hmd σ α γ) T q) fun σ =>
    measurable_seqDensityPos π (actualParam hm1 hmT hmd σ α γ)
      (measurable_actualParam hm1 hmT hmd σ hα_pos γ) T
  have hG_bounds : ∀ p, 0 ≤ G p ∧ G p ≤ 2 / a := fun p => by
    dsimp [G]
    constructor
    · refine mul_nonneg (inv_nonneg.mpr hT_pos.le) (Finset.sum_nonneg fun t _ => ?_)
      exact (actualNormLoss_le_nullNormLoss_le hmd p.1 hα_pos hα_le1 _ (histAction_mem π p.2.1 p.2.2 t)).1
    · calc (T : ℝ)⁻¹ * ∑ t : Fin T, actualNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t)
          ≤ (T : ℝ)⁻¹ * ∑ _t : Fin T, (2 / a) := by
            refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun t _ => ?_) (inv_nonneg.mpr hT_pos.le)
            have hF := actualNormLoss_le_nullNormLoss_le hmd p.1 hα_pos hα_le1 (blockOf m T hm1 hmT t) (histAction_mem π p.2.1 p.2.2 t)
            exact le_trans (le_trans hF.2.1 hF.2.2) (div_le_div_of_nonneg_left (by norm_num) ha_pos (ha_le (blockOf m T hm1 hmT t)))
        _ = 2 / a := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
              ← mul_assoc, inv_mul_cancel₀ hT_pos.ne', one_mul]
  have hP_pos : ∀ p, 0 < P p := fun p =>
    seqDensityPos_pos π (actualParam hm1 hmT hmd p.1 α γ)
      (fun r y hy => actualParam_range hm1 hmT hmd p.1 hα_pos hα_sum hγ0 hγ_le r hy) T p.2
  have hP_ub : ∀ p, P p ≤ (2 : ℝ) ^ T := fun p =>
    (seqDensityPos_bounds π (actualParam hm1 hmT hmd p.1 α γ)
      (fun r y hy => actualParam_range hm1 hmT hmd p.1 hα_pos hα_sum hγ0 hγ_le r hy) T p.2).2
  have hGP_int : Integrable (fun p => G p * P p) μJ :=
    Integrable.mono' (integrable_const ((2 / a) * (2 : ℝ) ^ T)) (hG_meas.mul hP_meas).aestronglyMeasurable
      (Filter.Eventually.of_forall fun p => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hG_bounds p).1, abs_of_pos (hP_pos p)]
        exact mul_le_mul (hG_bounds p).2 (hP_ub p) (hP_pos p).le (by positivity))
  -- Step D: Connect `∫ θ, expectedObliviousRegret π (F θ) ∂ν` to `(γ * T / 6) * ∫ p, G p * P p ∂μJ`.
  have hreg_eq : ∫ θ, expectedObliviousRegret π (F θ) ∂ν = (γ * (T : ℝ) / 6) * ∫ p, G p * P p ∂μJ := by
    have hreg_int : Integrable (fun θ : SignRows d m × (Fin T → ℝ) => expectedObliviousRegret π (F θ)) ν :=
      integrable_expectedObliviousRegret ν π F
        (fun θ => (realizedLoss_isRestricted hm1 hmT hmd θ.1 hα_pos hα_sum hγ0 hγ_le
          (fun t => clamp01_mem_Icc (θ.2 t))).1)
        (measurable_realizedLossClamped hm1 hmT hmd hα_pos γ)
    rw [MeasureTheory.integral_prod _ hreg_int, integral_unifSignMeasure]
    rw [MeasureTheory.integral_prod _ hGP_int, integral_unifSignMeasure, ← avgSignRows_const_mul]
    congr 1
    ext σ
    -- For fixed `σ`, prove `∫ u, expectedObliviousRegret π (F (σ, u)) ∂(unifCube T) = (γ * T / 6) * ∫ q, G (σ, q) * P (σ, q) ∂μ`.
    have hreg_u : ∫ u, expectedObliviousRegret π (F (σ, u)) ∂(unifCube T) =
        ∫ s, (∫ u, γ * ∑ t : Fin T, u t * (1 - u t) *
          actualNormLoss hmd σ α (blockOf m T hm1 hmT t)
            (playAction π (fun k y => channelMap (γ * actualNormLoss hmd σ α (blockOf m T hm1 hmT k) y) (u k)) s t)
          ∂(unifCube T)) ∂π.seedLaw := by
      have hFσ : ∀ t, Measurable (fun p : (Fin T → ℝ) × EuclideanSpace ℝ (Fin d) => F (σ, p.1) t p.2) := by
        intro t
        dsimp [F, realizedLossClamped, realizedLoss, channelMap]
        have hFm : Measurable (fun p : (Fin T → ℝ) × EuclideanSpace ℝ (Fin d) =>
            γ * actualNormLoss hmd σ α (blockOf m T hm1 hmT t) p.2) :=
          measurable_const.mul ((continuous_actualNormLoss hmd σ hα_pos _).measurable.comp measurable_snd)
        have hum : Measurable (fun p : (Fin T → ℝ) × EuclideanSpace ℝ (Fin d) => clamp01 (p.1 t)) :=
          continuous_clamp01.measurable.comp ((measurable_pi_apply t).comp measurable_fst)
        exact hum.add ((hFm.mul hum).mul (measurable_const.sub hum))
      have hjoint_int : Integrable (fun p : (Fin T → ℝ) × π.Seed =>
          staticRegret (F (σ, p.1)) (playAction π (F (σ, p.1)) p.2)) ((unifCube T).prod π.seedLaw) :=
        integrable_staticRegret_swap (unifCube T) π (fun u => F (σ, u))
          (fun u => (realizedLoss_isRestricted hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le
            (fun t => clamp01_mem_Icc (u t))).1) hFσ
      unfold expectedObliviousRegret
      rw [← MeasureTheory.integral_prod _ hjoint_int, MeasureTheory.integral_prod_symm _ hjoint_int]
      refine integral_congr_ae (Filter.Eventually.of_forall fun s => ?_)
      refine integral_congr_ae ?_
      filter_upwards [ae_mem_Icc_unifCube T] with u hu
      have hclamp : (fun t => clamp01 (u t)) = u := funext fun t => clamp01_eq_of_mem (hu t)
      have hFeq : F (σ, u) = realizedLoss hm1 hmT hmd σ α γ u := by
        dsimp [F, realizedLossClamped]; rw [hclamp]
      rw [hFeq, staticRegret_realizedLoss hm1 hmT hmd σ hα_pos hα_sum hγ0 hu]
      rfl
    rw [hreg_u]
    have hinner_s : ∀ s : π.Seed,
        (∫ u, γ * ∑ t : Fin T, u t * (1 - u t) *
            actualNormLoss hmd σ α (blockOf m T hm1 hmT t)
              (playAction π (fun k y => channelMap (γ * actualNormLoss hmd σ α (blockOf m T hm1 hmT k) y) (u k)) s t)
            ∂(unifCube T)) =
        (γ * (T : ℝ) / 6) * ∫ z, G (σ, s, z) * P (σ, s, z) ∂(unifCube T) := by
      intro s
      have hsixth := integral_regret_eq_sixth_sum π
        (fun t y => actualNormLoss hmd σ α (blockOf m T hm1 hmT t) y) γ
        (fun t => (continuous_actualNormLoss hmd σ hα_pos _).measurable)
        (fun t y hy => ⟨(actualNormLoss_le_nullNormLoss_le hmd σ hα_pos hα_le1 _ hy).1,
          actualParam_range hm1 hmT hmd σ hα_pos hα_sum hγ0 hγ_le t hy⟩)
        ⟨2 / a, fun t y hy => le_trans
          (le_trans (actualNormLoss_le_nullNormLoss_le hmd σ hα_pos hα_le1 _ hy).2.1
            (actualNormLoss_le_nullNormLoss_le hmd σ hα_pos hα_le1 _ hy).2.2)
          (div_le_div_of_nonneg_left (by norm_num) ha_pos (ha_le _))⟩ s
      rw [hsixth]
      have hsum_int :
          ∑ t : Fin T, ∫ z, actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π s z t) *
            seqDensity π (actualParam hm1 hmT hmd σ α γ) s z T ∂(unifCube T) =
          (T : ℝ) * ∫ z, G (σ, s, z) * P (σ, s, z) ∂(unifCube T) := by
        have hae_t : ∀ t : Fin T,
            (fun z => actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π s z t) *
              seqDensity π (actualParam hm1 hmT hmd σ α γ) s z T) =ᵐ[unifCube T]
            (fun z => actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π s z t) *
              P (σ, s, z)) := fun t => by
          filter_upwards [ae_mem_Icc_unifCube T] with z hz
          dsimp only [P, seqDensityPos]; simp [hz]
        simp_rw [show ∀ t : Fin T,
            ∫ z, actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π s z t) *
              seqDensity π (actualParam hm1 hmT hmd σ α γ) s z T ∂(unifCube T) =
            ∫ z, actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π s z t) *
              P (σ, s, z) ∂(unifCube T) from fun t => integral_congr_ae (hae_t t)]
        rw [← integral_finsetSum Finset.univ]
        · rw [← integral_const_mul]
          refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
          dsimp [G]
          rw [← Finset.sum_mul, ← mul_assoc, ← mul_assoc, mul_inv_cancel₀ hT_pos.ne', one_mul]
        · intro t _
          refine Integrable.mono' (integrable_const ((2 / a) * (2 : ℝ) ^ T)) ?_ ?_
          · have hmeas1 : Measurable (fun z : Fin T → ℝ =>
                actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π s z t)) :=
              @Measurable.of_uncurry_left π.Seed (Fin T → ℝ) ℝ π.measSeed _ _
                (fun s' z => actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π s' z t))
                ((continuous_actualNormLoss hmd σ hα_pos _).measurable.comp (measurable_histAction π t)) s
            have hmeas2 : Measurable (fun z : Fin T → ℝ => P (σ, s, z)) :=
              @Measurable.of_uncurry_left π.Seed (Fin T → ℝ) ℝ π.measSeed _ _
                (fun s' z => P (σ, s', z))
                (measurable_seqDensityPos π (actualParam hm1 hmT hmd σ α γ)
                  (measurable_actualParam hm1 hmT hmd σ hα_pos γ) T) s
            exact (hmeas1.mul hmeas2).aestronglyMeasurable
          · filter_upwards with z
            have hF := actualNormLoss_le_nullNormLoss_le hmd σ hα_pos hα_le1 (blockOf m T hm1 hmT t) (histAction_mem π s z t)
            rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg hF.1, abs_of_pos (hP_pos (σ, s, z))]
            exact mul_le_mul (le_trans (le_trans hF.2.1 hF.2.2)
              (div_le_div_of_nonneg_left (by norm_num) ha_pos (ha_le (blockOf m T hm1 hmT t))))
              (hP_ub (σ, s, z)) (hP_pos (σ, s, z)).le (by positivity)
      change (γ / 6) * ∑ t : Fin T, ∫ z, actualNormLoss hmd σ α (blockOf m T hm1 hmT t) (histAction π s z t) *
          seqDensity π (actualParam hm1 hmT hmd σ α γ) s z T ∂(unifCube T) =
        (γ * (T : ℝ) / 6) * ∫ z, G (σ, s, z) * P (σ, s, z) ∂(unifCube T)
      rw [hsum_int]; ring
    simp_rw [hinner_s]
    rw [integral_const_mul]
    have hGPσ : Integrable (fun q => G (σ, q) * P (σ, q)) μ :=
      Integrable.mono' (integrable_const ((2 / a) * (2 : ℝ) ^ T))
        (((measurable_const.mul (Finset.measurable_fun_sum Finset.univ fun t _ =>
          (continuous_actualNormLoss hmd σ hα_pos _).measurable.comp (measurable_histAction π t))).mul
          (measurable_seqDensityPos π (actualParam hm1 hmT hmd σ α γ)
            (measurable_actualParam hm1 hmT hmd σ hα_pos γ) T)).aestronglyMeasurable)
        (Filter.Eventually.of_forall fun q => by
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hG_bounds (σ, q)).1, abs_of_pos (hP_pos (σ, q))]
          exact mul_le_mul (hG_bounds (σ, q)).2 (hP_ub (σ, q)) (hP_pos (σ, q)).le (by positivity))
    rw [← MeasureTheory.integral_prod _ hGPσ]
  exact hreg_eq

/-- Proposition 6 (Single-law Bayes lower bound, Eq. (11)):
One fixed probability law `(unifSignMeasure d m).prod (unifCube T)` on restricted
oblivious loss sequences forces expected static regret at least
`(10^-4 / 12) min(a T, d √(m T))` against EVERY policy `π`. -/
theorem prop_weighted_blocks_law (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd2 : 2 * m ≤ d)
    (hd : 4096 ≤ d)
    {α : Fin m → ℝ} {a δ : ℝ}
    (ha_ge : (d : ℝ)⁻¹ ≤ a) (ha_le : ∀ i, a ≤ α i)
    (hα_sum : ∑ i : Fin m, α i ^ 2 ≤ 1)
    (hδ_ge : ∀ i, blockDelta d m α i ≤ δ)
    (hδ_le : δ ≤ ((2 * (d : ℝ)) ^ 16)⁻¹) :
    let hmd : m ≤ d := by omega
    let γ : ℝ := (1 / 10000 : ℝ) * min a ((d : ℝ) * Real.sqrt ((m : ℝ) / (T : ℝ)))
    let ν : Measure (SignRows d m × (Fin T → ℝ)) := (unifSignMeasure d m).prod (unifCube T)
    let F := realizedLossClamped hm1 hmT hmd α γ
    (∀ θ, IsRestrictedObliviousSeq (F θ)) ∧
    (∀ t, Measurable (fun p : (SignRows d m × (Fin T → ℝ)) × EuclideanSpace ℝ (Fin d) => F p.1 t p.2)) ∧
    (∀ π : Policy d T,
      ((1 / 10000 : ℝ) / 12) * min (a * (T : ℝ)) ((d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ))) ≤
        ∫ θ, expectedObliviousRegret π (F θ) ∂ν) := by
  classical
  have hmd : m ≤ d := by omega
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (by omega : 0 < d)
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 0 < m)
  have hT_pos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast (by omega : 0 < T)
  have ha_pos : 0 < a := lt_of_lt_of_le (inv_pos.mpr hd_pos) ha_ge
  have hα_pos : ∀ i, 0 < α i := fun i => lt_of_lt_of_le ha_pos (ha_le i)
  have hα_le1 : ∀ i, α i ≤ 1 := fun i => by
    have hsq : α i ^ 2 ≤ 1 :=
      le_trans (Finset.single_le_sum (fun j _ => sq_nonneg (α j)) (Finset.mem_univ i)) hα_sum
    nlinarith [hα_pos i]
  have hδ_nn : 0 ≤ δ :=
    le_trans (blockDelta_nonneg d m α ⟨0, by omega⟩) (hδ_ge ⟨0, by omega⟩)
  let γ : ℝ := (1 / 10000 : ℝ) * min a ((d : ℝ) * Real.sqrt ((m : ℝ) / (T : ℝ)))
  have hγ0 : 0 ≤ γ := mul_nonneg (by norm_num) (le_min ha_pos.le (by positivity))
  have hγ_le_a : γ ≤ a / 4 := by
    have h1 : γ ≤ (1 / 10000 : ℝ) * a := mul_le_mul_of_nonneg_left (min_le_left _ _) (by norm_num)
    linarith
  have hγ_le : ∀ i, γ ≤ α i / 4 := fun i => le_trans hγ_le_a (by linarith [ha_le i])
  have hγ_scale : γ ≤ (1 / 10000 : ℝ) * (d : ℝ) * Real.sqrt ((m : ℝ) / (T : ℝ)) := by
    have h1 : γ ≤ (1 / 10000 : ℝ) * ((d : ℝ) * Real.sqrt ((m : ℝ) / (T : ℝ))) :=
      mul_le_mul_of_nonneg_left (min_le_right _ _) (by norm_num)
    linarith
  let ν : Measure (SignRows d m × (Fin T → ℝ)) := (unifSignMeasure d m).prod (unifCube T)
  have _ : IsProbabilityMeasure ν := inferInstance
  let F := realizedLossClamped hm1 hmT hmd α γ
  refine ⟨?_, ?_, ?_⟩
  · intro θ
    exact realizedLoss_isRestricted hm1 hmT hmd θ.1 hα_pos hα_sum hγ0 hγ_le
      (fun t => clamp01_mem_Icc (θ.2 t))
  · exact measurable_realizedLossClamped hm1 hmT hmd hα_pos γ
  · intro π
    let _ := π.measSeed
    let _ := π.isProb
    let μ := π.seedLaw.prod (unifCube T)
    have _ : IsProbabilityMeasure μ := inferInstance
    let μJ := (unifSignMeasure d m).prod μ
    have _ : IsProbabilityMeasure μJ := inferInstance
    let P := fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
      seqDensityPos π (actualParam hm1 hmT hmd p.1 α γ) T p.2
    let G := fun p : SignRows d m × (π.Seed × (Fin T → ℝ)) =>
      (T : ℝ)⁻¹ * ∑ t : Fin T, actualNormLoss hmd p.1 α (blockOf m T hm1 hmT t) (histAction π p.2.1 p.2.2 t)
    have hEPG : (1 / 2 : ℝ) ≤ ∫ p, G p * P p ∂μJ :=
      prop_weighted_blocks_EPG hm1 hmT hmd2 hd π ha_ge ha_le hα_sum hδ_ge hδ_le
    have hreg_eq : ∫ θ, expectedObliviousRegret π (F θ) ∂ν = (γ * (T : ℝ) / 6) * ∫ p, G p * P p ∂μJ :=
      prop_weighted_blocks_regret_eq hm1 hmT hmd π ha_pos ha_le hα_sum hγ0 hγ_le
    -- Step E: Combine `hreg_eq`, `hEPG`, and algebraic identity for `γ * T`.
    rw [hreg_eq]
    have hγT : γ * (T : ℝ) = (1 / 10000 : ℝ) * min (a * (T : ℝ)) ((d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ))) := by
      dsimp [γ]
      have hsqrt_T : Real.sqrt ((m : ℝ) / (T : ℝ)) * (T : ℝ) = Real.sqrt ((m : ℝ) * (T : ℝ)) := by
        rw [Real.sqrt_div hm_pos.le, div_mul_eq_mul_div,
          show Real.sqrt (m : ℝ) * (T : ℝ) / Real.sqrt (T : ℝ) =
            Real.sqrt (m : ℝ) * ((T : ℝ) / Real.sqrt (T : ℝ)) by ring,
          Real.div_sqrt, ← Real.sqrt_mul hm_pos.le]
      rw [mul_assoc, min_mul_of_nonneg _ _ hT_pos.le, mul_assoc, hsqrt_T]
    calc ((1 / 10000 : ℝ) / 12) * min (a * (T : ℝ)) ((d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ)))
        = (γ * (T : ℝ) / 6) * (1 / 2) := by rw [hγT]; ring
      _ ≤ (γ * (T : ℝ) / 6) * ∫ p, G p * P p ∂μJ :=
          mul_le_mul_of_nonneg_left hEPG (by positivity)

/-- Proposition 6 (Minimax corollary): under the weighted-block hypotheses,
both `adversarialMinimaxRestricted d T` and `adversarialMinimax d T` are at least
`(10^-4 / 12) min(a T, d √(m T))`. -/
theorem prop_weighted_blocks_minimax (hm1 : 1 ≤ m) (hmT : m ≤ T) (hmd2 : 2 * m ≤ d)
    (hd : 4096 ≤ d)
    {α : Fin m → ℝ} {a δ : ℝ}
    (ha_ge : (d : ℝ)⁻¹ ≤ a) (ha_le : ∀ i, a ≤ α i)
    (hα_sum : ∑ i : Fin m, α i ^ 2 ≤ 1)
    (hδ_ge : ∀ i, blockDelta d m α i ≤ δ)
    (hδ_le : δ ≤ ((2 * (d : ℝ)) ^ 16)⁻¹) :
    ((1 / 10000 : ℝ) / 12) * min (a * (T : ℝ)) ((d : ℝ) * Real.sqrt ((m : ℝ) * (T : ℝ))) ≤
      adversarialMinimaxRestricted d T := by
  have hlaw := prop_weighted_blocks_law hm1 hmT hmd2 hd ha_ge ha_le hα_sum hδ_ge hδ_le
  exact bayes_lower_bound_le_adversarialMinimaxRestricted
    ((unifSignMeasure d m).prod (unifCube T)) _ hlaw.1 hlaw.2.1 hlaw.2.2

end WeightedBlocksCore

end ML2BCO
