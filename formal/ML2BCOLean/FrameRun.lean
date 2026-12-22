module

public import ML2BCOLean.WidthBound

/-!
# Section 6.1: Good Gaussian Frames, Measurable Frame State Machine, and Stepwise Bounds

This module implements the algorithmic state machine and stepwise analytical bounds for Section 6
of `main.tex`:
1. **`GoodFrame P f c m A`** (`eq:frame`): the four target frame guarantees (operator norm
   `‖A‖ ≤ 2/√d`, Gaussian mean `E[e(m + A W)] ≤ f_0 + h`, depth `≤ D` for `x_∘` and `b_0 c`,
   and Gaussian width `w(H) ≤ d L^6`).
2. **`StageParams` scale inequalities**: exact bounds on `nFrame`, `α`, `β`, `α √(n d)`,
   `β √(n d)`, `β n`, `α n h`.
3. **Measurable `frameRunKernel : HaltingKernel d P.nFrame Unit (FrameRecord d P.nFrame)`**:
   exact Section 6.1 updates with deterministic zero-play virtual fast-forwarding (`p > 1`),
   real clipped score estimates (`ĝ, M̂`), absorbing stopping outside `d/2 I ⪯ Q ⪯ H_0 I ∧ ‖μ‖ ≤ 4 D`,
   and full trajectory theorem `frameRunKernel_trajectory_spec`.
4. **Deterministic stepwise bounds, clipping bias, and conditional sub-exponential moments**:
   `‖ĝ‖ ≤ 22 √d L^2`, `‖M̂‖ ≤ 52 d L^3`, `‖M̂‖_F^2 ≤ 2800 d^2 L^6`, `β ‖M̂‖ ≤ 1/4`,
   `(1/2) Q ⪯ Q_+ ⪯ (3/2) Q`, tiny clipping bias `O((d+1)^3 exp(-L^2 / 4))`, and conditional
   `k! b^k` moment bounds for linear, quadratic, and trace increments.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal MatrixOrder

namespace ML2BCO

/-! ### Part 1: GoodFrame Specification and Stage Scale Inequalities -/
section GoodFrameAndScales

/-- **Good Gaussian Frame (`eq:frame`, Section 6)**!
For stage parameters `P`, convex bounded loss `f`, warm point `c`, mean `m`, and matrix `A`:
* `A` is symmetric positive definite with `‖A‖ ≤ 2 / √d`
* `E[e(m + A W)] ≤ f_0 + h`
* `‖A⁻¹ (x₀ - m)‖ ≤ D` for every minimizer `x₀ ∈ b₀ B` of `f` on `b₀ B`, and `‖A⁻¹ (b₀ c - m)‖ ≤ D`
* `w({u | ‖u‖ ≤ 2 D ∧ e(m + A u) ≤ f_0 + 6 h}) ≤ d L^6`. -/
structure GoodFrame {d : ℕ} (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (c m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) : Prop where
  A_posDef : A.PosDef
  opNorm_le : matOpNorm A ≤ 2 / Real.sqrt d
  mean_le : ∫ w, radExt f P.G (m + matApply A w) ∂stdGauss d ≤ radMin f P.G + P.h
  depth_x0 : ∀ x₀ ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase P.G),
    f x₀ = radMin f P.G → ‖matApply A⁻¹ (x₀ - m)‖ ≤ P.D
  depth_c' : ‖matApply A⁻¹ (radBase P.G • c - m)‖ ≤ P.D
  width_le : gaussWidth {u : EuclideanSpace ℝ (Fin d) |
      ‖u‖ ≤ 2 * P.D ∧ radExt f P.G (m + matApply A u) ≤ radMin f P.G + 6 * P.h} ≤
    (d : ℝ) * P.L ^ 6

namespace StageParams

variable {d : ℕ}

lemma d_pos (P : StageParams d) : (0 : ℝ) < d := Nat.cast_pos.mpr (by have := P.hd; omega)
lemma d_ge_one (P : StageParams d) : (1 : ℝ) ≤ d := Nat.one_le_cast.mpr P.hd

lemma G_le_100_h (P : StageParams d) : P.G ≤ 100 * P.h := by
  unfold h
  have h1 : (1 : ℝ) ≤ (d : ℝ) ^ ((1 / 6 : ℝ)) := Real.one_le_rpow P.d_ge_one (by norm_num)
  have h2 : 100 * ((d : ℝ) ^ ((1 / 6 : ℝ)) * P.G / 100) = (d : ℝ) ^ ((1 / 6 : ℝ)) * P.G := by ring
  rw [h2]; nlinarith [P.hG0]

lemma h_ge_G_div_100 (P : StageParams d) : P.G / 100 ≤ P.h := by
  linarith [P.G_le_100_h]

lemma nFrame_ge (P : StageParams d) :
    (d : ℝ) ^ 3 * P.L ^ 34 / P.h ^ 2 ≤ (P.nFrame : ℝ) :=
  Nat.le_ceil _

lemma nFrame_le (P : StageParams d) :
    (P.nFrame : ℝ) ≤ 2 * ((d : ℝ) ^ 3 * P.L ^ 34 / P.h ^ 2) := by
  have hd1 := P.d_ge_one
  have hL1 := P.L_ge_one
  have hh0 := P.h_pos
  have hh1 := P.h_le_cent
  have hbase_ge1 : (1 : ℝ) ≤ (d : ℝ) ^ 3 * P.L ^ 34 / P.h ^ 2 := by
    rw [one_le_div (sq_pos_of_pos hh0)]
    have h1 : (1 : ℝ) ≤ (d : ℝ) ^ 3 := one_le_pow₀ hd1
    have h2 : (1 : ℝ) ≤ P.L ^ 34 := one_le_pow₀ hL1
    have h3 : P.h ^ 2 ≤ 1 := by nlinarith
    nlinarith
  have hceil : (P.nFrame : ℝ) < (d : ℝ) ^ 3 * P.L ^ 34 / P.h ^ 2 + 1 :=
    Nat.ceil_lt_add_one (by positivity)
  linarith

lemma α_mul_sqrt_nd (P : StageParams d) :
    P.α * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ)) = (d : ℝ) / P.L ^ 6 := by
  unfold α
  have hd := P.d_pos
  have hn : (0 : ℝ) < P.nFrame := Nat.cast_pos.mpr P.nFrame_pos
  have hL := P.L_pos
  have hsq : Real.sqrt ((d : ℝ) / (P.nFrame : ℝ)) * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ)) = (d : ℝ) := by
    rw [← Real.sqrt_mul (div_nonneg hd.le hn.le)]
    have : (d : ℝ) / (P.nFrame : ℝ) * ((P.nFrame : ℝ) * (d : ℝ)) = (d : ℝ) ^ 2 := by
      field_simp [hn.ne']
    rw [this, Real.sqrt_sq hd.le]
  calc Real.sqrt ((d : ℝ) / (P.nFrame : ℝ)) * P.L ^ (-6 : ℤ) * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ))
      = (Real.sqrt ((d : ℝ) / (P.nFrame : ℝ)) * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ))) * P.L ^ (-6 : ℤ) := by ring
    _ = (d : ℝ) * (P.L ^ 6)⁻¹ := by rw [hsq, zpow_neg]; norm_cast
    _ = (d : ℝ) / P.L ^ 6 := by rw [div_eq_mul_inv]

lemma β_mul_sqrt_nd (P : StageParams d) :
    P.β * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ)) = 1 / (8 * P.L ^ 14) := by
  unfold β lam
  have hd := P.d_pos
  have hL := P.L_pos
  calc P.α * (1 / ((d : ℝ) * P.L ^ 8)) / 8 * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ))
      = (P.α * Real.sqrt ((P.nFrame : ℝ) * (d : ℝ))) * (1 / ((d : ℝ) * P.L ^ 8)) / 8 := by ring
    _ = ((d : ℝ) / P.L ^ 6) * (1 / ((d : ℝ) * P.L ^ 8)) / 8 := by rw [P.α_mul_sqrt_nd]
    _ = 1 / (8 * P.L ^ 14) := by field_simp [hd.ne', hL.ne']

lemma α_le (P : StageParams d) : P.α ≤ P.h / ((d : ℝ) * P.L ^ 23) := by
  unfold α
  have hd := P.d_pos
  have hn : (0 : ℝ) < P.nFrame := Nat.cast_pos.mpr P.nFrame_pos
  have hL := P.L_pos
  have hh := P.h_pos
  have hfrac : (d : ℝ) / (P.nFrame : ℝ) ≤ P.h ^ 2 / ((d : ℝ) ^ 2 * P.L ^ 34) := by
    rw [div_le_div_iff₀ hn (by positivity)]
    have h1 := P.nFrame_ge
    have h2 := (div_le_iff₀ (sq_pos_of_pos hh)).mp h1
    nlinarith
  have hsq : Real.sqrt ((d : ℝ) / (P.nFrame : ℝ)) ≤ P.h / ((d : ℝ) * P.L ^ 17) := by
    calc Real.sqrt ((d : ℝ) / (P.nFrame : ℝ))
        ≤ Real.sqrt (P.h ^ 2 / ((d : ℝ) ^ 2 * P.L ^ 34)) := Real.sqrt_le_sqrt hfrac
      _ = Real.sqrt ((P.h / ((d : ℝ) * P.L ^ 17)) ^ 2) := by
          congr 1; rw [div_pow, mul_pow, ← pow_mul]
      _ = P.h / ((d : ℝ) * P.L ^ 17) := Real.sqrt_sq (by positivity)
  calc Real.sqrt ((d : ℝ) / (P.nFrame : ℝ)) * P.L ^ (-6 : ℤ)
      ≤ (P.h / ((d : ℝ) * P.L ^ 17)) * (P.L ^ 6)⁻¹ := by
        rw [zpow_neg]; norm_cast
        exact mul_le_mul_of_nonneg_right hsq (by positivity)
    _ = P.h / ((d : ℝ) * P.L ^ 23) := by field_simp [hd.ne', hL.ne']

lemma α_ge (P : StageParams d) : P.h / (2 * (d : ℝ) * P.L ^ 23) ≤ P.α := by
  unfold α
  have hd := P.d_pos
  have hn : (0 : ℝ) < P.nFrame := Nat.cast_pos.mpr P.nFrame_pos
  have hL := P.L_pos
  have hh := P.h_pos
  have hfrac : P.h ^ 2 / (4 * (d : ℝ) ^ 2 * P.L ^ 34) ≤ (d : ℝ) / (P.nFrame : ℝ) := by
    rw [div_le_div_iff₀ (by positivity) hn]
    have h1 := P.nFrame_le
    have h2 : (P.nFrame : ℝ) * P.h ^ 2 ≤ 2 * ((d : ℝ) ^ 3 * P.L ^ 34) := by
      have := mul_le_mul_of_nonneg_right h1 (sq_nonneg P.h)
      have hmul : 2 * ((d : ℝ) ^ 3 * P.L ^ 34 / P.h ^ 2) * P.h ^ 2 = 2 * ((d : ℝ) ^ 3 * P.L ^ 34) := by
        field_simp [hh.ne']
      linarith
    nlinarith
  have hsq : P.h / (2 * (d : ℝ) * P.L ^ 17) ≤ Real.sqrt ((d : ℝ) / (P.nFrame : ℝ)) := by
    calc P.h / (2 * (d : ℝ) * P.L ^ 17)
        = Real.sqrt ((P.h / (2 * (d : ℝ) * P.L ^ 17)) ^ 2) := (Real.sqrt_sq (by positivity)).symm
      _ = Real.sqrt (P.h ^ 2 / (4 * (d : ℝ) ^ 2 * P.L ^ 34)) := by
          congr 1; rw [div_pow, mul_pow, mul_pow, ← pow_mul]; ring
      _ ≤ Real.sqrt ((d : ℝ) / (P.nFrame : ℝ)) := Real.sqrt_le_sqrt hfrac
  calc P.h / (2 * (d : ℝ) * P.L ^ 23)
      = (P.h / (2 * (d : ℝ) * P.L ^ 17)) * (P.L ^ 6)⁻¹ := by field_simp [hd.ne', hL.ne']
    _ ≤ Real.sqrt ((d : ℝ) / (P.nFrame : ℝ)) * (P.L ^ 6)⁻¹ :=
        mul_le_mul_of_nonneg_right hsq (by positivity)
    _ = Real.sqrt ((d : ℝ) / (P.nFrame : ℝ)) * P.L ^ (-6 : ℤ) := by rw [zpow_neg]; norm_cast

lemma β_le (P : StageParams d) : P.β ≤ P.h / (8 * (d : ℝ) ^ 2 * P.L ^ 31) := by
  unfold β lam
  have hd := P.d_pos
  have hL := P.L_pos
  calc P.α * (1 / ((d : ℝ) * P.L ^ 8)) / 8
      ≤ (P.h / ((d : ℝ) * P.L ^ 23)) * (1 / ((d : ℝ) * P.L ^ 8)) / 8 := by
        exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right P.α_le (by positivity)) (by norm_num)
    _ = P.h / (8 * (d : ℝ) ^ 2 * P.L ^ 31) := by field_simp [hd.ne', hL.ne']

lemma β_mul_n_le (P : StageParams d) : P.β * (P.nFrame : ℝ) ≤ (d : ℝ) * P.L ^ 3 / P.h := by
  have hd := P.d_pos
  have hL := P.L_pos
  have hh := P.h_pos
  calc P.β * (P.nFrame : ℝ)
      ≤ (P.h / (8 * (d : ℝ) ^ 2 * P.L ^ 31)) * (2 * ((d : ℝ) ^ 3 * P.L ^ 34 / P.h ^ 2)) :=
        mul_le_mul P.β_le P.nFrame_le (Nat.cast_nonneg _) (by positivity)
    _ = (1 / 4 : ℝ) * ((d : ℝ) * P.L ^ 3 / P.h) := by field_simp [hd.ne', hL.ne', hh.ne']; ring
    _ ≤ (d : ℝ) * P.L ^ 3 / P.h := by
        have : 0 ≤ (d : ℝ) * P.L ^ 3 / P.h := by positivity
        linarith

lemma β_mul_n_mul_h_le (P : StageParams d) : P.β * (P.nFrame : ℝ) * P.h ≤ (d : ℝ) * P.L ^ 3 := by
  have hh := P.h_pos
  calc P.β * (P.nFrame : ℝ) * P.h
      ≤ ((d : ℝ) * P.L ^ 3 / P.h) * P.h := mul_le_mul_of_nonneg_right P.β_mul_n_le hh.le
    _ = (d : ℝ) * P.L ^ 3 := div_mul_cancel₀ _ hh.ne'

lemma α_mul_n_mul_h_le (P : StageParams d) : P.α * (P.nFrame : ℝ) * P.h ≤ 2 * (d : ℝ) ^ 2 * P.L ^ 11 := by
  have hd := P.d_pos
  have hL := P.L_pos
  have hh := P.h_pos
  calc P.α * (P.nFrame : ℝ) * P.h
      ≤ (P.h / ((d : ℝ) * P.L ^ 23)) * (2 * ((d : ℝ) ^ 3 * P.L ^ 34 / P.h ^ 2)) * P.h := by
        exact mul_le_mul_of_nonneg_right (mul_le_mul P.α_le P.nFrame_le (Nat.cast_nonneg _) (by positivity)) hh.le
    _ = 2 * (d : ℝ) ^ 2 * P.L ^ 11 := by field_simp [hd.ne', hL.ne', hh.ne']

lemma α_mul_n_mul_h_ge (P : StageParams d) : (1 / 2 : ℝ) * (d : ℝ) ^ 2 * P.L ^ 11 ≤ P.α * (P.nFrame : ℝ) * P.h := by
  have hd := P.d_pos
  have hL := P.L_pos
  have hh := P.h_pos
  calc (1 / 2 : ℝ) * (d : ℝ) ^ 2 * P.L ^ 11
      = (P.h / (2 * (d : ℝ) * P.L ^ 23)) * ((d : ℝ) ^ 3 * P.L ^ 34 / P.h ^ 2) * P.h := by
        field_simp [hd.ne', hL.ne', hh.ne']
    _ ≤ P.α * (P.nFrame : ℝ) * P.h :=
        mul_le_mul_of_nonneg_right (mul_le_mul P.α_ge P.nFrame_ge (by positivity) P.α_pos.le) hh.le

lemma α_sq_mul_n (P : StageParams d) : P.α ^ 2 * (P.nFrame : ℝ) = (d : ℝ) / P.L ^ 12 := by
  unfold α
  have hd := P.d_pos
  have hn : (0 : ℝ) < P.nFrame := Nat.cast_pos.mpr P.nFrame_pos
  have hL := P.L_pos
  rw [mul_pow, Real.sq_sqrt (div_nonneg hd.le hn.le), zpow_neg, inv_pow]
  norm_cast
  rw [← pow_mul]
  field_simp [hn.ne', hL.ne']

end StageParams

end GoodFrameAndScales

/-! ### Part 2: Measurable Frame Operators, Virtual Fast-Forward, and `frameRunKernel` -/
section FrameMachine

variable {d : ℕ}

/-- Stopping-region predicate for Section 6.1: `d/2 I ⪯ Q ⪯ H_0 I ∧ ‖μ‖ ≤ 4 D`. -/
def frameActiveProp (P : StageParams d) (Q : Matrix (Fin d) (Fin d) ℝ)
    (μ : EuclideanSpace ℝ (Fin d)) : Prop :=
  Q.IsHermitian ∧
  MatLe (((d : ℝ) / 2) • (1 : Matrix (Fin d) (Fin d) ℝ)) Q ∧
  MatLe Q (P.H0 • (1 : Matrix (Fin d) (Fin d) ℝ)) ∧
  ‖μ‖ ≤ 4 * P.D

/-- Boolean test for `frameActiveProp P Q μ`. -/
noncomputable def frameActive (P : StageParams d) (Q : Matrix (Fin d) (Fin d) ℝ)
    (μ : EuclideanSpace ℝ (Fin d)) : Bool :=
  by classical exact decide (frameActiveProp P Q μ)

lemma frameActive_eq_true_iff (P : StageParams d) (Q : Matrix (Fin d) (Fin d) ℝ)
    (μ : EuclideanSpace ℝ (Fin d)) :
    frameActive P Q μ = true ↔ frameActiveProp P Q μ := by
  classical simp [frameActive]

lemma isClosed_frameActiveProp (P : StageParams d) :
    IsClosed {p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) | frameActiveProp P p.1 p.2} := by
  have heq : {p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) | frameActiveProp P p.1 p.2} =
      ({p | p.1.IsHermitian} ∩
        {p | (p.1 - ((d : ℝ) / 2) • (1 : Matrix (Fin d) (Fin d) ℝ)).PosSemidef}) ∩
      ({p | (P.H0 • (1 : Matrix (Fin d) (Fin d) ℝ) - p.1).PosSemidef} ∩
        {p | ‖p.2‖ ≤ 4 * P.D}) := by
    ext p; simp only [Set.mem_ofPred_eq, Set.mem_inter_iff, frameActiveProp, MatLe]; tauto
  rw [heq]
  have hH_closed : IsClosed {p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) | p.1.IsHermitian} := by
    have h1 : {p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) | p.1.IsHermitian} =
        ⋂ i : Fin d, ⋂ j : Fin d, {p | p.1 i j = p.1 j i} := by
      ext p; simp only [Set.mem_ofPred_eq, Set.mem_iInter]
      constructor
      · intro h i j
        have := congrFun (congrFun h j) i
        simpa [Matrix.conjTranspose_apply, star_trivial] using this
      · intro h; ext i j
        simpa [Matrix.conjTranspose_apply, star_trivial] using (h i j).symm
    rw [h1]
    have hcont : ∀ (i j : Fin d), Continuous (fun p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) => p.1 i j) :=
      fun i j => ((continuous_apply j).comp ((continuous_apply i : Continuous fun M : Matrix (Fin d) (Fin d) ℝ => M i))).comp continuous_fst
    exact isClosed_iInter fun i => isClosed_iInter fun j => isClosed_eq (hcont i j) (hcont j i)
  refine IsClosed.inter (hH_closed.inter ?_) (IsClosed.inter ?_ ?_)
  · exact (isClosed_posSemidef d).preimage (continuous_fst.sub continuous_const)
  · exact (isClosed_posSemidef d).preimage (continuous_const.sub continuous_fst)
  · exact isClosed_le (continuous_norm.comp continuous_snd) continuous_const

lemma measurable_frameActive (P : StageParams d) :
    Measurable (fun p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) => frameActive P p.1 p.2) := by
  have hs : MeasurableSet {p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) | frameActiveProp P p.1 p.2} :=
    (isClosed_frameActiveProp P).measurableSet
  have heq : (fun p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) => frameActive P p.1 p.2) =
      fun p => by classical exact if frameActiveProp P p.1 p.2 then true else false := by
    funext p
    classical
    by_cases hp : frameActiveProp P p.1 p.2
    · simp only [hp, ↓reduceIte]; exact (frameActive_eq_true_iff P p.1 p.2).mpr hp
    · simp only [hp, ↓reduceIte]
      cases hb : frameActive P p.1 p.2
      · rfl
      · exact absurd ((frameActive_eq_true_iff P p.1 p.2).mp hb) hp
  rw [heq]
  classical
  exact Measurable.ite hs measurable_const measurable_const

/-- Exact Gaussian mean of the known radial penalty `P(μ + S⁻¹ W)`. -/
noncomputable def penMean (G : ℝ) (Q : Matrix (Fin d) (Fin d) ℝ)
    (μ : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∫ w, radPenalty G (μ + matApply (matSqrtSafe Q)⁻¹ w) ∂stdGauss d

/-- Exact Gaussian gradient `E[P(μ + S⁻¹ W) W]` of the known radial penalty. -/
noncomputable def penGrad (G : ℝ) (Q : Matrix (Fin d) (Fin d) ℝ)
    (μ : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  ∫ w, radPenalty G (μ + matApply (matSqrtSafe Q)⁻¹ w) • w ∂stdGauss d

/-- Exact Gaussian Hessian `E[P(μ + S⁻¹ W) (W Wᵀ - I)]` of the known radial penalty. -/
noncomputable def penHess (G : ℝ) (Q : Matrix (Fin d) (Fin d) ℝ)
    (μ : EuclideanSpace ℝ (Fin d)) : Matrix (Fin d) (Fin d) ℝ :=
  Matrix.of fun i j =>
    ∫ w, radPenalty G (μ + matApply (matSqrtSafe Q)⁻¹ w) *
      (w i * w j - if i = j then 1 else 0) ∂stdGauss d

lemma penMean_eq_gaussSmooth (G : ℝ) (Q : Matrix (Fin d) (Fin d) ℝ)
    (μ : EuclideanSpace ℝ (Fin d)) :
    penMean G Q μ = gaussSmooth (fun w => radPenalty G (μ + matApply (matSqrtSafe Q)⁻¹ w)) 0 := by
  simp [penMean, gaussSmooth]

lemma penGrad_eq_gaussGrad (G : ℝ) (Q : Matrix (Fin d) (Fin d) ℝ)
    (μ : EuclideanSpace ℝ (Fin d)) :
    penGrad G Q μ = gaussGrad (fun w => radPenalty G (μ + matApply (matSqrtSafe Q)⁻¹ w)) 0 := by
  simp [penGrad, gaussGrad]

lemma penHess_eq_gaussHessMat (G : ℝ) (Q : Matrix (Fin d) (Fin d) ℝ)
    (μ : EuclideanSpace ℝ (Fin d)) :
    penHess G Q μ = gaussHessMat (fun w => radPenalty G (μ + matApply (matSqrtSafe Q)⁻¹ w)) 0 := by
  ext i j
  simp only [penHess, gaussHessMat, Matrix.of_apply, gaussHessBilin, zero_add]
  refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
  simp [EuclideanSpace.inner_single_left, PiLp.single_apply]

lemma penHess_isHermitian (G : ℝ) (Q : Matrix (Fin d) (Fin d) ℝ)
    (μ : EuclideanSpace ℝ (Fin d)) : (penHess G Q μ).IsHermitian := by
  rw [penHess_eq_gaussHessMat]
  exact gaussHessMat_isHermitian _ 0

private lemma measurable_matEntry {α : Type*} [MeasurableSpace α]
    {f : α → Matrix (Fin d) (Fin d) ℝ} (hf : Measurable f) (i j : Fin d) :
    Measurable (fun a => f a i j) :=
  (measurable_pi_apply j).comp ((measurable_pi_apply i).comp hf)

private lemma measurable_matAdd {α : Type*} [MeasurableSpace α]
    {f g : α → Matrix (Fin d) (Fin d) ℝ} (hf : Measurable f) (hg : Measurable g) :
    Measurable (fun a => f a + g a) :=
  measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j =>
    (measurable_matEntry hf i j).add (measurable_matEntry hg i j)

private lemma measurable_matSub {α : Type*} [MeasurableSpace α]
    {f g : α → Matrix (Fin d) (Fin d) ℝ} (hf : Measurable f) (hg : Measurable g) :
    Measurable (fun a => f a - g a) :=
  measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j =>
    (measurable_matEntry hf i j).sub (measurable_matEntry hg i j)

private lemma measurable_matSmul {α : Type*} [MeasurableSpace α]
    {c : α → ℝ} {f : α → Matrix (Fin d) (Fin d) ℝ} (hc : Measurable c) (hf : Measurable f) :
    Measurable (fun a => c a • f a) :=
  measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j =>
    hc.mul (measurable_matEntry hf i j)

private lemma measurable_matMul {α : Type*} [MeasurableSpace α]
    {f g : α → Matrix (Fin d) (Fin d) ℝ} (hf : Measurable f) (hg : Measurable g) :
    Measurable (fun a => f a * g a) :=
  measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j => by
    simp only [Matrix.mul_apply]
    exact Finset.measurable_sum Finset.univ fun k _ =>
      (measurable_matEntry hf i k).mul (measurable_matEntry hg k j)

lemma measurable_penMean (d : ℕ) (G : ℝ) :
    Measurable (fun p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) => penMean G p.1 p.2) := by
  have hA : Measurable (fun p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) => (matSqrtSafe p.1)⁻¹) :=
    (measurable_matInv d).comp ((measurable_matSqrtSafe d).comp measurable_fst)
  have hjoint : Measurable (Function.uncurry fun (p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d))
      (w : EuclideanSpace ℝ (Fin d)) => radPenalty G (p.2 + matApply (matSqrtSafe p.1)⁻¹ w)) :=
    continuous_radPenalty.measurable.comp
      ((measurable_snd.comp measurable_fst).add
        (measurable_matApply_pair.comp ((hA.comp measurable_fst).prodMk measurable_snd)))
  exact (hjoint.stronglyMeasurable.integral_prod_right (ν := stdGauss d)).measurable

lemma measurable_penGrad (d : ℕ) (G : ℝ) :
    Measurable (fun p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) => penGrad G p.1 p.2) := by
  have hA : Measurable (fun p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) => (matSqrtSafe p.1)⁻¹) :=
    (measurable_matInv d).comp ((measurable_matSqrtSafe d).comp measurable_fst)
  have hjoint : Measurable (Function.uncurry fun (p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d))
      (w : EuclideanSpace ℝ (Fin d)) => radPenalty G (p.2 + matApply (matSqrtSafe p.1)⁻¹ w) • w) :=
    (continuous_radPenalty.measurable.comp
      ((measurable_snd.comp measurable_fst).add
        (measurable_matApply_pair.comp ((hA.comp measurable_fst).prodMk measurable_snd)))).smul measurable_snd
  exact (hjoint.stronglyMeasurable.integral_prod_right (ν := stdGauss d)).measurable

lemma measurable_penHess (d : ℕ) (G : ℝ) :
    Measurable (fun p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) => penHess G p.1 p.2) := by
  have hA : Measurable (fun p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) => (matSqrtSafe p.1)⁻¹) :=
    (measurable_matInv d).comp ((measurable_matSqrtSafe d).comp measurable_fst)
  refine measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j => ?_
  have hjoint : Measurable (Function.uncurry fun (p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d))
      (w : EuclideanSpace ℝ (Fin d)) => radPenalty G (p.2 + matApply (matSqrtSafe p.1)⁻¹ w) *
        (w i * w j - if i = j then 1 else 0)) :=
    (continuous_radPenalty.measurable.comp
      ((measurable_snd.comp measurable_fst).add
        (measurable_matApply_pair.comp ((hA.comp measurable_fst).prodMk measurable_snd)))).mul
      (((((EuclideanSpace.proj i).continuous.mul (EuclideanSpace.proj j).continuous).sub continuous_const).measurable).comp
        measurable_snd)
  exact (hjoint.stronglyMeasurable.integral_prod_right (ν := stdGauss d)).measurable

lemma measurable_penMean_comp {α : Type*} [MeasurableSpace α] (G : ℝ)
    {Q : α → Matrix (Fin d) (Fin d) ℝ} {μ : α → EuclideanSpace ℝ (Fin d)}
    (hQ : Measurable Q) (hμ : Measurable μ) :
    Measurable (fun a => penMean G (Q a) (μ a)) := by
  have h1 := (measurable_penMean d G).comp (hQ.prodMk hμ)
  have heq : (fun p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) => penMean G p.1 p.2) ∘
      (fun a => (Q a, μ a)) = fun a => penMean G (Q a) (μ a) := funext fun _ => rfl
  rwa [heq] at h1

lemma measurable_penGrad_comp {α : Type*} [MeasurableSpace α] (G : ℝ)
    {Q : α → Matrix (Fin d) (Fin d) ℝ} {μ : α → EuclideanSpace ℝ (Fin d)}
    (hQ : Measurable Q) (hμ : Measurable μ) :
    Measurable (fun a => penGrad G (Q a) (μ a)) := by
  have h1 := (measurable_penGrad d G).comp (hQ.prodMk hμ)
  have heq : (fun p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) => penGrad G p.1 p.2) ∘
      (fun a => (Q a, μ a)) = fun a => penGrad G (Q a) (μ a) := funext fun _ => rfl
  rwa [heq] at h1

lemma measurable_penHess_comp {α : Type*} [MeasurableSpace α] (G : ℝ)
    {Q : α → Matrix (Fin d) (Fin d) ℝ} {μ : α → EuclideanSpace ℝ (Fin d)}
    (hQ : Measurable Q) (hμ : Measurable μ) :
    Measurable (fun a => penHess G (Q a) (μ a)) := by
  have h1 := (measurable_penHess d G).comp (hQ.prodMk hμ)
  have heq : (fun p : Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) => penHess G p.1 p.2) ∘
      (fun a => (Q a, μ a)) = fun a => penHess G (Q a) (μ a) := funext fun _ => rfl
  rwa [heq] at h1

/-- Per-iteration snapshot `(Q_t, μ_t, isActive_t, isVirtual_t)`. -/
abbrev FrameSnap (d : ℕ) :=
  Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) × Bool × Bool

/-- Output record of the frame run: full frozen trajectory `hist : Fin (n+1) → FrameSnap d` and
`stopped : Bool`. -/
abbrev FrameRecord (d n : ℕ) :=
  (Fin (n + 1) → FrameSnap d) × Bool

/-- Internal state of `frameRunKernel`: `(iter, stopped, hist)`. -/
abbrev FrameState (d n : ℕ) :=
  ℕ × Bool × (Fin (n + 1) → FrameSnap d)

/-- Read current `(Q, μ)` from `FrameState` at `min iter n`. -/
def frameCurrQ {n : ℕ} (s : FrameState d n) : Matrix (Fin d) (Fin d) ℝ :=
  (s.2.2 ⟨min s.1 n, Nat.lt_succ_of_le (Nat.min_le_right _ _)⟩).1

def frameCurrMu {n : ℕ} (s : FrameState d n) : EuclideanSpace ℝ (Fin d) :=
  (s.2.2 ⟨min s.1 n, Nat.lt_succ_of_le (Nat.min_le_right _ _)⟩).2.1

lemma measurable_frameCurrQ {n : ℕ} : Measurable (frameCurrQ (d := d) (n := n)) := by
  refine measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j => ?_
  have heq : (fun s : FrameState d n => frameCurrQ s i j) = fun s =>
      ∑ k : Fin (n + 1), if min s.1 n = k.1 then (s.2.2 k).1 i j else 0 := by
    funext s
    rw [Finset.sum_eq_single ⟨min s.1 n, Nat.lt_succ_of_le (Nat.min_le_right _ _)⟩]
    · simp [frameCurrQ]
    · intro k _ hne; have : min s.1 n ≠ k.1 := fun h => hne (Fin.ext h.symm); simp [this]
    · intro h; exact absurd (Finset.mem_univ _) h
  rw [heq]
  refine Finset.measurable_sum Finset.univ fun k _ => ?_
  have hm : Measurable (fun s : FrameState d n => min s.1 n) :=
    (measurable_from_top : Measurable (fun x : ℕ => min x n)).comp measurable_fst
  exact Measurable.ite (hm (measurableSet_singleton k.1))
    (measurable_matEntry (measurable_fst.comp ((measurable_pi_apply k).comp (measurable_snd.comp measurable_snd))) i j)
    measurable_const

lemma measurable_frameCurrMu {n : ℕ} : Measurable (frameCurrMu (d := d) (n := n)) := by
  have heq : frameCurrMu (d := d) (n := n) = fun s =>
      ∑ k : Fin (n + 1), if min s.1 n = k.1 then (s.2.2 k).2.1 else 0 := by
    funext s
    rw [Finset.sum_eq_single ⟨min s.1 n, Nat.lt_succ_of_le (Nat.min_le_right _ _)⟩]
    · simp [frameCurrMu]
    · intro k _ hne; have : min s.1 n ≠ k.1 := fun h => hne (Fin.ext h.symm); simp [this]
    · intro h; exact absurd (Finset.mem_univ _) h
  rw [heq]
  refine Finset.measurable_sum Finset.univ fun k _ => ?_
  have hm : Measurable (fun s : FrameState d n => min s.1 n) :=
    (measurable_from_top : Measurable (fun x : ℕ => min x n)).comp measurable_fst
  exact Measurable.ite (hm (measurableSet_singleton k.1))
    (measurable_fst.comp (measurable_snd.comp ((measurable_pi_apply k).comp (measurable_snd.comp measurable_snd))))
    measurable_const

/-- Update history at index `k` (marking `(isActive, isVirtual)`) and freeze suffix `j ≥ k + 1`
at `(Q_next, μ_next, false, false)`. -/
def writeStep {n : ℕ} (hist : Fin (n + 1) → FrameSnap d) (k : ℕ)
    (isVirt : Bool) (Q_next : Matrix (Fin d) (Fin d) ℝ) (μ_next : EuclideanSpace ℝ (Fin d)) :
    Fin (n + 1) → FrameSnap d :=
  fun i =>
    if i.1 = k then ((hist i).1, (hist i).2.1, true, isVirt)
    else if k + 1 ≤ i.1 then (Q_next, μ_next, false, false)
    else hist i

lemma measurable_writeStep {n : ℕ} {α : Type*} [MeasurableSpace α]
    {h : α → Fin (n + 1) → FrameSnap d} {k : α → ℕ} {v : α → Bool}
    {Qn : α → Matrix (Fin d) (Fin d) ℝ} {μn : α → EuclideanSpace ℝ (Fin d)}
    (hh : Measurable h) (hk : Measurable k) (hv : Measurable v)
    (hQ : Measurable Qn) (hμ : Measurable μn) :
    Measurable (fun a => writeStep (h a) (k a) (v a) (Qn a) (μn a)) := by
  refine measurable_pi_iff.mpr fun i => ?_
  dsimp [writeStep]
  have hs1 : MeasurableSet {a : α | i.1 = k a} :=
    hk (measurableSet_singleton i.1)
  have hs2 : MeasurableSet {a : α | k a + 1 ≤ i.1} := by
    have hm : Measurable (fun a => decide (k a + 1 ≤ i.1)) :=
      (measurable_from_top : Measurable (fun x : ℕ => decide (x + 1 ≤ i.1))).comp hk
    simpa [Set.preimage] using hm (measurableSet_singleton true)
  have hhi : Measurable (fun a => h a i) := (measurable_pi_apply i).comp hh
  refine Measurable.ite hs1
    ((measurable_fst.comp hhi).prodMk ((measurable_fst.comp (measurable_snd.comp hhi)).prodMk
      (measurable_const.prodMk hv)))
    (Measurable.ite hs2 (hQ.prodMk (hμ.prodMk measurable_const)) hhi)

/-- Core Eq. (44) (`eq:update`) step given `(Q, μ, gHat, MHat)`. -/
noncomputable def frameUpdateQM (P : StageParams d) (Q : Matrix (Fin d) (Fin d) ℝ)
    (μ gHat : EuclideanSpace ℝ (Fin d)) (MHat : Matrix (Fin d) (Fin d) ℝ) :
    Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) :=
  let S := matSqrtSafe Q
  let Q_next := S * (1 + P.β • MHat) * S
  let μ_next := μ - P.α • matApply (Q_next⁻¹ * S) gHat
  (Q_next, μ_next)

lemma measurable_frameUpdateQM (P : StageParams d) {α : Type*} [MeasurableSpace α]
    {Q : α → Matrix (Fin d) (Fin d) ℝ} {μ gHat : α → EuclideanSpace ℝ (Fin d)}
    {MHat : α → Matrix (Fin d) (Fin d) ℝ}
    (hQ : Measurable Q) (hμ : Measurable μ) (hg : Measurable gHat) (hM : Measurable MHat) :
    Measurable (fun a => frameUpdateQM P (Q a) (μ a) (gHat a) (MHat a)) := by
  have hS : Measurable (fun a => matSqrtSafe (Q a)) := (measurable_matSqrtSafe d).comp hQ
  have hQnext : Measurable (fun a => matSqrtSafe (Q a) * (1 + P.β • MHat a) * matSqrtSafe (Q a)) :=
    measurable_matMul (measurable_matMul hS (measurable_matAdd measurable_const (measurable_matSmul measurable_const hM))) hS
  have hμnext : Measurable (fun a => μ a - P.α • matApply
      ((matSqrtSafe (Q a) * (1 + P.β • MHat a) * matSqrtSafe (Q a))⁻¹ * matSqrtSafe (Q a)) (gHat a)) :=
    hμ.sub ((measurable_const : Measurable fun _ : α => P.α).smul (measurable_matApply_pair.comp
      ((measurable_matMul ((measurable_matInv d).comp hQnext) hS).prodMk hg)))
  exact hQnext.prodMk hμnext

/-- Virtual update body (parameterized by opaque `n : ℕ` so measurability proofs never unfold `P.nFrame`). -/
noncomputable def frameVirtUpdateOf (P : StageParams d) (n : ℕ) (s : FrameState d n) :
    FrameState d n :=
  let Q := frameCurrQ s
  let μ := frameCurrMu s
  let p := penMean P.G Q μ
  let qm := frameUpdateQM P Q μ (p⁻¹ • penGrad P.G Q μ) (p⁻¹ • penHess P.G Q μ)
  (s.1 + 1, false, writeStep s.2.2 s.1 true qm.1 qm.2)

noncomputable abbrev frameVirtUpdate (P : StageParams d) :
    FrameState d P.nFrame → FrameState d P.nFrame :=
  frameVirtUpdateOf P P.nFrame

lemma measurable_frameVirtUpdateOf (P : StageParams d) (n : ℕ) :
    Measurable (frameVirtUpdateOf P n) := by
  have hQ : Measurable (frameCurrQ (d := d) (n := n)) := measurable_frameCurrQ
  have hμ : Measurable (frameCurrMu (d := d) (n := n)) := measurable_frameCurrMu
  have hp : Measurable (fun s : FrameState d n => penMean P.G (frameCurrQ s) (frameCurrMu s)) :=
    measurable_penMean_comp P.G hQ hμ
  have hg : Measurable (fun s : FrameState d n =>
      (penMean P.G (frameCurrQ s) (frameCurrMu s))⁻¹ • penGrad P.G (frameCurrQ s) (frameCurrMu s)) :=
    (measurable_inv.comp hp).smul (measurable_penGrad_comp P.G hQ hμ)
  have hM : Measurable (fun s : FrameState d n =>
      (penMean P.G (frameCurrQ s) (frameCurrMu s))⁻¹ • penHess P.G (frameCurrQ s) (frameCurrMu s)) :=
    measurable_matSmul (measurable_inv.comp hp) (measurable_penHess_comp P.G hQ hμ)
  have hqm := measurable_frameUpdateQM P hQ hμ hg hM
  unfold frameVirtUpdateOf
  exact (measurable_fst.add measurable_const).prodMk (measurable_const.prodMk
    (measurable_writeStep (measurable_snd.comp measurable_snd) measurable_fst measurable_const
      (measurable_fst.comp hqm) (measurable_snd.comp hqm)))

/-- Single deterministic virtual-or-stop microstep (0 oracle plays), parameterized by `n : ℕ`. -/
noncomputable def frameStepVirtualOf (P : StageParams d) (n : ℕ) (s : FrameState d n) :
    FrameState d n :=
  if s.2.1 = true ∨ n ≤ s.1 then s
  else if frameActive P (frameCurrQ s) (frameCurrMu s) = false then (s.1, true, s.2.2)
  else if 1 < penMean P.G (frameCurrQ s) (frameCurrMu s) then frameVirtUpdateOf P n s
  else s

noncomputable abbrev frameStepVirtual (P : StageParams d) :
    FrameState d P.nFrame → FrameState d P.nFrame :=
  frameStepVirtualOf P P.nFrame

lemma measurable_frameStepVirtualOf (P : StageParams d) (n : ℕ) :
    Measurable (frameStepVirtualOf P n) := by
  have hdone : MeasurableSet {s : FrameState d n | s.2.1 = true ∨ n ≤ s.1} := by
    have h1 : MeasurableSet {s : FrameState d n | s.2.1 = true} :=
      (measurable_fst.comp measurable_snd) (measurableSet_singleton true)
    have h2 : MeasurableSet {s : FrameState d n | n ≤ s.1} := by
      have hm : Measurable (fun s : FrameState d n => decide (n ≤ s.1)) :=
        (measurable_from_top : Measurable (fun x : ℕ => decide (n ≤ x))).comp measurable_fst
      simpa [Set.preimage] using hm (measurableSet_singleton true)
    exact h1.union h2
  have hQ : Measurable (frameCurrQ (d := d) (n := n)) := measurable_frameCurrQ
  have hμ : Measurable (frameCurrMu (d := d) (n := n)) := measurable_frameCurrMu
  have hact_f : MeasurableSet {s : FrameState d n | frameActive P (frameCurrQ s) (frameCurrMu s) = false} :=
    ((measurable_frameActive P).comp (hQ.prodMk hμ)) (measurableSet_singleton false)
  have hp : Measurable (fun s : FrameState d n => penMean P.G (frameCurrQ s) (frameCurrMu s)) :=
    measurable_penMean_comp P.G hQ hμ
  have hp_gt : MeasurableSet {s : FrameState d n | 1 < penMean P.G (frameCurrQ s) (frameCurrMu s)} :=
    measurableSet_lt measurable_const hp
  have hstop : Measurable (fun s : FrameState d n => (s.1, true, s.2.2)) :=
    measurable_fst.prodMk (measurable_const.prodMk (measurable_snd.comp measurable_snd))
  unfold frameStepVirtualOf
  exact Measurable.ite hdone measurable_id
    (Measurable.ite hact_f hstop (Measurable.ite hp_gt (measurable_frameVirtUpdateOf P n) measurable_id))

lemma measurable_frameStepVirtual (P : StageParams d) :
    Measurable (frameStepVirtual P) :=
  measurable_frameStepVirtualOf P P.nFrame

/-- Fast-forward all consecutive virtual steps (bounded by `n + 1` steps so even a final
stopping check runs). -/
noncomputable def advanceVirtualOf (P : StageParams d) (n : ℕ) (s : FrameState d n) :
    FrameState d n :=
  (frameStepVirtualOf P n)^[n + 1] s

noncomputable abbrev advanceVirtual (P : StageParams d) :
    FrameState d P.nFrame → FrameState d P.nFrame :=
  advanceVirtualOf P P.nFrame

lemma measurable_advanceVirtualOf (P : StageParams d) (n : ℕ) :
    Measurable (advanceVirtualOf P n) := by
  unfold advanceVirtualOf
  exact Measurable.iterate (measurable_frameStepVirtualOf P n) (n + 1)

lemma measurable_advanceVirtual (P : StageParams d) :
    Measurable (advanceVirtual P) :=
  measurable_advanceVirtualOf P P.nFrame

/-- Halt predicate for `frameRunKernel`: stopped OR reached iteration `n`. -/
def frameIsDoneOf (n : ℕ) (s : FrameState d n) : Bool :=
  s.2.1 || decide (n ≤ s.1)

noncomputable abbrev frameIsDone (P : StageParams d) : FrameState d P.nFrame → Bool :=
  frameIsDoneOf P.nFrame

lemma frameIsDone_eq_true_iff (P : StageParams d) (s : FrameState d P.nFrame) :
    frameIsDone P s = true ↔ s.2.1 = true ∨ P.nFrame ≤ s.1 := by
  simp [frameIsDone, frameIsDoneOf]

lemma frameIsDone_eq_false_iff (P : StageParams d) (s : FrameState d P.nFrame) :
    frameIsDone P s = false ↔ s.2.1 = false ∧ s.1 < P.nFrame := by
  simp [frameIsDone, frameIsDoneOf]

lemma measurable_frameIsDoneOf (n : ℕ) :
    Measurable (frameIsDoneOf (d := d) n) := by
  have h1 : Measurable (fun s : FrameState d n => s.2.1) := measurable_fst.comp measurable_snd
  have h2 : Measurable (fun s : FrameState d n => decide (n ≤ s.1)) :=
    (measurable_from_top : Measurable (fun x : ℕ => decide (n ≤ x))).comp measurable_fst
  have heq : frameIsDoneOf (d := d) n = fun s => if s.2.1 = true then true else decide (n ≤ s.1) := by
    funext s; cases h : s.2.1 <;> simp [frameIsDoneOf, h]
  rw [heq]
  exact Measurable.ite (h1 (measurableSet_singleton true)) measurable_const h2

lemma measurable_frameIsDone (P : StageParams d) :
    Measurable (frameIsDone P) :=
  measurable_frameIsDoneOf P.nFrame

/-- Real-step clipped gradient estimate `ĝ` (Section 6.1). -/
noncomputable def frameRealGHat (P : StageParams d) (Q : Matrix (Fin d) (Fin d) ℝ)
    (μ W : EuclideanSpace ℝ (Fin d)) (bit : Bool) : EuclideanSpace ℝ (Fin d) :=
  let X := μ + matApply (matSqrtSafe Q)⁻¹ W
  let clip : ℝ := if ‖W‖ ≤ 2 * Real.sqrt d * P.L then 1 else 0
  let Z : ℝ := if bit then 1 else 0
  penGrad P.G Q μ + (clip * radScale P.G X * Z) • W

/-- Real-step clipped Hessian estimate `M̂` (Section 6.1). -/
noncomputable def frameRealMHat (P : StageParams d) (Q : Matrix (Fin d) (Fin d) ℝ)
    (μ W : EuclideanSpace ℝ (Fin d)) (bit : Bool) : Matrix (Fin d) (Fin d) ℝ :=
  let X := μ + matApply (matSqrtSafe Q)⁻¹ W
  let clip : ℝ := if ‖W‖ ≤ 2 * Real.sqrt d * P.L then 1 else 0
  let Z : ℝ := if bit then 1 else 0
  penHess P.G Q μ + (clip * radScale P.G X * Z) • (rankOneMat W W - 1)

lemma frameRealMHat_isHermitian (P : StageParams d) (Q : Matrix (Fin d) (Fin d) ℝ)
    (μ W : EuclideanSpace ℝ (Fin d)) (bit : Bool) :
    (frameRealMHat P Q μ W bit).IsHermitian := by
  unfold frameRealMHat
  refine (penHess_isHermitian P.G Q μ).add ?_
  ext i j
  simp only [Matrix.conjTranspose_apply, star_trivial, Matrix.smul_apply, Matrix.sub_apply,
    rankOneMat, Matrix.of_apply, Matrix.one_apply, smul_eq_mul, eq_comm]
  ring

/-- Single real step body (parameterized by opaque `n : ℕ` for clean measurability). -/
noncomputable def frameRealUpdateOf (P : StageParams d) (n : ℕ) (s : FrameState d n)
    (c : StepCoin d) (bit : Bool) : FrameState d n :=
  let Q := frameCurrQ s
  let μ := frameCurrMu s
  let W := c.1 0
  let gHat := frameRealGHat P Q μ W bit
  let MHat := frameRealMHat P Q μ W bit
  let qm := frameUpdateQM P Q μ gHat MHat
  (s.1 + 1, false, writeStep s.2.2 s.1 false qm.1 qm.2)

noncomputable abbrev frameRealUpdate (P : StageParams d) :
    FrameState d P.nFrame → StepCoin d → Bool → FrameState d P.nFrame :=
  frameRealUpdateOf P P.nFrame

/-- Single real step + subsequent virtual fast-forward, parameterized by `n : ℕ`. -/
noncomputable def frameRealNextOf (P : StageParams d) (n : ℕ) (s : FrameState d n)
    (c : StepCoin d) (bit : Bool) : FrameState d n :=
  if frameIsDoneOf n s = true then s
  else advanceVirtualOf P n (frameRealUpdateOf P n s c bit)

noncomputable abbrev frameRealNext (P : StageParams d) :
    FrameState d P.nFrame → StepCoin d → Bool → FrameState d P.nFrame :=
  frameRealNextOf P P.nFrame

lemma frameStepVirtual_of_done (P : StageParams d) {s : FrameState d P.nFrame}
    (hs : frameIsDone P s = true) : frameStepVirtual P s = s := by
  unfold frameStepVirtual frameStepVirtualOf
  have h := (frameIsDone_eq_true_iff P s).mp hs
  simp only [h, ↓reduceIte]

lemma frameStepVirtual_iter_le (P : StageParams d) (s : FrameState d P.nFrame) :
    s.1 ≤ (frameStepVirtual P s).1 := by
  unfold frameStepVirtual frameStepVirtualOf frameVirtUpdateOf
  dsimp only
  split_ifs <;> simp

lemma frameStepVirtual_fixed_or_progress (P : StageParams d) (s : FrameState d P.nFrame) :
    frameStepVirtual P s = s ∨
    (s.1 + 1 = (frameStepVirtual P s).1 ∧ (frameStepVirtual P s).2.1 = false) ∨
    (frameStepVirtual P s).2.1 = true := by
  unfold frameStepVirtual frameStepVirtualOf frameVirtUpdateOf
  dsimp only
  split_ifs
  · exact Or.inl rfl
  · exact Or.inr (Or.inr rfl)
  · exact Or.inr (Or.inl ⟨rfl, rfl⟩)
  · exact Or.inl rfl

lemma frameStepVirtual_fixed_of_fixed (P : StageParams d) {s : FrameState d P.nFrame}
    (hf : frameStepVirtual P s = s) : ∀ k : ℕ, (frameStepVirtual P)^[k] s = s
  | 0 => rfl
  | k + 1 => by rw [Function.iterate_succ_apply, hf, frameStepVirtual_fixed_of_fixed P hf k]

/-- Key fixed-point property of `advanceVirtual`: after `n + 1` microsteps, either `frameIsDone`
holds, OR `frameActive = true ∧ penMean ≤ 1` (ready for a real play)! -/
lemma advanceVirtual_ready (P : StageParams d) (s : FrameState d P.nFrame) :
    frameStepVirtual P (advanceVirtual P s) = advanceVirtual P s ∧
    s.1 ≤ (advanceVirtual P s).1 ∧
    (frameIsDone P (advanceVirtual P s) = false →
      frameActiveProp P (frameCurrQ (advanceVirtual P s)) (frameCurrMu (advanceVirtual P s)) ∧
      penMean P.G (frameCurrQ (advanceVirtual P s)) (frameCurrMu (advanceVirtual P s)) ≤ 1) := by
  have hmono : ∀ k : ℕ, s.1 ≤ ((frameStepVirtual P)^[k] s).1 := by
    intro k; induction k with
    | zero => exact le_rfl
    | succ k ih =>
        rw [Function.iterate_succ_apply']
        exact le_trans ih (frameStepVirtual_iter_le P _)
  have hfix : frameStepVirtual P (advanceVirtual P s) = advanceVirtual P s := by
    -- If it never hit a fixed point in `n + 1` steps, either it stopped or `iter` increased `n + 1` times!
    by_contra hne
    have hnot_fix : ∀ k ≤ P.nFrame + 1, frameStepVirtual P ((frameStepVirtual P)^[k] s) ≠ (frameStepVirtual P)^[k] s := by
      intro k hk heq
      have h1 : (frameStepVirtual P)^[P.nFrame + 1] s = (frameStepVirtual P)^[k] s := by
        obtain ⟨r, hr⟩ := Nat.exists_eq_add_of_le hk
        rw [hr, add_comm, Function.iterate_add_apply, frameStepVirtual_fixed_of_fixed P heq r]
      unfold advanceVirtual advanceVirtualOf at hne
      change ¬frameStepVirtual P ((frameStepVirtual P)^[P.nFrame + 1] s) = (frameStepVirtual P)^[P.nFrame + 1] s at hne
      rw [h1] at hne
      exact hne heq
    have hinc : ∀ k ≤ P.nFrame + 1, s.1 + k ≤ ((frameStepVirtual P)^[k] s).1 ∧
        ((frameStepVirtual P)^[k] s).2.1 = false := by
      intro k hk
      induction k with
      | zero =>
          refine ⟨by simp, ?_⟩
          cases hb : s.2.1
          · simp [hb]
          · exfalso
            have hd0 : frameIsDone P s = true := by rw [frameIsDone_eq_true_iff]; exact Or.inl hb
            exact hnot_fix 0 (Nat.zero_le _) (frameStepVirtual_of_done P hd0)
      | succ k ih =>
          obtain ⟨hge, hns⟩ := ih (Nat.le_of_succ_le hk)
          have hstep := frameStepVirtual_fixed_or_progress P ((frameStepVirtual P)^[k] s)
          rcases hstep with hf | ⟨hi, hns'⟩ | hst
          · exact absurd hf (hnot_fix k (Nat.le_of_succ_le hk))
          · rw [Function.iterate_succ_apply']; exact ⟨by omega, hns'⟩
          · exfalso
            have hst' : ((frameStepVirtual P)^[k + 1] s).2.1 = true := by
              rw [Function.iterate_succ_apply']; exact hst
            have hdone_k1 : frameIsDone P ((frameStepVirtual P)^[k + 1] s) = true := by
              rw [frameIsDone_eq_true_iff]; exact Or.inl hst'
            exact hnot_fix (k + 1) hk (frameStepVirtual_of_done P hdone_k1)
    have hge := (hinc (P.nFrame + 1) le_rfl).1
    have hdone : frameIsDone P (advanceVirtual P s) = true := by
      rw [frameIsDone_eq_true_iff]; right
      change P.nFrame ≤ ((frameStepVirtual P)^[P.nFrame + 1] s).1; omega
    exact hne (frameStepVirtual_of_done P hdone)
  refine ⟨hfix, hmono (P.nFrame + 1), fun hnd => ?_⟩
  have ⟨hns, hlt⟩ := (frameIsDone_eq_false_iff P _).mp hnd
  have hnot_done : ¬((advanceVirtual P s).2.1 = true ∨ P.nFrame ≤ (advanceVirtual P s).1) := by
    simp [hns]; omega
  unfold frameStepVirtual frameStepVirtualOf at hfix
  simp only [hnot_done, ↓reduceIte] at hfix
  by_cases hact : frameActive P (frameCurrQ (advanceVirtual P s)) (frameCurrMu (advanceVirtual P s)) = false
  · simp only [hact, ↓reduceIte] at hfix
    have := congrArg (fun x : FrameState d P.nFrame => x.2.1) hfix
    dsimp only at this; rw [hns] at this; exact absurd this (by decide)
  · have hact_t : frameActive P (frameCurrQ (advanceVirtual P s)) (frameCurrMu (advanceVirtual P s)) = true := by
      cases h : frameActive P (frameCurrQ (advanceVirtual P s)) (frameCurrMu (advanceVirtual P s))
      · exact absurd h hact
      · rfl
    refine ⟨(frameActive_eq_true_iff P _ _).mp hact_t, ?_⟩
    by_contra hgt
    push Not at hgt
    simp only [hact_t, Bool.true_eq_false, hgt, ↓reduceIte] at hfix
    have hfst := congrArg Prod.fst hfix
    dsimp only [frameVirtUpdateOf] at hfst
    omega

/-- Initial state of `frameRunKernel`: start at `(d • 1, 0)` and fast-forward any initial virtual steps. -/
noncomputable def frameInitState (P : StageParams d) : FrameState d P.nFrame :=
  advanceVirtual P (0, false, fun _ => ((d : ℝ) • 1, 0, false, false))

lemma measurable_frameRealUpdateOf (P : StageParams d) (n : ℕ) :
    Measurable (fun p : FrameState d n × StepCoin d × Bool => frameRealUpdateOf P n p.1 p.2.1 p.2.2) := by
  have hQ : Measurable (fun p : FrameState d n × StepCoin d × Bool => frameCurrQ p.1) :=
    measurable_frameCurrQ.comp measurable_fst
  have hμ : Measurable (fun p : FrameState d n × StepCoin d × Bool => frameCurrMu p.1) :=
    measurable_frameCurrMu.comp measurable_fst
  have hW : Measurable (fun p : FrameState d n × StepCoin d × Bool => p.2.1.1 0) :=
    (measurable_pi_apply 0).comp (measurable_fst.comp (measurable_fst.comp measurable_snd))
  have hbit : Measurable (fun p : FrameState d n × StepCoin d × Bool => p.2.2) :=
    measurable_snd.comp measurable_snd
  have hX : Measurable (fun p : FrameState d n × StepCoin d × Bool =>
      frameCurrMu p.1 + matApply (matSqrtSafe (frameCurrQ p.1))⁻¹ (p.2.1.1 0)) :=
    hμ.add (measurable_matApply_pair.comp
      (((measurable_matInv d).comp ((measurable_matSqrtSafe d).comp hQ)).prodMk hW))
  have hclip : Measurable (fun p : FrameState d n × StepCoin d × Bool =>
      if ‖p.2.1.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) :=
    Measurable.ite (measurableSet_le (continuous_norm.measurable.comp hW) measurable_const)
      measurable_const measurable_const
  have hZ : Measurable (fun p : FrameState d n × StepCoin d × Bool =>
      if p.2.2 = true then (1 : ℝ) else 0) :=
    Measurable.ite (hbit (measurableSet_singleton true)) measurable_const measurable_const
  have hsc : Measurable (fun p : FrameState d n × StepCoin d × Bool =>
      (if ‖p.2.1.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
        radScale P.G (frameCurrMu p.1 + matApply (matSqrtSafe (frameCurrQ p.1))⁻¹ (p.2.1.1 0)) *
        (if p.2.2 = true then (1 : ℝ) else 0)) :=
    (hclip.mul (continuous_radScale.measurable.comp hX)).mul hZ
  have hgHat : Measurable (fun p : FrameState d n × StepCoin d × Bool =>
      frameRealGHat P (frameCurrQ p.1) (frameCurrMu p.1) (p.2.1.1 0) p.2.2) :=
    (measurable_penGrad_comp P.G hQ hμ).add (hsc.smul hW)
  have hrank1 : Measurable (fun p : FrameState d n × StepCoin d × Bool =>
      rankOneMat (p.2.1.1 0) (p.2.1.1 0)) := by
    refine measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j => ?_
    exact ((EuclideanSpace.proj i).continuous.measurable.comp hW).mul
      ((EuclideanSpace.proj j).continuous.measurable.comp hW)
  have hMHat : Measurable (fun p : FrameState d n × StepCoin d × Bool =>
      frameRealMHat P (frameCurrQ p.1) (frameCurrMu p.1) (p.2.1.1 0) p.2.2) :=
    measurable_matAdd (measurable_penHess_comp P.G hQ hμ)
      (measurable_matSmul hsc (measurable_matSub hrank1 measurable_const))
  have hqm := measurable_frameUpdateQM P hQ hμ hgHat hMHat
  unfold frameRealUpdateOf
  exact ((measurable_fst.comp measurable_fst).add measurable_const).prodMk
    (measurable_const.prodMk
      (measurable_writeStep (measurable_snd.comp (measurable_snd.comp measurable_fst))
        (measurable_fst.comp measurable_fst) measurable_const
        (measurable_fst.comp hqm) (measurable_snd.comp hqm)))

lemma measurable_frameRealNextOf (P : StageParams d) (n : ℕ) :
    Measurable (fun p : FrameState d n × StepCoin d × Bool => frameRealNextOf P n p.1 p.2.1 p.2.2) := by
  have hdone : MeasurableSet {p : FrameState d n × StepCoin d × Bool | frameIsDoneOf n p.1 = true} :=
    ((measurable_frameIsDoneOf n).comp measurable_fst) (measurableSet_singleton true)
  unfold frameRealNextOf
  exact Measurable.ite hdone measurable_fst
    ((measurable_advanceVirtualOf P n).comp (measurable_frameRealUpdateOf P n))

/-- Underlying state machine of `frameRunKernel`. -/
noncomputable def frameRunSM (P : StageParams d) : StateMachine d (FrameState d P.nFrame) where
  act := fun s c =>
    if frameIsDone P s = true then 0
    else radProj P.G (frameCurrMu s + matApply (matSqrtSafe (frameCurrQ s))⁻¹ (c.1 0))
  act_mem := fun s c => by
    split_ifs
    · exact zero_mem_unitBall
    · exact radProj_mem_unitBall P.hG0 P.hG1 _
  act_meas := by
    have hdone : MeasurableSet {p : FrameState d P.nFrame × StepCoin d | frameIsDone P p.1 = true} :=
      ((measurable_frameIsDone P).comp measurable_fst) (measurableSet_singleton true)
    have hW : Measurable (fun p : FrameState d P.nFrame × StepCoin d => p.2.1 0) :=
      (measurable_pi_apply 0).comp (measurable_fst.comp measurable_snd)
    have hA : Measurable (fun p : FrameState d P.nFrame × StepCoin d => (matSqrtSafe (frameCurrQ p.1))⁻¹) :=
      (measurable_matInv d).comp ((measurable_matSqrtSafe d).comp (measurable_frameCurrQ.comp measurable_fst))
    exact Measurable.ite hdone measurable_const
      (continuous_radProj.measurable.comp
        ((measurable_frameCurrMu.comp measurable_fst).add
          (measurable_matApply_pair.comp (hA.prodMk hW))))
  next := frameRealNext P
  next_meas := measurable_frameRealNextOf P P.nFrame

/-- **Section 6.1 Frame Run Kernel** (`HaltingKernel d P.nFrame Unit (FrameRecord d P.nFrame)`). -/
noncomputable def frameRunKernel (P : StageParams d) :
    HaltingKernel d P.nFrame Unit (FrameRecord d P.nFrame) where
  State := FrameState d P.nFrame
  measState := inferInstance
  sm := frameRunSM P
  init _ := frameInitState P
  init_meas := measurable_const
  isDone := frameIsDone P
  isDone_meas := measurable_frameIsDone P
  isDone_absorbing s c b hs := by simp [frameRunSM, frameRealNext, frameRealNextOf, hs]
  done_at_N _ τ := by
    suffices h : ∀ (k : ℕ) (τ' : Transcript d k),
        frameIsDone P ((frameRunSM P).runState (frameInitState P) τ') = true ∨
        k ≤ ((frameRunSM P).runState (frameInitState P) τ').1 by
      rcases h P.nFrame τ with hd | hge
      · exact hd
      · rw [frameIsDone_eq_true_iff]; exact Or.inr hge
    intro k; induction k with
    | zero => intro _; exact Or.inr (Nat.zero_le _)
    | succ m ih =>
        intro τm
        change frameIsDone P (frameRealNext P ((frameRunSM P).runState (frameInitState P) (takeTranscript m (Nat.le_succ m) τm))
            (τm ⟨m, Nat.lt_succ_self m⟩).1 (τm ⟨m, Nat.lt_succ_self m⟩).2) = true ∨
          m + 1 ≤ (frameRealNext P ((frameRunSM P).runState (frameInitState P) (takeTranscript m (Nat.le_succ m) τm))
            (τm ⟨m, Nat.lt_succ_self m⟩).1 (τm ⟨m, Nat.lt_succ_self m⟩).2).1
        set prev := (frameRunSM P).runState (frameInitState P) (takeTranscript m (Nat.le_succ m) τm)
        rcases ih (takeTranscript m (Nat.le_succ m) τm) with hd | hge
        · left; change frameIsDone P prev = true at hd; simp [frameRealNext, frameRealNextOf, hd]
        · change m ≤ prev.1 at hge
          by_cases hd' : frameIsDone P prev = true
          · left; simp [frameRealNext, frameRealNextOf, hd']
          · right
            unfold frameRealNext frameRealNextOf
            change m + 1 ≤ (if frameIsDone P prev = true then prev
              else advanceVirtual P (frameRealUpdate P prev (τm ⟨m, Nat.lt_succ_self m⟩).1 (τm ⟨m, Nat.lt_succ_self m⟩).2)).1
            split_ifs
            have hle : prev.1 + 1 ≤ (advanceVirtual P (frameRealUpdate P prev (τm ⟨m, Nat.lt_succ_self m⟩).1 (τm ⟨m, Nat.lt_succ_self m⟩).2)).1 :=
              (advanceVirtual_ready P (frameRealUpdate P prev (τm ⟨m, Nat.lt_succ_self m⟩).1 (τm ⟨m, Nat.lt_succ_self m⟩).2)).2.1
            omega
  out s := (s.2.2, s.2.1)
  out_meas := (measurable_snd.comp measurable_snd).prodMk (measurable_fst.comp measurable_snd)

/-! #### Structural Trajectory Invariants of `frameRunKernel` -/

/-- Well-formedness invariant of `FrameState` along any execution of `frameRunKernel`. -/
def FrameStateInv (P : StageParams d) (s : FrameState d P.nFrame) : Prop :=
  s.1 ≤ P.nFrame ∧
  (s.2.2 ⟨0, Nat.succ_pos _⟩).1 = (d : ℝ) • 1 ∧
  (s.2.2 ⟨0, Nat.succ_pos _⟩).2.1 = 0 ∧
  -- Frozen suffix at `i ≥ s.1`:
  (∀ i : Fin (P.nFrame + 1), s.1 ≤ i.1 →
    (s.2.2 i).1 = frameCurrQ s ∧ (s.2.2 i).2.1 = frameCurrMu s ∧ (s.2.2 i).2.2.1 = false) ∧
  -- Completed prefix `t < s.1`: every step was active and updated `(Q, μ)` properly!
  (∀ t : Fin P.nFrame, t.1 < s.1 →
    (s.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).2.2.1 = true ∧
    frameActiveProp P (s.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).1 (s.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).2.1 ∧
    ((s.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).2.2.2 = true →
      1 < penMean P.G (s.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).1 (s.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).2.1 ∧
      let Q := (s.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).1
      let μ := (s.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).2.1
      let p := penMean P.G Q μ
      let qm := frameUpdateQM P Q μ (p⁻¹ • penGrad P.G Q μ) (p⁻¹ • penHess P.G Q μ)
      (s.2.2 ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩).1 = qm.1 ∧
      (s.2.2 ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩).2.1 = qm.2) ∧
    ((s.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).2.2.2 = false →
      penMean P.G (s.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).1 (s.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).2.1 ≤ 1)) ∧
  -- If `stopped = true`, then `s.1 < n` and `frameActive` failed at `(currQ s, currMu s)`!
  (s.2.1 = true → s.1 < P.nFrame ∧ ¬frameActiveProp P (frameCurrQ s) (frameCurrMu s))

lemma frameStepVirtual_preserves_inv (P : StageParams d) {s : FrameState d P.nFrame}
    (h : FrameStateInv P s) :
    FrameStateInv P (frameStepVirtual P s) ∧
    (∀ i : Fin (P.nFrame + 1), i.1 < s.1 → (frameStepVirtual P s).2.2 i = s.2.2 i) ∧
    (∀ t : Fin P.nFrame, s.1 ≤ t.1 → t.1 < (frameStepVirtual P s).1 →
      ((frameStepVirtual P s).2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).2.2.2 = true) := by
  rcases h with ⟨hle, hQ0, hμ0, hsuf, hpre, hstop⟩
  unfold frameStepVirtual frameStepVirtualOf
  split_ifs with hdone hact hgt
  · refine ⟨⟨hle, hQ0, hμ0, hsuf, hpre, hstop⟩, fun _ _ => rfl, fun t ht1 ht2 => by omega⟩
  · have hns : s.2.1 = false := by
      cases hb : s.2.1; rfl; exact absurd (Or.inl hb) hdone
    have hlt : s.1 < P.nFrame := by omega
    have hnot_act : ¬frameActiveProp P (frameCurrQ s) (frameCurrMu s) := fun hp =>
      (by decide : true ≠ false) (((frameActive_eq_true_iff P _ _).mpr hp).symm.trans hact)
    refine ⟨⟨hle, hQ0, hμ0, hsuf, hpre, fun _ => ⟨hlt, hnot_act⟩⟩, fun _ _ => rfl, fun t ht1 ht2 => by omega⟩
  · unfold frameVirtUpdateOf
    dsimp only
    have hns : s.2.1 = false := by
      cases hb : s.2.1; rfl; exact absurd (Or.inl hb) hdone
    have hlt : s.1 < P.nFrame := by omega
    have hact_t : frameActiveProp P (frameCurrQ s) (frameCurrMu s) := by
      rw [← frameActive_eq_true_iff]
      cases hb : frameActive P (frameCurrQ s) (frameCurrMu s)
      · exact absurd hb hact
      · rfl
    set Q := frameCurrQ s
    set μ := frameCurrMu s
    set p := penMean P.G Q μ
    set qm := frameUpdateQM P Q μ (p⁻¹ • penGrad P.G Q μ) (p⁻¹ • penHess P.G Q μ)
    set hist' := writeStep s.2.2 s.1 true qm.1 qm.2
    have hs1_eq : (s.2.2 ⟨s.1, Nat.lt_succ_of_lt hlt⟩).1 = Q ∧
        (s.2.2 ⟨s.1, Nat.lt_succ_of_lt hlt⟩).2.1 = μ := by
      have := hsuf ⟨s.1, Nat.lt_succ_of_lt hlt⟩ le_rfl
      exact ⟨this.1, this.2.1⟩
    have hcurr' : frameCurrQ (s.1 + 1, false, hist') = qm.1 ∧
        frameCurrMu (s.1 + 1, false, hist') = qm.2 := by
      dsimp [frameCurrQ, frameCurrMu, hist', writeStep]
      have hm : min (s.1 + 1) P.nFrame = s.1 + 1 := Nat.min_eq_left hlt
      simp [hm]
    refine ⟨⟨hlt, ?_, ?_, ?_, ?_, fun hf => absurd hf Bool.false_ne_true⟩, ?_, ?_⟩
    · dsimp [hist', writeStep]; by_cases h0 : (0 : ℕ) = s.1 <;> [simp [h0]; simp [h0]] <;> exact hQ0
    · dsimp [hist', writeStep]; by_cases h0 : (0 : ℕ) = s.1 <;> [simp [h0]; simp [h0]] <;> exact hμ0
    · intro i hi
      rw [hcurr'.1, hcurr'.2]
      dsimp [hist', writeStep]
      have hne : i.1 ≠ s.1 := by omega
      simp [hne, hi]
    · intro t ht
      dsimp only at ht ⊢
      by_cases hts : t.1 < s.1
      · have hne1 : t.1 ≠ s.1 := by omega
        have hnot1 : ¬(s.1 + 1 ≤ t.1) := by omega
        have heq_t : hist' ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = s.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩ := by
          dsimp [hist', writeStep]; simp [hne1, hnot1]
        have heq_t1 : (hist' ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩).1 = (s.2.2 ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩).1 ∧
            (hist' ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩).2.1 = (s.2.2 ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩).2.1 := by
          dsimp [hist', writeStep]
          by_cases he : t.1 + 1 = s.1
          · simp [he]
          · have hnot2 : ¬(s.1 + 1 ≤ t.1 + 1) := by omega
            simp [he, hnot2]
        have hpt := hpre t hts
        rw [heq_t, heq_t1.1, heq_t1.2]
        exact hpt
      · have hteq : t.1 = s.1 := by omega
        have hvt : hist' ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = (Q, μ, true, true) := by
          dsimp [hist', writeStep]; simp [hteq, hs1_eq.1, hs1_eq.2]
        have hv1 : hist' ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩ = (qm.1, qm.2, false, false) := by
          dsimp [hist', writeStep]
          have hne : t.1 + 1 ≠ s.1 := by omega
          have hge : s.1 + 1 ≤ t.1 + 1 := by omega
          simp [hne, hge]
        rw [hvt, hv1]
        exact ⟨rfl, hact_t, fun _ => ⟨hgt, rfl, rfl⟩, fun hf => by simp at hf⟩
    · intro i hi
      dsimp [hist', writeStep]
      have h1 : i.1 ≠ s.1 := by omega
      have h2 : ¬(s.1 + 1 ≤ i.1) := by omega
      simp [h1, h2]
    · intro t ht1 ht2
      have hteq : t.1 = s.1 := by omega
      dsimp [hist', writeStep]; simp [hteq]
  · refine ⟨⟨hle, hQ0, hμ0, hsuf, hpre, hstop⟩, fun _ _ => rfl, fun t ht1 ht2 => by omega⟩

lemma advanceVirtual_preserves_inv (P : StageParams d) {s : FrameState d P.nFrame}
    (h : FrameStateInv P s) :
    FrameStateInv P (advanceVirtual P s) ∧
    (∀ i : Fin (P.nFrame + 1), i.1 < s.1 → (advanceVirtual P s).2.2 i = s.2.2 i) ∧
    (∀ t : Fin P.nFrame, s.1 ≤ t.1 → t.1 < (advanceVirtual P s).1 →
      ((advanceVirtual P s).2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).2.2.2 = true) := by
  unfold advanceVirtual
  suffices ∀ k : ℕ,
      FrameStateInv P ((frameStepVirtual P)^[k] s) ∧
      (∀ i : Fin (P.nFrame + 1), i.1 < s.1 → ((frameStepVirtual P)^[k] s).2.2 i = s.2.2 i) ∧
      (∀ t : Fin P.nFrame, s.1 ≤ t.1 → t.1 < ((frameStepVirtual P)^[k] s).1 →
        (((frameStepVirtual P)^[k] s).2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).2.2.2 = true) from this (P.nFrame + 1)
  intro k; induction k with
  | zero => exact ⟨h, fun _ _ => rfl, fun t ht1 ht2 => by simp at ht2; omega⟩
  | succ k ih =>
      rcases ih with ⟨hinv, hkeep, hvirt⟩
      rw [Function.iterate_succ_apply']
      obtain ⟨hinv', hkeep', hvirt'⟩ := frameStepVirtual_preserves_inv P hinv
      have hle_k : s.1 ≤ ((frameStepVirtual P)^[k] s).1 := by
        clear hinv hkeep hvirt hinv' hkeep' hvirt'
        induction k with
        | zero => exact le_rfl
        | succ m ihm => rw [Function.iterate_succ_apply']; exact le_trans ihm (frameStepVirtual_iter_le P _)
      refine ⟨hinv', fun i hi => (hkeep' i (lt_of_lt_of_le hi hle_k)).trans (hkeep i hi), fun t ht1 ht2 => ?_⟩
      by_cases htk : t.1 < ((frameStepVirtual P)^[k] s).1
      · rw [hkeep' ⟨t.1, Nat.lt_succ_of_lt t.2⟩ htk]
        exact hvirt t ht1 htk
      · exact hvirt' t (by omega) ht2

/-- **Master Trajectory Specification for `frameRunKernel`**:
connects the recorded output trajectory `rec = (frameRunKernel P).output () τ` with the exact
real oracle plays `m : Fin P.nFrame` and virtual steps along `τ`. -/
theorem frameRunKernel_trajectory_spec (P : StageParams d) (τ : Transcript d P.nFrame) :
    let K := frameRunKernel P
    let sFinal := K.sm.runState (K.init ()) τ
    FrameStateInv P sFinal ∧
    (frameIsDone P sFinal = true) ∧
    (∀ m : Fin P.nFrame,
      let sm := K.stateAt () m.1 m.2.le τ
      FrameStateInv P sm ∧
      (∀ hnd : frameIsDone P sm = false,
        frameActiveProp P (frameCurrQ sm) (frameCurrMu sm) ∧
        penMean P.G (frameCurrQ sm) (frameCurrMu sm) ≤ 1 ∧
        (sFinal.2.2 ⟨sm.1, Nat.lt_succ_of_lt ((frameIsDone_eq_false_iff P sm).mp hnd).2⟩).1 = frameCurrQ sm ∧
        (sFinal.2.2 ⟨sm.1, Nat.lt_succ_of_lt ((frameIsDone_eq_false_iff P sm).mp hnd).2⟩).2.1 = frameCurrMu sm ∧
        (sFinal.2.2 ⟨sm.1, Nat.lt_succ_of_lt ((frameIsDone_eq_false_iff P sm).mp hnd).2⟩).2.2 = (true, false) ∧
        let qm := frameUpdateQM P (frameCurrQ sm) (frameCurrMu sm)
          (frameRealGHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)
          (frameRealMHat P (frameCurrQ sm) (frameCurrMu sm) ((τ m).1.1 0) (τ m).2)
        (sFinal.2.2 ⟨sm.1 + 1, Nat.succ_lt_succ ((frameIsDone_eq_false_iff P sm).mp hnd).2⟩).1 = qm.1 ∧
        (sFinal.2.2 ⟨sm.1 + 1, Nat.succ_lt_succ ((frameIsDone_eq_false_iff P sm).mp hnd).2⟩).2.1 = qm.2)) ∧
    -- Every real active iteration `t < sFinal.1` with `isVirtual = false` arises from a unique play `m`!
    (∀ t : Fin P.nFrame, t.1 < sFinal.1 →
      (sFinal.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).2.2.2 = false →
      ∃! m : Fin P.nFrame,
        frameIsDone P (K.stateAt () m.1 m.2.le τ) = false ∧
        (K.stateAt () m.1 m.2.le τ).1 = t.1) := by
  -- Prove step-by-step invariants along `k = 0, ..., P.nFrame`!
  let K := frameRunKernel P
  have hbase_inv : FrameStateInv P (0, false, fun _ => ((d : ℝ) • 1, 0, false, false)) := by
    refine ⟨Nat.zero_le _, rfl, rfl, fun i _ => ⟨rfl, rfl, rfl⟩, fun t ht => by omega,
      fun hf => absurd hf Bool.false_ne_true⟩
  have hinit_adv := advanceVirtual_preserves_inv P hbase_inv
  have hinit_ready := advanceVirtual_ready P (0, false, fun _ => ((d : ℝ) • 1, 0, false, false))
  -- Helper: `frameRealNext` preserves `FrameStateInv` and `ready`, and freezes prefix `< s.1`!
  have hnext_inv : ∀ (s : FrameState d P.nFrame) (c : StepCoin d) (b : Bool),
      FrameStateInv P s →
      (frameIsDone P s = false → frameActiveProp P (frameCurrQ s) (frameCurrMu s) ∧
        penMean P.G (frameCurrQ s) (frameCurrMu s) ≤ 1) →
      let s' := frameRealNext P s c b
      FrameStateInv P s' ∧
      (frameIsDone P s' = false → frameActiveProp P (frameCurrQ s') (frameCurrMu s') ∧
        penMean P.G (frameCurrQ s') (frameCurrMu s') ≤ 1) ∧
      s.1 ≤ s'.1 ∧
      (∀ i : Fin (P.nFrame + 1), i.1 < s.1 → s'.2.2 i = s.2.2 i) ∧
      (frameIsDone P s = true → s' = s) ∧
      (∀ hd : frameIsDone P s = false,
        let hlt := (frameIsDone_eq_false_iff P s).mp hd |>.2
        let qm := frameUpdateQM P (frameCurrQ s) (frameCurrMu s)
          (frameRealGHat P (frameCurrQ s) (frameCurrMu s) (c.1 0) b)
          (frameRealMHat P (frameCurrQ s) (frameCurrMu s) (c.1 0) b)
        s.1 + 1 ≤ s'.1 ∧
        s'.2.2 ⟨s.1, Nat.lt_succ_of_lt hlt⟩ = (frameCurrQ s, frameCurrMu s, true, false) ∧
        (s'.2.2 ⟨s.1 + 1, Nat.succ_lt_succ hlt⟩).1 = qm.1 ∧
        (s'.2.2 ⟨s.1 + 1, Nat.succ_lt_succ hlt⟩).2.1 = qm.2 ∧
        (∀ t : Fin P.nFrame, s.1 + 1 ≤ t.1 → t.1 < s'.1 →
          (s'.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).2.2.2 = true)) := by
    intro s c b hinv hready
    dsimp only
    by_cases hd : frameIsDone P s = true
    · have heq : frameRealNext P s c b = s := by simp [frameRealNext, frameRealNextOf, hd]
      rw [heq]
      exact ⟨hinv, hready, le_rfl, fun _ _ => rfl, fun _ => rfl, fun hnd => absurd (hd.symm.trans hnd) (by decide)⟩
    · have hnd : frameIsDone P s = false := by cases h : frameIsDone P s <;> [rfl; exact absurd h hd]
      have ⟨hact_s, hp_s⟩ := hready hnd
      have ⟨_, hlt_s⟩ := (frameIsDone_eq_false_iff P s).mp hnd
      set Q := frameCurrQ s
      set μ := frameCurrMu s
      set qm := frameUpdateQM P Q μ (frameRealGHat P Q μ (c.1 0) b) (frameRealMHat P Q μ (c.1 0) b)
      set s1 : FrameState d P.nFrame := (s.1 + 1, false, writeStep s.2.2 s.1 false qm.1 qm.2)
      have hs1_inv : FrameStateInv P s1 := by
        rcases hinv with ⟨hle, hQ0, hμ0, hsuf, hpre, hstop⟩
        have hs_at : (s.2.2 ⟨s.1, Nat.lt_succ_of_lt hlt_s⟩).1 = Q ∧
            (s.2.2 ⟨s.1, Nat.lt_succ_of_lt hlt_s⟩).2.1 = μ :=
          ⟨(hsuf ⟨s.1, Nat.lt_succ_of_lt hlt_s⟩ le_rfl).1, (hsuf ⟨s.1, Nat.lt_succ_of_lt hlt_s⟩ le_rfl).2.1⟩
        have hcurr1 : frameCurrQ s1 = qm.1 ∧ frameCurrMu s1 = qm.2 := by
          dsimp [frameCurrQ, frameCurrMu, s1, writeStep]
          have hm : min (s.1 + 1) P.nFrame = s.1 + 1 := Nat.min_eq_left hlt_s
          simp [hm]
        refine ⟨hlt_s, ?_, ?_, ?_, ?_, fun hf => absurd hf Bool.false_ne_true⟩
        · dsimp only [s1, writeStep]; split_ifs <;> [exact hQ0; omega; exact hQ0]
        · dsimp only [s1, writeStep]; split_ifs <;> [exact hμ0; omega; exact hμ0]
        · intro i hi
          rw [hcurr1.1, hcurr1.2]; dsimp only [s1, writeStep] at hi ⊢
          have hne : i.1 ≠ s.1 := by omega
          simp [hne, hi]
        · intro t ht
          dsimp only [s1] at ht
          by_cases hts : t.1 < s.1
          · have hne1 : t.1 ≠ s.1 := by omega
            have hnot1 : ¬(s.1 + 1 ≤ t.1) := by omega
            have heq_t : s1.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = s.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩ := by
              dsimp [s1, writeStep]; simp [hne1, hnot1]
            have heq_t1 : (s1.2.2 ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩).1 = (s.2.2 ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩).1 ∧
                (s1.2.2 ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩).2.1 = (s.2.2 ⟨t.1 + 1, Nat.succ_lt_succ t.2⟩).2.1 := by
              dsimp [s1, writeStep]
              by_cases he : t.1 + 1 = s.1
              · simp [he]
              · have hnot2 : ¬(s.1 + 1 ≤ t.1 + 1) := by omega
                simp [he, hnot2]
            rw [heq_t, heq_t1.1, heq_t1.2]; exact hpre t hts
          · have hteq : t.1 = s.1 := by omega
            have hvt : s1.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = (Q, μ, true, false) := by
              dsimp [s1, writeStep]; simp [hteq, hs_at.1, hs_at.2]
            rw [hvt]
            exact ⟨rfl, hact_s, fun hf => absurd hf Bool.false_ne_true, fun _ => hp_s⟩
      have hadv_inv := advanceVirtual_preserves_inv P hs1_inv
      have hadv_ready := advanceVirtual_ready P s1
      have hnext_eq : frameRealNext P s c b = advanceVirtual P s1 := by
        unfold frameRealNext frameRealNextOf
        change (if frameIsDone P s = true then s else advanceVirtual P (frameRealUpdate P s c b)) = advanceVirtual P s1
        split_ifs
        rfl
      rw [hnext_eq]
      have hs1_le_adv : s.1 + 1 ≤ (advanceVirtual P s1).1 := hadv_ready.2.1
      refine ⟨hadv_inv.1, hadv_ready.2.2, by omega,
        fun i hi => ?_, fun ht => absurd ht hd, fun _ => ?_⟩
      · rw [hadv_inv.2.1 i (show i.1 < s1.1 by dsimp [s1]; omega)]
        dsimp only [s1, writeStep]
        have h1 : i.1 ≠ s.1 := by omega
        have h2 : ¬(s.1 + 1 ≤ i.1) := by omega
        simp [h1, h2]
      · have hkeep_qm : ∀ k : ℕ, (((frameStepVirtual P)^[k] s1).2.2 ⟨s.1 + 1, Nat.succ_lt_succ hlt_s⟩).1 = qm.1 ∧
            (((frameStepVirtual P)^[k] s1).2.2 ⟨s.1 + 1, Nat.succ_lt_succ hlt_s⟩).2.1 = qm.2 := by
          intro k; induction k with
          | zero =>
              simp only [Function.iterate_zero_apply]
              dsimp only [s1, writeStep]
              simp
          | succ k ih =>
              rw [Function.iterate_succ_apply']
              set sk := (frameStepVirtual P)^[k] s1
              have hle_k : s.1 + 1 ≤ sk.1 := by
                change s1.1 ≤ ((frameStepVirtual P)^[k] s1).1
                clear ih; induction k with
                | zero => exact le_rfl
                | succ r ihr => rw [Function.iterate_succ_apply']; exact le_trans ihr (frameStepVirtual_iter_le P _)
              unfold frameStepVirtual frameStepVirtualOf
              split_ifs with h1 h2 h3
              · exact ih
              · exact ih
              · unfold frameVirtUpdateOf
                dsimp only [writeStep]
                split_ifs <;> [exact ih; omega; exact ih]
              · exact ih
        refine ⟨hs1_le_adv, ?_, (hkeep_qm (P.nFrame + 1)).1, (hkeep_qm (P.nFrame + 1)).2, hadv_inv.2.2⟩
        rw [hadv_inv.2.1 ⟨s.1, Nat.lt_succ_of_lt hlt_s⟩ (show s.1 < s1.1 by dsimp [s1]; omega)]
        dsimp only [s1, writeStep]
        have hs_at := hinv.2.2.2.1 ⟨s.1, Nat.lt_succ_of_lt hlt_s⟩ le_rfl
        simp [hs_at.1, hs_at.2.1]
        exact ⟨rfl, rfl⟩
  -- Prove invariant + monotonicity along all `k ≤ P.nFrame` by induction on `k`!
  have hall : ∀ (k : ℕ) (hk : k ≤ P.nFrame),
      let sk := K.stateAt () k hk τ
      FrameStateInv P sk ∧
      (frameIsDone P sk = false → frameActiveProp P (frameCurrQ sk) (frameCurrMu sk) ∧
        penMean P.G (frameCurrQ sk) (frameCurrMu sk) ≤ 1) ∧
      (∀ t : Fin P.nFrame, t.1 < sk.1 → (sk.2.2 ⟨t.1, Nat.lt_succ_of_lt t.2⟩).2.2.2 = false →
        ∃ m : Fin k, frameIsDone P (K.stateAt () m.1 (le_trans m.2.le hk) τ) = false ∧
          (K.stateAt () m.1 (le_trans m.2.le hk) τ).1 = t.1) := by
    intro k; induction k with
    | zero =>
        intro hk
        refine ⟨hinit_adv.1, hinit_ready.2.2, fun t ht hnv => ?_⟩
        have hv := hinit_adv.2.2 t (Nat.zero_le _) ht
        exact absurd (hv.symm.trans hnv) (by decide)
    | succ k ih =>
        intro hk
        obtain ⟨hinv_k, hready_k, hcov_k⟩ := ih (Nat.le_of_succ_le hk)
        have hstep_eq : K.stateAt () (k + 1) hk τ =
            frameRealNext P (K.stateAt () k (Nat.le_of_succ_le hk) τ) (τ ⟨k, hk⟩).1 (τ ⟨k, hk⟩).2 := rfl
        have hn := hnext_inv (K.stateAt () k (Nat.le_of_succ_le hk) τ) (τ ⟨k, hk⟩).1 (τ ⟨k, hk⟩).2 hinv_k hready_k
        rw [hstep_eq]
        refine ⟨hn.1, hn.2.1, fun t ht hnv => ?_⟩
        by_cases htk : t.1 < (K.stateAt () k (Nat.le_of_succ_le hk) τ).1
        · rw [hn.2.2.2.1 ⟨t.1, Nat.lt_succ_of_lt t.2⟩ htk] at hnv
          obtain ⟨m, hm1, hm2⟩ := hcov_k t htk hnv
          exact ⟨⟨m.1, Nat.lt_succ_of_lt m.2⟩, hm1, hm2⟩
        · by_cases hd : frameIsDone P (K.stateAt () k (Nat.le_of_succ_le hk) τ) = true
          · rw [hn.2.2.2.2.1 hd] at ht; omega
          · have hnd : frameIsDone P (K.stateAt () k (Nat.le_of_succ_le hk) τ) = false := by
              cases h : frameIsDone P (K.stateAt () k (Nat.le_of_succ_le hk) τ) <;> [rfl; exact absurd h hd]
            have hspec := hn.2.2.2.2.2 hnd
            by_cases hteq : t.1 = (K.stateAt () k (Nat.le_of_succ_le hk) τ).1
            · exact ⟨⟨k, Nat.lt_succ_self k⟩, hnd, hteq.symm⟩
            · have hv := hspec.2.2.2.2 t (by omega) ht
              exact absurd (hv.symm.trans hnv) (by decide)
  -- Prefix freezing across arbitrary `k ≤ j ≤ P.nFrame`!
  have hfreeze : ∀ {k j : ℕ} (hkj : k ≤ j) (hj : j ≤ P.nFrame),
      (K.stateAt () k (le_trans hkj hj) τ).1 ≤ (K.stateAt () j hj τ).1 ∧
      (∀ i : Fin (P.nFrame + 1), i.1 < (K.stateAt () k (le_trans hkj hj) τ).1 →
        (K.stateAt () j hj τ).2.2 i = (K.stateAt () k (le_trans hkj hj) τ).2.2 i) ∧
      (∀ i : Fin (P.nFrame + 1), i.1 = (K.stateAt () k (le_trans hkj hj) τ).1 →
        ((K.stateAt () j hj τ).2.2 i).1 = ((K.stateAt () k (le_trans hkj hj) τ).2.2 i).1 ∧
        ((K.stateAt () j hj τ).2.2 i).2.1 = ((K.stateAt () k (le_trans hkj hj) τ).2.2 i).2.1) := by
    intro k j hkj hj
    induction hkj with
    | refl => exact ⟨le_rfl, fun _ _ => rfl, fun _ _ => ⟨rfl, rfl⟩⟩
    | @step m hkm ih =>
        obtain ⟨hle_m, hkeep_m, hsame_m⟩ := ih (Nat.le_of_succ_le hj)
        obtain ⟨hinv_m, hready_m, _⟩ := hall m (Nat.le_of_succ_le hj)
        have hn := hnext_inv (K.stateAt () m (Nat.le_of_succ_le hj) τ) (τ ⟨m, hj⟩).1 (τ ⟨m, hj⟩).2 hinv_m hready_m
        have hstep_eq : K.stateAt () (m + 1) hj τ =
            frameRealNext P (K.stateAt () m (Nat.le_of_succ_le hj) τ) (τ ⟨m, hj⟩).1 (τ ⟨m, hj⟩).2 := rfl
        rw [hstep_eq]
        refine ⟨le_trans hle_m hn.2.2.1,
          fun i hi => (hn.2.2.2.1 i (lt_of_lt_of_le hi hle_m)).trans (hkeep_m i hi),
          fun i hi => ?_⟩
        by_cases hlt : i.1 < (K.stateAt () m (Nat.le_of_succ_le hj) τ).1
        · rw [hn.2.2.2.1 i hlt]; exact hsame_m i hi
        · have heqm : i.1 = (K.stateAt () m (Nat.le_of_succ_le hj) τ).1 := by omega
          by_cases hd : frameIsDone P (K.stateAt () m (Nat.le_of_succ_le hj) τ) = true
          · rw [hn.2.2.2.2.1 hd]; exact hsame_m i hi
          · have hnd : frameIsDone P (K.stateAt () m (Nat.le_of_succ_le hj) τ) = false := by
              cases h : frameIsDone P (K.stateAt () m (Nat.le_of_succ_le hj) τ) <;> [rfl; exact absurd h hd]
            have hspec := hn.2.2.2.2.2 hnd
            have hlt_m := (frameIsDone_eq_false_iff P _).mp hnd |>.2
            have hi_eq : i = ⟨(K.stateAt () m (Nat.le_of_succ_le hj) τ).1, Nat.lt_succ_of_lt hlt_m⟩ := Fin.ext heqm
            rw [hi_eq, hspec.2.1]
            have hs_at := hinv_m.2.2.2.1 ⟨(K.stateAt () m (Nat.le_of_succ_le hj) τ).1, Nat.lt_succ_of_lt hlt_m⟩ le_rfl
            have hsm := hsame_m ⟨(K.stateAt () m (Nat.le_of_succ_le hj) τ).1, Nat.lt_succ_of_lt hlt_m⟩ (by rw [← hi_eq]; exact hi)
            exact ⟨hs_at.1.symm.trans hsm.1, hs_at.2.1.symm.trans hsm.2⟩
  -- Assemble all 4 parts!
  have hfin_eq : K.sm.runState (K.init ()) τ = K.stateAt () P.nFrame le_rfl τ := rfl
  obtain ⟨hinv_fin, _, hcov_fin⟩ := hall P.nFrame le_rfl
  refine ⟨hinv_fin, K.done_at_N () τ, fun m => ?_, fun t ht hnv => ?_⟩
  · obtain ⟨hinv_m, hready_m, _⟩ := hall m.1 m.2.le
    refine ⟨hinv_m, fun hnd => ?_⟩
    have ⟨hact_m, hp_m⟩ := hready_m hnd
    have hlt_m := (frameIsDone_eq_false_iff P _).mp hnd |>.2
    have hn := hnext_inv (K.stateAt () m.1 m.2.le τ) (τ m).1 (τ m).2 hinv_m hready_m
    have hspec := hn.2.2.2.2.2 hnd
    have hstep_eq : K.stateAt () (m.1 + 1) m.2 τ =
        frameRealNext P (K.stateAt () m.1 m.2.le τ) (τ m).1 (τ m).2 := rfl
    have hfr := hfreeze m.2 le_rfl
    rw [hfin_eq]
    have hkeep_sm : (K.stateAt () P.nFrame le_rfl τ).2.2 ⟨(K.stateAt () m.1 m.2.le τ).1, Nat.lt_succ_of_lt hlt_m⟩ =
        (K.stateAt () (m.1 + 1) m.2 τ).2.2 ⟨(K.stateAt () m.1 m.2.le τ).1, Nat.lt_succ_of_lt hlt_m⟩ :=
      hfr.2.1 _ (by rw [hstep_eq]; have h1 := hspec.1; dsimp only; omega)
    have hkeep_sm1 := hfr.2.2 ⟨(K.stateAt () m.1 m.2.le τ).1 + 1, Nat.succ_lt_succ hlt_m⟩
    have hqm1 : ((K.stateAt () P.nFrame le_rfl τ).2.2 ⟨(K.stateAt () m.1 m.2.le τ).1 + 1, Nat.succ_lt_succ hlt_m⟩).1 =
        ((K.stateAt () (m.1 + 1) m.2 τ).2.2 ⟨(K.stateAt () m.1 m.2.le τ).1 + 1, Nat.succ_lt_succ hlt_m⟩).1 ∧
        ((K.stateAt () P.nFrame le_rfl τ).2.2 ⟨(K.stateAt () m.1 m.2.le τ).1 + 1, Nat.succ_lt_succ hlt_m⟩).2.1 =
        ((K.stateAt () (m.1 + 1) m.2 τ).2.2 ⟨(K.stateAt () m.1 m.2.le τ).1 + 1, Nat.succ_lt_succ hlt_m⟩).2.1 := by
      by_cases hlt1 : (K.stateAt () m.1 m.2.le τ).1 + 1 < (K.stateAt () (m.1 + 1) m.2 τ).1
      · have he := hfr.2.1 ⟨(K.stateAt () m.1 m.2.le τ).1 + 1, Nat.succ_lt_succ hlt_m⟩ hlt1
        rw [he]; exact ⟨rfl, rfl⟩
      · have heq1 : (K.stateAt () m.1 m.2.le τ).1 + 1 = (K.stateAt () (m.1 + 1) m.2 τ).1 := by
          rw [hstep_eq] at hlt1 ⊢; have := hspec.1; omega
        exact hkeep_sm1 heq1
    rw [hkeep_sm, hqm1.1, hqm1.2, hstep_eq, hspec.2.1, hspec.2.2.1, hspec.2.2.2.1]
    exact ⟨hact_m, hp_m, rfl, rfl, rfl, rfl, rfl⟩
  · obtain ⟨m, hm1, hm2⟩ := hcov_fin t ht hnv
    refine ⟨m, ⟨hm1, hm2⟩, fun m' ⟨hm1', hm2'⟩ => ?_⟩
    by_contra hne
    have hlt_or : m'.1 < m.1 ∨ m.1 < m'.1 := lt_or_gt_of_ne fun h => hne (Fin.ext h)
    rcases hlt_or with hlt | hlt
    · obtain ⟨hinv_m', hready_m', _⟩ := hall m'.1 m'.2.le
      have hn' := hnext_inv (K.stateAt () m'.1 m'.2.le τ) (τ m').1 (τ m').2 hinv_m' hready_m'
      have hspec' := hn'.2.2.2.2.2 hm1'
      have hfr := hfreeze (Nat.succ_le_of_lt hlt) m.2.le
      have hstep_eq' : K.stateAt () (m'.1 + 1) (le_trans (Nat.succ_le_of_lt hlt) m.2.le) τ =
          frameRealNext P (K.stateAt () m'.1 m'.2.le τ) (τ m').1 (τ m').2 := rfl
      have h1 : (K.stateAt () m'.1 m'.2.le τ).1 + 1 ≤ (K.stateAt () m.1 m.2.le τ).1 :=
        le_trans (by rw [hstep_eq']; exact hspec'.1) hfr.1
      rw [hm2, hm2'] at h1; omega
    · obtain ⟨hinv_m, hready_m, _⟩ := hall m.1 m.2.le
      have hn := hnext_inv (K.stateAt () m.1 m.2.le τ) (τ m).1 (τ m).2 hinv_m hready_m
      have hspec := hn.2.2.2.2.2 hm1
      have hfr := hfreeze (Nat.succ_le_of_lt hlt) m'.2.le
      have hstep_eq : K.stateAt () (m.1 + 1) (le_trans (Nat.succ_le_of_lt hlt) m'.2.le) τ =
          frameRealNext P (K.stateAt () m.1 m.2.le τ) (τ m).1 (τ m).2 := rfl
      have h1 : (K.stateAt () m.1 m.2.le τ).1 + 1 ≤ (K.stateAt () m'.1 m'.2.le τ).1 :=
        le_trans (by rw [hstep_eq]; exact hspec.1) hfr.1
      rw [hm2, hm2'] at h1; omega

end FrameMachine

end ML2BCO
