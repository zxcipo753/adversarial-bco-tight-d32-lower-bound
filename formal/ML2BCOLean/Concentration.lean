module

public import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
public import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
public import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
public import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import ML2BCOLean.WeightedBlocks
public import ML2BCOLean.GaussianTools

/-!
# Concentration Inequalities, Packing Nets, and Realized-Comparator Bridge

This module establishes the probability, geometry, and model-reduction tools for Sections 5–11:
* `azuma_hoeffding`: two-sided bounded martingale difference tail `2 exp(-t² / (2 ∑ b_i²))`.
* `bernstein_subexp_martingale`: two-sided sub-exponential martingale difference tail
  `2 exp(-u)` at `4 b (√(n u) + u)` under conditional moment bounds `E[|X_i|^k | ℱ_i] ≤ k! b^k`.
* `exists_eps_net_of_subset_closedBall`: Euclidean `ε`-net packing bound `(1 + 2b/ε)^d`
  on any subset of `closedBall 0 b` (covering both balls and spheres).
* `meanLoss`, `StepPolicy.toPolicy`, and `lossLawRun`: exact bridge from an i.i.d. `LossLaw d`
  to a `ScalarOracleRun` for `meanLoss D`, with `expectedStochasticRegret_toPolicy_eq`.
* `realized_comparator_gap` (Section 11):
  `T f_* - E[inf_B ∑ f_t] ≤ 2 + √(2 T d log(1 + 2T²))`.
-/

@[expose] public section

open scoped BigOperators RealInnerProductSpace ENNReal NNReal
open MeasureTheory ProbabilityTheory Filter Topology Set

namespace ML2BCO

section MartingaleConcentration

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-- Convexity chord bound for `exp`: for `|x| ≤ b` (`b > 0`),
`exp(s x) ≤ cosh(s b) + (x / b) * sinh(s b)`. -/
private lemma exp_le_cosh_add_sinh {s x b : ℝ} (hb : 0 < b) (hx : |x| ≤ b) :
    Real.exp (s * x) ≤ Real.cosh (s * b) + (x / b) * Real.sinh (s * b) := by
  have hx_lo : -b ≤ x := (abs_le.mp hx).1
  have hx_hi : x ≤ b := (abs_le.mp hx).2
  set α : ℝ := (b + x) / (2 * b)
  set β : ℝ := (b - x) / (2 * b)
  have hα : 0 ≤ α := div_nonneg (by linarith) (by positivity)
  have hβ : 0 ≤ β := div_nonneg (by linarith) (by positivity)
  have hαβ : α + β = 1 := by dsimp [α, β]; field_simp [hb.ne']; ring
  have hcomb : s * x = α * (s * b) + β * (-(s * b)) := by
    dsimp [α, β]; field_simp [hb.ne']; ring
  have hconv := convexOn_exp.2 (Set.mem_univ (s * b)) (Set.mem_univ (-(s * b))) hα hβ hαβ
  simp only [smul_eq_mul] at hconv
  rw [← hcomb] at hconv
  have hrhs : α * Real.exp (s * b) + β * Real.exp (-(s * b)) =
      Real.cosh (s * b) + (x / b) * Real.sinh (s * b) := by
    rw [Real.cosh_eq, Real.sinh_eq]
    dsimp [α, β]
    field_simp [hb.ne']
    ring
  linarith

/-- Bounded Azuma–Hoeffding martingale MGF bound:
if `|X_i| ≤ b_i` and `E[X_i | ℱ_i] = 0`, then `E[exp(s ∑_{i<n} X_i)] ≤ exp(s²/2 ∑_{i<n} b_i²)`. -/
lemma azuma_mgf_le (ℱ : ℕ → MeasurableSpace Ω)
    (hmono : ∀ i, ℱ i ≤ ℱ (i + 1)) (hle : ∀ i, ℱ i ≤ mΩ)
    (X : ℕ → Ω → ℝ) (hmeas : ∀ i, @Measurable Ω ℝ (ℱ (i + 1)) _ (X i))
    (b : ℕ → ℝ) (hb : ∀ i, 0 ≤ b i)
    (hbd : ∀ i ω, |X i ω| ≤ b i)
    (hzero : ∀ i, P[X i | ℱ i] =ᵐ[P] 0) (s : ℝ) :
    ∀ n : ℕ,
      ∫ ω, Real.exp (s * ∑ i ∈ Finset.range n, X i ω) ∂P ≤
        Real.exp (s ^ 2 / 2 * ∑ i ∈ Finset.range n, (b i) ^ 2)
  | 0 => by simp
  | n + 1 => by
      have hih := azuma_mgf_le ℱ hmono hle X hmeas b hb hbd hzero s n
      have hmono_le : ∀ {i j}, i ≤ j → ℱ i ≤ ℱ j := fun {i j} hij => by
        induction hij with
        | refl => exact le_rfl
        | step _ ih => exact le_trans ih (hmono _)
      let S : Ω → ℝ := fun ω => ∑ i ∈ Finset.range n, X i ω
      let Z : Ω → ℝ := fun ω => Real.exp (s * S ω)
      have hS_meas_Fn : @Measurable Ω ℝ (ℱ n) _ S := by
        refine Finset.measurable_sum (Finset.range n) fun i hi => ?_
        have hi_lt : i < n := Finset.mem_range.mp hi
        exact (hmeas i).mono (hmono_le hi_lt) le_rfl
      have hZ_meas_Fn : @Measurable Ω ℝ (ℱ n) _ Z :=
        Real.continuous_exp.measurable.comp (measurable_const.mul hS_meas_Fn)
      have hZ_meas : Measurable Z := hZ_meas_Fn.mono (hle n) le_rfl
      have hXn_meas : Measurable (X n) := (hmeas n).mono (hle (n + 1)) le_rfl
      let B_S : ℝ := ∑ i ∈ Finset.range n, b i
      have hZ_bd : ∀ ω, |Z ω| ≤ Real.exp (|s| * B_S) := fun ω => by
        rw [abs_of_pos (Real.exp_pos _)]
        refine Real.exp_le_exp.mpr ?_
        have hS_le : |S ω| ≤ B_S := by
          calc |∑ i ∈ Finset.range n, X i ω|
              ≤ ∑ i ∈ Finset.range n, |X i ω| := Finset.abs_sum_le_sum_abs _ _
            _ ≤ ∑ i ∈ Finset.range n, b i := Finset.sum_le_sum fun i _ => hbd i ω
        calc s * S ω ≤ |s * S ω| := le_abs_self _
          _ = |s| * |S ω| := abs_mul s (S ω)
          _ ≤ |s| * B_S := mul_le_mul_of_nonneg_left hS_le (abs_nonneg s)
      have hZ_int : Integrable Z P :=
        Integrable.of_bound hZ_meas.aestronglyMeasurable (Real.exp (|s| * B_S))
          (Filter.Eventually.of_forall fun ω => by simpa [Real.norm_eq_abs] using hZ_bd ω)
      have hXn_int : Integrable (X n) P :=
        Integrable.of_bound hXn_meas.aestronglyMeasurable (b n)
          (Filter.Eventually.of_forall fun ω => by simpa [Real.norm_eq_abs] using hbd n ω)
      have hZXn_int : Integrable (fun ω => Z ω * X n ω) P :=
        Integrable.of_bound (hZ_meas.mul hXn_meas).aestronglyMeasurable
          (Real.exp (|s| * B_S) * b n)
          (Filter.Eventually.of_forall fun ω => by
            rw [Real.norm_eq_abs, abs_mul]
            exact mul_le_mul (hZ_bd ω) (hbd n ω) (abs_nonneg _) (Real.exp_pos _).le)
      have hZexp_int : Integrable (fun ω => Z ω * Real.exp (s * X n ω)) P :=
        Integrable.of_bound
          (hZ_meas.mul (Real.continuous_exp.measurable.comp (measurable_const.mul hXn_meas))).aestronglyMeasurable
          (Real.exp (|s| * B_S) * Real.exp (|s| * b n))
          (Filter.Eventually.of_forall fun ω => by
            rw [Real.norm_eq_abs, abs_mul, abs_of_pos (Real.exp_pos _), abs_of_pos (Real.exp_pos _)]
            have h1 : Real.exp (s * X n ω) ≤ Real.exp (|s| * b n) := by
              refine Real.exp_le_exp.mpr ?_
              calc s * X n ω ≤ |s * X n ω| := le_abs_self _
                _ = |s| * |X n ω| := abs_mul _ _
                _ ≤ |s| * b n := mul_le_mul_of_nonneg_left (hbd n ω) (abs_nonneg s)
            exact mul_le_mul (le_trans (le_abs_self _) (hZ_bd ω)) h1 (Real.exp_pos _).le (Real.exp_pos _).le)
      have hZX_zero : ∫ ω, Z ω * X n ω ∂P = 0 := by
        have hpull := condExp_mul_of_stronglyMeasurable_left (m := ℱ n) (μ := P)
          hZ_meas_Fn.stronglyMeasurable hZXn_int hXn_int
        have hae : P[Z * X n | ℱ n] =ᵐ[P] 0 := by
          filter_upwards [hpull, hzero n] with ω h1 h2
          simp only [Pi.mul_apply, Pi.zero_apply] at h1 h2 ⊢
          rw [h1, h2, mul_zero]
        have hint_ce := integral_condExp (m := ℱ n) (μ := P) (hle n) (f := Z * X n)
        change ∫ ω, (Z * X n) ω ∂P = 0
        rw [← hint_ce, integral_congr_ae hae]; simp
      have hstep : ∫ ω, Z ω * Real.exp (s * X n ω) ∂P ≤
          Real.exp (s ^ 2 / 2 * (b n) ^ 2) * ∫ ω, Z ω ∂P := by
        by_cases hbn0 : b n = 0
        · have hX0 : ∀ ω, X n ω = 0 := fun ω => abs_nonpos_iff.mp (hbn0 ▸ hbd n ω)
          simp_rw [hX0, mul_zero, Real.exp_zero, mul_one, hbn0]
          norm_num
        · have hbn_pos : 0 < b n := lt_of_le_of_ne (hb n) (Ne.symm hbn0)
          have hpt : ∀ ω, Z ω * Real.exp (s * X n ω) ≤
              Real.cosh (s * b n) * Z ω + (Real.sinh (s * b n) / b n) * (Z ω * X n ω) := by
            intro ω
            have h1 := exp_le_cosh_add_sinh (s := s) hbn_pos (hbd n ω)
            have h2 := mul_le_mul_of_nonneg_left h1 (Real.exp_pos (s * S ω)).le
            linarith [show Z ω * (Real.cosh (s * b n) + X n ω / b n * Real.sinh (s * b n)) =
              Real.cosh (s * b n) * Z ω + (Real.sinh (s * b n) / b n) * (Z ω * X n ω) by ring]
          have hle1 : ∫ ω, Z ω * Real.exp (s * X n ω) ∂P ≤
              Real.cosh (s * b n) * ∫ ω, Z ω ∂P := by
            calc ∫ ω, Z ω * Real.exp (s * X n ω) ∂P
                ≤ ∫ ω, (Real.cosh (s * b n) * Z ω + (Real.sinh (s * b n) / b n) * (Z ω * X n ω)) ∂P :=
                  integral_mono hZexp_int ((hZ_int.const_mul _).add (hZXn_int.const_mul _)) hpt
              _ = Real.cosh (s * b n) * ∫ ω, Z ω ∂P +
                    (Real.sinh (s * b n) / b n) * ∫ ω, Z ω * X n ω ∂P := by
                  rw [integral_add (hZ_int.const_mul _) (hZXn_int.const_mul _),
                    integral_const_mul, integral_const_mul]
              _ = Real.cosh (s * b n) * ∫ ω, Z ω ∂P := by rw [hZX_zero, mul_zero, add_zero]
          have hcosh : Real.cosh (s * b n) ≤ Real.exp (s ^ 2 / 2 * (b n) ^ 2) := by
            have := cosh_le_exp_half_sq (s * b n)
            exact le_trans this (le_of_eq (by congr 1; ring))
          have hZ_nn : 0 ≤ ∫ ω, Z ω ∂P :=
            integral_nonneg_of_ae (Filter.Eventually.of_forall fun ω => by
              dsimp only [Pi.zero_apply]; exact (Real.exp_pos _).le)
          exact le_trans hle1 (mul_le_mul_of_nonneg_right hcosh hZ_nn)
      have hrew : (fun ω => Real.exp (s * ∑ i ∈ Finset.range (n + 1), X i ω)) =
          fun ω => Z ω * Real.exp (s * X n ω) := by
        ext ω
        rw [Finset.sum_range_succ, mul_add, Real.exp_add]
      rw [hrew, Finset.sum_range_succ, mul_add, Real.exp_add, mul_comm]
      exact le_trans hstep (mul_le_mul_of_nonneg_left hih (Real.exp_pos _).le)

/-- Bounded Azuma–Hoeffding two-sided tail inequality:
`P(|∑_{i<n} X_i| ≥ t) ≤ 2 exp(-t² / (2 ∑_{i<n} b_i²))`. -/
theorem azuma_hoeffding (ℱ : ℕ → MeasurableSpace Ω)
    (hmono : ∀ i, ℱ i ≤ ℱ (i + 1)) (hle : ∀ i, ℱ i ≤ mΩ)
    (X : ℕ → Ω → ℝ) (hmeas : ∀ i, @Measurable Ω ℝ (ℱ (i + 1)) _ (X i))
    (b : ℕ → ℝ) (hb : ∀ i, 0 ≤ b i)
    (hbd : ∀ i ω, |X i ω| ≤ b i)
    (hzero : ∀ i, P[X i | ℱ i] =ᵐ[P] 0)
    (n : ℕ) {t : ℝ} (ht : 0 ≤ t) (hV : 0 < ∑ i ∈ Finset.range n, (b i) ^ 2) :
    (P {ω | t ≤ |∑ i ∈ Finset.range n, X i ω|}).toReal ≤
      2 * Real.exp (-t ^ 2 / (2 * ∑ i ∈ Finset.range n, (b i) ^ 2)) := by
  set V := ∑ i ∈ Finset.range n, (b i) ^ 2
  have hone : ∀ (Y : ℕ → Ω → ℝ),
      (∀ i, @Measurable Ω ℝ (ℱ (i + 1)) _ (Y i)) →
      (∀ i ω, |Y i ω| ≤ b i) →
      (∀ i, P[Y i | ℱ i] =ᵐ[P] 0) →
      (P {ω | t ≤ ∑ i ∈ Finset.range n, Y i ω}).toReal ≤ Real.exp (-t ^ 2 / (2 * V)) := by
    intro Y hYm hYbd hY0
    set s := t / V
    have hs : 0 ≤ s := div_nonneg ht hV.le
    have hY_int : Integrable (fun ω => Real.exp (s * ∑ i ∈ Finset.range n, Y i ω)) P := by
      have hm : Measurable (fun ω => Real.exp (s * ∑ i ∈ Finset.range n, Y i ω)) :=
        Real.continuous_exp.measurable.comp (measurable_const.mul
          (Finset.measurable_sum _ fun i _ => (hYm i).mono (hle (i + 1)) le_rfl))
      refine Integrable.of_bound hm.aestronglyMeasurable
        (Real.exp (s * ∑ i ∈ Finset.range n, b i)) (Filter.Eventually.of_forall fun ω => ?_)
      rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
      refine Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left ?_ hs)
      calc ∑ i ∈ Finset.range n, Y i ω
          ≤ ∑ i ∈ Finset.range n, |Y i ω| := Finset.sum_le_sum fun i _ => le_abs_self _
        _ ≤ ∑ i ∈ Finset.range n, b i := Finset.sum_le_sum fun i _ => hYbd i ω
    have hmark := mul_meas_ge_le_integral_of_nonneg
      (μ := P) (f := fun ω => Real.exp (s * ∑ i ∈ Finset.range n, Y i ω))
      (Filter.Eventually.of_forall fun _ => (Real.exp_pos _).le) hY_int (Real.exp (s * t))
    have hmgf := azuma_mgf_le ℱ hmono hle Y hYm b hb hYbd hY0 s n
    have hsub : {ω | t ≤ ∑ i ∈ Finset.range n, Y i ω} ⊆
        {ω | Real.exp (s * t) ≤ Real.exp (s * ∑ i ∈ Finset.range n, Y i ω)} := by
      intro ω hω
      simp only [mem_ofPred_eq] at hω ⊢
      exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hω hs)
    have hmeas_le := ENNReal.toReal_mono (measure_ne_top P _) (measure_mono hsub)
    have hdiv : (P {ω | Real.exp (s * t) ≤ Real.exp (s * ∑ i ∈ Finset.range n, Y i ω)}).toReal ≤
        Real.exp (s ^ 2 / 2 * V) / Real.exp (s * t) := by
      rw [le_div_iff₀' (Real.exp_pos _)]
      exact le_trans hmark hmgf
    calc (P {ω | t ≤ ∑ i ∈ Finset.range n, Y i ω}).toReal
        ≤ Real.exp (s ^ 2 / 2 * V) / Real.exp (s * t) := le_trans hmeas_le hdiv
      _ = Real.exp (s ^ 2 / 2 * V - s * t) := (Real.exp_sub _ _).symm
      _ = Real.exp (-t ^ 2 / (2 * V)) := by
          congr 1; dsimp [s]; field_simp [hV.ne']; ring
  have hneg_zero : ∀ i, P[fun ω => -X i ω | ℱ i] =ᵐ[P] 0 := fun i => by
    have h1 := condExp_neg (X i) (ℱ i) (μ := P)
    filter_upwards [h1, hzero i] with ω hω1 hω2
    simp only [Pi.neg_apply, Pi.zero_apply] at hω1 hω2 ⊢
    change P[-X i | ℱ i] ω = 0
    rw [hω1, hω2, neg_zero]
  have hunion : {ω | t ≤ |∑ i ∈ Finset.range n, X i ω|} ⊆
      {ω | t ≤ ∑ i ∈ Finset.range n, X i ω} ∪ {ω | t ≤ ∑ i ∈ Finset.range n, (-X i ω)} := by
    intro ω hω
    simp only [mem_ofPred_eq, mem_union, Finset.sum_neg_distrib] at hω ⊢
    rcases le_abs.mp hω with h | h
    · exact Or.inl h
    · exact Or.inr h
  calc (P {ω | t ≤ |∑ i ∈ Finset.range n, X i ω|}).toReal
      ≤ (P ({ω | t ≤ ∑ i ∈ Finset.range n, X i ω} ∪
            {ω | t ≤ ∑ i ∈ Finset.range n, (-X i ω)})).toReal :=
        ENNReal.toReal_mono (measure_ne_top P _) (measure_mono hunion)
    _ ≤ (P {ω | t ≤ ∑ i ∈ Finset.range n, X i ω} +
          P {ω | t ≤ ∑ i ∈ Finset.range n, (-X i ω)}).toReal :=
        ENNReal.toReal_mono (ENNReal.add_ne_top.mpr ⟨measure_ne_top P _, measure_ne_top P _⟩)
          (measure_union_le _ _)
    _ = (P {ω | t ≤ ∑ i ∈ Finset.range n, X i ω}).toReal +
          (P {ω | t ≤ ∑ i ∈ Finset.range n, (-X i ω)}).toReal :=
        ENNReal.toReal_add (measure_ne_top P _) (measure_ne_top P _)
    _ ≤ Real.exp (-t ^ 2 / (2 * V)) + Real.exp (-t ^ 2 / (2 * V)) :=
        add_le_add (hone X hmeas hbd hzero)
          (hone (fun i ω => -X i ω) (fun i => (hmeas i).neg) (fun i ω => by simpa using hbd i ω) hneg_zero)
    _ = 2 * Real.exp (-t ^ 2 / (2 * V)) := by ring

/-- Sub-exponential martingale MGF bound: if `E[X_i | ℱ_i] = 0` and
`E[|X_i|^k | ℱ_i] ≤ k! b^k` for all `k ≥ 2`, then for `|s| b ≤ 1/2`,
`E[exp(s ∑_{i<n} X_i)] ≤ exp(2 n s² b²)`. -/
lemma bernstein_subexp_mgf_le (ℱ : ℕ → MeasurableSpace Ω)
    (hmono : ∀ i, ℱ i ≤ ℱ (i + 1)) (hle : ∀ i, ℱ i ≤ mΩ)
    (X : ℕ → Ω → ℝ) (hmeas : ∀ i, @Measurable Ω ℝ (ℱ (i + 1)) _ (X i))
    {b : ℝ} (hb : 0 < b)
    (hX_int : ∀ i, Integrable (X i) P)
    (hzero : ∀ i, P[X i | ℱ i] =ᵐ[P] 0)
    (hmom : ∀ i (k : ℕ), 2 ≤ k →
      Integrable (fun ω => |X i ω| ^ k) P ∧
      P[fun ω => |X i ω| ^ k | ℱ i] ≤ᵐ[P] fun _ => (Nat.factorial k : ℝ) * b ^ k)
    {s : ℝ} (hs : |s| * b ≤ 1 / 2) :
    ∀ n : ℕ,
      Integrable (fun ω => Real.exp (s * ∑ i ∈ Finset.range n, X i ω)) P ∧
      ∫ ω, Real.exp (s * ∑ i ∈ Finset.range n, X i ω) ∂P ≤
        Real.exp (2 * (n : ℝ) * s ^ 2 * b ^ 2)
  | 0 => by
      refine ⟨by simp, ?_⟩
      simp
  | n + 1 => by
      obtain ⟨hZ_int, hih⟩ := bernstein_subexp_mgf_le ℱ hmono hle X hmeas hb hX_int hzero hmom hs n
      have hmono_le : ∀ {i j}, i ≤ j → ℱ i ≤ ℱ j := fun {i j} hij => by
        induction hij with
        | refl => exact le_rfl
        | step _ ih => exact le_trans ih (hmono _)
      let S : Ω → ℝ := fun ω => ∑ i ∈ Finset.range n, X i ω
      let Z : Ω → ℝ := fun ω => Real.exp (s * S ω)
      have hS_meas_Fn : @Measurable Ω ℝ (ℱ n) _ S := by
        refine Finset.measurable_sum (Finset.range n) fun i hi => ?_
        exact (hmeas i).mono (hmono_le (Finset.mem_range.mp hi)) le_rfl
      have hZ_meas_Fn : @Measurable Ω ℝ (ℱ n) _ Z :=
        Real.continuous_exp.measurable.comp (measurable_const.mul hS_meas_Fn)
      have hZ_meas : Measurable Z := hZ_meas_Fn.mono (hle n) le_rfl
      have hXn_meas : Measurable (X n) := (hmeas n).mono (hle (n + 1)) le_rfl
      have htrunc : ∀ M : ℕ,
          Integrable (fun ω => min (Z ω) (M : ℝ) * Real.exp (s * X n ω)) P ∧
          ∫ ω, min (Z ω) (M : ℝ) * Real.exp (s * X n ω) ∂P ≤
            Real.exp (2 * s ^ 2 * b ^ 2) * ∫ ω, min (Z ω) (M : ℝ) ∂P := by
        intro M
        let ZM : Ω → ℝ := fun ω => min (Z ω) (M : ℝ)
        have hZM_nn : ∀ ω, 0 ≤ ZM ω := fun ω => le_min (Real.exp_pos _).le (Nat.cast_nonneg M)
        have hZM_le : ∀ ω, ZM ω ≤ (M : ℝ) := fun ω => min_le_right _ _
        have hZM_meas_Fn : @Measurable Ω ℝ (ℱ n) _ ZM := hZ_meas_Fn.min measurable_const
        have hZM_meas : Measurable ZM := hZM_meas_Fn.mono (hle n) le_rfl
        have hZM_int : Integrable ZM P :=
          Integrable.of_bound hZM_meas.aestronglyMeasurable (M : ℝ)
            (Filter.Eventually.of_forall fun ω => by
              rw [Real.norm_eq_abs, abs_of_nonneg (hZM_nn ω)]; exact hZM_le ω)
        have hZM_int_nn : 0 ≤ ∫ ω, ZM ω ∂P :=
          integral_nonneg_of_ae (Filter.Eventually.of_forall fun ω => by
            dsimp only [Pi.zero_apply]; exact hZM_nn ω)
        have hterm : ∀ k : ℕ,
            Integrable (fun ω => ZM ω * (|s| ^ (k + 2) * |X n ω| ^ (k + 2) / (Nat.factorial (k + 2) : ℝ))) P ∧
            ∫ ω, ZM ω * (|s| ^ (k + 2) * |X n ω| ^ (k + 2) / (Nat.factorial (k + 2) : ℝ)) ∂P ≤
              (|s| * b) ^ (k + 2) * ∫ ω, ZM ω ∂P := by
          intro k
          obtain ⟨hmk_int, hmk_ce⟩ := hmom n (k + 2) (by omega)
          have hZM_Xk_int : Integrable (fun ω => ZM ω * |X n ω| ^ (k + 2)) P := by
            refine Integrable.mono' (hmk_int.const_mul (M : ℝ))
              (hZM_meas.mul ((continuous_abs.measurable.comp hXn_meas).pow_const (k + 2))).aestronglyMeasurable ?_
            filter_upwards with ω
            rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hZM_nn ω), abs_of_nonneg (pow_nonneg (abs_nonneg _) _)]
            exact mul_le_mul_of_nonneg_right (hZM_le ω) (pow_nonneg (abs_nonneg _) _)
          have hpull := condExp_mul_of_stronglyMeasurable_left (m := ℱ n) (μ := P)
            hZM_meas_Fn.stronglyMeasurable hZM_Xk_int hmk_int
          have hce_le : ∫ ω, ZM ω * |X n ω| ^ (k + 2) ∂P ≤
              (Nat.factorial (k + 2) : ℝ) * b ^ (k + 2) * ∫ ω, ZM ω ∂P := by
            have hae : P[ZM * (fun ω => |X n ω| ^ (k + 2)) | ℱ n] ≤ᵐ[P]
                fun ω => ZM ω * ((Nat.factorial (k + 2) : ℝ) * b ^ (k + 2)) := by
              filter_upwards [hpull, hmk_ce] with ω h1 h2
              simp only [Pi.mul_apply] at h1 ⊢
              rw [h1]
              exact mul_le_mul_of_nonneg_left h2 (hZM_nn ω)
            have hint_ce := integral_condExp (m := ℱ n) (μ := P) (hle n)
              (f := ZM * fun ω => |X n ω| ^ (k + 2))
            have h1 : ∫ ω, (ZM * fun ω => |X n ω| ^ (k + 2)) ω ∂P ≤
                ∫ ω, ZM ω * ((Nat.factorial (k + 2) : ℝ) * b ^ (k + 2)) ∂P := by
              rw [← hint_ce]
              exact integral_mono_ae integrable_condExp (hZM_int.mul_const _) hae
            rw [integral_mul_const] at h1
            dsimp only [Pi.mul_apply] at h1
            linarith
          have hconst_nn : 0 ≤ |s| ^ (k + 2) / (Nat.factorial (k + 2) : ℝ) := by positivity
          have hrew : (fun ω => ZM ω * (|s| ^ (k + 2) * |X n ω| ^ (k + 2) / (Nat.factorial (k + 2) : ℝ))) =
              fun ω => (|s| ^ (k + 2) / (Nat.factorial (k + 2) : ℝ)) * (ZM ω * |X n ω| ^ (k + 2)) := by
            ext ω; ring
          refine ⟨by rw [hrew]; exact hZM_Xk_int.const_mul _, ?_⟩
          rw [hrew, integral_const_mul]
          have hfac_ne : (Nat.factorial (k + 2) : ℝ) ≠ 0 := by positivity
          calc |s| ^ (k + 2) / (Nat.factorial (k + 2) : ℝ) * ∫ ω, ZM ω * |X n ω| ^ (k + 2) ∂P
              ≤ |s| ^ (k + 2) / (Nat.factorial (k + 2) : ℝ) *
                  ((Nat.factorial (k + 2) : ℝ) * b ^ (k + 2) * ∫ ω, ZM ω ∂P) :=
                mul_le_mul_of_nonneg_left hce_le hconst_nn
            _ = (|s| * b) ^ (k + 2) * ∫ ω, ZM ω ∂P := by
                rw [mul_pow]; field_simp [hfac_ne]
        have hexp_tail : ∀ x : ℝ,
            Real.exp (s * x) ≤ 1 + s * x + ∑' k : ℕ, |s| ^ (k + 2) * |x| ^ (k + 2) / (Nat.factorial (k + 2) : ℝ) := by
          intro x
          have hsum_sx : HasSum (fun k : ℕ => (s * x) ^ k / (Nat.factorial k : ℝ)) (Real.exp (s * x)) := by
            rw [Real.exp_eq_exp_ℝ]
            exact NormedSpace.expSeries_div_hasSum_exp (s * x)
          have hsum_abs : HasSum (fun k : ℕ => |s * x| ^ k / (Nat.factorial k : ℝ)) (Real.exp |s * x|) := by
            rw [Real.exp_eq_exp_ℝ]
            exact NormedSpace.expSeries_div_hasSum_exp |s * x|
          have hshift_sx := (hasSum_nat_add_iff' 2).mpr hsum_sx
          have hshift_abs := (hasSum_nat_add_iff' 2).mpr hsum_abs
          have hle_tail : ∑' k : ℕ, (s * x) ^ (k + 2) / (Nat.factorial (k + 2) : ℝ) ≤
              ∑' k : ℕ, |s * x| ^ (k + 2) / (Nat.factorial (k + 2) : ℝ) := by
            refine Summable.tsum_le_tsum (fun k => ?_) hshift_sx.summable hshift_abs.summable
            refine div_le_div_of_nonneg_right ?_ (by positivity)
            calc (s * x) ^ (k + 2) ≤ |(s * x) ^ (k + 2)| := le_abs_self _
              _ = |s * x| ^ (k + 2) := abs_pow _ _
          have hval_sx : Real.exp (s * x) = 1 + s * x +
              ∑' k : ℕ, (s * x) ^ (k + 2) / (Nat.factorial (k + 2) : ℝ) := by
            have h1 := hshift_sx.tsum_eq
            simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, zero_add,
              pow_zero, Nat.factorial_zero, Nat.cast_one, div_one, pow_one, Nat.factorial_one] at h1
            linarith
          have hrew_abs : (fun k : ℕ => |s * x| ^ (k + 2) / (Nat.factorial (k + 2) : ℝ)) =
              fun k : ℕ => |s| ^ (k + 2) * |x| ^ (k + 2) / (Nat.factorial (k + 2) : ℝ) := by
            ext k; rw [abs_mul, mul_pow]
          rw [hval_sx, ← hrew_abs]
          linarith
        let g : ℕ → Ω → ℝ := fun k ω => ZM ω * (|s| ^ (k + 2) * |X n ω| ^ (k + 2) / (Nat.factorial (k + 2) : ℝ))
        have hg_nn : ∀ k ω, 0 ≤ g k ω := fun k ω => mul_nonneg (hZM_nn ω) (by positivity)
        have hg_meas : ∀ k, Measurable (g k) := fun k =>
          hZM_meas.mul ((measurable_const.mul ((continuous_abs.measurable.comp hXn_meas).pow_const (k + 2))).div_const _)
        have hgeom_sum : ∑' k : ℕ, (|s| * b) ^ (k + 2) ≤ 2 * s ^ 2 * b ^ 2 := by
          have hr_lt1 : |s| * b < 1 := by linarith
          have hhas := hasSum_geometric_of_lt_one (mul_nonneg (abs_nonneg s) hb.le) hr_lt1
          have hmul : HasSum (fun k : ℕ => (|s| * b) ^ 2 * (|s| * b) ^ k)
              ((|s| * b) ^ 2 * (1 - |s| * b)⁻¹) := hhas.mul_left _
          have heq : (fun k : ℕ => (|s| * b) ^ (k + 2)) =
              fun k : ℕ => (|s| * b) ^ 2 * (|s| * b) ^ k := by
            ext k; rw [pow_add, mul_comm]
          rw [heq, hmul.tsum_eq]
          have hinv : (1 - |s| * b)⁻¹ ≤ 2 := by
            have h1 : (1 / 2 : ℝ) ≤ 1 - |s| * b := by linarith
            have := inv_anti₀ (by norm_num : (0 : ℝ) < 1 / 2) h1
            norm_num at this; exact this
          have hsq : (|s| * b) ^ 2 = s ^ 2 * b ^ 2 := by rw [mul_pow, sq_abs]
          rw [hsq]
          nlinarith [sq_nonneg s, sq_nonneg b]
        have hlint_sum : ∫⁻ ω, ∑' k : ℕ, ENNReal.ofReal (g k ω) ∂P ≤
            ENNReal.ofReal (2 * s ^ 2 * b ^ 2 * ∫ ω, ZM ω ∂P) := by
          rw [lintegral_tsum (fun k => (hg_meas k).ennreal_ofReal.aemeasurable)]
          have hle_term : ∀ k : ℕ, ∫⁻ ω, ENNReal.ofReal (g k ω) ∂P ≤
              ENNReal.ofReal ((|s| * b) ^ (k + 2) * ∫ ω, ZM ω ∂P) := fun k => by
            rw [← ofReal_integral_eq_lintegral_ofReal (hterm k).1 (Filter.Eventually.of_forall (hg_nn k))]
            exact ENNReal.ofReal_le_ofReal (hterm k).2
          have hsumm_rhs : Summable (fun k : ℕ => (|s| * b) ^ (k + 2) * ∫ ω, ZM ω ∂P) := by
            have hr_lt1 : |s| * b < 1 := by linarith
            have h1 := (summable_geometric_of_lt_one (mul_nonneg (abs_nonneg s) hb.le) hr_lt1).mul_left ((|s| * b) ^ 2)
            have h2 := h1.mul_right (∫ ω, ZM ω ∂P)
            refine h2.congr fun k => ?_; rw [pow_add]; ring
          calc ∑' k : ℕ, ∫⁻ ω, ENNReal.ofReal (g k ω) ∂P
              ≤ ∑' k : ℕ, ENNReal.ofReal ((|s| * b) ^ (k + 2) * ∫ ω, ZM ω ∂P) :=
                ENNReal.tsum_le_tsum hle_term
            _ = ENNReal.ofReal (∑' k : ℕ, (|s| * b) ^ (k + 2) * ∫ ω, ZM ω ∂P) :=
                (ENNReal.ofReal_tsum_of_nonneg (fun k => mul_nonneg (by positivity) hZM_int_nn) hsumm_rhs).symm
            _ = ENNReal.ofReal ((∑' k : ℕ, (|s| * b) ^ (k + 2)) * ∫ ω, ZM ω ∂P) := by
                rw [tsum_mul_right]
            _ ≤ ENNReal.ofReal (2 * s ^ 2 * b ^ 2 * ∫ ω, ZM ω ∂P) :=
                ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right hgeom_sum hZM_int_nn)
        let G : Ω → ℝ := fun ω => ∑' k : ℕ, g k ω
        have hG_summ : ∀ ω, Summable (fun k : ℕ => g k ω) := fun ω => by
          have h1 := (Real.summable_pow_div_factorial |s * X n ω|).comp_injective (add_left_injective 2)
          refine (h1.mul_left (ZM ω)).congr fun k => ?_
          dsimp [g]; rw [abs_mul, mul_pow]
        have hG_nn : ∀ ω, 0 ≤ G ω := fun ω => tsum_nonneg (fun k => hg_nn k ω)
        have hG_meas : Measurable G := by
          have h1 : Measurable (fun ω => (∑' k : ℕ, ENNReal.ofReal (g k ω)).toReal) :=
            (Measurable.tsum fun k => (hg_meas k).ennreal_ofReal).ennreal_toReal
          have heq : (fun ω => (∑' k : ℕ, ENNReal.ofReal (g k ω)).toReal) = G := by
            ext ω
            rw [← ENNReal.ofReal_tsum_of_nonneg (fun k => hg_nn k ω) (hG_summ ω),
              ENNReal.toReal_ofReal (hG_nn ω)]
          rwa [heq] at h1
        have hG_lint : ∫⁻ ω, ENNReal.ofReal (G ω) ∂P ≤
            ENNReal.ofReal (2 * s ^ 2 * b ^ 2 * ∫ ω, ZM ω ∂P) := by
          have heq : (fun ω => ENNReal.ofReal (G ω)) = fun ω => ∑' k : ℕ, ENNReal.ofReal (g k ω) :=
            funext fun ω => ENNReal.ofReal_tsum_of_nonneg (fun k => hg_nn k ω) (hG_summ ω)
          rw [heq]; exact hlint_sum
        have hG_int : Integrable G P := by
          refine ⟨hG_meas.aestronglyMeasurable, ?_⟩
          have heq : (fun ω => ‖G ω‖ₑ) = fun ω => ENNReal.ofReal (G ω) := by
            ext ω; rw [Real.enorm_eq_ofReal (hG_nn ω)]
          rw [HasFiniteIntegral, heq]
          exact lt_of_le_of_lt hG_lint ENNReal.ofReal_lt_top
        have hG_int_le : ∫ ω, G ω ∂P ≤ 2 * s ^ 2 * b ^ 2 * ∫ ω, ZM ω ∂P := by
          have h1 := ofReal_integral_eq_lintegral_ofReal hG_int (Filter.Eventually.of_forall hG_nn)
          rw [← h1] at hG_lint
          exact (ENNReal.ofReal_le_ofReal_iff (mul_nonneg (by positivity) hZM_int_nn)).mp hG_lint
        have hZM_Xn_int : Integrable (fun ω => ZM ω * X n ω) P := by
          refine Integrable.mono' ((hX_int n).abs.const_mul (M : ℝ))
            (hZM_meas.mul hXn_meas).aestronglyMeasurable ?_
          filter_upwards with ω
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hZM_nn ω)]
          exact mul_le_mul_of_nonneg_right (hZM_le ω) (abs_nonneg _)
        have hZM_Xn_zero : ∫ ω, ZM ω * X n ω ∂P = 0 := by
          have hpull := condExp_mul_of_stronglyMeasurable_left (m := ℱ n) (μ := P)
            hZM_meas_Fn.stronglyMeasurable hZM_Xn_int (hX_int n)
          have hae : P[ZM * X n | ℱ n] =ᵐ[P] 0 := by
            filter_upwards [hpull, hzero n] with ω h1 h2
            simp only [Pi.mul_apply, Pi.zero_apply] at h1 h2 ⊢
            rw [h1, h2, mul_zero]
          have hint_ce := integral_condExp (m := ℱ n) (μ := P) (hle n) (f := ZM * X n)
          change ∫ ω, (ZM * X n) ω ∂P = 0
          rw [← hint_ce, integral_congr_ae hae]; simp
        have hpt_bd : ∀ ω, ZM ω * Real.exp (s * X n ω) ≤ ZM ω + s * (ZM ω * X n ω) + G ω := fun ω => by
          have h1 := mul_le_mul_of_nonneg_left (hexp_tail (X n ω)) (hZM_nn ω)
          have hmul_sum : ZM ω * (∑' k : ℕ, |s| ^ (k + 2) * |X n ω| ^ (k + 2) / (Nat.factorial (k + 2) : ℝ)) = G ω := by
            dsimp [G, g]; rw [tsum_mul_left]
          linarith [show ZM ω * (1 + s * X n ω + ∑' k : ℕ, |s| ^ (k + 2) * |X n ω| ^ (k + 2) / (Nat.factorial (k + 2) : ℝ)) =
            ZM ω + s * (ZM ω * X n ω) + ZM ω * (∑' k : ℕ, |s| ^ (k + 2) * |X n ω| ^ (k + 2) / (Nat.factorial (k + 2) : ℝ)) by ring]
        have hsum1 : Integrable (fun ω => ZM ω + s * (ZM ω * X n ω)) P :=
          hZM_int.add (hZM_Xn_int.const_mul s)
        have hdom_int : Integrable (fun ω => ZM ω + s * (ZM ω * X n ω) + G ω) P :=
          hsum1.add hG_int
        have hZM_exp_int : Integrable (fun ω => ZM ω * Real.exp (s * X n ω)) P := by
          refine Integrable.mono' hdom_int
            (hZM_meas.mul (Real.continuous_exp.measurable.comp (measurable_const.mul hXn_meas))).aestronglyMeasurable ?_
          filter_upwards with ω
          rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (hZM_nn ω) (Real.exp_pos _).le)]
          exact hpt_bd ω
        refine ⟨hZM_exp_int, ?_⟩
        have h1 : ∫ ω, ZM ω * Real.exp (s * X n ω) ∂P ≤ (1 + 2 * s ^ 2 * b ^ 2) * ∫ ω, ZM ω ∂P := by
          calc ∫ ω, ZM ω * Real.exp (s * X n ω) ∂P
              ≤ ∫ ω, (ZM ω + s * (ZM ω * X n ω) + G ω) ∂P :=
                integral_mono hZM_exp_int hdom_int hpt_bd
            _ = (∫ ω, ZM ω ∂P) + s * (∫ ω, ZM ω * X n ω ∂P) + ∫ ω, G ω ∂P := by
                rw [integral_add hsum1 hG_int, integral_add hZM_int (hZM_Xn_int.const_mul s),
                  integral_const_mul]
            _ ≤ (∫ ω, ZM ω ∂P) + 0 + 2 * s ^ 2 * b ^ 2 * ∫ ω, ZM ω ∂P := by
                rw [hZM_Xn_zero, mul_zero]; linarith
            _ = (1 + 2 * s ^ 2 * b ^ 2) * ∫ ω, ZM ω ∂P := by ring
        have hexp_ge : 1 + 2 * s ^ 2 * b ^ 2 ≤ Real.exp (2 * s ^ 2 * b ^ 2) := by
          linarith [Real.add_one_le_exp (2 * s ^ 2 * b ^ 2)]
        exact le_trans h1 (mul_le_mul_of_nonneg_right hexp_ge hZM_int_nn)
      have hrew : (fun ω => Real.exp (s * ∑ i ∈ Finset.range (n + 1), X i ω)) =
          fun ω => Z ω * Real.exp (s * X n ω) := by
        ext ω; rw [Finset.sum_range_succ, mul_add, Real.exp_add]
      have hsup : (fun ω => ENNReal.ofReal (Z ω * Real.exp (s * X n ω))) =
          fun ω => ⨆ M : ℕ, ENNReal.ofReal (min (Z ω) (M : ℝ) * Real.exp (s * X n ω)) := by
        ext ω
        refine le_antisymm ?_ (iSup_le fun M => ENNReal.ofReal_le_ofReal
          (mul_le_mul_of_nonneg_right (min_le_left _ _) (Real.exp_pos _).le))
        obtain ⟨M, hM⟩ := exists_nat_ge (Z ω)
        refine le_iSup_of_le M ?_
        rw [min_eq_left hM]
      have hmono_seq : Monotone (fun M : ℕ => fun ω => ENNReal.ofReal (min (Z ω) (M : ℝ) * Real.exp (s * X n ω))) := by
        intro M₁ M₂ hM ω
        refine ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right ?_ (Real.exp_pos _).le)
        exact min_le_min_left (Z ω) (Nat.cast_le.mpr hM)
      have hlint_le : ∫⁻ ω, ENNReal.ofReal (Z ω * Real.exp (s * X n ω)) ∂P ≤
          ENNReal.ofReal (Real.exp (2 * ((n + 1 : ℕ) : ℝ) * s ^ 2 * b ^ 2)) := by
        rw [hsup, lintegral_iSup (f := fun M ω => ENNReal.ofReal (min (Z ω) (M : ℝ) * Real.exp (s * X n ω)))
          (fun M => ((hZ_meas.min measurable_const).mul
            (Real.continuous_exp.measurable.comp (measurable_const.mul hXn_meas))).ennreal_ofReal) hmono_seq]
        refine iSup_le fun M => ?_
        rw [← ofReal_integral_eq_lintegral_ofReal (htrunc M).1
          (Filter.Eventually.of_forall fun ω => mul_nonneg (le_min (Real.exp_pos _).le (Nat.cast_nonneg M)) (Real.exp_pos _).le)]
        refine ENNReal.ofReal_le_ofReal ?_
        have hZM_le_Z : ∫ ω, min (Z ω) (M : ℝ) ∂P ≤ ∫ ω, Z ω ∂P := by
          refine integral_mono ?_ hZ_int fun ω => min_le_left _ _
          refine Integrable.of_bound (hZ_meas.min measurable_const).aestronglyMeasurable (M : ℝ)
            (Filter.Eventually.of_forall fun ω => by
              rw [Real.norm_eq_abs, abs_of_nonneg (le_min (Real.exp_pos _).le (Nat.cast_nonneg M))]
              exact min_le_right _ _)
        calc ∫ ω, min (Z ω) (M : ℝ) * Real.exp (s * X n ω) ∂P
            ≤ Real.exp (2 * s ^ 2 * b ^ 2) * ∫ ω, min (Z ω) (M : ℝ) ∂P := (htrunc M).2
          _ ≤ Real.exp (2 * s ^ 2 * b ^ 2) * ∫ ω, Z ω ∂P :=
              mul_le_mul_of_nonneg_left hZM_le_Z (Real.exp_pos _).le
          _ ≤ Real.exp (2 * s ^ 2 * b ^ 2) * Real.exp (2 * (n : ℝ) * s ^ 2 * b ^ 2) :=
              mul_le_mul_of_nonneg_left hih (Real.exp_pos _).le
          _ = Real.exp (2 * ((n + 1 : ℕ) : ℝ) * s ^ 2 * b ^ 2) := by
              rw [← Real.exp_add]; congr 1; push_cast; ring
      have hint_next : Integrable (fun ω => Z ω * Real.exp (s * X n ω)) P := by
        refine ⟨(hZ_meas.mul (Real.continuous_exp.measurable.comp (measurable_const.mul hXn_meas))).aestronglyMeasurable, ?_⟩
        have heq : (fun ω => ‖Z ω * Real.exp (s * X n ω)‖ₑ) =
            fun ω => ENNReal.ofReal (Z ω * Real.exp (s * X n ω)) := by
          ext ω; rw [Real.enorm_eq_ofReal (mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le)]
        rw [HasFiniteIntegral, heq]
        exact lt_of_le_of_lt hlint_le ENNReal.ofReal_lt_top
      rw [hrew]
      refine ⟨hint_next, ?_⟩
      rw [← ofReal_integral_eq_lintegral_ofReal hint_next
        (Filter.Eventually.of_forall fun ω => mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le)] at hlint_le
      exact (ENNReal.ofReal_le_ofReal_iff (Real.exp_pos _).le).mp hlint_le

/-- Sub-exponential Bernstein two-sided martingale tail inequality:
under conditional moments `E[|X_i|^k | ℱ_i] ≤ k! b^k` (`k ≥ 2`) and `E[X_i | ℱ_i] = 0`,
`P(|∑_{i<n} X_i| ≥ 4 b (√(n u) + u)) ≤ 2 exp(-u)`. -/
theorem bernstein_subexp_martingale (ℱ : ℕ → MeasurableSpace Ω)
    (hmono : ∀ i, ℱ i ≤ ℱ (i + 1)) (hle : ∀ i, ℱ i ≤ mΩ)
    (X : ℕ → Ω → ℝ) (hmeas : ∀ i, @Measurable Ω ℝ (ℱ (i + 1)) _ (X i))
    {b : ℝ} (hb : 0 < b)
    (hX_int : ∀ i, Integrable (X i) P)
    (hzero : ∀ i, P[X i | ℱ i] =ᵐ[P] 0)
    (hmom : ∀ i (k : ℕ), 2 ≤ k →
      Integrable (fun ω => |X i ω| ^ k) P ∧
      P[fun ω => |X i ω| ^ k | ℱ i] ≤ᵐ[P] fun _ => (Nat.factorial k : ℝ) * b ^ k)
    (n : ℕ) {u : ℝ} (hu : 0 ≤ u) :
    (P {ω | 4 * b * (Real.sqrt ((n : ℝ) * u) + u) ≤ |∑ i ∈ Finset.range n, X i ω|}).toReal ≤
      2 * Real.exp (-u) := by
  set t := 4 * b * (Real.sqrt ((n : ℝ) * u) + u)
  have hone : ∀ (Y : ℕ → Ω → ℝ),
      (∀ i, @Measurable Ω ℝ (ℱ (i + 1)) _ (Y i)) →
      (∀ i, Integrable (Y i) P) →
      (∀ i, P[Y i | ℱ i] =ᵐ[P] 0) →
      (∀ i (k : ℕ), 2 ≤ k →
        Integrable (fun ω => |Y i ω| ^ k) P ∧
        P[fun ω => |Y i ω| ^ k | ℱ i] ≤ᵐ[P] fun _ => (Nat.factorial k : ℝ) * b ^ k) →
      (P {ω | t ≤ ∑ i ∈ Finset.range n, Y i ω}).toReal ≤ Real.exp (-u) := by
    intro Y hYm hYint hY0 hYmom
    by_cases hn0 : n = 0
    · by_cases hu0 : u = 0
      · subst hu0
        have : (P {ω | t ≤ ∑ i ∈ Finset.range n, Y i ω}).toReal ≤ 1 := by
          simpa using ENNReal.toReal_mono (measure_ne_top P _) (measure_mono (Set.subset_univ _))
        simpa using this
      · have hu_pos : 0 < u := lt_of_le_of_ne hu (Ne.symm hu0)
        have ht_pos : 0 < t := by dsimp [t]; positivity
        have hempty : {ω | t ≤ ∑ i ∈ Finset.range n, Y i ω} = ∅ := by
          ext ω; simp [hn0]; linarith
        rw [hempty, measure_empty, ENNReal.toReal_zero]
        exact (Real.exp_pos _).le
    · have hn_pos : (0 : ℝ) < n := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn0)
      set s := min 1 (Real.sqrt (u / (n : ℝ))) / (2 * b)
      have hs_nn : 0 ≤ s := div_nonneg (le_min zero_le_one (Real.sqrt_nonneg _)) (by positivity)
      have hs_bd : |s| * b ≤ 1 / 2 := by
        rw [abs_of_nonneg hs_nn]
        dsimp [s]
        have h1 : min 1 (Real.sqrt (u / (n : ℝ))) ≤ 1 := min_le_left _ _
        have : min 1 (Real.sqrt (u / (n : ℝ))) / (2 * b) * b = min 1 (Real.sqrt (u / (n : ℝ))) / 2 := by
          field_simp [hb.ne']
        linarith
      obtain ⟨hY_exp_int, hmgf⟩ := bernstein_subexp_mgf_le ℱ hmono hle Y hYm hb hYint hY0 hYmom hs_bd n
      have hmark := mul_meas_ge_le_integral_of_nonneg
        (μ := P) (f := fun ω => Real.exp (s * ∑ i ∈ Finset.range n, Y i ω))
        (Filter.Eventually.of_forall fun _ => (Real.exp_pos _).le) hY_exp_int (Real.exp (s * t))
      have hsub : {ω | t ≤ ∑ i ∈ Finset.range n, Y i ω} ⊆
          {ω | Real.exp (s * t) ≤ Real.exp (s * ∑ i ∈ Finset.range n, Y i ω)} := by
        intro ω hω
        simp only [mem_ofPred_eq] at hω ⊢
        exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hω hs_nn)
      have hmeas_le := ENNReal.toReal_mono (measure_ne_top P _) (measure_mono hsub)
      have hdiv : (P {ω | Real.exp (s * t) ≤ Real.exp (s * ∑ i ∈ Finset.range n, Y i ω)}).toReal ≤
          Real.exp (2 * (n : ℝ) * s ^ 2 * b ^ 2) / Real.exp (s * t) := by
        rw [le_div_iff₀' (Real.exp_pos _)]
        exact le_trans hmark hmgf
      have hexp_le : 2 * (n : ℝ) * s ^ 2 * b ^ 2 - s * t ≤ -u := by
        rcases le_total 1 (Real.sqrt (u / (n : ℝ))) with hcase | hcase
        · have hs_eq : s = 1 / (2 * b) := by dsimp [s]; rw [min_eq_left hcase]
          have hu_ge_n : (n : ℝ) ≤ u := by
            have hsq : (1 : ℝ) ^ 2 ≤ (Real.sqrt (u / (n : ℝ))) ^ 2 :=
              pow_le_pow_left₀ zero_le_one hcase 2
            rw [Real.sq_sqrt (div_nonneg hu hn_pos.le), one_pow] at hsq
            exact (one_le_div hn_pos).mp hsq
          rw [hs_eq]
          have h1 : 2 * (n : ℝ) * (1 / (2 * b)) ^ 2 * b ^ 2 = (n : ℝ) / 2 := by
            field_simp [hb.ne']
          have h2 : (1 / (2 * b)) * t = 2 * (Real.sqrt ((n : ℝ) * u) + u) := by
            dsimp [t]; field_simp [hb.ne']; ring
          have hsq_nn : 0 ≤ Real.sqrt ((n : ℝ) * u) := Real.sqrt_nonneg _
          linarith
        · have hs_eq : s = Real.sqrt (u / (n : ℝ)) / (2 * b) := by dsimp [s]; rw [min_eq_right hcase]
          rw [hs_eq]
          have h1 : 2 * (n : ℝ) * (Real.sqrt (u / (n : ℝ)) / (2 * b)) ^ 2 * b ^ 2 = u / 2 := by
            rw [div_pow, Real.sq_sqrt (div_nonneg hu hn_pos.le)]
            field_simp [hb.ne', hn_pos.ne']
          have hprod : Real.sqrt (u / (n : ℝ)) * Real.sqrt ((n : ℝ) * u) = u := by
            rw [← Real.sqrt_mul (div_nonneg hu hn_pos.le)]
            have : u / (n : ℝ) * ((n : ℝ) * u) = u ^ 2 := by field_simp [hn_pos.ne']
            rw [this, Real.sqrt_sq hu]
          have h2 : Real.sqrt (u / (n : ℝ)) / (2 * b) * t =
              2 * u + 2 * Real.sqrt (u / (n : ℝ)) * u := by
            dsimp [t]
            have : Real.sqrt (u / (n : ℝ)) / (2 * b) * (4 * b * (Real.sqrt ((n : ℝ) * u) + u)) =
                2 * (Real.sqrt (u / (n : ℝ)) * Real.sqrt ((n : ℝ) * u)) + 2 * Real.sqrt (u / (n : ℝ)) * u := by
              field_simp [hb.ne']; ring
            rw [this, hprod]
          have hnn : 0 ≤ 2 * Real.sqrt (u / (n : ℝ)) * u := by positivity
          linarith
      calc (P {ω | t ≤ ∑ i ∈ Finset.range n, Y i ω}).toReal
          ≤ Real.exp (2 * (n : ℝ) * s ^ 2 * b ^ 2) / Real.exp (s * t) := le_trans hmeas_le hdiv
        _ = Real.exp (2 * (n : ℝ) * s ^ 2 * b ^ 2 - s * t) := (Real.exp_sub _ _).symm
        _ ≤ Real.exp (-u) := Real.exp_le_exp.mpr hexp_le
  have hneg_zero : ∀ i, P[fun ω => -X i ω | ℱ i] =ᵐ[P] 0 := fun i => by
    have h1 := condExp_neg (X i) (ℱ i) (μ := P)
    filter_upwards [h1, hzero i] with ω hω1 hω2
    simp only [Pi.neg_apply, Pi.zero_apply] at hω1 hω2 ⊢
    change P[-X i | ℱ i] ω = 0
    rw [hω1, hω2, neg_zero]
  have hunion : {ω | t ≤ |∑ i ∈ Finset.range n, X i ω|} ⊆
      {ω | t ≤ ∑ i ∈ Finset.range n, X i ω} ∪ {ω | t ≤ ∑ i ∈ Finset.range n, (-X i ω)} := by
    intro ω hω
    simp only [mem_ofPred_eq, mem_union, Finset.sum_neg_distrib] at hω ⊢
    rcases le_abs.mp hω with h | h
    · exact Or.inl h
    · exact Or.inr h
  calc (P {ω | t ≤ |∑ i ∈ Finset.range n, X i ω|}).toReal
      ≤ (P ({ω | t ≤ ∑ i ∈ Finset.range n, X i ω} ∪
            {ω | t ≤ ∑ i ∈ Finset.range n, (-X i ω)})).toReal :=
        ENNReal.toReal_mono (measure_ne_top P _) (measure_mono hunion)
    _ ≤ (P {ω | t ≤ ∑ i ∈ Finset.range n, X i ω} +
          P {ω | t ≤ ∑ i ∈ Finset.range n, (-X i ω)}).toReal :=
        ENNReal.toReal_mono (ENNReal.add_ne_top.mpr ⟨measure_ne_top P _, measure_ne_top P _⟩)
          (measure_union_le _ _)
    _ = (P {ω | t ≤ ∑ i ∈ Finset.range n, X i ω}).toReal +
          (P {ω | t ≤ ∑ i ∈ Finset.range n, (-X i ω)}).toReal :=
        ENNReal.toReal_add (measure_ne_top P _) (measure_ne_top P _)
    _ ≤ Real.exp (-u) + Real.exp (-u) :=
        add_le_add (hone X hmeas hX_int hzero hmom)
          (hone (fun i ω => -X i ω) (fun i => (hmeas i).neg) (fun i => (hX_int i).neg) hneg_zero
            (fun i k hk => by simpa [abs_neg] using hmom i k hk))
    _ = 2 * Real.exp (-u) := by ring

end MartingaleConcentration

section PackingNet

/-- Volume packing bound: any subset `S ⊆ closedBall 0 b` in `ℝ^d` (`b ≥ 0`, `ε > 0`) admits a
finite `ε`-net `N ⊆ S` of cardinality at most `(1 + 2 b / ε)^d`. -/
theorem exists_eps_net_of_subset_closedBall {d : ℕ} {S : Set (EuclideanSpace ℝ (Fin d))}
    {b ε : ℝ} (hb : 0 ≤ b) (hε : 0 < ε)
    (hS : S ⊆ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) b) :
    ∃ N : Finset (EuclideanSpace ℝ (Fin d)),
      (↑N : Set (EuclideanSpace ℝ (Fin d))) ⊆ S ∧
      (∀ x ∈ S, ∃ y ∈ N, ‖x - y‖ ≤ ε) ∧
      (N.card : ℝ) ≤ (1 + 2 * b / ε) ^ d := by
  let IsSep : Finset (EuclideanSpace ℝ (Fin d)) → Prop := fun N =>
    (↑N : Set (EuclideanSpace ℝ (Fin d))) ⊆ S ∧
    ∀ x ∈ N, ∀ y ∈ N, x ≠ y → ε < ‖x - y‖
  have hpack : ∀ N : Finset (EuclideanSpace ℝ (Fin d)), IsSep N →
      (N.card : ℝ) ≤ (1 + 2 * b / ε) ^ d := by
    intro N ⟨hNS, hsep⟩
    have hdisj : Set.PairwiseDisjoint (↑N : Set (EuclideanSpace ℝ (Fin d)))
        (fun y => Metric.ball y (ε / 2)) := by
      intro x hx y hy hne
      rw [Function.onFun, Set.disjoint_left]
      intro z hzx hzy
      have h1 : ‖z - x‖ < ε / 2 := by simpa [Metric.mem_ball, dist_eq_norm] using hzx
      have h2 : ‖z - y‖ < ε / 2 := by simpa [Metric.mem_ball, dist_eq_norm] using hzy
      have htri : ‖x - y‖ ≤ ‖z - x‖ + ‖z - y‖ := by
        have heq : x - y = -(z - x) + (z - y) := by abel
        rw [heq]; calc ‖-(z - x) + (z - y)‖ ≤ ‖-(z - x)‖ + ‖z - y‖ := norm_add_le _ _
          _ = ‖z - x‖ + ‖z - y‖ := by rw [norm_neg]
      have hgt := hsep x hx y hy hne
      linarith
    have hsub : (⋃ y ∈ (↑N : Set (EuclideanSpace ℝ (Fin d))), Metric.ball y (ε / 2)) ⊆
        Metric.ball (0 : EuclideanSpace ℝ (Fin d)) (b + ε / 2) := by
      intro z hz
      simp only [Set.mem_iUnion, Metric.mem_ball, dist_eq_norm, sub_zero] at hz ⊢
      obtain ⟨y, hyN, hzy⟩ := hz
      have hyb : ‖y‖ ≤ b := by
        have := hS (hNS hyN)
        simpa [Metric.mem_closedBall, dist_zero_right] using this
      have htri : ‖z‖ ≤ ‖z - y‖ + ‖y‖ := by
        have heq : z = (z - y) + y := by abel
        conv_lhs => rw [heq]
        exact norm_add_le _ _
      linarith
    have hvol_le : volume (⋃ y ∈ N, Metric.ball y (ε / 2)) ≤
        volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) (b + ε / 2)) :=
      measure_mono (by simpa using hsub)
    rw [measure_biUnion_finset hdisj (fun _ _ => Metric.isOpen_ball.measurableSet)] at hvol_le
    have hball_eq : ∀ y : EuclideanSpace ℝ (Fin d),
        volume (Metric.ball y (ε / 2)) =
          ENNReal.ofReal ((ε / 2) ^ d) * volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1) := by
      intro y
      have h := Measure.addHaar_ball_of_pos (μ := (volume : Measure (EuclideanSpace ℝ (Fin d))))
        (x := y) (by positivity : (0 : ℝ) < ε / 2)
      simp only [finrank_euclideanSpace_fin] at h
      exact h
    have hbig : volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) (b + ε / 2)) =
        ENNReal.ofReal ((b + ε / 2) ^ d) * volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1) := by
      have h := Measure.addHaar_ball_of_pos (μ := (volume : Measure (EuclideanSpace ℝ (Fin d))))
        (x := 0) (by positivity : (0 : ℝ) < b + ε / 2)
      simp only [finrank_euclideanSpace_fin] at h
      exact h
    simp_rw [hball_eq] at hvol_le
    rw [Finset.sum_const, nsmul_eq_mul, hbig] at hvol_le
    have hB1_pos : (0 : ℝ≥0∞) < volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1) :=
      Metric.measure_ball_pos volume 0 zero_lt_one
    have hB1_lt : volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1) < ⊤ :=
      measure_ball_lt_top
    have htoReal := ENNReal.toReal_mono (ENNReal.mul_ne_top ENNReal.ofReal_ne_top hB1_lt.ne) hvol_le
    rw [ENNReal.toReal_mul, ENNReal.toReal_mul, ENNReal.toReal_mul, ENNReal.toReal_natCast,
      ENNReal.toReal_ofReal (by positivity), ENNReal.toReal_ofReal (by positivity)] at htoReal
    have hB1_real_pos : 0 < (volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1)).toReal :=
      ENNReal.toReal_pos hB1_pos.ne' hB1_lt.ne
    have hle1 : (N.card : ℝ) * (ε / 2) ^ d ≤ (b + ε / 2) ^ d := by
      have h1 : ((N.card : ℝ) * (ε / 2) ^ d) * (volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1)).toReal ≤
          (b + ε / 2) ^ d * (volume (Metric.ball (0 : EuclideanSpace ℝ (Fin d)) 1)).toReal := by
        linarith
      exact le_of_mul_le_mul_right h1 hB1_real_pos
    have hdiv := (le_div_iff₀ (by positivity : 0 < (ε / 2) ^ d)).mpr hle1
    have hrhs : (b + ε / 2) ^ d / (ε / 2) ^ d = (1 + 2 * b / ε) ^ d := by
      rw [← div_pow]
      congr 1; field_simp [hε.ne']; ring
    linarith
  let M : ℕ := Nat.floor ((1 + 2 * b / ε) ^ d)
  let Pcard : ℕ → Prop := fun k => ∃ N : Finset (EuclideanSpace ℝ (Fin d)), IsSep N ∧ N.card = k
  classical
  have hP0 : Pcard 0 := ⟨∅, ⟨by simp, by simp⟩, by simp⟩
  let k_max := Nat.findGreatest Pcard M
  have hk_max : Pcard k_max := Nat.findGreatest_spec (Nat.zero_le M) hP0
  obtain ⟨N, hN_sep, hN_card⟩ := hk_max
  refine ⟨N, hN_sep.1, ?_, hpack N hN_sep⟩
  intro x hx
  by_contra hfar
  push Not at hfar
  have hx_not : x ∉ N := fun hxN => by
    have := hfar x hxN
    simp at this
    linarith
  let N' := insert x N
  have hN'_sep : IsSep N' := by
    refine ⟨by intro z hz; simp only [N', Finset.coe_insert, Set.mem_insert_iff] at hz; rcases hz with rfl | h; exact hx; exact hN_sep.1 h, ?_⟩
    intro u hu v hv huv
    simp only [N', Finset.mem_insert] at hu hv
    rcases hu with rfl | hu <;> rcases hv with rfl | hv
    · exact absurd rfl huv
    · exact hfar v hv
    · rw [norm_sub_rev]; exact hfar u hu
    · exact hN_sep.2 u hu v hv huv
  have hN'_card : N'.card = k_max + 1 := by
    rw [Finset.card_insert_of_notMem hx_not, hN_card]
  have hN'_le_M : k_max + 1 ≤ M := by
    have h1 := hpack N' hN'_sep
    rw [hN'_card] at h1
    exact Nat.le_floor h1
  have hle_kmax : k_max + 1 ≤ k_max :=
    Nat.le_findGreatest hN'_le_M ⟨N', hN'_sep, hN'_card⟩
  omega

end PackingNet

section StochasticModelBridge

open Classical in
/-- Mean loss `f(x) = E_{θ ~ D}[ℓ_θ(x)]` on `UnitBall d` (zero-extended outside for global measurability). -/
noncomputable def meanLoss {d : ℕ} (D : LossLaw d) (x : EuclideanSpace ℝ (Fin d)) : ℝ :=
  letI := D.measSample
  if x ∈ UnitBall d then ∫ θ, D.loss θ x ∂D.law else 0

variable {d T : ℕ}

lemma meanLoss_eq_of_mem (D : LossLaw d) {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ UnitBall d) :
    meanLoss D x = letI := D.measSample; ∫ θ, D.loss θ x ∂D.law := by
  simp [meanLoss, hx]

lemma integrable_loss_of_mem (D : LossLaw d) {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ UnitBall d) :
    letI := D.measSample
    Integrable (fun θ => D.loss θ x) D.law := by
  let _ := D.measSample
  have : IsProbabilityMeasure D.law := D.isProb
  have hm : Measurable (fun θ => D.loss θ x) :=
    D.loss_measurable.comp (measurable_id.prodMk measurable_const)
  refine Integrable.of_bound hm.aestronglyMeasurable 1 (Filter.Eventually.of_forall fun θ => ?_)
  have hbd := D.loss_range θ x hx
  rw [Real.norm_eq_abs, abs_of_nonneg hbd.1]; exact hbd.2

lemma isConvexBoundedLoss_meanLoss (D : LossLaw d) : IsConvexBoundedLoss (meanLoss D) := by
  classical
  let _ := D.measSample
  have : IsProbabilityMeasure D.law := D.isProb
  have hmeas_zeroExt : Measurable (fun p : D.Sample × EuclideanSpace ℝ (Fin d) =>
      if p.2 ∈ UnitBall d then D.loss p.1 p.2 else 0) :=
    Measurable.ite (Metric.isClosed_closedBall.measurableSet.preimage measurable_snd)
      D.loss_measurable measurable_const
  have hmeas_int : Measurable (fun x : EuclideanSpace ℝ (Fin d) =>
      ∫ θ, (if x ∈ UnitBall d then D.loss θ x else 0) ∂D.law) :=
    hmeas_zeroExt.stronglyMeasurable.integral_prod_left.measurable
  have hmean_eq : meanLoss D = fun x => ∫ θ, (if x ∈ UnitBall d then D.loss θ x else 0) ∂D.law := by
    ext x
    by_cases hx : x ∈ UnitBall d
    · simp [meanLoss, hx]
    · simp [meanLoss, hx]
  refine ⟨by rw [hmean_eq]; exact hmeas_int, ?_, ?_⟩
  · refine ⟨convex_unitBall, fun x hx y hy a b ha hb hab => ?_⟩
    have hxy : a • x + b • y ∈ UnitBall d := convex_unitBall hx hy ha hb hab
    simp only [smul_eq_mul, meanLoss_eq_of_mem D hx, meanLoss_eq_of_mem D hy, meanLoss_eq_of_mem D hxy]
    rw [← integral_const_mul, ← integral_const_mul,
      ← integral_add ((integrable_loss_of_mem D hx).const_mul a) ((integrable_loss_of_mem D hy).const_mul b)]
    refine integral_mono (integrable_loss_of_mem D hxy)
      (((integrable_loss_of_mem D hx).const_mul a).add ((integrable_loss_of_mem D hy).const_mul b)) fun θ => ?_
    simpa [smul_eq_mul] using (D.loss_convex θ).2 hx hy ha hb hab
  · intro x hx
    rw [meanLoss_eq_of_mem D hx]
    constructor
    · exact integral_nonneg_of_ae (Filter.Eventually.of_forall fun θ => by
        dsimp only [Pi.zero_apply]; exact (D.loss_range θ x hx).1)
    · calc ∫ θ, D.loss θ x ∂D.law
          ≤ ∫ _θ, (1 : ℝ) ∂D.law := integral_mono (integrable_loss_of_mem D hx) (integrable_const _)
            fun θ => (D.loss_range θ x hx).2
        _ = 1 := by simp

/-- Convert a `StepPolicy d T` into a standard `Policy d T` whose seed packages all per-round
pre-query coins `C` and post-observation coins `U`. -/
noncomputable def StepPolicy.toPolicy (π : StepPolicy d T) : Policy d T where
  Seed := (∀ t : Fin T, π.PreCoin t) × (∀ t : Fin T, π.PostCoin t)
  measSeed := @Prod.instMeasurableSpace _ _ (@MeasurableSpace.pi _ _ π.measPre)
    (@MeasurableSpace.pi _ _ π.measPost)
  seedLaw :=
    letI := π.measPre
    letI := π.measPost
    (Measure.pi π.preLaw).prod (Measure.pi π.postLaw)
  isProb := by
    let _ := π.measPre
    let _ := π.measPost
    have : ∀ t, IsProbabilityMeasure (π.preLaw t) := π.preIsProb
    have : ∀ t, IsProbabilityMeasure (π.postLaw t) := π.postIsProb
    infer_instance
  choose := fun t s h =>
    π.stepChoose t (fun i =>
      let ti : Fin T := ⟨i.1, Nat.lt_trans i.2 t.2⟩
      (s.1 ti, (h i).2, s.2 ti)) (s.1 t)
  choose_mem := fun t s h => π.stepChoose_mem t _ _
  choose_measurable := fun t => by
    let _ := π.measPre
    let _ := π.measPost
    let _ : ∀ i : Fin t.1, MeasurableSpace
        (π.PreCoin ⟨i.1, Nat.lt_trans i.2 t.2⟩ × ℝ × π.PostCoin ⟨i.1, Nat.lt_trans i.2 t.2⟩) :=
      fun i =>
        @Prod.instMeasurableSpace _ _ (π.measPre ⟨i.1, Nat.lt_trans i.2 t.2⟩)
          (@Prod.instMeasurableSpace _ _ inferInstance (π.measPost ⟨i.1, Nat.lt_trans i.2 t.2⟩))
    have hmap : Measurable (fun p :
        ((∀ s : Fin T, π.PreCoin s) × (∀ s : Fin T, π.PostCoin s)) ×
          (Fin t.1 → EuclideanSpace ℝ (Fin d) × ℝ) =>
        ((fun i : Fin t.1 =>
          let ti : Fin T := ⟨i.1, Nat.lt_trans i.2 t.2⟩
          (p.1.1 ti, (p.2 i).2, p.1.2 ti)), p.1.1 t)) := by
      refine (measurable_pi_iff.mpr fun i => ?_).prodMk
        ((measurable_pi_apply (X := fun s : Fin T => π.PreCoin s) t).comp (measurable_fst.comp measurable_fst))
      let ti : Fin T := ⟨i.1, Nat.lt_trans i.2 t.2⟩
      exact ((measurable_pi_apply (X := fun s : Fin T => π.PreCoin s) ti).comp (measurable_fst.comp measurable_fst)).prodMk
        ((measurable_snd.comp ((measurable_pi_apply i).comp measurable_snd)).prodMk
          ((measurable_pi_apply (X := fun s : Fin T => π.PostCoin s) ti).comp (measurable_snd.comp measurable_fst)))
    exact (π.stepChoose_measurable t).comp hmap

/-- Realized actions of `π.toPolicy` on any loss sequence `f` agree with `stepAction π`. -/
lemma playAction_toPolicy_eq (π : StepPolicy d T)
    (f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (C : ∀ t : Fin T, π.PreCoin t) (U : ∀ t : Fin T, π.PostCoin t) :
    ∀ t : Fin T,
      playAction π.toPolicy f (C, U) t =
        stepAction π C U (fun s => f s (playAction π.toPolicy f (C, U) s)) t := by
  intro t
  have h1 := playAction_eq π.toPolicy f (C, U) t
  rw [h1]
  dsimp only [StepPolicy.toPolicy, stepAction]
  refine congrArg (fun h => π.stepChoose t h (C t)) (funext fun i => ?_)
  simp only [Prod.mk.injEq, true_and, and_true]
  have hobs := congrArg Prod.snd (playPrefix_eq_of_lt π.toPolicy f (C, U) t.1 T (Nat.le_of_lt t.2) le_rfl i)
  exact hobs.symm.trans (playObs_eq π.toPolicy f (C, U) ⟨i.1, Nat.lt_trans i.2 t.2⟩)

/-- Helper: finite-prefix projection of `((C, U), θ)` up to `k` rounds for the filtration of `lossLawRun`. -/
def lossRunFiltProj (π : StepPolicy d T) (D : LossLaw d) (t : Fin T)
    (p : ((∀ s : Fin T, π.PreCoin s) × (∀ s : Fin T, π.PostCoin s)) × (Fin T → D.Sample)) :
    (∀ i : Fin (t.1 + 1), π.PreCoin ⟨i.1, Nat.lt_of_le_of_lt (Nat.le_of_lt_succ i.2) t.2⟩) ×
    (∀ i : Fin t.1, π.PostCoin ⟨i.1, Nat.lt_trans i.2 t.2⟩) ×
    (Fin t.1 → D.Sample) :=
  (fun i => p.1.1 ⟨i.1, Nat.lt_of_le_of_lt (Nat.le_of_lt_succ i.2) t.2⟩,
   fun i => p.1.2 ⟨i.1, Nat.lt_trans i.2 t.2⟩,
   fun i => p.2 ⟨i.1, Nat.lt_trans i.2 t.2⟩)

/-- Canonical `ScalarOracleRun π (meanLoss D)` induced by an i.i.d. `LossLaw d`. -/
noncomputable def lossLawRun (π : StepPolicy d T) (D : LossLaw d) :
    ScalarOracleRun π (meanLoss D) := by
  letI := π.measPre
  letI := π.measPost
  letI := D.measSample
  haveI : ∀ t, IsProbabilityMeasure (π.preLaw t) := π.preIsProb
  haveI : ∀ t, IsProbabilityMeasure (π.postLaw t) := π.postIsProb
  haveI : IsProbabilityMeasure D.law := D.isProb
  let Ω0 := ((∀ s : Fin T, π.PreCoin s) × (∀ s : Fin T, π.PostCoin s)) × (Fin T → D.Sample)
  let P0 : Measure Ω0 :=
    ((Measure.pi π.preLaw).prod (Measure.pi π.postLaw)).prod (Measure.pi fun _ : Fin T => D.law)
  haveI : IsProbabilityMeasure P0 := inferInstance
  -- Define `filt t` as comap of `lossRunFiltProj π D t`.
  let filt0 : Fin T → MeasurableSpace Ω0 := fun t =>
    MeasurableSpace.comap (lossRunFiltProj π D t) inferInstance
  have hproj_meas : ∀ t : Fin T, Measurable (lossRunFiltProj π D t) := fun t => by
    unfold lossRunFiltProj
    refine (measurable_pi_iff.mpr fun i =>
        (measurable_pi_apply _).comp (measurable_fst.comp measurable_fst)).prodMk
      ((measurable_pi_iff.mpr fun i =>
        (measurable_pi_apply _).comp (measurable_snd.comp measurable_fst)).prodMk
      (measurable_pi_iff.mpr fun i =>
        (measurable_pi_apply _).comp measurable_snd))
  have hfilt_le : ∀ t, filt0 t ≤ (inferInstance : MeasurableSpace Ω0) := fun t =>
    Measurable.comap_le (hproj_meas t)
  have hfilt_mono : ∀ ⦃t₁ t₂ : Fin T⦄, t₁ ≤ t₂ → filt0 t₁ ≤ filt0 t₂ := by
    intro t₁ t₂ hle
    let restrict :
        ((∀ i : Fin (t₂.1 + 1), π.PreCoin ⟨i.1, Nat.lt_of_le_of_lt (Nat.le_of_lt_succ i.2) t₂.2⟩) ×
         (∀ i : Fin t₂.1, π.PostCoin ⟨i.1, Nat.lt_trans i.2 t₂.2⟩) ×
         (Fin t₂.1 → D.Sample)) → _ := fun q =>
      (fun i : Fin (t₁.1 + 1) => q.1 ⟨i.1, Nat.lt_of_lt_of_le i.2 (Nat.add_le_add_right hle 1)⟩,
       fun i : Fin t₁.1 => q.2.1 ⟨i.1, Nat.lt_of_lt_of_le i.2 hle⟩,
       fun i : Fin t₁.1 => q.2.2 ⟨i.1, Nat.lt_of_lt_of_le i.2 hle⟩)
    have hrm : Measurable restrict :=
      (measurable_pi_iff.mpr fun i => (measurable_pi_apply _).comp measurable_fst).prodMk
        ((measurable_pi_iff.mpr fun i => (measurable_pi_apply _).comp (measurable_fst.comp measurable_snd)).prodMk
        (measurable_pi_iff.mpr fun i => (measurable_pi_apply _).comp (measurable_snd.comp measurable_snd)))
    have hcomp : lossRunFiltProj π D t₁ = restrict ∘ lossRunFiltProj π D t₂ := rfl
    rw [show filt0 t₁ = MeasurableSpace.comap (restrict ∘ lossRunFiltProj π D t₂) inferInstance from
      congrArg (fun f => MeasurableSpace.comap f inferInstance) hcomp, ← MeasurableSpace.comap_comp]
    exact MeasurableSpace.comap_mono (Measurable.comap_le hrm)
  -- Realized actions and observations via `playPrefix π.toPolicy`.
  let Y_act : Fin T → Ω0 → EuclideanSpace ℝ (Fin d) := fun t p =>
    playAction π.toPolicy (fun s => D.loss (p.2 s)) p.1 t
  let obs0 : Fin T → Ω0 → ℝ := fun t p => D.loss (p.2 t) (Y_act t p)
  -- Helper: `playPrefix` up to `n ≤ T` only depends on `(C_{<n}, U_{<n}, θ_{<n})`, hence is measurable w.r.t.
  -- `C_{≤t}, U_{<t}, θ_{<t}` (`filt0 t`) when `n ≤ t.1`!
  have hpref_meas : ∀ (n : ℕ) (hn : n ≤ T),
      let m_lt : MeasurableSpace Ω0 :=
        MeasurableSpace.comap (fun p : Ω0 =>
          (fun i : Fin n => p.1.1 ⟨i.1, Nat.lt_of_lt_of_le i.2 hn⟩,
           fun i : Fin n => p.1.2 ⟨i.1, Nat.lt_of_lt_of_le i.2 hn⟩,
           fun i : Fin n => p.2 ⟨i.1, Nat.lt_of_lt_of_le i.2 hn⟩)) inferInstance
      @Measurable Ω0 (Fin n → EuclideanSpace ℝ (Fin d) × ℝ) m_lt inferInstance
        (fun p => playPrefix π.toPolicy (fun s => D.loss (p.2 s)) p.1 n hn) := by
    intro n hn
    induction n with
    | zero =>
        have hconst : (fun p : Ω0 => playPrefix π.toPolicy (fun s => D.loss (p.2 s)) p.1 0 hn) =
            fun _ => Fin.elim0 := funext fun _ => funext fun i => Fin.elim0 i
        rw [hconst]
        exact measurable_const
    | succ k ih =>
        have hk : k ≤ T := Nat.le_of_succ_le hn
        have hk_lt : k < T := hn
        let proj_k : Ω0 → _ := fun p =>
          (fun i : Fin k => p.1.1 ⟨i.1, Nat.lt_of_lt_of_le i.2 hk⟩,
           fun i : Fin k => p.1.2 ⟨i.1, Nat.lt_of_lt_of_le i.2 hk⟩,
           fun i : Fin k => p.2 ⟨i.1, Nat.lt_of_lt_of_le i.2 hk⟩)
        let proj_k1 : Ω0 → _ := fun p =>
          (fun i : Fin (k + 1) => p.1.1 ⟨i.1, Nat.lt_of_lt_of_le i.2 hn⟩,
           fun i : Fin (k + 1) => p.1.2 ⟨i.1, Nat.lt_of_lt_of_le i.2 hn⟩,
           fun i : Fin (k + 1) => p.2 ⟨i.1, Nat.lt_of_lt_of_le i.2 hn⟩)
        let m_k1 : MeasurableSpace Ω0 := MeasurableSpace.comap proj_k1 inferInstance
        have hm_le : MeasurableSpace.comap proj_k inferInstance ≤ m_k1 := by
          let rest :
              ((∀ i : Fin (k + 1), π.PreCoin ⟨i.1, Nat.lt_of_lt_of_le i.2 hn⟩) ×
               (∀ i : Fin (k + 1), π.PostCoin ⟨i.1, Nat.lt_of_lt_of_le i.2 hn⟩) ×
               (Fin (k + 1) → D.Sample)) → _ := fun q =>
            (fun i : Fin k => q.1 ⟨i.1, Nat.lt_succ_of_lt i.2⟩,
             fun i : Fin k => q.2.1 ⟨i.1, Nat.lt_succ_of_lt i.2⟩,
             fun i : Fin k => q.2.2 ⟨i.1, Nat.lt_succ_of_lt i.2⟩)
          have hrm : Measurable rest :=
            (measurable_pi_iff.mpr fun i => (measurable_pi_apply _).comp measurable_fst).prodMk
              ((measurable_pi_iff.mpr fun i => (measurable_pi_apply _).comp (measurable_fst.comp measurable_snd)).prodMk
              (measurable_pi_iff.mpr fun i => (measurable_pi_apply _).comp (measurable_snd.comp measurable_snd)))
          change MeasurableSpace.comap (rest ∘ proj_k1) inferInstance ≤ m_k1
          rw [← MeasurableSpace.comap_comp]
          exact MeasurableSpace.comap_mono (Measurable.comap_le hrm)
        have hprev_m : @Measurable Ω0 (Fin k → EuclideanSpace ℝ (Fin d) × ℝ) m_k1 inferInstance
            (fun p => playPrefix π.toPolicy (fun s => D.loss (p.2 s)) p.1 k hk) :=
          (ih hk).mono hm_le le_rfl
        have hC_m : ∀ (i : Fin (k + 1)),
            @Measurable Ω0 (π.PreCoin ⟨i.1, Nat.lt_of_lt_of_le i.2 hn⟩) m_k1 (π.measPre _)
              (fun p => p.1.1 ⟨i.1, Nat.lt_of_lt_of_le i.2 hn⟩) := fun i =>
          ((measurable_pi_apply i).comp measurable_fst).comp (comap_measurable proj_k1)
        have hU_m : ∀ (i : Fin (k + 1)),
            @Measurable Ω0 (π.PostCoin ⟨i.1, Nat.lt_of_lt_of_le i.2 hn⟩) m_k1 (π.measPost _)
              (fun p => p.1.2 ⟨i.1, Nat.lt_of_lt_of_le i.2 hn⟩) := fun i =>
          ((measurable_pi_apply i).comp (measurable_fst.comp measurable_snd)).comp
            (comap_measurable proj_k1)
        have hθ_m : ∀ (i : Fin (k + 1)),
            @Measurable Ω0 D.Sample m_k1 D.measSample
              (fun p => p.2 ⟨i.1, Nat.lt_of_lt_of_le i.2 hn⟩) := fun i =>
          ((measurable_pi_apply i).comp (measurable_snd.comp measurable_snd)).comp
            (comap_measurable proj_k1)
        let tk : Fin T := ⟨k, hk_lt⟩
        have hy_m : @Measurable Ω0 (EuclideanSpace ℝ (Fin d)) m_k1 inferInstance
            (fun p => π.toPolicy.choose tk p.1 (playPrefix π.toPolicy (fun s => D.loss (p.2 s)) p.1 k hk)) := by
          let _ : ∀ i : Fin tk.1, MeasurableSpace
              (π.PreCoin ⟨i.1, Nat.lt_trans i.2 tk.2⟩ × ℝ × π.PostCoin ⟨i.1, Nat.lt_trans i.2 tk.2⟩) :=
            fun i =>
              @Prod.instMeasurableSpace _ _ (π.measPre ⟨i.1, Nat.lt_trans i.2 tk.2⟩)
                (@Prod.instMeasurableSpace _ _ inferInstance (π.measPost ⟨i.1, Nat.lt_trans i.2 tk.2⟩))
          have harg : @Measurable Ω0 _ m_k1 _ (fun p : Ω0 =>
              ((fun i : Fin k =>
                (p.1.1 ⟨i.1, Nat.lt_trans i.2 hk_lt⟩,
                 (playPrefix π.toPolicy (fun s => D.loss (p.2 s)) p.1 k hk i).2,
                 p.1.2 ⟨i.1, Nat.lt_trans i.2 hk_lt⟩)),
               p.1.1 tk)) := by
            refine (@measurable_pi_iff _ _ _ m_k1 _ _ |>.mpr fun i => ?_).prodMk (hC_m ⟨k, Nat.lt_succ_self k⟩)
            exact (hC_m ⟨i.1, Nat.lt_succ_of_lt i.2⟩).prodMk
              ((measurable_snd.comp ((measurable_pi_apply i).comp hprev_m)).prodMk
                (hU_m ⟨i.1, Nat.lt_succ_of_lt i.2⟩))
          exact (π.stepChoose_measurable tk).comp harg
        have hz_m : @Measurable Ω0 ℝ m_k1 inferInstance
            (fun p => D.loss (p.2 tk)
              (π.toPolicy.choose tk p.1 (playPrefix π.toPolicy (fun s => D.loss (p.2 s)) p.1 k hk))) :=
          D.loss_measurable.comp ((hθ_m ⟨k, Nat.lt_succ_self k⟩).prodMk hy_m)
        refine @measurable_pi_iff _ _ _ m_k1 _ _ |>.mpr fun i => ?_
        simp only [playPrefix]
        by_cases hi : i.1 < k
        · simp only [hi, ↓reduceDIte]
          exact (measurable_pi_apply (⟨i.1, hi⟩ : Fin k)).comp hprev_m
        · simp only [hi, ↓reduceDIte]
          exact hy_m.prodMk hz_m
  -- Measurability of `Y_act t` w.r.t. `filt0 t`!
  have hY_meas_filt : ∀ t : Fin T, @Measurable Ω0 (EuclideanSpace ℝ (Fin d)) (filt0 t) inferInstance (Y_act t) := by
    intro t
    have heq : Y_act t = fun p => π.toPolicy.choose t p.1
        (playPrefix π.toPolicy (fun s => D.loss (p.2 s)) p.1 t.1 t.isLt.le) :=
      funext fun p => playAction_eq π.toPolicy (fun s => D.loss (p.2 s)) p.1 t
    rw [heq]
    let m_lt : MeasurableSpace Ω0 :=
      MeasurableSpace.comap (fun p : Ω0 =>
        (fun i : Fin t.1 => p.1.1 ⟨i.1, Nat.lt_trans i.2 t.2⟩,
         fun i : Fin t.1 => p.1.2 ⟨i.1, Nat.lt_trans i.2 t.2⟩,
         fun i : Fin t.1 => p.2 ⟨i.1, Nat.lt_trans i.2 t.2⟩)) inferInstance
    have hlt_le : m_lt ≤ filt0 t := by
      let rest :
          ((∀ i : Fin (t.1 + 1), π.PreCoin ⟨i.1, Nat.lt_of_le_of_lt (Nat.le_of_lt_succ i.2) t.2⟩) ×
           (∀ i : Fin t.1, π.PostCoin ⟨i.1, Nat.lt_trans i.2 t.2⟩) ×
           (Fin t.1 → D.Sample)) → _ := fun q =>
        (fun i : Fin t.1 => q.1 ⟨i.1, Nat.lt_succ_of_lt i.2⟩, q.2.1, q.2.2)
      have hrm : Measurable rest :=
        (measurable_pi_iff.mpr fun i => (measurable_pi_apply _).comp measurable_fst).prodMk
          ((measurable_fst.comp measurable_snd).prodMk (measurable_snd.comp measurable_snd))
      change MeasurableSpace.comap (rest ∘ lossRunFiltProj π D t) inferInstance ≤ filt0 t
      rw [← MeasurableSpace.comap_comp]
      exact MeasurableSpace.comap_mono (Measurable.comap_le hrm)
    have hprev_m : @Measurable Ω0 (Fin t.1 → EuclideanSpace ℝ (Fin d) × ℝ) (filt0 t) inferInstance
        (fun p => playPrefix π.toPolicy (fun s => D.loss (p.2 s)) p.1 t.1 t.isLt.le) :=
      (hpref_meas t.1 t.isLt.le).mono hlt_le le_rfl
    have hC_m : ∀ (i : Fin (t.1 + 1)),
        @Measurable Ω0 (π.PreCoin ⟨i.1, Nat.lt_of_le_of_lt (Nat.le_of_lt_succ i.2) t.2⟩)
          (filt0 t) (π.measPre _)
          (fun p => p.1.1 ⟨i.1, Nat.lt_of_le_of_lt (Nat.le_of_lt_succ i.2) t.2⟩) := fun i =>
      ((measurable_pi_apply i).comp measurable_fst).comp (comap_measurable (lossRunFiltProj π D t))
    have hU_m : ∀ (i : Fin t.1),
        @Measurable Ω0 (π.PostCoin ⟨i.1, Nat.lt_trans i.2 t.2⟩) (filt0 t) (π.measPost _)
          (fun p => p.1.2 ⟨i.1, Nat.lt_trans i.2 t.2⟩) := fun i =>
      ((measurable_pi_apply i).comp (measurable_fst.comp measurable_snd)).comp
        (comap_measurable (lossRunFiltProj π D t))
    let _ : ∀ i : Fin t.1, MeasurableSpace
        (π.PreCoin ⟨i.1, Nat.lt_trans i.2 t.2⟩ × ℝ × π.PostCoin ⟨i.1, Nat.lt_trans i.2 t.2⟩) :=
      fun i =>
        @Prod.instMeasurableSpace _ _ (π.measPre ⟨i.1, Nat.lt_trans i.2 t.2⟩)
          (@Prod.instMeasurableSpace _ _ inferInstance (π.measPost ⟨i.1, Nat.lt_trans i.2 t.2⟩))
    have harg : @Measurable Ω0 _ (filt0 t) _ (fun p : Ω0 =>
        ((fun i : Fin t.1 =>
          (p.1.1 ⟨i.1, Nat.lt_trans i.2 t.2⟩,
           (playPrefix π.toPolicy (fun s => D.loss (p.2 s)) p.1 t.1 t.isLt.le i).2,
           p.1.2 ⟨i.1, Nat.lt_trans i.2 t.2⟩)),
         p.1.1 t)) := by
      refine (@measurable_pi_iff _ _ _ (filt0 t) _ _ |>.mpr fun i => ?_).prodMk (hC_m ⟨t.1, Nat.lt_succ_self t.1⟩)
      exact (hC_m ⟨i.1, Nat.lt_succ_of_lt i.2⟩).prodMk
        ((measurable_snd.comp ((measurable_pi_apply i).comp hprev_m)).prodMk (hU_m i))
    exact (π.stepChoose_measurable t).comp harg
  -- Independence helpers on product spaces.
  have hpost_indep : ∀ t : Fin T,
      Indep (MeasurableSpace.comap (fun p : Ω0 => p.1.2 t) (π.measPost t))
        (filt0 t ⊔ MeasurableSpace.comap (obs0 t) inferInstance) P0 := by
    intro t
    -- Split `p.1.2` into `(p.1.2 t, fun j : {s // s ≠ t} => p.1.2 j.1)`.
    let proj_other : Ω0 →
        ((∀ s : Fin T, π.PreCoin s) × (∀ j : {s : Fin T // s ≠ t}, π.PostCoin j.1)) × (Fin T → D.Sample) :=
      fun p => ((p.1.1, fun j => p.1.2 j.1), p.2)
    have hother_meas : Measurable proj_other :=
      ((measurable_fst.comp measurable_fst).prodMk
        (measurable_pi_iff.mpr fun j => (measurable_pi_apply j.1).comp (measurable_snd.comp measurable_fst))).prodMk
        measurable_snd
    -- Both `filt0 t` and `comap (obs0 t)` are `≤ comap proj_other`!
    have hfilt_le_other : filt0 t ≤ MeasurableSpace.comap proj_other inferInstance := by
      let f : (((∀ s : Fin T, π.PreCoin s) × (∀ j : {s : Fin T // s ≠ t}, π.PostCoin j.1)) ×
          (Fin T → D.Sample)) → _ := fun q =>
        (fun i : Fin (t.1 + 1) => q.1.1 ⟨i.1, Nat.lt_of_le_of_lt (Nat.le_of_lt_succ i.2) t.2⟩,
         fun i : Fin t.1 => q.1.2 ⟨⟨i.1, Nat.lt_trans i.2 t.2⟩, Fin.ne_of_lt i.2⟩,
         fun i : Fin t.1 => q.2 ⟨i.1, Nat.lt_trans i.2 t.2⟩)
      have hfm : Measurable f :=
        (measurable_pi_iff.mpr fun i => (measurable_pi_apply _).comp (measurable_fst.comp measurable_fst)).prodMk
          ((measurable_pi_iff.mpr fun i => (measurable_pi_apply _).comp (measurable_snd.comp measurable_fst)).prodMk
          (measurable_pi_iff.mpr fun i => (measurable_pi_apply _).comp measurable_snd))
      change MeasurableSpace.comap (f ∘ proj_other) inferInstance ≤ MeasurableSpace.comap proj_other inferInstance
      rw [← MeasurableSpace.comap_comp]
      exact MeasurableSpace.comap_mono (Measurable.comap_le hfm)
    have hobs_le_other : MeasurableSpace.comap (obs0 t) inferInstance ≤
        MeasurableSpace.comap proj_other inferInstance := by
      have hY_other : @Measurable Ω0 _ (MeasurableSpace.comap proj_other inferInstance) _ (Y_act t) :=
        (hY_meas_filt t).mono hfilt_le_other le_rfl
      have hθt_other : @Measurable Ω0 D.Sample (MeasurableSpace.comap proj_other inferInstance) D.measSample
          (fun p => p.2 t) := by
        have hm : Measurable (fun q : (((∀ s : Fin T, π.PreCoin s) ×
            (∀ j : {s : Fin T // s ≠ t}, π.PostCoin j.1)) × (Fin T → D.Sample)) => q.2 t) :=
          (measurable_pi_apply t).comp measurable_snd
        exact hm.comp (comap_measurable proj_other)
      exact Measurable.comap_le (D.loss_measurable.comp (hθt_other.prodMk hY_other))
    refine indep_of_indep_of_le_right ?_ (sup_le hfilt_le_other hobs_le_other)
    -- Show `IndepFun (fun p => p.1.2 t) proj_other P0` via `Measure.pi` split!
    rw [← IndepFun_iff_Indep]
    have hmp_U := MeasureTheory.measurePreserving_piEquivPiSubtypeProd π.postLaw (fun s => s = t)
    let μ_other : Measure (((∀ s : Fin T, π.PreCoin s) ×
        (∀ j : {s : Fin T // s ≠ t}, π.PostCoin j.1)) × (Fin T → D.Sample)) :=
      ((Measure.pi π.preLaw).prod (Measure.pi fun j : {s : Fin T // s ≠ t} => π.postLaw j.1)).prod
        (Measure.pi fun _ : Fin T => D.law)
    have hU_meas : Measurable (fun p : Ω0 => p.1.2 t) :=
      (measurable_pi_apply t).comp (measurable_snd.comp measurable_fst)
    have hmap_pair : P0.map (fun p => (p.1.2 t, proj_other p)) = (π.postLaw t).prod μ_other := by
      let e0 : (∀ j : {s : Fin T // s = t}, π.PostCoin j.1) ≃ᵐ π.PostCoin t :=
        MeasurableEquiv.piUnique (fun j : {s : Fin T // s = t} => π.PostCoin j.1)
      have hmp_e0 : MeasurePreserving e0
          (@Measure.pi {s : Fin T // s = t} (fun j => π.PostCoin j.1) (Subtype.fintype fun s => s = t) _
            (fun j => π.postLaw j.1)) (π.postLaw t) := by
        convert MeasureTheory.measurePreserving_piUnique (fun j : {s : Fin T // s = t} => π.postLaw j.1)
      have hmp_U2 : MeasurePreserving (fun U : ∀ s, π.PostCoin s => (U t, fun j : {s // s ≠ t} => U j.1))
          (Measure.pi π.postLaw) ((π.postLaw t).prod (Measure.pi fun j : {s // s ≠ t} => π.postLaw j.1)) :=
        (hmp_e0.prod (MeasurePreserving.id _)).comp hmp_U
      have hmp_CU := (MeasurePreserving.id (Measure.pi π.preLaw)).prod hmp_U2
      have hmp_all := hmp_CU.prod (MeasurePreserving.id (Measure.pi fun _ : Fin T => D.law))
      let swap : ((∀ s, π.PreCoin s) × (π.PostCoin t × (∀ j : {s // s ≠ t}, π.PostCoin j.1))) × (Fin T → D.Sample) →
          π.PostCoin t × (((∀ s, π.PreCoin s) × (∀ j : {s // s ≠ t}, π.PostCoin j.1)) × (Fin T → D.Sample)) :=
        fun q => (q.1.2.1, ((q.1.1, q.1.2.2), q.2))
      have hswap_mp : MeasurePreserving swap
          (((Measure.pi π.preLaw).prod ((π.postLaw t).prod (Measure.pi fun j : {s // s ≠ t} => π.postLaw j.1))).prod
            (Measure.pi fun _ : Fin T => D.law))
          ((π.postLaw t).prod μ_other) := by
        have h1 : MeasurePreserving (fun q : (∀ s, π.PreCoin s) × (π.PostCoin t × (∀ j : {s // s ≠ t}, π.PostCoin j.1)) =>
            (q.2.1, (q.1, q.2.2)))
            ((Measure.pi π.preLaw).prod ((π.postLaw t).prod (Measure.pi fun j : {s // s ≠ t} => π.postLaw j.1)))
            ((π.postLaw t).prod ((Measure.pi π.preLaw).prod (Measure.pi fun j : {s // s ≠ t} => π.postLaw j.1))) := by
          have ha := (MeasureTheory.measurePreserving_prodAssoc (Measure.pi π.preLaw)
            (π.postLaw t) (Measure.pi fun j : {s // s ≠ t} => π.postLaw j.1)).symm MeasurableEquiv.prodAssoc
          have hb := (Measure.measurePreserving_swap (μ := Measure.pi π.preLaw) (ν := π.postLaw t)).prod
            (MeasurePreserving.id (Measure.pi fun j : {s // s ≠ t} => π.postLaw j.1))
          have hc := MeasureTheory.measurePreserving_prodAssoc (π.postLaw t)
            (Measure.pi π.preLaw) (Measure.pi fun j : {s // s ≠ t} => π.postLaw j.1)
          exact hc.comp (hb.comp ha)
        have h2 := MeasureTheory.measurePreserving_prodAssoc (π.postLaw t)
          ((Measure.pi π.preLaw).prod (Measure.pi fun j : {s // s ≠ t} => π.postLaw j.1))
          (Measure.pi fun _ : Fin T => D.law)
        exact h2.comp (h1.prod (MeasurePreserving.id _))
      exact (hswap_mp.comp hmp_all).map_eq
    have hmap_1 : P0.map (fun p => p.1.2 t) = π.postLaw t := by
      have h := congrArg (Measure.map Prod.fst) hmap_pair
      rw [Measure.map_map measurable_fst (hU_meas.prodMk hother_meas), Measure.map_fst_prod] at h
      simpa [Function.comp_def] using h
    have hmap_2 : P0.map proj_other = μ_other := by
      have h := congrArg (Measure.map Prod.snd) hmap_pair
      rw [Measure.map_map measurable_snd (hU_meas.prodMk hother_meas), Measure.map_snd_prod] at h
      simpa [Function.comp_def] using h
    rw [indepFun_iff_map_prod_eq_prod_map_map hU_meas.aemeasurable hother_meas.aemeasurable,
      hmap_pair, hmap_1, hmap_2]
  have hpre_indep : ∀ (t : Fin T) (ht : 0 < t.1),
      let prev : Fin T := ⟨t.1 - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) t.2⟩
      Indep (MeasurableSpace.comap (fun p : Ω0 => p.1.1 t) (π.measPre t))
        (filt0 prev ⊔ MeasurableSpace.comap (obs0 prev) inferInstance ⊔
          MeasurableSpace.comap (fun p : Ω0 => p.1.2 prev) (π.measPost prev)) P0 := by
    intro t ht
    let prev : Fin T := ⟨t.1 - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) t.2⟩
    let proj_other : Ω0 →
        ((∀ j : {s : Fin T // s ≠ t}, π.PreCoin j.1) × (∀ s : Fin T, π.PostCoin s)) × (Fin T → D.Sample) :=
      fun p => ((fun j => p.1.1 j.1, p.1.2), p.2)
    have hother_meas : Measurable proj_other :=
      ((measurable_pi_iff.mpr fun j => (measurable_pi_apply j.1).comp (measurable_fst.comp measurable_fst)).prodMk
        (measurable_snd.comp measurable_fst)).prodMk measurable_snd
    have hfilt_le_other : filt0 prev ≤ MeasurableSpace.comap proj_other inferInstance := by
      let f : (((∀ j : {s : Fin T // s ≠ t}, π.PreCoin j.1) × (∀ s : Fin T, π.PostCoin s)) ×
          (Fin T → D.Sample)) → _ := fun q =>
        (fun i : Fin (prev.1 + 1) =>
            q.1.1 ⟨⟨i.1, Nat.lt_of_le_of_lt (Nat.le_of_lt_succ i.2) prev.2⟩,
              Fin.ne_of_lt (by show i.1 < t.1; dsimp [prev]; omega)⟩,
         fun i : Fin prev.1 => q.1.2 ⟨i.1, Nat.lt_trans i.2 prev.2⟩,
         fun i : Fin prev.1 => q.2 ⟨i.1, Nat.lt_trans i.2 prev.2⟩)
      have hfm : Measurable f :=
        (measurable_pi_iff.mpr fun i => (measurable_pi_apply _).comp (measurable_fst.comp measurable_fst)).prodMk
          ((measurable_pi_iff.mpr fun i => (measurable_pi_apply _).comp (measurable_snd.comp measurable_fst)).prodMk
          (measurable_pi_iff.mpr fun i => (measurable_pi_apply _).comp measurable_snd))
      change MeasurableSpace.comap (f ∘ proj_other) inferInstance ≤ MeasurableSpace.comap proj_other inferInstance
      rw [← MeasurableSpace.comap_comp]
      exact MeasurableSpace.comap_mono (Measurable.comap_le hfm)
    have hobs_le_other : MeasurableSpace.comap (obs0 prev) inferInstance ≤
        MeasurableSpace.comap proj_other inferInstance := by
      have hY_other : @Measurable Ω0 _ (MeasurableSpace.comap proj_other inferInstance) _ (Y_act prev) :=
        (hY_meas_filt prev).mono hfilt_le_other le_rfl
      have hθp_other : @Measurable Ω0 D.Sample (MeasurableSpace.comap proj_other inferInstance) D.measSample
          (fun p => p.2 prev) := by
        have hm : Measurable (fun q : (((∀ j : {s : Fin T // s ≠ t}, π.PreCoin j.1) ×
            (∀ s : Fin T, π.PostCoin s)) × (Fin T → D.Sample)) => q.2 prev) :=
          (measurable_pi_apply prev).comp measurable_snd
        exact hm.comp (comap_measurable proj_other)
      exact Measurable.comap_le (D.loss_measurable.comp (hθp_other.prodMk hY_other))
    have hUp_le_other : MeasurableSpace.comap (fun p : Ω0 => p.1.2 prev) (π.measPost prev) ≤
        MeasurableSpace.comap proj_other inferInstance := by
      have hm : Measurable (fun q : (((∀ j : {s : Fin T // s ≠ t}, π.PreCoin j.1) ×
          (∀ s : Fin T, π.PostCoin s)) × (Fin T → D.Sample)) => q.1.2 prev) :=
        (measurable_pi_apply prev).comp (measurable_snd.comp measurable_fst)
      exact Measurable.comap_le (hm.comp (comap_measurable proj_other))
    refine indep_of_indep_of_le_right ?_ (sup_le (sup_le hfilt_le_other hobs_le_other) hUp_le_other)
    rw [← IndepFun_iff_Indep]
    let μ_other : Measure (((∀ j : {s : Fin T // s ≠ t}, π.PreCoin j.1) ×
        (∀ s : Fin T, π.PostCoin s)) × (Fin T → D.Sample)) :=
      ((Measure.pi fun j : {s : Fin T // s ≠ t} => π.preLaw j.1).prod (Measure.pi π.postLaw)).prod
        (Measure.pi fun _ : Fin T => D.law)
    have hC_meas : Measurable (fun p : Ω0 => p.1.1 t) :=
      (measurable_pi_apply t).comp (measurable_fst.comp measurable_fst)
    have hmap_pair : P0.map (fun p => (p.1.1 t, proj_other p)) = (π.preLaw t).prod μ_other := by
      have hmp_C := MeasureTheory.measurePreserving_piEquivPiSubtypeProd π.preLaw (fun s => s = t)
      have hmp_e0 : MeasurePreserving
          (MeasurableEquiv.piUnique (fun j : {s : Fin T // s = t} => π.PreCoin j.1))
          (@Measure.pi {s : Fin T // s = t} (fun j => π.PreCoin j.1) (Subtype.fintype fun s => s = t) _
            (fun j => π.preLaw j.1)) (π.preLaw t) := by
        convert MeasureTheory.measurePreserving_piUnique (fun j : {s : Fin T // s = t} => π.preLaw j.1)
      have hmp_C2 : MeasurePreserving (fun C : ∀ s, π.PreCoin s => (C t, fun j : {s // s ≠ t} => C j.1))
          (Measure.pi π.preLaw) ((π.preLaw t).prod (Measure.pi fun j : {s // s ≠ t} => π.preLaw j.1)) :=
        (hmp_e0.prod (MeasurePreserving.id _)).comp hmp_C
      have hmp_all := (hmp_C2.prod (MeasurePreserving.id (Measure.pi π.postLaw))).prod
        (MeasurePreserving.id (Measure.pi fun _ : Fin T => D.law))
      have h1 := MeasureTheory.measurePreserving_prodAssoc (π.preLaw t)
        (Measure.pi fun j : {s // s ≠ t} => π.preLaw j.1) (Measure.pi π.postLaw)
      have h2 := MeasureTheory.measurePreserving_prodAssoc (π.preLaw t)
        ((Measure.pi fun j : {s // s ≠ t} => π.preLaw j.1).prod (Measure.pi π.postLaw))
        (Measure.pi fun _ : Fin T => D.law)
      exact (h2.comp ((h1.prod (MeasurePreserving.id _)).comp hmp_all)).map_eq
    have hmap_1 : P0.map (fun p => p.1.1 t) = π.preLaw t := by
      have h := congrArg (Measure.map Prod.fst) hmap_pair
      rw [Measure.map_map measurable_fst (hC_meas.prodMk hother_meas), Measure.map_fst_prod] at h
      simpa [Function.comp_def] using h
    have hmap_2 : P0.map proj_other = μ_other := by
      have h := congrArg (Measure.map Prod.snd) hmap_pair
      rw [Measure.map_map measurable_snd (hC_meas.prodMk hother_meas), Measure.map_snd_prod] at h
      simpa [Function.comp_def] using h
    rw [indepFun_iff_map_prod_eq_prod_map_map hC_meas.aemeasurable hother_meas.aemeasurable,
      hmap_pair, hmap_1, hmap_2]
  -- Conditional expectation `P0[obs0 t | filt0 t] = meanLoss D (Y_act t)` via Fubini on `θ t`!
  have hobs_condExp : ∀ t : Fin T,
      P0[obs0 t | filt0 t] =ᵐ[P0] fun p =>
        meanLoss D (stepAction π (fun s => p.1.1 s) (fun s => p.1.2 s) (fun s => obs0 s p) t) := by
    intro t
    have hstep_eq : ∀ p : Ω0,
        stepAction π (fun s => p.1.1 s) (fun s => p.1.2 s) (fun s => obs0 s p) t = Y_act t p := fun p =>
      (playAction_toPolicy_eq π (fun s => D.loss (p.2 s)) p.1.1 p.1.2 t).symm
    simp_rw [hstep_eq]
    have hY_mem : ∀ p : Ω0, Y_act t p ∈ UnitBall d := fun p => playAction_mem π.toPolicy _ p.1 t
    have hobs_meas : Measurable (obs0 t) :=
      D.loss_measurable.comp (((measurable_pi_apply t).comp measurable_snd).prodMk
        ((hY_meas_filt t).mono (hfilt_le t) le_rfl))
    have hobs_int : Integrable (obs0 t) P0 :=
      Integrable.of_bound hobs_meas.aestronglyMeasurable 1 (Filter.Eventually.of_forall fun p => by
        have hbd := D.loss_range (p.2 t) (Y_act t p) (hY_mem p)
        rw [Real.norm_eq_abs, abs_of_nonneg hbd.1]; exact hbd.2)
    have hrhs_meas_filt : @Measurable Ω0 ℝ (filt0 t) inferInstance (fun p => meanLoss D (Y_act t p)) :=
      (isConvexBoundedLoss_meanLoss D).1.comp (hY_meas_filt t)
    have hrhs_int : Integrable (fun p => meanLoss D (Y_act t p)) P0 :=
      Integrable.of_bound (hrhs_meas_filt.mono (hfilt_le t) le_rfl).aestronglyMeasurable 1
        (Filter.Eventually.of_forall fun p => by
          have hbd := (isConvexBoundedLoss_meanLoss D).2.2 (Y_act t p) (hY_mem p)
          rw [Real.norm_eq_abs, abs_of_nonneg hbd.1]; exact hbd.2)
    symm
    refine ae_eq_condExp_of_forall_setIntegral_eq (hfilt_le t) hobs_int
      (fun _ _ _ => hrhs_int.integrableOn) (fun s hs _ => ?_) hrhs_meas_filt.aestronglyMeasurable
    -- Since `s ∈ filt0 t`, `s = (lossRunFiltProj π D t) ⁻¹' B` for a measurable `B`, and `θ t` is independent of `filt0 t`!
    obtain ⟨B, hB_meas, rfl⟩ := hs
    -- Factor `P0` into `(θ t, rest)` using `measurePreserving_piEquivPiSubtypeProd` on `θ`!
    let proj_other : Ω0 →
        ((∀ s : Fin T, π.PreCoin s) × (∀ s : Fin T, π.PostCoin s)) ×
          (∀ j : {s : Fin T // s ≠ t}, D.Sample) :=
      fun p => (p.1, fun j => p.2 j.1)
    let μ_other : Measure (((∀ s : Fin T, π.PreCoin s) × (∀ s : Fin T, π.PostCoin s)) ×
        (∀ j : {s : Fin T // s ≠ t}, D.Sample)) :=
      ((Measure.pi π.preLaw).prod (Measure.pi π.postLaw)).prod
        (Measure.pi fun _ : {s : Fin T // s ≠ t} => D.law)
    let e_split : Ω0 ≃ᵐ
        ((((∀ s : Fin T, π.PreCoin s) × (∀ s : Fin T, π.PostCoin s)) ×
          (∀ j : {s : Fin T // s ≠ t}, D.Sample)) × D.Sample) :=
      (MeasurableEquiv.refl _).prodCongr
        ((MeasurableEquiv.piEquivPiSubtypeProd (fun _ : Fin T => D.Sample) (fun s => s = t)).trans
          (((MeasurableEquiv.piUnique (fun _ : {s : Fin T // s = t} => D.Sample)).prodCongr
            (MeasurableEquiv.refl _)).trans (MeasurableEquiv.prodComm)))
      |>.trans (MeasurableEquiv.prodAssoc).symm
    have hmp_split : MeasurePreserving e_split P0 (μ_other.prod D.law) := by
      have h1 := MeasureTheory.measurePreserving_piEquivPiSubtypeProd (fun _ : Fin T => D.law) (fun s => s = t)
      have h2 : MeasurePreserving
          (MeasurableEquiv.piUnique (fun _ : {s : Fin T // s = t} => D.Sample))
          (@Measure.pi {s : Fin T // s = t} (fun _ => D.Sample) (Subtype.fintype fun s => s = t) _
            (fun _ => D.law)) D.law := by
        convert MeasureTheory.measurePreserving_piUnique (fun _ : {s : Fin T // s = t} => D.law)
      have h3 := (Measure.measurePreserving_swap (μ := D.law)
        (ν := Measure.pi fun _ : {s : Fin T // s ≠ t} => D.law)).comp
        ((h2.prod (MeasurePreserving.id _)).comp h1)
      have h4 := (MeasurePreserving.id ((Measure.pi π.preLaw).prod (Measure.pi π.postLaw))).prod h3
      exact ((MeasureTheory.measurePreserving_prodAssoc
        ((Measure.pi π.preLaw).prod (Measure.pi π.postLaw))
        (Measure.pi fun _ : {s : Fin T // s ≠ t} => D.law) D.law).symm MeasurableEquiv.prodAssoc).comp h4
    -- Both `lossRunFiltProj π D t` and `Y_act t` depend only on `(e_split p).1`!
    have hfilt_le_split : filt0 t ≤ MeasurableSpace.comap (fun p : Ω0 => (e_split p).1) inferInstance := by
      let f : (((∀ s : Fin T, π.PreCoin s) × (∀ s : Fin T, π.PostCoin s)) ×
          (∀ j : {s : Fin T // s ≠ t}, D.Sample)) → _ := fun q =>
        (fun i : Fin (t.1 + 1) => q.1.1 ⟨i.1, Nat.lt_of_le_of_lt (Nat.le_of_lt_succ i.2) t.2⟩,
         fun i : Fin t.1 => q.1.2 ⟨i.1, Nat.lt_trans i.2 t.2⟩,
         fun i : Fin t.1 => q.2 ⟨⟨i.1, Nat.lt_trans i.2 t.2⟩, Fin.ne_of_lt i.2⟩)
      have hfm : Measurable f :=
        (measurable_pi_iff.mpr fun i => (measurable_pi_apply _).comp (measurable_fst.comp measurable_fst)).prodMk
          ((measurable_pi_iff.mpr fun i => (measurable_pi_apply _).comp (measurable_snd.comp measurable_fst)).prodMk
          (measurable_pi_iff.mpr fun i => (measurable_pi_apply _).comp measurable_snd))
      have hcomp : lossRunFiltProj π D t = f ∘ (fun p => (e_split p).1) := rfl
      rw [show filt0 t = MeasurableSpace.comap (f ∘ fun p => (e_split p).1) inferInstance from
        congrArg (fun g => MeasurableSpace.comap g inferInstance) hcomp, ← MeasurableSpace.comap_comp]
      exact MeasurableSpace.comap_mono (Measurable.comap_le hfm)
    -- Specifically, `Y_act t p = Y_other (e_split p).1` where `Y_other q := Y_act t (e_split.symm (q, ω₀))`!
    obtain ⟨ω₀⟩ : Nonempty D.Sample := nonempty_of_isProbabilityMeasure D.law
    let Y_other : _ → EuclideanSpace ℝ (Fin d) := fun q => Y_act t (e_split.symm (q, ω₀))
    have hY_indep_last : ∀ q ω₁, Y_act t (e_split.symm (q, ω₁)) = Y_other q := by
      intro q ω₁
      -- `Y_act t` is `filt0 t`-measurable, and `lossRunFiltProj π D t (e_split.symm (q, ω₁))` does not depend on `ω₁`!
      have hfst_eq : ∀ ω' : D.Sample, (e_split (e_split.symm (q, ω'))).1 = q := fun ω' =>
        congrArg Prod.fst (e_split.apply_symm_apply (q, ω'))
      have hproj_eq : lossRunFiltProj π D t (e_split.symm (q, ω₁)) =
          lossRunFiltProj π D t (e_split.symm (q, ω₀)) := by
        have h1 := hfst_eq ω₁
        have h0 := hfst_eq ω₀
        have hcomp : ∀ p : Ω0, lossRunFiltProj π D t p =
            (fun i : Fin (t.1 + 1) => (e_split p).1.1.1 ⟨i.1, Nat.lt_of_le_of_lt (Nat.le_of_lt_succ i.2) t.2⟩,
             fun i : Fin t.1 => (e_split p).1.1.2 ⟨i.1, Nat.lt_trans i.2 t.2⟩,
             fun i : Fin t.1 => (e_split p).1.2 ⟨⟨i.1, Nat.lt_trans i.2 t.2⟩, Fin.ne_of_lt i.2⟩) := fun _ => rfl
        rw [hcomp, hcomp, h1, h0]
      have hsame : ∀ p₁ p₂ : Ω0, lossRunFiltProj π D t p₁ = lossRunFiltProj π D t p₂ →
          Y_act t p₁ = Y_act t p₂ := by
        intro p₁ p₂ hp
        -- Direct from `hY_meas_filt t` (every point preimage of a measurable function on a T1 space is measurable in `filt0 t`)!
        have hmem_s : p₁ ∈ (Y_act t) ⁻¹' {Y_act t p₁} := rfl
        have hm_s : MeasurableSet[filt0 t] ((Y_act t) ⁻¹' {Y_act t p₁}) :=
          hY_meas_filt t (measurableSet_singleton _)
        obtain ⟨C, _, hC⟩ := hm_s
        have h1 : lossRunFiltProj π D t p₁ ∈ C := by
          have : p₁ ∈ lossRunFiltProj π D t ⁻¹' C := hC ▸ hmem_s
          exact this
        have h2 : p₂ ∈ lossRunFiltProj π D t ⁻¹' C := by show lossRunFiltProj π D t p₂ ∈ C; rwa [← hp]
        rw [hC] at h2
        exact h2.symm
      exact hsame _ _ hproj_eq
    have hB_indep : ∀ q ω₁, (lossRunFiltProj π D t (e_split.symm (q, ω₁)) ∈ B) ↔
        (lossRunFiltProj π D t (e_split.symm (q, ω₀)) ∈ B) := by
      intro q ω₁
      have h1 : (e_split (e_split.symm (q, ω₁))).1 = q := congrArg Prod.fst (e_split.apply_symm_apply (q, ω₁))
      have h0 : (e_split (e_split.symm (q, ω₀))).1 = q := congrArg Prod.fst (e_split.apply_symm_apply (q, ω₀))
      have hcomp : ∀ p : Ω0, lossRunFiltProj π D t p =
          (fun i : Fin (t.1 + 1) => (e_split p).1.1.1 ⟨i.1, Nat.lt_of_le_of_lt (Nat.le_of_lt_succ i.2) t.2⟩,
           fun i : Fin t.1 => (e_split p).1.1.2 ⟨i.1, Nat.lt_trans i.2 t.2⟩,
           fun i : Fin t.1 => (e_split p).1.2 ⟨⟨i.1, Nat.lt_trans i.2 t.2⟩, Fin.ne_of_lt i.2⟩) := fun _ => rfl
      rw [hcomp, hcomp, h1, h0]
    have hθ_last : ∀ q ω₁, (e_split.symm (q, ω₁)).2 t = ω₁ := fun q ω₁ =>
      congrArg Prod.snd (e_split.apply_symm_apply (q, ω₁))
    let A := lossRunFiltProj π D t ⁻¹' B
    have hA_meas : MeasurableSet A := (hproj_meas t) hB_meas
    have hmp_symm : MeasurePreserving e_split.symm (μ_other.prod D.law) P0 := hmp_split.symm e_split
    rw [← integral_indicator hA_meas, ← integral_indicator hA_meas,
      ← hmp_symm.integral_comp e_split.symm.measurableEmbedding,
      ← hmp_symm.integral_comp e_split.symm.measurableEmbedding]
    have hint_lhs : Integrable (fun r => A.indicator (fun p => meanLoss D (Y_act t p)) (e_split.symm r))
        (μ_other.prod D.law) :=
      (hmp_symm.integrable_comp_emb e_split.symm.measurableEmbedding).mpr (hrhs_int.indicator hA_meas)
    have hint_rhs : Integrable (fun r => A.indicator (obs0 t) (e_split.symm r)) (μ_other.prod D.law) :=
      (hmp_symm.integrable_comp_emb e_split.symm.measurableEmbedding).mpr (hobs_int.indicator hA_meas)
    rw [MeasureTheory.integral_prod _ hint_lhs, MeasureTheory.integral_prod _ hint_rhs]
    refine integral_congr_ae (Filter.Eventually.of_forall fun q => ?_)
    by_cases hq : lossRunFiltProj π D t (e_split.symm (q, ω₀)) ∈ B
    · have h1 : ∀ ω₁, A.indicator (fun p => meanLoss D (Y_act t p)) (e_split.symm (q, ω₁)) =
          meanLoss D (Y_other q) := fun ω₁ => by
        rw [Set.indicator_of_mem (show e_split.symm (q, ω₁) ∈ A from (hB_indep q ω₁).mpr hq), hY_indep_last]
      have h2 : ∀ ω₁, A.indicator (obs0 t) (e_split.symm (q, ω₁)) = D.loss ω₁ (Y_other q) := fun ω₁ => by
        rw [Set.indicator_of_mem (show e_split.symm (q, ω₁) ∈ A from (hB_indep q ω₁).mpr hq)]
        dsimp [obs0]
        rw [hθ_last, hY_indep_last]
      simp_rw [h1, h2]
      rw [integral_const, probReal_univ, one_smul, meanLoss_eq_of_mem D (hY_mem (e_split.symm (q, ω₀)))]
    · have h1 : ∀ ω₁, A.indicator (fun p => meanLoss D (Y_act t p)) (e_split.symm (q, ω₁)) = 0 := fun ω₁ =>
        Set.indicator_of_notMem (show e_split.symm (q, ω₁) ∉ A from by simpa [A, hB_indep q ω₁] using hq) _
      have h2 : ∀ ω₁, A.indicator (obs0 t) (e_split.symm (q, ω₁)) = 0 := fun ω₁ =>
        Set.indicator_of_notMem (show e_split.symm (q, ω₁) ∉ A from by simpa [A, hB_indep q ω₁] using hq) _
      simp_rw [h1, h2]
  exact
    { Ω := Ω0
      measΩ := inferInstance
      P := P0
      isProb := inferInstance
      filt := filt0
      filt_le := hfilt_le
      filt_mono := hfilt_mono
      preCoin := fun t p => p.1.1 t
      postCoin := fun t p => p.1.2 t
      obs := obs0
      preCoin_meas := fun t =>
        ((measurable_pi_apply (X := fun i : Fin (t.1 + 1) =>
          π.PreCoin ⟨i.1, Nat.lt_of_le_of_lt (Nat.le_of_lt_succ i.2) t.2⟩)
          ⟨t.1, Nat.lt_succ_self t.1⟩).comp measurable_fst).comp
          (comap_measurable (lossRunFiltProj π D t))
      obs_meas_next := fun t ht => by
        let t1 : Fin T := ⟨t.1 + 1, ht⟩
        have hY_next : @Measurable Ω0 (EuclideanSpace ℝ (Fin d)) (filt0 t1) inferInstance (Y_act t) :=
          (hY_meas_filt t).mono (hfilt_mono (Fin.mk_le_mk.mpr (Nat.le_succ t.1))) le_rfl
        have hθ_next : @Measurable Ω0 D.Sample (filt0 t1) D.measSample (fun p => p.2 t) :=
          ((measurable_pi_apply (⟨t.1, Nat.lt_succ_self t.1⟩ : Fin t1.1)).comp
            (measurable_snd.comp measurable_snd)).comp (comap_measurable (lossRunFiltProj π D t1))
        exact D.loss_measurable.comp (hθ_next.prodMk hY_next)
      obs_meas := fun t =>
        D.loss_measurable.comp (((measurable_pi_apply t).comp measurable_snd).prodMk
          ((hY_meas_filt t).mono (hfilt_le t) le_rfl))
      postCoin_meas_next := fun t ht => by
        let t1 : Fin T := ⟨t.1 + 1, ht⟩
        exact ((measurable_pi_apply (⟨t.1, Nat.lt_succ_self t.1⟩ : Fin t1.1)).comp
          (measurable_fst.comp measurable_snd)).comp (comap_measurable (lossRunFiltProj π D t1))
      postCoin_meas := fun t => (measurable_pi_apply t).comp (measurable_snd.comp measurable_fst)
      preCoin_law := fun t => by
        have h1 := (MeasureTheory.measurePreserving_fst (μ := (Measure.pi π.preLaw).prod (Measure.pi π.postLaw))
          (ν := Measure.pi fun _ : Fin T => D.law))
        have h2 := MeasureTheory.measurePreserving_fst (μ := Measure.pi π.preLaw) (ν := Measure.pi π.postLaw)
        have h3 := measurePreserving_eval π.preLaw t
        exact (h3.comp (h2.comp h1)).map_eq
      postCoin_law := fun t => by
        have h1 := (MeasureTheory.measurePreserving_fst (μ := (Measure.pi π.preLaw).prod (Measure.pi π.postLaw))
          (ν := Measure.pi fun _ : Fin T => D.law))
        have h2 := MeasureTheory.measurePreserving_snd (μ := Measure.pi π.preLaw) (ν := Measure.pi π.postLaw)
        have h3 := measurePreserving_eval π.postLaw t
        exact (h3.comp (h2.comp h1)).map_eq
      postCoin_indep := hpost_indep
      preCoin_indep := hpre_indep
      obs_range := fun t p => D.loss_range (p.2 t) (Y_act t p) (playAction_mem π.toPolicy _ p.1 t)
      obs_condExp := hobs_condExp }

/-- Exact decomposition of `expectedStochasticRegret` into `expectedPseudoRegret` plus the
realized-comparator gap (Section 11, first display). -/
theorem expectedStochasticRegret_toPolicy_eq (π : StepPolicy d T) (D : LossLaw d) :
    letI := D.measSample
    expectedStochasticRegret π.toPolicy D =
      expectedPseudoRegret (lossLawRun π D) +
        ((T : ℝ) * (⨅ x : UnitBall d, meanLoss D x.1) -
          ∫ θ : Fin T → D.Sample, (⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1)
            ∂(Measure.pi fun _ : Fin T => D.law)) := by
  let _ := π.measPre
  let _ := π.measPost
  let _ := D.measSample
  have : ∀ t, IsProbabilityMeasure (π.preLaw t) := π.preIsProb
  have : ∀ t, IsProbabilityMeasure (π.postLaw t) := π.postIsProb
  have : IsProbabilityMeasure D.law := D.isProb
  let run := lossLawRun π D
  have : IsProbabilityMeasure run.P := run.isProb
  -- Relate `∫ ∑ D.loss (p.2 t) (Y_t p)` to `∫ ∑ meanLoss D (Y_t p)` via `run.obs_condExp`!
  have hterm_eq : ∀ t : Fin T,
      ∫ p : run.Ω, run.obs t p ∂run.P =
        ∫ p : run.Ω, meanLoss D (stepAction π (fun s => run.preCoin s p)
          (fun s => run.postCoin s p) (fun s => run.obs s p) t) ∂run.P := fun t => by
    have h1 := integral_condExp (m := run.filt t) (μ := run.P) (run.filt_le t) (f := run.obs t)
    rw [← h1]
    exact integral_congr_ae (run.obs_condExp t)
  have hint_obs : ∀ t : Fin T, Integrable (run.obs t) run.P := fun t =>
    Integrable.of_bound (run.obs_meas t).aestronglyMeasurable 1 (Filter.Eventually.of_forall fun p => by
      rw [Real.norm_eq_abs, abs_of_nonneg (run.obs_range t p).1]; exact (run.obs_range t p).2)
  have hint_mean : ∀ t : Fin T, Integrable (fun p : run.Ω =>
      meanLoss D (stepAction π (fun s => run.preCoin s p)
        (fun s => run.postCoin s p) (fun s => run.obs s p) t)) run.P := fun t => by
    exact (integrable_condExp (m := run.filt t) (μ := run.P) (f := run.obs t)).congr (run.obs_condExp t)
  have hsum_eq : ∫ p : run.Ω, (∑ t : Fin T, run.obs t p) ∂run.P =
      ∫ p : run.Ω, (∑ t : Fin T, meanLoss D (stepAction π (fun s => run.preCoin s p)
        (fun s => run.postCoin s p) (fun s => run.obs s p) t)) ∂run.P := by
    rw [integral_finsetSum Finset.univ (fun t _ => hint_obs t),
      integral_finsetSum Finset.univ (fun t _ => hint_mean t)]
    exact Finset.sum_congr rfl fun t _ => hterm_eq t
  -- Measurability & integrability of the realized comparator `θ ↦ ⨅ x : UnitBall d, ∑ t, D.loss (θ t) x.1`.
  have hinf_meas : Measurable (fun θ : Fin T → D.Sample => ⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1) := by
    have heq : (fun θ : Fin T → D.Sample => ⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1) =
        fun θ => ⨅ n : ℕ, ∑ t : Fin T, D.loss (θ t) (openBallDenseSeq d n) := by
      ext θ
      have hconv_sum : ConvexOn ℝ (UnitBall d) (fun x => ∑ t : Fin T, D.loss (θ t) x) :=
        ⟨convex_unitBall, fun x hx y hy a b ha hb hab => by
          simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
          exact Finset.sum_le_sum fun t _ => by simpa [smul_eq_mul] using (D.loss_convex (θ t)).2 hx hy ha hb hab⟩
      have hbd_sum : ∀ x ∈ UnitBall d, 0 ≤ (∑ t : Fin T, D.loss (θ t) x) ∧
          (∑ t : Fin T, D.loss (θ t) x) ≤ (T : ℝ) := fun x hx =>
        ⟨Finset.sum_nonneg fun t _ => (D.loss_range (θ t) x hx).1, by
          calc ∑ t : Fin T, D.loss (θ t) x ≤ ∑ _t : Fin T, (1 : ℝ) :=
                Finset.sum_le_sum fun t _ => (D.loss_range (θ t) x hx).2
            _ = (T : ℝ) := by simp⟩
      exact iInf_unitBall_eq_denseSeq hconv_sum hbd_sum
    rw [heq]
    refine Measurable.iInf fun n => Finset.measurable_sum Finset.univ fun t _ => ?_
    exact D.loss_measurable.comp ((measurable_pi_apply (X := fun _ : Fin T => D.Sample) t).prodMk measurable_const)
  have hinf_bd : ∀ θ : Fin T → D.Sample,
      0 ≤ (⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1) ∧
      (⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1) ≤ (T : ℝ) := fun θ => by
    have : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
    have hbdd : BddBelow (Set.range fun x : UnitBall d => ∑ t : Fin T, D.loss (θ t) x.1) :=
      ⟨0, by rintro _ ⟨x, rfl⟩; exact Finset.sum_nonneg fun t _ => (D.loss_range (θ t) x.1 x.2).1⟩
    refine ⟨le_ciInf fun x => Finset.sum_nonneg fun t _ => (D.loss_range (θ t) x.1 x.2).1, ?_⟩
    calc (⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1)
        ≤ ∑ t : Fin T, D.loss (θ t) 0 := ciInf_le hbdd ⟨0, zero_mem_unitBall⟩
      _ ≤ ∑ _t : Fin T, (1 : ℝ) := Finset.sum_le_sum fun t _ => (D.loss_range (θ t) 0 zero_mem_unitBall).2
      _ = (T : ℝ) := by simp
  have hint_inf : Integrable (fun θ : Fin T → D.Sample =>
      ⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1) (Measure.pi fun _ : Fin T => D.law) :=
    Integrable.of_bound hinf_meas.aestronglyMeasurable (T : ℝ)
      (Filter.Eventually.of_forall fun θ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (hinf_bd θ).1]; exact (hinf_bd θ).2)
  let Ω0 := ((∀ s : Fin T, π.PreCoin s) × (∀ s : Fin T, π.PostCoin s)) × (Fin T → D.Sample)
  let P0 : Measure Ω0 :=
    ((Measure.pi π.preLaw).prod (Measure.pi π.postLaw)).prod (Measure.pi fun _ : Fin T => D.law)
  have hinf_prod : ∫ p : Ω0, (⨅ x : UnitBall d, ∑ t : Fin T, D.loss (p.2 t) x.1) ∂P0 =
      ∫ θ : Fin T → D.Sample, (⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1)
        ∂(Measure.pi fun _ : Fin T => D.law) := by
    have hmp := MeasureTheory.measurePreserving_snd
      (μ := (Measure.pi π.preLaw).prod (Measure.pi π.postLaw))
      (ν := Measure.pi fun _ : Fin T => D.law)
    have heq := MeasureTheory.integral_map (μ := P0) hmp.measurable.aemeasurable
      hinf_meas.aestronglyMeasurable
    rw [hmp.map_eq] at heq
    exact heq.symm
  -- Split `expectedStochasticRegret` and `expectedPseudoRegret`.
  have hstoch_split : expectedStochasticRegret π.toPolicy D =
      (∫ p : run.Ω, (∑ t : Fin T, run.obs t p) ∂run.P) -
        ∫ θ : Fin T → D.Sample, (⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1)
          ∂(Measure.pi fun _ : Fin T => D.law) := by
    unfold expectedStochasticRegret staticRegret
    let obs_P0 : Fin T → Ω0 → ℝ := fun t p => D.loss (p.2 t) (playAction π.toPolicy (fun s => D.loss (p.2 s)) p.1 t)
    have hint_obs_P0 : ∀ t : Fin T, Integrable (obs_P0 t) P0 := hint_obs
    change ∫ p : Ω0, ((∑ t : Fin T, obs_P0 t p) -
        ⨅ x : UnitBall d, ∑ t : Fin T, D.loss (p.2 t) x.1) ∂P0 =
      (∫ p : Ω0, (∑ t : Fin T, obs_P0 t p) ∂P0) -
        ∫ θ : Fin T → D.Sample, (⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1)
          ∂(Measure.pi fun _ : Fin T => D.law)
    have hint_inf_p : Integrable (fun p : Ω0 =>
        ⨅ x : UnitBall d, ∑ t : Fin T, D.loss (p.2 t) x.1) P0 :=
      hint_inf.comp_snd ((Measure.pi π.preLaw).prod (Measure.pi π.postLaw))
    rw [integral_sub (integrable_finsetSum Finset.univ fun t _ => hint_obs_P0 t) hint_inf_p, hinf_prod]
  have hpseudo_split : expectedPseudoRegret run =
      (∫ p : run.Ω, (∑ t : Fin T, meanLoss D (stepAction π (fun s => run.preCoin s p)
        (fun s => run.postCoin s p) (fun s => run.obs s p) t)) ∂run.P) -
        (T : ℝ) * (⨅ x : UnitBall d, meanLoss D x.1) := by
    unfold expectedPseudoRegret
    have hsub_sum : ∀ p : run.Ω,
        (∑ t : Fin T, (meanLoss D (stepAction π (fun s => run.preCoin s p)
          (fun s => run.postCoin s p) (fun s => run.obs s p) t) - ⨅ x : UnitBall d, meanLoss D x.1)) =
        (∑ t : Fin T, meanLoss D (stepAction π (fun s => run.preCoin s p)
          (fun s => run.postCoin s p) (fun s => run.obs s p) t)) -
        (T : ℝ) * (⨅ x : UnitBall d, meanLoss D x.1) := fun p => by
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    simp_rw [hsub_sum]
    rw [integral_sub (integrable_finsetSum Finset.univ fun t _ => hint_mean t) (integrable_const _)]
    simp
  rw [hstoch_split, hpseudo_split, hsum_eq]
  ring

end StochasticModelBridge

section RealizedComparatorGap

/-- Section 11: Realized-comparator gap for i.i.d. bounded convex loss fields (`d ≥ 1`, `T ≥ 2`):
`T f_* - E[inf_{x ∈ B} ∑_{t=1}^T f_t(x)] ≤ 2 + √(2 T d log(1 + 2 T²))`. -/
theorem realized_comparator_gap {d T : ℕ} (hd : 1 ≤ d) (hT : 2 ≤ T) (D : LossLaw d) :
    letI := D.measSample
    (T : ℝ) * (⨅ x : UnitBall d, meanLoss D x.1) -
      ∫ θ : Fin T → D.Sample, (⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1)
        ∂(Measure.pi fun _ : Fin T => D.law) ≤
      2 + Real.sqrt (2 * (T : ℝ) * (d : ℝ) * Real.log (1 + 2 * (T : ℝ) ^ 2)) := by
  let _ := D.measSample
  have : IsProbabilityMeasure D.law := D.isProb
  let μ : Measure (Fin T → D.Sample) := Measure.pi fun _ : Fin T => D.law
  have : IsProbabilityMeasure μ := inferInstance
  have hT_pos : (0 : ℝ) < T := by positivity
  have hT_ge2 : (2 : ℝ) ≤ T := by exact_mod_cast hT
  -- Step 1: Take a `T⁻²`-net `N` of `S = closedBall 0 (1 - 1/T)`.
  let b : ℝ := 1 - (T : ℝ)⁻¹
  have hb_nn : 0 ≤ b := by
    have : (T : ℝ)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (by linarith)
    dsimp [b]; linarith
  have hb_lt1 : b < 1 := by dsimp [b]; linarith [inv_pos.mpr hT_pos]
  let ε : ℝ := ((T : ℝ) ^ 2)⁻¹
  have hε_pos : 0 < ε := by positivity
  obtain ⟨N, hNS, hN_cov, hN_card⟩ :=
    exists_eps_net_of_subset_closedBall (d := d) (S := Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) b)
      hb_nn hε_pos (Subset.rfl)
  have hN_nonempty : N.Nonempty := by
    have h0 : (0 : EuclideanSpace ℝ (Fin d)) ∈ Metric.closedBall 0 b := by simp [hb_nn]
    obtain ⟨y, hyN, _⟩ := hN_cov 0 h0
    exact ⟨y, hyN⟩
  have hN_unit : ∀ y ∈ N, y ∈ UnitBall d := fun y hy =>
    mem_unitBall_iff.mpr (le_trans (mem_closedBall_zero_iff.mp (hNS hy)) hb_lt1.le)
  have hN_card_le : (N.card : ℝ) ≤ (1 + 2 * (T : ℝ) ^ 2) ^ d := by
    calc (N.card : ℝ) ≤ (1 + 2 * b / ε) ^ d := hN_card
      _ ≤ (1 + 2 * (T : ℝ) ^ 2) ^ d := by
          refine pow_le_pow_left₀ (by positivity) ?_ d
          have h1 : 2 * b / ε = 2 * b * (T : ℝ) ^ 2 := by dsimp [ε]; rw [div_inv_eq_mul]
          rw [h1]
          nlinarith [sq_nonneg (T : ℝ)]
  -- Step 2: Pathwise approximation: `inf_{x ∈ B} ∑ f_t(x) ≥ min_{y ∈ N} ∑ f_t(y) - 2`.
  have hpath_approx : ∀ θ : Fin T → D.Sample,
      (⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1) ≥
        (Finset.inf' N hN_nonempty fun y => ∑ t : Fin T, D.loss (θ t) y) - 2 := by
    intro θ
    have : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
    suffices h : ∀ x : UnitBall d,
        (Finset.inf' N hN_nonempty fun y => ∑ t : Fin T, D.loss (θ t) y) - 2 ≤
          ∑ t : Fin T, D.loss (θ t) x.1 from le_ciInf h
    intro x
    let x' : EuclideanSpace ℝ (Fin d) := b • x.1
    have hx'_mem : x' ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) b := by
      rw [mem_closedBall_zero_iff, norm_smul, Real.norm_of_nonneg hb_nn]
      exact mul_le_of_le_one_right hb_nn (mem_unitBall_iff.mp x.2)
    obtain ⟨y, hyN, hy_dist⟩ := hN_cov x' hx'_mem
    have hy_norm : ‖y‖ ≤ 1 - (T : ℝ)⁻¹ := mem_closedBall_zero_iff.mp (hNS hyN)
    have hx'_norm : ‖x'‖ ≤ 1 - (T : ℝ)⁻¹ := mem_closedBall_zero_iff.mp hx'_mem
    have hinf_le : (Finset.inf' N hN_nonempty fun z => ∑ t : Fin T, D.loss (θ t) z) ≤
        ∑ t : Fin T, D.loss (θ t) y := Finset.inf'_le _ hyN
    -- Bound `D.loss (θ t) y - D.loss (θ t) x' ≤ T * T⁻² = 1/T` and `D.loss (θ t) x' - D.loss (θ t) x.1 ≤ 1/T`.
    have hstep_t : ∀ t : Fin T, D.loss (θ t) y ≤ D.loss (θ t) x.1 + 2 / (T : ℝ) := by
      intro t
      have hlip := convex_lipschitz_on_shrunkBall (D.loss_convex (θ t)) (D.loss_range (θ t))
        (inv_pos.mpr hT_pos) hy_norm hx'_norm
      have h1 : D.loss (θ t) y - D.loss (θ t) x' ≤ 1 / (T : ℝ) := by
        have hle := le_trans (le_abs_self _) hlip
        have hinv : 1 / (T : ℝ)⁻¹ = (T : ℝ) := by field_simp [hT_pos.ne']
        rw [hinv] at hle
        have hmul : (T : ℝ) * ‖y - x'‖ ≤ (T : ℝ) * ε :=
          mul_le_mul_of_nonneg_left (by rw [norm_sub_rev]; exact hy_dist) hT_pos.le
        have hte : (T : ℝ) * ε = 1 / (T : ℝ) := by dsimp [ε]; field_simp [hT_pos.ne']
        linarith
      have h2 : D.loss (θ t) x' ≤ D.loss (θ t) x.1 + (T : ℝ)⁻¹ * 1 :=
        convex_contraction_le (D.loss_convex (θ t)) (D.loss_range (θ t)) x.2
          (inv_nonneg.mpr hT_pos.le) (inv_le_one_of_one_le₀ (by linarith))
      have hinv1 : (T : ℝ)⁻¹ * 1 = 1 / (T : ℝ) := by rw [mul_one, one_div]
      have h2div : 1 / (T : ℝ) + 1 / (T : ℝ) = 2 / (T : ℝ) := by ring
      linarith
    have hsum_t : ∑ t : Fin T, D.loss (θ t) y ≤ (∑ t : Fin T, D.loss (θ t) x.1) + 2 := by
      calc ∑ t : Fin T, D.loss (θ t) y
          ≤ ∑ t : Fin T, (D.loss (θ t) x.1 + 2 / (T : ℝ)) := Finset.sum_le_sum fun t _ => hstep_t t
        _ = (∑ t : Fin T, D.loss (θ t) x.1) + (T : ℝ) * (2 / (T : ℝ)) := by
            rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        _ = (∑ t : Fin T, D.loss (θ t) x.1) + 2 := by field_simp [hT_pos.ne']
    linarith
  -- Step 3: For each `y ∈ N`, `S_y(θ) := ∑ t, (meanLoss D y - D.loss (θ t) y)` satisfies
  -- `E[exp(s S_y)] ≤ exp(T s² / 2)` for every `s ≥ 0`.
  let S : EuclideanSpace ℝ (Fin d) → (Fin T → D.Sample) → ℝ :=
    fun y θ => ∑ t : Fin T, (meanLoss D y - D.loss (θ t) y)
  have hS_meas : ∀ y, Measurable (S y) := fun y =>
    Finset.measurable_sum Finset.univ fun t _ =>
      measurable_const.sub (D.loss_measurable.comp ((measurable_pi_apply (X := fun _ : Fin T => D.Sample) t).prodMk measurable_const))
  have hS_bd : ∀ y ∈ N, ∀ θ, |S y θ| ≤ (T : ℝ) := fun y hy θ => by
    calc |∑ t : Fin T, (meanLoss D y - D.loss (θ t) y)|
        ≤ ∑ t : Fin T, |meanLoss D y - D.loss (θ t) y| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _t : Fin T, (1 : ℝ) := Finset.sum_le_sum fun t _ => by
          have h1 := (isConvexBoundedLoss_meanLoss D).2.2 y (hN_unit y hy)
          have h2 := D.loss_range (θ t) y (hN_unit y hy)
          rw [abs_le]; constructor <;> linarith
      _ = (T : ℝ) := by simp
  have hS_mgf : ∀ y ∈ N, ∀ s : ℝ, ∫ θ, Real.exp (s * S y θ) ∂μ ≤ Real.exp ((T : ℝ) * s ^ 2 / 2) := by
    intro y hy s
    -- Factor `exp(s * ∑ t, X_t)` across the `T` i.i.d. coordinates of `μ = Measure.pi fun _ => D.law`!
    have hfactor : (fun θ : Fin T → D.Sample => Real.exp (s * S y θ)) =
        fun θ => ∏ t : Fin T, Real.exp (s * (meanLoss D y - D.loss (θ t) y)) := by
      ext θ; dsimp [S]; rw [Finset.mul_sum, Real.exp_sum]
    rw [hfactor, MeasureTheory.integral_fintype_prod_eq_prod
      (f := fun (_ : Fin T) (ω : D.Sample) => Real.exp (s * (meanLoss D y - D.loss ω y)))]
    have h1d : ∫ ω : D.Sample, Real.exp (s * (meanLoss D y - D.loss ω y)) ∂D.law ≤
        Real.exp (s ^ 2 / 2) := by
      -- Since `|meanLoss D y - D.loss ω y| ≤ 1` and mean is `0`, `exp_le_cosh_add_sinh` gives `≤ cosh s ≤ exp(s²/2)`.
      have h1 : ∀ ω, |meanLoss D y - D.loss ω y| ≤ 1 := fun ω => by
        have ha := (isConvexBoundedLoss_meanLoss D).2.2 y (hN_unit y hy)
        have hb := D.loss_range ω y (hN_unit y hy)
        rw [abs_le]; constructor <;> linarith
      have hint_diff : Integrable (fun ω => meanLoss D y - D.loss ω y) D.law :=
        (integrable_const _).sub (integrable_loss_of_mem D (hN_unit y hy))
      have hzero_1d : ∫ ω, (meanLoss D y - D.loss ω y) ∂D.law = 0 := by
        rw [integral_sub (integrable_const _) (integrable_loss_of_mem D (hN_unit y hy)),
          integral_const, probReal_univ, one_smul, meanLoss_eq_of_mem D (hN_unit y hy), sub_self]
      have hint_exp : Integrable (fun ω => Real.exp (s * (meanLoss D y - D.loss ω y))) D.law :=
        Integrable.of_bound
          (Real.continuous_exp.measurable.comp (measurable_const.mul
            (measurable_const.sub (D.loss_measurable.comp (measurable_id.prodMk measurable_const))))).aestronglyMeasurable
          (Real.exp |s|) (Filter.Eventually.of_forall fun ω => by
            rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
            refine Real.exp_le_exp.mpr ?_
            calc s * (meanLoss D y - D.loss ω y) ≤ |s * (meanLoss D y - D.loss ω y)| := le_abs_self _
              _ = |s| * |meanLoss D y - D.loss ω y| := abs_mul _ _
              _ ≤ |s| * 1 := mul_le_mul_of_nonneg_left (h1 ω) (abs_nonneg s)
              _ = |s| := mul_one _)
      calc ∫ ω, Real.exp (s * (meanLoss D y - D.loss ω y)) ∂D.law
          ≤ ∫ ω, (Real.cosh (s * 1) + (meanLoss D y - D.loss ω y) / 1 * Real.sinh (s * 1)) ∂D.law :=
            integral_mono hint_exp ((integrable_const _).add ((hint_diff.div_const 1).mul_const _))
              fun ω => exp_le_cosh_add_sinh zero_lt_one (h1 ω)
        _ = Real.cosh s := by
            rw [integral_add (integrable_const _) ((hint_diff.div_const 1).mul_const _),
              integral_const, probReal_univ, one_smul, integral_mul_const, integral_div,
              hzero_1d, zero_div, zero_mul, add_zero, mul_one]
        _ ≤ Real.exp (s ^ 2 / 2) := cosh_le_exp_half_sq s
    calc ∏ _t : Fin T, ∫ ω : D.Sample, Real.exp (s * (meanLoss D y - D.loss ω y)) ∂D.law
        = (∫ ω : D.Sample, Real.exp (s * (meanLoss D y - D.loss ω y)) ∂D.law) ^ T := by simp
      _ ≤ (Real.exp (s ^ 2 / 2)) ^ T := pow_le_pow_left₀
          (integral_nonneg_of_ae (Filter.Eventually.of_forall fun _ => by
            dsimp only [Pi.zero_apply]; exact (Real.exp_pos _).le))
          h1d T
      _ = Real.exp ((T : ℝ) * s ^ 2 / 2) := by rw [← Real.exp_nat_mul]; congr 1; ring
  -- Step 4: Bound `E[sup_{y ∈ N} S y θ] ≤ √(2 T log N.card)` by log-sum-exp!
  let M_sup : (Fin T → D.Sample) → ℝ := fun θ => Finset.sup' N hN_nonempty fun y => S y θ
  have hM_meas : Measurable M_sup := by
    -- Induction on `Finset.sup'` via `Finset.measurable_sup'` or explicit finite induction.
    have haux : ∀ (F : Finset (EuclideanSpace ℝ (Fin d))) (hF : F.Nonempty),
        Measurable (fun θ => F.sup' hF fun y => S y θ) := by
      intro F hF
      refine Finset.Nonempty.cons_induction (fun a => ?_) (fun a s ha hs ih => ?_) hF
      · simpa using hS_meas a
      · have heq : (fun θ => (Finset.cons a s ha).sup' ⟨a, Finset.mem_cons_self a s⟩ fun y => S y θ) =
            fun θ => max (S a θ) (s.sup' hs fun y => S y θ) := by
          ext θ
          refine le_antisymm (Finset.sup'_le _ _ fun y hy => ?_) (max_le ?_ ?_)
          · simp only [Finset.mem_cons] at hy
            rcases hy with rfl | hys
            · exact le_max_left _ _
            · exact le_max_of_le_right (Finset.le_sup' (fun y => S y θ) hys)
          · exact Finset.le_sup' (fun y => S y θ) (Finset.mem_cons_self a s)
          · exact Finset.sup'_le _ _ fun y hys =>
              Finset.le_sup' (fun y => S y θ) (Finset.mem_cons_of_mem hys)
        rw [heq]; exact (hS_meas a).max ih
    exact haux N hN_nonempty
  have hM_bd : ∀ θ, |M_sup θ| ≤ (T : ℝ) := fun θ => by
    rw [abs_le]
    obtain ⟨y₀, hy₀⟩ := hN_nonempty
    constructor
    · have h1 : S y₀ θ ≤ M_sup θ := Finset.le_sup' (fun y => S y θ) hy₀
      linarith [(abs_le.mp (hS_bd y₀ hy₀ θ)).1]
    · exact Finset.sup'_le _ _ fun y hy => (abs_le.mp (hS_bd y hy θ)).2
  have hM_int : Integrable M_sup μ :=
    Integrable.of_bound hM_meas.aestronglyMeasurable (T : ℝ)
      (Filter.Eventually.of_forall fun θ => by simpa [Real.norm_eq_abs] using hM_bd θ)
  have hE_M_le : ∫ θ, M_sup θ ∂μ ≤ Real.sqrt (2 * (T : ℝ) * (d : ℝ) * Real.log (1 + 2 * (T : ℝ) ^ 2)) := by
    have hlog_bd : Real.log (N.card : ℝ) ≤ (d : ℝ) * Real.log (1 + 2 * (T : ℝ) ^ 2) := by
      have hcard_pos : (0 : ℝ) < N.card := Nat.cast_pos.mpr hN_nonempty.card_pos
      calc Real.log (N.card : ℝ) ≤ Real.log ((1 + 2 * (T : ℝ) ^ 2) ^ d) :=
            Real.log_le_log hcard_pos hN_card_le
        _ = (d : ℝ) * Real.log (1 + 2 * (T : ℝ) ^ 2) := by rw [Real.log_pow]
    have h12T : (1 : ℝ) < 1 + 2 * (T : ℝ) ^ 2 := by nlinarith
    have hlog_pos : 0 < Real.log (1 + 2 * (T : ℝ) ^ 2) := Real.log_pos h12T
    have hd_pos : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
    set L_net := (d : ℝ) * Real.log (1 + 2 * (T : ℝ) ^ 2)
    have hL_pos : 0 < L_net := mul_pos hd_pos hlog_pos
    set s := Real.sqrt (2 * L_net / (T : ℝ))
    have hs_pos : 0 < s := Real.sqrt_pos.mpr (by positivity)
    -- `exp(s * E[M_sup]) ≤ E[exp(s * M_sup)] ≤ ∑_{y ∈ N} E[exp(s * S y)] ≤ N.card * exp(T s² / 2)`.
    have hjensen : Real.exp (s * ∫ θ, M_sup θ ∂μ) ≤ ∫ θ, Real.exp (s * M_sup θ) ∂μ := by
      -- Tangent line of `exp` at `m = s * E[M_sup]`: `exp(m) * (1 + s M_sup θ - m) ≤ exp(s M_sup θ)`.
      set m := s * ∫ θ, M_sup θ ∂μ
      have hpt : ∀ θ, Real.exp m * (1 + (s * M_sup θ - m)) ≤ Real.exp (s * M_sup θ) := fun θ => by
        have h := Real.add_one_le_exp (s * M_sup θ - m)
        have hmul := mul_le_mul_of_nonneg_left h (Real.exp_pos m).le
        rw [← Real.exp_add] at hmul
        have : m + (s * M_sup θ - m) = s * M_sup θ := by ring
        rw [this] at hmul; linarith
      have hint_expM : Integrable (fun θ => Real.exp (s * M_sup θ)) μ :=
        Integrable.of_bound (Real.continuous_exp.measurable.comp (measurable_const.mul hM_meas)).aestronglyMeasurable
          (Real.exp (s * (T : ℝ))) (Filter.Eventually.of_forall fun θ => by
            rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
            exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (le_trans (le_abs_self _) (hM_bd θ)) hs_pos.le))
      have hint_sub : Integrable (fun θ => s * M_sup θ - m) μ :=
        (hM_int.const_mul s).sub (integrable_const m)
      have hint_lin : Integrable (fun θ => Real.exp m * (1 + (s * M_sup θ - m))) μ :=
        ((integrable_const (1 : ℝ)).add hint_sub).const_mul (Real.exp m)
      have hint_le := integral_mono hint_lin hint_expM hpt
      rw [integral_const_mul, integral_add (integrable_const (1 : ℝ)) hint_sub,
        integral_sub (hM_int.const_mul s) (integrable_const m), integral_const_mul,
        integral_const, integral_const, probReal_univ, one_smul, one_smul] at hint_le
      dsimp [m] at hint_le
      linarith
    have hsum_exp : ∫ θ, Real.exp (s * M_sup θ) ∂μ ≤ (N.card : ℝ) * Real.exp ((T : ℝ) * s ^ 2 / 2) := by
      have hpt : ∀ θ, Real.exp (s * M_sup θ) ≤ ∑ y ∈ N, Real.exp (s * S y θ) := by
        intro θ
        obtain ⟨y₀, hy₀, hmax⟩ := Finset.exists_mem_eq_sup' hN_nonempty (fun y => S y θ)
        have h1 : Real.exp (s * M_sup θ) = Real.exp (s * S y₀ θ) := by dsimp [M_sup]; rw [hmax]
        rw [h1]
        exact Finset.single_le_sum (f := fun y => Real.exp (s * S y θ)) (fun y _ => (Real.exp_pos _).le) hy₀
      have hint_expS : ∀ y ∈ N, Integrable (fun θ => Real.exp (s * S y θ)) μ := fun y hy =>
        Integrable.of_bound (Real.continuous_exp.measurable.comp (measurable_const.mul (hS_meas y))).aestronglyMeasurable
          (Real.exp (s * (T : ℝ))) (Filter.Eventually.of_forall fun θ => by
            rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
            exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (le_trans (le_abs_self _) (hS_bd y hy θ)) hs_pos.le))
      have hint_expM : Integrable (fun θ => Real.exp (s * M_sup θ)) μ :=
        Integrable.of_bound (Real.continuous_exp.measurable.comp (measurable_const.mul hM_meas)).aestronglyMeasurable
          (Real.exp (s * (T : ℝ))) (Filter.Eventually.of_forall fun θ => by
            rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
            exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (le_trans (le_abs_self _) (hM_bd θ)) hs_pos.le))
      calc ∫ θ, Real.exp (s * M_sup θ) ∂μ
          ≤ ∫ θ, (∑ y ∈ N, Real.exp (s * S y θ)) ∂μ :=
            integral_mono hint_expM (integrable_finsetSum N hint_expS) hpt
        _ = ∑ y ∈ N, ∫ θ, Real.exp (s * S y θ) ∂μ := integral_finsetSum N hint_expS
        _ ≤ ∑ _y ∈ N, Real.exp ((T : ℝ) * s ^ 2 / 2) := Finset.sum_le_sum fun y hy => hS_mgf y hy s
        _ = (N.card : ℝ) * Real.exp ((T : ℝ) * s ^ 2 / 2) := by simp
    have hlog_ineq : s * ∫ θ, M_sup θ ∂μ ≤ L_net + (T : ℝ) * s ^ 2 / 2 := by
      have hcard_pos : (0 : ℝ) < N.card := Nat.cast_pos.mpr hN_nonempty.card_pos
      have h1 : Real.exp (s * ∫ θ, M_sup θ ∂μ) ≤ Real.exp (Real.log (N.card : ℝ) + (T : ℝ) * s ^ 2 / 2) := by
        rw [Real.exp_add, Real.exp_log hcard_pos]
        exact le_trans hjensen hsum_exp
      have h2 := Real.exp_le_exp.mp h1
      linarith
    have hdiv := (le_div_iff₀' hs_pos).mpr hlog_ineq
    have hrhs_eq : (L_net + (T : ℝ) * s ^ 2 / 2) / s = Real.sqrt (2 * (T : ℝ) * L_net) := by
      have hs2 : s ^ 2 = 2 * L_net / (T : ℝ) := Real.sq_sqrt (by positivity)
      rw [hs2]
      have hnum : L_net + (T : ℝ) * (2 * L_net / (T : ℝ)) / 2 = 2 * L_net := by
        field_simp [hT_pos.ne']; ring
      rw [hnum]
      have hprod : s * Real.sqrt (2 * (T : ℝ) * L_net) = 2 * L_net := by
        dsimp [s]
        rw [← Real.sqrt_mul (by positivity)]
        have : 2 * L_net / (T : ℝ) * (2 * (T : ℝ) * L_net) = (2 * L_net) ^ 2 := by
          field_simp [hT_pos.ne']
        rw [this, Real.sqrt_sq (by positivity)]
      rw [div_eq_iff hs_pos.ne']
      linarith
    have hmul_assoc : 2 * (T : ℝ) * L_net = 2 * (T : ℝ) * (d : ℝ) * Real.log (1 + 2 * (T : ℝ) ^ 2) := by
      dsimp [L_net]; ring
    rw [hrhs_eq, hmul_assoc] at hdiv; exact hdiv
  -- Step 5: Combine `hpath_approx` and `hE_M_le`!
  have hpoint_gap : ∀ θ : Fin T → D.Sample,
      (T : ℝ) * (⨅ x : UnitBall d, meanLoss D x.1) - (⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1) ≤
        2 + M_sup θ := by
    intro θ
    have hbdd_mean : BddBelow (Set.range fun x : UnitBall d => meanLoss D x.1) :=
      ⟨0, by rintro _ ⟨x, rfl⟩; exact ((isConvexBoundedLoss_meanLoss D).2.2 x.1 x.2).1⟩
    obtain ⟨y₀, hy₀, hmin⟩ := Finset.exists_mem_eq_inf' hN_nonempty (fun y => ∑ t : Fin T, D.loss (θ t) y)
    have hf_le : (⨅ x : UnitBall d, meanLoss D x.1) ≤ meanLoss D y₀ :=
      ciInf_le hbdd_mean ⟨y₀, hN_unit y₀ hy₀⟩
    have hT_f_le : (T : ℝ) * (⨅ x : UnitBall d, meanLoss D x.1) ≤ (T : ℝ) * meanLoss D y₀ :=
      mul_le_mul_of_nonneg_left hf_le hT_pos.le
    have hSy0_eq : S y₀ θ = (T : ℝ) * meanLoss D y₀ - ∑ t : Fin T, D.loss (θ t) y₀ := by
      dsimp [S]
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hSy0_le : S y₀ θ ≤ M_sup θ := Finset.le_sup' (fun y => S y θ) hy₀
    have happrox := hpath_approx θ
    rw [hmin] at happrox
    linarith
  have hinf_meas : Measurable (fun θ : Fin T → D.Sample => ⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1) := by
    have heq : (fun θ : Fin T → D.Sample => ⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1) =
        fun θ => ⨅ n : ℕ, ∑ t : Fin T, D.loss (θ t) (openBallDenseSeq d n) := by
      ext θ
      have hconv_sum : ConvexOn ℝ (UnitBall d) (fun x => ∑ t : Fin T, D.loss (θ t) x) :=
        ⟨convex_unitBall, fun x hx y hy a b ha hb hab => by
          simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
          exact Finset.sum_le_sum fun t _ => by simpa [smul_eq_mul] using (D.loss_convex (θ t)).2 hx hy ha hb hab⟩
      have hbd_sum : ∀ x ∈ UnitBall d, 0 ≤ (∑ t : Fin T, D.loss (θ t) x) ∧
          (∑ t : Fin T, D.loss (θ t) x) ≤ (T : ℝ) := fun x hx =>
        ⟨Finset.sum_nonneg fun t _ => (D.loss_range (θ t) x hx).1, by
          calc ∑ t : Fin T, D.loss (θ t) x ≤ ∑ _t : Fin T, (1 : ℝ) :=
                Finset.sum_le_sum fun t _ => (D.loss_range (θ t) x hx).2
            _ = (T : ℝ) := by simp⟩
      exact iInf_unitBall_eq_denseSeq hconv_sum hbd_sum
    rw [heq]
    refine Measurable.iInf fun n => Finset.measurable_sum Finset.univ fun t _ => ?_
    exact D.loss_measurable.comp ((measurable_pi_apply (X := fun _ : Fin T => D.Sample) t).prodMk measurable_const)
  have hint_inf : Integrable (fun θ : Fin T → D.Sample =>
      ⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1) μ := by
    refine Integrable.of_bound hinf_meas.aestronglyMeasurable (T : ℝ) (Filter.Eventually.of_forall fun θ => ?_)
    have : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
    have hbdd : BddBelow (Set.range fun x : UnitBall d => ∑ t : Fin T, D.loss (θ t) x.1) :=
      ⟨0, by rintro _ ⟨x, rfl⟩; exact Finset.sum_nonneg fun t _ => (D.loss_range (θ t) x.1 x.2).1⟩
    have h0 : 0 ≤ ⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1 :=
      le_ciInf fun x => Finset.sum_nonneg fun t _ => (D.loss_range (θ t) x.1 x.2).1
    have hle : (⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1) ≤ (T : ℝ) := by
      calc (⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1)
          ≤ ∑ t : Fin T, D.loss (θ t) 0 := ciInf_le hbdd ⟨0, zero_mem_unitBall⟩
        _ ≤ ∑ _t : Fin T, (1 : ℝ) := Finset.sum_le_sum fun t _ => (D.loss_range (θ t) 0 zero_mem_unitBall).2
        _ = (T : ℝ) := by simp
    rw [Real.norm_eq_abs, abs_of_nonneg h0]; exact hle
  have hint_lhs : Integrable (fun θ : Fin T → D.Sample =>
      (T : ℝ) * (⨅ x : UnitBall d, meanLoss D x.1) - (⨅ x : UnitBall d, ∑ t : Fin T, D.loss (θ t) x.1)) μ :=
    (integrable_const _).sub hint_inf
  have hint_rhs : Integrable (fun θ : Fin T → D.Sample => (2 : ℝ) + M_sup θ) μ :=
    (integrable_const (2 : ℝ)).add hM_int
  have hint_gap := integral_mono hint_lhs hint_rhs hpoint_gap
  rw [integral_sub (integrable_const _) hint_inf, integral_add (integrable_const (2 : ℝ)) hM_int,
    integral_const, integral_const, probReal_univ, one_smul, one_smul] at hint_gap
  linarith

end RealizedComparatorGap

end ML2BCO
