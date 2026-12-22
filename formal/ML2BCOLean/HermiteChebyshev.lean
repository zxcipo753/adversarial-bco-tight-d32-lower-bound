module

public import ML2BCOLean.GaussianTools
public import Mathlib.RingTheory.Polynomial.Chebyshev
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Chebyshev.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
public import Mathlib.LinearAlgebra.Lagrange
public import Mathlib.RingTheory.Polynomial.Hermite.Basic
public import Mathlib.Analysis.SpecialFunctions.Gaussian.FourierTransform
public import Mathlib.MeasureTheory.Integral.IntegralEqImproper
public import Mathlib.MeasureTheory.Measure.HasOuterApproxClosed
public import Mathlib.MeasureTheory.Function.L2Space
public import Mathlib.Analysis.Calculus.Deriv.Polynomial

@[expose] public section

open scoped BigOperators ENNReal NNReal ProbabilityTheory Polynomial
open MeasureTheory ProbabilityTheory Set Filter Polynomial

namespace ML2BCO

/-! ### Part 1: Chebyshev–Markov endpoint derivative bound (Section 6.3) -/
section ChebyshevMarkov

private lemma one_sub_cos_ge {θ : ℝ} (h0 : 0 ≤ θ) (hπ : θ ≤ Real.pi) :
    2 * (θ / Real.pi) ^ 2 ≤ 1 - Real.cos θ := by
  have h1 : 1 - Real.cos θ = 2 * Real.sin (θ / 2) ^ 2 := by
    have hcos := Real.cos_two_mul' (θ / 2)
    have hsq := Real.sin_sq_add_cos_sq (θ / 2)
    have h2 : 2 * (θ / 2) = θ := by ring
    rw [h2] at hcos
    linarith
  have hsin : θ / Real.pi ≤ Real.sin (θ / 2) := by
    have h := Real.mul_le_sin (by linarith : 0 ≤ θ / 2) (by linarith : θ / 2 ≤ Real.pi / 2)
    have heq : 2 / Real.pi * (θ / 2) = θ / Real.pi := by field_simp [Real.pi_ne_zero]
    linarith
  have hnn : 0 ≤ θ / Real.pi := div_nonneg h0 Real.pi_pos.le
  rw [h1]
  have hsq_le : (θ / Real.pi) ^ 2 ≤ Real.sin (θ / 2) ^ 2 :=
    pow_le_pow_left₀ hnn hsin 2
  linarith

private lemma sum_inv_sq_le_two (N : ℕ) :
    ∑ j ∈ Finset.Icc 1 N, (1 : ℝ) / (j : ℝ) ^ 2 ≤ 2 := by
  induction N with
  | zero => simp
  | succ n ih =>
      cases n with
      | zero => simp
      | succ m =>
          have hsub : Finset.Icc 1 (m + 2) = insert (m + 2) (Finset.Icc 1 (m + 1)) := by
            ext k; simp only [Finset.mem_Icc, Finset.mem_insert]; omega
          have hnot : m + 2 ∉ Finset.Icc 1 (m + 1) := by simp
          -- Stronger inductive claim: `∑_{j=1}^N 1/j^2 ≤ 2 - 1/N` for `N ≥ 1`.
          have hstrong : ∀ k : ℕ, 1 ≤ k →
              ∑ j ∈ Finset.Icc 1 k, (1 : ℝ) / (j : ℝ) ^ 2 ≤ 2 - 1 / (k : ℝ) := by
            intro k hk
            induction k with
            | zero => omega
            | succ r ihr =>
                cases r with
                | zero => norm_num
                | succ r' =>
                    have h1 : Finset.Icc 1 (r' + 2) = insert (r' + 2) (Finset.Icc 1 (r' + 1)) := by
                      ext x; simp only [Finset.mem_Icc, Finset.mem_insert]; omega
                    have h2 : r' + 2 ∉ Finset.Icc 1 (r' + 1) := by simp
                    rw [h1, Finset.sum_insert h2]
                    have hr := ihr (by omega)
                    have hpos1 : (0 : ℝ) < (r' + 1 : ℕ) := by positivity
                    have hpos2 : (0 : ℝ) < (r' + 2 : ℕ) := by positivity
                    have hstep : (1 : ℝ) / ((r' + 2 : ℕ) : ℝ) ^ 2 ≤
                        1 / ((r' + 1 : ℕ) : ℝ) - 1 / ((r' + 2 : ℕ) : ℝ) := by
                      rw [div_sub_div _ _ hpos1.ne' hpos2.ne', div_le_div_iff₀ (by positivity) (by positivity)]
                      push_cast
                      nlinarith
                    linarith
          have h := hstrong (m + 2) (by omega)
          have hpos : (0 : ℝ) < 1 / ((m + 2 : ℕ) : ℝ) := by positivity
          linarith

/-- Chebyshev–Markov endpoint derivative inequality on `[-1, 1]`:
every real polynomial `p` of degree `≤ N` (`N ≥ 1`) with `|p(x)| ≤ M` on `[-1, 1]`
satisfies `|p'(1)| ≤ 4 M N^2`. -/
theorem chebyshev_markov_endpoint_Icc {N : ℕ} (hN : 1 ≤ N)
    (p : Polynomial ℝ) (hdeg : p.natDegree ≤ N) {M : ℝ} (hM : 0 ≤ M)
    (hbd : ∀ x ∈ Set.Icc (-1 : ℝ) 1, |p.eval x| ≤ M) :
    |(Polynomial.derivative p).eval 1| ≤ 4 * M * (N : ℝ) ^ 2 := by
  have hN_pos : (0 : ℝ) < N := by positivity
  -- Chebyshev–Lobatto nodes `v j = cos (j π / N)` for `j : Fin (N + 1)`.
  let v : Fin (N + 1) → ℝ := fun j => Real.cos ((j.1 : ℝ) * Real.pi / (N : ℝ))
  have hv_mem : ∀ j : Fin (N + 1), v j ∈ Set.Icc (-1 : ℝ) 1 := fun j =>
    ⟨Real.neg_one_le_cos _, Real.cos_le_one _⟩
  have hv_zero : v ⟨0, Nat.succ_pos N⟩ = 1 := by simp [v]
  have hv_last : v ⟨N, Nat.lt_succ_self N⟩ = -1 := by
    dsimp [v]
    rw [mul_div_cancel_left₀ _ hN_pos.ne', Real.cos_pi]
  have hv_inj : Set.InjOn v (Finset.univ : Finset (Fin (N + 1))) := by
    intro i _ j _ hij
    have hi_mem : (i.1 : ℝ) * Real.pi / (N : ℝ) ∈ Set.Icc 0 Real.pi := by
      refine ⟨by positivity, ?_⟩
      rw [div_le_iff₀ hN_pos]
      have : (i.1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast Nat.le_of_lt_succ i.2
      nlinarith [Real.pi_pos]
    have hj_mem : (j.1 : ℝ) * Real.pi / (N : ℝ) ∈ Set.Icc 0 Real.pi := by
      refine ⟨by positivity, ?_⟩
      rw [div_le_iff₀ hN_pos]
      have : (j.1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast Nat.le_of_lt_succ j.2
      nlinarith [Real.pi_pos]
    have harg : (i.1 : ℝ) * Real.pi / (N : ℝ) = (j.1 : ℝ) * Real.pi / (N : ℝ) :=
      Real.strictAntiOn_cos.injOn hi_mem hj_mem hij
    have hnat : (i.1 : ℝ) = (j.1 : ℝ) := by
      have h1 := congrArg (fun x => x * (N : ℝ) / Real.pi) harg
      field_simp [hN_pos.ne', Real.pi_ne_zero] at h1
      exact h1
    exact Fin.ext (Nat.cast_injective hnat)
  -- Lagrange interpolation: `p = ∑ j, C (p.eval (v j)) * Lagrange.basis Finset.univ v j`.
  have hp_interp : p = Lagrange.interpolate Finset.univ v (fun j => p.eval (v j)) := by
    refine Polynomial.eq_of_degrees_lt_of_eval_index_eq Finset.univ hv_inj ?_ ?_ (fun j _ => ?_)
    · calc p.degree ≤ (p.natDegree : WithBot ℕ) := Polynomial.degree_le_natDegree
        _ ≤ (N : WithBot ℕ) := WithBot.coe_le_coe.mpr hdeg
        _ < ((Finset.univ : Finset (Fin (N + 1))).card : WithBot ℕ) := by
            simp only [Finset.card_univ, Fintype.card_fin]
            exact WithBot.coe_lt_coe.mpr (Nat.lt_succ_self N)
    · exact Lagrange.degree_interpolate_lt _ hv_inj
    · rw [Lagrange.eval_interpolate_at_node _ hv_inj (Finset.mem_univ j)]
  -- Nodal polynomial `q = (X^2 - 1) * derivative (T ℝ N)`.
  let TN : Polynomial ℝ := Polynomial.Chebyshev.T ℝ (N : ℤ)
  let q : Polynomial ℝ := (X ^ 2 - 1) * Polynomial.derivative TN
  have hT_deg : TN.natDegree = N := by
    simp [TN]
  have hq_roots : ∀ j : Fin (N + 1), q.eval (v j) = 0 := by
    intro j
    dsimp [q]
    rw [Polynomial.eval_mul, Polynomial.eval_sub, Polynomial.eval_pow, Polynomial.eval_X,
      Polynomial.eval_one]
    by_cases hj0 : j.1 = 0
    · have hj_eq : j = ⟨0, Nat.succ_pos N⟩ := Fin.ext hj0
      rw [hj_eq, hv_zero]; ring
    · by_cases hjN : j.1 = N
      · have hj_eq : j = ⟨N, Nat.lt_succ_self N⟩ := Fin.ext hjN
        rw [hj_eq, hv_last]; ring
      · have hθ_pos : 0 < (j.1 : ℝ) * Real.pi / (N : ℝ) := by
          have : (0 : ℝ) < j.1 := Nat.cast_pos.mpr (by omega)
          positivity
        have hθ_lt : (j.1 : ℝ) * Real.pi / (N : ℝ) < Real.pi := by
          rw [div_lt_iff₀ hN_pos]
          have : (j.1 : ℝ) < (N : ℝ) := by exact_mod_cast (show j.1 < N by omega)
          nlinarith [Real.pi_pos]
        have hsin_ne : Real.sin ((j.1 : ℝ) * Real.pi / (N : ℝ)) ≠ 0 :=
          (Real.sin_pos_of_pos_of_lt_pi hθ_pos hθ_lt).ne'
        have hU : (Polynomial.Chebyshev.U ℝ ((N : ℤ) - 1)).eval (v j) = 0 := by
          have h := Polynomial.Chebyshev.U_real_cos (n := (N : ℤ) - 1)
            (θ := (j.1 : ℝ) * Real.pi / (N : ℝ))
          have harg : ((((N : ℤ) - 1 : ℤ) : ℝ) + 1) * ((j.1 : ℝ) * Real.pi / (N : ℝ)) =
              (j.1 : ℝ) * Real.pi := by
            push_cast; field_simp [hN_pos.ne']; ring
          rw [harg, Real.sin_nat_mul_pi] at h
          exact (mul_eq_zero.mp h).resolve_right hsin_ne
        have hdT : (Polynomial.derivative TN).eval (v j) = 0 := by
          dsimp [TN]
          rw [Polynomial.Chebyshev.T_derivative_eq_U, Polynomial.eval_mul, Polynomial.eval_intCast,
            hU, mul_zero]
        rw [hdT, mul_zero]
  have hq_deg_le : q.natDegree ≤ N + 1 := by
    have hdT_deg : (Polynomial.derivative TN).natDegree ≤ N - 1 := by
      have h1 := Polynomial.natDegree_derivative_le TN
      omega
    calc q.natDegree ≤ (X ^ 2 - 1 : Polynomial ℝ).natDegree + (Polynomial.derivative TN).natDegree :=
          Polynomial.natDegree_mul_le
      _ ≤ 2 + (N - 1) := by
          have h2 : (X ^ 2 - 1 : Polynomial ℝ).natDegree ≤ 2 := by compute_degree!
          omega
      _ = N + 1 := by omega
  -- Evaluate `q'` at every node `v j`.
  have hq'_val : ∀ j : Fin (N + 1),
      (Polynomial.derivative q).eval (v j) =
        if j.1 = 0 then 2 * (N : ℝ) ^ 2
        else if j.1 = N then (-1 : ℝ) ^ N * (2 * (N : ℝ) ^ 2)
        else (-1 : ℝ) ^ j.1 * (N : ℝ) ^ 2 := by
    intro j
    have hq_deriv : Polynomial.derivative q =
        2 * X * Polynomial.derivative TN + (X ^ 2 - 1) * Polynomial.derivative (Polynomial.derivative TN) := by
      dsimp [q]
      rw [Polynomial.derivative_mul, Polynomial.derivative_sub, Polynomial.derivative_X_pow,
        Polynomial.derivative_one]
      simp only [Nat.cast_ofNat, sub_zero, map_ofNat]
      ring
    rw [hq_deriv, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_mul,
      Polynomial.eval_ofNat, Polynomial.eval_X, Polynomial.eval_mul, Polynomial.eval_sub,
      Polynomial.eval_pow, Polynomial.eval_X, Polynomial.eval_one]
    have hode := congrArg (Polynomial.eval (v j))
      (Polynomial.Chebyshev.one_sub_X_sq_mul_derivative_derivative_T_eq_poly_in_T (R := ℝ) (N : ℤ))
    simp only [Function.iterate_succ, Function.iterate_zero, Function.comp_apply, id_eq,
      Polynomial.eval_mul, Polynomial.eval_sub, Polynomial.eval_one, Polynomial.eval_pow,
      Polynomial.eval_X, Polynomial.eval_intCast] at hode
    by_cases hj0 : j.1 = 0
    · simp only [hj0, ↓reduceIte]
      have hj_eq : j = ⟨0, Nat.succ_pos N⟩ := Fin.ext hj0
      rw [hj_eq, hv_zero]
      have hd1 : (Polynomial.derivative TN).eval 1 = (N : ℝ) ^ 2 := by
        simpa [TN] using Polynomial.Chebyshev.derivative_T_eval_one (R := ℝ) (N : ℤ)
      rw [hd1]; ring
    · simp only [hj0, ↓reduceIte]
      by_cases hjN : j.1 = N
      · simp only [hjN, ↓reduceIte]
        have hj_eq : j = ⟨N, Nat.lt_succ_self N⟩ := Fin.ext hjN
        rw [hj_eq, hv_last]
        have hparity : (Polynomial.derivative TN).eval (-1) = (-1 : ℝ) ^ (N - 1) * (N : ℝ) ^ 2 := by
          have hneg : ∀ x : ℝ, (Polynomial.derivative TN).eval (-x) =
              (-1 : ℝ) ^ (N - 1) * (Polynomial.derivative TN).eval x := by
            intro x
            have hTneg : TN.comp (-X) = C (((N : ℤ).negOnePow : ℝ)) * TN := by
              apply Polynomial.funext; intro y
              simp only [Polynomial.eval_comp, Polynomial.eval_neg, Polynomial.eval_X,
                Polynomial.eval_mul, Polynomial.eval_C]
              simp [TN]
            have hd := congrArg (fun f => (Polynomial.derivative f).eval x) hTneg
            simp only [Polynomial.derivative_comp, Polynomial.derivative_neg, Polynomial.derivative_X,
              Polynomial.derivative_mul, Polynomial.derivative_C, zero_mul, zero_add,
              Polynomial.eval_mul, Polynomial.eval_comp, Polynomial.eval_neg, Polynomial.eval_X,
              Polynomial.eval_one, Polynomial.eval_C] at hd
            have hpow : (((N : ℤ).negOnePow : ℝ)) = (-1 : ℝ) ^ N := by
              simp [Int.negOnePow_def]
            rw [hpow] at hd
            have hsign : -((-1 : ℝ) ^ N) = (-1 : ℝ) ^ (N - 1) := by
              cases N with
              | zero => omega
              | succ m => simp [pow_succ]
            have hd' : (Polynomial.derivative TN).eval (-x) = -((-1 : ℝ) ^ N) * (Polynomial.derivative TN).eval x := by
              linarith
            rw [hd', hsign]
          have hd1 : (Polynomial.derivative TN).eval 1 = (N : ℝ) ^ 2 := by
            simpa [TN] using Polynomial.Chebyshev.derivative_T_eval_one (R := ℝ) (N : ℤ)
          simpa [hd1] using hneg 1
        rw [hparity]
        have hpow_eq : 2 * (-1 : ℝ) * ((-1 : ℝ) ^ (N - 1) * (N : ℝ) ^ 2) +
            ((-1 : ℝ) ^ 2 - 1) * (Polynomial.derivative (Polynomial.derivative TN)).eval (-1) =
            (-1 : ℝ) ^ N * (2 * (N : ℝ) ^ 2) := by
          cases N with
          | zero => omega
          | succ m =>
              simp only [Nat.add_sub_cancel]
              rw [pow_succ]; ring
        exact hpow_eq
      · simp only [hjN, ↓reduceIte]
        -- Interior node `1 ≤ j ≤ N - 1`: `TN'(v j) = 0` and `(v j^2 - 1) TN''(v j) = N^2 TN(v j)`!
        have hθ_pos : 0 < (j.1 : ℝ) * Real.pi / (N : ℝ) := by
          have : (0 : ℝ) < j.1 := Nat.cast_pos.mpr (by omega)
          positivity
        have hθ_lt : (j.1 : ℝ) * Real.pi / (N : ℝ) < Real.pi := by
          rw [div_lt_iff₀ hN_pos]
          have : (j.1 : ℝ) < (N : ℝ) := by exact_mod_cast (show j.1 < N by omega)
          nlinarith [Real.pi_pos]
        have hsin_ne : Real.sin ((j.1 : ℝ) * Real.pi / (N : ℝ)) ≠ 0 :=
          (Real.sin_pos_of_pos_of_lt_pi hθ_pos hθ_lt).ne'
        have hU : (Polynomial.Chebyshev.U ℝ ((N : ℤ) - 1)).eval (v j) = 0 := by
          have h := Polynomial.Chebyshev.U_real_cos (n := (N : ℤ) - 1)
            (θ := (j.1 : ℝ) * Real.pi / (N : ℝ))
          have harg : ((((N : ℤ) - 1 : ℤ) : ℝ) + 1) * ((j.1 : ℝ) * Real.pi / (N : ℝ)) =
              (j.1 : ℝ) * Real.pi := by
            push_cast; field_simp [hN_pos.ne']; ring
          rw [harg, Real.sin_nat_mul_pi] at h
          exact (mul_eq_zero.mp h).resolve_right hsin_ne
        have hdT : (Polynomial.derivative TN).eval (v j) = 0 := by
          dsimp [TN]
          rw [Polynomial.Chebyshev.T_derivative_eq_U, Polynomial.eval_mul, Polynomial.eval_intCast,
            hU, mul_zero]
        have hTval : TN.eval (v j) = (-1 : ℝ) ^ j.1 := by
          dsimp [TN, v]
          rw [Polynomial.Chebyshev.T_real_cos]
          have harg : ((N : ℤ) : ℝ) * ((j.1 : ℝ) * Real.pi / (N : ℝ)) = (j.1 : ℝ) * Real.pi := by
            push_cast; field_simp [hN_pos.ne']
          rw [harg, Real.cos_nat_mul_pi]
        dsimp only [TN] at hdT hTval ⊢
        rw [hdT, hTval] at hode
        push_cast at hode
        rw [hdT]
        linarith
  -- Key factorization: for every `j : Fin (N + 1)`,
  -- `q = C (q'.eval (v j)) * (X - C (v j)) * Lagrange.basis Finset.univ v j`.
  have hq_fac : ∀ j : Fin (N + 1),
      q = C ((Polynomial.derivative q).eval (v j)) * (X - C (v j)) *
        Lagrange.basis Finset.univ v j := by
    intro j
    obtain ⟨r, hr⟩ := Polynomial.dvd_iff_isRoot.mpr (hq_roots j)
    -- `r` has degree `≤ N` (in fact `< N + 1`).
    have hr_deg : r.degree < ((Finset.univ : Finset (Fin (N + 1))).card : WithBot ℕ) := by
      by_cases hr0 : r = 0
      · simp [hr0]
      · have hlin_deg : (X - C (v j) : Polynomial ℝ).natDegree = 1 := Polynomial.natDegree_X_sub_C _
        have hq_nd : q.natDegree = 1 + r.natDegree := by
          rw [hr, Polynomial.natDegree_mul (Polynomial.X_sub_C_ne_zero _) hr0, hlin_deg]
        have hr_le : r.natDegree ≤ N := by omega
        calc r.degree ≤ (r.natDegree : WithBot ℕ) := Polynomial.degree_le_natDegree
          _ ≤ (N : WithBot ℕ) := WithBot.coe_le_coe.mpr hr_le
          _ < ((Finset.univ : Finset (Fin (N + 1))).card : WithBot ℕ) := by
              simp only [Finset.card_univ, Fintype.card_fin]
              exact WithBot.coe_lt_coe.mpr (Nat.lt_succ_self N)
    have hr_eval : ∀ k : Fin (N + 1),
        r.eval (v k) = (C ((Polynomial.derivative q).eval (v j)) *
          Lagrange.basis Finset.univ v j).eval (v k) := by
      intro k
      rw [Polynomial.eval_mul, Polynomial.eval_C]
      by_cases hkj : k = j
      · subst hkj
        rw [Lagrange.eval_basis_self hv_inj (Finset.mem_univ k), mul_one]
        have hd := congrArg (fun f => (Polynomial.derivative f).eval (v k)) hr
        simp only [Polynomial.derivative_mul, Polynomial.derivative_sub, Polynomial.derivative_X,
          Polynomial.derivative_C, sub_zero, one_mul, Polynomial.eval_add, Polynomial.eval_mul,
          Polynomial.eval_sub, Polynomial.eval_X, Polynomial.eval_C, sub_self, zero_mul, add_zero] at hd
        exact hd.symm
      · rw [Lagrange.eval_basis_of_ne (Ne.symm hkj) (Finset.mem_univ k), mul_zero]
        have hk0 := hq_roots k
        rw [hr, Polynomial.eval_mul, Polynomial.eval_sub, Polynomial.eval_X, Polynomial.eval_C] at hk0
        have hne : v k - v j ≠ 0 := sub_ne_zero.mpr (fun heq => hkj (hv_inj (Finset.mem_univ k) (Finset.mem_univ j) heq))
        exact (mul_eq_zero.mp hk0).resolve_left hne
    have hRHS_deg : (C ((Polynomial.derivative q).eval (v j)) *
        Lagrange.basis Finset.univ v j).degree <
        ((Finset.univ : Finset (Fin (N + 1))).card : WithBot ℕ) := by
      have hlb_deg : (Lagrange.basis Finset.univ v j).natDegree = N := by
        have hd := Lagrange.degree_basis hv_inj (Finset.mem_univ j)
        simp only [Finset.card_univ, Fintype.card_fin, Nat.add_sub_cancel] at hd
        exact Polynomial.natDegree_eq_of_degree_eq_some hd
      have hnd : (C ((Polynomial.derivative q).eval (v j)) * Lagrange.basis Finset.univ v j).natDegree ≤ N :=
        (Polynomial.natDegree_C_mul_le _ _).trans hlb_deg.le
      calc (C ((Polynomial.derivative q).eval (v j)) * Lagrange.basis Finset.univ v j).degree
          ≤ ((C ((Polynomial.derivative q).eval (v j)) * Lagrange.basis Finset.univ v j).natDegree : WithBot ℕ) :=
            Polynomial.degree_le_natDegree
        _ ≤ (N : WithBot ℕ) := WithBot.coe_le_coe.mpr hnd
        _ < ((Finset.univ : Finset (Fin (N + 1))).card : WithBot ℕ) := by
            simp only [Finset.card_univ, Fintype.card_fin]
            exact WithBot.coe_lt_coe.mpr (Nat.lt_succ_self N)
    have hr_eq : r = C ((Polynomial.derivative q).eval (v j)) * Lagrange.basis Finset.univ v j :=
      Polynomial.eq_of_degrees_lt_of_eval_index_eq Finset.univ hv_inj hr_deg hRHS_deg fun k _ => hr_eval k
    conv_lhs => rw [hr, hr_eq]
    ring
  -- Bound `|(Lagrange.basis Finset.univ v j)'.eval 1|` for all `j ≠ 0`!
  let j0 : Fin (N + 1) := ⟨0, Nat.succ_pos N⟩
  have hbasis_deriv_le : ∀ j : Fin (N + 1), j ≠ j0 →
      |(Polynomial.derivative (Lagrange.basis Finset.univ v j)).eval 1| ≤
        2 / (1 - v j) := by
    intro j hj
    have hj_pos : 0 < j.1 := by
      by_contra h0; exact hj (Fin.ext (by dsimp [j0]; omega))
    have h1sub_pos : 0 < 1 - v j := by
      have hlt : v j < v j0 := by
        refine Real.strictAntiOn_cos ⟨by positivity, by simp [j0, Real.pi_pos.le]⟩
          ⟨by positivity, ?_⟩ ?_
        · rw [div_le_iff₀ hN_pos]
          have : (j.1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast Nat.le_of_lt_succ j.2
          nlinarith [Real.pi_pos]
        · have : (0 : ℝ) < j.1 := Nat.cast_pos.mpr hj_pos
          dsimp [j0]; simp only [Nat.cast_zero, zero_mul, zero_div]
          positivity
      rw [hv_zero] at hlt
      linarith
    have hd := congrArg (fun f => (Polynomial.derivative f).eval 1) (hq_fac j)
    have hLj1 : (Lagrange.basis Finset.univ v j).eval 1 = 0 := by
      rw [← hv_zero]
      exact Lagrange.eval_basis_of_ne hj (Finset.mem_univ j0)
    simp only [Polynomial.derivative_mul, Polynomial.derivative_C, zero_mul, zero_add,
      Polynomial.derivative_sub, Polynomial.derivative_X, sub_zero, mul_one,
      Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_sub,
      Polynomial.eval_X, hLj1, mul_zero, zero_add] at hd
    have hq'1 : (Polynomial.derivative q).eval 1 = 2 * (N : ℝ) ^ 2 := by
      have h := hq'_val j0
      dsimp only [j0] at h
      rw [hv_zero] at h
      simpa using h
    have hq'j_ge : (N : ℝ) ^ 2 ≤ |(Polynomial.derivative q).eval (v j)| := by
      rw [hq'_val j]
      have hj0' : j.1 ≠ 0 := by omega
      simp only [hj0', ↓reduceIte]
      split_ifs
      · rw [abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul, abs_of_nonneg (by positivity)]
        nlinarith
      · rw [abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul, abs_of_nonneg (by positivity)]
    have habs : 2 * (N : ℝ) ^ 2 = |(Polynomial.derivative q).eval (v j)| * (1 - v j) *
        |(Polynomial.derivative (Lagrange.basis Finset.univ v j)).eval 1| := by
      have h1 := congrArg abs hd
      rw [hq'1, abs_of_nonneg (by positivity), abs_mul, abs_mul, abs_of_pos h1sub_pos] at h1
      exact h1
    have hq'j_pos : 0 < |(Polynomial.derivative q).eval (v j)| := lt_of_lt_of_le (by positivity) hq'j_ge
    have hden_pos : 0 < |(Polynomial.derivative q).eval (v j)| * (1 - v j) := mul_pos hq'j_pos h1sub_pos
    have hval : |(Polynomial.derivative (Lagrange.basis Finset.univ v j)).eval 1| =
        2 * (N : ℝ) ^ 2 / (|(Polynomial.derivative q).eval (v j)| * (1 - v j)) := by
      rw [eq_div_iff hden_pos.ne']
      linarith
    rw [hval, div_le_div_iff₀ hden_pos h1sub_pos]
    nlinarith
  -- Sum the nonendpoint bounds using `1 - cos(j π / N) ≥ 2 j^2 / N^2` and `∑ 1/j^2 ≤ 2`.
  have hsum_ne : ∑ j ∈ Finset.univ.erase j0,
      |(Polynomial.derivative (Lagrange.basis Finset.univ v j)).eval 1| ≤ 2 * (N : ℝ) ^ 2 := by
    calc ∑ j ∈ Finset.univ.erase j0,
            |(Polynomial.derivative (Lagrange.basis Finset.univ v j)).eval 1|
        ≤ ∑ j ∈ Finset.univ.erase j0, 2 / (1 - v j) :=
          Finset.sum_le_sum fun j hj => hbasis_deriv_le j (Finset.mem_erase.mp hj).1
      _ ≤ ∑ j ∈ Finset.univ.erase j0, (N : ℝ) ^ 2 / (j.1 : ℝ) ^ 2 := by
          refine Finset.sum_le_sum fun j hj => ?_
          have hj_ne : j ≠ j0 := (Finset.mem_erase.mp hj).1
          have hj_pos : 0 < j.1 := by by_contra h0; exact hj_ne (Fin.ext (by dsimp [j0]; omega))
          have hcos := one_sub_cos_ge (θ := (j.1 : ℝ) * Real.pi / (N : ℝ)) (by positivity) (by
            rw [div_le_iff₀ hN_pos]
            have : (j.1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast Nat.le_of_lt_succ j.2
            nlinarith [Real.pi_pos])
          have harg : (j.1 : ℝ) * Real.pi / (N : ℝ) / Real.pi = (j.1 : ℝ) / (N : ℝ) := by
            field_simp [Real.pi_ne_zero]
          rw [harg] at hcos
          have hden_pos : 0 < 2 * ((j.1 : ℝ) / (N : ℝ)) ^ 2 := by
            have : (0 : ℝ) < j.1 := Nat.cast_pos.mpr hj_pos
            positivity
          calc 2 / (1 - v j) ≤ 2 / (2 * ((j.1 : ℝ) / (N : ℝ)) ^ 2) :=
                div_le_div_of_nonneg_left zero_le_two hden_pos hcos
            _ = (N : ℝ) ^ 2 / (j.1 : ℝ) ^ 2 := by
                have hj_ne0 : (j.1 : ℝ) ≠ 0 := (Nat.cast_pos.mpr hj_pos).ne'
                field_simp [hN_pos.ne', hj_ne0]
      _ = (N : ℝ) ^ 2 * ∑ j ∈ Finset.Icc 1 N, (1 : ℝ) / (j : ℝ) ^ 2 := by
          rw [Finset.mul_sum]
          refine Finset.sum_bij (fun j _ => j.1) ?_ ?_ ?_ ?_
          · intro j hj
            have hj_ne : j ≠ j0 := (Finset.mem_erase.mp hj).1
            simp only [Finset.mem_Icc]
            have hlt := j.2
            have : j.1 ≠ 0 := fun h0 => hj_ne (Fin.ext h0)
            omega
          · intro j₁ _ j₂ _ h; exact Fin.ext h
          · intro k hk
            simp only [Finset.mem_Icc] at hk
            refine ⟨⟨k, by omega⟩, Finset.mem_erase.mpr ⟨fun h => by
              have := congrArg Fin.val h; dsimp [j0] at this; omega, Finset.mem_univ _⟩, rfl⟩
          · intro j _; ring
      _ ≤ (N : ℝ) ^ 2 * 2 := mul_le_mul_of_nonneg_left (sum_inv_sq_le_two N) (by positivity)
      _ = 2 * (N : ℝ) ^ 2 := by ring
  -- Endpoint `j = 0`: `L_0'(1) = -∑_{j ≠ 0} L_j'(1)`.
  have hsum_L : ∑ j : Fin (N + 1), (Polynomial.derivative (Lagrange.basis Finset.univ v j)).eval 1 = 0 := by
    have h1 := Lagrange.sum_basis hv_inj (Finset.univ_nonempty : (Finset.univ : Finset (Fin (N + 1))).Nonempty)
    have hd := congrArg (fun f => (Polynomial.derivative f).eval 1) h1
    simp only [map_sum, Polynomial.eval_finsetSum, Polynomial.derivative_one, Polynomial.eval_zero] at hd
    exact hd
  have hL0_le : |(Polynomial.derivative (Lagrange.basis Finset.univ v j0)).eval 1| ≤ 2 * (N : ℝ) ^ 2 := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j0)] at hsum_L
    have heq : (Polynomial.derivative (Lagrange.basis Finset.univ v j0)).eval 1 =
        -(∑ j ∈ Finset.univ.erase j0, (Polynomial.derivative (Lagrange.basis Finset.univ v j)).eval 1) := by
      linarith
    rw [heq, abs_neg]
    exact le_trans (Finset.abs_sum_le_sum_abs _ _) hsum_ne
  -- Differentiate the Lagrange interpolation formula at `1`.
  have hp_deriv : (Polynomial.derivative p).eval 1 =
      ∑ j : Fin (N + 1), p.eval (v j) * (Polynomial.derivative (Lagrange.basis Finset.univ v j)).eval 1 := by
    conv_lhs => rw [hp_interp]
    rw [Lagrange.interpolate_apply, map_sum, Polynomial.eval_finsetSum]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp [Polynomial.derivative_mul, Polynomial.derivative_C]
  rw [hp_deriv]
  calc |∑ j : Fin (N + 1), p.eval (v j) * (Polynomial.derivative (Lagrange.basis Finset.univ v j)).eval 1|
      ≤ ∑ j : Fin (N + 1), |p.eval (v j) * (Polynomial.derivative (Lagrange.basis Finset.univ v j)).eval 1| :=
        Finset.abs_sum_le_sum_abs _ _
    _ = ∑ j : Fin (N + 1), |p.eval (v j)| * |(Polynomial.derivative (Lagrange.basis Finset.univ v j)).eval 1| := by
        simp_rw [abs_mul]
    _ ≤ ∑ j : Fin (N + 1), M * |(Polynomial.derivative (Lagrange.basis Finset.univ v j)).eval 1| :=
        Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (hbd (v j) (hv_mem j)) (abs_nonneg _)
    _ = M * (|(Polynomial.derivative (Lagrange.basis Finset.univ v j0)).eval 1| +
          ∑ j ∈ Finset.univ.erase j0, |(Polynomial.derivative (Lagrange.basis Finset.univ v j)).eval 1|) := by
        rw [← Finset.mul_sum, ← Finset.add_sum_erase _ _ (Finset.mem_univ j0)]
    _ ≤ M * (2 * (N : ℝ) ^ 2 + 2 * (N : ℝ) ^ 2) :=
        mul_le_mul_of_nonneg_left (add_le_add hL0_le hsum_ne) hM
    _ = 4 * M * (N : ℝ) ^ 2 := by ring

/-- Rescaled Chebyshev–Markov endpoint derivative bound on `[0, 1/2]`:
every polynomial `p` of degree `≤ N` (`N ≥ 1`) with `|p(r)| ≤ M` on `[0, 1/2]`
satisfies `|p'(0)| ≤ 16 M N^2`. -/
theorem chebyshev_markov_endpoint_half {N : ℕ} (hN : 1 ≤ N)
    (p : Polynomial ℝ) (hdeg : p.natDegree ≤ N) {M : ℝ} (hM : 0 ≤ M)
    (hbd : ∀ r ∈ Set.Icc (0 : ℝ) (1 / 2), |p.eval r| ≤ M) :
    |(Polynomial.derivative p).eval 0| ≤ 16 * M * (N : ℝ) ^ 2 := by
  let aff : Polynomial ℝ := C (1 / 4 : ℝ) * (1 - X)
  let q : Polynomial ℝ := p.comp aff
  have haff_deg : aff.natDegree ≤ 1 := by
    dsimp [aff]; compute_degree!
  have hq_deg : q.natDegree ≤ N :=
    le_trans Polynomial.natDegree_comp_le (by nlinarith)
  have hq_bd : ∀ x ∈ Set.Icc (-1 : ℝ) 1, |q.eval x| ≤ M := by
    intro x hx
    dsimp [q, aff]
    rw [Polynomial.eval_comp, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_sub,
      Polynomial.eval_one, Polynomial.eval_X]
    exact hbd _ ⟨by linarith [hx.2], by linarith [hx.1]⟩
  have hcm := chebyshev_markov_endpoint_Icc hN q hq_deg hM hq_bd
  have hq'_1 : (Polynomial.derivative q).eval 1 = -(1 / 4 : ℝ) * (Polynomial.derivative p).eval 0 := by
    simp [q, aff, Polynomial.derivative_comp, Polynomial.derivative_mul, Polynomial.derivative_C,
      Polynomial.derivative_sub, Polynomial.derivative_one, Polynomial.derivative_X]
  rw [hq'_1, abs_mul, abs_neg, abs_of_pos (by positivity : (0 : ℝ) < 1 / 4)] at hcm
  linarith

end ChebyshevMarkov

/-! ### Part 2: 1D Probabilists' Hermite Polynomials, Orthogonality & Mehler -/
section Hermite1D

/-- Real probabilists' Hermite polynomial `He_n ∈ ℝ[X]` (`He_0 = 1`, `He_{n+1} = X He_n - He_n'`). -/
noncomputable def hermiteR (n : ℕ) : Polynomial ℝ :=
  (Polynomial.hermite n).map (Int.castRingHom ℝ)

lemma hermiteR_zero : hermiteR 0 = 1 := by
  simp [hermiteR, Polynomial.hermite_zero]

lemma hermiteR_one : hermiteR 1 = X := by
  simp [hermiteR]

lemma hermiteR_succ (n : ℕ) :
    hermiteR (n + 1) = X * hermiteR n - Polynomial.derivative (hermiteR n) := by
  unfold hermiteR
  rw [Polynomial.hermite_succ, Polynomial.map_sub, Polynomial.map_mul, Polynomial.map_X,
    Polynomial.derivative_map]

lemma hermiteR_natDegree (n : ℕ) : (hermiteR n).natDegree = n := by
  unfold hermiteR
  have hinj : Function.Injective (Int.castRingHom ℝ) := Int.cast_injective
  rw [Polynomial.natDegree_map_eq_of_injective hinj, Polynomial.natDegree_hermite]

lemma hermiteR_monic (n : ℕ) : (hermiteR n).Monic :=
  (Polynomial.hermite_monic n).map (Int.castRingHom ℝ)

lemma hermiteR_deriv : ∀ n : ℕ,
    Polynomial.derivative (hermiteR n) = if n = 0 then 0 else C (n : ℝ) * hermiteR (n - 1)
  | 0 => by simp [hermiteR_zero]
  | 1 => by simp [hermiteR_one, hermiteR_zero]
  | n + 2 => by
      simp only [Nat.succ_ne_zero, ↓reduceIte]
      have hsub : n + 2 - 1 = n + 1 := by omega
      rw [hsub]
      have ih1 := hermiteR_deriv (n + 1)
      simp only [Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel] at ih1
      rw [hermiteR_succ (n + 1), Polynomial.derivative_sub, Polynomial.derivative_mul,
        Polynomial.derivative_X, one_mul, ih1, Polynomial.derivative_mul, Polynomial.derivative_C,
        zero_mul, zero_add]
      have hstep : hermiteR (n + 1) + X * (C ((n + 1 : ℕ) : ℝ) * hermiteR n) -
          C ((n + 1 : ℕ) : ℝ) * Polynomial.derivative (hermiteR n) =
          hermiteR (n + 1) + C ((n + 1 : ℕ) : ℝ) * (X * hermiteR n - Polynomial.derivative (hermiteR n)) := by
        ring
      rw [hstep, ← hermiteR_succ n]
      have hcast : C (((n + 2 : ℕ) : ℝ)) = (1 : Polynomial ℝ) + C ((n + 1 : ℕ) : ℝ) := by
        rw [← map_one C, ← map_add]; congr 1; push_cast; ring
      rw [hcast]; ring

lemma hermiteR_deriv_succ (n : ℕ) :
    Polynomial.derivative (hermiteR (n + 1)) = C ((n + 1 : ℕ) : ℝ) * hermiteR n := by
  simpa using hermiteR_deriv (n + 1)

lemma hermiteR_iter_deriv : ∀ (m n : ℕ),
    Polynomial.derivative^[m] (hermiteR n) =
      if m ≤ n then C ((Nat.descFactorial n m : ℕ) : ℝ) * hermiteR (n - m) else 0
  | 0, n => by simp
  | m + 1, n => by
      rw [Function.iterate_succ_apply', hermiteR_iter_deriv m n]
      split_ifs with h1 h2 h3
      · have hnm : n - m = (n - (m + 1)) + 1 := by omega
        rw [hnm, Polynomial.derivative_mul, Polynomial.derivative_C, zero_mul, zero_add,
          hermiteR_deriv_succ, ← mul_assoc, ← map_mul]
        congr 2
        have hdf : Nat.descFactorial n (m + 1) = (n - m) * Nat.descFactorial n m :=
          Nat.descFactorial_succ n m
        rw [hdf, Nat.cast_mul, hnm, mul_comm]
      · have hnm : n - m = 0 := by omega
        rw [hnm, hermiteR_zero, mul_one, Polynomial.derivative_C]
      · omega
      · simp

/-- Polynomial growth bound: `|p.eval x| ≤ C * (1 + |x|)^d`. -/
private lemma poly_eval_bound (p : Polynomial ℝ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ x : ℝ, |p.eval x| ≤ C * (1 + |x|) ^ p.natDegree := by
  refine ⟨∑ k ∈ Finset.range (p.natDegree + 1), |p.coeff k|,
    Finset.sum_nonneg fun _ _ => abs_nonneg _, fun x => ?_⟩
  rw [Polynomial.eval_eq_sum_range]
  calc |∑ k ∈ Finset.range (p.natDegree + 1), p.coeff k * x ^ k|
      ≤ ∑ k ∈ Finset.range (p.natDegree + 1), |p.coeff k * x ^ k| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ k ∈ Finset.range (p.natDegree + 1), |p.coeff k| * |x| ^ k := by
        simp_rw [abs_mul, abs_pow]
    _ ≤ ∑ k ∈ Finset.range (p.natDegree + 1), |p.coeff k| * (1 + |x|) ^ p.natDegree := by
        refine Finset.sum_le_sum fun k hk => mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
        have hk_le : k ≤ p.natDegree := Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)
        calc |x| ^ k ≤ (1 + |x|) ^ k := pow_le_pow_left₀ (abs_nonneg x) (by linarith) k
          _ ≤ (1 + |x|) ^ p.natDegree := pow_le_pow_right₀ (by linarith [abs_nonneg x]) hk_le
    _ = (∑ k ∈ Finset.range (p.natDegree + 1), |p.coeff k|) * (1 + |x|) ^ p.natDegree := by
        rw [Finset.sum_mul]

private lemma integrable_poly_gaussianReal (p : Polynomial ℝ) :
    Integrable (fun x : ℝ => p.eval x) (gaussianReal 0 1) := by
  obtain ⟨C, hC, hbd⟩ := poly_eval_bound p
  have h1 : Integrable (fun x : ℝ => C * (1 + |x|) ^ p.natDegree) (gaussianReal 0 1) := by
    have hpow : ∀ k : ℕ, Integrable (fun x : ℝ => (1 + |x|) ^ k) (gaussianReal 0 1) := by
      intro k
      -- Bound `(1 + |x|)^k ≤ 2^k (1 + |x|^k) ≤ 2^k (1 + k! * exp(|x|))`!
      have hdom : Integrable (fun x : ℝ => (2 : ℝ) ^ k * (1 + (k.factorial : ℝ) * (Real.exp x + Real.exp (-x))))
          (gaussianReal 0 1) := by
        have hpos := ProbabilityTheory.integrable_exp_mul_gaussianReal (μ := 0) (v := 1) (1 : ℝ)
        have hneg := ProbabilityTheory.integrable_exp_mul_gaussianReal (μ := 0) (v := 1) (-1 : ℝ)
        have hpos' : Integrable (fun x : ℝ => Real.exp x) (gaussianReal 0 1) := by
          simpa using hpos
        have hneg' : Integrable (fun x : ℝ => Real.exp (-x)) (gaussianReal 0 1) := by
          simpa using hneg
        exact ((integrable_const (1 : ℝ)).add ((hpos'.add hneg').const_mul _)).const_mul _
      refine Integrable.mono' hdom
        ((continuous_const.add continuous_abs).pow k).measurable.aestronglyMeasurable
        (Filter.Eventually.of_forall fun x => ?_)
      rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (by positivity) _)]
      have h2k : (1 + |x|) ^ k ≤ (2 : ℝ) ^ k * (1 + |x| ^ k) := by
        by_cases hx : |x| ≤ 1
        · calc (1 + |x|) ^ k ≤ (2 : ℝ) ^ k := pow_le_pow_left₀ (by positivity) (by linarith) k
            _ ≤ (2 : ℝ) ^ k * (1 + |x| ^ k) := by
                have : 1 ≤ 1 + |x| ^ k := by linarith [pow_nonneg (abs_nonneg x) k]
                nlinarith [pow_nonneg (zero_le_two : (0 : ℝ) ≤ 2) k]
        · push Not at hx
          calc (1 + |x|) ^ k ≤ (2 * |x|) ^ k := pow_le_pow_left₀ (by positivity) (by linarith) k
            _ = (2 : ℝ) ^ k * |x| ^ k := mul_pow _ _ _
            _ ≤ (2 : ℝ) ^ k * (1 + |x| ^ k) := by nlinarith [pow_nonneg (zero_le_two : (0 : ℝ) ≤ 2) k]
      have hexp_ge : |x| ^ k ≤ (k.factorial : ℝ) * Real.exp |x| := by
        have h := Real.pow_div_factorial_le_exp |x| (abs_nonneg x) k
        have hfac : (0 : ℝ) < k.factorial := Nat.cast_pos.mpr (Nat.factorial_pos k)
        exact (div_le_iff₀ hfac).mp h |>.trans_eq (mul_comm _ _)
      have hexp_abs : Real.exp |x| ≤ Real.exp x + Real.exp (-x) := by
        rcases le_total 0 x with hx | hx
        · rw [abs_of_nonneg hx]; linarith [Real.exp_pos (-x)]
        · rw [abs_of_nonpos hx]; linarith [Real.exp_pos x]
      calc (1 + |x|) ^ k ≤ (2 : ℝ) ^ k * (1 + |x| ^ k) := h2k
        _ ≤ (2 : ℝ) ^ k * (1 + (k.factorial : ℝ) * (Real.exp x + Real.exp (-x))) := by
            refine mul_le_mul_of_nonneg_left (add_le_add_right ?_ _) (by positivity)
            exact le_trans hexp_ge (mul_le_mul_of_nonneg_left hexp_abs (Nat.cast_nonneg _))
    exact (hpow p.natDegree).const_mul C
  refine Integrable.mono' h1 p.continuous.measurable.aestronglyMeasurable
    (Filter.Eventually.of_forall fun x => ?_)
  rw [Real.norm_eq_abs]; exact hbd x

/-- 1D Gaussian integration by parts for polynomials: `E[W p(W)] = E[p'(W)]`. -/
lemma integral_mul_poly_gaussianReal (p : Polynomial ℝ) :
    ∫ x : ℝ, x * p.eval x ∂(gaussianReal 0 1) =
      ∫ x : ℝ, (Polynomial.derivative p).eval x ∂(gaussianReal 0 1) := by
  have hpdf : gaussianReal 0 1 = volume.withDensity (gaussianPDF 0 1) :=
    gaussianReal_of_var_ne_zero 0 one_ne_zero
  have hdens : ∀ x : ℝ, (gaussianPDF 0 1 x).toReal =
      (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-(x ^ 2 / 2)) := fun x => by
    rw [gaussianPDF, ENNReal.toReal_ofReal (gaussianPDFReal_nonneg 0 1 x), gaussianPDFReal]
    simp [sub_zero, div_eq_mul_inv, mul_comm, mul_left_comm]
  rw [hpdf,
    integral_withDensity_eq_integral_toReal_smul (measurable_gaussianPDF 0 1)
      (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top),
    integral_withDensity_eq_integral_toReal_smul (measurable_gaussianPDF 0 1)
      (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)]
  have hrew : ∀ (g : ℝ → ℝ),
      (∫ x : ℝ, (gaussianPDF 0 1 x).toReal • g x) =
        (Real.sqrt (2 * Real.pi))⁻¹ * ∫ x : ℝ, g x * Real.exp (-(x ^ 2 / 2)) := fun g => by
    rw [← integral_const_mul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
    dsimp only; rw [smul_eq_mul, hdens x]; ring
  rw [hrew, hrew]
  congr 1
  -- Apply improper FTC to `F(x) = p.eval x * exp(-x^2 / 2)`!
  let F : ℝ → ℝ := fun x => p.eval x * Real.exp (-(x ^ 2 / 2))
  let F' : ℝ → ℝ := fun x => ((Polynomial.derivative p).eval x - x * p.eval x) * Real.exp (-(x ^ 2 / 2))
  have hderiv : ∀ x : ℝ, HasDerivAt F (F' x) x := fun x => by
    have h1 : HasDerivAt (fun y => p.eval y) ((Polynomial.derivative p).eval x) x := p.hasDerivAt x
    have h2 : HasDerivAt (fun y : ℝ => -(y ^ 2 / 2)) (-x) x := by
      have hsq : HasDerivAt (fun y : ℝ => y ^ 2) (2 * x) x := by
        simpa using hasDerivAt_pow 2 x
      convert (hsq.div_const 2).neg using 1; ring
    have h3 : HasDerivAt (fun y : ℝ => Real.exp (-(y ^ 2 / 2))) (Real.exp (-(x ^ 2 / 2)) * (-x)) x :=
      h2.exp
    convert h1.mul h3 using 1; dsimp [F']; ring
  have hint_sub : Integrable F' volume := by
    have h1 : Integrable (fun x : ℝ => (Polynomial.derivative p).eval x) (gaussianReal 0 1) :=
      integrable_poly_gaussianReal (Polynomial.derivative p)
    have h2 : Integrable (fun x : ℝ => (X * p).eval x) (gaussianReal 0 1) :=
      integrable_poly_gaussianReal (X * p)
    have h3 : Integrable (fun x : ℝ => (Polynomial.derivative p).eval x - x * p.eval x) (gaussianReal 0 1) :=
      (h1.sub h2).congr (Filter.Eventually.of_forall fun x => by
        simp [Pi.sub_apply, Polynomial.eval_mul, Polynomial.eval_X])
    rw [hpdf, integrable_withDensity_iff (measurable_gaussianPDF 0 1)
      (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)] at h3
    have hc_pos : (0 : ℝ) < Real.sqrt (2 * Real.pi) := Real.sqrt_pos.mpr (by positivity)
    have hscaled := h3.const_mul (Real.sqrt (2 * Real.pi))
    refine hscaled.congr (Filter.Eventually.of_forall fun x => ?_)
    dsimp [F']; rw [hdens x]
    field_simp [hc_pos.ne']
  have hlim_zero : ∀ {l : Filter ℝ}, Tendsto (fun x : ℝ => |x|) l atTop → Tendsto F l (nhds 0) := by
    intro l hl
    obtain ⟨C, hC, hbd⟩ := poly_eval_bound p
    refine squeeze_zero_norm (a := fun x => C * (1 + |x|) ^ p.natDegree * Real.exp (-(x ^ 2 / 2)))
      (fun x => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_pos (Real.exp_pos _)]
        exact mul_le_mul_of_nonneg_right (hbd x) (Real.exp_pos _).le) ?_
    -- Show `(1 + u)^d * exp(-u^2 / 2) → 0` as `u → ∞` using `exp(u^2/2) ≥ exp(u)` for `u ≥ 2` and `isLittleO_pow_exp_atTop`.
    have hlim_u : Tendsto (fun u : ℝ => C * (1 + u) ^ p.natDegree * Real.exp (-(u ^ 2 / 2))) atTop (nhds 0) := by
      have h1 : Tendsto (fun u : ℝ => (1 + u) ^ p.natDegree * Real.exp (-u)) atTop (nhds 0) := by
        have hbase := Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero p.natDegree
        have hshift : Tendsto (fun u : ℝ => 1 + u) atTop atTop :=
          tendsto_atTop_add_const_left atTop 1 tendsto_id
        have hcomp := hbase.comp hshift
        have hmul := hcomp.const_mul (Real.exp 1)
        simp only [mul_zero] at hmul
        refine hmul.congr fun u => ?_
        dsimp [Function.comp_def]
        rw [mul_left_comm, ← Real.exp_add]
        congr 2; ring
      refine squeeze_zero' ?_ ?_ (by simpa using h1.const_mul C)
      · filter_upwards [eventually_ge_atTop (0 : ℝ)] with u hu
        exact mul_nonneg (mul_nonneg hC (by positivity)) (Real.exp_pos _).le
      · filter_upwards [eventually_ge_atTop (2 : ℝ)] with u hu
        rw [mul_assoc]
        refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by nlinarith))
          (by positivity)) hC
    have heq : (fun x : ℝ => C * (1 + |x|) ^ p.natDegree * Real.exp (-(x ^ 2 / 2))) =
        (fun u : ℝ => C * (1 + u) ^ p.natDegree * Real.exp (-(u ^ 2 / 2))) ∘ abs := by
      funext x; simp [sq_abs]
    rw [heq]
    exact hlim_u.comp hl
  have htop : Tendsto F atTop (nhds 0) :=
    hlim_zero (tendsto_atTop_mono (fun x => le_abs_self x) tendsto_id)
  have hbot : Tendsto F atBot (nhds 0) :=
    hlim_zero (tendsto_atTop_mono (fun x => neg_le_abs x) tendsto_neg_atBot_atTop)
  have hftc := MeasureTheory.integral_of_hasDerivAt_of_tendsto hderiv hint_sub hbot htop
  rw [sub_self] at hftc
  have hint_a : Integrable (fun x : ℝ => (Polynomial.derivative p).eval x * Real.exp (-(x ^ 2 / 2))) volume := by
    have h1 := integrable_poly_gaussianReal (Polynomial.derivative p)
    rw [hpdf, integrable_withDensity_iff (measurable_gaussianPDF 0 1)
      (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)] at h1
    have hc_pos : (0 : ℝ) < Real.sqrt (2 * Real.pi) := Real.sqrt_pos.mpr (by positivity)
    refine (h1.const_mul (Real.sqrt (2 * Real.pi))).congr (Filter.Eventually.of_forall fun x => ?_)
    dsimp only; rw [hdens x]; field_simp [hc_pos.ne']
  have hint_b : Integrable (fun x : ℝ => x * p.eval x * Real.exp (-(x ^ 2 / 2))) volume := by
    have h2 : Integrable (fun x : ℝ => (X * p).eval x) (gaussianReal 0 1) :=
      integrable_poly_gaussianReal (X * p)
    rw [hpdf, integrable_withDensity_iff (measurable_gaussianPDF 0 1)
      (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)] at h2
    have hc_pos : (0 : ℝ) < Real.sqrt (2 * Real.pi) := Real.sqrt_pos.mpr (by positivity)
    refine (h2.const_mul (Real.sqrt (2 * Real.pi))).congr (Filter.Eventually.of_forall fun x => ?_)
    dsimp only; rw [hdens x, Polynomial.eval_mul, Polynomial.eval_X]
    field_simp [hc_pos.ne']
  have hsplit : F' = fun x => (Polynomial.derivative p).eval x * Real.exp (-(x ^ 2 / 2)) -
      x * p.eval x * Real.exp (-(x ^ 2 / 2)) := funext fun x => by dsimp [F']; ring
  rw [hsplit, integral_sub hint_a hint_b] at hftc
  linarith

/-- Iterated Gaussian IBP: `E[He_n(W) p(W)] = E[p^{(n)}(W)]` for any polynomial `p`. -/
lemma integral_hermiteR_mul_poly : ∀ (n : ℕ) (p : Polynomial ℝ),
    ∫ x : ℝ, (hermiteR n).eval x * p.eval x ∂(gaussianReal 0 1) =
      ∫ x : ℝ, (Polynomial.derivative^[n] p).eval x ∂(gaussianReal 0 1)
  | 0, p => by simp [hermiteR_zero]
  | n + 1, p => by
      have hrew : (fun x : ℝ => (hermiteR (n + 1)).eval x * p.eval x) =
          fun x => x * ((hermiteR n * p).eval x) -
            (Polynomial.derivative (hermiteR n) * p).eval x := by
        funext x
        rw [hermiteR_succ, Polynomial.eval_sub, Polynomial.eval_mul, Polynomial.eval_X,
          Polynomial.eval_mul, Polynomial.eval_mul]
        ring
      have hint1 : Integrable (fun x : ℝ => x * (hermiteR n * p).eval x) (gaussianReal 0 1) :=
        (integrable_poly_gaussianReal (X * (hermiteR n * p))).congr (Filter.Eventually.of_forall fun x => by
          simp [Polynomial.eval_mul, Polynomial.eval_X])
      have hint2 : Integrable (fun x : ℝ => (Polynomial.derivative (hermiteR n) * p).eval x)
          (gaussianReal 0 1) :=
        integrable_poly_gaussianReal (Polynomial.derivative (hermiteR n) * p)
      rw [hrew, integral_sub hint1 hint2, integral_mul_poly_gaussianReal (hermiteR n * p)]
      have hprod : (fun x : ℝ => (Polynomial.derivative (hermiteR n * p)).eval x) =
          fun x => (Polynomial.derivative (hermiteR n) * p).eval x +
            (hermiteR n).eval x * (Polynomial.derivative p).eval x := by
        funext x
        rw [Polynomial.derivative_mul, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_mul]
      have hint3 : Integrable (fun x : ℝ => (hermiteR n).eval x * (Polynomial.derivative p).eval x)
          (gaussianReal 0 1) := by
        simpa [Polynomial.eval_mul] using
          integrable_poly_gaussianReal (hermiteR n * Polynomial.derivative p)
      rw [hprod, integral_add hint2 hint3, add_sub_cancel_left,
        integral_hermiteR_mul_poly n (Polynomial.derivative p), Function.iterate_succ_apply]

/-- Orthogonality of 1D probabilists' Hermite polynomials: `E[He_m(W) He_n(W)] = n! δ_{mn}`. -/
lemma integral_hermiteR_mul (m n : ℕ) :
    ∫ x : ℝ, (hermiteR m).eval x * (hermiteR n).eval x ∂(gaussianReal 0 1) =
      if m = n then (n.factorial : ℝ) else 0 := by
  by_cases hmn : m = n
  · subst hmn
    simp only [↓reduceIte, integral_hermiteR_mul_poly, hermiteR_iter_deriv, le_rfl, Nat.sub_self,
      hermiteR_zero, mul_one, Nat.descFactorial_self]
    simp
  · simp only [hmn, ↓reduceIte]
    rcases lt_or_gt_of_ne hmn with hlt | hgt
    · rw [integral_hermiteR_mul_poly, hermiteR_iter_deriv]
      simp only [hlt.le, ↓reduceIte]
      have hpos : 0 < n - m := by omega
      have hrew : (fun x : ℝ => (C ((Nat.descFactorial n m : ℕ) : ℝ) * hermiteR (n - m)).eval x) =
          fun x => ((Nat.descFactorial n m : ℕ) : ℝ) * ((hermiteR (n - m)).eval x * (1 : Polynomial ℝ).eval x) := by
        funext x; simp
      rw [hrew, integral_const_mul, integral_hermiteR_mul_poly]
      have h0 : Polynomial.derivative^[n - m] (1 : Polynomial ℝ) = 0 := by
        obtain ⟨k, hk⟩ := Nat.exists_eq_succ_of_ne_zero hpos.ne'
        rw [hk, Function.iterate_succ_apply, Polynomial.derivative_one]
        clear hk hpos
        induction k with
        | zero => rfl
        | succ r ih => rw [Function.iterate_succ_apply', ih, map_zero]
      simp [h0]
    · have hswap : (fun x : ℝ => (hermiteR m).eval x * (hermiteR n).eval x) =
          fun x => (hermiteR n).eval x * (hermiteR m).eval x := funext fun x => mul_comm _ _
      rw [hswap, integral_hermiteR_mul_poly, hermiteR_iter_deriv]
      simp only [hgt.le, ↓reduceIte]
      have hpos : 0 < m - n := by omega
      have hrew : (fun x : ℝ => (C ((Nat.descFactorial m n : ℕ) : ℝ) * hermiteR (m - n)).eval x) =
          fun x => ((Nat.descFactorial m n : ℕ) : ℝ) * ((hermiteR (m - n)).eval x * (1 : Polynomial ℝ).eval x) := by
        funext x; simp
      rw [hrew, integral_const_mul, integral_hermiteR_mul_poly]
      have h0 : Polynomial.derivative^[m - n] (1 : Polynomial ℝ) = 0 := by
        obtain ⟨k, hk⟩ := Nat.exists_eq_succ_of_ne_zero hpos.ne'
        rw [hk, Function.iterate_succ_apply, Polynomial.derivative_one]
        clear hk hpos
        induction k with
        | zero => rfl
        | succ r ih => rw [Function.iterate_succ_apply', ih, map_zero]
      simp [h0]

/-- Linear combination of two independent 1D standard Gaussians with `a^2 + b^2 = 1` is `N(0, 1)`. -/
lemma gaussianReal_linear_comb {a b : ℝ} (hab : a ^ 2 + b ^ 2 = 1) :
    ((gaussianReal 0 1).prod (gaussianReal 0 1)).map (fun p : ℝ × ℝ => a * p.1 + b * p.2) =
      gaussianReal 0 1 := by
  let u : EuclideanSpace ℝ (Fin 2) := (WithLp.equiv 2 (Fin 2 → ℝ)).symm ![a, b]
  have hu : ‖u‖ = 1 := by
    have hsq : ‖u‖ ^ 2 = 1 := by
      rw [EuclideanSpace.norm_sq_eq]
      simp [u, Fin.sum_univ_two, Real.norm_eq_abs, sq_abs, hab]
    nlinarith [norm_nonneg u]
  have h1 := stdGauss_map_inner_unit hu
  have hmeas_in : Measurable (fun w : EuclideanSpace ℝ (Fin 2) => inner ℝ u w) :=
    (innerSL ℝ u).continuous.measurable
  have hmeas_toLp : Measurable (WithLp.toLp 2 : (Fin 2 → ℝ) → EuclideanSpace ℝ (Fin 2)) :=
    (EuclideanSpace.equiv (Fin 2) ℝ).symm.continuous.measurable
  rw [stdGauss_eq_map_toLp 2, Measure.map_map hmeas_in hmeas_toLp] at h1
  let e2 := MeasurableEquiv.piFinTwo (fun _ : Fin 2 => ℝ)
  have hmp : MeasurePreserving e2 (Measure.pi fun _ : Fin 2 => gaussianReal 0 1)
      ((gaussianReal 0 1).prod (gaussianReal 0 1)) :=
    MeasureTheory.measurePreserving_piFinTwo (fun _ : Fin 2 => gaussianReal 0 1)
  have hlin : Measurable (fun p : ℝ × ℝ => a * p.1 + b * p.2) :=
    (measurable_const.mul measurable_fst).add (measurable_const.mul measurable_snd)
  rw [← hmp.map_eq, Measure.map_map hlin e2.measurable]
  convert h1 using 2
  funext x
  simp only [Function.comp_def, e2, MeasurableEquiv.piFinTwo_apply,
    EuclideanSpace.inner_eq_star_dotProduct, dotProduct, Fin.sum_univ_two, star_trivial, u]
  simp [mul_comm]

/-- 1D Mehler cross-covariance identity for probabilists' Hermite polynomials:
for `|ρ| ≤ 1`, `E[He_m(W) He_n(ρ W + √(1 - ρ^2) Z)] = ρ^n n! δ_{mn}`. -/
lemma integral_hermiteR_mehler (m n : ℕ) {ρ : ℝ} (hρ : |ρ| ≤ 1) :
    ∫ w : ℝ, (∫ z : ℝ, (hermiteR m).eval w *
        (hermiteR n).eval (ρ * w + Real.sqrt (1 - ρ ^ 2) * z) ∂(gaussianReal 0 1))
      ∂(gaussianReal 0 1) =
      if m = n then ρ ^ n * (n.factorial : ℝ) else 0 := by
  have h1ρ : 0 ≤ 1 - ρ ^ 2 := by nlinarith [sq_abs ρ, abs_nonneg ρ]
  let s : ℝ := Real.sqrt (1 - ρ ^ 2)
  have hρs : ρ ^ 2 + s ^ 2 = 1 := by dsimp [s]; rw [Real.sq_sqrt h1ρ]; ring
  -- Swap integrals via Fubini (product polynomial is integrable under `(gaussianReal 0 1).prod (gaussianReal 0 1)`!).
  have hint_prod : Integrable (fun p : ℝ × ℝ =>
      (hermiteR m).eval p.1 * (hermiteR n).eval (ρ * p.1 + s * p.2))
      ((gaussianReal 0 1).prod (gaussianReal 0 1)) := by
    obtain ⟨C₁, hC₁, hbd₁⟩ := poly_eval_bound (hermiteR m)
    obtain ⟨C₂, hC₂, hbd₂⟩ := poly_eval_bound (hermiteR n)
    have hdom : Integrable (fun p : ℝ × ℝ =>
        (C₁ * (1 + |p.1|) ^ m) * (C₂ * (2 : ℝ) ^ n * (1 + |p.1|) ^ n * (1 + |p.2|) ^ n))
        ((gaussianReal 0 1).prod (gaussianReal 0 1)) := by
      have hfactor : (fun p : ℝ × ℝ =>
          (C₁ * (1 + |p.1|) ^ m) * (C₂ * (2 : ℝ) ^ n * (1 + |p.1|) ^ n * (1 + |p.2|) ^ n)) =
          fun p => (C₁ * C₂ * (2 : ℝ) ^ n * (1 + |p.1|) ^ (m + n)) * (1 + |p.2|) ^ n := by
        funext p; rw [pow_add]; ring
      rw [hfactor]
      have h1d : ∀ k : ℕ, Integrable (fun x : ℝ => (1 + |x|) ^ k) (gaussianReal 0 1) := by
        intro k
        have h := integrable_poly_gaussianReal ((1 + X ^ 2) ^ k)
        refine Integrable.mono' (h.const_mul ((2 : ℝ) ^ k))
          ((continuous_const.add continuous_abs).pow k).measurable.aestronglyMeasurable
          (Filter.Eventually.of_forall fun x => ?_)
        rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
        simp only [Polynomial.eval_pow, Polynomial.eval_add, Polynomial.eval_one, Polynomial.eval_X]
        rw [← mul_pow]
        refine pow_le_pow_left₀ (by positivity) ?_ k
        nlinarith [sq_abs x, sq_nonneg (|x| - 1)]
      exact ((h1d (m + n)).const_mul _).mul_prod (h1d n)
    refine Integrable.mono' hdom
      (((hermiteR m).continuous.comp continuous_fst).mul
        ((hermiteR n).continuous.comp
          ((continuous_const.mul continuous_fst).add (continuous_const.mul continuous_snd)))).measurable.aestronglyMeasurable
      (Filter.Eventually.of_forall fun p => ?_)
    rw [Real.norm_eq_abs, abs_mul]
    have h1 := hbd₁ p.1
    rw [hermiteR_natDegree] at h1
    have h2 := hbd₂ (ρ * p.1 + s * p.2)
    rw [hermiteR_natDegree] at h2
    have hlin : 1 + |ρ * p.1 + s * p.2| ≤ 2 * (1 + |p.1|) * (1 + |p.2|) := by
      have hs_le : |s| ≤ 1 := by
        rw [abs_of_nonneg (Real.sqrt_nonneg _)]
        calc Real.sqrt (1 - ρ ^ 2) ≤ Real.sqrt 1 := Real.sqrt_le_sqrt (by nlinarith [sq_nonneg ρ])
          _ = 1 := Real.sqrt_one
      have htri : |ρ * p.1 + s * p.2| ≤ |p.1| + |p.2| := by
        calc |ρ * p.1 + s * p.2| ≤ |ρ * p.1| + |s * p.2| := abs_add_le _ _
          _ = |ρ| * |p.1| + |s| * |p.2| := by rw [abs_mul, abs_mul]
          _ ≤ 1 * |p.1| + 1 * |p.2| := add_le_add
              (mul_le_mul_of_nonneg_right hρ (abs_nonneg _))
              (mul_le_mul_of_nonneg_right hs_le (abs_nonneg _))
          _ = |p.1| + |p.2| := by ring
      nlinarith [abs_nonneg p.1, abs_nonneg p.2]
    have h2' : |(hermiteR n).eval (ρ * p.1 + s * p.2)| ≤
        C₂ * (2 : ℝ) ^ n * (1 + |p.1|) ^ n * (1 + |p.2|) ^ n := by
      calc |(hermiteR n).eval (ρ * p.1 + s * p.2)|
          ≤ C₂ * (1 + |ρ * p.1 + s * p.2|) ^ n := h2
        _ ≤ C₂ * (2 * (1 + |p.1|) * (1 + |p.2|)) ^ n :=
            mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hlin n) hC₂
        _ = C₂ * (2 : ℝ) ^ n * (1 + |p.1|) ^ n * (1 + |p.2|) ^ n := by
            rw [mul_pow, mul_pow]; ring
    exact mul_le_mul h1 h2' (abs_nonneg _) (mul_nonneg hC₁ (by positivity))
  rw [← MeasureTheory.integral_prod _ hint_prod, MeasureTheory.integral_prod_symm _ hint_prod]
  -- For fixed `z`, integrate in `w` via `integral_hermiteR_mul_poly`!
  have hcomp_iter : ∀ (k : ℕ) (P : Polynomial ℝ) (c : ℝ),
      Polynomial.derivative^[k] (P.comp (C ρ * X + C c)) =
        C (ρ ^ k) * (Polynomial.derivative^[k] P).comp (C ρ * X + C c) := by
    intro k
    induction k with
    | zero => intro P c; simp
    | succ k ih =>
        intro P c
        rw [Function.iterate_succ_apply', ih P c, Polynomial.derivative_mul, Polynomial.derivative_C,
          zero_mul, zero_add, Polynomial.derivative_comp, Polynomial.derivative_add,
          Polynomial.derivative_mul, Polynomial.derivative_C, zero_mul, zero_add,
          Polynomial.derivative_X, mul_one, Polynomial.derivative_C, add_zero,
          Function.iterate_succ_apply']
        rw [pow_succ, map_mul]
        ring
  have hinner : ∀ z : ℝ,
      ∫ w : ℝ, (hermiteR m).eval w * (hermiteR n).eval (ρ * w + s * z) ∂(gaussianReal 0 1) =
        if m ≤ n then
          ρ ^ m * (Nat.descFactorial n m : ℝ) *
            ∫ w : ℝ, (hermiteR (n - m)).eval (ρ * w + s * z) ∂(gaussianReal 0 1)
        else 0 := by
    intro z
    have hrew : (fun w : ℝ => (hermiteR m).eval w * (hermiteR n).eval (ρ * w + s * z)) =
        fun w => (hermiteR m).eval w * ((hermiteR n).comp (C ρ * X + C (s * z))).eval w := by
      funext w; simp
    rw [hrew, integral_hermiteR_mul_poly, hcomp_iter m (hermiteR n) (s * z), hermiteR_iter_deriv]
    split_ifs with hle
    · simp only [Polynomial.mul_comp, Polynomial.C_comp, Polynomial.eval_mul, Polynomial.eval_C,
        Polynomial.eval_comp, Polynomial.eval_add, Polynomial.eval_X]
      simp_rw [← mul_assoc]
      rw [integral_const_mul]
    · simp
  simp_rw [hinner]
  by_cases hle : m ≤ n
  · simp only [hle, ↓reduceIte]
    rw [integral_const_mul]
    -- Now `∫ z, ∫ w, He_{n-m}(ρ w + s z) = E[He_{n-m}(Y)]` where `Y = ρ W + s Z ~ N(0, 1)`!
    have hint_nm : Integrable (fun p : ℝ × ℝ => (hermiteR (n - m)).eval (ρ * p.1 + s * p.2))
        ((gaussianReal 0 1).prod (gaussianReal 0 1)) := by
      have hlin : Measurable (fun p : ℝ × ℝ => ρ * p.1 + s * p.2) :=
        (measurable_const.mul measurable_fst).add (measurable_const.mul measurable_snd)
      have h1 := integrable_poly_gaussianReal (hermiteR (n - m))
      rw [← gaussianReal_linear_comb hρs] at h1
      exact h1.comp_measurable hlin
    rw [← MeasureTheory.integral_prod_symm _ hint_nm]
    have hmap := MeasureTheory.integral_map (μ := (gaussianReal 0 1).prod (gaussianReal 0 1))
      (φ := fun p : ℝ × ℝ => ρ * p.1 + s * p.2)
      ((measurable_const.mul measurable_fst).add (measurable_const.mul measurable_snd)).aemeasurable
      (hermiteR (n - m)).continuous.measurable.aestronglyMeasurable
    rw [gaussianReal_linear_comb hρs] at hmap
    rw [← hmap]
    by_cases hmn : m = n
    · subst hmn
      simp [Nat.descFactorial_self, hermiteR_zero]
    · simp only [hmn, ↓reduceIte]
      have h0 : ∫ x : ℝ, (hermiteR (n - m)).eval x ∂(gaussianReal 0 1) = 0 := by
        have h := integral_hermiteR_mul (n - m) 0
        have hne : n - m ≠ 0 := by omega
        simpa [hermiteR_zero, hne] using h
      rw [h0, mul_zero]
  · have hne : m ≠ n := by omega
    simp [hle, hne]

end Hermite1D

/-! ### Part 3: Multivariate Hermite Basis, Completeness in `L^2(stdGauss d)` & Mehler Series -/
section HermiteMulti

private lemma integrable_mul_of_sq {α : Type*} [MeasurableSpace α] {μ : Measure α}
    {f g : α → ℝ} (hf : Measurable f) (hg : Measurable g)
    (hf2 : Integrable (fun x => f x ^ 2) μ) (hg2 : Integrable (fun x => g x ^ 2) μ) :
    Integrable (fun x => f x * g x) μ := by
  refine Integrable.mono' ((hf2.add hg2).div_const 2) (hf.mul hg).aestronglyMeasurable
    (Filter.Eventually.of_forall fun x => ?_)
  rw [Real.norm_eq_abs, abs_mul]
  dsimp only [Pi.add_apply]
  nlinarith [sq_nonneg (|f x| - |g x|), sq_abs (f x), sq_abs (g x)]

private lemma integrable_sub_sq_of_sq {α : Type*} [MeasurableSpace α] {μ : Measure α}
    {f g : α → ℝ} (hf : Measurable f) (hg : Measurable g)
    (hf2 : Integrable (fun x => f x ^ 2) μ) (hg2 : Integrable (fun x => g x ^ 2) μ) :
    Integrable (fun x => (f x - g x) ^ 2) μ := by
  refine Integrable.mono' ((hf2.add hg2).const_mul 2) ((hf.sub hg).pow_const 2).aestronglyMeasurable
    (Filter.Eventually.of_forall fun x => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
  dsimp only [Pi.add_apply]
  nlinarith [sq_nonneg (f x + g x)]

private lemma measurePreserving_toLp_stdGauss (d : ℕ) :
    MeasurePreserving (WithLp.equiv 2 (Fin d → ℝ)).symm
      (Measure.pi fun _ : Fin d => gaussianReal 0 1) (stdGauss d) :=
  ⟨(EuclideanSpace.equiv (Fin d) ℝ).symm.continuous.measurable, (stdGauss_eq_map_toLp d).symm⟩

/-- Multi-index `ν : Fin d → ℕ`. -/
abbrev MultiIdx (d : ℕ) := Fin d → ℕ

/-- Total degree `|ν| = ∑ i, ν i`. -/
def multiDegree {d : ℕ} (ν : MultiIdx d) : ℕ := ∑ i : Fin d, ν i

/-- Normalized tensor-product Hermite polynomial `H_ν(w) = ∏ i, He_{ν_i}(w_i) / √(ν_i!)`. -/
noncomputable def hermiteBasis {d : ℕ} (ν : MultiIdx d) (w : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∏ i : Fin d, (hermiteR (ν i)).eval (w i) / Real.sqrt ((ν i).factorial : ℝ)

/-- Correlated Gaussian transform `(w, z) ↦ (γ_i w_i + √(1 - γ_i^2) z_i)_{i}`. -/
noncomputable def corrGauss {d : ℕ} (γ : Fin d → ℝ) (w z : EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) :=
  (WithLp.equiv 2 (Fin d → ℝ)).symm fun i => γ i * w i + Real.sqrt (1 - (γ i) ^ 2) * z i

lemma measurable_hermiteBasis {d : ℕ} (ν : MultiIdx d) :
    Measurable (hermiteBasis ν) :=
  Finset.measurable_prod Finset.univ fun i _ =>
    ((hermiteR (ν i)).continuous.measurable.comp
      ((EuclideanSpace.proj i).continuous.measurable)).div_const _

lemma measurable_corrGauss {d : ℕ} (γ : Fin d → ℝ) :
    Measurable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      corrGauss γ p.1 p.2) := by
  have h1 : Measurable (WithLp.equiv 2 (Fin d → ℝ)).symm :=
    (EuclideanSpace.equiv (Fin d) ℝ).symm.continuous.measurable
  refine h1.comp (measurable_pi_iff.mpr fun i => ?_)
  exact (measurable_const.mul ((EuclideanSpace.proj i).continuous.measurable.comp measurable_fst)).add
    (measurable_const.mul ((EuclideanSpace.proj i).continuous.measurable.comp measurable_snd))

/-- Marginal law of `corrGauss γ W Z` is `stdGauss d` whenever `|γ i| ≤ 1` for all `i`. -/
lemma corrGauss_map_stdGauss {d : ℕ} {γ : Fin d → ℝ} (hγ : ∀ i, |γ i| ≤ 1) :
    ((stdGauss d).prod (stdGauss d)).map
      (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => corrGauss γ p.1 p.2) =
      stdGauss d := by
  let e := WithLp.equiv 2 (Fin d → ℝ)
  let μpi : Measure (Fin d → ℝ) := Measure.pi fun _ : Fin d => gaussianReal 0 1
  have hmp_e : MeasurePreserving e.symm μpi (stdGauss d) := measurePreserving_toLp_stdGauss d
  have he_meas : Measurable e.symm := hmp_e.measurable
  have hprod_map : (stdGauss d).prod (stdGauss d) =
      (μpi.prod μpi).map (Prod.map e.symm e.symm) := (hmp_e.prod hmp_e).map_eq.symm
  rw [hprod_map, Measure.map_map (measurable_corrGauss γ) (he_meas.prodMap he_meas)]
  -- Factor `fun p : (Fin d → ℝ) × (Fin d → ℝ) => fun i => γ i * p.1 i + √(1 - γ i^2) * p.2 i`
  -- through `(Fin d → ℝ × ℝ)` using `MeasurableEquiv.arrowProdEquivProdArrow`!
  let zip : (Fin d → ℝ) × (Fin d → ℝ) → (Fin d → ℝ × ℝ) := fun p i => (p.1 i, p.2 i)
  have hzip_mp : MeasurePreserving zip (μpi.prod μpi)
      (Measure.pi fun _ : Fin d => (gaussianReal 0 1).prod (gaussianReal 0 1)) := by
    have h1 := MeasureTheory.measurePreserving_arrowProdEquivProdArrow ℝ ℝ (Fin d)
      (fun _ : Fin d => gaussianReal 0 1) (fun _ : Fin d => gaussianReal 0 1)
    exact h1.symm (MeasurableEquiv.arrowProdEquivProdArrow ℝ ℝ (Fin d))
  let combine : (Fin d → ℝ × ℝ) → (Fin d → ℝ) := fun q i =>
    γ i * (q i).1 + Real.sqrt (1 - (γ i) ^ 2) * (q i).2
  have hcomb_mp : MeasurePreserving combine
      (Measure.pi fun _ : Fin d => (gaussianReal 0 1).prod (gaussianReal 0 1)) μpi := by
    have hcoord : ∀ i : Fin d, MeasurePreserving
        (fun p : ℝ × ℝ => γ i * p.1 + Real.sqrt (1 - (γ i) ^ 2) * p.2)
        ((gaussianReal 0 1).prod (gaussianReal 0 1)) (gaussianReal 0 1) := fun i =>
      ⟨(measurable_const.mul measurable_fst).add (measurable_const.mul measurable_snd),
        gaussianReal_linear_comb (by
          have h1 : 0 ≤ 1 - (γ i) ^ 2 := by nlinarith [sq_abs (γ i), abs_nonneg (γ i), hγ i]
          rw [Real.sq_sqrt h1]; ring)⟩
    exact MeasureTheory.measurePreserving_pi _ _ hcoord
  have hcomp_eq : (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => corrGauss γ p.1 p.2) ∘
      Prod.map e.symm e.symm = e.symm ∘ combine ∘ zip := by
    funext p; rfl
  rw [hcomp_eq]
  exact (hmp_e.comp (hcomb_mp.comp hzip_mp)).map_eq

/-- Product integral on `stdGauss d` for separable coordinate functions. -/
lemma integral_stdGauss_prod_coords {d : ℕ} (g : Fin d → ℝ → ℝ) :
    ∫ w : EuclideanSpace ℝ (Fin d), (∏ i : Fin d, g i (w i)) ∂stdGauss d =
      ∏ i : Fin d, ∫ x : ℝ, g i x ∂(gaussianReal 0 1) := by
  rw [← (measurePreserving_toLp_stdGauss d).integral_comp
    (EuclideanSpace.equiv (Fin d) ℝ).symm.toHomeomorph.measurableEmbedding]
  simpa using MeasureTheory.integral_fintype_prod_eq_prod
    (μ := fun _ : Fin d => gaussianReal 0 1) (f := g)

/-- Orthonormality of the multivariate Hermite basis in `L^2(stdGauss d)`. -/
lemma integral_hermiteBasis_mul {d : ℕ} (μ ν : MultiIdx d) :
    ∫ w : EuclideanSpace ℝ (Fin d), hermiteBasis μ w * hermiteBasis ν w ∂stdGauss d =
      if μ = ν then 1 else 0 := by
  let g : Fin d → ℝ → ℝ := fun i x =>
    ((hermiteR (μ i)).eval x * (hermiteR (ν i)).eval x) /
      (Real.sqrt ((μ i).factorial : ℝ) * Real.sqrt ((ν i).factorial : ℝ))
  have hrew : (fun w : EuclideanSpace ℝ (Fin d) => hermiteBasis μ w * hermiteBasis ν w) =
      fun w => ∏ i : Fin d, g i (w i) := by
    funext w
    unfold hermiteBasis
    rw [← Finset.prod_mul_distrib]
    refine Finset.prod_congr rfl fun i _ => by dsimp [g]; ring
  rw [hrew, integral_stdGauss_prod_coords g]
  have hcoord : ∀ i : Fin d,
      ∫ x : ℝ, g i x ∂(gaussianReal 0 1) =
        if μ i = ν i then 1 else 0 := by
    intro i
    dsimp [g]
    rw [integral_div, integral_hermiteR_mul]
    split_ifs with h
    · rw [h, Real.mul_self_sqrt (Nat.cast_nonneg _), div_self (Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero _))]
    · simp
  simp_rw [hcoord]
  by_cases hEq : μ = ν
  · subst hEq; simp
  · simp only [hEq, ↓reduceIte]
    have hex : ∃ i : Fin d, μ i ≠ ν i := by
      by_contra hall; push Not at hall; exact hEq (funext hall)
    obtain ⟨i, hi⟩ := hex
    exact Finset.prod_eq_zero (Finset.mem_univ i) (by simp [hi])

/-- Multivariate Mehler cross-covariance identity for `hermiteBasis`. -/
lemma integral_hermiteBasis_mehler {d : ℕ} (μ ν : MultiIdx d) {γ : Fin d → ℝ}
    (hγ : ∀ i, |γ i| ≤ 1) :
    ∫ w : EuclideanSpace ℝ (Fin d),
      (∫ z : EuclideanSpace ℝ (Fin d), hermiteBasis μ w * hermiteBasis ν (corrGauss γ w z) ∂stdGauss d)
      ∂stdGauss d =
      if μ = ν then ∏ i : Fin d, (γ i) ^ (ν i) else 0 := by
  let e := WithLp.equiv 2 (Fin d → ℝ)
  have hmp_e : MeasurePreserving e.symm (Measure.pi fun _ : Fin d => gaussianReal 0 1) (stdGauss d) :=
    measurePreserving_toLp_stdGauss d
  let zip : (Fin d → ℝ) × (Fin d → ℝ) → (Fin d → ℝ × ℝ) := fun p i => (p.1 i, p.2 i)
  have hzip_mp : MeasurePreserving zip
      ((Measure.pi fun _ : Fin d => gaussianReal 0 1).prod (Measure.pi fun _ : Fin d => gaussianReal 0 1))
      (Measure.pi fun _ : Fin d => (gaussianReal 0 1).prod (gaussianReal 0 1)) :=
    (MeasureTheory.measurePreserving_arrowProdEquivProdArrow ℝ ℝ (Fin d)
      (fun _ : Fin d => gaussianReal 0 1) (fun _ : Fin d => gaussianReal 0 1)).symm
      (MeasurableEquiv.arrowProdEquivProdArrow ℝ ℝ (Fin d))
  -- Integrability of `hermiteBasis μ w * hermiteBasis ν (corrGauss γ w z)` under `(stdGauss d).prod (stdGauss d)`!
  have hint_sq : ∀ κ : MultiIdx d, Integrable (fun w => hermiteBasis κ w ^ 2) (stdGauss d) := by
    intro κ
    have hrew : (fun w : EuclideanSpace ℝ (Fin d) => hermiteBasis κ w ^ 2) =
        fun w => ∏ i : Fin d, ((hermiteR (κ i)).eval (w i) ^ 2 / ((κ i).factorial : ℝ)) := by
      funext w; unfold hermiteBasis
      rw [← Finset.prod_pow]
      refine Finset.prod_congr rfl fun i _ => ?_
      rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
    rw [hrew]
    have hpi : Integrable (fun x : Fin d → ℝ => ∏ i : Fin d, ((hermiteR (κ i)).eval (x i) ^ 2 / ((κ i).factorial : ℝ)))
        (Measure.pi fun _ : Fin d => gaussianReal 0 1) :=
      Integrable.fintype_prod (f := fun i x => (hermiteR (κ i)).eval x ^ 2 / ((κ i).factorial : ℝ)) fun i =>
        ((integrable_poly_gaussianReal (hermiteR (κ i) * hermiteR (κ i))).congr
          (Filter.Eventually.of_forall fun x => by simp [sq, Polynomial.eval_mul])).div_const _
    exact (hmp_e.integrable_comp_emb (EuclideanSpace.equiv (Fin d) ℝ).symm.toHomeomorph.measurableEmbedding).mp hpi
  have hint_prod : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      hermiteBasis μ p.1 * hermiteBasis ν (corrGauss γ p.1 p.2))
      ((stdGauss d).prod (stdGauss d)) := by
    have h1 : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        hermiteBasis μ p.1 ^ 2) ((stdGauss d).prod (stdGauss d)) :=
      (hint_sq μ).comp_fst (stdGauss d)
    have h2 : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        hermiteBasis ν (corrGauss γ p.1 p.2) ^ 2) ((stdGauss d).prod (stdGauss d)) := by
      have h := hint_sq ν
      rw [← corrGauss_map_stdGauss hγ] at h
      exact h.comp_measurable (measurable_corrGauss γ)
    exact integrable_mul_of_sq ((measurable_hermiteBasis μ).comp measurable_fst)
      ((measurable_hermiteBasis ν).comp (measurable_corrGauss γ)) h1 h2
  rw [← MeasureTheory.integral_prod _ hint_prod]
  -- Push back to `Measure.pi fun _ => (gaussianReal 0 1).prod (gaussianReal 0 1)` and factor!
  have hmap1 := (hmp_e.prod hmp_e).integral_comp
    ((EuclideanSpace.equiv (Fin d) ℝ).symm.toHomeomorph.measurableEmbedding.prodMap
      (EuclideanSpace.equiv (Fin d) ℝ).symm.toHomeomorph.measurableEmbedding)
    (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      hermiteBasis μ p.1 * hermiteBasis ν (corrGauss γ p.1 p.2))
  rw [← hmap1]
  have hzip_emb : MeasurableEmbedding zip :=
    (MeasurableEquiv.arrowProdEquivProdArrow ℝ ℝ (Fin d)).symm.measurableEmbedding
  let coordFn : Fin d → ℝ × ℝ → ℝ := fun i p =>
    ((hermiteR (μ i)).eval p.1 * (hermiteR (ν i)).eval (γ i * p.1 + Real.sqrt (1 - (γ i) ^ 2) * p.2)) /
      (Real.sqrt ((μ i).factorial : ℝ) * Real.sqrt ((ν i).factorial : ℝ))
  have hrew : (fun x : (Fin d → ℝ) × (Fin d → ℝ) =>
      hermiteBasis μ (Prod.map e.symm e.symm x).1 *
        hermiteBasis ν (corrGauss γ (Prod.map e.symm e.symm x).1 (Prod.map e.symm e.symm x).2)) =
      fun x => (fun q : Fin d → ℝ × ℝ => ∏ i : Fin d, coordFn i (q i)) (zip x) := by
    funext ⟨x, y⟩
    dsimp [zip, hermiteBasis, corrGauss, coordFn, e]
    rw [← Finset.prod_mul_distrib]
    refine Finset.prod_congr rfl fun i _ => by ring
  rw [hrew, hzip_mp.integral_comp hzip_emb (fun q : Fin d → ℝ × ℝ => ∏ i : Fin d, coordFn i (q i)),
    MeasureTheory.integral_fintype_prod_eq_prod
      (μ := fun _ : Fin d => (gaussianReal 0 1).prod (gaussianReal 0 1)) (f := coordFn)]
  have hcoord_val : ∀ i : Fin d,
      ∫ p : ℝ × ℝ, coordFn i p ∂((gaussianReal 0 1).prod (gaussianReal 0 1)) =
        if μ i = ν i then (γ i) ^ (ν i) else 0 := by
    intro i
    dsimp [coordFn]
    rw [integral_div]
    have hint_i : Integrable (fun p : ℝ × ℝ =>
        (hermiteR (μ i)).eval p.1 * (hermiteR (ν i)).eval (γ i * p.1 + Real.sqrt (1 - (γ i) ^ 2) * p.2))
        ((gaussianReal 0 1).prod (gaussianReal 0 1)) := by
      have h1 : Integrable (fun p : ℝ × ℝ => (hermiteR (μ i)).eval p.1 ^ 2)
          ((gaussianReal 0 1).prod (gaussianReal 0 1)) := by
        have h1' : Integrable (fun x : ℝ => (hermiteR (μ i)).eval x ^ 2) (gaussianReal 0 1) :=
          (integrable_poly_gaussianReal (hermiteR (μ i) * hermiteR (μ i))).congr
            (Filter.Eventually.of_forall fun x => by simp [sq, Polynomial.eval_mul])
        exact h1'.comp_fst (gaussianReal 0 1)
      have h2 : Integrable (fun p : ℝ × ℝ =>
          (hermiteR (ν i)).eval (γ i * p.1 + Real.sqrt (1 - (γ i) ^ 2) * p.2) ^ 2)
          ((gaussianReal 0 1).prod (gaussianReal 0 1)) := by
        have h := integrable_poly_gaussianReal (hermiteR (ν i) * hermiteR (ν i))
        have h1ρ : 0 ≤ 1 - (γ i) ^ 2 := by nlinarith [sq_abs (γ i), abs_nonneg (γ i), hγ i]
        have hcomb := gaussianReal_linear_comb (a := γ i) (b := Real.sqrt (1 - (γ i) ^ 2))
          (by rw [Real.sq_sqrt h1ρ]; ring)
        rw [← hcomb] at h
        exact (h.comp_measurable
          ((measurable_const.mul measurable_fst).add (measurable_const.mul measurable_snd))).congr
          (Filter.Eventually.of_forall fun p => by simp [sq, Polynomial.eval_mul])
      exact integrable_mul_of_sq
        ((hermiteR (μ i)).continuous.comp continuous_fst).measurable
        ((hermiteR (ν i)).continuous.comp
          ((continuous_const.mul continuous_fst).add (continuous_const.mul continuous_snd))).measurable
        h1 h2
    rw [MeasureTheory.integral_prod _ hint_i, integral_hermiteR_mehler (μ i) (ν i) (hγ i)]
    split_ifs with h
    · rw [h, Real.mul_self_sqrt (Nat.cast_nonneg _), mul_div_cancel_right₀ _
        (Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero _))]
    · simp
  simp_rw [hcoord_val]
  by_cases hEq : μ = ν
  · subst hEq; simp
  · simp only [hEq, ↓reduceIte]
    have hex : ∃ i : Fin d, μ i ≠ ν i := by
      by_contra hall; push Not at hall; exact hEq (funext hall)
    obtain ⟨i, hi⟩ := hex
    exact Finset.prod_eq_zero (Finset.mem_univ i) (by simp [hi])

/-- Every 1D monomial `x^k` is a finite linear combination of `hermiteR 0, ..., hermiteR k`. -/
private lemma monomial_in_hermiteR_span : ∀ k : ℕ,
    ∃ c : Fin (k + 1) → ℝ, ∀ x : ℝ, x ^ k = ∑ j : Fin (k + 1), c j * (hermiteR j.1).eval x := by
  intro k
  induction k using Nat.strongRecOn with
  | ind k ih =>
      -- `X^k - hermiteR k` has degree `< k` (since `hermiteR k` is monic of degree `k`)!
      let r : Polynomial ℝ := X ^ k - hermiteR k
      have hr_deg : ∀ j : ℕ, k ≤ j → r.coeff j = 0 := by
        intro j hj
        by_cases hjk : j = k
        · subst hjk
          dsimp [r]
          rw [Polynomial.coeff_sub, Polynomial.coeff_X_pow_self]
          have hlc : (hermiteR j).coeff j = 1 := by
            have := (hermiteR_monic j).leadingCoeff
            rwa [Polynomial.leadingCoeff, hermiteR_natDegree] at this
          linarith
        · have hgt : k < j := lt_of_le_of_ne hj (Ne.symm hjk)
          dsimp [r]
          rw [Polynomial.coeff_sub, Polynomial.coeff_X_pow]
          simp only [hjk, ↓reduceIte,
            Polynomial.coeff_eq_zero_of_natDegree_lt (by rw [hermiteR_natDegree]; exact hgt), sub_zero]
      -- Express each `x^m` (`m < k`) via `ih m`.
      have hchoose : ∀ m : Fin k, ∃ c : Fin (m.1 + 1) → ℝ,
          ∀ x : ℝ, x ^ m.1 = ∑ j : Fin (m.1 + 1), c j * (hermiteR j.1).eval x :=
        fun m => ih m.1 m.2
      choose coef hcoef using hchoose
      let Ctot : Fin (k + 1) → ℝ := fun j =>
        (if j.1 = k then 1 else 0) +
          ∑ m : Fin k, r.coeff m.1 * (if hj : j.1 ≤ m.1 then coef m ⟨j.1, Nat.lt_succ_of_le hj⟩ else 0)
      refine ⟨Ctot, fun x => ?_⟩
      have hxk : x ^ k = (hermiteR k).eval x + r.eval x := by
        dsimp [r]; simp
      have hr_eval : r.eval x = ∑ m : Fin k, r.coeff m.1 * x ^ m.1 := by
        by_cases hr0 : r = 0
        · simp [hr0]
        · rw [Polynomial.eval_eq_sum_range' (n := k)]
          · rw [← Fin.sum_univ_eq_sum_range]
          · by_contra hge
            push Not at hge
            have hne : r.coeff r.natDegree ≠ 0 := Polynomial.leadingCoeff_ne_zero.mpr hr0
            exact hne (hr_deg r.natDegree hge)
      rw [hxk, hr_eval]
      simp_rw [hcoef]
      -- Swap sums and collect coefficients of `hermiteR j`!
      dsimp [Ctot]
      simp_rw [add_mul, Finset.sum_add_distrib, Finset.sum_mul]
      have h1 : (∑ j : Fin (k + 1), (if j.1 = k then (1 : ℝ) else 0) * (hermiteR j.1).eval x) =
          (hermiteR k).eval x := by
        rw [Finset.sum_eq_single (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1))]
        · simp
        · intro j _ hj
          have : j.1 ≠ k := fun h => hj (Fin.ext h)
          simp [this]
        · intro h; exact absurd (Finset.mem_univ _) h
      rw [h1]
      congr 1
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun m _ => ?_
      rw [Finset.mul_sum]
      have hsum_m : (∑ j : Fin (k + 1), r.coeff m.1 *
          (if hj : j.1 ≤ m.1 then coef m ⟨j.1, Nat.lt_succ_of_le hj⟩ else 0) * (hermiteR j.1).eval x) =
          ∑ j : Fin (m.1 + 1), r.coeff m.1 * (coef m j * (hermiteR j.1).eval x) := by
        rw [← Finset.sum_subset (s₁ := Finset.univ.filter fun j : Fin (k + 1) => j.1 ≤ m.1)
          (Finset.subset_univ _)]
        · refine Finset.sum_bij (fun j hj => ⟨j.1, Nat.lt_succ_of_le (Finset.mem_filter.mp hj).2⟩)
            ?_ ?_ ?_ ?_
          · intro _ _; exact Finset.mem_univ _
          · intro a _ b _ h; exact Fin.ext (by simpa using congrArg Fin.val h)
          · intro j _
            refine ⟨⟨j.1, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, Nat.le_of_lt_succ j.2⟩,
              Fin.ext rfl⟩
          · intro j hj
            have hle : j.1 ≤ m.1 := (Finset.mem_filter.mp hj).2
            simp only [hle, ↓reduceDIte, mul_assoc]
        · intro j _ hnot
          have hgt : ¬(j.1 ≤ m.1) := by simpa using hnot
          simp [hgt]
      exact hsum_m.symm

/-- Step 1–3 of completeness: `u ∈ L^2(stdGauss d)` orthogonal to all `hermiteBasis ν`
is orthogonal to every character `exp(i ⟨ξ, w⟩)`. -/
private lemma hermite_orth_cexp {d : ℕ} {u : EuclideanSpace ℝ (Fin d) → ℝ}
    (hu_meas : Measurable u) (hu_sq : Integrable (fun w => u w ^ 2) (stdGauss d))
    (horth : ∀ ν : MultiIdx d, ∫ w, u w * hermiteBasis ν w ∂stdGauss d = 0)
    (ξ : EuclideanSpace ℝ (Fin d)) :
    ∫ w, (u w : ℂ) * Complex.exp (Complex.I * (inner ℝ ξ w : ℂ)) ∂stdGauss d = 0 := by
  have hmono_orth : ∀ ν : MultiIdx d,
      ∫ w, u w * (∏ i : Fin d, (w i) ^ (ν i)) ∂stdGauss d = 0 := by
    intro ν
    have hchoose : ∀ i : Fin d, ∃ c : Fin (ν i + 1) → ℝ,
        ∀ x : ℝ, x ^ (ν i) = ∑ j : Fin (ν i + 1), c j * (hermiteR j.1).eval x :=
      fun i => monomial_in_hermiteR_span (ν i)
    choose coef hcoef using hchoose
    have hprod_expand : ∀ w : EuclideanSpace ℝ (Fin d),
        (∏ i : Fin d, (w i) ^ (ν i)) =
          ∑ α ∈ Fintype.piFinset (fun i : Fin d => (Finset.univ : Finset (Fin (ν i + 1)))),
            (∏ i : Fin d, coef i (α i) * Real.sqrt ((α i).1.factorial : ℝ)) *
              hermiteBasis (fun i => (α i).1) w := by
      intro w
      simp_rw [hcoef]
      rw [Finset.prod_univ_sum]
      refine Finset.sum_congr rfl fun α _ => ?_
      unfold hermiteBasis
      rw [← Finset.prod_mul_distrib]
      refine Finset.prod_congr rfl fun i _ => ?_
      have hpos : (0 : ℝ) < Real.sqrt ((α i).1.factorial : ℝ) :=
        Real.sqrt_pos.mpr (Nat.cast_pos.mpr (Nat.factorial_pos _))
      field_simp [hpos.ne']
    simp_rw [hprod_expand, Finset.mul_sum]
    have hint_term : ∀ α : ∀ i : Fin d, Fin (ν i + 1),
        Integrable (fun w => u w * ((∏ i : Fin d, coef i (α i) * Real.sqrt ((α i).1.factorial : ℝ)) *
          hermiteBasis (fun i => (α i).1) w)) (stdGauss d) := by
      intro α
      let Cα := ∏ i : Fin d, coef i (α i) * Real.sqrt ((α i).1.factorial : ℝ)
      have hrew : (fun w : EuclideanSpace ℝ (Fin d) =>
          u w * (Cα * hermiteBasis (fun i => (α i).1) w)) =
          fun w => Cα * (u w * hermiteBasis (fun i => (α i).1) w) := funext fun _ => by ring
      rw [hrew]
      refine Integrable.const_mul ?_ Cα
      have hHsq : Integrable (fun w => hermiteBasis (fun i => (α i).1) w ^ 2) (stdGauss d) := by
        let κ : MultiIdx d := fun i => (α i).1
        have hrew2 : (fun w : EuclideanSpace ℝ (Fin d) => hermiteBasis κ w ^ 2) =
            fun w => ∏ i : Fin d, ((hermiteR (κ i)).eval (w i) ^ 2 / ((κ i).factorial : ℝ)) := by
          funext w; unfold hermiteBasis
          rw [← Finset.prod_pow]
          refine Finset.prod_congr rfl fun i _ => by rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
        rw [hrew2]
        have hmp_e := measurePreserving_toLp_stdGauss d
        have hpi : Integrable (fun x : Fin d → ℝ =>
            ∏ i : Fin d, ((hermiteR (κ i)).eval (x i) ^ 2 / ((κ i).factorial : ℝ)))
            (Measure.pi fun _ : Fin d => gaussianReal 0 1) :=
          Integrable.fintype_prod (f := fun i x => (hermiteR (κ i)).eval x ^ 2 / ((κ i).factorial : ℝ)) fun i =>
            ((integrable_poly_gaussianReal (hermiteR (κ i) * hermiteR (κ i))).congr
              (Filter.Eventually.of_forall fun x => by simp [sq, Polynomial.eval_mul])).div_const _
        exact (hmp_e.integrable_comp_emb
          (EuclideanSpace.equiv (Fin d) ℝ).symm.toHomeomorph.measurableEmbedding).mp hpi
      exact integrable_mul_of_sq hu_meas (measurable_hermiteBasis _) hu_sq hHsq
    rw [integral_finsetSum _ fun α _ => hint_term α]
    refine Finset.sum_eq_zero fun α _ => ?_
    have hrew : (fun w : EuclideanSpace ℝ (Fin d) =>
        u w * ((∏ i : Fin d, coef i (α i) * Real.sqrt ((α i).1.factorial : ℝ)) *
          hermiteBasis (fun i => (α i).1) w)) =
        fun w => (∏ i : Fin d, coef i (α i) * Real.sqrt ((α i).1.factorial : ℝ)) *
          (u w * hermiteBasis (fun i => (α i).1) w) := funext fun _ => by ring
    rw [hrew, integral_const_mul, horth (fun i => (α i).1), mul_zero]
  have hpow_orth : ∀ (m : ℕ), ∫ w, u w * (inner ℝ ξ w) ^ m ∂stdGauss d = 0 := by
    intro m
    have hexp : ∀ w : EuclideanSpace ℝ (Fin d),
        (inner ℝ ξ w) ^ m = ∑ f : Fin m → Fin d,
          (∏ k : Fin m, ξ (f k)) * (∏ i : Fin d, (w i) ^ (Finset.univ.filter fun k : Fin m => f k = i).card) := by
      intro w
      rw [EuclideanSpace.inner_eq_star_dotProduct]
      simp only [dotProduct, star_trivial]
      rw [Finset.sum_pow']
      refine Finset.sum_congr rfl fun f _ => ?_
      have hcomm : (∏ k : Fin m, w (f k) * ξ (f k)) =
          (∏ k : Fin m, ξ (f k)) * ∏ k : Fin m, w (f k) := by
        rw [Finset.prod_mul_distrib, mul_comm]
      rw [hcomm]
      congr 1
      rw [← Finset.prod_fiberwise_of_maps_to (g := f) (t := Finset.univ) (fun _ _ => Finset.mem_univ _)]
      refine Finset.prod_congr rfl fun i _ => ?_
      rw [Finset.prod_congr rfl (fun k hk => by rw [(Finset.mem_filter.mp hk).2]),
        Finset.prod_const]
    simp_rw [hexp, Finset.mul_sum]
    have hint_f : ∀ f : Fin m → Fin d,
        Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
          u w * ((∏ k : Fin m, ξ (f k)) *
            ∏ i : Fin d, (w i) ^ (Finset.univ.filter fun k : Fin m => f k = i).card)) (stdGauss d) := by
      intro f
      let C := ∏ k : Fin m, ξ (f k)
      have hrew : (fun w : EuclideanSpace ℝ (Fin d) =>
          u w * (C * ∏ i : Fin d, (w i) ^ (Finset.univ.filter fun k : Fin m => f k = i).card)) =
          fun w => C * (u w * ∏ i : Fin d, (w i) ^ (Finset.univ.filter fun k : Fin m => f k = i).card) :=
        funext fun _ => by ring
      rw [hrew]
      refine Integrable.const_mul ?_ C
      have hPsq : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
          (∏ i : Fin d, (w i) ^ (Finset.univ.filter fun k : Fin m => f k = i).card) ^ 2) (stdGauss d) := by
        have hrew2 : (fun w : EuclideanSpace ℝ (Fin d) =>
            (∏ i : Fin d, (w i) ^ (Finset.univ.filter fun k : Fin m => f k = i).card) ^ 2) =
            fun w => ∏ i : Fin d, (w i) ^ (2 * (Finset.univ.filter fun k : Fin m => f k = i).card) := by
          funext w; rw [← Finset.prod_pow]; refine Finset.prod_congr rfl fun i _ => by rw [← pow_mul, mul_comm]
        rw [hrew2]
        have hmp_e := measurePreserving_toLp_stdGauss d
        have hpi : Integrable (fun x : Fin d → ℝ =>
            ∏ i : Fin d, (x i) ^ (2 * (Finset.univ.filter fun k : Fin m => f k = i).card))
            (Measure.pi fun _ : Fin d => gaussianReal 0 1) :=
          Integrable.fintype_prod (f := fun i x => x ^ (2 * (Finset.univ.filter fun k : Fin m => f k = i).card)) fun i =>
            (integrable_poly_gaussianReal (X ^ (2 * (Finset.univ.filter fun k : Fin m => f k = i).card))).congr
              (Filter.Eventually.of_forall fun x => by simp)
        exact (hmp_e.integrable_comp_emb
          (EuclideanSpace.equiv (Fin d) ℝ).symm.toHomeomorph.measurableEmbedding).mp hpi
      exact integrable_mul_of_sq hu_meas
        (Finset.measurable_prod Finset.univ fun i _ =>
          ((EuclideanSpace.proj i).continuous.measurable).pow_const _) hu_sq hPsq
    rw [integral_finsetSum _ fun f _ => hint_f f]
    refine Finset.sum_eq_zero fun f _ => ?_
    have hrew : (fun w : EuclideanSpace ℝ (Fin d) =>
        u w * ((∏ k : Fin m, ξ (f k)) *
          ∏ i : Fin d, (w i) ^ (Finset.univ.filter fun k : Fin m => f k = i).card)) =
        fun w => (∏ k : Fin m, ξ (f k)) *
          (u w * ∏ i : Fin d, (w i) ^ (Finset.univ.filter fun k : Fin m => f k = i).card) :=
      funext fun _ => by ring
    rw [hrew, integral_const_mul, hmono_orth, mul_zero]
  have hbound_int : Integrable (fun w : EuclideanSpace ℝ (Fin d) => |u w| * Real.exp |inner ℝ ξ w|)
      (stdGauss d) := by
    have hexp2 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => Real.exp (2 * |inner ℝ ξ w|))
        (stdGauss d) := by
      have hpos : Integrable (fun w : EuclideanSpace ℝ (Fin d) => Real.exp (inner ℝ ((2 : ℝ) • ξ) w))
          (stdGauss d) := by
        by_cases h0 : ‖(2 : ℝ) • ξ‖ = 0
        · have hξ0 : (2 : ℝ) • ξ = 0 := norm_eq_zero.mp h0
          simp [hξ0]
        · let udir : EuclideanSpace ℝ (Fin d) := (‖(2 : ℝ) • ξ‖)⁻¹ • ((2 : ℝ) • ξ)
          have hudir : ‖udir‖ = 1 := by
            rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr (lt_of_le_of_ne (norm_nonneg _) (Ne.symm h0))),
              inv_mul_cancel₀ h0]
          have h1 := ProbabilityTheory.integrable_exp_mul_gaussianReal (μ := 0) (v := 1) (‖(2 : ℝ) • ξ‖)
          rw [← stdGauss_map_inner_unit hudir] at h1
          have hcomp := h1.comp_measurable ((innerSL ℝ udir).continuous.measurable)
          refine hcomp.congr (Filter.Eventually.of_forall fun w => ?_)
          dsimp [Function.comp_def, udir]
          rw [inner_smul_left, RCLike.conj_to_real]
          congr 1; field_simp [h0]
      have hneg : Integrable (fun w : EuclideanSpace ℝ (Fin d) => Real.exp (inner ℝ ((-2 : ℝ) • ξ) w))
          (stdGauss d) := by
        by_cases h0 : ‖(-2 : ℝ) • ξ‖ = 0
        · have hξ0 : (-2 : ℝ) • ξ = 0 := norm_eq_zero.mp h0
          simp [hξ0]
        · let udir : EuclideanSpace ℝ (Fin d) := (‖(-2 : ℝ) • ξ‖)⁻¹ • ((-2 : ℝ) • ξ)
          have hudir : ‖udir‖ = 1 := by
            rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr (lt_of_le_of_ne (norm_nonneg _) (Ne.symm h0))),
              inv_mul_cancel₀ h0]
          have h1 := ProbabilityTheory.integrable_exp_mul_gaussianReal (μ := 0) (v := 1) (‖(-2 : ℝ) • ξ‖)
          rw [← stdGauss_map_inner_unit hudir] at h1
          have hcomp := h1.comp_measurable ((innerSL ℝ udir).continuous.measurable)
          refine hcomp.congr (Filter.Eventually.of_forall fun w => ?_)
          dsimp [Function.comp_def, udir]
          rw [inner_smul_left, RCLike.conj_to_real]
          congr 1; field_simp [h0]
      refine Integrable.mono' (hpos.add hneg)
        (Real.continuous_exp.measurable.comp (measurable_const.mul
          (continuous_abs.measurable.comp (innerSL ℝ ξ).continuous.measurable))).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => ?_)
      rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
      dsimp only [Pi.add_apply]
      simp only [inner_smul_left, RCLike.conj_to_real]
      rcases le_total 0 (inner ℝ ξ w) with hw | hw
      · rw [abs_of_nonneg hw]; linarith [Real.exp_pos ((-2 : ℝ) * inner ℝ ξ w)]
      · rw [abs_of_nonpos hw]
        have heq : 2 * -inner ℝ ξ w = (-2 : ℝ) * inner ℝ ξ w := by ring
        rw [heq]; linarith [Real.exp_pos ((2 : ℝ) * inner ℝ ξ w)]
    refine Integrable.mono' ((hu_sq.add hexp2).div_const 2)
      ((continuous_abs.measurable.comp hu_meas).mul
        (Real.continuous_exp.measurable.comp (continuous_abs.measurable.comp
          (innerSL ℝ ξ).continuous.measurable))).aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (abs_nonneg _) (Real.exp_pos _).le)]
    dsimp only [Pi.add_apply]
    have hsq : Real.exp |inner ℝ ξ w| ^ 2 = Real.exp (2 * |inner ℝ ξ w|) := by
      rw [sq, ← Real.exp_add]; congr 1; ring
    nlinarith [sq_nonneg (|u w| - Real.exp |inner ℝ ξ w|), sq_abs (u w)]
  let F : ℕ → EuclideanSpace ℝ (Fin d) → ℂ := fun M w =>
    (u w : ℂ) * ∑ m ∈ Finset.range M, (Complex.I * (inner ℝ ξ w : ℂ)) ^ m / (m.factorial : ℂ)
  have hF_meas : ∀ M, AEStronglyMeasurable (F M) (stdGauss d) := fun M =>
    ((Complex.continuous_ofReal.measurable.comp hu_meas).mul
      (Finset.measurable_sum (Finset.range M) fun m _ =>
        ((measurable_const.mul (Complex.continuous_ofReal.measurable.comp
          (innerSL ℝ ξ).continuous.measurable)).pow_const m).div_const _)).aestronglyMeasurable
  have hF_bd : ∀ M, ∀ᵐ w ∂stdGauss d, ‖F M w‖ ≤ |u w| * Real.exp |inner ℝ ξ w| := fun M =>
    Filter.Eventually.of_forall fun w => by
      dsimp [F]
      rw [norm_mul, Complex.norm_real, Real.norm_eq_abs]
      refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
      calc ‖∑ m ∈ Finset.range M, (Complex.I * (inner ℝ ξ w : ℂ)) ^ m / (m.factorial : ℂ)‖
          ≤ ∑ m ∈ Finset.range M, ‖(Complex.I * (inner ℝ ξ w : ℂ)) ^ m / (m.factorial : ℂ)‖ :=
            norm_sum_le _ _
        _ = ∑ m ∈ Finset.range M, |inner ℝ ξ w| ^ m / (m.factorial : ℝ) := by
            refine Finset.sum_congr rfl fun m _ => ?_
            rw [norm_div, norm_pow, norm_mul, Complex.norm_I, one_mul, Complex.norm_real,
              Real.norm_eq_abs, Complex.norm_natCast]
        _ ≤ Real.exp |inner ℝ ξ w| :=
            Real.sum_le_exp_of_nonneg (abs_nonneg _) M
  have hF_lim : ∀ᵐ w ∂stdGauss d, Tendsto (fun M => F M w) atTop
      (nhds ((u w : ℂ) * Complex.exp (Complex.I * (inner ℝ ξ w : ℂ)))) :=
    Filter.Eventually.of_forall fun w => by
      have hsum : HasSum (fun m : ℕ => (Complex.I * (inner ℝ ξ w : ℂ)) ^ m / (m.factorial : ℂ))
          (Complex.exp (Complex.I * (inner ℝ ξ w : ℂ))) := by
        rw [congrFun Complex.exp_eq_exp_ℂ]
        exact NormedSpace.expSeries_div_hasSum_exp (𝔸 := ℂ) (Complex.I * (inner ℝ ξ w : ℂ))
      exact hsum.tendsto_sum_nat.const_mul (u w : ℂ)
  have hF_zero : ∀ M, ∫ w, F M w ∂stdGauss d = 0 := by
    intro M
    have hterm_int : ∀ m ∈ Finset.range M, Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        (u w : ℂ) * ((Complex.I * (inner ℝ ξ w : ℂ)) ^ m / (m.factorial : ℂ))) (stdGauss d) := by
      intro m _
      refine Integrable.mono' hbound_int
        ((Complex.continuous_ofReal.measurable.comp hu_meas).mul
          (((measurable_const.mul (Complex.continuous_ofReal.measurable.comp
            (innerSL ℝ ξ).continuous.measurable)).pow_const m).div_const _)).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => ?_)
      rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, norm_div, norm_pow, norm_mul,
        Complex.norm_I, one_mul, Complex.norm_real, Real.norm_eq_abs, Complex.norm_natCast]
      exact mul_le_mul_of_nonneg_left (Real.pow_div_factorial_le_exp _ (abs_nonneg _) m) (abs_nonneg _)
    have hrew : F M = fun w => ∑ m ∈ Finset.range M,
        (u w : ℂ) * ((Complex.I * (inner ℝ ξ w : ℂ)) ^ m / (m.factorial : ℂ)) :=
      funext fun w => Finset.mul_sum _ _ _
    rw [hrew, integral_finsetSum _ hterm_int]
    refine Finset.sum_eq_zero fun m _ => ?_
    have hrew2 : (fun w : EuclideanSpace ℝ (Fin d) =>
        (u w : ℂ) * ((Complex.I * (inner ℝ ξ w : ℂ)) ^ m / (m.factorial : ℂ))) =
        fun w => (Complex.I ^ m / (m.factorial : ℂ)) * ((u w * (inner ℝ ξ w) ^ m : ℝ) : ℂ) := by
      funext w; rw [mul_pow]; push_cast; ring
    have hofR : (∫ a : EuclideanSpace ℝ (Fin d), ((u a * (inner ℝ ξ a) ^ m : ℝ) : ℂ) ∂stdGauss d) =
        ((∫ a : EuclideanSpace ℝ (Fin d), u a * (inner ℝ ξ a) ^ m ∂stdGauss d : ℝ) : ℂ) :=
      integral_ofReal
    rw [hrew2, integral_const_mul, hofR, hpow_orth m, Complex.ofReal_zero, mul_zero]
  have htend := MeasureTheory.tendsto_integral_of_dominated_convergence
    (fun w => |u w| * Real.exp |inner ℝ ξ w|) hF_meas hbound_int hF_bd hF_lim
  simp_rw [hF_zero] at htend
  exact tendsto_nhds_unique htend tendsto_const_nhds

/-- Step 4 of completeness: Gaussian convolution vanishes pointwise. -/
private lemma hermite_orth_conv {d : ℕ} {u : EuclideanSpace ℝ (Fin d) → ℝ}
    (hu_meas : Measurable u) (hu_int : Integrable u (stdGauss d))
    (hcexp_orth : ∀ ξ : EuclideanSpace ℝ (Fin d),
      ∫ w, (u w : ℂ) * Complex.exp (Complex.I * (inner ℝ ξ w : ℂ)) ∂stdGauss d = 0)
    {σ : ℝ} (hσ : 0 < σ) (x : EuclideanSpace ℝ (Fin d)) :
    ∫ w, u w * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)) ∂stdGauss d = 0 := by
  let b : ℂ := ((σ ^ 2 / 2 : ℝ) : ℂ)
  have hb_re : 0 < b.re := by dsimp [b]; positivity
  have hgauss_id : ∀ w : EuclideanSpace ℝ (Fin d),
      (Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)) : ℂ) =
        ((Real.pi / (σ ^ 2 / 2)) ^ ((d : ℝ) / 2) : ℝ)⁻¹ *
          ∫ ξ : EuclideanSpace ℝ (Fin d),
            Complex.exp (-b * (‖ξ‖ : ℂ) ^ 2 + Complex.I * (inner ℝ (x - w) ξ : ℂ)) := by
    intro w
    have h := GaussianFourier.integral_cexp_neg_mul_sq_norm_add (V := EuclideanSpace ℝ (Fin d)) hb_re Complex.I (x - w)
    simp only [finrank_euclideanSpace_fin, Complex.I_sq, neg_one_mul] at h
    have hpow : ((Real.pi : ℂ) / b) ^ ((d : ℂ) / 2) =
        (((Real.pi / (σ ^ 2 / 2)) ^ ((d : ℝ) / 2) : ℝ) : ℂ) := by
      dsimp [b]
      rw [← Complex.ofReal_div, Complex.ofReal_cpow (by positivity)]
      push_cast; rfl
    have hexp : -(‖x - w‖ : ℂ) ^ 2 / (4 * b) = ((-‖x - w‖ ^ 2 / (2 * σ ^ 2) : ℝ) : ℂ) := by
      dsimp [b]; push_cast; field_simp [hσ.ne']; ring
    rw [hpow, hexp, ← Complex.ofReal_exp] at h
    have hc_ne : (((Real.pi / (σ ^ 2 / 2)) ^ ((d : ℝ) / 2) : ℝ) : ℂ) ≠ 0 := by
      rw [Complex.ofReal_ne_zero]
      exact (Real.rpow_pos_of_pos (by positivity) _).ne'
    rw [h, Complex.ofReal_inv, ← mul_assoc, inv_mul_cancel₀ hc_ne, one_mul]
  suffices hC : ∫ w, (u w : ℂ) * (Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)) : ℂ) ∂stdGauss d = 0 by
    have hofR : (∫ w : EuclideanSpace ℝ (Fin d), ((u w * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)) : ℝ) : ℂ) ∂stdGauss d) =
        ((∫ w : EuclideanSpace ℝ (Fin d), u w * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)) ∂stdGauss d : ℝ) : ℂ) :=
      integral_ofReal
    have hre : (∫ w, (u w : ℂ) * (Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)) : ℂ) ∂stdGauss d) =
        ((∫ w, u w * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)) ∂stdGauss d : ℝ) : ℂ) := by
      rw [← hofR]
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      simp
    rw [hre] at hC
    exact Complex.ofReal_eq_zero.mp hC
  simp_rw [hgauss_id]
  let cσ : ℂ := ((((Real.pi / (σ ^ 2 / 2)) ^ ((d : ℝ) / 2) : ℝ)⁻¹ : ℝ) : ℂ)
  have hpull : (fun w : EuclideanSpace ℝ (Fin d) =>
      (u w : ℂ) * (((Real.pi / (σ ^ 2 / 2)) ^ ((d : ℝ) / 2) : ℝ)⁻¹ *
        ∫ ξ : EuclideanSpace ℝ (Fin d),
          Complex.exp (-b * (‖ξ‖ : ℂ) ^ 2 + Complex.I * (inner ℝ (x - w) ξ : ℂ)))) =
      fun w => cσ *
        ∫ ξ : EuclideanSpace ℝ (Fin d),
          (u w : ℂ) * Complex.exp (-b * (‖ξ‖ : ℂ) ^ 2 + Complex.I * (inner ℝ (x - w) ξ : ℂ)) := by
    funext w
    dsimp [cσ]
    rw [integral_const_mul]; push_cast; ring
  rw [hpull, integral_const_mul]
  have hkern_int : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      (u p.1 : ℂ) * Complex.exp (-b * (‖p.2‖ : ℂ) ^ 2 + Complex.I * (inner ℝ (x - p.1) p.2 : ℂ)))
      ((stdGauss d).prod (volume : Measure (EuclideanSpace ℝ (Fin d)))) := by
    have hξ_int : Integrable (fun ξ : EuclideanSpace ℝ (Fin d) =>
        Real.exp (-(σ ^ 2 / 2) * ‖ξ‖ ^ 2)) volume := by
      have h := GaussianFourier.integrable_cexp_neg_mul_sq_norm_add
        (V := EuclideanSpace ℝ (Fin d)) hb_re 0 (0 : EuclideanSpace ℝ (Fin d))
      refine h.norm.congr (Filter.Eventually.of_forall fun ξ => ?_)
      dsimp [b]
      simp [Complex.norm_exp, sq, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im]
    have hdom : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        |u p.1| * Real.exp (-(σ ^ 2 / 2) * ‖p.2‖ ^ 2)) ((stdGauss d).prod volume) :=
      hu_int.abs.mul_prod hξ_int
    refine Integrable.mono' hdom
      ((Complex.continuous_ofReal.measurable.comp (hu_meas.comp measurable_fst)).mul
        (Complex.continuous_exp.measurable.comp
          ((measurable_const.mul
              ((Complex.continuous_ofReal.measurable.comp
                (continuous_norm.measurable.comp measurable_snd)).pow_const 2)).add
            (measurable_const.mul (Complex.continuous_ofReal.measurable.comp
              (continuous_inner.measurable.comp
                ((measurable_const.sub measurable_fst).prodMk measurable_snd))))))).aestronglyMeasurable
      (Filter.Eventually.of_forall fun p => ?_)
    rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, Complex.norm_exp]
    have hre : (-b * (‖p.2‖ : ℂ) ^ 2 + Complex.I * (inner ℝ (x - p.1) p.2 : ℂ)).re =
        -(σ ^ 2 / 2) * ‖p.2‖ ^ 2 := by
      dsimp [b]
      simp [sq, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im,
        Complex.I_re, Complex.I_im]
    rw [hre]
  rw [← MeasureTheory.integral_prod _ hkern_int, MeasureTheory.integral_prod_symm _ hkern_int]
  have hinner0 : ∀ ξ : EuclideanSpace ℝ (Fin d),
      ∫ w, (u w : ℂ) * Complex.exp (-b * (‖ξ‖ : ℂ) ^ 2 + Complex.I * (inner ℝ (x - w) ξ : ℂ)) ∂stdGauss d = 0 := by
    intro ξ
    have hsplit : (fun w : EuclideanSpace ℝ (Fin d) =>
        (u w : ℂ) * Complex.exp (-b * (‖ξ‖ : ℂ) ^ 2 + Complex.I * (inner ℝ (x - w) ξ : ℂ))) =
        fun w => Complex.exp (-b * (‖ξ‖ : ℂ) ^ 2 + Complex.I * (inner ℝ x ξ : ℂ)) *
          ((u w : ℂ) * Complex.exp (Complex.I * (inner ℝ (-ξ) w : ℂ))) := by
      funext w
      rw [inner_sub_left, inner_neg_left, real_inner_comm w ξ]
      have heq : -b * (‖ξ‖ : ℂ) ^ 2 + Complex.I * ((inner ℝ x ξ - inner ℝ w ξ : ℝ) : ℂ) =
          (-b * (‖ξ‖ : ℂ) ^ 2 + Complex.I * (inner ℝ x ξ : ℂ)) + Complex.I * ((-inner ℝ w ξ : ℝ) : ℂ) := by
        push_cast; ring
      rw [heq, Complex.exp_add]; ring
    rw [hsplit, integral_const_mul, hcexp_orth (-ξ), mul_zero]
  simp_rw [hinner0]
  simp

/-- Step 5 of completeness: testing against any bounded continuous function gives 0. -/
private lemma hermite_orth_bcf {d : ℕ} {u : EuclideanSpace ℝ (Fin d) → ℝ}
    (hu_meas : Measurable u) (hu_int : Integrable u (stdGauss d))
    (hconv_zero : ∀ (σ : ℝ), 0 < σ → ∀ x : EuclideanSpace ℝ (Fin d),
      ∫ w, u w * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)) ∂stdGauss d = 0)
    (ψ : BoundedContinuousFunction (EuclideanSpace ℝ (Fin d)) ℝ) :
    ∫ w, u w * ψ w ∂stdGauss d = 0 := by
  obtain ⟨B, hB⟩ : ∃ B : ℝ, ∀ x, |ψ x| ≤ B := ⟨‖ψ‖, fun x => by
    simpa [Real.norm_eq_abs] using ψ.norm_coe_le_norm x⟩
  have hB_nn : 0 ≤ B := le_trans (abs_nonneg _) (hB 0)
  have hsmooth_zero : ∀ (σ : ℝ), 0 < σ →
      ∫ w, u w * (∫ z, ψ (w + σ • z) ∂stdGauss d) ∂stdGauss d = 0 := by
    intro σ hσ
    have hrew_z : ∀ w : EuclideanSpace ℝ (Fin d),
        ∫ z, ψ (w + σ • z) ∂stdGauss d =
          (2 * Real.pi * σ ^ 2) ^ (-(d : ℝ) / 2) *
            ∫ x, ψ x * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)) := by
      intro w
      rw [integral_stdGauss_eq_volume]
      have h1 : ∫ z : EuclideanSpace ℝ (Fin d),
          ψ (σ • z + w) * Real.exp (-‖(σ • z + w) - w‖ ^ 2 / (2 * σ ^ 2)) =
          (σ ^ d)⁻¹ * ∫ x : EuclideanSpace ℝ (Fin d),
            ψ x * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)) := by
        have hsc := MeasureTheory.Measure.integral_comp_smul_of_nonneg (μ := volume)
          (f := fun y : EuclideanSpace ℝ (Fin d) =>
            ψ (y + w) * Real.exp (-‖(y + w) - w‖ ^ 2 / (2 * σ ^ 2))) σ (hR := hσ.le)
        have htr := MeasureTheory.integral_add_right_eq_self (μ := volume)
          (fun x : EuclideanSpace ℝ (Fin d) =>
            ψ x * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2))) w
        simp only [finrank_euclideanSpace_fin, smul_eq_mul] at hsc
        rw [hsc, htr]
      have h2 : (fun z : EuclideanSpace ℝ (Fin d) =>
          stdGaussDensity d z * ψ (w + σ • z)) =
          fun z => (2 * Real.pi) ^ (-(d : ℝ) / 2) *
            (ψ (σ • z + w) * Real.exp (-‖(σ • z + w) - w‖ ^ 2 / (2 * σ ^ 2))) := by
        funext z
        unfold stdGaussDensity
        rw [add_sub_cancel_right, add_comm (σ • z) w, norm_smul, Real.norm_eq_abs, abs_of_pos hσ,
          mul_pow]
        have hdiv : -(σ ^ 2 * ‖z‖ ^ 2) / (2 * σ ^ 2) = -‖z‖ ^ 2 / 2 := by
          field_simp [hσ.ne']
        rw [hdiv]; ring
      simp_rw [smul_eq_mul]
      rw [h2, integral_const_mul, h1, ← mul_assoc]
      congr 1
      symm
      rw [Real.mul_rpow (by positivity) (by positivity)]
      congr 1
      rw [← Real.rpow_natCast σ 2, ← Real.rpow_mul hσ.le, ← Real.rpow_natCast σ d, ← Real.rpow_neg hσ.le]
      congr 1; ring
    simp_rw [hrew_z]
    have hpull : (fun w : EuclideanSpace ℝ (Fin d) =>
        u w * ((2 * Real.pi * σ ^ 2) ^ (-(d : ℝ) / 2) *
          ∫ x, ψ x * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)))) =
        fun w => (2 * Real.pi * σ ^ 2) ^ (-(d : ℝ) / 2) *
          ∫ x, u w * (ψ x * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2))) := by
      funext w; rw [integral_const_mul]; ring
    rw [hpull, integral_const_mul]
    have hint_wx : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        u p.1 * (ψ p.2 * Real.exp (-‖p.2 - p.1‖ ^ 2 / (2 * σ ^ 2))))
        ((stdGauss d).prod volume) := by
      have hnorm_int : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          |u p.1| * (B * Real.exp (-‖p.2 - p.1‖ ^ 2 / (2 * σ ^ 2))))
          ((stdGauss d).prod volume) := by
        have hmeas_g : Measurable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
            |u p.1| * (B * Real.exp (-‖p.2 - p.1‖ ^ 2 / (2 * σ ^ 2)))) :=
          (continuous_abs.measurable.comp (hu_meas.comp measurable_fst)).mul
            (measurable_const.mul (Real.continuous_exp.measurable.comp
              ((((continuous_norm.pow 2).comp (continuous_snd.sub continuous_fst)).neg).div_const _).measurable))
        rw [integrable_prod_iff hmeas_g.aestronglyMeasurable]
        have hvol_val : ∀ w : EuclideanSpace ℝ (Fin d),
            ∫ x : EuclideanSpace ℝ (Fin d), Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)) =
              (Real.pi / (1 / (2 * σ ^ 2))) ^ ((d : ℝ) / 2) := fun w => by
          rw [MeasureTheory.integral_sub_right_eq_self
            (fun y : EuclideanSpace ℝ (Fin d) => Real.exp (-‖y‖ ^ 2 / (2 * σ ^ 2))) w]
          have hrew : (fun y : EuclideanSpace ℝ (Fin d) => Real.exp (-‖y‖ ^ 2 / (2 * σ ^ 2))) =
              fun y => Real.exp (-(1 / (2 * σ ^ 2)) * ‖y‖ ^ 2) := funext fun y => by congr 1; ring
          rw [hrew, GaussianFourier.integral_rexp_neg_mul_sq_norm (by positivity)]
          simp
        have hvol_int : ∀ w : EuclideanSpace ℝ (Fin d),
            Integrable (fun x : EuclideanSpace ℝ (Fin d) => Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2))) volume := by
          intro w
          have hbase : Integrable (fun y : EuclideanSpace ℝ (Fin d) =>
              Real.exp (-(1 / (2 * σ ^ 2)) * ‖y‖ ^ 2)) volume := by
            have h := GaussianFourier.integrable_cexp_neg_mul_sq_norm_add (V := EuclideanSpace ℝ (Fin d))
              (b := ((1 / (2 * σ ^ 2) : ℝ) : ℂ)) (by rw [Complex.ofReal_re]; positivity) 0
              (0 : EuclideanSpace ℝ (Fin d))
            refine h.norm.congr (Filter.Eventually.of_forall fun y => ?_)
            simp [Complex.norm_exp, sq, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im]
          have htrans := hbase.comp_sub_right w
          refine htrans.congr (Filter.Eventually.of_forall fun x => ?_)
          dsimp [Function.comp_def]; congr 1; ring
        refine ⟨Filter.Eventually.of_forall fun w => ((hvol_int w).const_mul B).const_mul |u w|, ?_⟩
        have hnorm_eq : (fun w : EuclideanSpace ℝ (Fin d) =>
            ∫ x, ‖|u w| * (B * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)))‖) =
            fun w => (B * (Real.pi / (1 / (2 * σ ^ 2))) ^ ((d : ℝ) / 2)) * |u w| := by
          funext w
          have hnn : ∀ x, ‖|u w| * (B * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)))‖ =
              (|u w| * B) * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)) := fun x => by
            rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (abs_nonneg _) (mul_nonneg hB_nn (Real.exp_pos _).le))]
            ring
          simp_rw [hnn]
          rw [integral_const_mul, hvol_val w]; ring
        rw [hnorm_eq]
        exact hu_int.abs.const_mul _
      refine Integrable.mono' hnorm_int
        ((hu_meas.comp measurable_fst).mul
          ((ψ.continuous.measurable.comp measurable_snd).mul
            (Real.continuous_exp.measurable.comp
              ((((continuous_norm.pow 2).comp (continuous_snd.sub continuous_fst)).neg).div_const _).measurable))).aestronglyMeasurable
        (Filter.Eventually.of_forall fun p => ?_)
      rw [Real.norm_eq_abs, abs_mul, abs_mul, abs_of_pos (Real.exp_pos _)]
      exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (hB p.2) (Real.exp_pos _).le) (abs_nonneg _)
    rw [← MeasureTheory.integral_prod _ hint_wx, MeasureTheory.integral_prod_symm _ hint_wx]
    have hinner0 : ∀ x : EuclideanSpace ℝ (Fin d),
        ∫ w, u w * (ψ x * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2))) ∂stdGauss d = 0 := by
      intro x
      have hrew : (fun w : EuclideanSpace ℝ (Fin d) =>
          u w * (ψ x * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)))) =
          fun w => ψ x * (u w * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2))) := funext fun _ => by ring
      rw [hrew, integral_const_mul, hconv_zero σ hσ x, mul_zero]
    simp_rw [hinner0]
    simp
  let G : ℕ → EuclideanSpace ℝ (Fin d) → ℝ := fun n w =>
    u w * ∫ z, ψ (w + ((n + 1 : ℝ)⁻¹) • z) ∂stdGauss d
  have hG_meas : ∀ n, AEStronglyMeasurable (G n) (stdGauss d) := fun n => by
    have hadd_m : Measurable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        p.1 + ((n + 1 : ℝ)⁻¹) • p.2) :=
      Continuous.measurable (by fun_prop)
    have hsm : Measurable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        ψ (p.1 + ((n + 1 : ℝ)⁻¹) • p.2)) :=
      ψ.continuous.measurable.comp hadd_m
    have hint_m : Measurable (fun w => ∫ z, ψ (w + ((n + 1 : ℝ)⁻¹) • z) ∂stdGauss d) :=
      ((show Measurable (Function.uncurry fun w z => ψ (w + ((n + 1 : ℝ)⁻¹) • z)) from hsm).stronglyMeasurable.integral_prod_right
        (ν := stdGauss d)).measurable
    exact (hu_meas.mul hint_m).aestronglyMeasurable
  have hG_bd : ∀ n, ∀ᵐ w ∂stdGauss d, ‖G n w‖ ≤ B * |u w| := fun n =>
    Filter.Eventually.of_forall fun w => by
      dsimp [G]
      simp only [abs_mul]
      have h1 : |∫ z, ψ (w + ((n + 1 : ℝ)⁻¹) • z) ∂stdGauss d| ≤ B := by
        calc |∫ z, ψ (w + ((n + 1 : ℝ)⁻¹) • z) ∂stdGauss d|
            ≤ ∫ z, |ψ (w + ((n + 1 : ℝ)⁻¹) • z)| ∂stdGauss d := abs_integral_le_integral_abs
          _ ≤ ∫ _z, B ∂stdGauss d := integral_mono_of_nonneg
              (Filter.Eventually.of_forall fun _ => abs_nonneg _) (integrable_const B)
              (Filter.Eventually.of_forall fun z => hB _)
          _ = B := by rw [integral_const, probReal_univ, one_smul]
      calc |u w| * |∫ z, ψ (w + ((n + 1 : ℝ)⁻¹) • z) ∂stdGauss d|
          ≤ |u w| * B := mul_le_mul_of_nonneg_left h1 (abs_nonneg _)
        _ = B * |u w| := mul_comm _ _
  have hG_lim : ∀ᵐ w ∂stdGauss d, Tendsto (fun n => G n w) atTop (nhds (u w * ψ w)) :=
    Filter.Eventually.of_forall fun w => by
      have hinner : Tendsto (fun n : ℕ => ∫ z, ψ (w + ((n + 1 : ℝ)⁻¹) • z) ∂stdGauss d) atTop (nhds (ψ w)) := by
        have h1 := MeasureTheory.tendsto_integral_of_dominated_convergence (μ := stdGauss d)
          (F := fun (n : ℕ) (z : EuclideanSpace ℝ (Fin d)) => ψ (w + ((n + 1 : ℝ)⁻¹) • z))
          (f := fun _ : EuclideanSpace ℝ (Fin d) => ψ w)
          (fun _ : EuclideanSpace ℝ (Fin d) => B)
          (fun n => (ψ.continuous.comp (by fun_prop)).measurable.aestronglyMeasurable)
          (integrable_const B)
          (fun n => Filter.Eventually.of_forall fun z => by rw [Real.norm_eq_abs]; exact hB _)
          (Filter.Eventually.of_forall fun z => by
            have hinv : Tendsto (fun n : ℕ => ((n : ℝ) + 1)⁻¹) atTop (nhds 0) := by
              simpa [one_div] using tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)
            have hsc : Tendsto (fun n : ℕ => w + ((n + 1 : ℝ)⁻¹) • z) atTop (nhds w) := by
              simpa using tendsto_const_nhds.add (hinv.smul_const z)
            exact (ψ.continuous.tendsto w).comp hsc)
        simpa [integral_const, probReal_univ] using h1
      exact hinner.const_mul (u w)
  have hG_zero : ∀ n, ∫ w, G n w ∂stdGauss d = 0 := fun n =>
    hsmooth_zero ((n + 1 : ℝ)⁻¹) (by positivity)
  have htend := MeasureTheory.tendsto_integral_of_dominated_convergence
    (fun w => B * |u w|) hG_meas (hu_int.abs.const_mul B) hG_bd hG_lim
  simp_rw [hG_zero] at htend
  exact tendsto_nhds_unique htend tendsto_const_nhds

/-- Completeness of the multivariate Hermite basis in `L^2(stdGauss d)` (Section 6.3, lines 1324–1329):
any `u ∈ L^2(stdGauss d)` orthogonal to all `hermiteBasis ν` vanishes `stdGauss d`-a.e.! -/
theorem hermiteBasis_complete {d : ℕ} {u : EuclideanSpace ℝ (Fin d) → ℝ}
    (hu_meas : Measurable u) (hu_sq : Integrable (fun w => u w ^ 2) (stdGauss d))
    (horth : ∀ ν : MultiIdx d, ∫ w, u w * hermiteBasis ν w ∂stdGauss d = 0) :
    u =ᵐ[stdGauss d] 0 := by
  have hcexp_orth : ∀ ξ : EuclideanSpace ℝ (Fin d),
      ∫ w, (u w : ℂ) * Complex.exp (Complex.I * (inner ℝ ξ w : ℂ)) ∂stdGauss d = 0 :=
    fun ξ => hermite_orth_cexp hu_meas hu_sq horth ξ
  have hu_int : Integrable u (stdGauss d) := by
    refine Integrable.mono' ((hu_sq.add (integrable_const (1 : ℝ))).div_const 2)
      hu_meas.aestronglyMeasurable (Filter.Eventually.of_forall fun w => ?_)
    rw [Real.norm_eq_abs]
    dsimp only [Pi.add_apply]
    nlinarith [sq_nonneg (|u w| - 1), sq_abs (u w)]
  have hconv_zero : ∀ (σ : ℝ), 0 < σ → ∀ x : EuclideanSpace ℝ (Fin d),
      ∫ w, u w * Real.exp (-‖x - w‖ ^ 2 / (2 * σ ^ 2)) ∂stdGauss d = 0 :=
    fun _ hσ x => hermite_orth_conv hu_meas hu_int hcexp_orth hσ x
  have htest_zero : ∀ ψ : BoundedContinuousFunction (EuclideanSpace ℝ (Fin d)) ℝ,
      ∫ w, u w * ψ w ∂stdGauss d = 0 :=
    fun ψ => hermite_orth_bcf hu_meas hu_int hconv_zero ψ
  -- Step 6: Split `u = u⁺ - u⁻` and apply `ext_of_forall_integral_eq_of_IsFiniteMeasure`!
  let up : EuclideanSpace ℝ (Fin d) → ℝ := fun w => max (u w) 0
  let um : EuclideanSpace ℝ (Fin d) → ℝ := fun w => max (-u w) 0
  have hup_meas : Measurable up := hu_meas.max measurable_const
  have hum_meas : Measurable um := hu_meas.neg.max measurable_const
  have hup_int : Integrable up (stdGauss d) := by
    refine Integrable.mono' hu_int.abs hup_meas.aestronglyMeasurable (Filter.Eventually.of_forall fun w => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (le_max_right _ _)]
    exact max_le (le_abs_self _) (abs_nonneg _)
  have hum_int : Integrable um (stdGauss d) := by
    refine Integrable.mono' hu_int.abs hum_meas.aestronglyMeasurable (Filter.Eventually.of_forall fun w => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (le_max_right _ _)]
    exact max_le (neg_le_abs _) (abs_nonneg _)
  let μp : Measure (EuclideanSpace ℝ (Fin d)) := (stdGauss d).withDensity fun w => ENNReal.ofReal (up w)
  let μm : Measure (EuclideanSpace ℝ (Fin d)) := (stdGauss d).withDensity fun w => ENNReal.ofReal (um w)
  have : IsFiniteMeasure μp := by
    refine ⟨?_⟩
    unfold μp
    rw [withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
      ← ofReal_integral_eq_lintegral_ofReal hup_int (Filter.Eventually.of_forall fun _ => le_max_right _ _)]
    exact ENNReal.ofReal_lt_top
  have : IsFiniteMeasure μm := by
    refine ⟨?_⟩
    unfold μm
    rw [withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
      ← ofReal_integral_eq_lintegral_ofReal hum_int (Filter.Eventually.of_forall fun _ => le_max_right _ _)]
    exact ENNReal.ofReal_lt_top
  have hμ_eq : μp = μm := by
    refine ext_of_forall_integral_eq_of_IsFiniteMeasure fun ψ => ?_
    unfold μp μm
    rw [integral_withDensity_eq_integral_toReal_smul hup_meas.ennreal_ofReal
        (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top),
      integral_withDensity_eq_integral_toReal_smul hum_meas.ennreal_ofReal
        (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
    have h1 : ∀ w, (ENNReal.ofReal (up w)).toReal • ψ w = up w * ψ w := fun w => by
      rw [ENNReal.toReal_ofReal (le_max_right _ _), smul_eq_mul]
    have h2 : ∀ w, (ENNReal.ofReal (um w)).toReal • ψ w = um w * ψ w := fun w => by
      rw [ENNReal.toReal_ofReal (le_max_right _ _), smul_eq_mul]
    simp_rw [h1, h2]
    have hB : ∃ B : ℝ, ∀ x, |ψ x| ≤ B := ⟨‖ψ‖, fun x => by simpa [Real.norm_eq_abs] using ψ.norm_coe_le_norm x⟩
    obtain ⟨B, hB⟩ := hB
    have hup_ψ : Integrable (fun w => up w * ψ w) (stdGauss d) :=
      Integrable.mono' (hup_int.const_mul (max B 0))
        (hup_meas.mul ψ.continuous.measurable).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (le_max_right _ _)]
          have := mul_le_mul_of_nonneg_left (le_trans (hB w) (le_max_left B 0)) (le_max_right (u w) 0)
          linarith)
    have hum_ψ : Integrable (fun w => um w * ψ w) (stdGauss d) :=
      Integrable.mono' (hum_int.const_mul (max B 0))
        (hum_meas.mul ψ.continuous.measurable).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (le_max_right _ _)]
          have := mul_le_mul_of_nonneg_left (le_trans (hB w) (le_max_left B 0)) (le_max_right (-u w) 0)
          linarith)
    have hsub : (fun w => up w * ψ w - um w * ψ w) = fun w => u w * ψ w := by
      funext w; dsimp [up, um]
      rcases le_total 0 (u w) with hw | hw
      · rw [max_eq_left hw, max_eq_right (by linarith)]; ring
      · rw [max_eq_right hw, max_eq_left (by linarith)]; ring
    have hdiff := htest_zero ψ
    rw [← hsub, integral_sub hup_ψ hum_ψ] at hdiff
    linarith
  -- Deduce `up =ᵐ um`, hence `u =ᵐ 0`!
  have hpos_zero : (stdGauss d) {w | 0 < u w} = 0 := by
    let S := {w : EuclideanSpace ℝ (Fin d) | 0 < u w}
    have hS : MeasurableSet S := hu_meas measurableSet_Ioi
    have heq := congrArg (fun m => m S) hμ_eq
    dsimp [μp, μm] at heq
    rw [withDensity_apply _ hS, withDensity_apply _ hS] at heq
    have hRHS : ∫⁻ w in S, ENNReal.ofReal (um w) ∂stdGauss d = 0 := by
      refine (lintegral_eq_zero_iff hum_meas.ennreal_ofReal).mpr ?_
      change ∀ᵐ w ∂(stdGauss d).restrict S, ENNReal.ofReal (um w) = 0
      rw [ae_restrict_iff' hS]
      exact Filter.Eventually.of_forall fun w hw => by
        have h : um w = 0 := max_eq_right (by linarith [show 0 < u w from hw])
        simp [h]
    rw [hRHS, lintegral_eq_zero_iff hup_meas.ennreal_ofReal] at heq
    have heq' : ∀ᵐ w ∂(stdGauss d).restrict S, ENNReal.ofReal (up w) = 0 := heq
    rw [ae_restrict_iff' hS] at heq'
    have hsub : S ⊆ {w | ¬(w ∈ S → ENNReal.ofReal (up w) = 0)} := by
      intro w hw hcontra
      have h0 := hcontra hw
      rw [ENNReal.ofReal_eq_zero] at h0
      have : 0 < up w := lt_of_lt_of_le (show 0 < u w from hw) (le_max_left _ _)
      linarith
    exact measure_mono_null hsub heq'
  have hneg_zero : (stdGauss d) {w | u w < 0} = 0 := by
    let S := {w : EuclideanSpace ℝ (Fin d) | u w < 0}
    have hS : MeasurableSet S := hu_meas measurableSet_Iio
    have heq := congrArg (fun m => m S) hμ_eq
    dsimp [μp, μm] at heq
    rw [withDensity_apply _ hS, withDensity_apply _ hS] at heq
    have hLHS : ∫⁻ w in S, ENNReal.ofReal (up w) ∂stdGauss d = 0 := by
      refine (lintegral_eq_zero_iff hup_meas.ennreal_ofReal).mpr ?_
      change ∀ᵐ w ∂(stdGauss d).restrict S, ENNReal.ofReal (up w) = 0
      rw [ae_restrict_iff' hS]
      exact Filter.Eventually.of_forall fun w hw => by
        have h : up w = 0 := max_eq_right (le_of_lt (show u w < 0 from hw))
        simp [h]
    rw [hLHS] at heq
    have hR0 : ∀ᵐ w ∂(stdGauss d).restrict S, ENNReal.ofReal (um w) = 0 :=
      (lintegral_eq_zero_iff hum_meas.ennreal_ofReal).mp heq.symm
    rw [ae_restrict_iff' hS] at hR0
    have hsub : S ⊆ {w | ¬(w ∈ S → ENNReal.ofReal (um w) = 0)} := by
      intro w hw hcontra
      have h0 := hcontra hw
      rw [ENNReal.ofReal_eq_zero] at h0
      have : 0 < um w := lt_of_lt_of_le (by linarith [show u w < 0 from hw]) (le_max_left _ _)
      linarith
    exact measure_mono_null hsub hR0
  have hunion : {w : EuclideanSpace ℝ (Fin d) | u w ≠ 0} ⊆ {w | 0 < u w} ∪ {w | u w < 0} := by
    intro w hw
    rcases lt_trichotomy (u w) 0 with h | h | h
    · exact Or.inr h
    · exact absurd h hw
    · exact Or.inl h
  have hnull : (stdGauss d) {w | u w ≠ 0} = 0 :=
    measure_mono_null hunion (measure_union_null hpos_zero hneg_zero)
  exact (ae_iff.mpr (by simpa [Pi.zero_apply] using hnull))

/-- Finite box of multi-indices `ν` with `ν i ≤ K` for all `i : Fin d`. -/
def idxBox (d K : ℕ) : Finset (MultiIdx d) :=
  Fintype.piFinset fun _ : Fin d => Finset.range (K + 1)

/-- Finite set of multi-indices `ν` with exact total degree `|ν| = k`. -/
def idxDeg (d k : ℕ) : Finset (MultiIdx d) :=
  (idxBox d k).filter fun ν => multiDegree ν = k

lemma mem_idxBox_of_le {d K : ℕ} {ν : MultiIdx d} (h : ∀ i, ν i ≤ K) :
    ν ∈ idxBox d K :=
  Fintype.mem_piFinset.mpr fun i => Finset.mem_range.mpr (Nat.lt_succ_of_le (h i))

lemma mem_idxDeg_iff {d k : ℕ} {ν : MultiIdx d} :
    ν ∈ idxDeg d k ↔ multiDegree ν = k := by
  simp only [idxDeg, Finset.mem_filter, and_iff_right_iff_imp]
  intro h
  refine mem_idxBox_of_le fun i => ?_
  calc ν i ≤ ∑ j : Fin d, ν j := Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)
    _ = k := h

/-- Hermite coefficient `c_ν(f) = E[f(W) H_ν(W)]`. -/
noncomputable def hermiteCoeff {d : ℕ} (f : EuclideanSpace ℝ (Fin d) → ℝ) (ν : MultiIdx d) : ℝ :=
  ∫ w, f w * hermiteBasis ν w ∂stdGauss d

/-- Helper: `hermiteBasis ν` belongs to `L^2(stdGauss d)` (with `L^2`-norm `1`). -/
lemma integrable_hermiteBasis_sq {d : ℕ} (ν : MultiIdx d) :
    Integrable (fun w => hermiteBasis ν w ^ 2) (stdGauss d) := by
  have hrew : (fun w : EuclideanSpace ℝ (Fin d) => hermiteBasis ν w ^ 2) =
      fun w => ∏ i : Fin d, ((hermiteR (ν i)).eval (w i) ^ 2 / ((ν i).factorial : ℝ)) := by
    funext w; unfold hermiteBasis
    rw [← Finset.prod_pow]
    refine Finset.prod_congr rfl fun i _ => by rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  rw [hrew]
  have hmp_e := measurePreserving_toLp_stdGauss d
  have hpi : Integrable (fun x : Fin d → ℝ =>
      ∏ i : Fin d, ((hermiteR (ν i)).eval (x i) ^ 2 / ((ν i).factorial : ℝ)))
      (Measure.pi fun _ : Fin d => gaussianReal 0 1) :=
    Integrable.fintype_prod (f := fun i x => (hermiteR (ν i)).eval x ^ 2 / ((ν i).factorial : ℝ)) fun i =>
      ((integrable_poly_gaussianReal (hermiteR (ν i) * hermiteR (ν i))).congr
        (Filter.Eventually.of_forall fun x => by simp [sq, Polynomial.eval_mul])).div_const _
  exact (hmp_e.integrable_comp_emb
    (EuclideanSpace.equiv (Fin d) ℝ).symm.toHomeomorph.measurableEmbedding).mp hpi

/-- Bessel & Parseval identity for `L^2(stdGauss d)`:
`f` is approximated in `L^2` by its Hermite partial sums `S_K f`, and `∑' ν, c_ν(f)^2 = E[f^2]`. -/
theorem hermite_parseval {d : ℕ} {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf_meas : Measurable f) (hf_sq : Integrable (fun w => f w ^ 2) (stdGauss d)) :
    Summable (fun ν : MultiIdx d => hermiteCoeff f ν ^ 2) ∧
    (∑' ν : MultiIdx d, hermiteCoeff f ν ^ 2 = ∫ w, f w ^ 2 ∂stdGauss d) ∧
    Tendsto (fun K : ℕ =>
      ∫ w, (f w - ∑ ν ∈ idxBox d K, hermiteCoeff f ν * hermiteBasis ν w) ^ 2 ∂stdGauss d)
      atTop (nhds 0) := by
  -- Helper: `L^2` expansion of `f - ∑_{ν ∈ F} c_ν H_ν` for ANY finite set `F`.
  have hpyth : ∀ F : Finset (MultiIdx d),
      ∫ w, (f w - ∑ ν ∈ F, hermiteCoeff f ν * hermiteBasis ν w) ^ 2 ∂stdGauss d =
        (∫ w, f w ^ 2 ∂stdGauss d) - ∑ ν ∈ F, hermiteCoeff f ν ^ 2 := by
    intro F
    have hmul_int : ∀ ν, Integrable (fun w => f w * hermiteBasis ν w) (stdGauss d) := fun ν =>
      integrable_mul_of_sq hf_meas (measurable_hermiteBasis ν) hf_sq (integrable_hermiteBasis_sq ν)
    have hHH_int : ∀ μ ν, Integrable (fun w => hermiteBasis μ w * hermiteBasis ν w) (stdGauss d) := fun μ ν =>
      integrable_mul_of_sq (measurable_hermiteBasis μ) (measurable_hermiteBasis ν)
        (integrable_hermiteBasis_sq μ) (integrable_hermiteBasis_sq ν)
    have hS_sq : (fun w : EuclideanSpace ℝ (Fin d) =>
        (f w - ∑ ν ∈ F, hermiteCoeff f ν * hermiteBasis ν w) ^ 2) =
        fun w => f w ^ 2 - 2 * ∑ ν ∈ F, hermiteCoeff f ν * (f w * hermiteBasis ν w) +
          ∑ μ ∈ F, ∑ ν ∈ F, (hermiteCoeff f μ * hermiteCoeff f ν) * (hermiteBasis μ w * hermiteBasis ν w) := by
      funext w
      have h1 : (∑ ν ∈ F, hermiteCoeff f ν * hermiteBasis ν w) ^ 2 =
          ∑ μ ∈ F, ∑ ν ∈ F, (hermiteCoeff f μ * hermiteCoeff f ν) * (hermiteBasis μ w * hermiteBasis ν w) := by
        rw [sq, Finset.sum_mul]
        refine Finset.sum_congr rfl fun μ _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun ν _ => by ring
      have h2 : f w * ∑ ν ∈ F, hermiteCoeff f ν * hermiteBasis ν w =
          ∑ ν ∈ F, hermiteCoeff f ν * (f w * hermiteBasis ν w) := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun ν _ => by ring
      linarith [show (f w - ∑ ν ∈ F, hermiteCoeff f ν * hermiteBasis ν w) ^ 2 =
        f w ^ 2 - 2 * (f w * ∑ ν ∈ F, hermiteCoeff f ν * hermiteBasis ν w) +
          (∑ ν ∈ F, hermiteCoeff f ν * hermiteBasis ν w) ^ 2 by ring]
    have hint2 : Integrable (fun w => 2 * ∑ ν ∈ F, hermiteCoeff f ν * (f w * hermiteBasis ν w)) (stdGauss d) :=
      (integrable_finsetSum F fun ν _ => (hmul_int ν).const_mul _).const_mul 2
    have hint3 : Integrable (fun w => ∑ μ ∈ F, ∑ ν ∈ F,
        (hermiteCoeff f μ * hermiteCoeff f ν) * (hermiteBasis μ w * hermiteBasis ν w)) (stdGauss d) :=
      integrable_finsetSum F fun μ _ => integrable_finsetSum F fun ν _ => (hHH_int μ ν).const_mul _
    have hint12 : Integrable (fun w => f w ^ 2 - 2 * ∑ ν ∈ F, hermiteCoeff f ν * (f w * hermiteBasis ν w)) (stdGauss d) :=
      hf_sq.sub hint2
    rw [hS_sq, integral_add hint12 hint3, integral_sub hf_sq hint2, integral_const_mul,
      integral_finsetSum F (fun ν _ => (hmul_int ν).const_mul _),
      integral_finsetSum F (fun μ _ => integrable_finsetSum F fun ν _ => (hHH_int μ ν).const_mul _)]
    have hmid : ∑ ν ∈ F, ∫ w, hermiteCoeff f ν * (f w * hermiteBasis ν w) ∂stdGauss d =
        ∑ ν ∈ F, hermiteCoeff f ν ^ 2 := by
      refine Finset.sum_congr rfl fun ν _ => ?_
      rw [integral_const_mul]; dsimp [hermiteCoeff]; ring
    have hlast : ∑ μ ∈ F, ∫ w, (∑ ν ∈ F, (hermiteCoeff f μ * hermiteCoeff f ν) *
        (hermiteBasis μ w * hermiteBasis ν w)) ∂stdGauss d = ∑ μ ∈ F, hermiteCoeff f μ ^ 2 := by
      refine Finset.sum_congr rfl fun μ hμ => ?_
      rw [integral_finsetSum F fun ν _ => (hHH_int μ ν).const_mul _]
      have hterm : ∀ ν ∈ F, ∫ w, (hermiteCoeff f μ * hermiteCoeff f ν) *
          (hermiteBasis μ w * hermiteBasis ν w) ∂stdGauss d =
          if μ = ν then hermiteCoeff f μ ^ 2 else 0 := fun ν _ => by
        rw [integral_const_mul, integral_hermiteBasis_mul]
        split_ifs with h
        · rw [h]; ring
        · ring
      rw [Finset.sum_congr rfl hterm]
      simp [hμ]
    rw [hmid, hlast]; ring
  -- Bessel's inequality: for all finite `F`, `∑_{ν ∈ F} c_ν^2 ≤ ∫ f^2`.
  have hbessel : ∀ F : Finset (MultiIdx d), ∑ ν ∈ F, hermiteCoeff f ν ^ 2 ≤ ∫ w, f w ^ 2 ∂stdGauss d := by
    intro F
    have hnn : 0 ≤ ∫ w, (f w - ∑ ν ∈ F, hermiteCoeff f ν * hermiteBasis ν w) ^ 2 ∂stdGauss d :=
      integral_nonneg_of_ae (Filter.Eventually.of_forall fun w => by
        dsimp only [Pi.zero_apply]; exact sq_nonneg _)
    linarith [hpyth F]
  have hsumm : Summable (fun ν : MultiIdx d => hermiteCoeff f ν ^ 2) :=
    summable_of_sum_le (fun _ => sq_nonneg _) hbessel
  -- Construct the `L^2` limit `f_lim` of `S_K f` in the complete space `Lp ℝ 2 (stdGauss d)`!
  let S : ℕ → EuclideanSpace ℝ (Fin d) → ℝ := fun K w =>
    ∑ ν ∈ idxBox d K, hermiteCoeff f ν * hermiteBasis ν w
  have hS_memLp : ∀ K, MemLp (S K) 2 (stdGauss d) := fun K => by
    have hmeas : Measurable (S K) := Finset.measurable_sum _ fun ν _ =>
      measurable_const.mul (measurable_hermiteBasis ν)
    have hsq : Integrable (fun w => S K w ^ 2) (stdGauss d) := by
      have hrew : (fun w => S K w ^ 2) = fun w => ∑ μ ∈ idxBox d K, ∑ ν ∈ idxBox d K,
          (hermiteCoeff f μ * hermiteCoeff f ν) * (hermiteBasis μ w * hermiteBasis ν w) := by
        funext w; dsimp [S]; rw [sq, Finset.sum_mul]
        refine Finset.sum_congr rfl fun μ _ => ?_
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun ν _ => by ring
      rw [hrew]
      refine integrable_finsetSum _ fun μ _ => integrable_finsetSum _ fun ν _ =>
        (integrable_mul_of_sq (measurable_hermiteBasis μ) (measurable_hermiteBasis ν)
          (integrable_hermiteBasis_sq μ) (integrable_hermiteBasis_sq ν)).const_mul _
    exact (memLp_two_iff_integrable_sq hmeas.aestronglyMeasurable).mpr hsq
  let S_Lp : ℕ → Lp ℝ 2 (stdGauss d) := fun K => (hS_memLp K).toLp (S K)
  have hdist_sq : ∀ K₁ K₂ : ℕ, K₁ ≤ K₂ →
      ‖S_Lp K₂ - S_Lp K₁‖ ^ 2 = ∑ ν ∈ idxBox d K₂ \ idxBox d K₁, hermiteCoeff f ν ^ 2 := by
    intro K₁ K₂ hle
    have hsub_box : idxBox d K₁ ⊆ idxBox d K₂ := fun ν hν =>
      mem_idxBox_of_le fun i => le_trans (Nat.lt_succ_iff.mp (Finset.mem_range.mp (Fintype.mem_piFinset.mp hν i))) hle
    have hdiff_ae : (S_Lp K₂ - S_Lp K₁ : Lp ℝ 2 (stdGauss d)) =ᵐ[stdGauss d]
        fun w => ∑ ν ∈ idxBox d K₂ \ idxBox d K₁, hermiteCoeff f ν * hermiteBasis ν w := by
      filter_upwards [(hS_memLp K₂).coeFn_toLp, (hS_memLp K₁).coeFn_toLp,
        Lp.coeFn_sub (S_Lp K₂) (S_Lp K₁)] with w h2 h1 hsub
      rw [hsub, Pi.sub_apply, h2, h1]
      dsimp [S]
      rw [← Finset.sum_sdiff hsub_box]; ring
    have hsq_eq : ‖S_Lp K₂ - S_Lp K₁‖ ^ 2 =
        ∫ w, (∑ ν ∈ idxBox d K₂ \ idxBox d K₁, hermiteCoeff f ν * hermiteBasis ν w) ^ 2 ∂stdGauss d := by
      rw [← real_inner_self_eq_norm_sq, MeasureTheory.L2.inner_def]
      refine integral_congr_ae ?_
      filter_upwards [hdiff_ae] with w hw
      rw [hw, real_inner_self_eq_norm_sq, Real.norm_eq_abs, sq_abs]
    rw [hsq_eq]
    have hHH_int : ∀ μ ν, Integrable (fun w => hermiteBasis μ w * hermiteBasis ν w) (stdGauss d) := fun μ ν =>
      integrable_mul_of_sq (measurable_hermiteBasis μ) (measurable_hermiteBasis ν)
        (integrable_hermiteBasis_sq μ) (integrable_hermiteBasis_sq ν)
    have hrew : (fun w => (∑ ν ∈ idxBox d K₂ \ idxBox d K₁, hermiteCoeff f ν * hermiteBasis ν w) ^ 2) =
        fun w => ∑ μ ∈ idxBox d K₂ \ idxBox d K₁, ∑ ν ∈ idxBox d K₂ \ idxBox d K₁,
          (hermiteCoeff f μ * hermiteCoeff f ν) * (hermiteBasis μ w * hermiteBasis ν w) := by
      funext w; rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun μ _ => ?_
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun ν _ => by ring
    rw [hrew, integral_finsetSum _ fun μ _ => integrable_finsetSum _ fun ν _ => (hHH_int μ ν).const_mul _]
    refine Finset.sum_congr rfl fun μ hμ => ?_
    rw [integral_finsetSum _ fun ν _ => (hHH_int μ ν).const_mul _]
    have hterm : ∀ ν ∈ idxBox d K₂ \ idxBox d K₁,
        ∫ w, (hermiteCoeff f μ * hermiteCoeff f ν) * (hermiteBasis μ w * hermiteBasis ν w) ∂stdGauss d =
          if μ = ν then hermiteCoeff f μ ^ 2 else 0 := fun ν _ => by
      rw [integral_const_mul, integral_hermiteBasis_mul]
      split_ifs with h
      · rw [h]; ring
      · ring
    rw [Finset.sum_congr rfl hterm]; simp [hμ]
  -- `S_Lp` is Cauchy because `∑_{ν ∈ idxBox d K} c_ν^2` converges to `∑' ν, c_ν^2`!
  have hsum_box_tend : Tendsto (fun K : ℕ => ∑ ν ∈ idxBox d K, hermiteCoeff f ν ^ 2) atTop
      (nhds (∑' ν : MultiIdx d, hermiteCoeff f ν ^ 2)) := by
    have hexh : ∀ F : Finset (MultiIdx d), ∃ K : ℕ, F ⊆ idxBox d K := by
      intro F
      refine ⟨F.sup (fun ν => Finset.univ.sup ν), fun ν hν => mem_idxBox_of_le fun i => ?_⟩
      exact le_trans (Finset.le_sup (f := ν) (Finset.mem_univ i)) (Finset.le_sup (f := fun ν => Finset.univ.sup ν) hν)
    refine tendsto_order.mpr ⟨fun a ha => ?_, fun b hb => ?_⟩
    · obtain ⟨F, hF⟩ := Filter.eventually_atTop.mp (hsumm.hasSum.eventually (Ioi_mem_nhds ha))
      obtain ⟨K, hK⟩ := hexh F
      filter_upwards [eventually_ge_atTop K] with n hn
      have hsub : F ⊆ idxBox d n := hK.trans fun ν hν =>
        mem_idxBox_of_le fun i => le_trans (Nat.lt_succ_iff.mp (Finset.mem_range.mp (Fintype.mem_piFinset.mp hν i))) hn
      exact lt_of_lt_of_le (hF F Subset.rfl) (Finset.sum_le_sum_of_subset_of_nonneg hsub fun _ _ _ => sq_nonneg _)
    · filter_upwards with n
      exact lt_of_le_of_lt (hsumm.sum_le_tsum (idxBox d n) fun _ _ => sq_nonneg _) hb
  have hcauchy : CauchySeq S_Lp := by
    rw [Metric.cauchySeq_iff]
    intro ε hε
    have hcs := hsum_box_tend.cauchySeq
    rw [Metric.cauchySeq_iff] at hcs
    obtain ⟨N, hN⟩ := hcs (ε ^ 2) (by positivity)
    refine ⟨N, fun m hm n hn => ?_⟩
    rw [dist_eq_norm]
    have haux : ∀ a b : ℕ, N ≤ a → a ≤ b → ‖S_Lp b - S_Lp a‖ < ε := by
      intro a b ha hab
      have h1 := hdist_sq a b hab
      have hsub : idxBox d a ⊆ idxBox d b := fun ν hν =>
        mem_idxBox_of_le fun i => le_trans (Nat.lt_succ_iff.mp (Finset.mem_range.mp (Fintype.mem_piFinset.mp hν i))) hab
      have hdiff : ∑ ν ∈ idxBox d b \ idxBox d a, hermiteCoeff f ν ^ 2 =
          (∑ ν ∈ idxBox d b, hermiteCoeff f ν ^ 2) - ∑ ν ∈ idxBox d a, hermiteCoeff f ν ^ 2 := by
        linarith [Finset.sum_sdiff (f := fun ν => hermiteCoeff f ν ^ 2) hsub]
      have hlt := hN b (le_trans ha hab) a ha
      rw [Real.dist_eq] at hlt
      have hsq_lt : ‖S_Lp b - S_Lp a‖ ^ 2 < ε ^ 2 := by
        rw [h1, hdiff]
        exact lt_of_le_of_lt (le_abs_self _) hlt
      nlinarith [norm_nonneg (S_Lp b - S_Lp a), hε]
    rcases le_total m n with hmn | hnm
    · rw [norm_sub_rev]; exact haux m n hm hmn
    · exact haux n m hn hnm
  obtain ⟨g_Lp, hg_lim⟩ := cauchySeq_tendsto_of_complete hcauchy
  let f_Lp : Lp ℝ 2 (stdGauss d) := ((memLp_two_iff_integrable_sq hf_meas.aestronglyMeasurable).mpr hf_sq).toLp f
  -- Show `u := (f_Lp - g_Lp)` is orthogonal to every `hermiteBasis ν`, hence `f_Lp = g_Lp`!
  let u_Lp : Lp ℝ 2 (stdGauss d) := f_Lp - g_Lp
  let u : EuclideanSpace ℝ (Fin d) → ℝ := (Lp.aestronglyMeasurable u_Lp).mk u_Lp
  have hu_meas : Measurable u := (Lp.aestronglyMeasurable u_Lp).stronglyMeasurable_mk.measurable
  have hu_ae : (u_Lp : EuclideanSpace ℝ (Fin d) → ℝ) =ᵐ[stdGauss d] u :=
    (Lp.aestronglyMeasurable u_Lp).ae_eq_mk
  have hu_sq : Integrable (fun w => u w ^ 2) (stdGauss d) := by
    have h := (Lp.memLp u_Lp).integrable_sq
    refine h.congr ?_
    filter_upwards [hu_ae] with w hw
    rw [hw]
  have hu_orth : ∀ ν : MultiIdx d, ∫ w, u w * hermiteBasis ν w ∂stdGauss d = 0 := by
    intro ν
    let H_Lp : Lp ℝ 2 (stdGauss d) :=
      ((memLp_two_iff_integrable_sq (measurable_hermiteBasis ν).aestronglyMeasurable).mpr
        (integrable_hermiteBasis_sq ν)).toLp (hermiteBasis ν)
    have hinner_u : ∫ w, u w * hermiteBasis ν w ∂stdGauss d = inner ℝ u_Lp H_Lp := by
      rw [MeasureTheory.L2.inner_def]
      refine integral_congr_ae ?_
      filter_upwards [hu_ae, ((memLp_two_iff_integrable_sq (measurable_hermiteBasis ν).aestronglyMeasurable).mpr
        (integrable_hermiteBasis_sq ν)).coeFn_toLp] with w hw hH
      change u w * hermiteBasis ν w = inner ℝ (u_Lp w) (H_Lp w)
      rw [hw, hH, RCLike.inner_apply, conj_trivial, mul_comm]
    rw [hinner_u]
    have hinner_f : inner ℝ f_Lp H_Lp = hermiteCoeff f ν := by
      rw [MeasureTheory.L2.inner_def]
      dsimp [hermiteCoeff]
      refine integral_congr_ae ?_
      filter_upwards [((memLp_two_iff_integrable_sq hf_meas.aestronglyMeasurable).mpr hf_sq).coeFn_toLp,
        ((memLp_two_iff_integrable_sq (measurable_hermiteBasis ν).aestronglyMeasurable).mpr
          (integrable_hermiteBasis_sq ν)).coeFn_toLp] with w hf' hH
      change inner ℝ (f_Lp w) (H_Lp w) = f w * hermiteBasis ν w
      rw [hf', hH, RCLike.inner_apply, conj_trivial, mul_comm]
    have hinner_S : ∀ K : ℕ, (∀ i, ν i ≤ K) → inner ℝ (S_Lp K) H_Lp = hermiteCoeff f ν := by
      intro K hK
      rw [MeasureTheory.L2.inner_def]
      have hae : (fun w => inner ℝ (S_Lp K w) (H_Lp w)) =ᵐ[stdGauss d]
          fun w => ∑ μ ∈ idxBox d K, hermiteCoeff f μ * (hermiteBasis μ w * hermiteBasis ν w) := by
        filter_upwards [(hS_memLp K).coeFn_toLp,
          ((memLp_two_iff_integrable_sq (measurable_hermiteBasis ν).aestronglyMeasurable).mpr
            (integrable_hermiteBasis_sq ν)).coeFn_toLp] with w hS hH
        rw [hS, hH, RCLike.inner_apply, conj_trivial]
        dsimp [S]; rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun μ _ => by ring
      rw [integral_congr_ae hae]
      have hHH_int : ∀ μ, Integrable (fun w => hermiteCoeff f μ * (hermiteBasis μ w * hermiteBasis ν w)) (stdGauss d) :=
        fun μ => (integrable_mul_of_sq (measurable_hermiteBasis μ) (measurable_hermiteBasis ν)
          (integrable_hermiteBasis_sq μ) (integrable_hermiteBasis_sq ν)).const_mul _
      rw [integral_finsetSum _ fun μ _ => hHH_int μ]
      have hterm : ∀ μ ∈ idxBox d K,
          ∫ w, hermiteCoeff f μ * (hermiteBasis μ w * hermiteBasis ν w) ∂stdGauss d =
            if μ = ν then hermiteCoeff f ν else 0 := fun μ _ => by
        rw [integral_const_mul, integral_hermiteBasis_mul]
        split_ifs with h
        · rw [h, mul_one]
        · rw [mul_zero]
      rw [Finset.sum_congr rfl hterm]
      simp [mem_idxBox_of_le hK]
    have hinner_g : inner ℝ g_Lp H_Lp = hermiteCoeff f ν := by
      have htend := ((innerSL ℝ H_Lp).continuous.tendsto g_Lp).comp hg_lim
      have hreal : Tendsto (fun K => inner ℝ (S_Lp K) H_Lp) atTop (nhds (inner ℝ g_Lp H_Lp)) := by
        rw [real_inner_comm H_Lp g_Lp]
        exact htend.congr fun K => real_inner_comm (S_Lp K) H_Lp
      have hev : ∀ᶠ K in atTop, inner ℝ (S_Lp K) H_Lp = hermiteCoeff f ν := by
        filter_upwards [eventually_ge_atTop (Finset.univ.sup ν)] with K hK
        exact hinner_S K fun i => le_trans (Finset.le_sup (Finset.mem_univ i)) hK
      exact tendsto_nhds_unique hreal (tendsto_const_nhds.congr' (hev.mono fun _ h => h.symm))
    dsimp [u_Lp]
    rw [inner_sub_left, hinner_f, hinner_g, sub_self]
  have hu0 : u =ᵐ[stdGauss d] 0 := hermiteBasis_complete hu_meas hu_sq hu_orth
  have hfg : f_Lp = g_Lp := by
    rw [← sub_eq_zero]
    exact Lp.ext (hu_ae.trans (hu0.trans (Lp.coeFn_zero ℝ 2 (stdGauss d)).symm))
  have htend_zero : Tendsto (fun K : ℕ =>
      ∫ w, (f w - S K w) ^ 2 ∂stdGauss d) atTop (nhds 0) := by
    have hnorm_sq : ∀ K : ℕ, ∫ w, (f w - S K w) ^ 2 ∂stdGauss d = ‖f_Lp - S_Lp K‖ ^ 2 := by
      intro K
      rw [← real_inner_self_eq_norm_sq, MeasureTheory.L2.inner_def]
      refine integral_congr_ae ?_
      filter_upwards [((memLp_two_iff_integrable_sq hf_meas.aestronglyMeasurable).mpr hf_sq).coeFn_toLp,
        (hS_memLp K).coeFn_toLp, Lp.coeFn_sub f_Lp (S_Lp K)] with w hf' hS hsub
      rw [hsub, Pi.sub_apply, hf', hS, real_inner_self_eq_norm_sq, Real.norm_eq_abs, sq_abs]
    simp_rw [hnorm_sq]
    rw [hfg]
    have h1 : Tendsto (fun K => ‖g_Lp - S_Lp K‖) atTop (nhds 0) := by
      simpa [dist_eq_norm] using (tendsto_const_nhds (x := g_Lp)).dist hg_lim
    simpa using h1.pow 2
  have hparseval : ∑' ν : MultiIdx d, hermiteCoeff f ν ^ 2 = ∫ w, f w ^ 2 ∂stdGauss d := by
    have hlim_sub : Tendsto (fun K => (∫ w, f w ^ 2 ∂stdGauss d) - ∑ ν ∈ idxBox d K, hermiteCoeff f ν ^ 2)
        atTop (nhds ((∫ w, f w ^ 2 ∂stdGauss d) - ∑' ν : MultiIdx d, hermiteCoeff f ν ^ 2)) :=
      tendsto_const_nhds.sub hsum_box_tend
    have hpyth' : (fun K => (∫ w, f w ^ 2 ∂stdGauss d) - ∑ ν ∈ idxBox d K, hermiteCoeff f ν ^ 2) =
        fun K => ∫ w, (f w - S K w) ^ 2 ∂stdGauss d := funext fun K => (hpyth (idxBox d K)).symm
    rw [hpyth'] at hlim_sub
    have heq := tendsto_nhds_unique hlim_sub htend_zero
    linarith
  exact ⟨hsumm, hparseval, htend_zero⟩

/-- Multivariate Mehler series expansion for any bounded measurable `f, g : ℝ^d → ℝ`:
`E[f(W) g(corrGauss (r • γ) W Z)] = ∑' k, a_k r^k` where `a_k = ∑_{|ν|=k} c_ν(f) c_ν(g) ∏ γ_i^{ν_i}`
and `∑' k, |a_k| ≤ √(E[f^2]) √(E[g^2])`. -/
theorem hermite_mehler_series {d : ℕ}
    {f g : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf_meas : Measurable f) (hg_meas : Measurable g)
    (hf_sq : Integrable (fun w => f w ^ 2) (stdGauss d))
    (hg_sq : Integrable (fun w => g w ^ 2) (stdGauss d))
    {γ : Fin d → ℝ} (hγ : ∀ i, |γ i| ≤ 1) :
    let a : ℕ → ℝ := fun k => ∑ ν ∈ idxDeg d k,
      hermiteCoeff f ν * hermiteCoeff g ν * (∏ i : Fin d, (γ i) ^ (ν i))
    Summable (fun k => |a k|) ∧
    (∑' k : ℕ, |a k| ≤ Real.sqrt (∫ w, f w ^ 2 ∂stdGauss d) * Real.sqrt (∫ w, g w ^ 2 ∂stdGauss d)) ∧
    ∀ {r : ℝ}, |r| ≤ 1 →
      ∫ w, (∫ z, f w * g (corrGauss (fun i => r * γ i) w z) ∂stdGauss d) ∂stdGauss d =
        ∑' k : ℕ, a k * r ^ k := by
  intro a
  obtain ⟨hf_summ, hf_pars, hf_tend⟩ := hermite_parseval hf_meas hf_sq
  obtain ⟨hg_summ, hg_pars, hg_tend⟩ := hermite_parseval hg_meas hg_sq
  -- Summability of `|c_ν(f) c_ν(g)|` by AM-GM + Cauchy–Schwarz!
  have hprod_summ : Summable (fun ν : MultiIdx d => |hermiteCoeff f ν * hermiteCoeff g ν|) := by
    refine Summable.of_nonneg_of_le (fun _ => abs_nonneg _) (fun ν => ?_) ((hf_summ.add hg_summ).div_const 2)
    rw [abs_mul]
    nlinarith [sq_nonneg (|hermiteCoeff f ν| - |hermiteCoeff g ν|),
      sq_abs (hermiteCoeff f ν), sq_abs (hermiteCoeff g ν)]
  have hcs_tsum : ∑' ν : MultiIdx d, |hermiteCoeff f ν * hermiteCoeff g ν| ≤
      Real.sqrt (∫ w, f w ^ 2 ∂stdGauss d) * Real.sqrt (∫ w, g w ^ 2 ∂stdGauss d) := by
    rw [← hf_pars, ← hg_pars]
    refine hprod_summ.tsum_le_of_sum_le fun F => ?_
    have h1 := Real.sum_mul_le_sqrt_mul_sqrt F (fun ν => |hermiteCoeff f ν|) (fun ν => |hermiteCoeff g ν|)
    simp_rw [← abs_mul, sq_abs] at h1
    refine le_trans h1 (mul_le_mul (Real.sqrt_le_sqrt (hf_summ.sum_le_tsum F fun _ _ => sq_nonneg _))
      (Real.sqrt_le_sqrt (hg_summ.sum_le_tsum F fun _ _ => sq_nonneg _))
      (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
  have hγ_le1 : ∀ ν : MultiIdx d, |∏ i : Fin d, (γ i) ^ (ν i)| ≤ 1 := by
    intro ν
    rw [Finset.abs_prod]
    have haux : ∀ s : Finset (Fin d), ∏ i ∈ s, |(γ i) ^ (ν i)| ≤ 1 := by
      intro s
      classical
      induction s using Finset.induction_on with
      | empty => simp
      | insert i s hi ih =>
          rw [Finset.prod_insert hi, abs_pow]
          have h1 : |γ i| ^ (ν i) ≤ 1 := pow_le_one₀ (abs_nonneg _) (hγ i)
          have h2 : 0 ≤ ∏ j ∈ s, |(γ j) ^ (ν j)| := Finset.prod_nonneg fun _ _ => abs_nonneg _
          nlinarith [pow_nonneg (abs_nonneg (γ i)) (ν i)]
    exact haux Finset.univ
  have ha_le : ∀ k : ℕ, |a k| ≤ ∑ ν ∈ idxDeg d k, |hermiteCoeff f ν * hermiteCoeff g ν| := fun k => by
    calc |a k| ≤ ∑ ν ∈ idxDeg d k, |hermiteCoeff f ν * hermiteCoeff g ν * (∏ i : Fin d, (γ i) ^ (ν i))| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ ν ∈ idxDeg d k, |hermiteCoeff f ν * hermiteCoeff g ν| :=
          Finset.sum_le_sum fun ν _ => by
            rw [abs_mul]
            exact mul_le_of_le_one_right (abs_nonneg _) (hγ_le1 ν)
  have hdeg_disj : ∀ k₁ k₂ : ℕ, k₁ ≠ k₂ → Disjoint (idxDeg d k₁) (idxDeg d k₂) := by
    intro k₁ k₂ hne
    rw [Finset.disjoint_left]
    intro ν h1 h2
    exact hne ((mem_idxDeg_iff.mp h1).symm.trans (mem_idxDeg_iff.mp h2))
  have ha_summ : Summable (fun k : ℕ => |a k|) := by
    refine summable_of_sum_le (c := ∑' ν : MultiIdx d, |hermiteCoeff f ν * hermiteCoeff g ν|)
      (fun _ => abs_nonneg _) fun F => ?_
    calc ∑ k ∈ F, |a k| ≤ ∑ k ∈ F, ∑ ν ∈ idxDeg d k, |hermiteCoeff f ν * hermiteCoeff g ν| :=
          Finset.sum_le_sum fun k _ => ha_le k
      _ = ∑ ν ∈ F.biUnion (idxDeg d), |hermiteCoeff f ν * hermiteCoeff g ν| :=
          (Finset.sum_biUnion fun k₁ _ k₂ _ h => hdeg_disj k₁ k₂ h).symm
      _ ≤ ∑' ν : MultiIdx d, |hermiteCoeff f ν * hermiteCoeff g ν| :=
          hprod_summ.sum_le_tsum _ fun _ _ => abs_nonneg _
  have ha_sum_le : ∑' k : ℕ, |a k| ≤
      Real.sqrt (∫ w, f w ^ 2 ∂stdGauss d) * Real.sqrt (∫ w, g w ^ 2 ∂stdGauss d) := by
    refine le_trans ?_ hcs_tsum
    refine ha_summ.tsum_le_of_sum_le fun F => ?_
    calc ∑ k ∈ F, |a k| ≤ ∑ ν ∈ F.biUnion (idxDeg d), |hermiteCoeff f ν * hermiteCoeff g ν| := by
          rw [Finset.sum_biUnion fun k₁ _ k₂ _ h => hdeg_disj k₁ k₂ h]
          exact Finset.sum_le_sum fun k _ => ha_le k
      _ ≤ ∑' ν : MultiIdx d, |hermiteCoeff f ν * hermiteCoeff g ν| :=
          hprod_summ.sum_le_tsum _ fun _ _ => abs_nonneg _
  refine ⟨ha_summ, ha_sum_le, fun {r} hr => ?_⟩
  have hrγ : ∀ i : Fin d, |r * γ i| ≤ 1 := fun i => by
    rw [abs_mul]; nlinarith [abs_nonneg r, abs_nonneg (γ i), hγ i]
  -- Approximate `f, g` by `S_K f, S_K g` in `L^2` and pass to the limit!
  let Sf : ℕ → EuclideanSpace ℝ (Fin d) → ℝ := fun K w =>
    ∑ ν ∈ idxBox d K, hermiteCoeff f ν * hermiteBasis ν w
  let Sg : ℕ → EuclideanSpace ℝ (Fin d) → ℝ := fun K w =>
    ∑ ν ∈ idxBox d K, hermiteCoeff g ν * hermiteBasis ν w
  -- For each `K`, compute `E[Sf K W * Sg K (corrGauss (r • γ) W Z)]` by finite Mehler!
  have hfinite : ∀ K : ℕ,
      ∫ w, (∫ z, Sf K w * Sg K (corrGauss (fun i => r * γ i) w z) ∂stdGauss d) ∂stdGauss d =
        ∑ ν ∈ idxBox d K, hermiteCoeff f ν * hermiteCoeff g ν * (∏ i : Fin d, (γ i) ^ (ν i)) *
          r ^ (multiDegree ν) := by
    intro K
    have hterm_int : ∀ μ ν : MultiIdx d, Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        (hermiteCoeff f μ * hermiteCoeff g ν) * (hermiteBasis μ p.1 * hermiteBasis ν (corrGauss (fun i => r * γ i) p.1 p.2)))
        ((stdGauss d).prod (stdGauss d)) := fun μ ν => by
      have h1 := (integrable_hermiteBasis_sq μ).comp_fst (stdGauss d)
      have h2 : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          hermiteBasis ν (corrGauss (fun i => r * γ i) p.1 p.2) ^ 2) ((stdGauss d).prod (stdGauss d)) := by
        have h := integrable_hermiteBasis_sq ν
        rw [← corrGauss_map_stdGauss hrγ] at h
        exact h.comp_measurable (measurable_corrGauss _)
      exact (integrable_mul_of_sq ((measurable_hermiteBasis μ).comp measurable_fst)
        ((measurable_hermiteBasis ν).comp (measurable_corrGauss _)) h1 h2).const_mul _
    have hprod_int : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        Sf K p.1 * Sg K (corrGauss (fun i => r * γ i) p.1 p.2)) ((stdGauss d).prod (stdGauss d)) := by
      have hrew : (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          Sf K p.1 * Sg K (corrGauss (fun i => r * γ i) p.1 p.2)) =
          fun p => ∑ μ ∈ idxBox d K, ∑ ν ∈ idxBox d K,
            (hermiteCoeff f μ * hermiteCoeff g ν) *
              (hermiteBasis μ p.1 * hermiteBasis ν (corrGauss (fun i => r * γ i) p.1 p.2)) := by
        funext p; dsimp [Sf, Sg]; rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun μ _ => ?_
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun ν _ => by ring
      rw [hrew]
      exact integrable_finsetSum _ fun μ _ => integrable_finsetSum _ fun ν _ => hterm_int μ ν
    rw [← MeasureTheory.integral_prod _ hprod_int]
    have hrew : (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        Sf K p.1 * Sg K (corrGauss (fun i => r * γ i) p.1 p.2)) =
        fun p => ∑ μ ∈ idxBox d K, ∑ ν ∈ idxBox d K,
          (hermiteCoeff f μ * hermiteCoeff g ν) *
            (hermiteBasis μ p.1 * hermiteBasis ν (corrGauss (fun i => r * γ i) p.1 p.2)) := by
      funext p; dsimp [Sf, Sg]; rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun μ _ => ?_
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun ν _ => by ring
    rw [hrew, integral_finsetSum _ fun μ _ => integrable_finsetSum _ fun ν _ => hterm_int μ ν]
    refine Finset.sum_congr rfl fun μ hμ => ?_
    rw [integral_finsetSum _ fun ν _ => hterm_int μ ν]
    have hinner : ∀ ν ∈ idxBox d K,
        ∫ p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
          (hermiteCoeff f μ * hermiteCoeff g ν) *
            (hermiteBasis μ p.1 * hermiteBasis ν (corrGauss (fun i => r * γ i) p.1 p.2))
          ∂((stdGauss d).prod (stdGauss d)) =
          if μ = ν then hermiteCoeff f μ * hermiteCoeff g μ * (∏ i : Fin d, (γ i) ^ (μ i)) * r ^ (multiDegree μ)
          else 0 := fun ν _ => by
      rw [integral_const_mul, MeasureTheory.integral_prod _ (by
        have h1 := (integrable_hermiteBasis_sq μ).comp_fst (stdGauss d)
        have h2 : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
            hermiteBasis ν (corrGauss (fun i => r * γ i) p.1 p.2) ^ 2) ((stdGauss d).prod (stdGauss d)) := by
          have h := integrable_hermiteBasis_sq ν
          rw [← corrGauss_map_stdGauss hrγ] at h
          exact h.comp_measurable (measurable_corrGauss _)
        exact integrable_mul_of_sq ((measurable_hermiteBasis μ).comp measurable_fst)
          ((measurable_hermiteBasis ν).comp (measurable_corrGauss _)) h1 h2),
        integral_hermiteBasis_mehler μ ν hrγ]
      split_ifs with h
      · rw [h]
        have hprod : ∏ i : Fin d, (r * γ i) ^ (ν i) = (∏ i : Fin d, (γ i) ^ (ν i)) * r ^ (multiDegree ν) := by
          simp_rw [mul_pow]
          rw [Finset.prod_mul_distrib, mul_comm, Finset.prod_pow_eq_pow_sum]; rfl
        rw [hprod]; ring
      · ring
    rw [Finset.sum_congr rfl hinner]; simp [hμ]
  -- Left side limit: `E[Sf K W * Sg K V] → E[f W * g V]` by Cauchy–Schwarz!
  have hLHS_tend : Tendsto (fun K : ℕ =>
      ∫ w, (∫ z, Sf K w * Sg K (corrGauss (fun i => r * γ i) w z) ∂stdGauss d) ∂stdGauss d)
      atTop (nhds (∫ w, (∫ z, f w * g (corrGauss (fun i => r * γ i) w z) ∂stdGauss d) ∂stdGauss d)) := by
    let μ2 := (stdGauss d).prod (stdGauss d)
    have hfg_int : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        f p.1 * g (corrGauss (fun i => r * γ i) p.1 p.2)) μ2 := by
      have h1 := hf_sq.comp_fst (stdGauss d)
      have h2 : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          g (corrGauss (fun i => r * γ i) p.1 p.2) ^ 2) μ2 := by
        have h := hg_sq; rw [← corrGauss_map_stdGauss hrγ] at h
        exact h.comp_measurable (measurable_corrGauss _)
      exact integrable_mul_of_sq (hf_meas.comp measurable_fst)
        (hg_meas.comp (measurable_corrGauss _)) h1 h2
    have hCS_pair : ∀ (u₁ u₂ : EuclideanSpace ℝ (Fin d) → ℝ),
        Measurable u₁ → Measurable u₂ →
        Integrable (fun w => u₁ w ^ 2) (stdGauss d) →
        Integrable (fun w => u₂ w ^ 2) (stdGauss d) →
        |∫ p, u₁ p.1 * u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2| ≤
          Real.sqrt (∫ w, u₁ w ^ 2 ∂stdGauss d) * Real.sqrt (∫ w, u₂ w ^ 2 ∂stdGauss d) := by
      intro u₁ u₂ hu₁ hu₂ hu₁_sq hu₂_sq
      have h1 : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => u₁ p.1 ^ 2) μ2 :=
        hu₁_sq.comp_fst (stdGauss d)
      have h2 : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ^ 2) μ2 := by
        have h := hu₂_sq; rw [← corrGauss_map_stdGauss hrγ] at h
        exact h.comp_measurable (measurable_corrGauss _)
      have h12 : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          |u₁ p.1 * u₂ (corrGauss (fun i => r * γ i) p.1 p.2)|) μ2 :=
        (integrable_mul_of_sq (hu₁.comp measurable_fst) (hu₂.comp (measurable_corrGauss _)) h1 h2).abs
      have hA : ∫ p, u₁ p.1 ^ 2 ∂μ2 = ∫ w, u₁ w ^ 2 ∂stdGauss d := by
        have hmp := MeasureTheory.measurePreserving_fst (μ := stdGauss d) (ν := stdGauss d)
        have h := MeasureTheory.integral_map (μ := μ2) hmp.measurable.aemeasurable
          (hu₁.pow_const 2).aestronglyMeasurable
        rw [hmp.map_eq] at h; exact h.symm
      have hB : ∫ p, u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ^ 2 ∂μ2 = ∫ w, u₂ w ^ 2 ∂stdGauss d := by
        have h := MeasureTheory.integral_map (μ := μ2)
          (φ := fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
            corrGauss (fun i => r * γ i) p.1 p.2)
          (measurable_corrGauss (fun i => r * γ i)).aemeasurable
          (hu₂.pow_const 2).aestronglyMeasurable
        rw [corrGauss_map_stdGauss hrγ] at h; exact h.symm
      -- AM-GM with scaling `t > 0` gives Cauchy–Schwarz!
      have hAnn : 0 ≤ ∫ w, u₁ w ^ 2 ∂stdGauss d :=
        integral_nonneg_of_ae (Filter.Eventually.of_forall fun _ => by dsimp only [Pi.zero_apply]; exact sq_nonneg _)
      have hBnn : 0 ≤ ∫ w, u₂ w ^ 2 ∂stdGauss d :=
        integral_nonneg_of_ae (Filter.Eventually.of_forall fun _ => by dsimp only [Pi.zero_apply]; exact sq_nonneg _)
      have hquad : ∀ t : ℝ, 0 < t →
          |∫ p, u₁ p.1 * u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2| ≤
            (t / 2) * (∫ w, u₁ w ^ 2 ∂stdGauss d) + (1 / (2 * t)) * (∫ w, u₂ w ^ 2 ∂stdGauss d) := by
        intro t ht
        calc |∫ p, u₁ p.1 * u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2|
            ≤ ∫ p, |u₁ p.1 * u₂ (corrGauss (fun i => r * γ i) p.1 p.2)| ∂μ2 := abs_integral_le_integral_abs
          _ ≤ ∫ p, ((t / 2) * u₁ p.1 ^ 2 + (1 / (2 * t)) * u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ^ 2) ∂μ2 := by
              refine integral_mono h12 ((h1.const_mul _).add (h2.const_mul _)) fun p => ?_
              rw [abs_mul]
              have hsq := sq_nonneg (Real.sqrt t * |u₁ p.1| - (Real.sqrt t)⁻¹ * |u₂ (corrGauss (fun i => r * γ i) p.1 p.2)|)
              have hrt : Real.sqrt t ^ 2 = t := Real.sq_sqrt ht.le
              have hrt_ne : Real.sqrt t ≠ 0 := (Real.sqrt_pos.mpr ht).ne'
              have h1' : (Real.sqrt t * |u₁ p.1| - (Real.sqrt t)⁻¹ * |u₂ (corrGauss (fun i => r * γ i) p.1 p.2)|) ^ 2 =
                  t * u₁ p.1 ^ 2 - 2 * (|u₁ p.1| * |u₂ (corrGauss (fun i => r * γ i) p.1 p.2)|) +
                    t⁻¹ * u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ^ 2 := by
                have hinv : (Real.sqrt t)⁻¹ ^ 2 = t⁻¹ := by rw [inv_pow, hrt]
                have hcancel : Real.sqrt t * (Real.sqrt t)⁻¹ = 1 := mul_inv_cancel₀ hrt_ne
                rw [sub_sq, mul_pow, mul_pow, hrt, hinv, sq_abs, sq_abs]
                linear_combination -2 * |u₁ p.1| * |u₂ (corrGauss (fun i => r * γ i) p.1 p.2)| * hcancel
              have hdiv : 1 / (2 * t) = t⁻¹ / 2 := by field_simp [ht.ne']
              rw [hdiv]; linarith
          _ = (t / 2) * (∫ w, u₁ w ^ 2 ∂stdGauss d) + (1 / (2 * t)) * (∫ w, u₂ w ^ 2 ∂stdGauss d) := by
              rw [integral_add (h1.const_mul _) (h2.const_mul _), integral_const_mul, integral_const_mul, hA, hB]
      by_cases hA0 : ∫ w, u₁ w ^ 2 ∂stdGauss d = 0
      · rw [hA0, Real.sqrt_zero, zero_mul]
        by_contra hpos; push Not at hpos
        have h := hquad ((∫ w, u₂ w ^ 2 ∂stdGauss d + 1) / |∫ p, u₁ p.1 * u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2|)
          (div_pos (by linarith) hpos)
        rw [hA0, mul_zero, zero_add] at h
        have hlt : 1 / (2 * ((∫ w, u₂ w ^ 2 ∂stdGauss d + 1) / |∫ p, u₁ p.1 * u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2|)) *
            ∫ w, u₂ w ^ 2 ∂stdGauss d < |∫ p, u₁ p.1 * u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2| := by
          have hrew : 1 / (2 * ((∫ w, u₂ w ^ 2 ∂stdGauss d + 1) / |∫ p, u₁ p.1 * u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2|)) *
              ∫ w, u₂ w ^ 2 ∂stdGauss d =
              |∫ p, u₁ p.1 * u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2| *
                ((∫ w, u₂ w ^ 2 ∂stdGauss d) / (2 * (∫ w, u₂ w ^ 2 ∂stdGauss d + 1))) := by
            field_simp [hpos.ne', (show ∫ w, u₂ w ^ 2 ∂stdGauss d + 1 ≠ 0 by linarith)]
          rw [hrew]
          have hfrac : (∫ w, u₂ w ^ 2 ∂stdGauss d) / (2 * (∫ w, u₂ w ^ 2 ∂stdGauss d + 1)) < 1 := by
            rw [div_lt_one (by linarith)]; linarith
          nlinarith
        linarith
      · by_cases hB0 : ∫ w, u₂ w ^ 2 ∂stdGauss d = 0
        · rw [hB0, Real.sqrt_zero, mul_zero]
          by_contra hpos; push Not at hpos
          have h := hquad (|∫ p, u₁ p.1 * u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2| /
              (∫ w, u₁ w ^ 2 ∂stdGauss d + 1)) (div_pos hpos (by linarith))
          rw [hB0, mul_zero, add_zero] at h
          have hlt : |∫ p, u₁ p.1 * u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2| /
              (∫ w, u₁ w ^ 2 ∂stdGauss d + 1) / 2 * ∫ w, u₁ w ^ 2 ∂stdGauss d <
              |∫ p, u₁ p.1 * u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2| := by
            have hrew : |∫ p, u₁ p.1 * u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2| /
                (∫ w, u₁ w ^ 2 ∂stdGauss d + 1) / 2 * ∫ w, u₁ w ^ 2 ∂stdGauss d =
                |∫ p, u₁ p.1 * u₂ (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2| *
                  ((∫ w, u₁ w ^ 2 ∂stdGauss d) / (2 * (∫ w, u₁ w ^ 2 ∂stdGauss d + 1))) := by
              field_simp [(show ∫ w, u₁ w ^ 2 ∂stdGauss d + 1 ≠ 0 by linarith)]
            rw [hrew]
            have hfrac : (∫ w, u₁ w ^ 2 ∂stdGauss d) / (2 * (∫ w, u₁ w ^ 2 ∂stdGauss d + 1)) < 1 := by
              rw [div_lt_one (by linarith)]; linarith
            nlinarith
          linarith
        · have hApos : 0 < ∫ w, u₁ w ^ 2 ∂stdGauss d := lt_of_le_of_ne hAnn (Ne.symm hA0)
          have hBpos : 0 < ∫ w, u₂ w ^ 2 ∂stdGauss d := lt_of_le_of_ne hBnn (Ne.symm hB0)
          let t := Real.sqrt (∫ w, u₂ w ^ 2 ∂stdGauss d) / Real.sqrt (∫ w, u₁ w ^ 2 ∂stdGauss d)
          have ht : 0 < t := div_pos (Real.sqrt_pos.mpr hBpos) (Real.sqrt_pos.mpr hApos)
          have h := hquad t ht
          have hrhs : t / 2 * (∫ w, u₁ w ^ 2 ∂stdGauss d) + 1 / (2 * t) * (∫ w, u₂ w ^ 2 ∂stdGauss d) =
              Real.sqrt (∫ w, u₁ w ^ 2 ∂stdGauss d) * Real.sqrt (∫ w, u₂ w ^ 2 ∂stdGauss d) := by
            dsimp [t]
            have h1 : Real.sqrt (∫ w, u₁ w ^ 2 ∂stdGauss d) ≠ 0 := (Real.sqrt_pos.mpr hApos).ne'
            have h2 : Real.sqrt (∫ w, u₂ w ^ 2 ∂stdGauss d) ≠ 0 := (Real.sqrt_pos.mpr hBpos).ne'
            have hsq1 : Real.sqrt (∫ w, u₁ w ^ 2 ∂stdGauss d) ^ 2 = ∫ w, u₁ w ^ 2 ∂stdGauss d := Real.sq_sqrt hAnn
            have hsq2 : Real.sqrt (∫ w, u₂ w ^ 2 ∂stdGauss d) ^ 2 = ∫ w, u₂ w ^ 2 ∂stdGauss d := Real.sq_sqrt hBnn
            field_simp [h1, h2]
            nlinarith
          linarith
    -- Now bound `|E[Sf K W * Sg K V] - E[f W * g V]| ≤ ‖Sf K - f‖₂ ‖g‖₂ + ‖Sf K‖₂ ‖Sg K - g‖₂ → 0`!
    rw [Metric.tendsto_atTop]
    intro ε hε
    have hCf := Real.sqrt_nonneg (∫ w, f w ^ 2 ∂stdGauss d)
    have hCg := Real.sqrt_nonneg (∫ w, g w ^ 2 ∂stdGauss d)
    have hlim_bound : Tendsto (fun K : ℕ =>
        Real.sqrt (∫ w, (f w - Sf K w) ^ 2 ∂stdGauss d) * Real.sqrt (∫ w, g w ^ 2 ∂stdGauss d) +
        Real.sqrt (∫ w, f w ^ 2 ∂stdGauss d) * Real.sqrt (∫ w, (g w - Sg K w) ^ 2 ∂stdGauss d))
        atTop (nhds 0) := by
      have h1 : Tendsto (fun K => Real.sqrt (∫ w, (f w - Sf K w) ^ 2 ∂stdGauss d)) atTop (nhds 0) := by
        simpa [Function.comp_def, Real.sqrt_zero] using (Real.continuous_sqrt.tendsto 0).comp hf_tend
      have h2 : Tendsto (fun K => Real.sqrt (∫ w, (g w - Sg K w) ^ 2 ∂stdGauss d)) atTop (nhds 0) := by
        simpa [Function.comp_def, Real.sqrt_zero] using (Real.continuous_sqrt.tendsto 0).comp hg_tend
      simpa using (h1.mul_const _).add (h2.const_mul _)
    obtain ⟨N, hN⟩ := (Metric.tendsto_atTop.mp hlim_bound) ε hε
    refine ⟨N, fun K hK => ?_⟩
    rw [Real.dist_eq]
    have hSf_meas : Measurable (Sf K) := Finset.measurable_sum _ fun _ _ => measurable_const.mul (measurable_hermiteBasis _)
    have hSg_meas : Measurable (Sg K) := Finset.measurable_sum _ fun _ _ => measurable_const.mul (measurable_hermiteBasis _)
    have hSf_sq : Integrable (fun w => Sf K w ^ 2) (stdGauss d) := by
      have hrew : (fun w => Sf K w ^ 2) = fun w => ∑ μ ∈ idxBox d K, ∑ ν ∈ idxBox d K,
          (hermiteCoeff f μ * hermiteCoeff f ν) * (hermiteBasis μ w * hermiteBasis ν w) := by
        funext w; dsimp [Sf]; rw [sq, Finset.sum_mul]
        refine Finset.sum_congr rfl fun μ _ => ?_
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun ν _ => by ring
      rw [hrew]
      exact integrable_finsetSum _ fun μ _ => integrable_finsetSum _ fun ν _ =>
        (integrable_mul_of_sq (measurable_hermiteBasis μ) (measurable_hermiteBasis ν)
          (integrable_hermiteBasis_sq μ) (integrable_hermiteBasis_sq ν)).const_mul _
    have hSg_sq : Integrable (fun w => Sg K w ^ 2) (stdGauss d) := by
      have hrew : (fun w => Sg K w ^ 2) = fun w => ∑ μ ∈ idxBox d K, ∑ ν ∈ idxBox d K,
          (hermiteCoeff g μ * hermiteCoeff g ν) * (hermiteBasis μ w * hermiteBasis ν w) := by
        funext w; dsimp [Sg]; rw [sq, Finset.sum_mul]
        refine Finset.sum_congr rfl fun μ _ => ?_
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun ν _ => by ring
      rw [hrew]
      exact integrable_finsetSum _ fun μ _ => integrable_finsetSum _ fun ν _ =>
        (integrable_mul_of_sq (measurable_hermiteBasis μ) (measurable_hermiteBasis ν)
          (integrable_hermiteBasis_sq μ) (integrable_hermiteBasis_sq ν)).const_mul _
    have hSf_int_le : ∫ w, Sf K w ^ 2 ∂stdGauss d ≤ ∫ w, f w ^ 2 ∂stdGauss d := by
      have hHH : ∀ μ ν, Integrable (fun w => hermiteBasis μ w * hermiteBasis ν w) (stdGauss d) := fun μ ν =>
        integrable_mul_of_sq (measurable_hermiteBasis μ) (measurable_hermiteBasis ν)
          (integrable_hermiteBasis_sq μ) (integrable_hermiteBasis_sq ν)
      have hval : ∫ w, Sf K w ^ 2 ∂stdGauss d = ∑ ν ∈ idxBox d K, hermiteCoeff f ν ^ 2 := by
        have hrew : (fun w => Sf K w ^ 2) = fun w => ∑ μ ∈ idxBox d K, ∑ ν ∈ idxBox d K,
            (hermiteCoeff f μ * hermiteCoeff f ν) * (hermiteBasis μ w * hermiteBasis ν w) := by
          funext w; dsimp [Sf]; rw [sq, Finset.sum_mul]
          refine Finset.sum_congr rfl fun μ _ => ?_
          rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun ν _ => by ring
        rw [hrew, integral_finsetSum _ fun μ _ => integrable_finsetSum _ fun ν _ => (hHH μ ν).const_mul _]
        refine Finset.sum_congr rfl fun μ hμ => ?_
        rw [integral_finsetSum _ fun ν _ => (hHH μ ν).const_mul _]
        have ht : ∀ ν ∈ idxBox d K, ∫ w, (hermiteCoeff f μ * hermiteCoeff f ν) *
            (hermiteBasis μ w * hermiteBasis ν w) ∂stdGauss d = if μ = ν then hermiteCoeff f μ ^ 2 else 0 := by
          intro ν _
          rw [integral_const_mul, integral_hermiteBasis_mul]
          split_ifs with h
          · rw [h]; ring
          · ring
        rw [Finset.sum_congr rfl ht]; simp [hμ]
      rw [hval, ← hf_pars]
      exact hf_summ.sum_le_tsum _ fun _ _ => sq_nonneg _
    have hdiff_f_sq : Integrable (fun w => (f w - Sf K w) ^ 2) (stdGauss d) :=
      integrable_sub_sq_of_sq hf_meas hSf_meas hf_sq hSf_sq
    have hdiff_g_sq : Integrable (fun w => (g w - Sg K w) ^ 2) (stdGauss d) :=
      integrable_sub_sq_of_sq hg_meas hSg_meas hg_sq hSg_sq
    have hint_SS : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        Sf K p.1 * Sg K (corrGauss (fun i => r * γ i) p.1 p.2)) μ2 := by
      have h1 := hSf_sq.comp_fst (stdGauss d)
      have h2 : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          Sg K (corrGauss (fun i => r * γ i) p.1 p.2) ^ 2) μ2 := by
        have h := hSg_sq; rw [← corrGauss_map_stdGauss hrγ] at h
        exact h.comp_measurable (measurable_corrGauss _)
      exact integrable_mul_of_sq (hSf_meas.comp measurable_fst) (hSg_meas.comp (measurable_corrGauss _)) h1 h2
    have hint_Sg : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        Sf K p.1 * g (corrGauss (fun i => r * γ i) p.1 p.2)) μ2 := by
      have h1 := hSf_sq.comp_fst (stdGauss d)
      have h2 : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          g (corrGauss (fun i => r * γ i) p.1 p.2) ^ 2) μ2 := by
        have h := hg_sq; rw [← corrGauss_map_stdGauss hrγ] at h
        exact h.comp_measurable (measurable_corrGauss _)
      exact integrable_mul_of_sq (hSf_meas.comp measurable_fst) (hg_meas.comp (measurable_corrGauss _)) h1 h2
    rw [← MeasureTheory.integral_prod _ hint_SS, ← MeasureTheory.integral_prod _ hfg_int]
    have hsplit : (∫ p, Sf K p.1 * Sg K (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2) -
        (∫ p, f p.1 * g (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2) =
        -(∫ p, (f p.1 - Sf K p.1) * g (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2) -
        (∫ p, Sf K p.1 * (g (corrGauss (fun i => r * γ i) p.1 p.2) - Sg K (corrGauss (fun i => r * γ i) p.1 p.2)) ∂μ2) := by
      have h1 : (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          (f p.1 - Sf K p.1) * g (corrGauss (fun i => r * γ i) p.1 p.2)) =
          fun p => f p.1 * g (corrGauss (fun i => r * γ i) p.1 p.2) -
            Sf K p.1 * g (corrGauss (fun i => r * γ i) p.1 p.2) := funext fun _ => by ring
      have h2 : (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          Sf K p.1 * (g (corrGauss (fun i => r * γ i) p.1 p.2) - Sg K (corrGauss (fun i => r * γ i) p.1 p.2))) =
          fun p => Sf K p.1 * g (corrGauss (fun i => r * γ i) p.1 p.2) -
            Sf K p.1 * Sg K (corrGauss (fun i => r * γ i) p.1 p.2) := funext fun _ => by ring
      rw [h1, h2, integral_sub hfg_int hint_Sg, integral_sub hint_Sg hint_SS]; ring
    rw [hsplit]
    have hcs1 := hCS_pair (fun w => f w - Sf K w) g (hf_meas.sub hSf_meas) hg_meas hdiff_f_sq hg_sq
    have hcs2 := hCS_pair (Sf K) (fun w => g w - Sg K w) hSf_meas (hg_meas.sub hSg_meas) hSf_sq hdiff_g_sq
    have hbdK := hN K hK
    rw [Real.dist_eq, sub_zero, abs_of_nonneg (by positivity)] at hbdK
    calc |-(∫ p, (f p.1 - Sf K p.1) * g (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2) -
            (∫ p, Sf K p.1 * (g (corrGauss (fun i => r * γ i) p.1 p.2) -
              Sg K (corrGauss (fun i => r * γ i) p.1 p.2)) ∂μ2)|
        ≤ |∫ p, (f p.1 - Sf K p.1) * g (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2| +
          |∫ p, Sf K p.1 * (g (corrGauss (fun i => r * γ i) p.1 p.2) -
            Sg K (corrGauss (fun i => r * γ i) p.1 p.2)) ∂μ2| := by
          have := abs_add_le (-(∫ p, (f p.1 - Sf K p.1) * g (corrGauss (fun i => r * γ i) p.1 p.2) ∂μ2))
            (-(∫ p, Sf K p.1 * (g (corrGauss (fun i => r * γ i) p.1 p.2) -
              Sg K (corrGauss (fun i => r * γ i) p.1 p.2)) ∂μ2))
          simpa [sub_eq_add_neg, abs_neg] using this
      _ ≤ Real.sqrt (∫ w, (f w - Sf K w) ^ 2 ∂stdGauss d) * Real.sqrt (∫ w, g w ^ 2 ∂stdGauss d) +
          Real.sqrt (∫ w, Sf K w ^ 2 ∂stdGauss d) * Real.sqrt (∫ w, (g w - Sg K w) ^ 2 ∂stdGauss d) :=
          add_le_add hcs1 hcs2
      _ ≤ Real.sqrt (∫ w, (f w - Sf K w) ^ 2 ∂stdGauss d) * Real.sqrt (∫ w, g w ^ 2 ∂stdGauss d) +
          Real.sqrt (∫ w, f w ^ 2 ∂stdGauss d) * Real.sqrt (∫ w, (g w - Sg K w) ^ 2 ∂stdGauss d) :=
          add_le_add le_rfl (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hSf_int_le) (Real.sqrt_nonneg _))
      _ < ε := hbdK
  -- Right side limit: `∑_{ν ∈ idxBox d K} c_ν d_ν γ^ν r^{|ν|} → ∑' k, a_k r^k`!
  let term : MultiIdx d → ℝ := fun ν =>
    hermiteCoeff f ν * hermiteCoeff g ν * (∏ i : Fin d, (γ i) ^ (ν i)) * r ^ (multiDegree ν)
  have hterm_summ : Summable term := by
    refine Summable.of_norm_bounded (g := fun ν => |hermiteCoeff f ν * hermiteCoeff g ν|) hprod_summ fun ν => ?_
    rw [Real.norm_eq_abs, abs_mul, abs_mul]
    have h1 := hγ_le1 ν
    have h2 : |r ^ (multiDegree ν)| ≤ 1 := by rw [abs_pow]; exact pow_le_one₀ (abs_nonneg _) hr
    calc |hermiteCoeff f ν * hermiteCoeff g ν| * |∏ i : Fin d, (γ i) ^ (ν i)| * |r ^ (multiDegree ν)|
        ≤ |hermiteCoeff f ν * hermiteCoeff g ν| * 1 * 1 := by
          have h12 : |∏ i : Fin d, (γ i) ^ (ν i)| * |r ^ (multiDegree ν)| ≤ 1 := by
            nlinarith [abs_nonneg (∏ i : Fin d, (γ i) ^ (ν i)), abs_nonneg (r ^ (multiDegree ν))]
          nlinarith [abs_nonneg (hermiteCoeff f ν * hermiteCoeff g ν)]
      _ = |hermiteCoeff f ν * hermiteCoeff g ν| := by ring
  have hRHS_box : Tendsto (fun K : ℕ => ∑ ν ∈ idxBox d K, term ν) atTop (nhds (∑' ν, term ν)) := by
    rw [Metric.tendsto_atTop]
    intro ε hε
    have h1 : Tendsto (fun F : Finset (MultiIdx d) => ∑ ν ∈ F, term ν) atTop (nhds (∑' ν, term ν)) :=
      hterm_summ.hasSum
    rw [Metric.tendsto_atTop] at h1
    obtain ⟨F, hF⟩ := h1 ε hε
    refine ⟨F.sup (fun ν => Finset.univ.sup ν), fun K hK => ?_⟩
    refine hF (idxBox d K) fun ν hν => mem_idxBox_of_le fun i => ?_
    exact le_trans (Finset.le_sup (f := ν) (Finset.mem_univ i))
      (le_trans (Finset.le_sup (f := fun ν => Finset.univ.sup ν) hν) hK)
  have htsum_group : ∑' ν : MultiIdx d, term ν = ∑' k : ℕ, a k * r ^ k := by
    have h1 : ∀ k : ℕ, a k * r ^ k = ∑ ν ∈ idxDeg d k, term ν := fun k => by
      dsimp [a, term]
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun ν hν => by rw [mem_idxDeg_iff.mp hν]
    simp_rw [h1]
    have ha_r_summ : Summable (fun k : ℕ => ∑ ν ∈ idxDeg d k, term ν) := by
      refine Summable.of_norm_bounded (g := fun k => |a k|) ha_summ fun k => ?_
      rw [← h1 k, Real.norm_eq_abs, abs_mul, abs_pow]
      exact mul_le_of_le_one_right (abs_nonneg _) (pow_le_one₀ (abs_nonneg _) hr)
    -- Show `∑_{k < M} ∑_{ν ∈ idxDeg d k} term ν → ∑' ν, term ν`!
    have hlim : Tendsto (fun M : ℕ => ∑ k ∈ Finset.range M, ∑ ν ∈ idxDeg d k, term ν)
        atTop (nhds (∑' ν : MultiIdx d, term ν)) := by
      rw [Metric.tendsto_atTop]
      intro ε hε
      have hhas : Tendsto (fun F : Finset (MultiIdx d) => ∑ ν ∈ F, term ν) atTop (nhds (∑' ν, term ν)) :=
        hterm_summ.hasSum
      rw [Metric.tendsto_atTop] at hhas
      obtain ⟨F, hF⟩ := hhas ε hε
      refine ⟨F.sup multiDegree + 1, fun M hM => ?_⟩
      rw [← Finset.sum_biUnion fun k₁ _ k₂ _ h => hdeg_disj k₁ k₂ h]
      refine hF _ fun ν hν => ?_
      refine Finset.mem_biUnion.mpr ⟨multiDegree ν, Finset.mem_range.mpr ?_, mem_idxDeg_iff.mpr rfl⟩
      have := Finset.le_sup (f := multiDegree) hν
      omega
    exact tendsto_nhds_unique hlim ha_r_summ.hasSum.tendsto_sum_nat
  simp_rw [hfinite] at hLHS_tend
  rw [← htsum_group]
  exact tendsto_nhds_unique hLHS_tend hRHS_box

end HermiteMulti

/-! ### Part 4: Vector-Valued One-Sided Derivative Bound for Section 6.3 (`eq:widthderiv`) -/
section GaussianOneSidedDeriv

/-- Degree-1 Hermite coefficient of a vector-valued Gaussian cross-correlation:
for `F, G : ℝ^d → ℝ^d` bounded measurable (`‖F‖ ≤ M_F`, `‖G‖ ≤ M_G`), `|γ i| ≤ 1`,
and `b(r) = E[⟨F(W), G(corrGauss (r • γ) W Z)⟩]` satisfying `b(0) ≤ b(r) ≤ B'` on `[0, 1/2]`,
for every `N ≥ 1`, the degree-1 coefficient
`a₁ = ∑ i, ∑ j, γ j * E[F(W)_i W_j] * E[G(V)_i V_j]`
satisfies `|a₁| ≤ 8 N^2 ((B' - b 0) + (1/2)^N M_F M_G)`. -/
theorem gaussian_corr_one_sided_deriv_le {d N : ℕ} (hN : 1 ≤ N)
    {F G : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)}
    (hF_meas : Measurable F) (hG_meas : Measurable G)
    {MF MG : ℝ} (hMF : 0 ≤ MF) (hMG : 0 ≤ MG)
    (hF_bd : ∀ w, ‖F w‖ ≤ MF) (hG_bd : ∀ v, ‖G v‖ ≤ MG)
    {γ : Fin d → ℝ} (hγ : ∀ i, |γ i| ≤ 1)
    {B' : ℝ}
    (hb_bounds : ∀ r ∈ Set.Icc (0 : ℝ) (1 / 2),
      let b : ℝ → ℝ := fun r =>
        ∫ w, (∫ z, inner ℝ (F w) (G (corrGauss (fun i => r * γ i) w z)) ∂stdGauss d) ∂stdGauss d
      b 0 ≤ b r ∧ b r ≤ B') :
    |∑ i : Fin d, ∑ j : Fin d,
        γ j * (∫ w, (F w i) * (w j) ∂stdGauss d) * (∫ v, (G v i) * (v j) ∂stdGauss d)| ≤
      8 * (N : ℝ) ^ 2 *
        ((B' - ∫ w, (∫ z, inner ℝ (F w) (G (corrGauss (fun _ => 0) w z)) ∂stdGauss d) ∂stdGauss d) +
          (1 / 2 : ℝ) ^ N * MF * MG) := by
  let b : ℝ → ℝ := fun r =>
    ∫ w, (∫ z, inner ℝ (F w) (G (corrGauss (fun i => r * γ i) w z)) ∂stdGauss d) ∂stdGauss d
  -- Apply `hermite_mehler_series` to each coordinate pair `(F · i, G · i)`!
  let Fi : Fin d → EuclideanSpace ℝ (Fin d) → ℝ := fun i w => F w i
  let Gi : Fin d → EuclideanSpace ℝ (Fin d) → ℝ := fun i v => G v i
  have hFi_meas : ∀ i, Measurable (Fi i) := fun i => (EuclideanSpace.proj i).continuous.measurable.comp hF_meas
  have hGi_meas : ∀ i, Measurable (Gi i) := fun i => (EuclideanSpace.proj i).continuous.measurable.comp hG_meas
  have hFi_bd : ∀ i w, |Fi i w| ≤ MF := fun i w =>
    le_trans (PiLp.norm_apply_le (F w) i) (hF_bd w)
  have hGi_bd : ∀ i v, |Gi i v| ≤ MG := fun i v =>
    le_trans (PiLp.norm_apply_le (G v) i) (hG_bd v)
  have hFi_sq : ∀ i, Integrable (fun w => Fi i w ^ 2) (stdGauss d) := fun i =>
    Integrable.of_bound ((hFi_meas i).pow_const 2).aestronglyMeasurable (MF ^ 2)
      (Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), ← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) (hFi_bd i w) 2)
  have hGi_sq : ∀ i, Integrable (fun v => Gi i v ^ 2) (stdGauss d) := fun i =>
    Integrable.of_bound ((hGi_meas i).pow_const 2).aestronglyMeasurable (MG ^ 2)
      (Filter.Eventually.of_forall fun v => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), ← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) (hGi_bd i v) 2)
  let a_coord : Fin d → ℕ → ℝ := fun i k =>
    ∑ ν ∈ idxDeg d k, hermiteCoeff (Fi i) ν * hermiteCoeff (Gi i) ν * (∏ j : Fin d, (γ j) ^ (ν j))
  let a : ℕ → ℝ := fun k => ∑ i : Fin d, a_coord i k
  have hcoord_res : ∀ i : Fin d,
      Summable (fun k => |a_coord i k|) ∧
      (∑' k : ℕ, |a_coord i k| ≤
        Real.sqrt (∫ w, Fi i w ^ 2 ∂stdGauss d) * Real.sqrt (∫ v, Gi i v ^ 2 ∂stdGauss d)) ∧
      ∀ {r : ℝ}, |r| ≤ 1 →
        ∫ w, (∫ z, Fi i w * Gi i (corrGauss (fun j => r * γ j) w z) ∂stdGauss d) ∂stdGauss d =
          ∑' k : ℕ, a_coord i k * r ^ k := fun i =>
    hermite_mehler_series (hFi_meas i) (hGi_meas i) (hFi_sq i) (hGi_sq i) hγ
  have ha_summ : Summable (fun k : ℕ => |a k|) := by
    refine Summable.of_nonneg_of_le (fun _ => abs_nonneg _)
      (fun k => Finset.abs_sum_le_sum_abs _ _)
      (summable_sum fun i _ => (hcoord_res i).1)
  -- Total `ℓ^1` norm bound `∑' k, |a k| ≤ MF * MG` via Cauchy–Schwarz across coordinates `i : Fin d`!
  have ha_l1_le : ∑' k : ℕ, |a k| ≤ MF * MG := by
    calc ∑' k : ℕ, |a k|
        ≤ ∑' k : ℕ, ∑ i : Fin d, |a_coord i k| :=
          ha_summ.tsum_le_tsum (fun k => Finset.abs_sum_le_sum_abs _ _)
            (summable_sum fun i _ => (hcoord_res i).1)
      _ = ∑ i : Fin d, ∑' k : ℕ, |a_coord i k| :=
          Summable.tsum_finsetSum fun i _ => (hcoord_res i).1
      _ ≤ ∑ i : Fin d, Real.sqrt (∫ w, Fi i w ^ 2 ∂stdGauss d) * Real.sqrt (∫ v, Gi i v ^ 2 ∂stdGauss d) :=
          Finset.sum_le_sum fun i _ => (hcoord_res i).2.1
      _ ≤ Real.sqrt (∑ i : Fin d, Real.sqrt (∫ w, Fi i w ^ 2 ∂stdGauss d) ^ 2) *
          Real.sqrt (∑ i : Fin d, Real.sqrt (∫ v, Gi i v ^ 2 ∂stdGauss d) ^ 2) :=
          Real.sum_mul_le_sqrt_mul_sqrt Finset.univ _ _
      _ = Real.sqrt (∫ w, ‖F w‖ ^ 2 ∂stdGauss d) * Real.sqrt (∫ v, ‖G v‖ ^ 2 ∂stdGauss d) := by
          have hF_sq_sum : (∑ i : Fin d, Real.sqrt (∫ w, Fi i w ^ 2 ∂stdGauss d) ^ 2) =
              ∫ w, ‖F w‖ ^ 2 ∂stdGauss d := by
            have h1 : ∀ i, Real.sqrt (∫ w, Fi i w ^ 2 ∂stdGauss d) ^ 2 = ∫ w, Fi i w ^ 2 ∂stdGauss d := fun i =>
              Real.sq_sqrt (integral_nonneg_of_ae (Filter.Eventually.of_forall fun _ => by
                dsimp only [Pi.zero_apply]; exact sq_nonneg _))
            simp_rw [h1]
            rw [← integral_finsetSum Finset.univ fun i _ => hFi_sq i]
            refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
            dsimp only
            rw [EuclideanSpace.norm_sq_eq]
            refine Finset.sum_congr rfl fun i _ => by rw [Real.norm_eq_abs, sq_abs]
          have hG_sq_sum : (∑ i : Fin d, Real.sqrt (∫ v, Gi i v ^ 2 ∂stdGauss d) ^ 2) =
              ∫ v, ‖G v‖ ^ 2 ∂stdGauss d := by
            have h1 : ∀ i, Real.sqrt (∫ v, Gi i v ^ 2 ∂stdGauss d) ^ 2 = ∫ v, Gi i v ^ 2 ∂stdGauss d := fun i =>
              Real.sq_sqrt (integral_nonneg_of_ae (Filter.Eventually.of_forall fun _ => by
                dsimp only [Pi.zero_apply]; exact sq_nonneg _))
            simp_rw [h1]
            rw [← integral_finsetSum Finset.univ fun i _ => hGi_sq i]
            refine integral_congr_ae (Filter.Eventually.of_forall fun v => ?_)
            dsimp only
            rw [EuclideanSpace.norm_sq_eq]
            refine Finset.sum_congr rfl fun i _ => by rw [Real.norm_eq_abs, sq_abs]
          rw [hF_sq_sum, hG_sq_sum]
      _ ≤ MF * MG := by
          have hF_le : Real.sqrt (∫ w, ‖F w‖ ^ 2 ∂stdGauss d) ≤ MF := by
            calc Real.sqrt (∫ w, ‖F w‖ ^ 2 ∂stdGauss d)
                ≤ Real.sqrt (∫ _w, MF ^ 2 ∂stdGauss d) := by
                  refine Real.sqrt_le_sqrt (integral_mono_of_nonneg
                    (Filter.Eventually.of_forall fun _ => sq_nonneg _) (integrable_const _)
                    (Filter.Eventually.of_forall fun w => pow_le_pow_left₀ (norm_nonneg _) (hF_bd w) 2))
              _ = MF := by rw [integral_const, probReal_univ, one_smul, Real.sqrt_sq hMF]
          have hG_le : Real.sqrt (∫ v, ‖G v‖ ^ 2 ∂stdGauss d) ≤ MG := by
            calc Real.sqrt (∫ v, ‖G v‖ ^ 2 ∂stdGauss d)
                ≤ Real.sqrt (∫ _v, MG ^ 2 ∂stdGauss d) := by
                  refine Real.sqrt_le_sqrt (integral_mono_of_nonneg
                    (Filter.Eventually.of_forall fun _ => sq_nonneg _) (integrable_const _)
                    (Filter.Eventually.of_forall fun v => pow_le_pow_left₀ (norm_nonneg _) (hG_bd v) 2))
              _ = MG := by rw [integral_const, probReal_univ, one_smul, Real.sqrt_sq hMG]
          exact mul_le_mul hF_le hG_le (Real.sqrt_nonneg _) hMF
  -- Express `b r = ∑' k, a k * r ^ k` for `|r| ≤ 1`!
  have hb_series : ∀ {r : ℝ}, |r| ≤ 1 → b r = ∑' k : ℕ, a k * r ^ k := by
    intro r hr
    have hrγ : ∀ j : Fin d, |r * γ j| ≤ 1 := fun j => by
      rw [abs_mul]; nlinarith [abs_nonneg r, abs_nonneg (γ j), hγ j]
    have hinner_eq : ∀ w z : EuclideanSpace ℝ (Fin d),
        inner ℝ (F w) (G (corrGauss (fun j => r * γ j) w z)) =
          ∑ i : Fin d, Fi i w * Gi i (corrGauss (fun j => r * γ j) w z) := fun w z => by
      rw [EuclideanSpace.inner_eq_star_dotProduct]
      simp only [dotProduct, star_trivial, Fi, Gi]
      refine Finset.sum_congr rfl fun i _ => mul_comm _ _
    dsimp [b]
    simp_rw [hinner_eq]
    have hint_z : ∀ w i, Integrable (fun z => Fi i w * Gi i (corrGauss (fun j => r * γ j) w z)) (stdGauss d) :=
      fun w i => Integrable.of_bound
        (measurable_const.mul ((hGi_meas i).comp ((measurable_corrGauss _).comp
          (measurable_const.prodMk measurable_id)))).aestronglyMeasurable
        (MF * MG) (Filter.Eventually.of_forall fun z => by
          rw [Real.norm_eq_abs, abs_mul]
          exact mul_le_mul (hFi_bd i w) (hGi_bd i _) (abs_nonneg _) hMF)
    have hint_w : ∀ i, Integrable (fun w =>
        ∫ z, Fi i w * Gi i (corrGauss (fun j => r * γ j) w z) ∂stdGauss d) (stdGauss d) := by
      intro i
      have hjoint : Measurable (Function.uncurry fun w z => Fi i w * Gi i (corrGauss (fun j => r * γ j) w z)) :=
        ((hFi_meas i).comp measurable_fst).mul ((hGi_meas i).comp (measurable_corrGauss _))
      refine Integrable.of_bound
        (hjoint.stronglyMeasurable.integral_prod_right (ν := stdGauss d)).measurable.aestronglyMeasurable
        (MF * MG) (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs]
          calc |∫ z, Fi i w * Gi i (corrGauss (fun j => r * γ j) w z) ∂stdGauss d|
              ≤ ∫ z, |Fi i w * Gi i (corrGauss (fun j => r * γ j) w z)| ∂stdGauss d := abs_integral_le_integral_abs
            _ ≤ ∫ _z, (MF * MG) ∂stdGauss d := integral_mono_of_nonneg
                (Filter.Eventually.of_forall fun _ => abs_nonneg _) (integrable_const _)
                (Filter.Eventually.of_forall fun z => by
                  dsimp only; rw [abs_mul]; exact mul_le_mul (hFi_bd i w) (hGi_bd i _) (abs_nonneg _) hMF)
            _ = MF * MG := by rw [integral_const, probReal_univ, one_smul])
    simp_rw [integral_finsetSum Finset.univ fun i _ => hint_z _ i]
    rw [integral_finsetSum Finset.univ fun i _ => hint_w i]
    have hsum_i : ∀ i : Fin d, Summable (fun k : ℕ => a_coord i k * r ^ k) := fun i =>
      Summable.of_norm_bounded (g := fun k => |a_coord i k|) (hcoord_res i).1 fun k => by
        rw [Real.norm_eq_abs, abs_mul, abs_pow]
        exact mul_le_of_le_one_right (abs_nonneg _) (pow_le_one₀ (abs_nonneg _) hr)
    have hrew : ∑ i : Fin d, ∫ w, (∫ z, Fi i w * Gi i (corrGauss (fun j => r * γ j) w z) ∂stdGauss d) ∂stdGauss d =
        ∑ i : Fin d, ∑' k : ℕ, a_coord i k * r ^ k :=
      Finset.sum_congr rfl fun i _ => (hcoord_res i).2.2 hr
    rw [hrew, ← Summable.tsum_finsetSum fun i _ => hsum_i i]
    refine tsum_congr fun k => ?_
    dsimp [a]; rw [Finset.sum_mul]
  -- Evaluate `a 1` explicitly via the bijection `j ↦ Pi.single j 1` from `Fin d` to `idxDeg d 1`!
  have ha1_eq : a 1 = ∑ i : Fin d, ∑ j : Fin d,
      γ j * (∫ w, (F w i) * (w j) ∂stdGauss d) * (∫ v, (G v i) * (v j) ∂stdGauss d) := by
    dsimp [a, a_coord]
    refine Finset.sum_congr rfl fun i _ => (Finset.sum_bij (fun j _ => (Pi.single j 1 : MultiIdx d)) ?_ ?_ ?_ ?_).symm
    · intro j _
      rw [mem_idxDeg_iff]
      dsimp [multiDegree]
      rw [Finset.sum_eq_single j]
      · simp
      · intro k _ hkj; simp [Pi.single_eq_of_ne hkj]
      · intro h; exact absurd (Finset.mem_univ j) h
    · intro j₁ _ j₂ _ h
      by_contra hne
      have h1 := congrFun h j₁
      simp [Pi.single_eq_same, Pi.single_eq_of_ne hne] at h1
    · intro ν hν
      have hsum1 : ∑ k : Fin d, ν k = 1 := mem_idxDeg_iff.mp hν
      have hex : ∃ j : Fin d, ν j ≠ 0 := by
        by_contra hall; push Not at hall
        have h0 : ∑ k : Fin d, ν k = 0 := Finset.sum_eq_zero fun k _ => hall k
        omega
      obtain ⟨j, hj⟩ := hex
      refine ⟨j, Finset.mem_univ j, ?_⟩
      have hνj_le : ν j ≤ 1 := by
        calc ν j ≤ ∑ k : Fin d, ν k := Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_univ j)
          _ = 1 := hsum1
      have hνj_eq : ν j = 1 := by omega
      funext k
      by_cases hkj : k = j
      · subst hkj; simp [hνj_eq]
      · simp only [Pi.single_eq_of_ne hkj]
        have hsum_er : ν j + ∑ m ∈ Finset.univ.erase j, ν m = 1 := by
          rw [Finset.add_sum_erase _ _ (Finset.mem_univ j), hsum1]
        have hrem0 : ∑ m ∈ Finset.univ.erase j, ν m = 0 := by omega
        have hk0 : ν k = 0 :=
          (Finset.sum_eq_zero_iff.mp hrem0) k (Finset.mem_erase.mpr ⟨hkj, Finset.mem_univ k⟩)
        exact hk0.symm
    · intro j _
      have hH : ∀ w : EuclideanSpace ℝ (Fin d), hermiteBasis (Pi.single j 1 : MultiIdx d) w = w j := by
        intro w
        unfold hermiteBasis
        rw [Finset.prod_eq_single j]
        · simp [hermiteR_one]
        · intro k _ hkj; simp [Pi.single_eq_of_ne hkj, hermiteR_zero]
        · intro h; exact absurd (Finset.mem_univ j) h
      have hγp : ∏ k : Fin d, (γ k) ^ ((Pi.single j 1 : MultiIdx d) k) = γ j := by
        rw [Finset.prod_eq_single j]
        · simp
        · intro k _ hkj; simp [Pi.single_eq_of_ne hkj]
        · intro h; exact absurd (Finset.mem_univ j) h
      dsimp [hermiteCoeff, Fi, Gi]
      simp_rw [hH]
      rw [hγp]; ring
  -- Truncate to degree-`N` polynomial `p_N` shifted by midpoint `(B' + b 0)/2` and apply `chebyshev_markov_endpoint_half`!
  let pN : Polynomial ℝ := (∑ k ∈ Finset.range (N + 1), C (a k) * X ^ k) - C ((B' + b 0) / 2)
  have hpN_deg : pN.natDegree ≤ N := by
    refine le_trans (Polynomial.natDegree_sub_le _ _) (max_le ?_ (by simp))
    refine le_trans (Polynomial.natDegree_sum_le _ _) (Finset.sup_le fun k hk => ?_)
    have hk_le : k ≤ N := Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)
    calc (C (a k) * X ^ k).natDegree ≤ (C (a k)).natDegree + (X ^ k : Polynomial ℝ).natDegree :=
          Polynomial.natDegree_mul_le
      _ ≤ 0 + k := by simp
      _ ≤ N := by omega
  have hpN_deriv0 : (Polynomial.derivative pN).eval 0 = a 1 := by
    dsimp [pN]
    rw [Polynomial.derivative_sub, Polynomial.derivative_C, sub_zero, map_sum,
      Polynomial.eval_finsetSum]
    have hmem : 1 ∈ Finset.range (N + 1) := Finset.mem_range.mpr (by omega)
    rw [Finset.sum_eq_single 1]
    · simp [Polynomial.derivative_C]
    · intro k _ hk1
      cases k with
      | zero => simp [Polynomial.derivative_C]
      | succ m =>
          have hm0 : m ≠ 0 := by omega
          simp [Polynomial.derivative_mul, Polynomial.derivative_C, zero_pow hm0]
    · intro h; exact absurd hmem h
  -- Sup-norm bound on `pN` over `[0, 1/2]`:
  have hB'_ge : b 0 ≤ B' := (hb_bounds 0 ⟨le_rfl, by norm_num⟩).2
  have hM_nn : 0 ≤ (B' - b 0) / 2 + (1 / 2 : ℝ) ^ (N + 1) * (MF * MG) := by positivity
  have hpN_bd : ∀ r ∈ Set.Icc (0 : ℝ) (1 / 2),
      |pN.eval r| ≤ (B' - b 0) / 2 + (1 / 2 : ℝ) ^ (N + 1) * (MF * MG) := by
    intro r hr
    have hr_abs : |r| ≤ 1 := by rw [abs_of_nonneg hr.1]; linarith [hr.2]
    have hbr := hb_series hr_abs
    have hsumm_r : Summable (fun k : ℕ => a k * r ^ k) :=
      Summable.of_norm_bounded (g := fun k => |a k|) ha_summ fun k => by
        rw [Real.norm_eq_abs, abs_mul, abs_pow]
        exact mul_le_of_le_one_right (abs_nonneg _) (pow_le_one₀ (abs_nonneg _) hr_abs)
    have htail : |b r - ∑ k ∈ Finset.range (N + 1), a k * r ^ k| ≤
        (1 / 2 : ℝ) ^ (N + 1) * (MF * MG) := by
      rw [hbr]
      have hsplit := hsumm_r.sum_add_tsum_nat_add (N + 1)
      have hdiff : (∑' k : ℕ, a k * r ^ k) - ∑ k ∈ Finset.range (N + 1), a k * r ^ k =
          ∑' k : ℕ, a (k + (N + 1)) * r ^ (k + (N + 1)) := by linarith
      rw [hdiff]
      have hsumm_shift : Summable (fun k : ℕ => |a (k + (N + 1)) * r ^ (k + (N + 1))|) := by
        refine Summable.of_nonneg_of_le (fun _ => abs_nonneg _) (fun k => ?_)
          ((summable_nat_add_iff (N + 1)).mpr ha_summ)
        rw [abs_mul, abs_pow]
        exact mul_le_of_le_one_right (abs_nonneg _) (pow_le_one₀ (abs_nonneg _) hr_abs)
      calc |∑' k : ℕ, a (k + (N + 1)) * r ^ (k + (N + 1))|
          ≤ ∑' k : ℕ, |a (k + (N + 1)) * r ^ (k + (N + 1))| := by
            have hnorm := norm_tsum_le_tsum_norm (f := fun k : ℕ => a (k + (N + 1)) * r ^ (k + (N + 1)))
              (by simp only [Real.norm_eq_abs]; exact hsumm_shift)
            simpa [Real.norm_eq_abs] using hnorm
        _ ≤ ∑' k : ℕ, (1 / 2 : ℝ) ^ (N + 1) * |a (k + (N + 1))| := by
            refine hsumm_shift.tsum_le_tsum (fun k => ?_)
              (((summable_nat_add_iff (N + 1)).mpr ha_summ).mul_left _)
            rw [abs_mul, abs_pow, abs_of_nonneg hr.1, mul_comm]
            refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
            calc r ^ (k + (N + 1)) ≤ (1 / 2 : ℝ) ^ (k + (N + 1)) :=
                  pow_le_pow_left₀ hr.1 hr.2 _
              _ ≤ (1 / 2 : ℝ) ^ (N + 1) :=
                  pow_le_pow_of_le_one (by positivity) (by norm_num) (Nat.le_add_left _ _)
        _ = (1 / 2 : ℝ) ^ (N + 1) * ∑' k : ℕ, |a (k + (N + 1))| := tsum_mul_left
        _ ≤ (1 / 2 : ℝ) ^ (N + 1) * ∑' k : ℕ, |a k| := by
            refine mul_le_mul_of_nonneg_left ?_ (by positivity)
            have h1 := ha_summ.sum_add_tsum_nat_add (N + 1)
            have hnn : 0 ≤ ∑ k ∈ Finset.range (N + 1), |a k| := Finset.sum_nonneg fun _ _ => abs_nonneg _
            linarith
        _ ≤ (1 / 2 : ℝ) ^ (N + 1) * (MF * MG) := mul_le_mul_of_nonneg_left ha_l1_le (by positivity)
    have hpeval : pN.eval r = (∑ k ∈ Finset.range (N + 1), a k * r ^ k) - (B' + b 0) / 2 := by
      dsimp [pN]
      simp [Polynomial.eval_finsetSum]
    rw [hpeval]
    have hmid : |b r - (B' + b 0) / 2| ≤ (B' - b 0) / 2 := by
      have ⟨hl, hu⟩ := hb_bounds r hr
      rw [abs_le]; constructor <;> linarith
    calc |(∑ k ∈ Finset.range (N + 1), a k * r ^ k) - (B' + b 0) / 2|
        = |(b r - (B' + b 0) / 2) - (b r - ∑ k ∈ Finset.range (N + 1), a k * r ^ k)| := by
          congr 1; ring
      _ ≤ |b r - (B' + b 0) / 2| + |b r - ∑ k ∈ Finset.range (N + 1), a k * r ^ k| := abs_sub _ _
      _ ≤ (B' - b 0) / 2 + (1 / 2 : ℝ) ^ (N + 1) * (MF * MG) := add_le_add hmid htail
  have hcm := chebyshev_markov_endpoint_half hN pN hpN_deg hM_nn hpN_bd
  rw [hpN_deriv0, ha1_eq] at hcm
  have hrhs_eq : 16 * ((B' - b 0) / 2 + (1 / 2 : ℝ) ^ (N + 1) * (MF * MG)) * (N : ℝ) ^ 2 =
      8 * (N : ℝ) ^ 2 * ((B' - b 0) + (1 / 2 : ℝ) ^ N * MF * MG) := by
    rw [pow_succ]; ring
  rw [hrhs_eq] at hcm
  have hb0_eq : b 0 = ∫ w, (∫ z, inner ℝ (F w) (G (corrGauss (fun _ => 0) w z)) ∂stdGauss d) ∂stdGauss d := by
    dsimp [b]; simp
  rw [← hb0_eq]
  exact hcm

end GaussianOneSidedDeriv

end ML2BCO
