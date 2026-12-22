module

public import ML2BCOLean.OrthogonalFrame
public import Mathlib.MeasureTheory.Constructions.Pi
public import Mathlib.MeasureTheory.Integral.Prod
public import Mathlib.Analysis.MeanInequalities

@[expose] public section

/-!
# Transcript Densities, KL Chain Rule & Adaptive Sign Estimation (Lemma 9)

Formalizes the finite-horizon sequential transcript measure machinery of Sections 3.1.3 & 3.2:
- Product uniform measure `unifCube T` on `Fin T → ℝ` and `Function.update` Fubini splitting
- Sequential channel density `seqDensity` for any policy `π` and adapted parameter family `param`
- Prefix marginalization, exact normalization `∫ seqDensity = 1`, exact pushforward identity from
  realized uniforms `u` to transcript density `seqDensity`, and static regret expectation identity
  `eq:regret` (`E R_T = (γ / 6) ∑ E_P [F_{i(t)}(Y_t)]`)
- Exact KL chain rule `eq:chain`: `KL(P₁ || P₂) = ∑_t E_{P₁}[channelKL(s₁_t, s₂_t)]`
- Lemma 9 (Adaptive sign estimation, `eq:correlation`):
  `|av_σ E_{Q_σ} ⟨σ / √p, W⟩| ≤ √54 * L * B * C * √|Active| / p`
-/

namespace ML2BCO

open MeasureTheory Set Filter Topology

section ChannelKLExtra

lemma channelKL_nonneg {s t : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2)
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1 / 2) : 0 ≤ channelKL s t := by
  unfold channelKL
  have hps : Integrable (channelDensity s) unif01 :=
    (continuousOn_channelDensity hs0 hs1).integrableOn_Icc
  have hpt : Integrable (channelDensity t) unif01 :=
    (continuousOn_channelDensity ht0 ht1).integrableOn_Icc
  have hkl_int : Integrable (fun x =>
      channelDensity s x * Real.log (channelDensity s x / channelDensity t x)) unif01 := by
    apply ContinuousOn.integrableOn_Icc
    apply ContinuousOn.mul (continuousOn_channelDensity hs0 hs1)
    apply ContinuousOn.log
    · exact (continuousOn_channelDensity hs0 hs1).div (continuousOn_channelDensity ht0 ht1)
        (fun x hx => (lt_of_lt_of_le (by norm_num : (0 : ℝ) < 2 / 3)
          (channelDensity_bounds ht0 ht1 hx.1 hx.2).1).ne')
    · intro x hx
      exact (div_pos
        (lt_of_lt_of_le (by norm_num : (0 : ℝ) < 2 / 3) (channelDensity_bounds hs0 hs1 hx.1 hx.2).1)
        (lt_of_lt_of_le (by norm_num : (0 : ℝ) < 2 / 3) (channelDensity_bounds ht0 ht1 hx.1 hx.2).1)).ne'
  have hptwise : ∀ᵐ x ∂unif01,
      channelDensity s x - channelDensity t x ≤
      channelDensity s x * Real.log (channelDensity s x / channelDensity t x) := by
    rw [unif01, ae_restrict_iff' measurableSet_Icc]
    refine Filter.Eventually.of_forall fun x hx => ?_
    have hpx : 0 < channelDensity s x :=
      lt_of_lt_of_le (by norm_num : (0 : ℝ) < 2 / 3) (channelDensity_bounds hs0 hs1 hx.1 hx.2).1
    have hqx : 0 < channelDensity t x :=
      lt_of_lt_of_le (by norm_num : (0 : ℝ) < 2 / 3) (channelDensity_bounds ht0 ht1 hx.1 hx.2).1
    have hlog := Real.log_le_sub_one_of_pos (div_pos hqx hpx)
    rw [Real.log_div hqx.ne' hpx.ne'] at hlog
    have hmul := mul_le_mul_of_nonneg_left hlog hpx.le
    have hid : channelDensity s x * (channelDensity t x / channelDensity s x - 1) =
        channelDensity t x - channelDensity s x := by field_simp [hpx.ne']
    rw [hid] at hmul
    rw [Real.log_div hpx.ne' hqx.ne']
    linarith
  have hsub_int : Integrable (fun x => channelDensity s x - channelDensity t x) unif01 := hps.sub hpt
  have hmono := integral_mono_ae hsub_int hkl_int hptwise
  have hsub0 : ∫ x, (channelDensity s x - channelDensity t x) ∂unif01 = 0 := by
    rw [integral_sub hps hpt]
    have e1 : ∫ x, channelDensity s x ∂unif01 = 1 := by
      rw [unif01, MeasureTheory.integral_Icc_eq_integral_Ioc,
        ← intervalIntegral.integral_of_le zero_le_one, integral_channelDensity_one hs0 hs1]
    have e2 : ∫ x, channelDensity t x ∂unif01 = 1 := by
      rw [unif01, MeasureTheory.integral_Icc_eq_integral_Ioc,
        ← intervalIntegral.integral_of_le zero_le_one, integral_channelDensity_one ht0 ht1]
    linarith
  linarith

lemma channelKL_self {s : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1 / 2) : channelKL s s = 0 := by
  unfold channelKL
  have hzero : ∀ᵐ x ∂unif01,
      channelDensity s x * Real.log (channelDensity s x / channelDensity s x) = 0 := by
    rw [unif01, ae_restrict_iff' measurableSet_Icc]
    refine Filter.Eventually.of_forall fun x hx => ?_
    have hd := (lt_of_lt_of_le (by norm_num : (0 : ℝ) < 2 / 3)
      (channelDensity_bounds hs0 hs1 hx.1 hx.2).1).ne'
    rw [div_self hd, Real.log_one, mul_zero]
  rw [integral_congr_ae hzero, integral_zero]

end ChannelKLExtra

section UnifCube

/-- Product uniform probability measure on `[0, 1]^T`. -/
noncomputable def unifCube (T : ℕ) : Measure (Fin T → ℝ) :=
  Measure.pi (fun _ : Fin T => unif01)

instance (T : ℕ) : IsProbabilityMeasure (unifCube T) := by
  unfold unifCube
  infer_instance

/-- Fubini integration resampling coordinate `k : Fin T` of `unifCube T` via `Function.update`. -/
lemma integral_unifCube_update {T : ℕ} (k : Fin T) {g : (Fin T → ℝ) → ℝ}
    (hg : Integrable g (unifCube T)) :
    ∫ z, g z ∂(unifCube T) =
      ∫ w, (∫ x : ℝ, g (Function.update w k x) ∂unif01) ∂(unifCube T) := by
  cases T with
  | zero => exact Fin.elim0 k
  | succ m =>
    let e := MeasurableEquiv.piFinSuccAbove (fun _ : Fin (m + 1) => ℝ) k
    have hmp : MeasurePreserving e (unifCube (m + 1)) (unif01.prod (unifCube m)) :=
      measurePreserving_piFinSuccAbove (fun _ : Fin (m + 1) => unif01) k
    have hmp_symm : MeasurePreserving e.symm (unif01.prod (unifCube m)) (unifCube (m + 1)) :=
      hmp.symm
    have hg_comp : Integrable (fun p : ℝ × (Fin m → ℝ) => g (e.symm p))
        (unif01.prod (unifCube m)) :=
      (hmp_symm.integrable_comp_emb e.symm.measurableEmbedding).mpr hg
    have hlhs : ∫ z, g z ∂(unifCube (m + 1)) =
        ∫ rest : Fin m → ℝ, ∫ x : ℝ, g (e.symm (x, rest)) ∂unif01 ∂(unifCube m) := by
      rw [← hmp_symm.integral_comp' (g := g)]
      exact integral_prod_symm (fun p => g (e.symm p)) hg_comp
    have hupd_eq : ∀ (x y : ℝ) (rest : Fin m → ℝ),
        Function.update (e.symm (y, rest)) k x = e.symm (x, rest) := by
      intro x y rest
      funext j
      simp only [e, MeasurableEquiv.piFinSuccAbove_symm_apply]
      by_cases hjk : j = k
      · subst hjk
        simp [Function.update_self, Fin.insertNth_apply_same]
      · rw [Function.update_of_ne hjk]
        obtain ⟨i, rfl⟩ := Fin.exists_succAbove_eq hjk
        simp [Fin.insertNth_apply_succAbove]
    have hrhs_fn : ∀ p : ℝ × (Fin m → ℝ),
        (∫ x : ℝ, g (Function.update (e.symm p) k x) ∂unif01) =
        ∫ x : ℝ, g (e.symm (x, p.2)) ∂unif01 := fun p => by
      simp_rw [hupd_eq _ p.1 p.2]
    have hrhs : ∫ w, (∫ x : ℝ, g (Function.update w k x) ∂unif01) ∂(unifCube (m + 1)) =
        ∫ rest : Fin m → ℝ, ∫ x : ℝ, g (e.symm (x, rest)) ∂unif01 ∂(unifCube m) := by
      rw [← hmp_symm.integral_comp' (g := fun w => ∫ x : ℝ, g (Function.update w k x) ∂unif01)]
      simp_rw [hrhs_fn]
      have hint_inner : Integrable (fun rest : Fin m → ℝ => ∫ x : ℝ, g (e.symm (x, rest)) ∂unif01)
          (unifCube m) := hg_comp.integral_prod_right
      have hint_prod : Integrable (fun p : ℝ × (Fin m → ℝ) => ∫ x : ℝ, g (e.symm (x, p.2)) ∂unif01)
          (unif01.prod (unifCube m)) := hint_inner.comp_snd unif01
      rw [integral_prod_symm _ hint_prod]
      simp
    rw [hlhs, hrhs]

/-- Almost every point of `unifCube T` has every coordinate in `[0, 1]`. -/
lemma ae_mem_Icc_unifCube (T : ℕ) :
    ∀ᵐ z ∂(unifCube T), ∀ t : Fin T, z t ∈ Icc (0 : ℝ) 1 := by
  rw [ae_all_iff]
  intro t
  have hmp : MeasurePreserving (fun z : Fin T → ℝ => z t) (unifCube T) unif01 :=
    measurePreserving_eval (fun _ : Fin T => unif01) t
  have h1 : ∀ᵐ x ∂unif01, x ∈ Icc (0 : ℝ) 1 := by
    rw [unif01, ae_restrict_iff' measurableSet_Icc]
    exact Filter.Eventually.of_forall fun _ hx => hx
  exact hmp.quasiMeasurePreserving.ae h1

end UnifCube

section SequentialDensity

variable {d T : ℕ}

/-- Prefix product density of the scalar channel at parameters `param t (Y_t)` for rounds `< n`. -/
noncomputable def seqDensity (π : Policy d T)
    (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) (s : π.Seed) (z : Fin T → ℝ)
    (n : ℕ) : ℝ :=
  ∏ t : Fin T, if t.1 < n then channelDensity (param t (histAction π s z t)) (z t) else 1

lemma seqDensity_zero (π : Policy d T) (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) (z : Fin T → ℝ) :
    seqDensity π param s z 0 = 1 := by
  simp [seqDensity]

lemma seqDensity_succ (π : Policy d T) (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) (z : Fin T → ℝ) {n : ℕ} (hn : n < T) :
    seqDensity π param s z (n + 1) =
      seqDensity π param s z n *
        channelDensity (param ⟨n, hn⟩ (histAction π s z ⟨n, hn⟩)) (z ⟨n, hn⟩) := by
  unfold seqDensity
  have hsplit : (∏ t : Fin T,
      if t.1 < n + 1 then channelDensity (param t (histAction π s z t)) (z t) else 1) =
      (∏ t : Fin T,
        if t.1 < n then channelDensity (param t (histAction π s z t)) (z t) else 1) *
      (∏ t : Fin T,
        if t = ⟨n, hn⟩ then channelDensity (param t (histAction π s z t)) (z t) else 1) := by
    rw [← Finset.prod_mul_distrib]
    refine Finset.prod_congr rfl fun t _ => ?_
    by_cases hlt : t.1 < n
    · have hne : t ≠ ⟨n, hn⟩ := fun h => by
        have hv : t.1 = n := congrArg Fin.val h
        exact (ne_of_lt hlt) hv
      have hlt1 : t.1 < n + 1 := Nat.lt_succ_of_lt hlt
      simp [hlt, hlt1, hne]
    · by_cases heq : t = ⟨n, hn⟩
      · subst heq; simp
      · have hnlt : ¬(t.1 < n + 1) := by
          intro h1; apply heq; exact Fin.ext (Nat.eq_of_le_of_lt_succ (Nat.le_of_not_lt hlt) h1)
        simp [hlt, heq, hnlt]
  have hsingle : (∏ t : Fin T,
      if t = ⟨n, hn⟩ then channelDensity (param t (histAction π s z t)) (z t) else 1) =
      channelDensity (param ⟨n, hn⟩ (histAction π s z ⟨n, hn⟩)) (z ⟨n, hn⟩) := by
    rw [Finset.prod_eq_single ⟨n, hn⟩]
    · simp
    · intro t _ hne; simp [hne]
    · intro h; exact absurd (Finset.mem_univ _) h
  rw [hsplit, hsingle]

/-- `seqDensity` up to `n` depends only on `z_t` with `t < n`. -/
lemma seqDensity_congr_lt (π : Policy d T) (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) {z₁ z₂ : Fin T → ℝ} (n : ℕ)
    (h : ∀ t : Fin T, t.1 < n → z₁ t = z₂ t) :
    seqDensity π param s z₁ n = seqDensity π param s z₂ n := by
  unfold seqDensity
  refine Finset.prod_congr rfl fun t _ => ?_
  split_ifs with ht
  · rw [h t ht, histAction_congr_lt π s t (fun i hi => h i (lt_trans hi ht))]
  · rfl

lemma measurable_seqDensity (π : Policy d T)
    (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hparam_meas : ∀ t, Measurable (param t)) (n : ℕ) :
    letI := π.measSeed
    Measurable (fun p : π.Seed × (Fin T → ℝ) => seqDensity π param p.1 p.2 n) := by
  let _ := π.measSeed
  have hfac : ∀ t : Fin T, Measurable (fun p : π.Seed × (Fin T → ℝ) =>
      if t.1 < n then channelDensity (param t (histAction π p.1 p.2 t)) (p.2 t) else 1) := by
    intro t
    by_cases ht : t.1 < n
    · simp only [ht, ↓reduceIte]
      have h1 : Measurable (fun p : π.Seed × (Fin T → ℝ) => param t (histAction π p.1 p.2 t)) :=
        (hparam_meas t).comp (measurable_histAction π t)
      have h2 : Measurable (fun p : π.Seed × (Fin T → ℝ) => p.2 t) :=
        (measurable_pi_apply t).comp measurable_snd
      unfold channelDensity channelDisc
      exact (((measurable_const.add h1).pow_const 2).sub ((measurable_const.mul h1).mul h2)).sqrt.inv
    · simp only [ht, ↓reduceIte]
      exact measurable_const
  unfold seqDensity
  exact Finset.measurable_fun_prod Finset.univ fun t _ => hfac t

lemma measurable_seqDensity_z (π : Policy d T)
    (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hparam_meas : ∀ t, Measurable (param t)) (s : π.Seed) (n : ℕ) :
    Measurable (fun z : Fin T → ℝ => seqDensity π param s z n) :=
  @Measurable.of_uncurry_left π.Seed (Fin T → ℝ) ℝ π.measSeed _ _
    (fun s' z => seqDensity π param s' z n)
    (measurable_seqDensity π param hparam_meas n) s

lemma seqDensity_bounds (π : Policy d T)
    (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hparam_range : ∀ t, ∀ y ∈ UnitBall d, param t y ∈ Icc (0 : ℝ) (1 / 2))
    (s : π.Seed) {z : Fin T → ℝ} (hz : ∀ t, z t ∈ Icc (0 : ℝ) 1) (n : ℕ) :
    (2 / 3 : ℝ) ^ T ≤ seqDensity π param s z n ∧ seqDensity π param s z n ≤ (2 : ℝ) ^ T := by
  unfold seqDensity
  have hlo : ∀ t : Fin T, (2 / 3 : ℝ) ≤
      if t.1 < n then channelDensity (param t (histAction π s z t)) (z t) else 1 := by
    intro t
    split_ifs
    · have hp := hparam_range t _ (histAction_mem π s z t)
      exact (channelDensity_bounds hp.1 hp.2 (hz t).1 (hz t).2).1
    · norm_num
  have hhi : ∀ t : Fin T,
      (if t.1 < n then channelDensity (param t (histAction π s z t)) (z t) else 1) ≤ (2 : ℝ) := by
    intro t
    split_ifs
    · have hp := hparam_range t _ (histAction_mem π s z t)
      exact (channelDensity_bounds hp.1 hp.2 (hz t).1 (hz t).2).2
    · norm_num
  constructor
  · calc (2 / 3 : ℝ) ^ T = ∏ _t : Fin T, (2 / 3 : ℝ) := by
          rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
      _ ≤ ∏ t : Fin T, (if t.1 < n then channelDensity (param t (histAction π s z t)) (z t) else 1) := by
          gcongr with t _; exact hlo t
  · calc ∏ t : Fin T, (if t.1 < n then channelDensity (param t (histAction π s z t)) (z t) else 1)
        ≤ ∏ _t : Fin T, (2 : ℝ) := by
          have hind : ∀ s' : Finset (Fin T),
              ∏ t ∈ s', (if t.1 < n then channelDensity (param t (histAction π s z t)) (z t) else 1)
              ≤ ∏ _t ∈ s', (2 : ℝ) := by
            intro s'
            induction s' using Finset.induction_on with
            | empty => simp
            | @insert a s' ha ih =>
              rw [Finset.prod_insert ha, Finset.prod_insert ha]
              exact mul_le_mul (hhi a) ih
                (Finset.prod_nonneg fun t _ => le_trans (by norm_num) (hlo t))
                (by norm_num)
          exact hind Finset.univ
      _ = (2 : ℝ) ^ T := by rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin]

/-- Single-step marginalization: if `Φ` depends only on coordinates `< n`, then integrating
`Φ * seqDensity (n + 1)` equals integrating `Φ * seqDensity n`. -/
lemma integral_mul_seqDensity_succ (π : Policy d T)
    (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hparam_meas : ∀ t, Measurable (param t))
    (hparam_range : ∀ t, ∀ y ∈ UnitBall d, param t y ∈ Icc (0 : ℝ) (1 / 2))
    (s : π.Seed) {n : ℕ} (hn : n < T) {Φ : (Fin T → ℝ) → ℝ}
    (hΦ_meas : Measurable Φ) (hΦ_bdd : ∃ C, ∀ z, (∀ t, z t ∈ Icc (0 : ℝ) 1) → |Φ z| ≤ C)
    (hΦ_lt : ∀ z₁ z₂, (∀ t : Fin T, t.1 < n → z₁ t = z₂ t) → Φ z₁ = Φ z₂) :
    ∫ z, Φ z * seqDensity π param s z (n + 1) ∂(unifCube T) =
      ∫ z, Φ z * seqDensity π param s z n ∂(unifCube T) := by
  obtain ⟨C, hC⟩ := hΦ_bdd
  have hC0 : 0 ≤ C := le_trans (abs_nonneg _) (hC (fun _ => 0) fun _ => ⟨le_rfl, zero_le_one⟩)
  have hint_fn : ∀ k : ℕ, Integrable (fun z => Φ z * seqDensity π param s z k) (unifCube T) := by
    intro k
    refine Integrable.of_bound
      (hΦ_meas.mul (measurable_seqDensity_z π param hparam_meas s k)).aestronglyMeasurable
      (C * (2 : ℝ) ^ T) ?_
    filter_upwards [ae_mem_Icc_unifCube T] with z hz
    have hb := seqDensity_bounds π param hparam_range s hz k
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (le_trans (by positivity) hb.1)]
    exact mul_le_mul (hC z hz) hb.2 (le_trans (by positivity) hb.1) hC0
  let k0 : Fin T := ⟨n, hn⟩
  rw [integral_unifCube_update k0 (hint_fn (n + 1)), integral_unifCube_update k0 (hint_fn n)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
  let s_n : ℝ := param k0 (histAction π s w k0)
  have hs_n : s_n ∈ Icc (0 : ℝ) (1 / 2) := hparam_range k0 _ (histAction_mem π s w k0)
  have hlt : ∀ x : ℝ, ∀ t : Fin T, t.1 < n → Function.update w k0 x t = w t := fun x t ht =>
    Function.update_of_ne (fun h => by have hv : t.1 = n := congrArg Fin.val h; omega) x w
  have hcongr1 : ∀ x : ℝ,
      Φ (Function.update w k0 x) * seqDensity π param s (Function.update w k0 x) (n + 1) =
      (Φ w * seqDensity π param s w n) * channelDensity s_n x := by
    intro x
    rw [seqDensity_succ π param s _ hn, hΦ_lt _ w (hlt x), seqDensity_congr_lt π param s n (hlt x),
      histAction_congr_lt π s k0 (hlt x)]
    change Φ w * (seqDensity π param s w n * channelDensity s_n (Function.update w k0 x k0)) = _
    rw [Function.update_self]
    ring
  have hcongr2 : ∀ x : ℝ,
      Φ (Function.update w k0 x) * seqDensity π param s (Function.update w k0 x) n =
      Φ w * seqDensity π param s w n := fun x => by
    rw [hΦ_lt _ w (hlt x), seqDensity_congr_lt π param s n (hlt x)]
  simp_rw [hcongr1, hcongr2, integral_const_mul, integral_const]
  have h1 : ∫ x, channelDensity s_n x ∂unif01 = 1 := by
    rw [unif01, MeasureTheory.integral_Icc_eq_integral_Ioc,
      ← intervalIntegral.integral_of_le zero_le_one, integral_channelDensity_one hs_n.1 hs_n.2]
  simp [h1]

/-- Multi-step marginalization from `T` down to `k ≤ T`. -/
lemma integral_mul_seqDensity_marginal (π : Policy d T)
    (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hparam_meas : ∀ t, Measurable (param t))
    (hparam_range : ∀ t, ∀ y ∈ UnitBall d, param t y ∈ Icc (0 : ℝ) (1 / 2))
    (s : π.Seed) {k : ℕ} (hk : k ≤ T) {Φ : (Fin T → ℝ) → ℝ}
    (hΦ_meas : Measurable Φ) (hΦ_bdd : ∃ C, ∀ z, (∀ t, z t ∈ Icc (0 : ℝ) 1) → |Φ z| ≤ C)
    (hΦ_lt : ∀ z₁ z₂, (∀ t : Fin T, t.1 < k → z₁ t = z₂ t) → Φ z₁ = Φ z₂) :
    ∫ z, Φ z * seqDensity π param s z T ∂(unifCube T) =
      ∫ z, Φ z * seqDensity π param s z k ∂(unifCube T) := by
  have hgen : ∀ n : ℕ, k ≤ n → n ≤ T →
      ∫ z, Φ z * seqDensity π param s z n ∂(unifCube T) =
        ∫ z, Φ z * seqDensity π param s z k ∂(unifCube T) := by
    intro n
    induction n with
    | zero =>
      intro hkn _
      have hk0 : k = 0 := Nat.le_zero.mp hkn
      subst hk0; rfl
    | succ n ih =>
      intro hkn hnT
      by_cases heq : k = n + 1
      · subst heq; rfl
      · have hkn' : k ≤ n := Nat.le_of_lt_succ (lt_of_le_of_ne hkn heq)
        rw [integral_mul_seqDensity_succ π param hparam_meas hparam_range s hnT hΦ_meas hΦ_bdd
            (fun z₁ z₂ h => hΦ_lt z₁ z₂ (fun t ht => h t (lt_of_lt_of_le ht hkn'))),
          ih hkn' (Nat.le_of_succ_le hnT)]
  exact hgen T hk le_rfl

/-- Exact normalization `∫ seqDensity T = 1`. -/
lemma integral_seqDensity_one (π : Policy d T)
    (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hparam_meas : ∀ t, Measurable (param t))
    (hparam_range : ∀ t, ∀ y ∈ UnitBall d, param t y ∈ Icc (0 : ℝ) (1 / 2))
    (s : π.Seed) :
    ∫ z, seqDensity π param s z T ∂(unifCube T) = 1 := by
  have h := integral_mul_seqDensity_marginal π param hparam_meas hparam_range s (k := 0)
    (Nat.zero_le T) (Φ := fun _ => (1 : ℝ)) measurable_const
    ⟨1, fun _ _ => by norm_num⟩ (fun _ _ _ => rfl)
  simp [seqDensity_zero] at h
  exact h

/-- Hybrid transcript using realized channel outputs for indices `< k` and raw uniforms for `≥ k`. -/
def hybridObs (π : Policy d T) (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) (u : Fin T → ℝ) : ℕ → Fin T → ℝ
  | 0 => u
  | k + 1 =>
    let prev := hybridObs π param s u k
    if hk : k < T then
      let tk : Fin T := ⟨k, hk⟩
      let yk := histAction π s prev tk
      Function.update prev tk (channelMap (param tk yk) (u tk))
    else prev

lemma hybridObs_eq_of_ge (π : Policy d T) (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) (u : Fin T → ℝ) :
    ∀ (k : ℕ) (t : Fin T), k ≤ t.1 → hybridObs π param s u k t = u t := by
  intro k
  induction k with
  | zero => intro t _; rfl
  | succ k ih =>
    intro t ht
    unfold hybridObs
    by_cases hk : k < T
    · simp only [dite_eq_left hk]
      have hne : t ≠ ⟨k, hk⟩ := fun h => by have hv : t.1 = k := congrArg Fin.val h; omega
      rw [Function.update_of_ne hne]
      exact ih t (Nat.le_of_succ_le ht)
    · simp only [dite_eq_right hk]
      exact ih t (Nat.le_of_succ_le ht)

lemma hybridObs_congr_lt (π : Policy d T) (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) {u₁ u₂ : Fin T → ℝ} :
    ∀ (k : ℕ) (t : Fin T), t.1 < k →
      (∀ j : Fin T, j.1 ≤ t.1 → u₁ j = u₂ j) →
      hybridObs π param s u₁ k t = hybridObs π param s u₂ k t := by
  intro k
  induction k with
  | zero => intro t ht _; omega
  | succ k ih =>
    intro t ht hu
    unfold hybridObs
    by_cases hk : k < T
    · simp only [dite_eq_left hk]
      by_cases htk : t = ⟨k, hk⟩
      · subst htk
        simp only [Function.update_self]
        have hprev : ∀ j : Fin T, j.1 < k →
            hybridObs π param s u₁ k j = hybridObs π param s u₂ k j :=
          fun j hj => ih j hj (fun l hl => hu l (le_of_lt (lt_of_le_of_lt hl hj)))
        rw [histAction_congr_lt π s ⟨k, hk⟩ hprev, hu ⟨k, hk⟩ le_rfl]
      · rw [Function.update_of_ne htk, Function.update_of_ne htk]
        have hlt : t.1 < k := by
          have : t.1 ≠ k := fun h => htk (Fin.ext h)
          omega
        exact ih t hlt hu
    · simp only [dite_eq_right hk]
      have hlt : t.1 < k := lt_of_lt_of_le t.2 (Nat.le_of_not_lt hk)
      exact ih t hlt hu

lemma hybridObs_eq_playObs (π : Policy d T) (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (s : π.Seed) (u : Fin T → ℝ) :
    hybridObs π param s u T =
      playObs π (fun t y => channelMap (param t y) (u t)) s := by
  let f : Fin T → EuclideanSpace ℝ (Fin d) → ℝ := fun t y => channelMap (param t y) (u t)
  have hprefix : ∀ (k : ℕ) (hk : k ≤ T) (t : Fin T), t.1 < k →
      hybridObs π param s u k t = playObs π f s t := by
    intro k
    induction k with
    | zero => intro _ t ht; omega
    | succ k ih =>
      intro hk t ht
      have hkT : k < T := hk
      unfold hybridObs
      simp only [dite_eq_left hkT]
      by_cases htk : t = ⟨k, hkT⟩
      · subst htk
        simp only [Function.update_self]
        have hlt : ∀ j : Fin T, j.1 < k → hybridObs π param s u k j = playObs π f s j :=
          fun j hj => ih (Nat.le_of_succ_le hk) j hj
        rw [histAction_congr_lt π s ⟨k, hkT⟩ hlt, histAction_playObs, playObs_eq]
      · rw [Function.update_of_ne htk]
        have hlt : t.1 < k := by
          have : t.1 ≠ k := fun h => htk (Fin.ext h)
          omega
        exact ih (Nat.le_of_succ_le hk) t hlt
  funext t
  exact hprefix T le_rfl t t.2

lemma measurable_hybridObs (π : Policy d T) (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hparam_meas : ∀ t, Measurable (param t)) (s : π.Seed) :
    ∀ k : ℕ, Measurable (fun u : Fin T → ℝ => hybridObs π param s u k) := by
  let _ := π.measSeed
  intro k
  induction k with
  | zero => exact measurable_id
  | succ k ih =>
    unfold hybridObs
    by_cases hk : k < T
    · simp only [dite_eq_left hk]
      rw [measurable_pi_iff]
      intro j
      by_cases hjk : j = ⟨k, hk⟩
      · subst hjk
        simp only [Function.update_self]
        have hy : Measurable (fun u => histAction π s (hybridObs π param s u k) ⟨k, hk⟩) :=
          (measurable_histAction π ⟨k, hk⟩).comp ((measurable_const (a := s)).prodMk ih)
        have hp : Measurable (fun u => param ⟨k, hk⟩ (histAction π s (hybridObs π param s u k) ⟨k, hk⟩)) :=
          (hparam_meas ⟨k, hk⟩).comp hy
        have hu : Measurable (fun u : Fin T → ℝ => u ⟨k, hk⟩) := measurable_pi_apply _
        unfold channelMap
        exact hu.add ((hp.mul hu).mul (measurable_const.sub hu))
      · simp only [Function.update_of_ne hjk]
        exact (measurable_pi_apply j).comp ih
    · simp only [dite_eq_right hk]
      exact ih

lemma hybridObs_mem_Icc (π : Policy d T) (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hparam_range : ∀ t, ∀ y ∈ UnitBall d, param t y ∈ Icc (0 : ℝ) (1 / 2))
    (s : π.Seed) {u : Fin T → ℝ} (hu : ∀ t, u t ∈ Icc (0 : ℝ) 1) :
    ∀ k t, hybridObs π param s u k t ∈ Icc (0 : ℝ) 1 := by
  intro k
  induction k with
  | zero => exact hu
  | succ k ih =>
    intro t
    unfold hybridObs
    by_cases hk : k < T
    · simp only [dite_eq_left hk]
      by_cases htk : t = ⟨k, hk⟩
      · subst htk
        simp only [Function.update_self]
        have hp := hparam_range ⟨k, hk⟩ _ (histAction_mem π s (hybridObs π param s u k) ⟨k, hk⟩)
        exact channelMap_mem_Icc hp.1 hp.2 (hu ⟨k, hk⟩).1 (hu ⟨k, hk⟩).2
      · rw [Function.update_of_ne htk]
        exact ih t
    · simp only [dite_eq_right hk]
      exact ih t

/-- Exact pushforward identity from realized uniforms `u ~ unifCube T` to transcript density
`seqDensity T`. -/
lemma integral_playObs_eq_seqDensity (π : Policy d T)
    (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hparam_meas : ∀ t, Measurable (param t))
    (hparam_range : ∀ t, ∀ y ∈ UnitBall d, param t y ∈ Icc (0 : ℝ) (1 / 2))
    (s : π.Seed) {Φ : (Fin T → ℝ) → ℝ}
    (hΦ_meas : Measurable Φ) (hΦ_bdd : ∃ C, ∀ z, (∀ t, z t ∈ Icc (0 : ℝ) 1) → |Φ z| ≤ C) :
    ∫ u, Φ (playObs π (fun t y => channelMap (param t y) (u t)) s) ∂(unifCube T) =
      ∫ z, Φ z * seqDensity π param s z T ∂(unifCube T) := by
  have hgen : ∀ (k : ℕ) (hk : k ≤ T) (Ψ : (Fin T → ℝ) → ℝ),
      Measurable Ψ → (∃ B, ∀ z, (∀ t, z t ∈ Icc (0 : ℝ) 1) → |Ψ z| ≤ B) →
      ∫ u, Ψ (hybridObs π param s u k) ∂(unifCube T) =
        ∫ z, Ψ z * seqDensity π param s z k ∂(unifCube T) := by
    intro k
    induction k with
    | zero =>
      intro _ Ψ _ _
      simp [hybridObs, seqDensity_zero]
    | succ k ih =>
      intro hk Ψ hΨ_meas hΨ_bdd
      obtain ⟨B, hB⟩ := hΨ_bdd
      have hB0 : 0 ≤ B := le_trans (abs_nonneg _) (hB (fun _ => 0) fun _ => ⟨le_rfl, zero_le_one⟩)
      have hkT : k < T := hk
      let tk : Fin T := ⟨k, hkT⟩
      let Ψ' : (Fin T → ℝ) → ℝ := fun w =>
        ∫ x, Ψ (Function.update w tk x) *
          channelDensity (param tk (histAction π s w tk)) x ∂unif01
      have hΨ'_meas : Measurable Ψ' := by
        let _ := π.measSeed
        have hupd : Measurable (fun p : (Fin T → ℝ) × ℝ => Function.update p.1 tk p.2) := by
          rw [measurable_pi_iff]
          intro j
          by_cases hjk : j = tk
          · subst hjk; simp only [Function.update_self]; exact measurable_snd
          · simp only [Function.update_of_ne hjk]; exact (measurable_pi_apply j).comp measurable_fst
        have h1 : Measurable (fun p : (Fin T → ℝ) × ℝ => Ψ (Function.update p.1 tk p.2)) :=
          hΨ_meas.comp hupd
        have hpar : Measurable (fun p : (Fin T → ℝ) × ℝ => param tk (histAction π s p.1 tk)) :=
          (hparam_meas tk).comp
            ((measurable_histAction π tk).comp ((measurable_const (a := s)).prodMk measurable_fst))
        have h2 : Measurable (fun p : (Fin T → ℝ) × ℝ =>
            channelDensity (param tk (histAction π s p.1 tk)) p.2) := by
          unfold channelDensity channelDisc
          exact (((measurable_const.add hpar).pow_const 2).sub
            ((measurable_const.mul hpar).mul measurable_snd)).sqrt.inv
        exact (h1.mul h2).stronglyMeasurable.integral_prod_right'.measurable
      have hΨ'_bdd : ∃ B', ∀ w, (∀ t, w t ∈ Icc (0 : ℝ) 1) → |Ψ' w| ≤ B' := by
        refine ⟨2 * B, fun w hw => ?_⟩
        unfold Ψ'
        have hp := hparam_range tk _ (histAction_mem π s w tk)
        have hupd_m : Measurable (fun x : ℝ => Function.update w tk x) := by
          rw [measurable_pi_iff]
          intro j
          by_cases hjk : j = tk
          · subst hjk; simp only [Function.update_self]; exact measurable_id
          · simp only [Function.update_of_ne hjk]; exact measurable_const
        have hd_m : Measurable (channelDensity (param tk (histAction π s w tk))) := by
          unfold channelDensity channelDisc; fun_prop
        have hae_bd : ∀ᵐ x ∂unif01,
            |Ψ (Function.update w tk x) * channelDensity (param tk (histAction π s w tk)) x| ≤ 2 * B := by
          rw [unif01, ae_restrict_iff' measurableSet_Icc]
          refine Filter.Eventually.of_forall fun x hx => ?_
          rw [abs_mul]
          have hd := channelDensity_bounds hp.1 hp.2 hx.1 hx.2
          rw [abs_of_nonneg (le_trans (by norm_num) hd.1)]
          have hΨx : |Ψ (Function.update w tk x)| ≤ B := hB _ fun j => by
            by_cases hjk : j = tk
            · subst hjk; simpa [Function.update_self] using hx
            · rw [Function.update_of_ne hjk]; exact hw j
          nlinarith
        have hint_abs : Integrable (fun x =>
            |Ψ (Function.update w tk x) * channelDensity (param tk (histAction π s w tk)) x|) unif01 := by
          refine Integrable.of_bound
            (continuous_abs.measurable.comp ((hΨ_meas.comp hupd_m).mul hd_m)).aestronglyMeasurable (2 * B) ?_
          filter_upwards [hae_bd] with x hx
          rwa [Real.norm_eq_abs, abs_abs]
        calc |∫ x, Ψ (Function.update w tk x) *
                channelDensity (param tk (histAction π s w tk)) x ∂unif01|
            ≤ ∫ x, |Ψ (Function.update w tk x) *
                channelDensity (param tk (histAction π s w tk)) x| ∂unif01 :=
              abs_integral_le_integral_abs
          _ ≤ ∫ _ : ℝ, (2 * B) ∂unif01 := integral_mono_ae hint_abs (integrable_const _) hae_bd
          _ = 2 * B := by simp
      have hint_lhs : Integrable (fun u => Ψ (hybridObs π param s u (k + 1))) (unifCube T) := by
        refine Integrable.of_bound
          (hΨ_meas.comp (measurable_hybridObs π param hparam_meas s (k + 1))).aestronglyMeasurable B ?_
        filter_upwards [ae_mem_Icc_unifCube T] with u hu
        rw [Real.norm_eq_abs]
        exact hB _ (hybridObs_mem_Icc π param hparam_range s hu (k + 1))
      have hint_mid : Integrable (fun u => Ψ' (hybridObs π param s u k)) (unifCube T) := by
        obtain ⟨B', hB'⟩ := hΨ'_bdd
        refine Integrable.of_bound
          (hΨ'_meas.comp (measurable_hybridObs π param hparam_meas s k)).aestronglyMeasurable B' ?_
        filter_upwards [ae_mem_Icc_unifCube T] with u hu
        rw [Real.norm_eq_abs]
        exact hB' _ (hybridObs_mem_Icc π param hparam_range s hu k)
      have hstep1 : ∫ u, Ψ (hybridObs π param s u (k + 1)) ∂(unifCube T) =
          ∫ u, Ψ' (hybridObs π param s u k) ∂(unifCube T) := by
        rw [integral_unifCube_update tk hint_lhs, integral_unifCube_update tk hint_mid]
        refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
        let w0 : Fin T → ℝ := hybridObs π param s u k
        have hw_eq : ∀ x : ℝ, ∀ j : Fin T, j ≠ tk →
            hybridObs π param s (Function.update u tk x) k j = w0 j := by
          intro x j hj
          by_cases hjk : j.1 < k
          · exact hybridObs_congr_lt π param s k j hjk fun l hl =>
              Function.update_of_ne (fun h => by have hv : l.1 = k := congrArg Fin.val h; omega) x u
          · dsimp only [w0]
            rw [hybridObs_eq_of_ge π param s _ k j (Nat.le_of_not_lt hjk),
              hybridObs_eq_of_ge π param s u k j (Nat.le_of_not_lt hjk),
              Function.update_of_ne hj]
        have hy_eq : ∀ x : ℝ,
            histAction π s (hybridObs π param s (Function.update u tk x) k) tk =
            histAction π s w0 tk := fun x =>
          histAction_congr_lt π s tk fun j hj => hw_eq x j (fun h => by
            have hv : j.1 = k := congrArg Fin.val h; omega)
        have hΨ'_const : ∀ x : ℝ, Ψ' (hybridObs π param s (Function.update u tk x) k) = Ψ' w0 := by
          intro x
          unfold Ψ'
          rw [hy_eq x]
          refine integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)
          have hfn : Function.update (hybridObs π param s (Function.update u tk x) k) tk y =
              Function.update w0 tk y := by
            funext j
            by_cases hjk : j = tk
            · subst hjk; simp [Function.update_self]
            · rw [Function.update_of_ne hjk, Function.update_of_ne hjk, hw_eq x j hjk]
          dsimp only
          rw [hfn]
        simp_rw [hΨ'_const, integral_const]
        simp only [Measure.real, measure_univ, ENNReal.toReal_one, one_smul]
        have hlhs_eq : ∀ x : ℝ,
            Ψ (hybridObs π param s (Function.update u tk x) (k + 1)) =
            Ψ (Function.update w0 tk (channelMap (param tk (histAction π s w0 tk)) x)) := by
          intro x
          congr 1
          funext j
          unfold hybridObs
          simp only [dite_eq_left hkT]
          by_cases hjk : j = tk
          · subst hjk
            change Function.update (hybridObs π param s (Function.update u tk x) k) tk
                (channelMap (param tk (histAction π s (hybridObs π param s (Function.update u tk x) k) tk))
                  (Function.update u tk x tk)) tk =
              Function.update w0 tk (channelMap (param tk (histAction π s w0 tk)) x) tk
            rw [Function.update_self, Function.update_self, Function.update_self, hy_eq x]
          · rw [Function.update_of_ne hjk, Function.update_of_ne hjk]
            exact hw_eq x j hjk
        simp_rw [hlhs_eq]
        have hp := hparam_range tk _ (histAction_mem π s w0 tk)
        have hupd_meas : Measurable (fun y : ℝ => Ψ (Function.update w0 tk y)) := by
          refine hΨ_meas.comp ?_
          rw [measurable_pi_iff]
          intro j
          by_cases hjk : j = tk
          · subst hjk; simp only [Function.update_self]; exact measurable_id
          · simp only [Function.update_of_ne hjk]; exact measurable_const
        exact integral_comp_channelMap hp.1 hp.2 hupd_meas
      have hstep2 := ih (Nat.le_of_succ_le hk) Ψ' hΨ'_meas hΨ'_bdd
      have hint_rhs1 : Integrable (fun z => Ψ' z * seqDensity π param s z k) (unifCube T) := by
        obtain ⟨B', hB'⟩ := hΨ'_bdd
        have hB'0 : 0 ≤ B' := le_trans (abs_nonneg _) (hB' (fun _ => 0) fun _ => ⟨le_rfl, zero_le_one⟩)
        refine Integrable.of_bound
          (hΨ'_meas.mul (measurable_seqDensity_z π param hparam_meas s k)).aestronglyMeasurable
          (B' * (2 : ℝ) ^ T) ?_
        filter_upwards [ae_mem_Icc_unifCube T] with z hz
        have hb := seqDensity_bounds π param hparam_range s hz k
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (le_trans (by positivity) hb.1)]
        exact mul_le_mul (hB' z hz) hb.2 (le_trans (by positivity) hb.1) hB'0
      have hint_rhs2 : Integrable (fun z => Ψ z * seqDensity π param s z (k + 1)) (unifCube T) := by
        refine Integrable.of_bound
          (hΨ_meas.mul (measurable_seqDensity_z π param hparam_meas s (k + 1))).aestronglyMeasurable
          (B * (2 : ℝ) ^ T) ?_
        filter_upwards [ae_mem_Icc_unifCube T] with z hz
        have hb := seqDensity_bounds π param hparam_range s hz (k + 1)
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (le_trans (by positivity) hb.1)]
        exact mul_le_mul (hB z hz) hb.2 (le_trans (by positivity) hb.1) hB0
      have hstep3 : ∫ z, Ψ' z * seqDensity π param s z k ∂(unifCube T) =
          ∫ z, Ψ z * seqDensity π param s z (k + 1) ∂(unifCube T) := by
        rw [integral_unifCube_update tk hint_rhs1, integral_unifCube_update tk hint_rhs2]
        refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
        have hlt : ∀ x : ℝ, ∀ t : Fin T, t.1 < k → Function.update w tk x t = w t := fun x t ht =>
          Function.update_of_ne (fun h => by have hv : t.1 = k := congrArg Fin.val h; omega) x w
        have hleft_const : ∀ x : ℝ,
            Ψ' (Function.update w tk x) * seqDensity π param s (Function.update w tk x) k =
            Ψ' w * seqDensity π param s w k := by
          intro x
          rw [seqDensity_congr_lt π param s k (hlt x)]
          congr 1
          unfold Ψ'
          rw [histAction_congr_lt π s tk (hlt x)]
          refine integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)
          dsimp only
          rw [Function.update_idem]
        simp_rw [hleft_const, integral_const]
        simp only [Measure.real, measure_univ, ENNReal.toReal_one, one_smul]
        unfold Ψ'
        rw [← integral_mul_const]
        refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
        dsimp only
        rw [seqDensity_succ π param s _ hkT, seqDensity_congr_lt π param s k (hlt x),
          histAction_congr_lt π s tk (hlt x)]
        change Ψ (Function.update w tk x) * channelDensity (param tk (histAction π s w tk)) x *
            seqDensity π param s w k =
          Ψ (Function.update w tk x) * (seqDensity π param s w k *
            channelDensity (param tk (histAction π s w tk)) (Function.update w tk x tk))
        rw [Function.update_self]
        ring
      rw [hstep1, hstep2, hstep3]
  have heq := hgen T le_rfl Φ hΦ_meas hΦ_bdd
  simpa [hybridObs_eq_playObs] using heq

/-- Static regret expectation identity (Eq. (15)/(16)):
`∫ u, γ ∑_t u_t (1 - u_t) F_t(Y_t) ∂unifCube = (γ / 6) ∑_t ∫ z, F_t(histAction z t) * seqDensity T`. -/
lemma integral_regret_eq_sixth_sum (π : Policy d T)
    (F : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) (γ : ℝ)
    (hF_meas : ∀ t, Measurable (F t))
    (hF_range : ∀ t, ∀ y ∈ UnitBall d, 0 ≤ F t y ∧ γ * F t y ∈ Icc (0 : ℝ) (1 / 2))
    (hF_bdd : ∃ M, ∀ t, ∀ y ∈ UnitBall d, F t y ≤ M)
    (s : π.Seed) :
    ∫ u, (γ * ∑ t : Fin T, u t * (1 - u t) *
        F t (playAction π (fun k y => channelMap (γ * F k y) (u k)) s t)) ∂(unifCube T) =
      (γ / 6) * ∑ t : Fin T, ∫ z, F t (histAction π s z t) *
        seqDensity π (fun k y => γ * F k y) s z T ∂(unifCube T) := by
  obtain ⟨M, hM⟩ := hF_bdd
  set M' := max M 0
  have hM' : ∀ t, ∀ y ∈ UnitBall d, F t y ≤ M' := fun t y hy => le_trans (hM t y hy) (le_max_left _ _)
  let param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ := fun k y => γ * F k y
  have hparam_meas : ∀ t, Measurable (param t) := fun t => measurable_const.mul (hF_meas t)
  have hparam_range : ∀ t, ∀ y ∈ UnitBall d, param t y ∈ Icc (0 : ℝ) (1 / 2) :=
    fun t y hy => (hF_range t y hy).2
  let f : (Fin T → ℝ) → Fin T → EuclideanSpace ℝ (Fin d) → ℝ :=
    fun u k y => channelMap (param k y) (u k)
  have hf_joint : ∀ k : Fin T,
      Measurable (fun p : (Fin T → ℝ) × EuclideanSpace ℝ (Fin d) => f p.1 k p.2) := by
    intro k
    have h1 : Measurable (fun p : (Fin T → ℝ) × EuclideanSpace ℝ (Fin d) => p.1 k) :=
      (measurable_pi_apply k).comp measurable_fst
    have h2 : Measurable (fun p : (Fin T → ℝ) × EuclideanSpace ℝ (Fin d) => param k p.2) :=
      (hparam_meas k).comp measurable_snd
    unfold f channelMap
    exact h1.add ((h2.mul h1).mul (measurable_const.sub h1))
  have hact_meas : ∀ t : Fin T, Measurable (fun u : Fin T → ℝ => playAction π (f u) s t) := by
    let _ := π.measSeed
    intro t
    exact (measurable_playAction_joint π f hf_joint t).comp
      ((measurable_const (a := s)).prodMk measurable_id)
  have hint_term : ∀ t : Fin T,
      Integrable (fun u : Fin T → ℝ => u t * (1 - u t) * F t (playAction π (f u) s t)) (unifCube T) := by
    intro t
    have hm : Measurable (fun u : Fin T → ℝ => u t * (1 - u t) * F t (playAction π (f u) s t)) :=
      ((measurable_pi_apply t).mul (measurable_const.sub (measurable_pi_apply t))).mul
        ((hF_meas t).comp (hact_meas t))
    refine Integrable.of_bound hm.aestronglyMeasurable M' ?_
    filter_upwards [ae_mem_Icc_unifCube T] with u hu
    have ht0 : 0 ≤ u t := (hu t).1
    have ht1 : u t ≤ 1 := (hu t).2
    have hprod : 0 ≤ u t * (1 - u t) ∧ u t * (1 - u t) ≤ 1 := ⟨by nlinarith, by nlinarith⟩
    have hFy := hF_range t _ (playAction_mem π (f u) s t)
    have hFyle := hM' t _ (playAction_mem π (f u) s t)
    rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg hprod.1 hFy.1)]
    nlinarith
  rw [integral_const_mul, integral_finsetSum _ (fun t _ => hint_term t)]
  have hdiv : γ * ∑ t : Fin T, ∫ u, u t * (1 - u t) * F t (playAction π (f u) s t) ∂(unifCube T) =
      (γ / 6) * ∑ t : Fin T, 6 * ∫ u, u t * (1 - u t) * F t (playAction π (f u) s t) ∂(unifCube T) := by
    rw [← Finset.mul_sum]; ring
  rw [hdiv]
  congr 1
  refine Finset.sum_congr rfl fun t _ => ?_
  have hact_indep : ∀ (u : Fin T → ℝ) (x : ℝ),
      playAction π (f (Function.update u t x)) s t = playAction π (f u) s t := by
    intro u x
    rw [← histAction_playObs, ← histAction_playObs]
    refine histAction_congr_lt π s t fun j hj => ?_
    rw [← hybridObs_eq_playObs, ← hybridObs_eq_playObs]
    refine hybridObs_congr_lt π param s T j j.2 fun l hl =>
      Function.update_of_ne (fun h => by subst h; omega) x u
  have hstep : ∫ u, u t * (1 - u t) * F t (playAction π (f u) s t) ∂(unifCube T) =
      (1 / 6 : ℝ) * ∫ u, F t (playAction π (f u) s t) ∂(unifCube T) := by
    have hint_F : Integrable (fun u : Fin T → ℝ => F t (playAction π (f u) s t)) (unifCube T) := by
      refine Integrable.of_bound ((hF_meas t).comp (hact_meas t)).aestronglyMeasurable M' ?_
      filter_upwards with u
      rw [Real.norm_eq_abs, abs_of_nonneg (hF_range t _ (playAction_mem π (f u) s t)).1]
      exact hM' t _ (playAction_mem π (f u) s t)
    rw [integral_unifCube_update t (hint_term t), integral_unifCube_update t hint_F,
      ← integral_const_mul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun u => ?_)
    have h1 : ∀ x : ℝ, Function.update u t x t * (1 - Function.update u t x t) *
        F t (playAction π (f (Function.update u t x)) s t) =
        (x * (1 - x)) * F t (playAction π (f u) s t) := fun x => by
      rw [Function.update_self, hact_indep u x]
    have h2 : ∀ x : ℝ, F t (playAction π (f (Function.update u t x)) s t) =
        F t (playAction π (f u) s t) := fun x => by rw [hact_indep u x]
    simp_rw [h1, h2, integral_mul_const, integral_mul_one_sub_unif01, integral_const]
    simp only [Measure.real, measure_univ, ENNReal.toReal_one, one_smul]
  rw [hstep]
  have hpush : ∫ u, F t (playAction π (f u) s t) ∂(unifCube T) =
      ∫ z, F t (histAction π s z t) * seqDensity π param s z T ∂(unifCube T) := by
    have heq : (fun u : Fin T → ℝ => F t (playAction π (f u) s t)) =
        fun u => F t (histAction π s (playObs π (f u) s) t) := by
      funext u; rw [histAction_playObs]
    rw [heq]
    let _ := π.measSeed
    have hΦ_meas : Measurable (fun z : Fin T → ℝ => F t (histAction π s z t)) :=
      (hF_meas t).comp ((measurable_histAction π t).comp ((measurable_const (a := s)).prodMk measurable_id))
    exact integral_playObs_eq_seqDensity π param hparam_meas hparam_range s hΦ_meas
      ⟨M', fun z _ => by
        rw [abs_of_nonneg (hF_range t _ (histAction_mem π s z t)).1]
        exact hM' t _ (histAction_mem π s z t)⟩
  rw [hpush]
  ring

/-- Exact KL Chain Rule (Eq. (18)):
`KL(seqDensity₁ n || seqDensity₂ n) = ∑_{t < n} ∫ z, seqDensity₁ n * channelKL(param₁ t Y_t, param₂ t Y_t)`. -/
lemma kl_seqDensity_eq_sum (π : Policy d T)
    (param₁ param₂ : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (h1_meas : ∀ t, Measurable (param₁ t)) (h2_meas : ∀ t, Measurable (param₂ t))
    (h1_range : ∀ t, ∀ y ∈ UnitBall d, param₁ t y ∈ Icc (0 : ℝ) (1 / 2))
    (h2_range : ∀ t, ∀ y ∈ UnitBall d, param₂ t y ∈ Icc (0 : ℝ) (1 / 2))
    (s : π.Seed) (n : ℕ) (hn : n ≤ T) :
    ∫ z, seqDensity π param₁ s z n *
        Real.log (seqDensity π param₁ s z n / seqDensity π param₂ s z n) ∂(unifCube T) =
      ∑ t : Fin T, if t.1 < n then
        ∫ z, seqDensity π param₁ s z n *
          channelKL (param₁ t (histAction π s z t)) (param₂ t (histAction π s z t)) ∂(unifCube T)
      else 0 := by
  let _ := π.measSeed
  have hkl_meas : ∀ t : Fin T, Measurable (fun z : Fin T → ℝ =>
      channelKL (param₁ t (histAction π s z t)) (param₂ t (histAction π s z t))) := by
    intro t
    have hp1 : Measurable (fun p : (Fin T → ℝ) × ℝ => param₁ t (histAction π s p.1 t)) :=
      (h1_meas t).comp ((measurable_histAction π t).comp ((measurable_const (a := s)).prodMk measurable_fst))
    have hp2 : Measurable (fun p : (Fin T → ℝ) × ℝ => param₂ t (histAction π s p.1 t)) :=
      (h2_meas t).comp ((measurable_histAction π t).comp ((measurable_const (a := s)).prodMk measurable_fst))
    have hd1 : Measurable (fun p : (Fin T → ℝ) × ℝ => channelDensity (param₁ t (histAction π s p.1 t)) p.2) := by
      unfold channelDensity channelDisc
      exact (((measurable_const.add hp1).pow_const 2).sub
        ((measurable_const.mul hp1).mul measurable_snd)).sqrt.inv
    have hd2 : Measurable (fun p : (Fin T → ℝ) × ℝ => channelDensity (param₂ t (histAction π s p.1 t)) p.2) := by
      unfold channelDensity channelDisc
      exact (((measurable_const.add hp2).pow_const 2).sub
        ((measurable_const.mul hp2).mul measurable_snd)).sqrt.inv
    exact (hd1.mul (hd1.div hd2).log).stronglyMeasurable.integral_prod_right'.measurable
  have hkl_bdd : ∀ t : Fin T, ∀ z,
      |channelKL (param₁ t (histAction π s z t)) (param₂ t (histAction π s z t))| ≤ 54 := by
    intro t z
    have h1 := h1_range t _ (histAction_mem π s z t)
    have h2 := h2_range t _ (histAction_mem π s z t)
    have hle := channelKL_le h1.1 h1.2 h2.1 h2.2
    have hnn := channelKL_nonneg h1.1 h1.2 h2.1 h2.2
    rw [abs_of_nonneg hnn]
    have hdiff : (param₁ t (histAction π s z t) - param₂ t (histAction π s z t)) ^ 2 ≤ 1 := by
      have habs : |param₁ t (histAction π s z t) - param₂ t (histAction π s z t)| ≤ 1 := by
        rw [abs_le]; constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]
      rw [← sq_abs]
      nlinarith [abs_nonneg (param₁ t (histAction π s z t) - param₂ t (histAction π s z t))]
    nlinarith
  induction n with
  | zero =>
    simp [seqDensity_zero]
  | succ n ih =>
    have hnT : n < T := hn
    let tn : Fin T := ⟨n, hnT⟩
    have hae_split : ∀ᵐ z ∂(unifCube T),
        seqDensity π param₁ s z (n + 1) *
          Real.log (seqDensity π param₁ s z (n + 1) / seqDensity π param₂ s z (n + 1)) =
        seqDensity π param₁ s z (n + 1) *
          Real.log (seqDensity π param₁ s z n / seqDensity π param₂ s z n) +
        seqDensity π param₁ s z (n + 1) *
          Real.log (channelDensity (param₁ tn (histAction π s z tn)) (z tn) /
            channelDensity (param₂ tn (histAction π s z tn)) (z tn)) := by
      filter_upwards [ae_mem_Icc_unifCube T] with z hz
      rw [seqDensity_succ π param₁ s z hnT, seqDensity_succ π param₂ s z hnT]
      have hp1 := (seqDensity_bounds π param₁ h1_range s hz n).1
      have hp2 := (seqDensity_bounds π param₂ h2_range s hz n).1
      have hd1 := (channelDensity_bounds (h1_range tn _ (histAction_mem π s z tn)).1
        (h1_range tn _ (histAction_mem π s z tn)).2 (hz tn).1 (hz tn).2).1
      have hd2 := (channelDensity_bounds (h2_range tn _ (histAction_mem π s z tn)).1
        (h2_range tn _ (histAction_mem π s z tn)).2 (hz tn).1 (hz tn).2).1
      have hdiv_eq : (seqDensity π param₁ s z n *
          channelDensity (param₁ tn (histAction π s z tn)) (z tn)) /
          (seqDensity π param₂ s z n *
          channelDensity (param₂ tn (histAction π s z tn)) (z tn)) =
          (seqDensity π param₁ s z n / seqDensity π param₂ s z n) *
          (channelDensity (param₁ tn (histAction π s z tn)) (z tn) /
            channelDensity (param₂ tn (histAction π s z tn)) (z tn)) := by ring
      rw [hdiv_eq, Real.log_mul (div_pos (lt_of_lt_of_le (by positivity) hp1)
          (lt_of_lt_of_le (by positivity) hp2)).ne'
        (div_pos (lt_of_lt_of_le (by norm_num) hd1) (lt_of_lt_of_le (by norm_num) hd2)).ne']
      ring
    have hint1 : Integrable (fun z => seqDensity π param₁ s z (n + 1) *
        Real.log (seqDensity π param₁ s z n / seqDensity π param₂ s z n)) (unifCube T) := by
      have hm : Measurable (fun z => seqDensity π param₁ s z (n + 1) *
          Real.log (seqDensity π param₁ s z n / seqDensity π param₂ s z n)) :=
        (measurable_seqDensity_z π param₁ h1_meas s (n + 1)).mul
          ((measurable_seqDensity_z π param₁ h1_meas s n).div
            (measurable_seqDensity_z π param₂ h2_meas s n)).log
      refine Integrable.of_bound hm.aestronglyMeasurable
        ((2 : ℝ) ^ T * (T * Real.log 3 + 1)) ?_
      filter_upwards [ae_mem_Icc_unifCube T] with z hz
      have hb1 := seqDensity_bounds π param₁ h1_range s hz (n + 1)
      have hb1n := seqDensity_bounds π param₁ h1_range s hz n
      have hb2n := seqDensity_bounds π param₂ h2_range s hz n
      have hrat_lo : (1 / 3 : ℝ) ^ T ≤ seqDensity π param₁ s z n / seqDensity π param₂ s z n := by
        rw [le_div_iff₀ (lt_of_lt_of_le (by positivity) hb2n.1)]
        have : (1 / 3 : ℝ) ^ T * (2 : ℝ) ^ T = (2 / 3 : ℝ) ^ T := by rw [← mul_pow]; norm_num
        calc (1 / 3 : ℝ) ^ T * seqDensity π param₂ s z n
            ≤ (1 / 3 : ℝ) ^ T * (2 : ℝ) ^ T := mul_le_mul_of_nonneg_left hb2n.2 (by positivity)
          _ = (2 / 3 : ℝ) ^ T := this
          _ ≤ seqDensity π param₁ s z n := hb1n.1
      have hrat_hi : seqDensity π param₁ s z n / seqDensity π param₂ s z n ≤ (3 : ℝ) ^ T := by
        rw [div_le_iff₀ (lt_of_lt_of_le (by positivity) hb2n.1)]
        have : (3 : ℝ) ^ T * (2 / 3 : ℝ) ^ T = (2 : ℝ) ^ T := by rw [← mul_pow]; norm_num
        calc seqDensity π param₁ s z n ≤ (2 : ℝ) ^ T := hb1n.2
          _ = (3 : ℝ) ^ T * (2 / 3 : ℝ) ^ T := this.symm
          _ ≤ (3 : ℝ) ^ T * seqDensity π param₂ s z n := mul_le_mul_of_nonneg_left hb2n.1 (by positivity)
      have habs_log : |Real.log (seqDensity π param₁ s z n / seqDensity π param₂ s z n)| ≤
          T * Real.log 3 + 1 := by
        rw [abs_le]
        constructor
        · have h1 := Real.log_le_log (by positivity) hrat_lo
          rw [Real.log_pow, one_div, Real.log_inv] at h1; linarith
        · have h2 := Real.log_le_log (div_pos (lt_of_lt_of_le (by positivity) hb1n.1)
            (lt_of_lt_of_le (by positivity) hb2n.1)) hrat_hi
          rw [Real.log_pow] at h2; linarith
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (le_trans (by positivity) hb1.1)]
      exact mul_le_mul hb1.2 habs_log (abs_nonneg _) (by positivity)
    have hint2 : Integrable (fun z => seqDensity π param₁ s z (n + 1) *
        Real.log (channelDensity (param₁ tn (histAction π s z tn)) (z tn) /
          channelDensity (param₂ tn (histAction π s z tn)) (z tn))) (unifCube T) := by
      have hp1 : Measurable (fun z => param₁ tn (histAction π s z tn)) :=
        (h1_meas tn).comp ((measurable_histAction π tn).comp ((measurable_const (a := s)).prodMk measurable_id))
      have hp2 : Measurable (fun z => param₂ tn (histAction π s z tn)) :=
        (h2_meas tn).comp ((measurable_histAction π tn).comp ((measurable_const (a := s)).prodMk measurable_id))
      have hd1 : Measurable (fun z => channelDensity (param₁ tn (histAction π s z tn)) (z tn)) := by
        unfold channelDensity channelDisc
        exact (((measurable_const.add hp1).pow_const 2).sub
          ((measurable_const.mul hp1).mul (measurable_pi_apply tn))).sqrt.inv
      have hd2 : Measurable (fun z => channelDensity (param₂ tn (histAction π s z tn)) (z tn)) := by
        unfold channelDensity channelDisc
        exact (((measurable_const.add hp2).pow_const 2).sub
          ((measurable_const.mul hp2).mul (measurable_pi_apply tn))).sqrt.inv
      refine Integrable.of_bound
        ((measurable_seqDensity_z π param₁ h1_meas s (n + 1)).mul (hd1.div hd2).log).aestronglyMeasurable
        ((2 : ℝ) ^ T * (Real.log 3 + 1)) ?_
      filter_upwards [ae_mem_Icc_unifCube T] with z hz
      have hb1 := seqDensity_bounds π param₁ h1_range s hz (n + 1)
      have h1 := channelDensity_bounds (h1_range tn _ (histAction_mem π s z tn)).1
        (h1_range tn _ (histAction_mem π s z tn)).2 (hz tn).1 (hz tn).2
      have h2 := channelDensity_bounds (h2_range tn _ (histAction_mem π s z tn)).1
        (h2_range tn _ (histAction_mem π s z tn)).2 (hz tn).1 (hz tn).2
      have hlo : (1 / 3 : ℝ) ≤ channelDensity (param₁ tn (histAction π s z tn)) (z tn) /
          channelDensity (param₂ tn (histAction π s z tn)) (z tn) := by
        rw [le_div_iff₀ (by linarith)]; linarith
      have hhi : channelDensity (param₁ tn (histAction π s z tn)) (z tn) /
          channelDensity (param₂ tn (histAction π s z tn)) (z tn) ≤ 3 := by
        rw [div_le_iff₀ (by linarith)]; linarith
      have habs : |Real.log (channelDensity (param₁ tn (histAction π s z tn)) (z tn) /
          channelDensity (param₂ tn (histAction π s z tn)) (z tn))| ≤ Real.log 3 + 1 := by
        rw [abs_le]
        constructor
        · have := Real.log_le_log (by norm_num) hlo
          rw [one_div, Real.log_inv] at this; linarith
        · have := Real.log_le_log (div_pos (by linarith) (by linarith)) hhi; linarith
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (le_trans (by positivity) hb1.1)]
      exact mul_le_mul hb1.2 habs (abs_nonneg _) (by positivity)
    rw [integral_congr_ae hae_split, integral_add hint1 hint2]
    have hfirst : ∫ z, seqDensity π param₁ s z (n + 1) *
        Real.log (seqDensity π param₁ s z n / seqDensity π param₂ s z n) ∂(unifCube T) =
        ∫ z, seqDensity π param₁ s z n *
        Real.log (seqDensity π param₁ s z n / seqDensity π param₂ s z n) ∂(unifCube T) := by
      have hcomm1 : (fun z => seqDensity π param₁ s z (n + 1) *
          Real.log (seqDensity π param₁ s z n / seqDensity π param₂ s z n)) =
          fun z => Real.log (seqDensity π param₁ s z n / seqDensity π param₂ s z n) *
            seqDensity π param₁ s z (n + 1) := by funext z; ring
      have hcomm2 : (fun z => seqDensity π param₁ s z n *
          Real.log (seqDensity π param₁ s z n / seqDensity π param₂ s z n)) =
          fun z => Real.log (seqDensity π param₁ s z n / seqDensity π param₂ s z n) *
            seqDensity π param₁ s z n := by funext z; ring
      rw [hcomm1, hcomm2]
      refine integral_mul_seqDensity_succ π param₁ h1_meas h1_range s hnT
        ((measurable_seqDensity_z π param₁ h1_meas s n).div
          (measurable_seqDensity_z π param₂ h2_meas s n)).log
        ⟨T * Real.log 3 + 1, fun z hz => ?_⟩
        (fun z₁ z₂ h => by
          rw [seqDensity_congr_lt π param₁ s n h, seqDensity_congr_lt π param₂ s n h])
      have hb1n := seqDensity_bounds π param₁ h1_range s hz n
      have hb2n := seqDensity_bounds π param₂ h2_range s hz n
      have hrat_lo : (1 / 3 : ℝ) ^ T ≤ seqDensity π param₁ s z n / seqDensity π param₂ s z n := by
        rw [le_div_iff₀ (lt_of_lt_of_le (by positivity) hb2n.1)]
        have : (1 / 3 : ℝ) ^ T * (2 : ℝ) ^ T = (2 / 3 : ℝ) ^ T := by rw [← mul_pow]; norm_num
        calc (1 / 3 : ℝ) ^ T * seqDensity π param₂ s z n
            ≤ (1 / 3 : ℝ) ^ T * (2 : ℝ) ^ T := mul_le_mul_of_nonneg_left hb2n.2 (by positivity)
          _ = (2 / 3 : ℝ) ^ T := this
          _ ≤ seqDensity π param₁ s z n := hb1n.1
      have hrat_hi : seqDensity π param₁ s z n / seqDensity π param₂ s z n ≤ (3 : ℝ) ^ T := by
        rw [div_le_iff₀ (lt_of_lt_of_le (by positivity) hb2n.1)]
        have : (3 : ℝ) ^ T * (2 / 3 : ℝ) ^ T = (2 : ℝ) ^ T := by rw [← mul_pow]; norm_num
        calc seqDensity π param₁ s z n ≤ (2 : ℝ) ^ T := hb1n.2
          _ = (3 : ℝ) ^ T * (2 / 3 : ℝ) ^ T := this.symm
          _ ≤ (3 : ℝ) ^ T * seqDensity π param₂ s z n := mul_le_mul_of_nonneg_left hb2n.1 (by positivity)
      rw [abs_le]
      constructor
      · have h1 := Real.log_le_log (by positivity) hrat_lo
        rw [Real.log_pow, one_div, Real.log_inv] at h1; linarith
      · have h2 := Real.log_le_log (div_pos (lt_of_lt_of_le (by positivity) hb1n.1)
          (lt_of_lt_of_le (by positivity) hb2n.1)) hrat_hi
        rw [Real.log_pow] at h2; linarith
    have hsecond : ∫ z, seqDensity π param₁ s z (n + 1) *
        Real.log (channelDensity (param₁ tn (histAction π s z tn)) (z tn) /
          channelDensity (param₂ tn (histAction π s z tn)) (z tn)) ∂(unifCube T) =
        ∫ z, seqDensity π param₁ s z (n + 1) *
          channelKL (param₁ tn (histAction π s z tn)) (param₂ tn (histAction π s z tn)) ∂(unifCube T) := by
      have hlift : ∫ z, seqDensity π param₁ s z (n + 1) *
          channelKL (param₁ tn (histAction π s z tn)) (param₂ tn (histAction π s z tn)) ∂(unifCube T) =
          ∫ z, seqDensity π param₁ s z n *
            channelKL (param₁ tn (histAction π s z tn)) (param₂ tn (histAction π s z tn)) ∂(unifCube T) := by
        have hc1 : (fun z => seqDensity π param₁ s z (n + 1) *
            channelKL (param₁ tn (histAction π s z tn)) (param₂ tn (histAction π s z tn))) =
            fun z => channelKL (param₁ tn (histAction π s z tn)) (param₂ tn (histAction π s z tn)) *
              seqDensity π param₁ s z (n + 1) := by funext z; ring
        have hc2 : (fun z => seqDensity π param₁ s z n *
            channelKL (param₁ tn (histAction π s z tn)) (param₂ tn (histAction π s z tn))) =
            fun z => channelKL (param₁ tn (histAction π s z tn)) (param₂ tn (histAction π s z tn)) *
              seqDensity π param₁ s z n := by funext z; ring
        rw [hc1, hc2]
        exact integral_mul_seqDensity_succ π param₁ h1_meas h1_range s hnT (hkl_meas tn)
          ⟨54, fun z _ => hkl_bdd tn z⟩
          (fun z₁ z₂ h => by rw [histAction_congr_lt π s tn h])
      rw [hlift]
      have hint_kl_n : Integrable (fun z => seqDensity π param₁ s z n *
          channelKL (param₁ tn (histAction π s z tn)) (param₂ tn (histAction π s z tn))) (unifCube T) := by
        refine Integrable.of_bound
          ((measurable_seqDensity_z π param₁ h1_meas s n).mul (hkl_meas tn)).aestronglyMeasurable
          ((2 : ℝ) ^ T * 54) ?_
        filter_upwards [ae_mem_Icc_unifCube T] with z hz
        have hb := seqDensity_bounds π param₁ h1_range s hz n
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (le_trans (by positivity) hb.1)]
        exact mul_le_mul hb.2 (hkl_bdd tn z) (abs_nonneg _) (by positivity)
      rw [integral_unifCube_update tn hint2, integral_unifCube_update tn hint_kl_n]
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      have hlt : ∀ x : ℝ, ∀ t : Fin T, t.1 < n → Function.update w tn x t = w t := fun x t ht =>
        Function.update_of_ne (fun h => by have hv : t.1 = n := congrArg Fin.val h; omega) x w
      have hlhs : ∀ x : ℝ,
          seqDensity π param₁ s (Function.update w tn x) (n + 1) *
            Real.log (channelDensity (param₁ tn (histAction π s (Function.update w tn x) tn))
              (Function.update w tn x tn) /
              channelDensity (param₂ tn (histAction π s (Function.update w tn x) tn))
              (Function.update w tn x tn)) =
          seqDensity π param₁ s w n *
            (channelDensity (param₁ tn (histAction π s w tn)) x *
              Real.log (channelDensity (param₁ tn (histAction π s w tn)) x /
                channelDensity (param₂ tn (histAction π s w tn)) x)) := by
        intro x
        rw [seqDensity_succ π param₁ s _ hnT, seqDensity_congr_lt π param₁ s n (hlt x),
          histAction_congr_lt π s tn (hlt x)]
        change seqDensity π param₁ s w n *
            channelDensity (param₁ tn (histAction π s w tn)) (Function.update w tn x tn) *
            Real.log (channelDensity (param₁ tn (histAction π s w tn)) (Function.update w tn x tn) /
              channelDensity (param₂ tn (histAction π s w tn)) (Function.update w tn x tn)) = _
        rw [Function.update_self]
        ring
      have hrhs : ∀ x : ℝ,
          seqDensity π param₁ s (Function.update w tn x) n *
            channelKL (param₁ tn (histAction π s (Function.update w tn x) tn))
              (param₂ tn (histAction π s (Function.update w tn x) tn)) =
          seqDensity π param₁ s w n *
            channelKL (param₁ tn (histAction π s w tn)) (param₂ tn (histAction π s w tn)) := fun x => by
        rw [seqDensity_congr_lt π param₁ s n (hlt x), histAction_congr_lt π s tn (hlt x)]
      simp_rw [hlhs, hrhs, integral_const_mul, integral_const]
      simp only [Measure.real, measure_univ, ENNReal.toReal_one, one_smul]
      rfl
    rw [hfirst, ih (Nat.le_of_succ_le hn), hsecond]
    have hlift_all : ∀ t : Fin T, t.1 < n →
        ∫ z, seqDensity π param₁ s z n *
          channelKL (param₁ t (histAction π s z t)) (param₂ t (histAction π s z t)) ∂(unifCube T) =
        ∫ z, seqDensity π param₁ s z (n + 1) *
          channelKL (param₁ t (histAction π s z t)) (param₂ t (histAction π s z t)) ∂(unifCube T) := by
      intro t ht
      have hc1 : (fun z => seqDensity π param₁ s z (n + 1) *
          channelKL (param₁ t (histAction π s z t)) (param₂ t (histAction π s z t))) =
          fun z => channelKL (param₁ t (histAction π s z t)) (param₂ t (histAction π s z t)) *
            seqDensity π param₁ s z (n + 1) := by funext z; ring
      have hc2 : (fun z => seqDensity π param₁ s z n *
          channelKL (param₁ t (histAction π s z t)) (param₂ t (histAction π s z t))) =
          fun z => channelKL (param₁ t (histAction π s z t)) (param₂ t (histAction π s z t)) *
            seqDensity π param₁ s z n := by funext z; ring
      rw [hc1, hc2]
      exact (integral_mul_seqDensity_succ π param₁ h1_meas h1_range s hnT (hkl_meas t)
        ⟨54, fun z _ => hkl_bdd t z⟩
        (fun z₁ z₂ h => by
          rw [histAction_congr_lt π s t (fun j hj => h j (lt_trans hj ht))])).symm
    have hsum_split : (∑ t : Fin T, if t.1 < n + 1 then
        ∫ z, seqDensity π param₁ s z (n + 1) *
          channelKL (param₁ t (histAction π s z t)) (param₂ t (histAction π s z t)) ∂(unifCube T)
        else 0) =
        (∑ t : Fin T, if t.1 < n then
          ∫ z, seqDensity π param₁ s z (n + 1) *
            channelKL (param₁ t (histAction π s z t)) (param₂ t (histAction π s z t)) ∂(unifCube T)
          else 0) +
        ∫ z, seqDensity π param₁ s z (n + 1) *
          channelKL (param₁ tn (histAction π s z tn)) (param₂ tn (histAction π s z tn)) ∂(unifCube T) := by
      have hterm : ∫ z, seqDensity π param₁ s z (n + 1) *
          channelKL (param₁ tn (histAction π s z tn)) (param₂ tn (histAction π s z tn)) ∂(unifCube T) =
          ∑ t : Fin T, if t = tn then
            ∫ z, seqDensity π param₁ s z (n + 1) *
              channelKL (param₁ t (histAction π s z t)) (param₂ t (histAction π s z t)) ∂(unifCube T)
          else 0 := by
        rw [Finset.sum_eq_single tn]
        · simp
        · intro t _ hne; simp [hne]
        · intro h; exact absurd (Finset.mem_univ _) h
      rw [hterm, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun t _ => ?_
      by_cases hlt : t.1 < n
      · have hne : t ≠ tn := fun h => by
          have hv : t.1 = n := congrArg Fin.val h
          exact (ne_of_lt hlt) hv
        have hlt1 : t.1 < n + 1 := Nat.lt_succ_of_lt hlt
        simp [hlt, hlt1, hne]
      · by_cases heq : t = tn
        · subst heq; simp [tn]
        · have hnlt : ¬(t.1 < n + 1) := by
            intro h1; apply heq; exact Fin.ext (Nat.eq_of_le_of_lt_succ (Nat.le_of_not_lt hlt) h1)
          simp [hlt, heq, hnlt]
    rw [hsum_split]
    congr 1
    refine Finset.sum_congr rfl fun t _ => ?_
    split_ifs with ht
    · exact hlift_all t ht
    · rfl

end SequentialDensity

section AdaptiveSignEstimation

variable {d T : ℕ}

/-- Coordinate flip on a single sign row `τ : Fin p → Bool`. -/
def flipVec {p : ℕ} (τ : Fin p → Bool) (l : Fin p) : Fin p → Bool :=
  fun k => if k = l then !(τ k) else τ k

lemma flipVec_involutive {p : ℕ} (τ : Fin p → Bool) (l : Fin p) :
    flipVec (flipVec τ l) l = τ := by
  funext k; unfold flipVec; split_ifs <;> simp

lemma flipVec_bijective {p : ℕ} (l : Fin p) :
    Function.Bijective (fun τ : Fin p → Bool => flipVec τ l) :=
  Function.Involutive.bijective (fun τ => flipVec_involutive τ l)

/-- Everywhere-positive version of `seqDensity` equal a.e. on `π.seedLaw.prod (unifCube T)`. -/
noncomputable def seqDensityPos (π : Policy d T)
    (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) (n₀ : ℕ)
    (q : π.Seed × (Fin T → ℝ)) : ℝ :=
  if ∀ t : Fin T, q.2 t ∈ Icc (0 : ℝ) 1 then seqDensity π param q.1 q.2 n₀ else 1

lemma seqDensityPos_ae (π : Policy d T) (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ) (n₀ : ℕ) :
    letI := π.measSeed
    letI := π.isProb
    seqDensityPos π param n₀ =ᵐ[π.seedLaw.prod (unifCube T)]
      fun q => seqDensity π param q.1 q.2 n₀ := by
  let _ := π.measSeed
  let _ := π.isProb
  have hμ_ae : ∀ᵐ q : π.Seed × (Fin T → ℝ) ∂(π.seedLaw.prod (unifCube T)),
      ∀ t : Fin T, q.2 t ∈ Icc (0 : ℝ) 1 :=
    measurePreserving_snd.quasiMeasurePreserving.ae (ae_mem_Icc_unifCube T)
  filter_upwards [hμ_ae] with q hq
  simp only [seqDensityPos, ite_eq_left hq]

lemma measurable_seqDensityPos (π : Policy d T) (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hparam_meas : ∀ t, Measurable (param t)) (n₀ : ℕ) :
    letI := π.measSeed
    Measurable (seqDensityPos π param n₀) := by
  let _ := π.measSeed
  have hset : MeasurableSet {q : π.Seed × (Fin T → ℝ) | ∀ t : Fin T, q.2 t ∈ Icc (0 : ℝ) 1} := by
    have heq : {q : π.Seed × (Fin T → ℝ) | ∀ t : Fin T, q.2 t ∈ Icc (0 : ℝ) 1} =
        ⋂ t : Fin T, (fun q : π.Seed × (Fin T → ℝ) => q.2 t) ⁻¹' Icc (0 : ℝ) 1 := by
      ext q; simp
    rw [heq]
    exact MeasurableSet.iInter fun t =>
      ((measurable_pi_apply t).comp measurable_snd) measurableSet_Icc
  exact Measurable.ite hset (measurable_seqDensity π param hparam_meas n₀) measurable_const

lemma seqDensityPos_bounds (π : Policy d T) (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hparam_range : ∀ t, ∀ y ∈ UnitBall d, param t y ∈ Icc (0 : ℝ) (1 / 2))
    (n₀ : ℕ) (q : π.Seed × (Fin T → ℝ)) :
    (2 / 3 : ℝ) ^ T ≤ seqDensityPos π param n₀ q ∧ seqDensityPos π param n₀ q ≤ (2 : ℝ) ^ T := by
  unfold seqDensityPos
  split_ifs with hq
  · exact seqDensity_bounds π param hparam_range q.1 hq n₀
  · exact ⟨pow_le_one₀ (by norm_num) (by norm_num), one_le_pow₀ (by norm_num)⟩

lemma seqDensityPos_pos (π : Policy d T) (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hparam_range : ∀ t, ∀ y ∈ UnitBall d, param t y ∈ Icc (0 : ℝ) (1 / 2))
    (n₀ : ℕ) (q : π.Seed × (Fin T → ℝ)) :
    0 < seqDensityPos π param n₀ q :=
  lt_of_lt_of_le (by positivity) (seqDensityPos_bounds π param hparam_range n₀ q).1

lemma integrable_seqDensityPos (π : Policy d T) (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hparam_meas : ∀ t, Measurable (param t))
    (hparam_range : ∀ t, ∀ y ∈ UnitBall d, param t y ∈ Icc (0 : ℝ) (1 / 2)) (n₀ : ℕ) :
    letI := π.measSeed
    letI := π.isProb
    Integrable (seqDensityPos π param n₀) (π.seedLaw.prod (unifCube T)) := by
  let _ := π.measSeed
  let _ := π.isProb
  exact Integrable.of_bound (measurable_seqDensityPos π param hparam_meas n₀).aestronglyMeasurable
    ((2 : ℝ) ^ T) (Filter.Eventually.of_forall fun q => by
      rw [Real.norm_eq_abs, abs_of_pos (seqDensityPos_pos π param hparam_range n₀ q)]
      exact (seqDensityPos_bounds π param hparam_range n₀ q).2)

lemma integral_seqDensityPos_one (π : Policy d T) (param : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (hparam_meas : ∀ t, Measurable (param t))
    (hparam_range : ∀ t, ∀ y ∈ UnitBall d, param t y ∈ Icc (0 : ℝ) (1 / 2))
    (n₀ : ℕ) (hn₀ : n₀ ≤ T) :
    letI := π.measSeed
    letI := π.isProb
    ∫ q, seqDensityPos π param n₀ q ∂(π.seedLaw.prod (unifCube T)) = 1 := by
  let _ := π.measSeed
  let _ := π.isProb
  rw [integral_congr_ae (seqDensityPos_ae π param n₀)]
  have hint := (integrable_seqDensityPos π param hparam_meas hparam_range n₀).congr
    (seqDensityPos_ae π param n₀)
  rw [integral_prod _ hint]
  have hinner : ∀ s : π.Seed, ∫ z, seqDensity π param s z n₀ ∂(unifCube T) = 1 := by
    intro s
    have h1 := integral_seqDensity_one π param hparam_meas hparam_range s
    have h2 := integral_mul_seqDensity_marginal π param hparam_meas hparam_range s hn₀
      (Φ := fun _ => (1 : ℝ)) measurable_const ⟨1, fun _ _ => by norm_num⟩ (fun _ _ _ => rfl)
    simp only [one_mul] at h2
    linarith
  simp [hinner]

lemma integrable_seqDensityPos_kl (π : Policy d T)
    (param₁ param₂ : Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (h1_meas : ∀ t, Measurable (param₁ t)) (h2_meas : ∀ t, Measurable (param₂ t))
    (h1_range : ∀ t, ∀ y ∈ UnitBall d, param₁ t y ∈ Icc (0 : ℝ) (1 / 2))
    (h2_range : ∀ t, ∀ y ∈ UnitBall d, param₂ t y ∈ Icc (0 : ℝ) (1 / 2)) (n₀ : ℕ) :
    letI := π.measSeed
    letI := π.isProb
    Integrable (fun q => seqDensityPos π param₁ n₀ q *
      Real.log (seqDensityPos π param₁ n₀ q / seqDensityPos π param₂ n₀ q))
      (π.seedLaw.prod (unifCube T)) := by
  let _ := π.measSeed
  let _ := π.isProb
  refine Integrable.of_bound
    ((measurable_seqDensityPos π param₁ h1_meas n₀).mul
      ((measurable_seqDensityPos π param₁ h1_meas n₀).div
        (measurable_seqDensityPos π param₂ h2_meas n₀)).log).aestronglyMeasurable
    ((2 : ℝ) ^ T * (T * Real.log 3 + 1)) (Filter.Eventually.of_forall fun q => ?_)
  have hb1 := seqDensityPos_bounds π param₁ h1_range n₀ q
  have hb2 := seqDensityPos_bounds π param₂ h2_range n₀ q
  have hp1 := seqDensityPos_pos π param₁ h1_range n₀ q
  have hp2 := seqDensityPos_pos π param₂ h2_range n₀ q
  have hlo : (1 / 3 : ℝ) ^ T ≤ seqDensityPos π param₁ n₀ q / seqDensityPos π param₂ n₀ q := by
    rw [le_div_iff₀ hp2]
    have : (1 / 3 : ℝ) ^ T * (2 : ℝ) ^ T = (2 / 3 : ℝ) ^ T := by rw [← mul_pow]; norm_num
    calc (1 / 3 : ℝ) ^ T * seqDensityPos π param₂ n₀ q
        ≤ (1 / 3 : ℝ) ^ T * (2 : ℝ) ^ T := mul_le_mul_of_nonneg_left hb2.2 (by positivity)
      _ = (2 / 3 : ℝ) ^ T := this
      _ ≤ seqDensityPos π param₁ n₀ q := hb1.1
  have hhi : seqDensityPos π param₁ n₀ q / seqDensityPos π param₂ n₀ q ≤ (3 : ℝ) ^ T := by
    rw [div_le_iff₀ hp2]
    have : (3 : ℝ) ^ T * (2 / 3 : ℝ) ^ T = (2 : ℝ) ^ T := by rw [← mul_pow]; norm_num
    calc seqDensityPos π param₁ n₀ q ≤ (2 : ℝ) ^ T := hb1.2
      _ = (3 : ℝ) ^ T * (2 / 3 : ℝ) ^ T := this.symm
      _ ≤ (3 : ℝ) ^ T * seqDensityPos π param₂ n₀ q := mul_le_mul_of_nonneg_left hb2.1 (by positivity)
  have habs : |Real.log (seqDensityPos π param₁ n₀ q / seqDensityPos π param₂ n₀ q)| ≤
      T * Real.log 3 + 1 := by
    rw [abs_le]
    constructor
    · have h1 := Real.log_le_log (by positivity) hlo
      rw [Real.log_pow, one_div, Real.log_inv] at h1; linarith
    · have h2 := Real.log_le_log (div_pos hp1 hp2) hhi
      rw [Real.log_pow] at h2; linarith
  rw [Real.norm_eq_abs, abs_mul, abs_of_pos hp1]
  exact mul_le_mul hb1.2 habs (abs_nonneg _) (by positivity)

/-- Step 1 of Lemma 9 (Eq. (22)): coordinate-flip KL sum bound for every fixed sign row `τ`. -/
lemma flip_kl_sum_le {p : ℕ} (hp : 0 < p) (π : Policy d T)
    (n₀ : ℕ) (hn₀ : n₀ ≤ T) (Active : Finset (Fin T))
    (param : (Fin p → Bool) → Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (v : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin p))
    {L B : ℝ} (_hL : 0 ≤ L) (hB : 0 ≤ B)
    (hparam_meas : ∀ τ t, Measurable (param τ t))
    (hparam_range : ∀ τ t, ∀ y ∈ UnitBall d, param τ t y ∈ Icc (0 : ℝ) (1 / 2))
    (hparam_indep : ∀ τ₁ τ₂ (t : Fin T), t.1 < n₀ → t ∉ Active → param τ₁ t = param τ₂ t)
    (hv_norm : ∀ y ∈ UnitBall d, ‖v y‖ ≤ B)
    (hflip : ∀ τ (l : Fin p) (t : Fin T), t ∈ Active → ∀ y ∈ UnitBall d,
      |param τ t y - param (flipVec τ l) t y| ≤ (L / Real.sqrt (p : ℝ)) * |v y l|)
    (τ : Fin p → Bool) :
    letI := π.measSeed
    letI := π.isProb
    let μ := π.seedLaw.prod (unifCube T)
    ∑ l : Fin p, ∫ q, seqDensityPos π (param τ) n₀ q *
        Real.log (seqDensityPos π (param τ) n₀ q / seqDensityPos π (param (flipVec τ l)) n₀ q) ∂μ ≤
      54 * L ^ 2 * B ^ 2 * (Active.card : ℝ) / (p : ℝ) := by
  let _ := π.measSeed
  let _ := π.isProb
  let μ : Measure (π.Seed × (Fin T → ℝ)) := π.seedLaw.prod (unifCube T)
  have hp_pos : (0 : ℝ) < (p : ℝ) := by exact_mod_cast hp
  have hsp_pos : 0 < Real.sqrt (p : ℝ) := Real.sqrt_pos.mpr hp_pos
  let sqDiff : Fin p → Fin T → π.Seed × (Fin T → ℝ) → ℝ := fun l t q =>
    54 * (param τ t (histAction π q.1 q.2 t) - param (flipVec τ l) t (histAction π q.1 q.2 t)) ^ 2
  have hsq_meas : ∀ l t, Measurable (sqDiff l t) := fun l t =>
    measurable_const.mul
      ((((hparam_meas τ t).comp (measurable_histAction π t)).sub
        ((hparam_meas (flipVec τ l) t).comp (measurable_histAction π t))).pow_const 2)
  have hsq_bdd : ∀ l t q, 0 ≤ sqDiff l t q ∧ sqDiff l t q ≤ 54 := by
    intro l t q
    have h1 := hparam_range τ t _ (histAction_mem π q.1 q.2 t)
    have h2 := hparam_range (flipVec τ l) t _ (histAction_mem π q.1 q.2 t)
    constructor
    · unfold sqDiff; positivity
    · unfold sqDiff
      have habs : |param τ t (histAction π q.1 q.2 t) -
          param (flipVec τ l) t (histAction π q.1 q.2 t)| ≤ 1 := by
        rw [abs_le]; constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]
      have hsq1 : (param τ t (histAction π q.1 q.2 t) -
          param (flipVec τ l) t (histAction π q.1 q.2 t)) ^ 2 ≤ 1 := by
        rw [← sq_abs]
        nlinarith [abs_nonneg (param τ t (histAction π q.1 q.2 t) -
          param (flipVec τ l) t (histAction π q.1 q.2 t))]
      linarith
  have hint_sq : ∀ l t, Integrable (fun q => seqDensityPos π (param τ) n₀ q * sqDiff l t q) μ :=
    fun l t => Integrable.of_bound
      ((measurable_seqDensityPos π (param τ) (hparam_meas τ) n₀).mul (hsq_meas l t)).aestronglyMeasurable
      ((2 : ℝ) ^ T * 54) (Filter.Eventually.of_forall fun q => by
        rw [Real.norm_eq_abs, abs_mul,
          abs_of_pos (seqDensityPos_pos π (param τ) (hparam_range τ) n₀ q),
          abs_of_nonneg (hsq_bdd l t q).1]
        exact mul_le_mul (seqDensityPos_bounds π (param τ) (hparam_range τ) n₀ q).2
          (hsq_bdd l t q).2 (hsq_bdd l t q).1 (by positivity))
  have hKL_each : ∀ l : Fin p,
      (∫ q, seqDensityPos π (param τ) n₀ q *
        Real.log (seqDensityPos π (param τ) n₀ q / seqDensityPos π (param (flipVec τ l)) n₀ q) ∂μ) ≤
      ∫ q, seqDensityPos π (param τ) n₀ q * (∑ t ∈ Active, sqDiff l t q) ∂μ := by
    intro l
    have hae_kl : (fun q => seqDensityPos π (param τ) n₀ q *
        Real.log (seqDensityPos π (param τ) n₀ q / seqDensityPos π (param (flipVec τ l)) n₀ q)) =ᵐ[μ]
        fun q => seqDensity π (param τ) q.1 q.2 n₀ *
          Real.log (seqDensity π (param τ) q.1 q.2 n₀ / seqDensity π (param (flipVec τ l)) q.1 q.2 n₀) := by
      filter_upwards [seqDensityPos_ae π (param τ) n₀, seqDensityPos_ae π (param (flipVec τ l)) n₀]
        with q h1 h2
      rw [h1, h2]
    have hae_rhs : (fun q => seqDensityPos π (param τ) n₀ q * (∑ t ∈ Active, sqDiff l t q)) =ᵐ[μ]
        fun q => seqDensity π (param τ) q.1 q.2 n₀ * (∑ t ∈ Active, sqDiff l t q) := by
      filter_upwards [seqDensityPos_ae π (param τ) n₀] with q h1; rw [h1]
    have hint_kl := integrable_seqDensityPos_kl π (param τ) (param (flipVec τ l))
      (hparam_meas τ) (hparam_meas (flipVec τ l)) (hparam_range τ) (hparam_range (flipVec τ l)) n₀
    have hint_rhs : Integrable (fun q => seqDensityPos π (param τ) n₀ q * (∑ t ∈ Active, sqDiff l t q)) μ := by
      have heq : (fun q => seqDensityPos π (param τ) n₀ q * (∑ t ∈ Active, sqDiff l t q)) =
          fun q => ∑ t ∈ Active, seqDensityPos π (param τ) n₀ q * sqDiff l t q := by
        funext q; rw [Finset.mul_sum]
      rw [heq]; exact integrable_finsetSum _ fun t _ => hint_sq l t
    rw [integral_congr_ae hae_kl, integral_congr_ae hae_rhs,
      integral_prod _ (hint_kl.congr hae_kl), integral_prod _ (hint_rhs.congr hae_rhs)]
    refine integral_mono (hint_kl.congr hae_kl).integral_prod_left
      (hint_rhs.congr hae_rhs).integral_prod_left fun s => ?_
    rw [kl_seqDensity_eq_sum π (param τ) (param (flipVec τ l))
      (hparam_meas τ) (hparam_meas (flipVec τ l))
      (hparam_range τ) (hparam_range (flipVec τ l)) s n₀ hn₀]
    have hsum_eq : ∫ z, seqDensity π (param τ) s z n₀ * (∑ t ∈ Active, sqDiff l t (s, z)) ∂(unifCube T) =
        ∑ t : Fin T, if t ∈ Active then
          ∫ z, seqDensity π (param τ) s z n₀ * sqDiff l t (s, z) ∂(unifCube T) else 0 := by
      have hmul : (fun z => seqDensity π (param τ) s z n₀ * (∑ t ∈ Active, sqDiff l t (s, z))) =
          fun z => ∑ t ∈ Active, seqDensity π (param τ) s z n₀ * sqDiff l t (s, z) := by
        funext z; rw [Finset.mul_sum]
      rw [hmul, integral_finsetSum]
      · rw [← Finset.sum_filter, Finset.filter_mem_eq_inter, Finset.univ_inter]
      · intro t _
        refine Integrable.of_bound
          ((measurable_seqDensity_z π (param τ) (hparam_meas τ) s n₀).mul
            ((hsq_meas l t).comp ((measurable_const (a := s)).prodMk measurable_id))).aestronglyMeasurable
          ((2 : ℝ) ^ T * 54) ?_
        filter_upwards [ae_mem_Icc_unifCube T] with z hz
        have hb := seqDensity_bounds π (param τ) (hparam_range τ) s hz n₀
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (le_trans (by positivity) hb.1),
          abs_of_nonneg (hsq_bdd l t (s, z)).1]
        exact mul_le_mul hb.2 (hsq_bdd l t (s, z)).2 (hsq_bdd l t (s, z)).1 (by positivity)
    rw [hsum_eq]
    refine Finset.sum_le_sum fun t _ => ?_
    by_cases ht_lt : t.1 < n₀
    · simp only [ht_lt, ↓reduceIte]
      by_cases ht_act : t ∈ Active
      · simp only [ht_act, ↓reduceIte]
        refine integral_mono_ae ?_ ?_ ?_
        · refine Integrable.of_bound ?_ ((2 : ℝ) ^ T * 54) ?_
          · have hp1 : Measurable (fun q : (Fin T → ℝ) × ℝ => param τ t (histAction π s q.1 t)) :=
              (hparam_meas τ t).comp ((measurable_histAction π t).comp
                ((measurable_const (a := s)).prodMk measurable_fst))
            have hp2 : Measurable (fun q : (Fin T → ℝ) × ℝ =>
                param (flipVec τ l) t (histAction π s q.1 t)) :=
              (hparam_meas (flipVec τ l) t).comp ((measurable_histAction π t).comp
                ((measurable_const (a := s)).prodMk measurable_fst))
            have hd1 : Measurable (fun q : (Fin T → ℝ) × ℝ =>
                channelDensity (param τ t (histAction π s q.1 t)) q.2) := by
              unfold channelDensity channelDisc
              exact (((measurable_const.add hp1).pow_const 2).sub
                ((measurable_const.mul hp1).mul measurable_snd)).sqrt.inv
            have hd2 : Measurable (fun q : (Fin T → ℝ) × ℝ =>
                channelDensity (param (flipVec τ l) t (histAction π s q.1 t)) q.2) := by
              unfold channelDensity channelDisc
              exact (((measurable_const.add hp2).pow_const 2).sub
                ((measurable_const.mul hp2).mul measurable_snd)).sqrt.inv
            have hkl_m : Measurable (fun z : Fin T → ℝ =>
                channelKL (param τ t (histAction π s z t))
                  (param (flipVec τ l) t (histAction π s z t))) :=
              (hd1.mul (hd1.div hd2).log).stronglyMeasurable.integral_prod_right'.measurable
            exact ((measurable_seqDensity_z π (param τ) (hparam_meas τ) s n₀).mul hkl_m).aestronglyMeasurable
          · filter_upwards [ae_mem_Icc_unifCube T] with z hz
            have hb := seqDensity_bounds π (param τ) (hparam_range τ) s hz n₀
            have h1 := hparam_range τ t _ (histAction_mem π s z t)
            have h2 := hparam_range (flipVec τ l) t _ (histAction_mem π s z t)
            have hnn := channelKL_nonneg h1.1 h1.2 h2.1 h2.2
            have hle := le_trans (channelKL_le h1.1 h1.2 h2.1 h2.2) (hsq_bdd l t (s, z)).2
            rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (le_trans (by positivity) hb.1),
              abs_of_nonneg hnn]
            exact mul_le_mul hb.2 hle hnn (by positivity)
        · refine Integrable.of_bound
            ((measurable_seqDensity_z π (param τ) (hparam_meas τ) s n₀).mul
              ((hsq_meas l t).comp ((measurable_const (a := s)).prodMk measurable_id))).aestronglyMeasurable
            ((2 : ℝ) ^ T * 54) ?_
          filter_upwards [ae_mem_Icc_unifCube T] with z hz
          have hb := seqDensity_bounds π (param τ) (hparam_range τ) s hz n₀
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (le_trans (by positivity) hb.1),
            abs_of_nonneg (hsq_bdd l t (s, z)).1]
          exact mul_le_mul hb.2 (hsq_bdd l t (s, z)).2 (hsq_bdd l t (s, z)).1 (by positivity)
        · filter_upwards [ae_mem_Icc_unifCube T] with z hz
          have hb := (seqDensity_bounds π (param τ) (hparam_range τ) s hz n₀).1
          have h1 := hparam_range τ t _ (histAction_mem π s z t)
          have h2 := hparam_range (flipVec τ l) t _ (histAction_mem π s z t)
          exact mul_le_mul_of_nonneg_left (channelKL_le h1.1 h1.2 h2.1 h2.2) (le_trans (by positivity) hb)
      · simp only [ht_act, ↓reduceIte]
        have heq := hparam_indep τ (flipVec τ l) t ht_lt ht_act
        have h0 : ∀ z, seqDensity π (param τ) s z n₀ *
            channelKL (param τ t (histAction π s z t)) (param (flipVec τ l) t (histAction π s z t)) = 0 := by
          intro z
          have h1 := hparam_range (flipVec τ l) t _ (histAction_mem π s z t)
          rw [heq, channelKL_self h1.1 h1.2, mul_zero]
        simp [h0]
    · simp only [ht_lt, ↓reduceIte]
      split_ifs
      · refine integral_nonneg_of_ae ?_
        filter_upwards [ae_mem_Icc_unifCube T] with z hz
        exact mul_nonneg (le_trans (by positivity) (seqDensity_bounds π (param τ) (hparam_range τ) s hz n₀).1)
          (hsq_bdd l t (s, z)).1
      · exact le_rfl
  calc ∑ l : Fin p, ∫ q, seqDensityPos π (param τ) n₀ q *
          Real.log (seqDensityPos π (param τ) n₀ q / seqDensityPos π (param (flipVec τ l)) n₀ q) ∂μ
      ≤ ∑ l : Fin p, ∫ q, seqDensityPos π (param τ) n₀ q * (∑ t ∈ Active, sqDiff l t q) ∂μ :=
        Finset.sum_le_sum fun l _ => hKL_each l
    _ = ∫ q, ∑ l : Fin p, seqDensityPos π (param τ) n₀ q * (∑ t ∈ Active, sqDiff l t q) ∂μ := by
        rw [← integral_finsetSum]
        intro l _
        have heq : (fun q => seqDensityPos π (param τ) n₀ q * (∑ t ∈ Active, sqDiff l t q)) =
            fun q => ∑ t ∈ Active, seqDensityPos π (param τ) n₀ q * sqDiff l t q := by
          funext q; rw [Finset.mul_sum]
        rw [heq]; exact integrable_finsetSum _ fun t _ => hint_sq l t
    _ ≤ ∫ q, seqDensityPos π (param τ) n₀ q * (54 * L ^ 2 * B ^ 2 * (Active.card : ℝ) / (p : ℝ)) ∂μ := by
        refine integral_mono ?_ ((integrable_seqDensityPos π (param τ) (hparam_meas τ) (hparam_range τ) n₀).mul_const _) fun q => ?_
        · refine integrable_finsetSum _ fun l _ => ?_
          have heq : (fun q => seqDensityPos π (param τ) n₀ q * (∑ t ∈ Active, sqDiff l t q)) =
              fun q => ∑ t ∈ Active, seqDensityPos π (param τ) n₀ q * sqDiff l t q := by
            funext q; rw [Finset.mul_sum]
          rw [heq]; exact integrable_finsetSum _ fun t _ => hint_sq l t
        · rw [← Finset.mul_sum]
          refine mul_le_mul_of_nonneg_left ?_ (seqDensityPos_pos π (param τ) (hparam_range τ) n₀ q).le
          rw [Finset.sum_comm]
          calc ∑ t ∈ Active, ∑ l : Fin p, sqDiff l t q
              ≤ ∑ _t ∈ Active, (54 * L ^ 2 * B ^ 2 / (p : ℝ)) := by
                refine Finset.sum_le_sum fun t ht => ?_
                set y := histAction π q.1 q.2 t
                have hy : y ∈ UnitBall d := histAction_mem π q.1 q.2 t
                have hterm : ∀ l : Fin p, sqDiff l t q ≤ (54 * L ^ 2 / (p : ℝ)) * (v y l) ^ 2 := by
                  intro l
                  have hf := hflip τ l t ht y hy
                  have hsq_le : (param τ t y - param (flipVec τ l) t y) ^ 2 ≤
                      (L ^ 2 / (p : ℝ)) * (v y l) ^ 2 := by
                    calc (param τ t y - param (flipVec τ l) t y) ^ 2
                        = |param τ t y - param (flipVec τ l) t y| ^ 2 := (sq_abs _).symm
                      _ ≤ ((L / Real.sqrt (p : ℝ)) * |v y l|) ^ 2 := by
                          nlinarith [abs_nonneg (param τ t y - param (flipVec τ l) t y)]
                      _ = (L ^ 2 / (p : ℝ)) * (v y l) ^ 2 := by
                          rw [mul_pow, div_pow, Real.sq_sqrt hp_pos.le, sq_abs]
                  unfold sqDiff
                  have hmul := mul_le_mul_of_nonneg_left hsq_le (by norm_num : (0 : ℝ) ≤ 54)
                  have heq_rhs : 54 * (L ^ 2 / (p : ℝ) * (v y l) ^ 2) =
                      (54 * L ^ 2 / (p : ℝ)) * (v y l) ^ 2 := by ring
                  linarith
                calc ∑ l : Fin p, sqDiff l t q
                    ≤ ∑ l : Fin p, (54 * L ^ 2 / (p : ℝ)) * (v y l) ^ 2 :=
                      Finset.sum_le_sum fun l _ => hterm l
                  _ = (54 * L ^ 2 / (p : ℝ)) * ∑ l : Fin p, (v y l) ^ 2 := by rw [← Finset.mul_sum]
                  _ = (54 * L ^ 2 / (p : ℝ)) * ‖v y‖ ^ 2 := by
                      rw [EuclideanSpace.norm_sq_eq]
                      congr 1; refine Finset.sum_congr rfl fun l _ => by rw [Real.norm_eq_abs, sq_abs]
                  _ ≤ (54 * L ^ 2 / (p : ℝ)) * B ^ 2 := by
                      apply mul_le_mul_of_nonneg_left
                      · nlinarith [hv_norm y hy, norm_nonneg (v y)]
                      · positivity
                  _ = 54 * L ^ 2 * B ^ 2 / (p : ℝ) := by ring
            _ = 54 * L ^ 2 * B ^ 2 * (Active.card : ℝ) / (p : ℝ) := by
                rw [Finset.sum_const, nsmul_eq_mul]; ring
    _ = 54 * L ^ 2 * B ^ 2 * (Active.card : ℝ) / (p : ℝ) := by
        rw [integral_mul_const, integral_seqDensityPos_one π (param τ) (hparam_meas τ) (hparam_range τ) n₀ hn₀,
          one_mul]

/-- Lemma 9 (Adaptive sign estimation, Eq. (21)):
`|av_τ E_{Q_τ} ⟨τ / √p, W⟩| ≤ √54 * L * B * C * √|Active| / p`. -/
lemma adaptive_sign_estimation {p : ℕ} (hp : 0 < p) (π : Policy d T)
    (n₀ : ℕ) (hn₀ : n₀ ≤ T) (Active : Finset (Fin T))
    (param : (Fin p → Bool) → Fin T → EuclideanSpace ℝ (Fin d) → ℝ)
    (v : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin p))
    (W : π.Seed → (Fin T → ℝ) → EuclideanSpace ℝ (Fin p))
    {L B C : ℝ} (hL : 0 ≤ L) (hB : 0 ≤ B) (hC : 0 ≤ C)
    (hparam_meas : ∀ τ t, Measurable (param τ t))
    (hparam_range : ∀ τ t, ∀ y ∈ UnitBall d, param τ t y ∈ Icc (0 : ℝ) (1 / 2))
    (hparam_indep : ∀ τ₁ τ₂ (t : Fin T), t.1 < n₀ → t ∉ Active → param τ₁ t = param τ₂ t)
    (hv_norm : ∀ y ∈ UnitBall d, ‖v y‖ ≤ B)
    (hflip : ∀ τ (l : Fin p) (t : Fin T), t ∈ Active → ∀ y ∈ UnitBall d,
      |param τ t y - param (flipVec τ l) t y| ≤ (L / Real.sqrt (p : ℝ)) * |v y l|)
    (hW_meas : letI := π.measSeed; Measurable (Function.uncurry W))
    (hW_norm : ∀ s z, ‖W s z‖ ≤ C) :
    letI := π.measSeed
    letI := π.isProb
    let μ := π.seedLaw.prod (unifCube T)
    let Q := fun (τ : Fin p → Bool) (q : π.Seed × (Fin T → ℝ)) => seqDensity π (param τ) q.1 q.2 n₀
    |((Fintype.card (Fin p → Bool) : ℝ)⁻¹ * ∑ τ : Fin p → Bool,
        ∫ q, (∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l) * Q τ q ∂μ)| ≤
      Real.sqrt 54 * L * B * C * Real.sqrt (Active.card : ℝ) / (p : ℝ) := by
  let _ := π.measSeed
  let _ := π.isProb
  let μ : Measure (π.Seed × (Fin T → ℝ)) := π.seedLaw.prod (unifCube T)
  have _ : IsProbabilityMeasure μ := inferInstance
  have hp_pos : (0 : ℝ) < (p : ℝ) := by exact_mod_cast hp
  have hsp_pos : 0 < Real.sqrt (p : ℝ) := Real.sqrt_pos.mpr hp_pos
  have hcard_pos : (0 : ℝ) < (Fintype.card (Fin p → Bool) : ℝ) := by
    have : 0 < Fintype.card (Fin p → Bool) := Fintype.card_pos
    exact_mod_cast this
  let Qpos : (Fin p → Bool) → π.Seed × (Fin T → ℝ) → ℝ := fun τ => seqDensityPos π (param τ) n₀
  let KL : (Fin p → Bool) → Fin p → ℝ := fun τ l =>
    ∫ q, Qpos τ q * Real.log (Qpos τ q / Qpos (flipVec τ l) q) ∂μ
  let EWl : (Fin p → Bool) → Fin p → ℝ := fun τ l => ∫ q, W q.1 q.2 l * Qpos τ q ∂μ
  let EW2l : (Fin p → Bool) → Fin p → ℝ := fun τ l => ∫ q, (W q.1 q.2 l) ^ 2 * Qpos τ q ∂μ
  have hW_coord_meas : ∀ l : Fin p, Measurable (fun q : π.Seed × (Fin T → ℝ) => W q.1 q.2 l) := by
    intro l
    have heval : Measurable (fun x : EuclideanSpace ℝ (Fin p) => x l) :=
      (EuclideanSpace.proj l).continuous.measurable
    exact heval.comp hW_meas
  have hW_coord_le : ∀ (q : π.Seed × (Fin T → ℝ)) l, |W q.1 q.2 l| ≤ C := fun q l => by
    calc |W q.1 q.2 l| = ‖W q.1 q.2 l‖ := (Real.norm_eq_abs _).symm
      _ ≤ ‖W q.1 q.2‖ := PiLp.norm_apply_le (W q.1 q.2) l
      _ ≤ C := hW_norm q.1 q.2
  have hWQ_int : ∀ τ l, Integrable (fun q : π.Seed × (Fin T → ℝ) => W q.1 q.2 l * Qpos τ q) μ :=
    fun τ l => Integrable.of_bound
      ((hW_coord_meas l).mul (measurable_seqDensityPos π (param τ) (hparam_meas τ) n₀)).aestronglyMeasurable
      (C * (2 : ℝ) ^ T) (Filter.Eventually.of_forall fun q => by
        rw [Real.norm_eq_abs, abs_mul,
          abs_of_pos (seqDensityPos_pos π (param τ) (hparam_range τ) n₀ q)]
        exact mul_le_mul (hW_coord_le q l)
          (seqDensityPos_bounds π (param τ) (hparam_range τ) n₀ q).2
          (seqDensityPos_pos π (param τ) (hparam_range τ) n₀ q).le hC)
  have hW2Q_int : ∀ τ l, Integrable (fun q : π.Seed × (Fin T → ℝ) => (W q.1 q.2 l) ^ 2 * Qpos τ q) μ :=
    fun τ l => Integrable.of_bound
      (((hW_coord_meas l).pow_const 2).mul (measurable_seqDensityPos π (param τ) (hparam_meas τ) n₀)).aestronglyMeasurable
      (C ^ 2 * (2 : ℝ) ^ T) (Filter.Eventually.of_forall fun q => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (sq_nonneg _),
          abs_of_pos (seqDensityPos_pos π (param τ) (hparam_range τ) n₀ q)]
        have hsq : (W q.1 q.2 l) ^ 2 ≤ C ^ 2 := by
          rw [← sq_abs]; nlinarith [hW_coord_le q l, abs_nonneg (W q.1 q.2 l)]
        exact mul_le_mul hsq (seqDensityPos_bounds π (param τ) (hparam_range τ) n₀ q).2
          (seqDensityPos_pos π (param τ) (hparam_range τ) n₀ q).le (sq_nonneg C))
  have hlhs_eq : (Fintype.card (Fin p → Bool) : ℝ)⁻¹ * ∑ τ : Fin p → Bool,
        ∫ q, (∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l) *
          seqDensity π (param τ) q.1 q.2 n₀ ∂μ =
      (1 / (2 * Real.sqrt (p : ℝ))) * (Fintype.card (Fin p → Bool) : ℝ)⁻¹ *
        ∑ l : Fin p, ∑ τ : Fin p → Bool, signVal (τ l) * (EWl τ l - EWl (flipVec τ l) l) := by
    have hstep1 : ∀ τ : Fin p → Bool,
        ∫ q, (∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l) *
          seqDensity π (param τ) q.1 q.2 n₀ ∂μ =
        ∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * EWl τ l := by
      intro τ
      have hae : (fun q : π.Seed × (Fin T → ℝ) =>
            (∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l) *
              seqDensity π (param τ) q.1 q.2 n₀) =ᵐ[μ]
          fun q => ∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * (W q.1 q.2 l * Qpos τ q) := by
        filter_upwards [seqDensityPos_ae π (param τ) n₀] with q hq
        change (∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l) *
            seqDensity π (param τ) q.1 q.2 n₀ = _
        rw [← hq, Finset.sum_mul]
        refine Finset.sum_congr rfl fun l _ => by ring
      rw [integral_congr_ae hae, integral_finsetSum _ fun l _ => (hWQ_int τ l).const_mul _]
      refine Finset.sum_congr rfl fun l _ => by rw [integral_const_mul]
    simp_rw [hstep1]
    rw [Finset.sum_comm]
    have hpair : ∀ l : Fin p,
        ∑ τ : Fin p → Bool, (signVal (τ l) / Real.sqrt (p : ℝ)) * EWl τ l =
        (1 / (2 * Real.sqrt (p : ℝ))) *
          ∑ τ : Fin p → Bool, signVal (τ l) * (EWl τ l - EWl (flipVec τ l) l) := by
      intro l
      have hbij : ∑ τ : Fin p → Bool, signVal (τ l) * EWl (flipVec τ l) l =
          -(∑ τ : Fin p → Bool, signVal (τ l) * EWl τ l) := by
        have hre := Fintype.sum_bijective (fun τ : Fin p → Bool => flipVec τ l)
          (flipVec_bijective l)
          (fun τ => signVal (τ l) * EWl (flipVec τ l) l)
          (fun τ => -(signVal (τ l) * EWl τ l))
          (fun τ => by
            have hfl : flipVec τ l l = !(τ l) := by simp [flipVec]
            rw [hfl, signVal_not]; ring)
        rw [hre, Finset.sum_neg_distrib]
      have h2 : ∑ τ : Fin p → Bool, signVal (τ l) * (EWl τ l - EWl (flipVec τ l) l) =
          2 * ∑ τ : Fin p → Bool, signVal (τ l) * EWl τ l := by
        simp_rw [mul_sub, Finset.sum_sub_distrib, hbij]; ring
      rw [h2]
      have hpull : ∑ τ : Fin p → Bool, (signVal (τ l) / Real.sqrt (p : ℝ)) * EWl τ l =
          (Real.sqrt (p : ℝ))⁻¹ * ∑ τ : Fin p → Bool, signVal (τ l) * EWl τ l := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun τ _ => by ring
      rw [hpull]
      field_simp [hsp_pos.ne']
    simp_rw [hpair, ← Finset.mul_sum]
    ring
  change |((Fintype.card (Fin p → Bool) : ℝ)⁻¹ * ∑ τ : Fin p → Bool,
      ∫ q, (∑ l : Fin p, (signVal (τ l) / Real.sqrt (p : ℝ)) * W q.1 q.2 l) *
        seqDensity π (param τ) q.1 q.2 n₀ ∂μ)| ≤ _
  rw [hlhs_eq, abs_mul, abs_mul,
    abs_of_pos (div_pos one_pos (by positivity)),
    abs_of_pos (inv_pos.mpr hcard_pos)]
  let A_term : Fin p × (Fin p → Bool) → ℝ := fun x =>
    Real.sqrt (2 * (EW2l x.2 x.1 + EW2l (flipVec x.2 x.1) x.1))
  let B_term : Fin p × (Fin p → Bool) → ℝ := fun x => Real.sqrt (KL x.2 x.1)
  have hhell : ∀ (l : Fin p) (τ : Fin p → Bool),
      |signVal (τ l) * (EWl τ l - EWl (flipVec τ l) l)| ≤ A_term (l, τ) * B_term (l, τ) := by
    intro l τ
    rw [abs_mul, abs_signVal, one_mul]
    exact hellinger_kl_density
      (measurable_seqDensityPos π (param τ) (hparam_meas τ) n₀)
      (measurable_seqDensityPos π (param (flipVec τ l)) (hparam_meas (flipVec τ l)) n₀)
      (hW_coord_meas l)
      (seqDensityPos_pos π (param τ) (hparam_range τ) n₀)
      (seqDensityPos_pos π (param (flipVec τ l)) (hparam_range (flipVec τ l)) n₀)
      (integrable_seqDensityPos π (param τ) (hparam_meas τ) (hparam_range τ) n₀)
      (integrable_seqDensityPos π (param (flipVec τ l)) (hparam_meas (flipVec τ l)) (hparam_range (flipVec τ l)) n₀)
      (integral_seqDensityPos_one π (param τ) (hparam_meas τ) (hparam_range τ) n₀ hn₀)
      (integral_seqDensityPos_one π (param (flipVec τ l)) (hparam_meas (flipVec τ l)) (hparam_range (flipVec τ l)) n₀ hn₀)
      (integrable_seqDensityPos_kl π (param τ) (param (flipVec τ l))
        (hparam_meas τ) (hparam_meas (flipVec τ l)) (hparam_range τ) (hparam_range (flipVec τ l)) n₀)
      (hW2Q_int τ l) (hW2Q_int (flipVec τ l) l) (hWQ_int τ l) (hWQ_int (flipVec τ l) l)
  have hsum_abs : |∑ l : Fin p, ∑ τ : Fin p → Bool, signVal (τ l) * (EWl τ l - EWl (flipVec τ l) l)| ≤
      ∑ x : Fin p × (Fin p → Bool), A_term x * B_term x := by
    calc |∑ l : Fin p, ∑ τ : Fin p → Bool, signVal (τ l) * (EWl τ l - EWl (flipVec τ l) l)|
        ≤ ∑ l : Fin p, |∑ τ : Fin p → Bool, signVal (τ l) * (EWl τ l - EWl (flipVec τ l) l)| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ l : Fin p, ∑ τ : Fin p → Bool, |signVal (τ l) * (EWl τ l - EWl (flipVec τ l) l)| :=
          Finset.sum_le_sum fun l _ => Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ l : Fin p, ∑ τ : Fin p → Bool, A_term (l, τ) * B_term (l, τ) :=
          Finset.sum_le_sum fun l _ => Finset.sum_le_sum fun τ _ => hhell l τ
      _ = ∑ x : Fin p × (Fin p → Bool), A_term x * B_term x := (Fintype.sum_prod_type (fun x : Fin p × (Fin p → Bool) => A_term x * B_term x)).symm
  have hcs_sq := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ A_term B_term
  have hA_sum : ∑ x : Fin p × (Fin p → Bool), A_term x ^ 2 ≤
      4 * C ^ 2 * (Fintype.card (Fin p → Bool) : ℝ) := by
    rw [Fintype.sum_prod_type]
    have hA2 : ∀ l τ, A_term (l, τ) ^ 2 = 2 * (EW2l τ l + EW2l (flipVec τ l) l) := fun l τ =>
      Real.sq_sqrt (mul_nonneg (by norm_num) (add_nonneg
        (integral_nonneg fun q => mul_nonneg (sq_nonneg _) (seqDensityPos_pos π (param τ) (hparam_range τ) n₀ q).le)
        (integral_nonneg fun q => mul_nonneg (sq_nonneg _)
          (seqDensityPos_pos π (param (flipVec τ l)) (hparam_range (flipVec τ l)) n₀ q).le)))
    simp_rw [hA2]
    have hflip_eq : ∀ l : Fin p,
        ∑ τ : Fin p → Bool, EW2l (flipVec τ l) l = ∑ τ : Fin p → Bool, EW2l τ l := fun l =>
      Fintype.sum_bijective (fun τ : Fin p → Bool => flipVec τ l) (flipVec_bijective l)
        (fun τ => EW2l (flipVec τ l) l) (fun τ => EW2l τ l) (fun _ => rfl)
    have h4 : ∑ l : Fin p, ∑ τ : Fin p → Bool, 2 * (EW2l τ l + EW2l (flipVec τ l) l) =
        4 * ∑ τ : Fin p → Bool, ∑ l : Fin p, EW2l τ l := by
      have h1 : ∀ l : Fin p, ∑ τ : Fin p → Bool, 2 * (EW2l τ l + EW2l (flipVec τ l) l) =
          4 * ∑ τ : Fin p → Bool, EW2l τ l := fun l => by
        rw [← Finset.mul_sum, Finset.sum_add_distrib, hflip_eq l]; ring
      simp_rw [h1, ← Finset.mul_sum]
      rw [Finset.sum_comm]
    rw [h4]
    have hW2_sum : ∀ τ : Fin p → Bool, ∑ l : Fin p, EW2l τ l ≤ C ^ 2 := by
      intro τ
      dsimp [EW2l]
      rw [← integral_finsetSum _ fun l _ => hW2Q_int τ l]
      calc ∫ q, ∑ l : Fin p, (W q.1 q.2 l) ^ 2 * Qpos τ q ∂μ
          ≤ ∫ q, C ^ 2 * Qpos τ q ∂μ := by
            refine integral_mono (integrable_finsetSum _ fun l _ => hW2Q_int τ l)
              ((integrable_seqDensityPos π (param τ) (hparam_meas τ) (hparam_range τ) n₀).const_mul _)
              fun q => ?_
            rw [← Finset.sum_mul]
            refine mul_le_mul_of_nonneg_right ?_ (seqDensityPos_pos π (param τ) (hparam_range τ) n₀ q).le
            have hnorm_sq : ∑ l : Fin p, (W q.1 q.2 l) ^ 2 = ‖W q.1 q.2‖ ^ 2 := by
              rw [EuclideanSpace.norm_sq_eq]
              refine Finset.sum_congr rfl fun l _ => by rw [Real.norm_eq_abs, sq_abs]
            rw [hnorm_sq]
            nlinarith [hW_norm q.1 q.2, norm_nonneg (W q.1 q.2)]
        _ = C ^ 2 := by
            rw [integral_const_mul,
              integral_seqDensityPos_one π (param τ) (hparam_meas τ) (hparam_range τ) n₀ hn₀, mul_one]
    calc 4 * ∑ τ : Fin p → Bool, ∑ l : Fin p, EW2l τ l
        ≤ 4 * ∑ _τ : Fin p → Bool, C ^ 2 :=
          mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun τ _ => hW2_sum τ) (by norm_num)
      _ = 4 * C ^ 2 * (Fintype.card (Fin p → Bool) : ℝ) := by
          rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; ring
  have hKL_nn : ∀ τ l, 0 ≤ KL τ l := by
    intro τ l
    dsimp [KL]
    have hpt : ∀ q, Qpos τ q - Qpos (flipVec τ l) q ≤
        Qpos τ q * Real.log (Qpos τ q / Qpos (flipVec τ l) q) := by
      intro q
      have hp1 := seqDensityPos_pos π (param τ) (hparam_range τ) n₀ q
      have hp2 := seqDensityPos_pos π (param (flipVec τ l)) (hparam_range (flipVec τ l)) n₀ q
      have hlog := Real.log_le_sub_one_of_pos (div_pos hp2 hp1)
      rw [Real.log_div hp2.ne' hp1.ne'] at hlog
      have hmul := mul_le_mul_of_nonneg_left hlog hp1.le
      have hid : Qpos τ q * (Qpos (flipVec τ l) q / Qpos τ q - 1) =
          Qpos (flipVec τ l) q - Qpos τ q := by dsimp only [Qpos]; field_simp [hp1.ne']
      rw [hid] at hmul
      rw [Real.log_div hp1.ne' hp2.ne']
      linarith
    have hsub_int : Integrable (fun q => Qpos τ q - Qpos (flipVec τ l) q) μ :=
      (integrable_seqDensityPos π (param τ) (hparam_meas τ) (hparam_range τ) n₀).sub
        (integrable_seqDensityPos π (param (flipVec τ l)) (hparam_meas (flipVec τ l)) (hparam_range (flipVec τ l)) n₀)
    have hkl_i := integrable_seqDensityPos_kl π (param τ) (param (flipVec τ l))
      (hparam_meas τ) (hparam_meas (flipVec τ l)) (hparam_range τ) (hparam_range (flipVec τ l)) n₀
    have hmono := integral_mono hsub_int hkl_i hpt
    have h0 : ∫ q, (Qpos τ q - Qpos (flipVec τ l) q) ∂μ = 0 := by
      rw [integral_sub (integrable_seqDensityPos π (param τ) (hparam_meas τ) (hparam_range τ) n₀)
          (integrable_seqDensityPos π (param (flipVec τ l)) (hparam_meas (flipVec τ l)) (hparam_range (flipVec τ l)) n₀),
        integral_seqDensityPos_one π (param τ) (hparam_meas τ) (hparam_range τ) n₀ hn₀,
        integral_seqDensityPos_one π (param (flipVec τ l)) (hparam_meas (flipVec τ l)) (hparam_range (flipVec τ l)) n₀ hn₀,
        sub_self]
    linarith
  have hB_sum : ∑ x : Fin p × (Fin p → Bool), B_term x ^ 2 ≤
      (Fintype.card (Fin p → Bool) : ℝ) * (54 * L ^ 2 * B ^ 2 * (Active.card : ℝ) / (p : ℝ)) := by
    rw [Fintype.sum_prod_type, Finset.sum_comm]
    have hB2 : ∀ τ l, B_term (l, τ) ^ 2 = KL τ l := fun τ l => Real.sq_sqrt (hKL_nn τ l)
    simp_rw [hB2]
    calc ∑ τ : Fin p → Bool, ∑ l : Fin p, KL τ l
        ≤ ∑ _τ : Fin p → Bool, (54 * L ^ 2 * B ^ 2 * (Active.card : ℝ) / (p : ℝ)) :=
          Finset.sum_le_sum fun τ _ =>
            flip_kl_sum_le hp π n₀ hn₀ Active param v hL hB hparam_meas hparam_range
              hparam_indep hv_norm hflip τ
      _ = (Fintype.card (Fin p → Bool) : ℝ) * (54 * L ^ 2 * B ^ 2 * (Active.card : ℝ) / (p : ℝ)) := by
          rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have hAB_nn : 0 ≤ ∑ x : Fin p × (Fin p → Bool), A_term x * B_term x :=
    Finset.sum_nonneg fun x _ => mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  have hprod_bound : (∑ x : Fin p × (Fin p → Bool), A_term x * B_term x) ^ 2 ≤
      (2 * Real.sqrt (p : ℝ) * (Fintype.card (Fin p → Bool) : ℝ) *
        (Real.sqrt 54 * L * B * C * Real.sqrt (Active.card : ℝ) / (p : ℝ))) ^ 2 := by
    have hstep := le_trans hcs_sq
      (mul_le_mul hA_sum hB_sum (Finset.sum_nonneg fun _ _ => sq_nonneg _) (by positivity))
    have hident : (2 * Real.sqrt (p : ℝ) * (Fintype.card (Fin p → Bool) : ℝ) *
        (Real.sqrt 54 * L * B * C * Real.sqrt (Active.card : ℝ) / (p : ℝ))) ^ 2 =
        (4 * C ^ 2 * (Fintype.card (Fin p → Bool) : ℝ)) *
        ((Fintype.card (Fin p → Bool) : ℝ) * (54 * L ^ 2 * B ^ 2 * (Active.card : ℝ) / (p : ℝ))) := by
      have hs54 : Real.sqrt 54 ^ 2 = 54 := Real.sq_sqrt (by norm_num)
      have hsp : Real.sqrt (p : ℝ) ^ 2 = (p : ℝ) := Real.sq_sqrt hp_pos.le
      have hsa : Real.sqrt (Active.card : ℝ) ^ 2 = (Active.card : ℝ) :=
        Real.sq_sqrt (Nat.cast_nonneg _)
      calc (2 * Real.sqrt (p : ℝ) * (Fintype.card (Fin p → Bool) : ℝ) *
              (Real.sqrt 54 * L * B * C * Real.sqrt (Active.card : ℝ) / (p : ℝ))) ^ 2
          = 4 * Real.sqrt (p : ℝ) ^ 2 * (Fintype.card (Fin p → Bool) : ℝ) ^ 2 *
              Real.sqrt 54 ^ 2 * L ^ 2 * B ^ 2 * C ^ 2 * Real.sqrt (Active.card : ℝ) ^ 2 / (p : ℝ) ^ 2 := by ring
        _ = 4 * (p : ℝ) * (Fintype.card (Fin p → Bool) : ℝ) ^ 2 *
              54 * L ^ 2 * B ^ 2 * C ^ 2 * (Active.card : ℝ) / (p : ℝ) ^ 2 := by rw [hs54, hsp, hsa]
        _ = (4 * C ^ 2 * (Fintype.card (Fin p → Bool) : ℝ)) *
              ((Fintype.card (Fin p → Bool) : ℝ) * (54 * L ^ 2 * B ^ 2 * (Active.card : ℝ) / (p : ℝ))) := by
              field_simp [hp_pos.ne']
    rw [hident]
    exact hstep
  have hsum_le_rhs : ∑ x : Fin p × (Fin p → Bool), A_term x * B_term x ≤
      2 * Real.sqrt (p : ℝ) * (Fintype.card (Fin p → Bool) : ℝ) *
        (Real.sqrt 54 * L * B * C * Real.sqrt (Active.card : ℝ) / (p : ℝ)) := by
    have hrhs_nn : 0 ≤ 2 * Real.sqrt (p : ℝ) * (Fintype.card (Fin p → Bool) : ℝ) *
        (Real.sqrt 54 * L * B * C * Real.sqrt (Active.card : ℝ) / (p : ℝ)) := by positivity
    nlinarith
  have hfinal_le := le_trans hsum_abs hsum_le_rhs
  calc 1 / (2 * Real.sqrt (p : ℝ)) * (Fintype.card (Fin p → Bool) : ℝ)⁻¹ *
        |∑ l : Fin p, ∑ τ : Fin p → Bool, signVal (τ l) * (EWl τ l - EWl (flipVec τ l) l)|
      ≤ 1 / (2 * Real.sqrt (p : ℝ)) * (Fintype.card (Fin p → Bool) : ℝ)⁻¹ *
        (2 * Real.sqrt (p : ℝ) * (Fintype.card (Fin p → Bool) : ℝ) *
          (Real.sqrt 54 * L * B * C * Real.sqrt (Active.card : ℝ) / (p : ℝ))) :=
        mul_le_mul_of_nonneg_left hfinal_le (by positivity)
    _ = Real.sqrt 54 * L * B * C * Real.sqrt (Active.card : ℝ) / (p : ℝ) := by
        field_simp [hsp_pos.ne', hcard_pos.ne']

end AdaptiveSignEstimation

end ML2BCO
