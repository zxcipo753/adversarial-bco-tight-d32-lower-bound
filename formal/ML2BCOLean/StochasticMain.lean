module

public import ML2BCOLean.AccelerationStage
public import ML2BCOLean.LowerBounds

/-!
# Sections 10–11 & Corollary 5: Bounded Stochastic BCO Upper Bound and Dimension Separation

This module completes the formalization of `main.tex`:
1. **Capped-cost sequential composition** (`cappedCost`, `expectedPseudoRegret_toExploitMachine_le_capped`,
   `expected_cappedCost_comp_le`): exact stopping-time subadditivity of `min T (activeCost + T * subopt)`
   with zero post-failure cost blowup.
2. **Validation kernel** (`valKernel`, `valKernel_spec`): constant-play empirical mean estimator with
   Hoeffding concentration via `canMeasure_azuma_hoeffding`.
3. **Trial-amplified level kernel** (`trialKernel`, `levelKernel`, `levelKernel_spec`): `⌈10 log(2T)⌉`
   independent runs of `stageKernel` + `valKernel`, keeping the smallest empirical estimate.
4. **Geometric `3/4`-reduction meta-algorithm** (`metaTailKernel`, `metaTailKernel_cappedCost_le`):
   backward induction along the geometric `3/4`-reduction schedule `G_r = (3/4)^r` down to
   `d^{17/12} / √T`.
5. **Theorem 4 (`thm_stoch_scalar_oracle`, `thm_stoch`)**:
   `S_d(T) ≤ min {T, C d^{17/12} √T log^s(2dT)}` (both unrestricted and restricted, and for expected
   pseudo-regret under any `ScalarOracleRun`).
6. **Corollary 5 (`cor_gap_d5`, `cor_gap_poly`)**:
   Strict polynomial dimension-exponent separation `S_d(d^5)/A_d(d^5) = O(d^{-1/12} log^s(2d)) = o(1)`
   and `S_d(T)/A_d(T) = O_p(d^{-min(ε/4, 1/12)} log^{s+1/2}(2d)) = o(1)` for `d^{11/3+ε} ≤ T ≤ d^p`,
   both unrestricted and restricted to `1/8`-Lipschitz losses with a common minimizer.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal

namespace ML2BCO

/-! ### Part 1: Horizon-Capped Cost & Stopping-Time Subadditivity -/

section CappedCost

variable {d : ℕ}

/-- Horizon-capped cost `min T (K.activeCost a f τ + T * (f (K.output a τ) - f_*))`. -/
noncomputable def cappedCost {N : ℕ} {α : Type} [MeasurableSpace α]
    (K : HaltingKernel d N α (EuclideanSpace ℝ (Fin d))) (T : ℕ) (a : α)
    (f : EuclideanSpace ℝ (Fin d) → ℝ) (τ : Transcript d N) : ℝ :=
  min (T : ℝ) (K.activeCost a f τ + (T : ℝ) * (f (K.output a τ) - ⨅ x : UnitBall d, f x.1))

lemma measurable_cappedCost {N : ℕ} {α : Type} [MeasurableSpace α]
    (K : HaltingKernel d N α (EuclideanSpace ℝ (Fin d))) (T : ℕ) (a : α)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) :
    Measurable (cappedCost K T a f) :=
  measurable_const.min ((K.measurable_activeCost a hf).add
    (((hf.1.comp (K.measurable_output_at a)).sub measurable_const).const_mul (T : ℝ)))

lemma cappedCost_nonneg {N : ℕ} {α : Type} [MeasurableSpace α]
    (K : HaltingKernel d N α (EuclideanSpace ℝ (Fin d)))
    (hout_mem : ∀ s, K.out s ∈ UnitBall d) (T : ℕ) (a : α)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) (τ : Transcript d N) :
    0 ≤ cappedCost K T a f τ := by
  have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
    ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
  have hc := K.activeCost_nonneg a hf τ
  have ho : 0 ≤ f (K.output a τ) - ⨅ x : UnitBall d, f x.1 :=
    sub_nonneg.mpr (ciInf_le hbdd ⟨K.output a τ, hout_mem _⟩)
  exact le_min (Nat.cast_nonneg T) (by positivity)

lemma cappedCost_le_T {N : ℕ} {α : Type} [MeasurableSpace α]
    (K : HaltingKernel d N α (EuclideanSpace ℝ (Fin d))) (T : ℕ) (a : α)
    (f : EuclideanSpace ℝ (Fin d) → ℝ) (τ : Transcript d N) :
    cappedCost K T a f τ ≤ (T : ℝ) :=
  min_le_left _ _

lemma min_add_le_add_min {T a b : ℝ} (ha : 0 ≤ a) :
    min T (a + b) ≤ a + min T b := by
  by_cases h : b ≤ T
  · rw [min_eq_right h]; exact min_le_right _ _
  · push Not at h; rw [min_eq_left h.le]; linarith [min_le_left T (a + b)]

private lemma exploitSM_runState_sm {N : ℕ} {α : Type} [MeasurableSpace α]
    (K : HaltingKernel d N α (EuclideanSpace ℝ (Fin d)))
    (hout_mem : ∀ s, K.out s ∈ UnitBall d) (s₀ : K.State) :
    ∀ {m : ℕ} (τ : Transcript d m), (K.exploitSM hout_mem).runState s₀ τ = K.sm.runState s₀ τ
  | 0, _ => rfl
  | m + 1, τ => by
      dsimp only [StateMachine.runState]
      rw [exploitSM_runState_sm K hout_mem s₀ (takeTranscript m (Nat.le_succ m) τ)]
      rfl

private lemma machineAction_toExploitMachine_sm {N : ℕ} {α : Type} [MeasurableSpace α]
    (K : HaltingKernel d N α (EuclideanSpace ℝ (Fin d)))
    (hout_mem : ∀ s, K.out s ∈ UnitBall d) (a : α) (T : ℕ) (τ : Transcript d T) (t : Fin T) :
    machineAction (K.toExploitMachine hout_mem a T) τ t =
      if K.isDone (K.sm.runState (K.init a) (takeTranscript t.1 t.2.le τ)) then
        K.out (K.sm.runState (K.init a) (takeTranscript t.1 t.2.le τ))
      else K.sm.act (K.sm.runState (K.init a) (takeTranscript t.1 t.2.le τ)) (τ t).1 := by
  dsimp only [machineAction, HaltingKernel.toExploitMachine, StateMachine.toBinarizedMachine]
  rw [exploitSM_runState_sm K hout_mem (K.init a) (takeTranscript t.1 t.2.le τ)]
  rfl

private lemma comp_runState_inr_sm {N₁ N₂ : ℕ} {α β γ : Type}
    [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    (K₁ : HaltingKernel d N₁ α β) (K₂ : HaltingKernel d N₂ β γ) (s₂ : K₂.State) :
    ∀ {m : ℕ} (τ₂ : Transcript d m),
      (K₁.comp K₂).sm.runState (.inr s₂) τ₂ = .inr (K₂.sm.runState s₂ τ₂)
  | 0, _ => rfl
  | m + 1, τ₂ => by
      dsimp only [StateMachine.runState]
      rw [comp_runState_inr_sm K₁ K₂ s₂ (takeTranscript m (Nat.le_succ m) τ₂)]
      rfl

private lemma comp_runState_before_halt_sm {N₁ N₂ : ℕ} {α β γ : Type}
    [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    (K₁ : HaltingKernel d N₁ α β) (K₂ : HaltingKernel d N₂ β γ) (a : α) :
    ∀ {k : ℕ} (τ₁ : Transcript d k),
      (∀ j : Fin k, K₁.isDone (K₁.sm.runState (K₁.init a) (takeTranscript j.1 j.2.le τ₁)) = false) →
      (K₁.comp K₂).sm.runState ((K₁.comp K₂).init a) τ₁ =
        if K₁.isDone (K₁.sm.runState (K₁.init a) τ₁) then
          .inr (K₂.init (K₁.out (K₁.sm.runState (K₁.init a) τ₁)))
        else .inl (K₁.sm.runState (K₁.init a) τ₁)
  | 0, _, _ => rfl
  | k + 1, τ₁, hprev => by
      have ih := comp_runState_before_halt_sm K₁ K₂ a (takeTranscript k (Nat.le_succ k) τ₁) (fun j =>
        hprev ⟨j.1, Nat.lt_trans j.2 (Nat.lt_succ_self k)⟩)
      have hnot_k : K₁.isDone (K₁.sm.runState (K₁.init a) (takeTranscript k (Nat.le_succ k) τ₁)) = false :=
        hprev ⟨k, Nat.lt_succ_self k⟩
      dsimp [StateMachine.runState]
      rw [ih, hnot_k]
      rfl

/-- Capped-cost version of `expectedPseudoRegret_toExploitMachine_le`:
`expectedPseudoRegret run ≤ E[min T (K.activeCost + T * (f(K.output) - f_*))]`! -/
theorem expectedPseudoRegret_toExploitMachine_le_capped {N : ℕ} {α : Type} [MeasurableSpace α]
    (K : HaltingKernel d N α (EuclideanSpace ℝ (Fin d)))
    (hout_mem : ∀ s, K.out s ∈ UnitBall d) (a : α) (T : ℕ)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (run : ScalarOracleRun (K.toExploitMachine hout_mem a T).toStepPolicy f) :
    expectedPseudoRegret run ≤
      ∫ τ, cappedCost K T a f τ ∂canMeasure (K.toBM a) f := by
  let M_ext := K.toExploitMachine hout_mem a (max N T)
  have hT_le : T ≤ max N T := le_max_right N T
  have hN_le : N ≤ max N T := le_max_left N T
  have htake_eq : M_ext.take T hT_le = K.toExploitMachine hout_mem a T := rfl
  rw [expectedPseudoRegret_eq_canMeasure _ hf run]
  have hmap_T := canMeasure_map_take hT_le M_ext hf
  have hmeas_T : Measurable (fun τ : Transcript d T =>
      ∑ t : Fin T, (f (machineAction (K.toExploitMachine hout_mem a T) τ t) - ⨅ x : UnitBall d, f x.1)) :=
    Finset.measurable_sum Finset.univ fun t _ =>
      (hf.1.comp (machineAction_measurable _ t)).sub measurable_const
  have hpull := MeasureTheory.integral_map (μ := canMeasure M_ext f)
    (measurable_takeTranscript T hT_le).aemeasurable hmeas_T.aestronglyMeasurable
  rw [hmap_T, htake_eq] at hpull
  rw [hpull]
  have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
    ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
  have hinf_nn : 0 ≤ ⨅ x : UnitBall d, f x.1 := Real.iInf_nonneg fun x => (hf.2.2 x.1 x.2).1
  have hpt : ∀ τ : Transcript d (max N T),
      (∑ t : Fin T, (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) -
        ⨅ x : UnitBall d, f x.1)) ≤
      cappedCost K T a f (takeTranscript N hN_le τ) := by
    intro τ
    refine le_min ?_ ?_
    · calc ∑ t : Fin T, (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) -
              ⨅ x : UnitBall d, f x.1)
          ≤ ∑ _t : Fin T, (1 : ℝ) := Finset.sum_le_sum fun t _ => by
              have hbd := (hf.2.2 _ (machineAction_mem (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t)).2
              linarith
        _ = (T : ℝ) := by simp
    · let τN := takeTranscript N hN_le τ
      have hdoneN : K.isDone (K.sm.runState (K.init a) τN) = true := K.done_at_N a τN
      have hstate_after : ∀ (m : ℕ) (hm : m ≤ max N T), N ≤ m →
          K.sm.runState (K.init a) (takeTranscript m hm τ) = K.sm.runState (K.init a) τN := by
        intro m hm hNm
        obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le hNm
        have hsp : takeTranscript (N + r) hm τ = appendTranscript τN (sliceTranscript N r hm τ) := by
          funext i; dsimp [takeTranscript, appendTranscript, sliceTranscript, τN]
          split_ifs with h1
          · rfl
          · congr 1; ext; dsimp only; omega
        rw [hsp, K.sm.runState_append, K.runState_eq_of_isDone hdoneN]
      let preSum : ℝ := ∑ t : Fin T,
        if K.isDone (K.sm.runState (K.init a) (takeTranscript t.1 (le_trans t.2.le hT_le) τ)) then 0
        else (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) - ⨅ x : UnitBall d, f x.1)
      let postSum : ℝ := ∑ t : Fin T,
        if K.isDone (K.sm.runState (K.init a) (takeTranscript t.1 (le_trans t.2.le hT_le) τ)) then
          (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) - ⨅ x : UnitBall d, f x.1)
        else 0
      have hdecomp : (∑ t : Fin T, (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) -
          ⨅ x : UnitBall d, f x.1)) = preSum + postSum := by
        rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl fun t _ => by split_ifs <;> ring
      have hpre_le : preSum ≤ K.activeCost a f τN := by
        let S_lt : Finset (Fin T) := Finset.univ.filter fun t => t.1 < N
        let S_ge : Finset (Fin T) := Finset.univ.filter fun t => N ≤ t.1
        have huniv : (Finset.univ : Finset (Fin T)) = S_lt ∪ S_ge := by
          ext t; simp only [Finset.mem_univ, Finset.mem_union, Finset.mem_filter, true_and, true_iff, S_lt, S_ge]; omega
        have hdisj : Disjoint S_lt S_ge := Finset.disjoint_filter.mpr fun _ _ h1 h2 => by omega
        dsimp [preSum]; rw [huniv, Finset.sum_union hdisj]
        have hge0 : ∑ t ∈ S_ge, (if K.isDone (K.sm.runState (K.init a) (takeTranscript t.1 (le_trans t.2.le hT_le) τ))
            then 0 else (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) -
              ⨅ x : UnitBall d, f x.1)) = 0 := Finset.sum_eq_zero fun t ht => by
          rw [hstate_after t.1 _ (Finset.mem_filter.mp ht).2, hdoneN]; simp
        rw [hge0, add_zero]
        let U_lt : Finset (Fin N) := Finset.univ.filter fun s => s.1 < T
        have hbij : ∑ t ∈ S_lt,
            (if K.isDone (K.sm.runState (K.init a) (takeTranscript t.1 (le_trans t.2.le hT_le) τ)) then 0
              else (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) - ⨅ x : UnitBall d, f x.1)) =
            ∑ s ∈ U_lt, (if K.isDone (K.stateAt a s.1 s.2.le τN) then 0 else
              (f (machineAction (K.toBM a) τN s) - ⨅ x : UnitBall d, f x.1)) := by
          refine Finset.sum_bij (fun t ht => (⟨t.1, (Finset.mem_filter.mp ht).2⟩ : Fin N))
            (fun t _ => Finset.mem_filter.mpr ⟨Finset.mem_univ _, t.2⟩)
            (fun x _ y _ h => Fin.ext (by simpa using congrArg Fin.val h))
            (fun s hs => ⟨⟨s.1, (Finset.mem_filter.mp hs).2⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, s.2⟩, rfl⟩)
            (fun t ht => by
              have hst_eq : K.sm.runState (K.init a) (takeTranscript t.1 (le_trans t.2.le hT_le) τ) =
                  K.stateAt a t.1 (Finset.mem_filter.mp ht).2.le τN := rfl
              rw [hst_eq]
              by_cases hdn : K.isDone (K.stateAt a t.1 (Finset.mem_filter.mp ht).2.le τN) = true
              · simp [hdn]
              · simp only [hdn]
                congr 1; congr 1
                rw [machineAction_toExploitMachine_sm]
                have hd' : K.isDone (K.sm.runState (K.init a) (takeTranscript t.1 t.2.le (takeTranscript T hT_le τ))) ≠ true := hdn
                simp only [hd']; rfl)
        rw [hbij]
        unfold HaltingKernel.activeCost
        refine Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun s _ _ => ?_
        split_ifs
        · exact le_rfl
        · exact sub_nonneg.mpr (ciInf_le hbdd ⟨machineAction (K.toBM a) τN s, machineAction_mem _ _ _⟩)
      have hpost_le : postSum ≤ (T : ℝ) * (f (K.output a τN) - ⨅ x : UnitBall d, f x.1) := by
        have hout_nn : 0 ≤ f (K.output a τN) - ⨅ x : UnitBall d, f x.1 :=
          sub_nonneg.mpr (ciInf_le hbdd ⟨K.output a τN, hout_mem _⟩)
        calc postSum ≤ ∑ _t : Fin T, (f (K.output a τN) - ⨅ x : UnitBall d, f x.1) := Finset.sum_le_sum fun t _ => by
              split_ifs with hdn
              · have hact : machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t =
                    K.output a τN := by
                  rw [machineAction_toExploitMachine_sm]
                  have hd' : K.isDone (K.sm.runState (K.init a) (takeTranscript t.1 t.2.le (takeTranscript T hT_le τ))) = true := hdn
                  simp only [hd', ↓reduceIte]
                  have hst_eq : K.sm.runState (K.init a) (takeTranscript t.1 t.2.le (takeTranscript T hT_le τ)) =
                      K.sm.runState (K.init a) τN := by
                    by_cases htN : t.1 ≤ N
                    · exact (K.stateAt_eq_of_isDone a τN htN le_rfl hdn).symm
                    · exact hstate_after t.1 (le_trans t.2.le hT_le) (by omega)
                  unfold HaltingKernel.output; rw [hst_eq]
                rw [hact]
              · exact hout_nn
          _ = (T : ℝ) * (f (K.output a τN) - ⨅ x : UnitBall d, f x.1) := by
              rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      linarith
  have : IsProbabilityMeasure (canMeasure M_ext f) := isProbabilityMeasure_canMeasure M_ext hf
  have hLHS_int : Integrable (fun τ : Transcript d (max N T) =>
      ∑ t : Fin T, (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) -
        ⨅ x : UnitBall d, f x.1)) (canMeasure M_ext f) :=
    Integrable.of_bound (hmeas_T.comp (measurable_takeTranscript T hT_le)).aestronglyMeasurable (T : ℝ)
      (Filter.Eventually.of_forall fun τ => by
        have hnn : 0 ≤ ∑ t : Fin T, (f (machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t) -
            ⨅ x : UnitBall d, f x.1) := Finset.sum_nonneg fun t _ =>
          sub_nonneg.mpr (ciInf_le hbdd ⟨machineAction (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t,
            machineAction_mem (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t⟩)
        rw [Real.norm_eq_abs, abs_of_nonneg hnn]
        calc _ ≤ ∑ _t : Fin T, (1 : ℝ) := Finset.sum_le_sum fun t _ => by
              have hbd := (hf.2.2 _ (machineAction_mem (K.toExploitMachine hout_mem a T) (takeTranscript T hT_le τ) t)).2
              linarith
          _ = (T : ℝ) := by simp)
  have hRHS_int : Integrable (fun τ : Transcript d (max N T) => cappedCost K T a f (takeTranscript N hN_le τ))
      (canMeasure M_ext f) :=
    Integrable.of_bound ((measurable_cappedCost K T a hf).comp (measurable_takeTranscript N hN_le)).aestronglyMeasurable (T : ℝ)
      (Filter.Eventually.of_forall fun τ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (cappedCost_nonneg K hout_mem T a hf _)]
        exact cappedCost_le_T K T a f _)
  have hmono := integral_mono hLHS_int hRHS_int hpt
  -- Pre-halt law equivalence between `M_ext.take N hN_le` and `K.toBM a` for `cappedCost K T a f`:
  have hlaw : ∫ τ, cappedCost K T a f (takeTranscript N hN_le τ) ∂canMeasure M_ext f =
      ∫ τ, cappedCost K T a f τ ∂canMeasure (K.toBM a) f := by
    let G := cappedCost K T a f
    have hG_meas : Measurable G := measurable_cappedCost K T a hf
    have hG_det : ∀ (k : Fin (N + 1)) (τ₁ τ₂ : Transcript d N),
        takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ ∈ K.haltEvent a k.1 →
        takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ = takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₂ →
        G τ₁ = G τ₂ := by
      intro k τ₁ τ₂ hk1 heq
      have hcost_eq : K.activeCost a f τ₁ = K.activeCost a f τ₂ := by
        unfold HaltingKernel.activeCost
        refine Finset.sum_congr rfl fun t _ => ?_
        by_cases ht : t.1 < k.1
        · have htk : takeTranscript t.1 t.2.le τ₁ = takeTranscript t.1 t.2.le τ₂ := by
            funext i
            have := congrFun heq ⟨i.1, Nat.lt_trans i.2 ht⟩
            simpa [takeTranscript] using this
          have hti : τ₁ t = τ₂ t := by
            have := congrFun heq ⟨t.1, ht⟩
            simpa [takeTranscript] using this
          have hst : K.stateAt a t.1 t.2.le τ₁ = K.stateAt a t.1 t.2.le τ₂ := by
            unfold HaltingKernel.stateAt; rw [htk]
          have hact : machineAction (K.toBM a) τ₁ t = machineAction (K.toBM a) τ₂ t := by
            dsimp [machineAction, HaltingKernel.toBM, StateMachine.toBinarizedMachine]
            rw [htk, hti]
          rw [hst, hact]
        · have hkt : k.1 ≤ t.1 := by omega
          have hdone1 : K.isDone (K.stateAt a k.1 (Nat.le_of_lt_succ k.2) τ₁) = true := hk1.2
          have hdone2 : K.isDone (K.stateAt a k.1 (Nat.le_of_lt_succ k.2) τ₂) = true := by
            unfold HaltingKernel.stateAt at hdone1 ⊢; rwa [← heq]
          rw [K.stateAt_eq_of_isDone a τ₁ hkt t.2.le hdone1, hdone1,
              K.stateAt_eq_of_isDone a τ₂ hkt t.2.le hdone2, hdone2]
          simp
      have hout_eq : K.output a τ₁ = K.output a τ₂ := by
        have hdone1 : K.isDone (K.stateAt a k.1 (Nat.le_of_lt_succ k.2) τ₁) = true := hk1.2
        have hdone2 : K.isDone (K.stateAt a k.1 (Nat.le_of_lt_succ k.2) τ₂) = true := by
          unfold HaltingKernel.stateAt at hdone1 ⊢; rwa [← heq]
        unfold HaltingKernel.output
        have hs1 := K.stateAt_eq_of_isDone a τ₁ (Nat.le_of_lt_succ k.2) le_rfl hdone1
        have hs2 := K.stateAt_eq_of_isDone a τ₂ (Nat.le_of_lt_succ k.2) le_rfl hdone2
        change K.out (K.stateAt a N le_rfl τ₁) = K.out (K.stateAt a N le_rfl τ₂)
        rw [hs1, hs2]; unfold HaltingKernel.stateAt; rw [heq]
      dsimp [G]; unfold cappedCost; rw [hcost_eq, hout_eq]
    have hmapN := canMeasure_map_take hN_le M_ext hf
    have hpullN := MeasureTheory.integral_map (μ := canMeasure M_ext f)
      (measurable_takeTranscript N hN_le).aemeasurable hG_meas.aestronglyMeasurable
    rw [hmapN] at hpullN; rw [← hpullN]
    let Gk : ∀ k : Fin (N + 1), Transcript d k.1 → ℝ := fun k τ_k =>
      G (fun i : Fin N => if h : i.1 < k.1 then τ_k ⟨i.1, h⟩ else (((fun _ => 0), (fun _ => 0), 0), false))
    have hGk_meas : ∀ k, Measurable (Gk k) := fun k => by
      refine hG_meas.comp (measurable_pi_iff.mpr fun i => ?_)
      by_cases h : i.1 < k.1
      · simp only [h, ↓reduceDIte]; exact measurable_pi_apply (⟨i.1, h⟩ : Fin k.1)
      · simp only [h, ↓reduceDIte]; exact measurable_const
    have hG_sum : ∀ τ : Transcript d N,
        G τ = ∑ k : Fin (N + 1), (K.haltEvent a k.1).indicator (Gk k)
          (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ) := fun τ => by
      obtain ⟨k0, hk0_mem, hk0_uniq⟩ := K.existsUnique_haltEvent a τ
      rw [Finset.sum_eq_single k0]
      · simp only [Set.indicator, hk0_mem, ↓reduceIte, Gk]
        refine hG_det k0 τ _ hk0_mem ?_
        funext j; dsimp [takeTranscript]; simp [j.2]
      · intro k _ hk_ne
        have hnot : takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ ∉ K.haltEvent a k.1 := fun hm => hk_ne (hk0_uniq k hm)
        simp [Set.indicator, hnot]
      · intro h; exact absurd (Finset.mem_univ k0) h
    have hint_k : ∀ (M : BinarizedMachine d N) (k : Fin (N + 1)),
        Integrable (fun τ => (K.haltEvent a k.1).indicator (Gk k)
          (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ)) (canMeasure M f) := fun M k => by
      have : IsProbabilityMeasure (canMeasure M f) := isProbabilityMeasure_canMeasure M hf
      refine Integrable.of_bound (((hGk_meas k).indicator (K.measurableSet_haltEvent a k.1)).comp
        (measurable_takeTranscript k.1 (Nat.le_of_lt_succ k.2))).aestronglyMeasurable (T : ℝ)
        (Filter.Eventually.of_forall fun τ => ?_)
      by_cases h : takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ ∈ K.haltEvent a k.1
      · simp only [Set.indicator, h, ↓reduceIte, Real.norm_eq_abs]
        rw [abs_of_nonneg (cappedCost_nonneg K hout_mem T a hf _)]
        exact cappedCost_le_T K T a f _
      · simp [Set.indicator, h]
    change ∫ τ, G τ ∂canMeasure (M_ext.take N hN_le) f = ∫ τ, G τ ∂canMeasure (K.toBM a) f
    simp_rw [hG_sum]
    rw [integral_finsetSum Finset.univ fun k _ => hint_k (M_ext.take N hN_le) k,
        integral_finsetSum Finset.univ fun k _ => hint_k (K.toBM a) k]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hm1 := canMeasure_map_take (Nat.le_of_lt_succ k.2) (M_ext.take N hN_le) hf
    have hm2 := canMeasure_map_take (Nat.le_of_lt_succ k.2) (K.toBM a) hf
    have hp1 := MeasureTheory.integral_map (μ := canMeasure (M_ext.take N hN_le) f)
      (measurable_takeTranscript k.1 (Nat.le_of_lt_succ k.2)).aemeasurable
      ((hGk_meas k).indicator (K.measurableSet_haltEvent a k.1)).aestronglyMeasurable
    have hp2 := MeasureTheory.integral_map (μ := canMeasure (K.toBM a) f)
      (measurable_takeTranscript k.1 (Nat.le_of_lt_succ k.2)).aemeasurable
      ((hGk_meas k).indicator (K.measurableSet_haltEvent a k.1)).aestronglyMeasurable
    rw [hm1] at hp1; rw [hm2] at hp2
    rw [← hp1, ← hp2, integral_canMeasure_eq _ hf, integral_canMeasure_eq _ hf]
    refine integral_congr_ae (Filter.Eventually.of_forall fun τ_k => ?_)
    by_cases h : τ_k ∈ K.haltEvent a k.1
    · dsimp only; congr 1; unfold canDensity
      refine Finset.prod_congr rfl fun j _ => ?_
      have hj_not : K.isDone (K.sm.runState (K.init a) (takeTranscript j.1 j.2.le τ_k)) = false := h.1 j
      have hact : machineAction ((M_ext.take N hN_le).take k.1 (Nat.le_of_lt_succ k.2)) τ_k j =
          machineAction ((K.toBM a).take k.1 (Nat.le_of_lt_succ k.2)) τ_k j := by
        have h1 : machineAction ((M_ext.take N hN_le).take k.1 (Nat.le_of_lt_succ k.2)) τ_k j =
            if K.isDone (K.sm.runState (K.init a) (takeTranscript j.1 j.2.le τ_k)) then
              K.out (K.sm.runState (K.init a) (takeTranscript j.1 j.2.le τ_k))
            else K.sm.act (K.sm.runState (K.init a) (takeTranscript j.1 j.2.le τ_k)) (τ_k j).1 := by
          dsimp only [machineAction, BinarizedMachine.take, M_ext, HaltingKernel.toExploitMachine,
            StateMachine.toBinarizedMachine]
          rw [exploitSM_runState_sm K hout_mem (K.init a) (takeTranscript j.1 j.2.le τ_k)]; rfl
        rw [h1, hj_not]; rfl
      rw [hact]
    · simp [Set.indicator, h]
  linarith

/-- **Exact stopping-time subadditivity of `cappedCost` under sequential composition `K₁.comp K₂`!** -/
theorem expected_cappedCost_comp_le {N₁ N₂ : ℕ} {α β : Type} [MeasurableSpace α] [MeasurableSpace β]
    (K₁ : HaltingKernel d N₁ α β) (K₂ : HaltingKernel d N₂ β (EuclideanSpace ℝ (Fin d)))
    (hK₂_mem : ∀ s, K₂.out s ∈ UnitBall d) (a : α) (T : ℕ)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) :
    ∫ τ, cappedCost (K₁.comp K₂) T a f τ ∂canMeasure ((K₁.comp K₂).toBM a) f ≤
      (∫ τ₁, K₁.activeCost a f τ₁ ∂canMeasure (K₁.toBM a) f) +
        ∫ τ₁, (∫ τ₂, cappedCost K₂ T (K₁.output a τ₁) f τ₂ ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f)
          ∂canMeasure (K₁.toBM a) f := by
  have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
    ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
  let cost1 : ∀ k : Fin (N₁ + 1), Transcript d k.1 → ℝ := fun k τ_k =>
    ∑ t : Fin k.1, (f (machineAction ((K₁.toBM a).take k.1 (Nat.le_of_lt_succ k.2)) τ_k t) -
      ⨅ x : UnitBall d, f x.1)
  let Ψ : ∀ k : Fin (N₁ + 1), Transcript d k.1 → Transcript d N₂ → ℝ := fun k τ_k τ₂ =>
    let b := K₁.out (K₁.sm.runState (K₁.init a) τ_k)
    min (T : ℝ) (cost1 k τ_k + (K₂.activeCost b f τ₂ + (T : ℝ) * (f (K₂.output b τ₂) - ⨅ x : UnitBall d, f x.1)))
  have hΨ_meas : ∀ k : Fin (N₁ + 1), Measurable (Function.uncurry (Ψ k)) := fun k => by
    have hm1 : Measurable (fun τ_k : Transcript d k.1 => cost1 k τ_k) :=
      Finset.measurable_sum Finset.univ fun t _ =>
        (hf.1.comp (machineAction_measurable _ t)).sub measurable_const
    have hout1 : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
        K₁.out (K₁.sm.runState (K₁.init a) p.1)) :=
      K₁.out_meas.comp ((K₁.sm.measurable_runState k.1).comp (measurable_const.prodMk measurable_fst))
    have hm2 : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
        K₂.activeCost (K₁.out (K₁.sm.runState (K₁.init a) p.1)) f p.2) := by
      refine Finset.measurable_sum Finset.univ fun t _ => ?_
      have hst2 : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
          K₂.isDone (K₂.stateAt (K₁.out (K₁.sm.runState (K₁.init a) p.1)) t.1 t.2.le p.2)) :=
        K₂.isDone_meas.comp ((K₂.measurable_stateAt t.1 t.2.le).comp (hout1.prodMk measurable_snd))
      have hact2 : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
          machineAction (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) p.1))) p.2 t) :=
        K₂.sm.act_meas.comp (((K₂.sm.measurable_runState t.1).comp
          ((K₂.init_meas.comp hout1).prodMk ((measurable_takeTranscript t.1 t.2.le).comp measurable_snd))).prodMk
          (measurable_fst.comp ((measurable_pi_apply t).comp measurable_snd)))
      exact Measurable.ite (hst2 (measurableSet_singleton true)) measurable_const
        ((hf.1.comp hact2).sub measurable_const)
    have hm3 : Measurable (fun p : Transcript d k.1 × Transcript d N₂ =>
        K₂.output (K₁.out (K₁.sm.runState (K₁.init a) p.1)) p.2) :=
      K₂.measurable_output.comp (hout1.prodMk measurable_snd)
    exact measurable_const.min ((hm1.comp measurable_fst).add (hm2.add (((hf.1.comp hm3).sub measurable_const).const_mul (T : ℝ))))
  have hΨ_bd : ∀ k τ_k τ₂, |Ψ k τ_k τ₂| ≤ (T : ℝ) := fun k τ_k τ₂ => by
    have hc1_nn : 0 ≤ cost1 k τ_k := Finset.sum_nonneg fun t _ =>
      sub_nonneg.mpr (ciInf_le hbdd ⟨machineAction ((K₁.toBM a).take k.1 (Nat.le_of_lt_succ k.2)) τ_k t,
        machineAction_mem ((K₁.toBM a).take k.1 (Nat.le_of_lt_succ k.2)) τ_k t⟩)
    have hc2_nn := K₂.activeCost_nonneg (K₁.out (K₁.sm.runState (K₁.init a) τ_k)) hf τ₂
    have ho_nn : 0 ≤ f (K₂.output (K₁.out (K₁.sm.runState (K₁.init a) τ_k)) τ₂) - ⨅ x : UnitBall d, f x.1 :=
      sub_nonneg.mpr (ciInf_le hbdd ⟨_, hK₂_mem _⟩)
    dsimp [Ψ]; rw [abs_of_nonneg (le_min (Nat.cast_nonneg T) (by positivity))]; exact min_le_left _ _
  have hsplit := HaltingKernel.integral_comp_split K₁ K₂ a hf Ψ hΨ_meas (C := (T : ℝ)) hΨ_bd
  -- Pathwise identity on LHS: `cappedCost (K₁.comp K₂) T a f τ = ∑ k, indicator (haltEvent k) (Ψ k ...)`.
  have hL_eq : ∀ τ : Transcript d (N₁ + N₂),
      cappedCost (K₁.comp K₂) T a f τ =
        ∑ k : Fin (N₁ + 1), (K₁.haltEvent a k.1).indicator (fun τ_k =>
          Ψ k τ_k (sliceTranscript k.1 N₂ (by have := k.2; omega) τ))
          (takeTranscript k.1 (by have := k.2; omega) τ) := fun τ => by
    obtain ⟨k0, hk0_mem, hk0_uniq⟩ := K₁.existsUnique_haltEvent a (takeTranscript N₁ (Nat.le_add_right N₁ N₂) τ)
    rw [Finset.sum_eq_single k0]
    · have hmem : takeTranscript k0.1 (by have := k0.2; omega) τ ∈ K₁.haltEvent a k0.1 := hk0_mem
      simp only [Set.indicator, hmem, ↓reduceIte, Ψ]
      let b0 := K₁.out (K₁.sm.runState (K₁.init a) (takeTranscript k0.1 (by have := k0.2; omega) τ))
      have hat_k0 := comp_runState_before_halt_sm K₁ K₂ a (takeTranscript k0.1 (by have := k0.2; omega) τ) hmem.1
      rw [hmem.2] at hat_k0; simp only [↓reduceIte] at hat_k0
      have hout_eq : (K₁.comp K₂).output a τ = K₂.output b0 (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ) := by
        have htk : takeTranscript (k0.1 + N₂) (by have := k0.2; omega) τ =
            appendTranscript (takeTranscript k0.1 (by have := k0.2; omega) τ)
              (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ) := by
          funext i; dsimp [takeTranscript, appendTranscript, sliceTranscript]
          split_ifs with h1; rfl; congr 1; ext; dsimp only; omega
        have hdone_at : (K₁.comp K₂).isDone ((K₁.comp K₂).stateAt a (k0.1 + N₂) (by have := k0.2; omega) τ) = true := by
          dsimp [HaltingKernel.stateAt]
          rw [htk, (K₁.comp K₂).sm.runState_append, hat_k0, comp_runState_inr_sm K₁ K₂]
          exact K₂.done_at_N b0 _
        have hs_eq := (K₁.comp K₂).stateAt_eq_of_isDone a τ (by have := k0.2; omega : k0.1 + N₂ ≤ N₁ + N₂) le_rfl hdone_at
        change (K₁.comp K₂).out ((K₁.comp K₂).stateAt a (N₁ + N₂) le_rfl τ) = _
        rw [hs_eq]; dsimp [HaltingKernel.stateAt]
        rw [htk, (K₁.comp K₂).sm.runState_append, hat_k0, comp_runState_inr_sm K₁ K₂]; rfl
      have hcost_eq : (K₁.comp K₂).activeCost a f τ =
          cost1 k0 (takeTranscript k0.1 (by have := k0.2; omega) τ) +
            K₂.activeCost b0 f (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ) := by
        -- Same 3-way partition `S1, S2, S3` as `expected_activeCost_comp`:
        let g : Fin (N₁ + N₂) → ℝ := fun t =>
          if (K₁.comp K₂).isDone ((K₁.comp K₂).stateAt a t.1 t.2.le τ) then 0 else
            (f (machineAction ((K₁.comp K₂).toBM a) τ t) - ⨅ x : UnitBall d, f x.1)
        change ∑ t : Fin (N₁ + N₂), g t = _
        let S1 : Finset (Fin (N₁ + N₂)) := Finset.univ.filter fun t => t.1 < k0.1
        let S2 : Finset (Fin (N₁ + N₂)) := Finset.univ.filter fun t => k0.1 ≤ t.1 ∧ t.1 < k0.1 + N₂
        let S3 : Finset (Fin (N₁ + N₂)) := Finset.univ.filter fun t => k0.1 + N₂ ≤ t.1
        have huniv : (Finset.univ : Finset (Fin (N₁ + N₂))) = (S1 ∪ S2) ∪ S3 := by
          ext t; simp only [Finset.mem_univ, Finset.mem_union, Finset.mem_filter, true_and, true_iff, S1, S2, S3]; omega
        have hd12 : Disjoint S1 S2 := Finset.disjoint_filter.mpr fun _ _ h1 h2 => by omega
        have hd123 : Disjoint (S1 ∪ S2) S3 := by
          rw [Finset.disjoint_union_left]
          exact ⟨Finset.disjoint_filter.mpr fun _ _ h1 h3 => by omega,
            Finset.disjoint_filter.mpr fun _ _ h2 h3 => by omega⟩
        rw [huniv, Finset.sum_union hd123, Finset.sum_union hd12]
        have hsum3 : ∑ t ∈ S3, g t = 0 := Finset.sum_eq_zero fun t ht => by
          have htk : takeTranscript (k0.1 + N₂) (by have := k0.2; omega) τ =
              appendTranscript (takeTranscript k0.1 (by have := k0.2; omega) τ)
                (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ) := by
            funext i; dsimp [takeTranscript, appendTranscript, sliceTranscript]
            split_ifs with h1; rfl; congr 1; ext; dsimp only; omega
          have hdone_at : (K₁.comp K₂).isDone ((K₁.comp K₂).stateAt a (k0.1 + N₂) (by have := k0.2; omega) τ) = true := by
            dsimp [HaltingKernel.stateAt]
            rw [htk, (K₁.comp K₂).sm.runState_append, hat_k0, comp_runState_inr_sm K₁ K₂]
            exact K₂.done_at_N b0 _
          have hst_t := (K₁.comp K₂).stateAt_eq_of_isDone a τ (Finset.mem_filter.mp ht).2 t.2.le hdone_at
          dsimp [g]; rw [hst_t, hdone_at]; simp
        have hsum1 : ∑ t ∈ S1, g t = cost1 k0 (takeTranscript k0.1 (by have := k0.2; omega) τ) := by
          refine Finset.sum_bij (fun t ht => (⟨t.1, (Finset.mem_filter.mp ht).2⟩ : Fin k0.1))
            (fun _ _ => Finset.mem_univ _)
            (fun x _ y _ h => Fin.ext (by simpa using congrArg Fin.val h))
            (fun j _ => ⟨⟨j.1, by have := j.2; have := k0.2; omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, j.2⟩, rfl⟩)
            (fun t ht => by
              have ht_lt : t.1 < k0.1 := (Finset.mem_filter.mp ht).2
              have hst := comp_runState_before_halt_sm K₁ K₂ a (takeTranscript t.1 t.2.le τ)
                (fun i => hmem.1 ⟨i.1, Nat.lt_trans i.2 ht_lt⟩)
              have hnot : K₁.isDone (K₁.sm.runState (K₁.init a) (takeTranscript t.1 t.2.le τ)) = false :=
                hmem.1 ⟨t.1, ht_lt⟩
              rw [hnot] at hst; simp only [Bool.false_eq_true, ↓reduceIte] at hst
              dsimp [g]; change (if (K₁.comp K₂).isDone ((K₁.comp K₂).sm.runState ((K₁.comp K₂).init a) (takeTranscript t.1 t.2.le τ))
                then 0 else _) = _
              rw [hst]; change (if false = true then 0 else _) = _; simp only [Bool.false_eq_true, ↓reduceIte]
              congr 1; congr 1
              dsimp [machineAction, BinarizedMachine.take, HaltingKernel.toBM, StateMachine.toBinarizedMachine]
              rw [hst]; rfl)
        have hsum2 : ∑ t ∈ S2, g t = K₂.activeCost b0 f (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ) := by
          unfold HaltingKernel.activeCost
          refine (Finset.sum_bij
            (fun (j : Fin N₂) _ => (⟨k0.1 + j.1, by have := k0.2; have := j.2; omega⟩ : Fin (N₁ + N₂)))
            (fun j _ => Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only; omega⟩)
            (fun j₁ _ j₂ _ h => Fin.ext (by have hv : k0.1 + j₁.1 = k0.1 + j₂.1 := congrArg Fin.val h; omega))
            (fun t ht => by
              have hbd := (Finset.mem_filter.mp ht).2
              exact ⟨⟨t.1 - k0.1, by omega⟩, Finset.mem_univ _, Fin.ext (by dsimp only; omega)⟩)
            (fun j _ => by
              have htk : takeTranscript (k0.1 + j.1) (by have := k0.2; have := j.2; omega) τ =
                  appendTranscript (takeTranscript k0.1 (by have := k0.2; omega) τ)
                    (takeTranscript j.1 j.2.le (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ)) := by
                funext i; dsimp [takeTranscript, appendTranscript, sliceTranscript]
                split_ifs with h1; rfl; congr 1; ext; dsimp only; omega
              have hst : (K₁.comp K₂).stateAt a (k0.1 + j.1) (by have := k0.2; have := j.2; omega) τ =
                  .inr (K₂.stateAt b0 j.1 j.2.le (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ)) := by
                dsimp [HaltingKernel.stateAt]
                rw [htk, (K₁.comp K₂).sm.runState_append, hat_k0, comp_runState_inr_sm K₁ K₂]
              dsimp only [g]
              change _ = if (K₁.comp K₂).isDone ((K₁.comp K₂).stateAt a (k0.1 + j.1) _ τ) then 0 else _
              rw [hst]
              have hact : machineAction ((K₁.comp K₂).toBM a) τ ⟨k0.1 + j.1, by have := k0.2; have := j.2; omega⟩ =
                  machineAction (K₂.toBM b0) (sliceTranscript k0.1 N₂ (by have := k0.2; omega) τ) j := by
                dsimp [machineAction, HaltingKernel.toBM, StateMachine.toBinarizedMachine]
                change (K₁.comp K₂).sm.act ((K₁.comp K₂).stateAt a (k0.1 + j.1) _ τ) _ = _
                rw [hst]; rfl
              rw [hact]; rfl)).symm
        rw [hsum1, hsum2, hsum3, add_zero]
      unfold cappedCost; rw [hcost_eq, hout_eq, add_assoc]
    · intro k _ hk_ne
      have hnot : takeTranscript k.1 (by have := k.2; omega) τ ∉ K₁.haltEvent a k.1 := fun hm => hk_ne (hk0_uniq k hm)
      simp [Set.indicator, hnot]
    · intro h; exact absurd (Finset.mem_univ k0) h
  simp_rw [hL_eq]
  rw [hsplit]
  -- Pointwise upper bound on the RHS integrand over `τ₁` via `min_add_le_add_min`:
  have hR_le : ∀ τ₁ : Transcript d N₁,
      (∑ k : Fin (N₁ + 1), (K₁.haltEvent a k.1).indicator (fun τ_k =>
          ∫ τ₂, Ψ k τ_k τ₂ ∂canMeasure (K₂.toBM (K₁.out (K₁.sm.runState (K₁.init a) τ_k))) f)
          (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁)) ≤
      K₁.activeCost a f τ₁ +
        ∫ τ₂, cappedCost K₂ T (K₁.output a τ₁) f τ₂ ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f := fun τ₁ => by
    obtain ⟨k0, hk0_mem, hk0_uniq⟩ := K₁.existsUnique_haltEvent a τ₁
    rw [Finset.sum_eq_single k0]
    · simp only [Set.indicator, hk0_mem, ↓reduceIte]
      have hout1 : K₁.out (K₁.sm.runState (K₁.init a) (takeTranscript k0.1 (Nat.le_of_lt_succ k0.2) τ₁)) =
          K₁.output a τ₁ := by
        unfold HaltingKernel.output
        have hs := K₁.stateAt_eq_of_isDone a τ₁ (Nat.le_of_lt_succ k0.2) le_rfl hk0_mem.2
        change K₁.out (K₁.stateAt a k0.1 (Nat.le_of_lt_succ k0.2) τ₁) = K₁.out (K₁.stateAt a N₁ le_rfl τ₁)
        rw [hs]
      have hc1 : cost1 k0 (takeTranscript k0.1 (Nat.le_of_lt_succ k0.2) τ₁) = K₁.activeCost a f τ₁ := by
        unfold HaltingKernel.activeCost
        let S1 : Finset (Fin N₁) := Finset.univ.filter fun t => t.1 < k0.1
        let S2 : Finset (Fin N₁) := Finset.univ.filter fun t => k0.1 ≤ t.1
        have huniv : (Finset.univ : Finset (Fin N₁)) = S1 ∪ S2 := by
          ext t; simp only [Finset.mem_univ, Finset.mem_union, Finset.mem_filter, true_and, true_iff, S1, S2]; omega
        have hdisj : Disjoint S1 S2 := Finset.disjoint_filter.mpr fun _ _ h1 h2 => by omega
        rw [huniv, Finset.sum_union hdisj]
        have hs2 : ∑ t ∈ S2, (if K₁.isDone (K₁.stateAt a t.1 t.2.le τ₁) then 0 else
            (f (machineAction (K₁.toBM a) τ₁ t) - ⨅ x : UnitBall d, f x.1)) = 0 := Finset.sum_eq_zero fun t ht => by
          have hst_t := K₁.stateAt_eq_of_isDone a τ₁ (Finset.mem_filter.mp ht).2 t.2.le hk0_mem.2
          rw [hst_t]
          change (if K₁.isDone (K₁.sm.runState (K₁.init a) (takeTranscript k0.1 (Nat.le_of_lt_succ k0.2) τ₁))
            then 0 else _) = 0
          rw [hk0_mem.2]; simp
        rw [hs2, add_zero]
        refine (Finset.sum_bij (fun t ht => (⟨t.1, (Finset.mem_filter.mp ht).2⟩ : Fin k0.1))
          (fun _ _ => Finset.mem_univ _)
          (fun x _ y _ h => Fin.ext (by simpa using congrArg Fin.val h))
          (fun j _ => ⟨⟨j.1, Nat.lt_of_lt_of_le j.2 (Nat.le_of_lt_succ k0.2)⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, j.2⟩, rfl⟩)
          (fun t ht => by
            have hnot : K₁.isDone (K₁.stateAt a t.1 t.2.le τ₁) = false := hk0_mem.1 ⟨t.1, (Finset.mem_filter.mp ht).2⟩
            simp only [hnot, Bool.false_eq_true, ↓reduceIte]; rfl)).symm
      rw [hout1]
      have : IsProbabilityMeasure (canMeasure (K₂.toBM (K₁.output a τ₁)) f) := isProbabilityMeasure_canMeasure _ hf
      have hpt2 : ∀ τ₂, Ψ k0 (takeTranscript k0.1 (Nat.le_of_lt_succ k0.2) τ₁) τ₂ ≤
          K₁.activeCost a f τ₁ + cappedCost K₂ T (K₁.output a τ₁) f τ₂ := fun τ₂ => by
        dsimp only [Ψ]; rw [hout1, hc1]
        exact min_add_le_add_min (K₁.activeCost_nonneg a hf τ₁)
      have hL2_i : Integrable (fun τ₂ => Ψ k0 (takeTranscript k0.1 (Nat.le_of_lt_succ k0.2) τ₁) τ₂)
          (canMeasure (K₂.toBM (K₁.output a τ₁)) f) :=
        Integrable.of_bound ((hΨ_meas k0).comp (measurable_const.prodMk measurable_id)).aestronglyMeasurable (T : ℝ)
          (Filter.Eventually.of_forall fun τ₂ => by rw [Real.norm_eq_abs]; exact hΨ_bd k0 _ τ₂)
      have hR2_i : Integrable (fun τ₂ => cappedCost K₂ T (K₁.output a τ₁) f τ₂)
          (canMeasure (K₂.toBM (K₁.output a τ₁)) f) :=
        Integrable.of_bound (measurable_cappedCost K₂ T _ hf).aestronglyMeasurable (T : ℝ)
          (Filter.Eventually.of_forall fun τ₂ => by
            rw [Real.norm_eq_abs, abs_of_nonneg (cappedCost_nonneg K₂ hK₂_mem T _ hf τ₂)]
            exact cappedCost_le_T K₂ T _ f τ₂)
      have hm2 := integral_mono hL2_i ((integrable_const _).add hR2_i) hpt2
      dsimp only [Pi.add_apply] at hm2
      rwa [integral_add (integrable_const _) hR2_i, integral_const, probReal_univ, one_smul] at hm2
    · intro k _ hk_ne
      have hnot : takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ ∉ K₁.haltEvent a k.1 := fun hm => hk_ne (hk0_uniq k hm)
      simp [Set.indicator, hnot]
    · intro h; exact absurd (Finset.mem_univ k0) h
  have : IsProbabilityMeasure (canMeasure (K₁.toBM a) f) := isProbabilityMeasure_canMeasure _ hf
  have hC1_int : Integrable (fun τ₁ => K₁.activeCost a f τ₁) (canMeasure (K₁.toBM a) f) :=
    Integrable.of_bound (K₁.measurable_activeCost a hf).aestronglyMeasurable (N₁ : ℝ)
      (Filter.Eventually.of_forall fun τ₁ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (K₁.activeCost_nonneg a hf τ₁)]; exact K₁.activeCost_le_budget a hf τ₁)
  have hC2_meas : Measurable (fun b : β => ∫ τ₂, cappedCost K₂ T b f τ₂ ∂canMeasure (K₂.toBM b) f) := by
    have hjoint : Measurable (fun p : β × Transcript d N₂ =>
        canDensity (K₂.toBM p.1) f p.2 * cappedCost K₂ T p.1 f p.2) := by
      have hdens : Measurable (fun p : β × Transcript d N₂ => canDensity (K₂.toBM p.1) f p.2) := by
        refine Finset.measurable_prod Finset.univ fun j _ => ?_
        have hact : Measurable (fun p : β × Transcript d N₂ => machineAction (K₂.toBM p.1) p.2 j) :=
          K₂.sm.act_meas.comp (((K₂.sm.measurable_runState j.1).comp
            ((K₂.init_meas.comp measurable_fst).prodMk ((measurable_takeTranscript j.1 j.2.le).comp measurable_snd))).prodMk
            (measurable_fst.comp ((measurable_pi_apply j).comp measurable_snd)))
        have hfy := hf.1.comp hact
        have hb : Measurable (fun p : β × Transcript d N₂ => (p.2 j).2) :=
          measurable_snd.comp ((measurable_pi_apply j).comp measurable_snd)
        have hbf : (fun p : β × Transcript d N₂ => bernFactor f (machineAction (K₂.toBM p.1) p.2 j) (p.2 j).2) =
            fun p => if (p.2 j).2 = true then f (machineAction (K₂.toBM p.1) p.2 j)
              else 1 - f (machineAction (K₂.toBM p.1) p.2 j) := by
          funext p; cases (p.2 j).2 <;> simp [bernFactor]
        rw [hbf]; exact Measurable.ite (hb (measurableSet_singleton true)) hfy (measurable_const.sub hfy)
      have hcc : Measurable (fun p : β × Transcript d N₂ => cappedCost K₂ T p.1 f p.2) := by
        have hact_c : Measurable (fun p : β × Transcript d N₂ => K₂.activeCost p.1 f p.2) := by
          refine Finset.measurable_sum Finset.univ fun j _ => ?_
          have hst := K₂.isDone_meas.comp (K₂.measurable_stateAt j.1 j.2.le)
          have hact : Measurable (fun p : β × Transcript d N₂ => machineAction (K₂.toBM p.1) p.2 j) :=
            K₂.sm.act_meas.comp (((K₂.sm.measurable_runState j.1).comp
              ((K₂.init_meas.comp measurable_fst).prodMk ((measurable_takeTranscript j.1 j.2.le).comp measurable_snd))).prodMk
              (measurable_fst.comp ((measurable_pi_apply j).comp measurable_snd)))
          exact Measurable.ite (hst (measurableSet_singleton true)) measurable_const
            ((hf.1.comp hact).sub measurable_const)
        exact measurable_const.min (hact_c.add (((hf.1.comp K₂.measurable_output).sub measurable_const).const_mul (T : ℝ)))
      exact hdens.mul hcc
    have hrew : (fun b : β => ∫ τ₂, cappedCost K₂ T b f τ₂ ∂canMeasure (K₂.toBM b) f) =
        fun b => ∫ τ₂, canDensity (K₂.toBM b) f τ₂ * cappedCost K₂ T b f τ₂ ∂baseMeasure d N₂ :=
      funext fun b => integral_canMeasure_eq _ hf _
    rw [hrew]
    exact ((show Measurable (Function.uncurry fun b τ₂ =>
        canDensity (K₂.toBM b) f τ₂ * cappedCost K₂ T b f τ₂) from hjoint).stronglyMeasurable.integral_prod_right
      (ν := baseMeasure d N₂)).measurable
  have hC2_int : Integrable (fun τ₁ => ∫ τ₂, cappedCost K₂ T (K₁.output a τ₁) f τ₂
      ∂canMeasure (K₂.toBM (K₁.output a τ₁)) f) (canMeasure (K₁.toBM a) f) :=
    Integrable.of_bound (hC2_meas.comp (K₁.measurable_output_at a)).aestronglyMeasurable (T : ℝ)
      (Filter.Eventually.of_forall fun τ₁ => by
        have : IsProbabilityMeasure (canMeasure (K₂.toBM (K₁.output a τ₁)) f) := isProbabilityMeasure_canMeasure _ hf
        rw [Real.norm_eq_abs, abs_of_nonneg (integral_nonneg fun τ₂ => cappedCost_nonneg K₂ hK₂_mem T _ hf τ₂)]
        calc _ ≤ ∫ _τ₂, (T : ℝ) ∂_ := integral_mono_of_nonneg
              (Filter.Eventually.of_forall fun τ₂ => cappedCost_nonneg K₂ hK₂_mem T _ hf τ₂)
              (integrable_const _) (Filter.Eventually.of_forall fun τ₂ => cappedCost_le_T K₂ T _ f τ₂)
          _ = (T : ℝ) := by simp)
  have hmono_all := integral_mono_of_nonneg
    (Filter.Eventually.of_forall fun τ₁ => Finset.sum_nonneg fun k _ => by
      by_cases h : takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁ ∈ K₁.haltEvent a k.1
      · simp only [Set.indicator, h, ↓reduceIte]
        refine integral_nonneg fun τ₂ => le_min (Nat.cast_nonneg T) ?_
        have hc1_nn : 0 ≤ cost1 k (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁) :=
          Finset.sum_nonneg fun t _ => sub_nonneg.mpr (ciInf_le hbdd
            ⟨machineAction ((K₁.toBM a).take k.1 (Nat.le_of_lt_succ k.2)) (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁) t,
             machineAction_mem ((K₁.toBM a).take k.1 (Nat.le_of_lt_succ k.2)) (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁) t⟩)
        have hc2_nn := K₂.activeCost_nonneg
          (K₁.out (K₁.sm.runState (K₁.init a) (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁))) hf τ₂
        have ho_nn : 0 ≤ f (K₂.output (K₁.out (K₁.sm.runState (K₁.init a) (takeTranscript k.1 (Nat.le_of_lt_succ k.2) τ₁))) τ₂) -
            ⨅ x : UnitBall d, f x.1 :=
          sub_nonneg.mpr (ciInf_le hbdd ⟨_, hK₂_mem _⟩)
        positivity
      · simp [Set.indicator, h])
    (hC1_int.add hC2_int) (Filter.Eventually.of_forall hR_le)
  dsimp only [Pi.add_apply] at hmono_all
  rwa [integral_add hC1_int hC2_int] at hmono_all

end CappedCost

/-! ### Part 2: Constant-Play Validation Kernel (`valKernel`) -/

section ValidationKernel

variable {d : ℕ}

/-- Validation sample count `m_val = ⌈3072 log(2T) / G²⌉` (`main.tex` line 2093). -/
noncomputable def valSteps (T : ℕ) (G : ℝ) : ℕ :=
  Nat.ceil (3072 * Real.log (2 * (T : ℝ)) / G ^ 2)

lemma valSteps_pos {T : ℕ} (hT : 2 ≤ T) {G : ℝ} (hG0 : 0 < G) : 0 < valSteps T G := by
  have hT2 : (2 : ℝ) ≤ T := Nat.cast_le.mpr hT
  have hlog : 0 < Real.log (2 * (T : ℝ)) := Real.log_pos (by linarith)
  exact Nat.ceil_pos.mpr (by positivity)

/-- Constant-play validation kernel: plays `radBallProj 1 x` for `m` rounds and returns the empirical mean. -/
noncomputable def valKernel (d m : ℕ) :
    HaltingKernel d m (EuclideanSpace ℝ (Fin d)) ℝ where
  State := EuclideanSpace ℝ (Fin d) × ℕ × ℝ
  measState := inferInstance
  sm :=
    { act := fun s _ => radBallProj 1 s.1
      act_mem := fun s _ => by
        simpa [UnitBall, Metric.mem_closedBall, dist_zero_right] using norm_radBallProj_le zero_le_one s.1
      act_meas := (continuous_radBallProj zero_lt_one).measurable.comp (measurable_fst.comp measurable_fst)
      next := fun s _ b => if m ≤ s.2.1 then s else (s.1, s.2.1 + 1, s.2.2 + if b then 1 else 0)
      next_meas := by
        have hk : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × ℕ × ℝ) × StepCoin d × Bool => p.1.2.1) :=
          measurable_fst.comp (measurable_snd.comp measurable_fst)
        have hx : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × ℕ × ℝ) × StepCoin d × Bool => p.1.1) :=
          measurable_fst.comp measurable_fst
        have hs : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × ℕ × ℝ) × StepCoin d × Bool => p.1.2.2) :=
          measurable_snd.comp (measurable_snd.comp measurable_fst)
        have hb : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × ℕ × ℝ) × StepCoin d × Bool => if p.2.2 then (1 : ℝ) else 0) :=
          Measurable.ite ((measurable_snd.comp measurable_snd) (measurableSet_singleton true)) measurable_const measurable_const
        exact Measurable.ite (measurableSet_le measurable_const hk) measurable_fst
          (hx.prodMk (((Measurable.of_discrete (f := fun k : ℕ => k + 1)).comp hk).prodMk (hs.add hb))) }
  init := fun x => (x, 0, 0)
  init_meas := measurable_id.prodMk (measurable_const.prodMk measurable_const)
  isDone := fun s => decide (m ≤ s.2.1)
  isDone_meas := (Measurable.of_discrete (f := fun k : ℕ => decide (m ≤ k))).comp (measurable_fst.comp measurable_snd)
  isDone_absorbing := fun s c b h => by
    have hm : m ≤ s.2.1 := of_decide_eq_true h
    simp [hm]
  done_at_N := fun x τ => by
    let nextFn : (EuclideanSpace ℝ (Fin d) × ℕ × ℝ) → StepCoin d → Bool → (EuclideanSpace ℝ (Fin d) × ℕ × ℝ) :=
      fun s _ b => if m ≤ s.2.1 then s else (s.1, s.2.1 + 1, s.2.2 + if b then 1 else 0)
    let sm0 : StateMachine d (EuclideanSpace ℝ (Fin d) × ℕ × ℝ) :=
      { act := fun s _ => radBallProj 1 s.1
        act_mem := fun s _ => by simpa [UnitBall, Metric.mem_closedBall, dist_zero_right] using norm_radBallProj_le zero_le_one s.1
        act_meas := (continuous_radBallProj zero_lt_one).measurable.comp (measurable_fst.comp measurable_fst)
        next := nextFn
        next_meas := by
          have hk : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × ℕ × ℝ) × StepCoin d × Bool => p.1.2.1) :=
            measurable_fst.comp (measurable_snd.comp measurable_fst)
          have hx : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × ℕ × ℝ) × StepCoin d × Bool => p.1.1) :=
            measurable_fst.comp measurable_fst
          have hs : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × ℕ × ℝ) × StepCoin d × Bool => p.1.2.2) :=
            measurable_snd.comp (measurable_snd.comp measurable_fst)
          have hb : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × ℕ × ℝ) × StepCoin d × Bool => if p.2.2 then (1 : ℝ) else 0) :=
            Measurable.ite ((measurable_snd.comp measurable_snd) (measurableSet_singleton true)) measurable_const measurable_const
          exact Measurable.ite (measurableSet_le measurable_const hk) measurable_fst
            (hx.prodMk (((Measurable.of_discrete (f := fun k : ℕ => k + 1)).comp hk).prodMk (hs.add hb))) }
    have hrun : ∀ (k : ℕ) (hk : k ≤ m) (σ : Transcript d k), (sm0.runState (x, 0, 0) σ).2.1 = k := by
      intro k; induction k with
      | zero => intro _ _; rfl
      | succ k ih =>
          intro hk σ
          dsimp only [StateMachine.runState]
          have hprev := ih (Nat.le_of_succ_le hk) (takeTranscript k (Nat.le_succ k) σ)
          dsimp only [sm0, nextFn]
          rw [hprev]; simp only [show ¬(m ≤ k) by omega, ↓reduceIte]
    have hm := hrun m le_rfl τ
    change decide (m ≤ (sm0.runState (x, 0, 0) τ).2.1) = true
    rw [hm]; exact decide_eq_true le_rfl
  out := fun s => s.2.2 / (m : ℝ)
  out_meas := (measurable_snd.comp measurable_snd).div_const (m : ℝ)

lemma valKernel_runState (m : ℕ) (x : EuclideanSpace ℝ (Fin d)) :
    ∀ (k : ℕ), k ≤ m → ∀ (σ : Transcript d k),
      (valKernel d m).sm.runState (x, 0, 0) σ =
        (x, k, ∑ j : Fin k, if (σ j).2 then (1 : ℝ) else 0) := by
  intro k; induction k with
  | zero => intro _ _; rfl
  | succ k ih =>
      intro hk σ
      dsimp only [StateMachine.runState]
      rw [ih (Nat.le_of_succ_le hk) (takeTranscript k (Nat.le_succ k) σ)]
      change (if m ≤ k then _ else (x, k + 1, (∑ j : Fin k, if (takeTranscript k (Nat.le_succ k) σ j).2 then (1 : ℝ) else 0) +
        if (σ ⟨k, Nat.lt_succ_self k⟩).2 then 1 else 0)) = _
      simp only [show ¬(m ≤ k) by omega, ↓reduceIte]
      congr 1; congr 1
      rw [Fin.sum_univ_castSucc]; rfl

/-- Exact spec for `valKernel`: deterministic active cost `m * (f x - f_*)` and Hoeffding tail `≤ 2 (2T)^{-6}`! -/
theorem valKernel_spec {T : ℕ} (hT : 2 ≤ T) {G : ℝ} (hG0 : 0 < G) (_hG1 : G ≤ 1)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ UnitBall d) :
    let m := valSteps T G
    let K := valKernel d m
    let μ := canMeasure (K.toBM x) f
    (∀ τ, K.activeCost x f τ = (m : ℝ) * (f x - ⨅ y : UnitBall d, f y.1)) ∧
    ((μ {τ | G / 16 ≤ |K.output x τ - f x|}).toReal ≤ 2 * (2 * (T : ℝ)) ^ (-6 : ℤ)) := by
  intro m K μ
  have hm_pos : 0 < m := valSteps_pos hT hG0
  have hmR_pos : (0 : ℝ) < m := Nat.cast_pos.mpr hm_pos
  have hx_proj : radBallProj 1 x = x := by
    have hx1 : ‖x‖ ≤ 1 := by simpa [UnitBall, Metric.mem_closedBall, dist_zero_right] using hx
    unfold radBallProj; simp [hx1]
  have hact_eq : ∀ (k : Fin m) (τ : Transcript d m), machineAction (K.toBM x) τ k = x := fun k τ => by
    dsimp [machineAction, HaltingKernel.toBM, StateMachine.toBinarizedMachine, K]
    change radBallProj 1 (((valKernel d m).sm.runState (x, 0, 0) (takeTranscript k.1 k.2.le τ)).1) = x
    rw [valKernel_runState m x k.1 k.2.le]; exact hx_proj
  refine ⟨fun τ => ?_, ?_⟩
  · unfold HaltingKernel.activeCost
    have hterm : ∀ t : Fin m,
        (if K.isDone (K.stateAt x t.1 t.2.le τ) then 0 else (f (machineAction (K.toBM x) τ t) - ⨅ y : UnitBall d, f y.1)) =
        f x - ⨅ y : UnitBall d, f y.1 := fun t => by
      have hst : K.stateAt x t.1 t.2.le τ = (x, t.1, ∑ j : Fin t.1, if (takeTranscript t.1 t.2.le τ j).2 then (1 : ℝ) else 0) :=
        valKernel_runState m x t.1 t.2.le _
      have hnot : K.isDone (K.stateAt x t.1 t.2.le τ) = false := by
        rw [hst]; dsimp only [K, valKernel]
        have ht := t.2
        exact decide_eq_false (by omega)
      simp only [hnot, Bool.false_eq_true, ↓reduceIte, hact_eq t τ]
    simp_rw [hterm]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  · -- Apply `canMeasure_azuma_hoeffding` with `g k hk τ₁ c bit = (if bit then 1 else 0) - f x`!
    let g : ∀ k : ℕ, k < m → Transcript d k → StepCoin d → Bool → ℝ :=
      fun _ _ _ _ bit => (if bit then (1 : ℝ) else 0) - f x
    have hg_meas : ∀ k (hk : k < m), Measurable (fun p : Transcript d k × StepCoin d × Bool => g k hk p.1 p.2.1 p.2.2) :=
      fun _ _ => (Measurable.ite ((measurable_snd.comp measurable_snd) (measurableSet_singleton true))
        measurable_const measurable_const).sub measurable_const
    have hbd : ∀ k (hk : k < m) τ₁ c bit, |g k hk τ₁ c bit| ≤ 1 := fun _ _ _ _ bit => by
      have hfx := hf.2.2 x hx
      dsimp [g]; cases bit <;> rw [abs_le] <;> constructor <;> simp <;> linarith
    have hzero : ∀ k (hk : k < m) (τ₁ : Transcript d k),
        ∫ c, (f ((K.toBM x).choose ⟨k, hk⟩ τ₁ c) * g k hk τ₁ c true +
          (1 - f ((K.toBM x).choose ⟨k, hk⟩ τ₁ c)) * g k hk τ₁ c false) ∂stepCoinLaw d = 0 := fun k hk τ₁ => by
      have hch : ∀ c, (K.toBM x).choose ⟨k, hk⟩ τ₁ c = x := fun c => by
        dsimp [HaltingKernel.toBM, StateMachine.toBinarizedMachine, K]
        change radBallProj 1 (((valKernel d m).sm.runState (x, 0, 0) τ₁).1) = x
        rw [valKernel_runState m x k hk.le τ₁]; exact hx_proj
      have hpt0 : ∀ c, f ((K.toBM x).choose ⟨k, hk⟩ τ₁ c) * g k hk τ₁ c true +
          (1 - f ((K.toBM x).choose ⟨k, hk⟩ τ₁ c)) * g k hk τ₁ c false = 0 := fun c => by
        rw [hch c]; dsimp [g]; simp; ring
      simp_rw [hpt0]; simp
    have hV : 0 < ∑ _k ∈ Finset.range m, (1 : ℝ) ^ 2 := by simp [hmR_pos]
    have haz := canMeasure_azuma_hoeffding (K.toBM x) hf m le_rfl g hg_meas (fun _ => 1)
      (fun _ => zero_le_one) hbd hzero (t := (m : ℝ) * (G / 16)) (by positivity) hV
    have hset_eq : {τ : Transcript d m | G / 16 ≤ |K.output x τ - f x|} =
        {τ : Transcript d m | (m : ℝ) * (G / 16) ≤ |∑ k : Fin m,
          g k.1 k.2 (takeTranscript k.1 k.2.le τ) (τ k).1 (τ k).2|} := by
      ext τ; simp only [Set.mem_ofPred_eq]
      have hout_eq : K.output x τ = (∑ k : Fin m, if (τ k).2 then (1 : ℝ) else 0) / (m : ℝ) := by
        unfold HaltingKernel.output
        change ((valKernel d m).sm.runState (x, 0, 0) τ).2.2 / (m : ℝ) = _
        rw [valKernel_runState m x m le_rfl τ]
      have hsum_eq : ∑ k : Fin m, g k.1 k.2 (takeTranscript k.1 k.2.le τ) (τ k).1 (τ k).2 =
          (m : ℝ) * (K.output x τ - f x) := by
        dsimp [g]; rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hout_eq]
        field_simp [hmR_pos.ne']
      rw [hsum_eq, abs_mul, abs_of_pos hmR_pos]
      exact ⟨fun h => mul_le_mul_of_nonneg_left h hmR_pos.le, fun h => le_of_mul_le_mul_left h hmR_pos⟩
    rw [hset_eq]
    have hsum1 : ∑ _k ∈ Finset.range m, (1 : ℝ) ^ 2 = (m : ℝ) := by simp
    rw [hsum1] at haz
    have hexp_le : Real.exp (-((m : ℝ) * (G / 16)) ^ 2 / (2 * (m : ℝ))) ≤ (2 * (T : ℝ)) ^ (-6 : ℤ) := by
      have hT2 : (2 : ℝ) ≤ T := Nat.cast_le.mpr hT
      have h2T_pos : 0 < 2 * (T : ℝ) := by linarith
      have hm_ge : 3072 * Real.log (2 * (T : ℝ)) / G ^ 2 ≤ (m : ℝ) := Nat.le_ceil _
      have hexp_ge : 6 * Real.log (2 * (T : ℝ)) ≤ ((m : ℝ) * (G / 16)) ^ 2 / (2 * (m : ℝ)) := by
        have hrew : ((m : ℝ) * (G / 16)) ^ 2 / (2 * (m : ℝ)) = (m : ℝ) * G ^ 2 / 512 := by
          field_simp [hmR_pos.ne']; ring
        rw [hrew, le_div_iff₀ (by norm_num : (0 : ℝ) < 512)]
        have h1 := (div_le_iff₀ (sq_pos_of_pos hG0)).mp hm_ge
        linarith
      have hpow_eq : (2 * (T : ℝ)) ^ (-6 : ℤ) = Real.exp (-(6 * Real.log (2 * (T : ℝ)))) := by
        rw [show (-6 : ℤ) = -((6 : ℕ) : ℤ) by rfl, zpow_neg, zpow_natCast, Real.exp_neg,
          show (6 : ℝ) = ((6 : ℕ) : ℝ) by norm_num, Real.exp_nat_mul, Real.exp_log h2T_pos]
      rw [hpow_eq, neg_div]; exact Real.exp_le_exp.mpr (by linarith)
    exact le_trans haz (mul_le_mul_of_nonneg_left hexp_le (by norm_num))

end ValidationKernel

/-! ### Part 3: Trial-Amplified Level Kernel (`levelKernel`) -/

section LevelKernel

variable {d : ℕ}

/-- Number of independent trials per level `m_tr = ⌈10 log(2T)⌉` (`main.tex` line 2092). -/
noncomputable def levelTrials (T : ℕ) : ℕ :=
  Nat.ceil (10 * Real.log (2 * (T : ℝ)))

lemma levelTrials_pos {T : ℕ} (hT : 2 ≤ T) : 0 < levelTrials T := by
  have hT2 : (2 : ℝ) ≤ T := Nat.cast_le.mpr hT
  exact Nat.ceil_pos.mpr (mul_pos (by norm_num) (Real.log_pos (by linarith)))

/-- Level loop state `(warm_c, best_x, best_hat)`. -/
abbrev LvlState (d : ℕ) :=
  EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) × ℝ

/-- Single trial: run `stageKernel d G C₀` from `warm_c`, validate with `valKernel`, keep smaller estimate. -/
noncomputable def trialKernel (d T : ℕ) (G C₀ : ℝ) :
    HaltingKernel d (stageBudget d G C₀ + valSteps T G) (LvlState d) (LvlState d) :=
  let K_st : HaltingKernel d (stageBudget d G C₀) (LvlState d) (LvlState d × EuclideanSpace ℝ (Fin d)) :=
    ((stageKernel d G C₀).comapIn (fun st : LvlState d => st.1) measurable_fst).withInput
  let K_val : HaltingKernel d (valSteps T G) (LvlState d × EuclideanSpace ℝ (Fin d)) (LvlState d) :=
    (((valKernel d (valSteps T G)).comapIn (fun p : LvlState d × EuclideanSpace ℝ (Fin d) => p.2)
      measurable_snd).withInput).mapOut
      (fun q =>
        let st := q.1.1; let x_cand := q.1.2; let μ_hat := q.2
        if μ_hat < st.2.2 then (st.1, x_cand, μ_hat) else st)
      (by
        have hst : Measurable (fun q : (LvlState d × EuclideanSpace ℝ (Fin d)) × ℝ => q.1.1) :=
          measurable_fst.comp measurable_fst
        have hx : Measurable (fun q : (LvlState d × EuclideanSpace ℝ (Fin d)) × ℝ => q.1.2) :=
          measurable_snd.comp measurable_fst
        have hμ : Measurable (fun q : (LvlState d × EuclideanSpace ℝ (Fin d)) × ℝ => q.2) := measurable_snd
        have hbh : Measurable (fun q : (LvlState d × EuclideanSpace ℝ (Fin d)) × ℝ => q.1.1.2.2) :=
          measurable_snd.comp (measurable_snd.comp hst)
        exact Measurable.ite (measurableSet_lt hμ hbh)
          ((measurable_fst.comp hst).prodMk (hx.prodMk hμ)) hst)
  K_st.comp K_val

/-- Budget of `levelKernel d T G C₀`. -/
noncomputable abbrev levelBudget (d T : ℕ) (G C₀ : ℝ) : ℕ :=
  (stageBudget d G C₀ + valSteps T G) * levelTrials T

/-- Trial-amplified level kernel (`main.tex` lines 2091–2095). -/
noncomputable def levelKernel (d T : ℕ) (G C₀ : ℝ) :
    HaltingKernel d (levelBudget d T G C₀) (EuclideanSpace ℝ (Fin d)) (EuclideanSpace ℝ (Fin d)) :=
  ((iterKernel (trialKernel d T G C₀) (levelTrials T)).comapIn
    (fun c : EuclideanSpace ℝ (Fin d) => (c, radBallProj 1 c, (2 : ℝ)))
    (measurable_id.prodMk (((continuous_radBallProj zero_lt_one).measurable).prodMk measurable_const))).mapOut
    (fun st : LvlState d => radBallProj 1 st.2.1)
    ((continuous_radBallProj zero_lt_one).measurable.comp (measurable_fst.comp measurable_snd))

lemma levelKernel_out_mem (d T : ℕ) (G C₀ : ℝ) (s : (levelKernel d T G C₀).State) :
    (levelKernel d T G C₀).out s ∈ UnitBall d := by
  unfold levelKernel HaltingKernel.mapOut
  dsimp only
  simpa [UnitBall, Metric.mem_closedBall, dist_zero_right] using norm_radBallProj_le zero_le_one _

/-- **Level kernel specification (`main.tex` lines 2098–2111)**:
From a warm start `c ∈ UnitBall d` with `f c ≤ f_* + G`, `levelKernel d T G C₀` returns a point
`c' ∈ UnitBall d` such that:
1. `P(f(c') - f_* > (3/4) G) ≤ (2 T)^{-3}`,
2. `E[activeCost] ≤ 11 * log(2T) * (C_st * d^{17/6} * (log(e d / G))^214 / G + 320 * log(2T) / G)`. -/
theorem levelKernel_spec (C₀ C_st : ℝ)
    (hstage : ∀ {d : ℕ}, 1 ≤ d → ∀ {G : ℝ}, 0 < G → G ≤ 1 →
      ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
        ∀ {c : EuclideanSpace ℝ (Fin d)}, c ∈ UnitBall d →
          f c ≤ (⨅ x : UnitBall d, f x.1) + G →
          let K := stageKernel d G C₀
          let μ := canMeasure (K.toBM c) f
          (∀ τ, K.output c τ ∈ UnitBall d) ∧
          (∫ τ, (f (K.output c τ) - ⨅ x : UnitBall d, f x.1) ∂μ ≤ G / 10) ∧
          ((μ {τ | G / 2 < f (K.output c τ) - ⨅ x : UnitBall d, f x.1}).toReal ≤ 1 / 3) ∧
          (∫ τ, K.activeCost c f τ ∂μ ≤
            C_st * (d : ℝ) ^ ((17 : ℝ) / 6) * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 / G))
    {d T : ℕ} (hd : 1 ≤ d) (hT : 2 ≤ T) {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {c : EuclideanSpace ℝ (Fin d)} (hc_ball : c ∈ UnitBall d)
    (hfc : f c ≤ (⨅ x : UnitBall d, f x.1) + G) :
    let K := levelKernel d T G C₀
    let μ := canMeasure (K.toBM c) f
    (∀ τ, K.output c τ ∈ UnitBall d) ∧
    ((μ {τ | (3 / 4 : ℝ) * G < f (K.output c τ) - ⨅ x : UnitBall d, f x.1}).toReal ≤ (2 * (T : ℝ)) ^ (-3 : ℤ)) ∧
    (∫ τ, K.activeCost c f τ ∂μ ≤
      11 * Real.log (2 * (T : ℝ)) *
        (C_st * (d : ℝ) ^ ((17 : ℝ) / 6) * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 / G +
          320 * Real.log (2 * (T : ℝ)) / G)) := by
  intro K μ
  have hT2 : (2 : ℝ) ≤ T := Nat.cast_le.mpr hT
  have h2T_ge4 : (4 : ℝ) ≤ 2 * (T : ℝ) := by linarith
  have hlog2T_ge1 : 1 ≤ Real.log (2 * (T : ℝ)) := by
    have he4 : Real.exp 1 ≤ 2 * (T : ℝ) := le_trans (by linarith [Real.exp_one_lt_d9]) h2T_ge4
    calc (1 : ℝ) = Real.log (Real.exp 1) := (Real.log_exp 1).symm
      _ ≤ Real.log (2 * (T : ℝ)) := Real.log_le_log (Real.exp_pos 1) he4
  have hlog2T_pos : 0 < Real.log (2 * (T : ℝ)) := by linarith
  let fstar : ℝ := ⨅ x : UnitBall d, f x.1
  let K_tr := trialKernel d T G C₀
  let m_tr := levelTrials T
  let m_val := valSteps T G
  have hstage_c := hstage hd hG0 hG1 hf hc_ball hfc
  obtain ⟨hst_mem, hst_sub, hst_tail, hst_cost⟩ := hstage_c
  -- Helper: invariant `st.1 = c ∧ st.2.1 ∈ UnitBall d` preserved by `K_tr`:
  let Inv : LvlState d → Prop := fun st => st.1 = c ∧ st.2.1 ∈ UnitBall d
  have hInv_pres : ∀ st, Inv st → ∀ τ, Inv (K_tr.output st τ) := fun st ⟨h1, h2⟩ τ => by
    dsimp [K_tr]; unfold trialKernel; dsimp only
    let K_st : HaltingKernel d (stageBudget d G C₀) (LvlState d) (LvlState d × EuclideanSpace ℝ (Fin d)) :=
      ((stageKernel d G C₀).comapIn (fun st : LvlState d => st.1) measurable_fst).withInput
    let K_val : HaltingKernel d (valSteps T G) (LvlState d × EuclideanSpace ℝ (Fin d)) (LvlState d) :=
      (((valKernel d (valSteps T G)).comapIn (fun p : LvlState d × EuclideanSpace ℝ (Fin d) => p.2)
        measurable_snd).withInput).mapOut
        (fun q =>
          let st := q.1.1; let x_cand := q.1.2; let μ_hat := q.2
          if μ_hat < st.2.2 then (st.1, x_cand, μ_hat) else st)
        (by
          have hst : Measurable (fun q : (LvlState d × EuclideanSpace ℝ (Fin d)) × ℝ => q.1.1) :=
            measurable_fst.comp measurable_fst
          have hx : Measurable (fun q : (LvlState d × EuclideanSpace ℝ (Fin d)) × ℝ => q.1.2) :=
            measurable_snd.comp measurable_fst
          have hμ : Measurable (fun q : (LvlState d × EuclideanSpace ℝ (Fin d)) × ℝ => q.2) := measurable_snd
          have hbh : Measurable (fun q : (LvlState d × EuclideanSpace ℝ (Fin d)) × ℝ => q.1.1.2.2) :=
            measurable_snd.comp (measurable_snd.comp hst)
          exact Measurable.ite (measurableSet_lt hμ hbh)
            ((measurable_fst.comp hst).prodMk (hx.prodMk hμ)) hst)
    obtain ⟨τ₁, τ₂, hcomp⟩ := HaltingKernel.exists_output_comp K_st K_val st τ
    change Inv ((K_st.comp K_val).output st τ)
    rw [hcomp]
    set p := K_st.output st τ₁
    have hp1 : p.1 = st := by dsimp [p, K_st]; rw [HaltingKernel.output_withInput]
    have hp2 : p.2 ∈ UnitBall d := by
      dsimp [p, K_st]; rw [HaltingKernel.output_withInput, HaltingKernel.output_comapIn, h1]
      exact hst_mem _
    dsimp only [K_val]
    rw [HaltingKernel.output_mapOut, HaltingKernel.output_withInput]
    split_ifs
    · exact ⟨hp1 ▸ h1, hp2⟩
    · exact ⟨hp1 ▸ h1, hp1 ▸ h2⟩
  have hst0_inv : Inv (c, radBallProj 1 c, (2 : ℝ)) :=
    ⟨rfl, by simpa [UnitBall, Metric.mem_closedBall, dist_zero_right] using norm_radBallProj_le zero_le_one c⟩
  have hInv_k : ∀ k τ, Inv ((iterKernel K_tr k).output (c, radBallProj 1 c, (2 : ℝ)) τ) := fun k τ =>
    iterKernel_preserves_indexed K_tr (fun _ => Inv) (fun _ st hst τ' => hInv_pres st hst τ') k _ hst0_inv τ
  -- Single-trial properties for ANY `st` with `Inv st`:
  have htrial_spec : ∀ st, Inv st →
      let μ1 := canMeasure (K_tr.toBM st) f
      -- (a) Expected activeCost per trial:
      (∫ τ, K_tr.activeCost st f τ ∂μ1 ≤
        C_st * (d : ℝ) ^ ((17 : ℝ) / 6) * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 / G +
          320 * Real.log (2 * (T : ℝ)) / G) ∧
      -- (b) `P(best_hat' > f_* + 9G/16)` contracts by `1/2`!
      (∫ τ, (if fstar + (9 / 16 : ℝ) * G < (K_tr.output st τ).2.2 then (1 : ℝ) else 0) ∂μ1 ≤
        (1 / 2 : ℝ) * (if fstar + (9 / 16 : ℝ) * G < st.2.2 then (1 : ℝ) else 0)) ∧
      -- (c) `P(f(best_x') > best_hat' + G/16)` grows by at most `2 * (2T)^{-6}`!
      (∫ τ, (if (K_tr.output st τ).2.2 + G / 16 < f (K_tr.output st τ).2.1 then (1 : ℝ) else 0) ∂μ1 ≤
        (if st.2.2 + G / 16 < f st.2.1 then (1 : ℝ) else 0) + 2 * (2 * (T : ℝ)) ^ (-6 : ℤ)) := by
    intro st ⟨hst1, hst2⟩ μ1
    let K_st : HaltingKernel d (stageBudget d G C₀) (LvlState d) (LvlState d × EuclideanSpace ℝ (Fin d)) :=
      ((stageKernel d G C₀).comapIn (fun s : LvlState d => s.1) measurable_fst).withInput
    let K_val : HaltingKernel d m_val (LvlState d × EuclideanSpace ℝ (Fin d)) (LvlState d) :=
      (((valKernel d m_val).comapIn (fun p : LvlState d × EuclideanSpace ℝ (Fin d) => p.2)
        measurable_snd).withInput).mapOut
        (fun q => if q.2 < q.1.1.2.2 then (q.1.1.1, q.1.2, q.2) else q.1.1)
        (by
          have hst_m : Measurable (fun q : (LvlState d × EuclideanSpace ℝ (Fin d)) × ℝ => q.1.1) :=
            measurable_fst.comp measurable_fst
          have hx_m : Measurable (fun q : (LvlState d × EuclideanSpace ℝ (Fin d)) × ℝ => q.1.2) :=
            measurable_snd.comp measurable_fst
          have hμ_m : Measurable (fun q : (LvlState d × EuclideanSpace ℝ (Fin d)) × ℝ => q.2) := measurable_snd
          have hbh_m : Measurable (fun q : (LvlState d × EuclideanSpace ℝ (Fin d)) × ℝ => q.1.1.2.2) :=
            measurable_snd.comp (measurable_snd.comp hst_m)
          exact Measurable.ite (measurableSet_lt hμ_m hbh_m)
            ((measurable_fst.comp hst_m).prodMk (hx_m.prodMk hμ_m)) hst_m)
    have hKtr_eq : K_tr = K_st.comp K_val := rfl
    have hKst_bm : K_st.toBM st = (stageKernel d G C₀).toBM c := by
      dsimp [K_st]; rw [HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn, hst1]
    have hKst_out : ∀ τ₁, K_st.output st τ₁ = (st, (stageKernel d G C₀).output c τ₁) := fun τ₁ => by
      dsimp [K_st]; rw [HaltingKernel.output_withInput, HaltingKernel.output_comapIn, hst1]
    set μ_st := canMeasure ((stageKernel d G C₀).toBM c) f
    have : IsProbabilityMeasure μ_st := isProbabilityMeasure_canMeasure _ hf
    have h2T_6 : 2 * (2 * (T : ℝ)) ^ (-6 : ℤ) ≤ 1 / 6 := by
      have h1 : (2 * (T : ℝ)) ^ (6 : ℕ) ≥ 4 ^ 6 := pow_le_pow_left₀ (by norm_num) h2T_ge4 6
      rw [show (-6 : ℤ) = -((6 : ℕ) : ℤ) by rfl, zpow_neg, zpow_natCast]
      have h2 : ((2 * (T : ℝ)) ^ (6 : ℕ))⁻¹ ≤ ((4 : ℝ) ^ (6 : ℕ))⁻¹ :=
        inv_anti₀ (by norm_num) h1
      norm_num at h2 ⊢; linarith
    refine ⟨?_, ?_, ?_⟩
    · -- (a) Expected activeCost of `K_tr`:
      dsimp only [μ1]
      rw [hKtr_eq, HaltingKernel.expected_activeCost_comp K_st K_val st hf]
      have hc1 : ∫ τ₁, K_st.activeCost st f τ₁ ∂canMeasure (K_st.toBM st) f ≤
          C_st * (d : ℝ) ^ ((17 : ℝ) / 6) * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 / G := by
        have ha1 : ∀ τ₁, K_st.activeCost st f τ₁ = (stageKernel d G C₀).activeCost c f τ₁ := fun τ₁ => by
          dsimp [K_st]; rw [HaltingKernel.activeCost_withInput, HaltingKernel.activeCost_comapIn, hst1]
        rw [hKst_bm]; simp_rw [ha1]; exact hst_cost
      have hc2 : ∫ τ₁, (∫ τ₂, K_val.activeCost (K_st.output st τ₁) f τ₂ ∂canMeasure (K_val.toBM (K_st.output st τ₁)) f)
            ∂canMeasure (K_st.toBM st) f ≤ 320 * Real.log (2 * (T : ℝ)) / G := by
        rw [hKst_bm]; simp_rw [hKst_out]
        have hinner : ∀ τ₁, ∫ τ₂, K_val.activeCost (st, (stageKernel d G C₀).output c τ₁) f τ₂
              ∂canMeasure (K_val.toBM (st, (stageKernel d G C₀).output c τ₁)) f =
            (m_val : ℝ) * (f ((stageKernel d G C₀).output c τ₁) - fstar) := fun τ₁ => by
          set x := (stageKernel d G C₀).output c τ₁
          have hbm2 : K_val.toBM (st, x) = (valKernel d m_val).toBM x := by
            dsimp [K_val]; rw [HaltingKernel.toBM_mapOut, HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
          have hact2 : ∀ τ₂, K_val.activeCost (st, x) f τ₂ = (valKernel d m_val).activeCost x f τ₂ := fun τ₂ => by
            dsimp [K_val]; rw [HaltingKernel.activeCost_mapOut, HaltingKernel.activeCost_withInput, HaltingKernel.activeCost_comapIn]
          rw [hbm2]; simp_rw [hact2]
          have : IsProbabilityMeasure (canMeasure ((valKernel d m_val).toBM x) f) := isProbabilityMeasure_canMeasure _ hf
          have hdet : ∀ τ₂, (valKernel d m_val).activeCost x f τ₂ = (m_val : ℝ) * (f x - fstar) :=
            (valKernel_spec hT hG0 hG1 hf (hst_mem τ₁)).1
          simp_rw [hdet]; rw [integral_const, probReal_univ, one_smul]
        simp_rw [hinner]
        rw [integral_const_mul]
        have hm_le : (m_val : ℝ) ≤ 3200 * Real.log (2 * (T : ℝ)) / G ^ 2 := by
          have h1 : (m_val : ℝ) ≤ 3072 * Real.log (2 * (T : ℝ)) / G ^ 2 + 1 :=
            (Nat.ceil_lt_add_one (by positivity)).le
          have hge1 : 1 ≤ 128 * Real.log (2 * (T : ℝ)) / G ^ 2 := by
            rw [one_le_div (sq_pos_of_pos hG0)]
            have hG2 : G ^ 2 ≤ 1 := pow_le_one₀ hG0.le hG1
            nlinarith [hlog2T_ge1]
          linarith [show 3072 * Real.log (2 * (T : ℝ)) / G ^ 2 + 128 * Real.log (2 * (T : ℝ)) / G ^ 2 =
            3200 * Real.log (2 * (T : ℝ)) / G ^ 2 by ring]
        calc (m_val : ℝ) * ∫ τ₁, (f ((stageKernel d G C₀).output c τ₁) - fstar) ∂μ_st
            ≤ (3200 * Real.log (2 * (T : ℝ)) / G ^ 2) * (G / 10) := by
              have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
                ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
              have hnn : 0 ≤ ∫ τ₁, (f ((stageKernel d G C₀).output c τ₁) - fstar) ∂μ_st :=
                integral_nonneg fun τ₁ => sub_nonneg.mpr (ciInf_le hbdd ⟨_, hst_mem τ₁⟩)
              exact mul_le_mul hm_le hst_sub hnn (by positivity)
          _ = 320 * Real.log (2 * (T : ℝ)) / G := by field_simp [hG0.ne']; ring
      linarith
    · -- (b) Contraction of `P(best_hat > f_* + 9G/16)`:
      let Φb : LvlState d → ℝ := fun s => if fstar + (9 / 16 : ℝ) * G < s.2.2 then 1 else 0
      have hΦb_m : Measurable Φb :=
        Measurable.ite (measurableSet_lt measurable_const (measurable_snd.comp measurable_snd)) measurable_const measurable_const
      rw [hKtr_eq]
      have hcomp := HaltingKernel.integral_comp_out K_st K_val st hf hΦb_m (C := 1)
        (fun s => by dsimp [Φb]; split_ifs <;> norm_num)
      change ∫ τ, Φb ((K_st.comp K_val).output st τ) ∂canMeasure ((K_st.comp K_val).toBM st) f ≤ _
      rw [hcomp, hKst_bm]; simp_rw [hKst_out]
      by_cases hbad : fstar + (9 / 16 : ℝ) * G < st.2.2
      · simp only [hbad, ↓reduceIte, mul_one]
        set BadSt : Set (Transcript d (stageBudget d G C₀)) :=
          {τ₁ | G / 2 < f ((stageKernel d G C₀).output c τ₁) - fstar}
        have hBadSt_m : MeasurableSet BadSt :=
          measurableSet_lt measurable_const ((hf.1.comp ((stageKernel d G C₀).measurable_output_at c)).sub measurable_const)
        have hpt1 : ∀ τ₁, ∫ τ₂, Φb (K_val.output (st, (stageKernel d G C₀).output c τ₁) τ₂)
              ∂canMeasure (K_val.toBM (st, (stageKernel d G C₀).output c τ₁)) f ≤
            BadSt.indicator (fun _ => (1 : ℝ)) τ₁ + 2 * (2 * (T : ℝ)) ^ (-6 : ℤ) := fun τ₁ => by
          set x := (stageKernel d G C₀).output c τ₁
          have : IsProbabilityMeasure (canMeasure (K_val.toBM (st, x)) f) := isProbabilityMeasure_canMeasure _ hf
          by_cases hx_bad : G / 2 < f x - fstar
          · have hmem : τ₁ ∈ BadSt := hx_bad
            rw [Set.indicator_of_mem hmem]
            have hle1 : ∫ τ₂, Φb (K_val.output (st, x) τ₂) ∂canMeasure (K_val.toBM (st, x)) f ≤ 1 := by
              calc _ ≤ ∫ _τ₂, (1 : ℝ) ∂_ := integral_mono_of_nonneg
                    (Filter.Eventually.of_forall fun _ => by dsimp [Φb]; split_ifs <;> norm_num)
                    (integrable_const _) (Filter.Eventually.of_forall fun _ => by dsimp [Φb]; split_ifs <;> norm_num)
                _ = 1 := by simp
            linarith [show (0 : ℝ) ≤ 2 * (2 * (T : ℝ)) ^ (-6 : ℤ) by positivity]
          · have hnot : τ₁ ∉ BadSt := hx_bad
            rw [Set.indicator_of_notMem hnot, zero_add]
            push Not at hx_bad
            have hbm2 : K_val.toBM (st, x) = (valKernel d m_val).toBM x := by
              dsimp [K_val]; rw [HaltingKernel.toBM_mapOut, HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
            have hout2 : ∀ τ₂, (K_val.output (st, x) τ₂).2.2 = min ((valKernel d m_val).output x τ₂) st.2.2 := fun τ₂ => by
              dsimp [K_val]; rw [HaltingKernel.output_mapOut, HaltingKernel.output_withInput, HaltingKernel.output_comapIn]
              split_ifs with hlt
              · exact (min_eq_left hlt.le).symm
              · push Not at hlt; exact (min_eq_right hlt).symm
            rw [hbm2]
            set μ2 := canMeasure ((valKernel d m_val).toBM x) f
            have : IsProbabilityMeasure μ2 := isProbabilityMeasure_canMeasure _ hf
            set BadV : Set (Transcript d m_val) := {τ₂ | G / 16 ≤ |(valKernel d m_val).output x τ₂ - f x|}
            have hBadV_m : MeasurableSet BadV :=
              measurableSet_le measurable_const (continuous_abs.measurable.comp (((valKernel d m_val).measurable_output_at x).sub measurable_const))
            have hpt2 : ∀ τ₂, Φb (K_val.output (st, x) τ₂) ≤ BadV.indicator (fun _ => (1 : ℝ)) τ₂ := fun τ₂ => by
              dsimp only [Φb]; rw [hout2 τ₂]
              by_cases hv : τ₂ ∈ BadV
              · rw [Set.indicator_of_mem hv]; split_ifs <;> norm_num
              · rw [Set.indicator_of_notMem hv]
                simp only [BadV, Set.mem_ofPred_eq, not_le] at hv
                have hμ_le : (valKernel d m_val).output x τ₂ < fstar + (9 / 16 : ℝ) * G := by
                  linarith [(abs_lt.mp hv).2, hx_bad]
                have hmin_le : min ((valKernel d m_val).output x τ₂) st.2.2 ≤ fstar + (9 / 16 : ℝ) * G :=
                  le_trans (min_le_left _ _) hμ_le.le
                simp [not_lt.mpr hmin_le]
            calc ∫ τ₂, Φb (K_val.output (st, x) τ₂) ∂μ2
                ≤ ∫ τ₂, BadV.indicator (1 : Transcript d m_val → ℝ) τ₂ ∂μ2 := integral_mono_of_nonneg
                  (Filter.Eventually.of_forall fun _ => by dsimp [Φb]; split_ifs <;> norm_num)
                  ((integrable_const (1 : ℝ)).indicator hBadV_m) (Filter.Eventually.of_forall hpt2)
              _ = (μ2 BadV).toReal := by rw [integral_indicator_one hBadV_m, Measure.real_def]
              _ ≤ 2 * (2 * (T : ℝ)) ^ (-6 : ℤ) := (valKernel_spec hT hG0 hG1 hf (hst_mem τ₁)).2
        have hmono := integral_mono_of_nonneg (μ := μ_st)
          (Filter.Eventually.of_forall fun _ => integral_nonneg fun _ => by dsimp [Φb]; split_ifs <;> norm_num)
          (((integrable_const (1 : ℝ) (μ := μ_st)).indicator hBadSt_m).add (integrable_const _ (μ := μ_st)))
          (Filter.Eventually.of_forall hpt1)
        dsimp only [Pi.add_apply] at hmono
        have hBadSt_int : ∫ τ₁, BadSt.indicator (fun _ => (1 : ℝ)) τ₁ ∂μ_st = (μ_st BadSt).toReal := by
          change ∫ τ₁, BadSt.indicator (1 : Transcript d (stageBudget d G C₀) → ℝ) τ₁ ∂μ_st = _
          rw [integral_indicator_one hBadSt_m, Measure.real_def]
        rw [integral_add ((integrable_const (1 : ℝ) (μ := μ_st)).indicator hBadSt_m) (integrable_const _ (μ := μ_st)),
          hBadSt_int, integral_const, probReal_univ, one_smul] at hmono
        linarith [hmono, hst_tail, h2T_6]
      · -- Already `st.2.2 ≤ f_* + 9G/16`, and `best_hat'` only decreases (`min`), so integrand is `0`!
        simp only [hbad, ↓reduceIte, mul_zero]
        have hzero_all : ∀ τ₁ τ₂, Φb (K_val.output (st, (stageKernel d G C₀).output c τ₁) τ₂) = 0 := fun τ₁ τ₂ => by
          dsimp [Φb, K_val]
          rw [HaltingKernel.output_mapOut, HaltingKernel.output_withInput, HaltingKernel.output_comapIn]
          push Not at hbad
          split_ifs with h1 h2 <;> try rfl
          · linarith
          · linarith
        simp_rw [hzero_all]; simp
    · -- (c) Additive drift of `P(f(best_x) > best_hat + G/16)`:
      let Φc : LvlState d → ℝ := fun s => if s.2.2 + G / 16 < f s.2.1 then 1 else 0
      have hΦc_m : Measurable Φc :=
        Measurable.ite (measurableSet_lt ((measurable_snd.comp measurable_snd).add measurable_const)
          (hf.1.comp (measurable_fst.comp measurable_snd))) measurable_const measurable_const
      rw [hKtr_eq]
      have hcomp := HaltingKernel.integral_comp_out K_st K_val st hf hΦc_m (C := 1)
        (fun s => by dsimp [Φc]; split_ifs <;> norm_num)
      change ∫ τ, Φc ((K_st.comp K_val).output st τ) ∂canMeasure ((K_st.comp K_val).toBM st) f ≤ _
      rw [hcomp, hKst_bm]; simp_rw [hKst_out]
      by_cases hbad : st.2.2 + G / 16 < f st.2.1
      · simp only [hbad, ↓reduceIte]
        have hle1 : ∀ τ₁, ∫ τ₂, Φc (K_val.output (st, (stageKernel d G C₀).output c τ₁) τ₂)
              ∂canMeasure (K_val.toBM (st, (stageKernel d G C₀).output c τ₁)) f ≤ 1 := fun τ₁ => by
          have : IsProbabilityMeasure (canMeasure (K_val.toBM (st, (stageKernel d G C₀).output c τ₁)) f) :=
            isProbabilityMeasure_canMeasure _ hf
          calc _ ≤ ∫ _τ₂, (1 : ℝ) ∂_ := integral_mono_of_nonneg
                (Filter.Eventually.of_forall fun _ => by dsimp [Φc]; split_ifs <;> norm_num)
                (integrable_const _) (Filter.Eventually.of_forall fun _ => by dsimp [Φc]; split_ifs <;> norm_num)
            _ = 1 := by simp
        calc _ ≤ ∫ _τ₁, (1 : ℝ) ∂μ_st := integral_mono_of_nonneg
              (Filter.Eventually.of_forall fun _ => integral_nonneg fun _ => by dsimp [Φc]; split_ifs <;> norm_num)
              (integrable_const _) (Filter.Eventually.of_forall hle1)
          _ = 1 := by simp
          _ ≤ 1 + 2 * (2 * (T : ℝ)) ^ (-6 : ℤ) := by linarith [show (0 : ℝ) ≤ 2 * (2 * (T : ℝ)) ^ (-6 : ℤ) by positivity]
      · simp only [hbad, ↓reduceIte, zero_add]
        push Not at hbad
        have hpt1 : ∀ τ₁, ∫ τ₂, Φc (K_val.output (st, (stageKernel d G C₀).output c τ₁) τ₂)
              ∂canMeasure (K_val.toBM (st, (stageKernel d G C₀).output c τ₁)) f ≤ 2 * (2 * (T : ℝ)) ^ (-6 : ℤ) := fun τ₁ => by
          set x := (stageKernel d G C₀).output c τ₁
          have hbm2 : K_val.toBM (st, x) = (valKernel d m_val).toBM x := by
            dsimp [K_val]; rw [HaltingKernel.toBM_mapOut, HaltingKernel.toBM_withInput, HaltingKernel.toBM_comapIn]
          rw [hbm2]
          set μ2 := canMeasure ((valKernel d m_val).toBM x) f
          have : IsProbabilityMeasure μ2 := isProbabilityMeasure_canMeasure _ hf
          set BadV : Set (Transcript d m_val) := {τ₂ | G / 16 ≤ |(valKernel d m_val).output x τ₂ - f x|}
          have hBadV_m : MeasurableSet BadV :=
            measurableSet_le measurable_const (continuous_abs.measurable.comp (((valKernel d m_val).measurable_output_at x).sub measurable_const))
          have hpt2 : ∀ τ₂, Φc (K_val.output (st, x) τ₂) ≤ BadV.indicator (fun _ => (1 : ℝ)) τ₂ := fun τ₂ => by
            dsimp only [Φc, K_val]
            rw [HaltingKernel.output_mapOut, HaltingKernel.output_withInput, HaltingKernel.output_comapIn]
            by_cases hv : τ₂ ∈ BadV
            · rw [Set.indicator_of_mem hv]; split_ifs <;> norm_num
            · rw [Set.indicator_of_notMem hv]
              simp only [BadV, Set.mem_ofPred_eq, not_le] at hv
              have hfx_le : f x ≤ (valKernel d m_val).output x τ₂ + G / 16 := by linarith [(abs_lt.mp hv).1]
              split_ifs with hlt h1 h2
              · linarith
              · rfl
              · linarith
              · rfl
          calc ∫ τ₂, Φc (K_val.output (st, x) τ₂) ∂μ2
              ≤ ∫ τ₂, BadV.indicator (1 : Transcript d m_val → ℝ) τ₂ ∂μ2 := integral_mono_of_nonneg
                (Filter.Eventually.of_forall fun _ => by dsimp [Φc]; split_ifs <;> norm_num)
                ((integrable_const (1 : ℝ)).indicator hBadV_m) (Filter.Eventually.of_forall hpt2)
            _ = (μ2 BadV).toReal := by rw [integral_indicator_one hBadV_m, Measure.real_def]
            _ ≤ 2 * (2 * (T : ℝ)) ^ (-6 : ℤ) := (valKernel_spec hT hG0 hG1 hf (hst_mem τ₁)).2
        calc _ ≤ ∫ _τ₁, (2 * (2 * (T : ℝ)) ^ (-6 : ℤ)) ∂μ_st := integral_mono_of_nonneg
              (Filter.Eventually.of_forall fun _ => integral_nonneg fun _ => by dsimp [Φc]; split_ifs <;> norm_num)
              (integrable_const _) (Filter.Eventually.of_forall hpt1)
          _ = 2 * (2 * (T : ℝ)) ^ (-6 : ℤ) := by simp
  -- Induct over `k ≤ m_tr` steps of `iterKernel K_tr k` for (a) cost, (b) `best_hat` failure, (c) `val` failure!
  set st₀ : LvlState d := (c, radBallProj 1 c, (2 : ℝ))
  let Φb : LvlState d → ℝ := fun s => if fstar + (9 / 16 : ℝ) * G < s.2.2 then 1 else 0
  let Φc : LvlState d → ℝ := fun s => if s.2.2 + G / 16 < f s.2.1 then 1 else 0
  have hΦb_m : Measurable Φb :=
    Measurable.ite (measurableSet_lt measurable_const (measurable_snd.comp measurable_snd)) measurable_const measurable_const
  have hΦc_m : Measurable Φc :=
    Measurable.ite (measurableSet_lt ((measurable_snd.comp measurable_snd).add measurable_const)
      (hf.1.comp (measurable_fst.comp measurable_snd))) measurable_const measurable_const
  set C_tr : ℝ := C_st * (d : ℝ) ^ ((17 : ℝ) / 6) * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 / G +
      320 * Real.log (2 * (T : ℝ)) / G
  have hind : ∀ k : ℕ,
      let μk := canMeasure ((iterKernel K_tr k).toBM st₀) f
      (∫ τ, (iterKernel K_tr k).activeCost st₀ f τ ∂μk ≤ (k : ℝ) * C_tr) ∧
      (∫ τ, Φb ((iterKernel K_tr k).output st₀ τ) ∂μk ≤ (1 / 2 : ℝ) ^ k) ∧
      (∫ τ, Φc ((iterKernel K_tr k).output st₀ τ) ∂μk ≤ (k : ℝ) * (2 * (2 * (T : ℝ)) ^ (-6 : ℤ))) := by
    intro k; induction k with
    | zero =>
        have : IsProbabilityMeasure (canMeasure ((iterKernel K_tr 0).toBM st₀) f) := isProbabilityMeasure_canMeasure _ hf
        have h0_out : ∀ τ : Transcript d 0, (iterKernel K_tr 0).output st₀ τ = st₀ := fun _ => rfl
        have h0_act : ∀ τ : Transcript d 0, (iterKernel K_tr 0).activeCost st₀ f τ = 0 := fun _ => by
          unfold HaltingKernel.activeCost; simp
        refine ⟨by simp_rw [h0_act]; simp, ?_, ?_⟩
        · simp_rw [h0_out]; rw [integral_const, probReal_univ, one_smul]; dsimp [Φb]; split_ifs <;> norm_num
        · simp_rw [h0_out]; rw [integral_const, probReal_univ, one_smul]
          have hst0_f : f (radBallProj 1 c) ≤ (2 : ℝ) + G / 16 := by
            have hmem : radBallProj 1 c ∈ UnitBall d := by
              simpa [UnitBall, Metric.mem_closedBall, dist_zero_right] using norm_radBallProj_le zero_le_one c
            linarith [(hf.2.2 _ hmem).2, hG0]
          dsimp [Φc, st₀]; simp [not_lt.mpr hst0_f]
    | succ k ih =>
        obtain ⟨ih_c, ih_b, ih_v⟩ := ih
        set μk := canMeasure ((iterKernel K_tr k).toBM st₀) f
        have : IsProbabilityMeasure μk := isProbabilityMeasure_canMeasure _ hf
        refine ⟨?_, ?_, ?_⟩
        · change ∫ τ, ((iterKernel K_tr k).comp K_tr).activeCost st₀ f τ
              ∂canMeasure (((iterKernel K_tr k).comp K_tr).toBM st₀) f ≤ _
          rw [HaltingKernel.expected_activeCost_comp (iterKernel K_tr k) K_tr st₀ hf]
          have hstep : ∫ τ₁, (∫ τ₂, K_tr.activeCost ((iterKernel K_tr k).output st₀ τ₁) f τ₂
                ∂canMeasure (K_tr.toBM ((iterKernel K_tr k).output st₀ τ₁)) f) ∂μk ≤ C_tr := by
            calc _ ≤ ∫ _τ₁, C_tr ∂μk := integral_mono_of_nonneg
                  (Filter.Eventually.of_forall fun τ₁ => integral_nonneg fun τ₂ => K_tr.activeCost_nonneg _ hf τ₂)
                  (integrable_const _) (Filter.Eventually.of_forall fun τ₁ => (htrial_spec _ (hInv_k k τ₁)).1)
              _ = C_tr := by simp
          push_cast; linarith
        · change ∫ τ, Φb (((iterKernel K_tr k).comp K_tr).output st₀ τ)
              ∂canMeasure (((iterKernel K_tr k).comp K_tr).toBM st₀) f ≤ _
          rw [HaltingKernel.integral_comp_out (iterKernel K_tr k) K_tr st₀ hf hΦb_m (C := 1)
            (fun s => by dsimp [Φb]; split_ifs <;> norm_num)]
          have hΦb_int : Integrable (fun τ₁ => Φb ((iterKernel K_tr k).output st₀ τ₁)) μk :=
            Integrable.of_bound (hΦb_m.comp ((iterKernel K_tr k).measurable_output_at st₀)).aestronglyMeasurable 1
              (Filter.Eventually.of_forall fun τ₁ => by dsimp [Φb]; split_ifs <;> norm_num)
          have hmono := integral_mono_of_nonneg
            (Filter.Eventually.of_forall fun _ => integral_nonneg fun _ => by dsimp [Φb]; split_ifs <;> norm_num)
            (hΦb_int.const_mul (1 / 2 : ℝ))
            (Filter.Eventually.of_forall fun τ₁ => (htrial_spec _ (hInv_k k τ₁)).2.1)
          rw [integral_const_mul] at hmono
          rw [pow_succ']; exact le_trans hmono (mul_le_mul_of_nonneg_left ih_b (by norm_num))
        · change ∫ τ, Φc (((iterKernel K_tr k).comp K_tr).output st₀ τ)
              ∂canMeasure (((iterKernel K_tr k).comp K_tr).toBM st₀) f ≤ _
          rw [HaltingKernel.integral_comp_out (iterKernel K_tr k) K_tr st₀ hf hΦc_m (C := 1)
            (fun s => by dsimp [Φc]; split_ifs <;> norm_num)]
          have hΦc_int : Integrable (fun τ₁ => Φc ((iterKernel K_tr k).output st₀ τ₁)) μk :=
            Integrable.of_bound (hΦc_m.comp ((iterKernel K_tr k).measurable_output_at st₀)).aestronglyMeasurable 1
              (Filter.Eventually.of_forall fun τ₁ => by dsimp [Φc]; split_ifs <;> norm_num)
          have hmono := integral_mono_of_nonneg
            (Filter.Eventually.of_forall fun _ => integral_nonneg fun _ => by dsimp [Φc]; split_ifs <;> norm_num)
            (hΦc_int.add (integrable_const _))
            (Filter.Eventually.of_forall fun τ₁ => (htrial_spec _ (hInv_k k τ₁)).2.2)
          dsimp only [Pi.add_apply] at hmono
          rw [integral_add hΦc_int (integrable_const _), integral_const, probReal_univ, one_smul] at hmono
          push_cast; linarith
  obtain ⟨hc_mtr, hb_mtr, hv_mtr⟩ := hind m_tr
  have hbm_eq : K.toBM c = (iterKernel K_tr m_tr).toBM st₀ := by
    dsimp only [K, levelKernel, K_tr, m_tr, st₀]
    rw [HaltingKernel.toBM_mapOut, HaltingKernel.toBM_comapIn]
  have hout_eq : ∀ τ, K.output c τ = ((iterKernel K_tr m_tr).output st₀ τ).2.1 := fun τ => by
    dsimp only [K, levelKernel, K_tr, m_tr, st₀]
    rw [HaltingKernel.output_mapOut, HaltingKernel.output_comapIn]
    have hmem := (hInv_k m_tr τ).2
    have hn1 : ‖((iterKernel K_tr m_tr).output st₀ τ).2.1‖ ≤ 1 := by
      simpa [UnitBall, Metric.mem_closedBall, dist_zero_right] using hmem
    set z := ((iterKernel K_tr m_tr).output st₀ τ).2.1
    change radBallProj 1 z = z
    unfold radBallProj; simp [hn1]
  have hact_eq : ∀ τ, K.activeCost c f τ = (iterKernel K_tr m_tr).activeCost st₀ f τ := fun τ => by
    dsimp only [K, levelKernel, K_tr, m_tr, st₀]
    rw [HaltingKernel.activeCost_mapOut, HaltingKernel.activeCost_comapIn]
  have hm_tr_le : (m_tr : ℝ) ≤ 11 * Real.log (2 * (T : ℝ)) := by
    have h1 : (m_tr : ℝ) ≤ 10 * Real.log (2 * (T : ℝ)) + 1 := (Nat.ceil_lt_add_one (by positivity)).le
    linarith [hlog2T_ge1]
  refine ⟨fun τ => levelKernel_out_mem d T G C₀ _, ?_, ?_⟩
  · -- Tail probability `≤ (1/2)^{m_tr} + m_tr * 2 * (2T)^{-6} ≤ (2T)^{-3}`:
    set E := {τ : Transcript d (levelBudget d T G C₀) | (3 / 4 : ℝ) * G < f (K.output c τ) - fstar}
    have hE_m : MeasurableSet E :=
      measurableSet_lt measurable_const ((hf.1.comp (K.measurable_output_at c)).sub measurable_const)
    have hμ_eq : μ = canMeasure ((iterKernel K_tr m_tr).toBM st₀) f := by dsimp [μ]; rw [hbm_eq]
    rw [hμ_eq]
    have hpt_ind : ∀ τ, E.indicator (fun _ => (1 : ℝ)) τ ≤
        Φb ((iterKernel K_tr m_tr).output st₀ τ) + Φc ((iterKernel K_tr m_tr).output st₀ τ) := fun τ => by
      by_cases hτ : τ ∈ E
      · rw [Set.indicator_of_mem hτ]
        simp only [E, Set.mem_ofPred_eq, hout_eq] at hτ
        dsimp only [Φb, Φc]
        by_cases h1 : fstar + (9 / 16 : ℝ) * G < ((iterKernel K_tr m_tr).output st₀ τ).2.2
        · simp only [h1, ↓reduceIte]; split_ifs <;> norm_num
        · push Not at h1
          have h2 : ((iterKernel K_tr m_tr).output st₀ τ).2.2 + G / 16 < f ((iterKernel K_tr m_tr).output st₀ τ).2.1 := by
            linarith
          simp only [h2, ↓reduceIte]; split_ifs <;> norm_num
      · rw [Set.indicator_of_notMem hτ]; dsimp [Φb, Φc]; split_ifs <;> norm_num
    have : IsProbabilityMeasure (canMeasure ((iterKernel K_tr m_tr).toBM st₀) f) :=
      isProbabilityMeasure_canMeasure _ hf
    have hΦb_i : Integrable (fun τ => Φb ((iterKernel K_tr m_tr).output st₀ τ)) (canMeasure ((iterKernel K_tr m_tr).toBM st₀) f) :=
      Integrable.of_bound (hΦb_m.comp ((iterKernel K_tr m_tr).measurable_output_at st₀)).aestronglyMeasurable 1
        (Filter.Eventually.of_forall fun _ => by dsimp [Φb]; split_ifs <;> norm_num)
    have hΦc_i : Integrable (fun τ => Φc ((iterKernel K_tr m_tr).output st₀ τ)) (canMeasure ((iterKernel K_tr m_tr).toBM st₀) f) :=
      Integrable.of_bound (hΦc_m.comp ((iterKernel K_tr m_tr).measurable_output_at st₀)).aestronglyMeasurable 1
        (Filter.Eventually.of_forall fun _ => by dsimp [Φc]; split_ifs <;> norm_num)
    have hmono := integral_mono ((integrable_const (1 : ℝ)).indicator hE_m) (hΦb_i.add hΦc_i) hpt_ind
    dsimp only [Pi.add_apply] at hmono
    change ∫ τ, E.indicator (1 : Transcript d (levelBudget d T G C₀) → ℝ) τ
      ∂canMeasure ((iterKernel K_tr m_tr).toBM st₀) f ≤ _ at hmono
    rw [integral_indicator_one hE_m, Measure.real_def, integral_add hΦb_i hΦc_i] at hmono
    -- `(1/2)^{m_tr} ≤ (2T)^{-5} ≤ (1/2) (2T)^{-3}` and `m_tr * 2 * (2T)^{-6} ≤ (1/2) (2T)^{-3}`!
    have hhalf_pow : (1 / 2 : ℝ) ^ m_tr ≤ (2 * (T : ℝ)) ^ (-5 : ℤ) := by
      have hlog2 : (1 / 2 : ℝ) ≤ Real.log 2 := by
        have h1 : Real.exp (1 / 2 : ℝ) ≤ 2 := by
          have h2 : Real.exp 1 ≤ 4 := by linarith [Real.exp_one_lt_d9]
          have hsq : Real.exp (1 / 2 : ℝ) ^ 2 = Real.exp 1 := by rw [sq, ← Real.exp_add]; norm_num
          nlinarith [Real.exp_pos (1 / 2 : ℝ)]
        calc (1 / 2 : ℝ) = Real.log (Real.exp (1 / 2 : ℝ)) := (Real.log_exp _).symm
          _ ≤ Real.log 2 := Real.log_le_log (Real.exp_pos _) h1
      have hm_ge : 10 * Real.log (2 * (T : ℝ)) ≤ (m_tr : ℝ) := Nat.le_ceil _
      have h1 : (1 / 2 : ℝ) ^ m_tr = Real.exp (-(m_tr : ℝ) * Real.log 2) := by
        rw [neg_mul, Real.exp_neg, Real.exp_nat_mul, Real.exp_log (by norm_num : (0 : ℝ) < 2), one_div, inv_pow]
      have h2 : (2 * (T : ℝ)) ^ (-5 : ℤ) = Real.exp (-(5 * Real.log (2 * (T : ℝ)))) := by
        rw [show (-5 : ℤ) = -((5 : ℕ) : ℤ) by rfl, zpow_neg, zpow_natCast, Real.exp_neg,
          show (5 : ℝ) = ((5 : ℕ) : ℝ) by norm_num, Real.exp_nat_mul, Real.exp_log (by linarith : (0 : ℝ) < 2 * T)]
      rw [h1, h2]; exact Real.exp_le_exp.mpr (by nlinarith)
    have ht1 : (2 * (T : ℝ)) ^ (-5 : ℤ) ≤ (1 / 2 : ℝ) * (2 * (T : ℝ)) ^ (-3 : ℤ) := by
      have hsq : (2 : ℝ) ≤ (2 * (T : ℝ)) ^ (2 : ℕ) := by nlinarith [h2T_ge4]
      rw [show (-5 : ℤ) = -((5 : ℕ) : ℤ) by rfl, show (-3 : ℤ) = -((3 : ℕ) : ℤ) by rfl,
        zpow_neg, zpow_neg, zpow_natCast, zpow_natCast]
      have heq : (2 * (T : ℝ)) ^ (5 : ℕ) = (2 * (T : ℝ)) ^ (2 : ℕ) * (2 * (T : ℝ)) ^ (3 : ℕ) := by ring
      rw [heq, mul_inv]
      have hinv : ((2 * (T : ℝ)) ^ (2 : ℕ))⁻¹ ≤ 1 / 2 := by rw [one_div]; exact inv_anti₀ (by norm_num) hsq
      exact mul_le_mul_of_nonneg_right hinv (by positivity)
    have ht2 : (m_tr : ℝ) * (2 * (2 * (T : ℝ)) ^ (-6 : ℤ)) ≤ (1 / 2 : ℝ) * (2 * (T : ℝ)) ^ (-3 : ℤ) := by
      have hlog4 : Real.log 4 ≤ 1.4 := by
        have h4e : (4 : ℝ) ≤ Real.exp 1.4 := by
          have hsum := Real.sum_le_exp_of_nonneg (x := (1.4 : ℝ)) (by norm_num) 6
          simp [Finset.sum_range_succ, Nat.factorial] at hsum; norm_num at hsum; linarith
        calc Real.log 4 ≤ Real.log (Real.exp 1.4) := Real.log_le_log (by norm_num) h4e
          _ = 1.4 := Real.log_exp _
      have hlog_x : Real.log (2 * (T : ℝ)) ≤ (2 * (T : ℝ)) / 4 + 0.4 := by
        have hsp : Real.log (2 * (T : ℝ)) = Real.log 4 + Real.log ((2 * (T : ℝ)) / 4) := by
          rw [← Real.log_mul (by norm_num) (by linarith)]; congr 1; ring
        have h1 : Real.log ((2 * (T : ℝ)) / 4) ≤ (2 * (T : ℝ)) / 4 - 1 :=
          Real.log_le_sub_one_of_pos (by linarith)
        linarith
      have hpoly : 22 * ((2 * (T : ℝ)) / 4 + 0.4) ≤ (1 / 2 : ℝ) * (2 * (T : ℝ)) ^ (3 : ℕ) := by
        have h4 := h2T_ge4
        nlinarith [sq_nonneg (2 * (T : ℝ) - 4)]
      have hm2_le : (m_tr : ℝ) * 2 ≤ (1 / 2 : ℝ) * (2 * (T : ℝ)) ^ (3 : ℕ) := by linarith
      rw [show (-6 : ℤ) = -((6 : ℕ) : ℤ) by rfl, show (-3 : ℤ) = -((3 : ℕ) : ℤ) by rfl,
        zpow_neg, zpow_neg, zpow_natCast, zpow_natCast]
      have heq : (2 * (T : ℝ)) ^ (6 : ℕ) = (2 * (T : ℝ)) ^ (3 : ℕ) * (2 * (T : ℝ)) ^ (3 : ℕ) := by ring
      rw [heq, mul_inv]
      have hdiv : (m_tr : ℝ) * (2 * (((2 * (T : ℝ)) ^ (3 : ℕ))⁻¹ * ((2 * (T : ℝ)) ^ (3 : ℕ))⁻¹)) =
          ((m_tr : ℝ) * 2 * ((2 * (T : ℝ)) ^ (3 : ℕ))⁻¹) * ((2 * (T : ℝ)) ^ (3 : ℕ))⁻¹ := by ring
      rw [hdiv]
      refine mul_le_mul_of_nonneg_right ?_ (by positivity)
      rw [mul_inv_le_iff₀ (by positivity)]; linarith
    linarith [hmono, hb_mtr, hv_mtr, hhalf_pow, ht1, ht2]
  · -- Expected activeCost `≤ 11 log(2T) * C_tr`:
    rw [show μ = canMeasure ((iterKernel K_tr m_tr).toBM st₀) f by dsimp [μ]; rw [hbm_eq]]
    simp_rw [hact_eq]
    have hCtr_nn : 0 ≤ C_tr := by
      have hnn : 0 ≤ ∫ τ, (iterKernel K_tr m_tr).activeCost st₀ f τ ∂canMeasure ((iterKernel K_tr m_tr).toBM st₀) f :=
        integral_nonneg fun τ => (iterKernel K_tr m_tr).activeCost_nonneg st₀ hf τ
      have hm0 : (0 : ℝ) < m_tr := Nat.cast_pos.mpr (levelTrials_pos hT)
      nlinarith [hc_mtr, hnn, hm0]
    exact le_trans hc_mtr (mul_le_mul_of_nonneg_right hm_tr_le hCtr_nn)

end LevelKernel

/-! ### Part 4: Geometric `3/4`-Reduction Meta-Algorithm & Theorem 4 (`thm:stoch`, Eq. (7)) -/

section GeometricMeta

/-- Number of geometric `3/4`-reduction levels `R_max` until `(3/4)^{R_max} ≤ d^{17/12} / √T`. -/
noncomputable def metaLevels (d T : ℕ) : ℕ :=
  Nat.ceil (Real.log (Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12)) / Real.log (4 / 3))

/-- Play budget of the last `k` geometric `3/4`-reduction levels (`r = R_max - k, ..., R_max - 1`). -/
noncomputable def metaTailBudget (d T R_max : ℕ) (C₀ : ℝ) : ℕ → ℕ
  | 0 => 0
  | k + 1 => levelBudget d T ((3 / 4 : ℝ) ^ (R_max - (k + 1))) C₀ + metaTailBudget d T R_max C₀ k

/-- Recursive tail kernel executing the last `k` geometric `3/4`-reduction levels (`r = R_max - k, ..., R_max - 1`). -/
noncomputable def metaTailKernel (d T R_max : ℕ) (C₀ : ℝ) :
    ∀ k : ℕ, HaltingKernel d (metaTailBudget d T R_max C₀ k) (EuclideanSpace ℝ (Fin d)) (EuclideanSpace ℝ (Fin d))
  | 0 => (HaltingKernel.pure (fun c : EuclideanSpace ℝ (Fin d) => c) measurable_id).mapOut
      (fun c => radBallProj 1 c) (continuous_radBallProj zero_lt_one).measurable
  | k + 1 => (levelKernel d T ((3 / 4 : ℝ) ^ (R_max - (k + 1))) C₀).comp (metaTailKernel d T R_max C₀ k)

lemma metaTailKernel_out_mem (d T R_max : ℕ) (C₀ : ℝ) :
    ∀ (k : ℕ) (s : (metaTailKernel d T R_max C₀ k).State),
      (metaTailKernel d T R_max C₀ k).out s ∈ UnitBall d := by
  intro k; induction k with
  | zero =>
      intro s; dsimp only [metaTailKernel, HaltingKernel.mapOut, HaltingKernel.pure, id]
      simpa [UnitBall, Metric.mem_closedBall, dist_zero_right] using norm_radBallProj_le zero_le_one s
  | succ k ih =>
      intro s; dsimp only [metaTailKernel, HaltingKernel.comp]
      cases s with
      | inl s₁ => exact ih _
      | inr s₂ => exact ih s₂

/-- Backward induction for `metaTailKernel` capped cost over the last `k ≤ R_max` levels. -/
private lemma metaTailKernel_cappedCost_le (C₀ C_st : ℝ)
    (hstage : ∀ {d : ℕ}, 1 ≤ d → ∀ {G : ℝ}, 0 < G → G ≤ 1 →
      ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
        ∀ {c : EuclideanSpace ℝ (Fin d)}, c ∈ UnitBall d →
          f c ≤ (⨅ x : UnitBall d, f x.1) + G →
          let K := stageKernel d G C₀
          let μ := canMeasure (K.toBM c) f
          (∀ τ, K.output c τ ∈ UnitBall d) ∧
          (∫ τ, (f (K.output c τ) - ⨅ x : UnitBall d, f x.1) ∂μ ≤ G / 10) ∧
          ((μ {τ | G / 2 < f (K.output c τ) - ⨅ x : UnitBall d, f x.1}).toReal ≤ 1 / 3) ∧
          (∫ τ, K.activeCost c f τ ∂μ ≤
            C_st * (d : ℝ) ^ ((17 : ℝ) / 6) * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 / G))
    (hCst_pos : 0 < C_st)
    {d T : ℕ} (hd : 1 ≤ d) (hT2_nat : 2 ≤ T)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f) (R_max : ℕ) :
    ∀ k : ℕ, k ≤ R_max →
      ∀ c ∈ UnitBall d, f c ≤ (⨅ x : UnitBall d, f x.1) + (3 / 4 : ℝ) ^ (R_max - k) →
        ∫ τ, cappedCost (metaTailKernel d T R_max C₀ k) T c f τ
            ∂canMeasure ((metaTailKernel d T R_max C₀ k).toBM c) f ≤
          (T : ℝ) * (3 / 4 : ℝ) ^ R_max +
            ∑ j ∈ Finset.range k,
              (11 * Real.log (2 * (T : ℝ)) *
                (C_st * (d : ℝ) ^ ((17 : ℝ) / 6) *
                  (Real.log (Real.exp 1 * (d : ℝ) / (3 / 4 : ℝ) ^ (R_max - (j + 1)))) ^ 214 /
                    (3 / 4 : ℝ) ^ (R_max - (j + 1)) +
                  320 * Real.log (2 * (T : ℝ)) / (3 / 4 : ℝ) ^ (R_max - (j + 1))) +
                (T : ℝ) * (2 * (T : ℝ)) ^ (-3 : ℤ)) := by
  have hd1 : (1 : ℝ) ≤ d := Nat.one_le_cast.mpr hd
  have hT2 : (2 : ℝ) ≤ T := Nat.cast_le.mpr hT2_nat
  have hlog2T_nn : 0 ≤ Real.log (2 * (T : ℝ)) := Real.log_nonneg (by linarith)
  let fstar : ℝ := ⨅ x : UnitBall d, f x.1
  let lvlCost : ℕ → ℝ := fun r =>
    let G := (3 / 4 : ℝ) ^ r
    11 * Real.log (2 * (T : ℝ)) *
      (C_st * (d : ℝ) ^ ((17 : ℝ) / 6) * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 / G +
        320 * Real.log (2 * (T : ℝ)) / G) + (T : ℝ) * (2 * (T : ℝ)) ^ (-3 : ℤ)
  intro k; induction k with
  | zero =>
      intro _ c hc hfc
      have : IsProbabilityMeasure (canMeasure ((metaTailKernel d T R_max C₀ 0).toBM c) f) :=
        isProbabilityMeasure_canMeasure _ hf
      have hpt0 : ∀ τ : Transcript d 0, cappedCost (metaTailKernel d T R_max C₀ 0) T c f τ ≤
          (T : ℝ) * (3 / 4 : ℝ) ^ R_max := fun τ => by
        unfold cappedCost
        have hact0 : (metaTailKernel d T R_max C₀ 0).activeCost c f τ = 0 := by
          unfold HaltingKernel.activeCost
          change ∑ _t : Fin 0, _ = 0
          simp
        have hout0 : (metaTailKernel d T R_max C₀ 0).output c τ = c := by
          unfold HaltingKernel.output
          change radBallProj 1 c = c
          have hc1 : ‖c‖ ≤ 1 := by simpa [UnitBall, Metric.mem_closedBall, dist_zero_right] using hc
          unfold radBallProj; simp [hc1]
        rw [hact0, hout0, zero_add]
        rw [Nat.sub_zero] at hfc
        exact le_trans (min_le_right _ _)
          (mul_le_mul_of_nonneg_left (by linarith) (Nat.cast_nonneg T))
      simp only [Finset.range_zero, Finset.sum_empty, add_zero]
      calc _ ≤ ∫ _τ, ((T : ℝ) * (3 / 4 : ℝ) ^ R_max) ∂_ := integral_mono_of_nonneg
            (Filter.Eventually.of_forall fun τ => cappedCost_nonneg _ (metaTailKernel_out_mem d T R_max C₀ 0) T c hf τ)
            (integrable_const _) (Filter.Eventually.of_forall hpt0)
        _ = _ := by rw [integral_const, probReal_univ, one_smul]
  | succ k ih =>
      intro hk_le c hc hfc
      let r := R_max - (k + 1)
      let G := (3 / 4 : ℝ) ^ r
      have hG0 : 0 < G := pow_pos (by norm_num) r
      have hG1 : G ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
      have hr_succ : R_max - k = r + 1 := by omega
      have hG_next : (3 / 4 : ℝ) ^ (R_max - k) = (3 / 4 : ℝ) * G := by
        rw [hr_succ, pow_succ]; ring
      let K_lvl := levelKernel d T G C₀
      let K_tail := metaTailKernel d T R_max C₀ k
      have hcomp := expected_cappedCost_comp_le K_lvl K_tail (metaTailKernel_out_mem d T R_max C₀ k) c T hf
      have ⟨hlvl_mem, hlvl_tail, hlvl_cost⟩ := levelKernel_spec C₀ C_st hstage hd hT2_nat hG0 hG1 hf hc hfc
      let μ1 := canMeasure (K_lvl.toBM c) f
      have : IsProbabilityMeasure μ1 := isProbabilityMeasure_canMeasure _ hf
      let BadN : Set (Transcript d (levelBudget d T G C₀)) :=
        {τ₁ | (3 / 4 : ℝ) * G < f (K_lvl.output c τ₁) - fstar}
      have hBadN_m : MeasurableSet BadN :=
        measurableSet_lt measurable_const ((hf.1.comp (K_lvl.measurable_output_at c)).sub measurable_const)
      let B_next : ℝ := (T : ℝ) * (3 / 4 : ℝ) ^ R_max + ∑ j ∈ Finset.range k, lvlCost (R_max - (j + 1))
      have hB_nn : 0 ≤ B_next := by
        dsimp only [B_next]
        have hsum_nn : 0 ≤ ∑ j ∈ Finset.range k, lvlCost (R_max - (j + 1)) := Finset.sum_nonneg fun j _ => by
          dsimp only [lvlCost]
          have hg0 : 0 < (3 / 4 : ℝ) ^ (R_max - (j + 1)) := pow_pos (by norm_num) _
          have hg1 : (3 / 4 : ℝ) ^ (R_max - (j + 1)) ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
          have hlog_nn : 0 ≤ Real.log (Real.exp 1 * (d : ℝ) / (3 / 4 : ℝ) ^ (R_max - (j + 1))) :=
            Real.log_nonneg (by rw [one_le_div hg0]; nlinarith [Real.exp_one_gt_d9])
          positivity
        positivity
      have hpt1 : ∀ τ₁, ∫ τ₂, cappedCost K_tail T (K_lvl.output c τ₁) f τ₂
            ∂canMeasure (K_tail.toBM (K_lvl.output c τ₁)) f ≤
          B_next + BadN.indicator (fun _ => (T : ℝ)) τ₁ := fun τ₁ => by
        by_cases hb : τ₁ ∈ BadN
        · rw [Set.indicator_of_mem hb]
          have : IsProbabilityMeasure (canMeasure (K_tail.toBM (K_lvl.output c τ₁)) f) :=
            isProbabilityMeasure_canMeasure _ hf
          have hleT : ∫ τ₂, cappedCost K_tail T (K_lvl.output c τ₁) f τ₂
              ∂canMeasure (K_tail.toBM (K_lvl.output c τ₁)) f ≤ (T : ℝ) := by
            calc _ ≤ ∫ _τ₂, (T : ℝ) ∂_ := integral_mono_of_nonneg
                  (Filter.Eventually.of_forall fun τ₂ => cappedCost_nonneg K_tail (metaTailKernel_out_mem d T R_max C₀ k) T _ hf τ₂)
                  (integrable_const _) (Filter.Eventually.of_forall fun τ₂ => cappedCost_le_T K_tail T _ f τ₂)
              _ = (T : ℝ) := by rw [integral_const, probReal_univ, one_smul]
          linarith
        · rw [Set.indicator_of_notMem hb, add_zero]
          simp only [BadN, Set.mem_ofPred_eq, not_lt] at hb
          exact ih (Nat.le_of_succ_le hk_le) (K_lvl.output c τ₁) (hlvl_mem τ₁) (by rw [hG_next]; linarith)
      have hmono := integral_mono_of_nonneg (μ := μ1)
        (Filter.Eventually.of_forall fun τ₁ => integral_nonneg fun τ₂ =>
          cappedCost_nonneg K_tail (metaTailKernel_out_mem d T R_max C₀ k) T _ hf τ₂)
        ((integrable_const B_next (μ := μ1)).add ((integrable_const (T : ℝ) (μ := μ1)).indicator hBadN_m))
        (Filter.Eventually.of_forall hpt1)
      dsimp only [Pi.add_apply] at hmono
      rw [integral_add (integrable_const B_next (μ := μ1)) ((integrable_const (T : ℝ) (μ := μ1)).indicator hBadN_m),
        integral_const, probReal_univ, one_smul, integral_indicator_const _ hBadN_m, smul_eq_mul, Measure.real_def] at hmono
      have htail_m : (μ1 BadN).toReal * (T : ℝ) ≤ (T : ℝ) * (2 * (T : ℝ)) ^ (-3 : ℤ) := by
        rw [mul_comm]; exact mul_le_mul_of_nonneg_left hlvl_tail (Nat.cast_nonneg T)
      rw [Finset.sum_range_succ, ← add_assoc]
      change ∫ τ, cappedCost (K_lvl.comp K_tail) T c f τ ∂canMeasure ((K_lvl.comp K_tail).toBM c) f ≤
        B_next + lvlCost r
      have hcost_r : (∫ τ₁, K_lvl.activeCost c f τ₁ ∂μ1) + (μ1 BadN).toReal * (T : ℝ) ≤ lvlCost r := by
        dsimp only [lvlCost]; exact add_le_add hlvl_cost htail_m
      linarith [hcomp, hmono, hcost_r]

/-- Pure algebraic bound for the geometric `3/4`-reduction total cost in Theorem 4. -/
private lemma meta_geom_sum_bound {C_st : ℝ} (hCst_pos : 0 < C_st)
    {d T : ℕ} (hd : 1 ≤ d) (hT2_nat : 2 ≤ T)
    (hratio_lt : (d : ℝ) ^ ((17 : ℝ) / 12) / Real.sqrt (T : ℝ) < 1) :
    let R_max := metaLevels d T
    (T : ℝ) * (3 / 4 : ℝ) ^ R_max +
      ∑ j ∈ Finset.range R_max,
        (11 * Real.log (2 * (T : ℝ)) *
          (C_st * (d : ℝ) ^ ((17 : ℝ) / 6) *
            (Real.log (Real.exp 1 * (d : ℝ) / (3 / 4 : ℝ) ^ (R_max - (j + 1)))) ^ 214 /
              (3 / 4 : ℝ) ^ (R_max - (j + 1)) +
            320 * Real.log (2 * (T : ℝ)) / (3 / 4 : ℝ) ^ (R_max - (j + 1))) +
          (T : ℝ) * (2 * (T : ℝ)) ^ (-3 : ℤ)) ≤
      (1 + (44 * C_st * (2 : ℝ) ^ (214 : ℕ) + 15000)) *
        (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
        (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) := by
  intro R_max
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
  have hd1 : (1 : ℝ) ≤ d := Nat.one_le_cast.mpr hd
  have hT2 : (2 : ℝ) ≤ T := Nat.cast_le.mpr hT2_nat
  have hT1 : (1 : ℝ) ≤ T := by linarith
  have hT0 : (0 : ℝ) < T := by linarith
  have hlog2dT_ge1 : 1 ≤ Real.log (2 * (d : ℝ) * (T : ℝ)) := by
    have h4 : Real.exp 1 ≤ 2 * (d : ℝ) * (T : ℝ) := by nlinarith [Real.exp_one_lt_d9]
    calc (1 : ℝ) = Real.log (Real.exp 1) := (Real.log_exp 1).symm
      _ ≤ Real.log (2 * (d : ℝ) * (T : ℝ)) := Real.log_le_log (Real.exp_pos 1) h4
  have hlog43_pos : 0 < Real.log (4 / 3 : ℝ) := Real.log_pos (by norm_num)
  have hratio_inv_gt1 : 1 < Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12) := by
    rw [one_lt_div (by positivity)]
    exact (div_lt_one (Real.sqrt_pos.mpr hT0)).mp hratio_lt
  have hR_pos : 0 < R_max :=
    Nat.ceil_pos.mpr (div_pos (Real.log_pos hratio_inv_gt1) hlog43_pos)
  have hG_end : (3 / 4 : ℝ) ^ R_max ≤ (d : ℝ) ^ ((17 : ℝ) / 12) / Real.sqrt (T : ℝ) := by
    have h1 : Real.log (Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12)) / Real.log (4 / 3 : ℝ) ≤ (R_max : ℝ) :=
      Nat.le_ceil _
    have h2 : Real.log (Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12)) ≤ (R_max : ℝ) * Real.log (4 / 3 : ℝ) :=
      (div_le_iff₀ hlog43_pos).mp h1
    have h3 : Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12) ≤ (4 / 3 : ℝ) ^ R_max := by
      calc _ = Real.exp (Real.log (Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12))) :=
            (Real.exp_log (by positivity)).symm
        _ ≤ Real.exp ((R_max : ℝ) * Real.log (4 / 3 : ℝ)) := Real.exp_le_exp.mpr h2
        _ = (4 / 3 : ℝ) ^ R_max := by rw [Real.exp_nat_mul, Real.exp_log (by norm_num)]
    have hinv : ((4 / 3 : ℝ) ^ R_max)⁻¹ ≤ (Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12))⁻¹ :=
      inv_anti₀ (by positivity) h3
    rw [← inv_pow, inv_div] at hinv
    simpa [show ((4 / 3 : ℝ))⁻¹ = (3 / 4 : ℝ) by norm_num] using hinv
  have hG_prev : ∀ r < R_max, (d : ℝ) ^ ((17 : ℝ) / 12) / Real.sqrt (T : ℝ) < (3 / 4 : ℝ) ^ r := by
    intro r hr
    have hlt : (r : ℝ) < Real.log (Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12)) / Real.log (4 / 3 : ℝ) := by
      by_contra hge; push Not at hge
      have : R_max ≤ r := Nat.ceil_le.mpr hge
      omega
    have h2 : (r : ℝ) * Real.log (4 / 3 : ℝ) < Real.log (Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12)) :=
      (lt_div_iff₀ hlog43_pos).mp hlt
    have h3 : (4 / 3 : ℝ) ^ r < Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12) := by
      calc (4 / 3 : ℝ) ^ r = Real.exp ((r : ℝ) * Real.log (4 / 3 : ℝ)) := by
            rw [Real.exp_nat_mul, Real.exp_log (by norm_num)]
        _ < Real.exp (Real.log (Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12))) := Real.exp_lt_exp.mpr h2
        _ = Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12) := Real.exp_log (by positivity)
    have hinv : (Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12))⁻¹ < ((4 / 3 : ℝ) ^ r)⁻¹ :=
      inv_strictAnti₀ (by positivity) h3
    rw [← inv_pow, inv_div] at hinv
    simpa [show ((4 / 3 : ℝ))⁻¹ = (3 / 4 : ℝ) by norm_num] using hinv
  have hterm_end : (T : ℝ) * (3 / 4 : ℝ) ^ R_max ≤ (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) := by
    calc (T : ℝ) * (3 / 4 : ℝ) ^ R_max ≤ (T : ℝ) * ((d : ℝ) ^ ((17 : ℝ) / 12) / Real.sqrt (T : ℝ)) :=
          mul_le_mul_of_nonneg_left hG_end (Nat.cast_nonneg T)
      _ = (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) := by
          have hsq := Real.mul_self_sqrt hT0.le
          have hsp := (Real.sqrt_pos.mpr hT0).ne'
          field_simp [hsp]; linarith
  have hlog_Gr : ∀ r < R_max, Real.log (Real.exp 1 * (d : ℝ) / (3 / 4 : ℝ) ^ r) ≤ 2 * Real.log (2 * (d : ℝ) * (T : ℝ)) := fun r hr => by
    have hG_gt := hG_prev r hr
    have hG0 : 0 < (3 / 4 : ℝ) ^ r := pow_pos (by norm_num) r
    have harg : Real.exp 1 * (d : ℝ) / (3 / 4 : ℝ) ^ r ≤ (2 * (d : ℝ) * (T : ℝ)) ^ 2 := by
      have hd17_ge1 : 1 ≤ (d : ℝ) ^ ((17 : ℝ) / 12) := Real.one_le_rpow hd1 (by norm_num)
      have hsqT : Real.sqrt (T : ℝ) ≤ (T : ℝ) := Real.sqrt_le_iff.mpr ⟨hT0.le, by nlinarith⟩
      have hinv : ((3 / 4 : ℝ) ^ r)⁻¹ ≤ Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12) := by
        have := inv_anti₀ (by positivity) hG_gt.le; rwa [inv_div] at this
      have hinv_T : ((3 / 4 : ℝ) ^ r)⁻¹ ≤ (T : ℝ) :=
        le_trans hinv (by rw [div_le_iff₀ (by positivity)]; nlinarith)
      have he4 : Real.exp 1 ≤ 4 * (d : ℝ) * (T : ℝ) := by nlinarith [Real.exp_one_lt_d9]
      calc Real.exp 1 * (d : ℝ) / (3 / 4 : ℝ) ^ r
          = Real.exp 1 * (d : ℝ) * ((3 / 4 : ℝ) ^ r)⁻¹ := by rw [div_eq_mul_inv]
        _ ≤ Real.exp 1 * (d : ℝ) * (T : ℝ) := mul_le_mul_of_nonneg_left hinv_T (by positivity)
        _ ≤ (4 * (d : ℝ) * (T : ℝ)) * (d : ℝ) * (T : ℝ) :=
            mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right he4 hd0.le) hT0.le
        _ = (2 * (d : ℝ) * (T : ℝ)) ^ 2 := by ring
    calc Real.log (Real.exp 1 * (d : ℝ) / (3 / 4 : ℝ) ^ r)
        ≤ Real.log ((2 * (d : ℝ) * (T : ℝ)) ^ 2) := Real.log_le_log (by positivity) harg
      _ = 2 * Real.log (2 * (d : ℝ) * (T : ℝ)) := by rw [Real.log_pow]; norm_num
  have hgeom : ∑ j ∈ Finset.range R_max, ((3 / 4 : ℝ) ^ (R_max - (j + 1)))⁻¹ ≤
      4 * (Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12)) := by
    have hrew : ∑ j ∈ Finset.range R_max, ((3 / 4 : ℝ) ^ (R_max - (j + 1)))⁻¹ =
        ∑ r ∈ Finset.range R_max, (4 / 3 : ℝ) ^ r := by
      refine Finset.sum_bij (fun j hj => R_max - (j + 1))
        (fun j hj => Finset.mem_range.mpr (by have := Finset.mem_range.mp hj; omega))
        (fun j₁ hj₁ j₂ hj₂ h => by
          have h1 := Finset.mem_range.mp hj₁; have h2 := Finset.mem_range.mp hj₂; omega)
        (fun r hr => ⟨R_max - (r + 1), Finset.mem_range.mpr (by have := Finset.mem_range.mp hr; omega), by
          have := Finset.mem_range.mp hr; omega⟩)
        (fun j _ => by rw [← inv_pow]; norm_num)
    rw [hrew]
    have hsum_eq : ∑ r ∈ Finset.range R_max, (4 / 3 : ℝ) ^ r = 3 * ((4 / 3 : ℝ) ^ R_max - 1) := by
      have := geom_sum_eq (by norm_num : (4 / 3 : ℝ) ≠ 1) R_max
      rw [this]; ring
    rw [hsum_eq]
    have hlast : (4 / 3 : ℝ) ^ (R_max - 1) < Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12) := by
      have h1 := hG_prev (R_max - 1) (by omega)
      have hinv := inv_strictAnti₀ (by positivity) h1
      rw [← inv_pow, inv_div] at hinv
      simpa [show ((3 / 4 : ℝ))⁻¹ = (4 / 3 : ℝ) by norm_num] using hinv
    have hpow_sp : (4 / 3 : ℝ) ^ R_max = (4 / 3 : ℝ) * (4 / 3 : ℝ) ^ (R_max - 1) := by
      conv_lhs => rw [show R_max = (R_max - 1) + 1 by omega, pow_succ']
    linarith
  have hfail_sum : (R_max : ℝ) * ((T : ℝ) * (2 * (T : ℝ)) ^ (-3 : ℤ)) ≤ 1 := by
    have hlog43_ge : (1 / 4 : ℝ) ≤ Real.log (4 / 3 : ℝ) := by
      have he : Real.exp (1 / 4 : ℝ) ≤ 4 / 3 := by
        have h1 := Real.exp_bound (x := (1 / 4 : ℝ)) (by norm_num) (n := 4) (by norm_num)
        simp [Finset.sum_range_succ, Nat.factorial] at h1
        norm_num at h1
        linarith [(abs_le.mp h1).2]
      calc (1 / 4 : ℝ) = Real.log (Real.exp (1 / 4 : ℝ)) := (Real.log_exp _).symm
        _ ≤ Real.log (4 / 3 : ℝ) := Real.log_le_log (Real.exp_pos _) he
    have hR_le : (R_max : ℝ) ≤ 4 * Real.log (2 * (T : ℝ)) + 1 := by
      have h1 : (R_max : ℝ) ≤ Real.log (Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12)) / Real.log (4 / 3 : ℝ) + 1 :=
        (Nat.ceil_lt_add_one (div_nonneg (Real.log_nonneg hratio_inv_gt1.le) hlog43_pos.le)).le
      have hlog_le : Real.log (Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12)) ≤ Real.log (2 * (T : ℝ)) := by
        refine Real.log_le_log (by positivity) ?_
        have hd17 : 1 ≤ (d : ℝ) ^ ((17 : ℝ) / 12) := Real.one_le_rpow hd1 (by norm_num)
        have hsq : Real.sqrt (T : ℝ) ≤ (T : ℝ) := Real.sqrt_le_iff.mpr ⟨hT0.le, by nlinarith⟩
        rw [div_le_iff₀ (by positivity)]; nlinarith
      have hdiv : Real.log (Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12)) / Real.log (4 / 3 : ℝ) ≤
          4 * Real.log (2 * (T : ℝ)) := by
        rw [div_le_iff₀ hlog43_pos]; nlinarith [hlog43_ge, hlog_le, Real.log_nonneg (by linarith : (1 : ℝ) ≤ 2 * T)]
      linarith
    have hR_le_5 : (R_max : ℝ) ≤ 5 * (2 * (T : ℝ)) := by
      have hlog_lt : Real.log (2 * (T : ℝ)) ≤ 2 * (T : ℝ) - 1 := Real.log_le_sub_one_of_pos (by linarith)
      linarith
    have hT_le : (R_max : ℝ) * (T : ℝ) ≤ (2 * (T : ℝ)) ^ (3 : ℕ) := by
      have hsq : 10 * (T : ℝ) ^ 2 ≤ 8 * (T : ℝ) ^ 3 := by
        have hdiff : 0 ≤ 8 * (T : ℝ) ^ 2 * ((T : ℝ) - 2) := by nlinarith [sq_nonneg (T : ℝ)]
        have h6 : 0 ≤ 6 * (T : ℝ) ^ 2 := by positivity
        nlinarith
      calc (R_max : ℝ) * (T : ℝ) ≤ (5 * (2 * (T : ℝ))) * (T : ℝ) := mul_le_mul_of_nonneg_right hR_le_5 hT0.le
        _ = 10 * (T : ℝ) ^ 2 := by ring
        _ ≤ 8 * (T : ℝ) ^ 3 := hsq
        _ = (2 * (T : ℝ)) ^ (3 : ℕ) := by ring
    rw [show (-3 : ℤ) = -((3 : ℕ) : ℤ) by rfl, zpow_neg, zpow_natCast, ← mul_assoc,
      mul_inv_le_iff₀ (by positivity)]
    linarith
  have hlog2T_le : Real.log (2 * (T : ℝ)) ≤ Real.log (2 * (d : ℝ) * (T : ℝ)) :=
    Real.log_le_log (by linarith) (by nlinarith)
  let B_coef : ℝ := 11 * Real.log (2 * (d : ℝ) * (T : ℝ)) *
    (C_st * (d : ℝ) ^ ((17 : ℝ) / 6) * (2 * Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 214 +
      320 * Real.log (2 * (d : ℝ) * (T : ℝ)))
  have hB_nn : 0 ≤ B_coef := by
    dsimp only [B_coef]
    have hlg : 0 ≤ Real.log (2 * (d : ℝ) * (T : ℝ)) := by linarith
    positivity
  have hterm_le : ∀ j ∈ Finset.range R_max,
      (11 * Real.log (2 * (T : ℝ)) *
        (C_st * (d : ℝ) ^ ((17 : ℝ) / 6) *
          (Real.log (Real.exp 1 * (d : ℝ) / (3 / 4 : ℝ) ^ (R_max - (j + 1)))) ^ 214 /
            (3 / 4 : ℝ) ^ (R_max - (j + 1)) +
          320 * Real.log (2 * (T : ℝ)) / (3 / 4 : ℝ) ^ (R_max - (j + 1))) +
        (T : ℝ) * (2 * (T : ℝ)) ^ (-3 : ℤ)) ≤
      B_coef * ((3 / 4 : ℝ) ^ (R_max - (j + 1)))⁻¹ + (T : ℝ) * (2 * (T : ℝ)) ^ (-3 : ℤ) := by
    intro j hj
    have hr_lt : R_max - (j + 1) < R_max := by have := Finset.mem_range.mp hj; omega
    let G := (3 / 4 : ℝ) ^ (R_max - (j + 1))
    have hG0 : 0 < G := pow_pos (by norm_num) _
    have hG1 : G ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
    have hlog_nn : 0 ≤ Real.log (Real.exp 1 * (d : ℝ) / G) :=
      Real.log_nonneg (by rw [one_le_div hG0]; nlinarith [Real.exp_one_gt_d9])
    have hlog_pow : (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 ≤ (2 * Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 214 :=
      pow_le_pow_left₀ hlog_nn (hlog_Gr _ hr_lt) 214
    have hlog2T_nn : 0 ≤ Real.log (2 * (T : ℝ)) := Real.log_nonneg (by linarith)
    have hrew : 11 * Real.log (2 * (T : ℝ)) *
        (C_st * (d : ℝ) ^ ((17 : ℝ) / 6) * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 / G +
          320 * Real.log (2 * (T : ℝ)) / G) =
        (11 * Real.log (2 * (T : ℝ)) *
          (C_st * (d : ℝ) ^ ((17 : ℝ) / 6) * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 +
            320 * Real.log (2 * (T : ℝ)))) * G⁻¹ := by rw [div_eq_mul_inv, div_eq_mul_inv]; ring
    change 11 * Real.log (2 * (T : ℝ)) *
        (C_st * (d : ℝ) ^ ((17 : ℝ) / 6) * (Real.log (Real.exp 1 * (d : ℝ) / G)) ^ 214 / G +
          320 * Real.log (2 * (T : ℝ)) / G) + (T : ℝ) * (2 * (T : ℝ)) ^ (-3 : ℤ) ≤
      B_coef * G⁻¹ + (T : ℝ) * (2 * (T : ℝ)) ^ (-3 : ℤ)
    rw [hrew]
    refine add_le_add (mul_le_mul_of_nonneg_right ?_ (inv_nonneg.mpr hG0.le)) le_rfl
    dsimp only [B_coef]
    refine mul_le_mul (mul_le_mul_of_nonneg_left hlog2T_le (by norm_num))
      (add_le_add (mul_le_mul_of_nonneg_left hlog_pow (by positivity))
        (mul_le_mul_of_nonneg_left hlog2T_le (by norm_num))) (by positivity) (by positivity)
  have hsum1 : ∑ j ∈ Finset.range R_max,
        (11 * Real.log (2 * (T : ℝ)) *
          (C_st * (d : ℝ) ^ ((17 : ℝ) / 6) *
            (Real.log (Real.exp 1 * (d : ℝ) / (3 / 4 : ℝ) ^ (R_max - (j + 1)))) ^ 214 /
              (3 / 4 : ℝ) ^ (R_max - (j + 1)) +
            320 * Real.log (2 * (T : ℝ)) / (3 / 4 : ℝ) ^ (R_max - (j + 1))) +
          (T : ℝ) * (2 * (T : ℝ)) ^ (-3 : ℤ)) ≤
      B_coef * (4 * (Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12))) + 1 := by
    calc _ ≤ ∑ j ∈ Finset.range R_max, (B_coef * ((3 / 4 : ℝ) ^ (R_max - (j + 1)))⁻¹ + (T : ℝ) * (2 * (T : ℝ)) ^ (-3 : ℤ)) :=
          Finset.sum_le_sum hterm_le
      _ = B_coef * (∑ j ∈ Finset.range R_max, ((3 / 4 : ℝ) ^ (R_max - (j + 1)))⁻¹) +
          (R_max : ℝ) * ((T : ℝ) * (2 * (T : ℝ)) ^ (-3 : ℤ)) := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
      _ ≤ B_coef * (4 * (Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12))) + 1 :=
          add_le_add (mul_le_mul_of_nonneg_left hgeom hB_nn) hfail_sum
  have hd_sub : (d : ℝ) ^ ((17 : ℝ) / 6) / (d : ℝ) ^ ((17 : ℝ) / 12) = (d : ℝ) ^ ((17 : ℝ) / 12) := by
    rw [← Real.rpow_sub hd0]; norm_num
  have hd17_ge1 : 1 ≤ (d : ℝ) ^ ((17 : ℝ) / 12) := Real.one_le_rpow hd1 (by norm_num)
  have hinv_d : 1 / (d : ℝ) ^ ((17 : ℝ) / 12) ≤ (d : ℝ) ^ ((17 : ℝ) / 12) := by
    rw [div_le_iff₀ (by positivity)]; nlinarith
  have hlog_p215 : (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 215 ≤ (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 216 :=
    pow_le_pow_right₀ hlog2dT_ge1 (by norm_num)
  have hlog_p2 : (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 2 ≤ (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 216 :=
    pow_le_pow_right₀ hlog2dT_ge1 (by norm_num)
  have hbase_ge1 : 1 ≤ (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) * (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 216 := by
    have h1 : 1 ≤ Real.sqrt (T : ℝ) := Real.one_le_sqrt.mpr hT1
    have h2 : 1 ≤ (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 216 := one_le_pow₀ hlog2dT_ge1
    nlinarith [mul_le_mul hd17_ge1 h1 zero_le_one (by positivity)]
  have hB_exp : B_coef * (4 * (Real.sqrt (T : ℝ) / (d : ℝ) ^ ((17 : ℝ) / 12))) =
      44 * C_st * (2 : ℝ) ^ (214 : ℕ) * ((d : ℝ) ^ ((17 : ℝ) / 6) / (d : ℝ) ^ ((17 : ℝ) / 12)) *
        Real.sqrt (T : ℝ) * (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 215 +
      14080 * (1 / (d : ℝ) ^ ((17 : ℝ) / 12)) * Real.sqrt (T : ℝ) * (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 2 := by
    dsimp only [B_coef]
    rw [mul_pow, show (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 215 =
      Real.log (2 * (d : ℝ) * (T : ℝ)) * (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 214 by rw [pow_succ']]
    generalize (2 : ℝ) ^ (214 : ℕ) = two214
    generalize (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (214 : ℕ) = lg214
    ring
  rw [hB_exp, hd_sub] at hsum1
  have hp1 : 44 * C_st * (2 : ℝ) ^ (214 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
      (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 215 ≤
      44 * C_st * (2 : ℝ) ^ (214 : ℕ) * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
        (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 216 :=
    mul_le_mul_of_nonneg_left hlog_p215 (by positivity)
  have hp2 : 14080 * (1 / (d : ℝ) ^ ((17 : ℝ) / 12)) * Real.sqrt (T : ℝ) * (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 2 ≤
      14080 * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) * (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 216 :=
    mul_le_mul (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hinv_d (by norm_num)) (Real.sqrt_nonneg _))
      hlog_p2 (by positivity) (by positivity)
  have hlog216_ge1 : 1 ≤ (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) := one_le_pow₀ hlog2dT_ge1
  have hend_le : (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) ≤
      (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) * (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) :=
    le_mul_of_one_le_right (by positivity) hlog216_ge1
  linarith [hterm_end, hend_le, hsum1, hp1, hp2, hbase_ge1]

/-- **Theorem 4 (Scalar-Oracle Expected Pseudo-Regret, `main.tex` lines 158–170 & Section 10)**:
There exist universal constants `C_pr > 0` and `s = 216` such that for all `d ≥ 1` and `T ≥ 1`,
there is an `f`-independent sequential policy `π : StepPolicy d T` such that for EVERY
`IsConvexBoundedLoss f` and EVERY admissible `run : ScalarOracleRun π f`,
`expectedPseudoRegret run ≤ min T (C_pr * d^{17/12} * √T * (log (2 d T)) ^ 216)`! -/
theorem thm_stoch_scalar_oracle :
    ∃ (C_pr : ℝ), 0 < C_pr ∧
      ∀ {d T : ℕ}, 1 ≤ d → 1 ≤ T →
        ∃ π : StepPolicy d T,
          ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
            ∀ (run : ScalarOracleRun π f),
              expectedPseudoRegret run ≤
                min (T : ℝ) (C_pr * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
                  (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ)) := by
  obtain ⟨C₀, C_st, _, hCst_pos, hstage⟩ := lem_one_stage
  let C_pr : ℝ := max ((2 : ℝ) ^ (217 : ℕ)) (100 * (44 * C_st * (2 : ℝ) ^ (214 : ℕ) + 15000))
  have hCpr_pos : 0 < C_pr := lt_of_lt_of_le (pow_pos (by norm_num : (0 : ℝ) < 2) 217) (le_max_left _ _)
  refine ⟨C_pr, hCpr_pos, fun {d T} hd hT => ?_⟩
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
  have hd1 : (1 : ℝ) ≤ d := Nat.one_le_cast.mpr hd
  have hT0 : (0 : ℝ) < T := Nat.cast_pos.mpr (by omega)
  have hT1 : (1 : ℝ) ≤ T := Nat.one_le_cast.mpr hT
  have hlog2dT_ge : (1 / 2 : ℝ) ≤ Real.log (2 * (d : ℝ) * (T : ℝ)) := by
    have h2 : (2 : ℝ) ≤ 2 * (d : ℝ) * (T : ℝ) := by nlinarith
    have hlog2 : (1 / 2 : ℝ) ≤ Real.log 2 := by
      have h1 : Real.exp (1 / 2 : ℝ) ≤ 2 := by
        have hsq : Real.exp (1 / 2 : ℝ) ^ 2 = Real.exp 1 := by rw [sq, ← Real.exp_add]; norm_num
        nlinarith [Real.exp_one_lt_d9, Real.exp_pos (1 / 2 : ℝ)]
      calc (1 / 2 : ℝ) = Real.log (Real.exp (1 / 2 : ℝ)) := (Real.log_exp _).symm
        _ ≤ Real.log 2 := Real.log_le_log (Real.exp_pos _) h1
    exact le_trans hlog2 (Real.log_le_log (by norm_num) h2)
  -- Helper: trivial policy playing `0` has regret `≤ T` (used when `T = 1` or `d^{17/12} / √T ≥ 1`)!
  let K_triv : HaltingKernel d 0 Unit (EuclideanSpace ℝ (Fin d)) :=
    (HaltingKernel.pure (fun _ : Unit => ()) measurable_const).mapOut
      (fun _ => (0 : EuclideanSpace ℝ (Fin d))) measurable_const
  have htriv_mem : ∀ s, K_triv.out s ∈ UnitBall d := fun _ => zero_mem_unitBall
  have htriv_reg : ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
      ∀ (run : ScalarOracleRun (K_triv.toExploitMachine htriv_mem () T).toStepPolicy f),
        expectedPseudoRegret run ≤ (T : ℝ) := fun {f} hf run => by
    have h1 := expectedPseudoRegret_toExploitMachine_le_capped K_triv htriv_mem () T hf run
    have : IsProbabilityMeasure (canMeasure (K_triv.toBM ()) f) := isProbabilityMeasure_canMeasure _ hf
    calc expectedPseudoRegret run ≤ ∫ τ, cappedCost K_triv T () f τ ∂canMeasure (K_triv.toBM ()) f := h1
      _ ≤ ∫ _τ, (T : ℝ) ∂_ := integral_mono_of_nonneg
            (Filter.Eventually.of_forall fun τ => cappedCost_nonneg K_triv htriv_mem T () hf τ)
            (integrable_const _) (Filter.Eventually.of_forall fun τ => cappedCost_le_T K_triv T () f τ)
      _ = (T : ℝ) := by rw [integral_const, probReal_univ, one_smul]
  by_cases hsmall : T < 2 ∨ (1 : ℝ) ≤ (d : ℝ) ^ ((17 : ℝ) / 12) / Real.sqrt (T : ℝ)
  · refine ⟨(K_triv.toExploitMachine htriv_mem () T).toStepPolicy, fun {f} hf run => ?_⟩
    refine le_min (htriv_reg hf run) ?_
    have hClog_ge2 : (2 : ℝ) ≤ C_pr * (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) := by
      have hlog_ge : (1 / 2 : ℝ) ^ (216 : ℕ) ≤ (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) :=
        pow_le_pow_left₀ (by norm_num) hlog2dT_ge 216
      have hC217 : (2 : ℝ) ^ (217 : ℕ) ≤ C_pr := le_max_left _ _
      have hprod : (2 : ℝ) ^ (217 : ℕ) * (1 / 2 : ℝ) ^ (216 : ℕ) = 2 := by
        rw [one_div, inv_pow, show (217 : ℕ) = 216 + 1 by norm_num, pow_succ]
        have hne : ((2 : ℝ) ^ (216 : ℕ)) ≠ 0 := (pow_pos (by norm_num : (0 : ℝ) < 2) 216).ne'
        field_simp [hne]
      calc (2 : ℝ) = (2 : ℝ) ^ (217 : ℕ) * (1 / 2 : ℝ) ^ (216 : ℕ) := hprod.symm
        _ ≤ C_pr * (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) :=
            mul_le_mul hC217 hlog_ge (by positivity) hCpr_pos.le
    rcases hsmall with hT_lt2 | hratio
    · have hTeq1 : T = 1 := by omega
      have hT_r : (T : ℝ) = 1 := by exact_mod_cast hTeq1
      have hd17 : (1 : ℝ) ≤ (d : ℝ) ^ ((17 : ℝ) / 12) := Real.one_le_rpow hd1 (by norm_num)
      have hreg1 : expectedPseudoRegret run ≤ 1 := by simpa [hT_r] using htriv_reg hf run
      have hmul : (1 : ℝ) ≤ C_pr * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
          (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) := by
        rw [hT_r, Real.sqrt_one, mul_one]
        have hrew : C_pr * (d : ℝ) ^ ((17 : ℝ) / 12) * (Real.log (2 * (d : ℝ) * (1 : ℝ))) ^ (216 : ℕ) =
            (C_pr * (Real.log (2 * (d : ℝ) * (1 : ℝ))) ^ (216 : ℕ)) * (d : ℝ) ^ ((17 : ℝ) / 12) := by
          generalize (Real.log (2 * (d : ℝ) * (1 : ℝ))) ^ (216 : ℕ) = lg; ring
        rw [hrew]
        have hClog1 : (2 : ℝ) ≤ C_pr * (Real.log (2 * (d : ℝ) * (1 : ℝ))) ^ (216 : ℕ) := by simpa [hT_r] using hClog_ge2
        nlinarith
      exact le_trans hreg1 hmul
    · have hsq_le : Real.sqrt (T : ℝ) ≤ (d : ℝ) ^ ((17 : ℝ) / 12) :=
        (one_le_div (Real.sqrt_pos.mpr hT0)).mp hratio
      have hT_le : (T : ℝ) ≤ (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) := by
        have h1 := mul_le_mul_of_nonneg_right hsq_le (Real.sqrt_nonneg (T : ℝ))
        rwa [Real.mul_self_sqrt hT0.le] at h1
      have hmul : (T : ℝ) ≤ C_pr * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
          (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) := by
        have hrew : C_pr * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
            (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) =
            ((d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ)) *
              (C_pr * (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ)) := by
          generalize (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) = lg; ring
        rw [hrew]
        nlinarith [hT_le, hClog_ge2, hT0]
      exact le_trans (htriv_reg hf run) hmul
  · -- Main nontrivial regime: `T ≥ 2` and `d^{17/12} / √T < 1`!
    push Not at hsmall
    obtain ⟨hT2_nat, hratio_lt⟩ := hsmall
    let R_max := metaLevels d T
    let K_meta := metaTailKernel d T R_max C₀ R_max
    have hmeta_mem : ∀ s, K_meta.out s ∈ UnitBall d := metaTailKernel_out_mem d T R_max C₀ R_max
    refine ⟨(K_meta.toExploitMachine hmeta_mem 0 T).toStepPolicy, fun {f} hf run => ?_⟩
    have hcap := expectedPseudoRegret_toExploitMachine_le_capped K_meta hmeta_mem 0 T hf run
    refine le_min ?_ ?_
    · have : IsProbabilityMeasure (canMeasure (K_meta.toBM 0) f) := isProbabilityMeasure_canMeasure _ hf
      calc expectedPseudoRegret run ≤ ∫ τ, cappedCost K_meta T 0 f τ ∂canMeasure (K_meta.toBM 0) f := hcap
        _ ≤ ∫ _τ, (T : ℝ) ∂_ := integral_mono_of_nonneg
              (Filter.Eventually.of_forall fun τ => cappedCost_nonneg K_meta hmeta_mem T 0 hf τ)
              (integrable_const _) (Filter.Eventually.of_forall fun τ => cappedCost_le_T K_meta T 0 f τ)
        _ = (T : ℝ) := by rw [integral_const, probReal_univ, one_smul]
    · have h0_good : f (0 : EuclideanSpace ℝ (Fin d)) ≤
          (⨅ x : UnitBall d, f x.1) + (3 / 4 : ℝ) ^ (R_max - R_max) := by
        rw [Nat.sub_self, pow_zero]
        have hinf_nn : 0 ≤ ⨅ x : UnitBall d, f x.1 := Real.iInf_nonneg fun x => (hf.2.2 x.1 x.2).1
        linarith [(hf.2.2 0 zero_mem_unitBall).2]
      have htot := metaTailKernel_cappedCost_le C₀ C_st hstage hCst_pos hd hT2_nat hf R_max R_max le_rfl 0 zero_mem_unitBall h0_good
      have hgeom_tot := meta_geom_sum_bound hCst_pos hd hT2_nat hratio_lt
      have hC_ge : 1 + (44 * C_st * (2 : ℝ) ^ (214 : ℕ) + 15000) ≤ C_pr :=
        le_trans (by nlinarith [hCst_pos, pow_pos (by norm_num : (0 : ℝ) < 2) 214]) (le_max_right _ _)
      have hlog_nn : 0 ≤ Real.log (2 * (d : ℝ) * (T : ℝ)) := by linarith
      calc expectedPseudoRegret run
          ≤ (1 + (44 * C_st * (2 : ℝ) ^ (214 : ℕ) + 15000)) *
              (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
              (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) :=
            le_trans (le_trans hcap htot) hgeom_tot
        _ ≤ C_pr * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
              (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) :=
            mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hC_ge (by positivity)) (Real.sqrt_nonneg _)) (pow_nonneg hlog_nn 216)

end GeometricMeta

/-! ### Part 5: Minimax Bounds & Theorem 4 (`thm:stoch`, `main.tex` lines 153–170) -/

section Theorem4Stochastic

lemma expectedStochasticRegret_le_T {d T : ℕ} (π : Policy d T) (D : LossLaw d) :
    expectedStochasticRegret π D ≤ (T : ℝ) :=
  (expectedStochasticRegret_bounds π D).2

lemma zero_le_iSup_expectedStochasticRegret_restricted {d T : ℕ} (π : Policy d T) :
    0 ≤ ⨆ D : {D : LossLaw d // IsRestrictedLossLaw D}, expectedStochasticRegret π D.1 := by
  have hbdd : BddAbove (Set.range fun D : {D : LossLaw d // IsRestrictedLossLaw D} =>
      expectedStochasticRegret π D.1) :=
    ⟨(T : ℝ), by rintro _ ⟨D, rfl⟩; exact expectedStochasticRegret_le_T π D.1⟩
  calc (0 : ℝ) = expectedStochasticRegret π (zeroLossLaw d) := (expectedStochasticRegret_zero π).symm
    _ ≤ ⨆ D : {D : LossLaw d // IsRestrictedLossLaw D}, expectedStochasticRegret π D.1 :=
        le_ciSup hbdd ⟨zeroLossLaw d, isRestrictedLossLaw_zero⟩

lemma zero_le_iSup_expectedStochasticRegret {d T : ℕ} (π : Policy d T) :
    0 ≤ ⨆ D : LossLaw d, expectedStochasticRegret π D := by
  have hbdd : BddAbove (Set.range fun D : LossLaw d => expectedStochasticRegret π D) :=
    ⟨(T : ℝ), by rintro _ ⟨D, rfl⟩; exact expectedStochasticRegret_le_T π D⟩
  calc (0 : ℝ) = expectedStochasticRegret π (zeroLossLaw d) := (expectedStochasticRegret_zero π).symm
    _ ≤ ⨆ D : LossLaw d, expectedStochasticRegret π D :=
        le_ciSup hbdd (zeroLossLaw d)

lemma zero_le_stochasticMinimaxRestricted (d T : ℕ) : 0 ≤ stochasticMinimaxRestricted d T := by
  have : Nonempty (Policy d T) := ⟨constZeroPolicy d T⟩
  exact le_ciInf fun π => zero_le_iSup_expectedStochasticRegret_restricted π

lemma zero_le_stochasticMinimax (d T : ℕ) : 0 ≤ stochasticMinimax d T := by
  have : Nonempty (Policy d T) := ⟨constZeroPolicy d T⟩
  exact le_ciInf fun π => zero_le_iSup_expectedStochasticRegret π

/-- **Theorem 4 (`thm:stoch`, Eq. (7), `main.tex` lines 153–170)**:
There exist universal constants `C, s > 0` such that for all `d ≥ 1` and `T ≥ 1`:
1. Both `stochasticMinimaxRestricted d T` and `stochasticMinimax d T` are at most
   `min T (C d^{17/12} √T (log(2 d T))^s)`.
2. The same bound holds for `expectedPseudoRegret` under any admissible `ScalarOracleRun`
   of a single `f`-independent sequential policy `π : StepPolicy d T` against every
   `IsConvexBoundedLoss f`. -/
theorem thm_stoch :
    ∃ (C s : ℝ), 0 < C ∧ 0 < s ∧
      ∀ {d T : ℕ}, 1 ≤ d → 1 ≤ T →
        let rhs := min (T : ℝ) (C * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
          (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ s)
        stochasticMinimaxRestricted d T ≤ rhs ∧
        stochasticMinimax d T ≤ rhs ∧
        (∃ π : StepPolicy d T,
          ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
            ∀ (run : ScalarOracleRun π f), expectedPseudoRegret run ≤ rhs) := by
  obtain ⟨C_pr, hCpr_pos, hpr⟩ := thm_stoch_scalar_oracle
  set C : ℝ := C_pr + 10 * (2 : ℝ) ^ (216 : ℕ)
  set s : ℝ := (216 : ℝ)
  have hC_pos : 0 < C := by positivity
  have hs_pos : 0 < s := by norm_num [s]
  have hCpr_le_C : C_pr ≤ C := by dsimp [C]; linarith [show (0 : ℝ) ≤ 10 * (2 : ℝ) ^ (216 : ℕ) by positivity]
  refine ⟨C, s, hC_pos, hs_pos, fun {d T} hd hT => ?_⟩
  intro rhs
  have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
  have hd1 : (1 : ℝ) ≤ d := Nat.one_le_cast.mpr hd
  have hT0 : (0 : ℝ) < T := Nat.cast_pos.mpr (by omega)
  have hT1 : (1 : ℝ) ≤ T := Nat.one_le_cast.mpr hT
  have hlog2dT_ge : (1 / 2 : ℝ) ≤ Real.log (2 * (d : ℝ) * (T : ℝ)) := by
    have h2 : (2 : ℝ) ≤ 2 * (d : ℝ) * (T : ℝ) := by nlinarith
    have hlog2 : (1 / 2 : ℝ) ≤ Real.log 2 := by
      have h1 : Real.exp (1 / 2 : ℝ) ≤ 2 := by
        have hsq : Real.exp (1 / 2 : ℝ) ^ 2 = Real.exp 1 := by rw [sq, ← Real.exp_add]; norm_num
        nlinarith [Real.exp_one_lt_d9, Real.exp_pos (1 / 2 : ℝ)]
      calc (1 / 2 : ℝ) = Real.log (Real.exp (1 / 2 : ℝ)) := (Real.log_exp _).symm
        _ ≤ Real.log 2 := Real.log_le_log (Real.exp_pos _) h1
    exact le_trans hlog2 (Real.log_le_log (by norm_num) h2)
  have hlog_pos : 0 < Real.log (2 * (d : ℝ) * (T : ℝ)) := by linarith
  have hrpow_eq : (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ s =
      (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) := by
    dsimp [s]; exact_mod_cast Real.rpow_natCast (Real.log (2 * (d : ℝ) * (T : ℝ))) 216
  obtain ⟨π, hπ⟩ := hpr hd hT
  have hscalar : ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
      ∀ (run : ScalarOracleRun π f), expectedPseudoRegret run ≤ rhs := fun {f} hf run => by
    have h1 := hπ hf run
    dsimp only [rhs]; rw [hrpow_eq]
    refine le_trans h1 (min_le_min le_rfl ?_)
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
      hCpr_le_C (by positivity)) (Real.sqrt_nonneg _)) (by positivity)
  have hstoch_le : stochasticMinimax d T ≤ rhs := by
    refine stochasticMinimax_le_of_policy π.toPolicy fun D => ?_
    dsimp only [rhs]; rw [hrpow_eq]
    refine le_min (expectedStochasticRegret_le_T π.toPolicy D) ?_
    by_cases hT2 : T < 2
    · have hTeq1 : T = 1 := by omega
      have hT_r : (T : ℝ) = 1 := by exact_mod_cast hTeq1
      have hle1 : expectedStochasticRegret π.toPolicy D ≤ 1 := by
        simpa [hT_r] using expectedStochasticRegret_le_T π.toPolicy D
      have hlog_ge : (1 / 2 : ℝ) ^ (216 : ℕ) ≤ (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) :=
        pow_le_pow_left₀ (by norm_num) hlog2dT_ge 216
      have hC_ge : 10 * (2 : ℝ) ^ (216 : ℕ) ≤ C := by dsimp [C]; linarith
      have hprod : 10 * (2 : ℝ) ^ (216 : ℕ) * (1 / 2 : ℝ) ^ (216 : ℕ) = 10 := by
        rw [one_div, inv_pow]
        have hne : ((2 : ℝ) ^ (216 : ℕ)) ≠ 0 := by positivity
        field_simp [hne]
      have hClog : (10 : ℝ) ≤ C * (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) := by
        calc (10 : ℝ) = 10 * (2 : ℝ) ^ (216 : ℕ) * (1 / 2 : ℝ) ^ (216 : ℕ) := hprod.symm
          _ ≤ C * (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) :=
              mul_le_mul hC_ge hlog_ge (by positivity) hC_pos.le
      have hd17 : (1 : ℝ) ≤ (d : ℝ) ^ ((17 : ℝ) / 12) := Real.one_le_rpow hd1 (by norm_num)
      have hrew : C * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
            (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) =
          (C * (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ)) * (d : ℝ) ^ ((17 : ℝ) / 12) := by
        rw [hT_r, Real.sqrt_one, mul_one]; ring
      rw [hrew]; nlinarith
    · push Not at hT2
      have hT2_r : (2 : ℝ) ≤ T := Nat.cast_le.mpr hT2
      have hlog_ge1 : 1 ≤ Real.log (2 * (d : ℝ) * (T : ℝ)) := by
        have he4 : Real.exp 1 ≤ 2 * (d : ℝ) * (T : ℝ) := by nlinarith [Real.exp_one_lt_d9]
        calc (1 : ℝ) = Real.log (Real.exp 1) := (Real.log_exp 1).symm
          _ ≤ Real.log (2 * (d : ℝ) * (T : ℝ)) := Real.log_le_log (Real.exp_pos 1) he4
      have hdecomp := expectedStochasticRegret_toPolicy_eq π D
      have hgap := realized_comparator_gap hd hT2 D
      have hpseudo := le_trans (hπ (isConvexBoundedLoss_meanLoss D) (lossLawRun π D)) (min_le_right _ _)
      -- Bound `2 + √(2 T d log(1 + 2 T^2)) ≤ 4 d^{17/12} √T (log(2 d T))^216`!
      have hlog_12T : Real.log (1 + 2 * (T : ℝ) ^ 2) ≤ 2 * Real.log (2 * (d : ℝ) * (T : ℝ)) := by
        have harg : 1 + 2 * (T : ℝ) ^ 2 ≤ (2 * (d : ℝ) * (T : ℝ)) ^ 2 := by
          have hdT : 2 * (T : ℝ) ≤ 2 * (d : ℝ) * (T : ℝ) := by nlinarith
          nlinarith [sq_nonneg ((d : ℝ) - 1)]
        calc Real.log (1 + 2 * (T : ℝ) ^ 2)
            ≤ Real.log ((2 * (d : ℝ) * (T : ℝ)) ^ 2) := Real.log_le_log (by positivity) harg
          _ = 2 * Real.log (2 * (d : ℝ) * (T : ℝ)) := by rw [Real.log_pow]; norm_num
      have hsqrt_gap : Real.sqrt (2 * (T : ℝ) * (d : ℝ) * Real.log (1 + 2 * (T : ℝ) ^ 2)) ≤
          2 * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
            (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) := by
        have hsq_le : 2 * (T : ℝ) * (d : ℝ) * Real.log (1 + 2 * (T : ℝ) ^ 2) ≤
            (2 * Real.sqrt (d : ℝ) * Real.sqrt (T : ℝ) * Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 2 := by
          have h1 : 2 * (T : ℝ) * (d : ℝ) * Real.log (1 + 2 * (T : ℝ) ^ 2) ≤
              4 * (d : ℝ) * (T : ℝ) * Real.log (2 * (d : ℝ) * (T : ℝ)) := by
            have := mul_le_mul_of_nonneg_left hlog_12T (by positivity : (0 : ℝ) ≤ 2 * (T : ℝ) * (d : ℝ))
            linarith
          have h2 : (2 * Real.sqrt (d : ℝ) * Real.sqrt (T : ℝ) * Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 2 =
              4 * (d : ℝ) * (T : ℝ) * (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 2 := by
            rw [mul_pow, mul_pow, mul_pow, Real.sq_sqrt hd0.le, Real.sq_sqrt hT0.le]; ring
          rw [h2]
          have hlog_sq : Real.log (2 * (d : ℝ) * (T : ℝ)) ≤ (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 2 := by
            nlinarith
          exact le_trans h1 (mul_le_mul_of_nonneg_left hlog_sq (by positivity))
        have hrt1 : Real.sqrt (2 * (T : ℝ) * (d : ℝ) * Real.log (1 + 2 * (T : ℝ) ^ 2)) ≤
            2 * Real.sqrt (d : ℝ) * Real.sqrt (T : ℝ) * Real.log (2 * (d : ℝ) * (T : ℝ)) := by
          calc _ ≤ Real.sqrt ((2 * Real.sqrt (d : ℝ) * Real.sqrt (T : ℝ) * Real.log (2 * (d : ℝ) * (T : ℝ))) ^ 2) :=
                Real.sqrt_le_sqrt hsq_le
            _ = _ := Real.sqrt_sq (by positivity)
        have hsd_le : Real.sqrt (d : ℝ) ≤ (d : ℝ) ^ ((17 : ℝ) / 12) := by
          rw [Real.sqrt_eq_rpow]
          exact Real.rpow_le_rpow_of_exponent_le hd1 (by norm_num)
        have hlp_le : Real.log (2 * (d : ℝ) * (T : ℝ)) ≤ (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) := by
          simpa using pow_le_pow_right₀ hlog_ge1 (show 1 ≤ 216 by norm_num)
        exact le_trans hrt1 (mul_le_mul
          (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hsd_le (by norm_num)) (Real.sqrt_nonneg _))
          hlp_le hlog_pos.le (by positivity))
      have hbase_ge1 : (1 : ℝ) ≤ (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
          (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) := by
        have h1 : (1 : ℝ) ≤ (d : ℝ) ^ ((17 : ℝ) / 12) := Real.one_le_rpow hd1 (by norm_num)
        have h2 : (1 : ℝ) ≤ Real.sqrt (T : ℝ) := Real.one_le_sqrt.mpr hT1
        have h3 : (1 : ℝ) ≤ (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) := one_le_pow₀ hlog_ge1
        nlinarith [mul_le_mul h1 h2 zero_le_one (by positivity)]
      have hC_ge4 : C_pr + 4 ≤ C := by
        dsimp [C]
        have : (1 : ℝ) ≤ (2 : ℝ) ^ (216 : ℕ) := one_le_pow₀ (by norm_num)
        linarith
      calc expectedStochasticRegret π.toPolicy D
          ≤ C_pr * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
              (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) +
            (2 + Real.sqrt (2 * (T : ℝ) * (d : ℝ) * Real.log (1 + 2 * (T : ℝ) ^ 2))) := by
            linarith [hdecomp, hgap, hpseudo]
        _ ≤ (C_pr + 4) * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
              (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) := by
            nlinarith [hsqrt_gap, hbase_ge1]
        _ ≤ C * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
              (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ (216 : ℕ) :=
            mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
              hC_ge4 (by positivity)) (Real.sqrt_nonneg _)) (by positivity)
  exact ⟨le_trans (stochasticMinimaxRestricted_le_stochasticMinimax d T) hstoch_le,
    hstoch_le, ⟨π, hscalar⟩⟩

end Theorem4Stochastic

/-! ### Part 6: Corollary 5 — Dimension Separation (`cor:gap`, `main.tex` lines 172–200) -/

section Corollary5Gap

/-- Elementary decay `d^{-α} * (log(2 d))^β → 0` as `d → ∞` for `α > 0, β ≥ 0`. -/
lemma tendsto_rpow_neg_mul_log_rpow_zero {α β : ℝ} (hα : 0 < α) (hβ : 0 ≤ β) :
    Tendsto (fun d : ℕ => (d : ℝ) ^ (-α) * (Real.log (2 * (d : ℝ))) ^ β) atTop (nhds 0) := by
  set γ : ℝ := α / (2 * (β + 1))
  have hγ_pos : 0 < γ := div_pos hα (by positivity)
  have hβγ_le : β * γ ≤ α / 2 := by
    dsimp [γ]
    have h1 : β * (α / (2 * (β + 1))) = (α / 2) * (β / (β + 1)) := by field_simp
    rw [h1]
    have h2 : β / (β + 1) ≤ 1 := (div_le_one (by linarith)).mpr (by linarith)
    nlinarith
  set K : ℝ := γ ^ (-β) * (2 : ℝ) ^ (β * γ)
  have hK_nn : 0 ≤ K := by positivity
  have h_ev_nn : ∀ᶠ d : ℕ in atTop, 0 ≤ (d : ℝ) ^ (-α) * (Real.log (2 * (d : ℝ))) ^ β := by
    filter_upwards [Filter.eventually_ge_atTop (1 : ℕ)] with d hd
    have hd1 : (1 : ℝ) ≤ d := Nat.one_le_cast.mpr hd
    have hlog_nn : 0 ≤ Real.log (2 * (d : ℝ)) := Real.log_nonneg (by linarith)
    exact mul_nonneg (Real.rpow_nonneg (by linarith) _) (Real.rpow_nonneg hlog_nn _)
  have h_ev_le : ∀ᶠ d : ℕ in atTop,
      (d : ℝ) ^ (-α) * (Real.log (2 * (d : ℝ))) ^ β ≤ K * (d : ℝ) ^ (-(α / 2)) := by
    filter_upwards [Filter.eventually_ge_atTop (1 : ℕ)] with d hd
    have hd1 : (1 : ℝ) ≤ d := Nat.one_le_cast.mpr hd
    have hd0 : (0 : ℝ) < d := by linarith
    have h2d_pos : (0 : ℝ) < 2 * (d : ℝ) := by linarith
    have hlog_nn : 0 ≤ Real.log (2 * (d : ℝ)) := Real.log_nonneg (by linarith)
    have hlog_le : Real.log (2 * (d : ℝ)) ≤ γ⁻¹ * (2 * (d : ℝ)) ^ γ := by
      have h1 : Real.log ((2 * (d : ℝ)) ^ γ) ≤ (2 * (d : ℝ)) ^ γ - 1 :=
        Real.log_le_sub_one_of_pos (Real.rpow_pos_of_pos h2d_pos γ)
      rw [Real.log_rpow h2d_pos] at h1
      rw [← div_eq_inv_mul, le_div_iff₀' hγ_pos]
      linarith
    have hpow_le : (Real.log (2 * (d : ℝ))) ^ β ≤ K * (d : ℝ) ^ (β * γ) := by
      calc (Real.log (2 * (d : ℝ))) ^ β
          ≤ (γ⁻¹ * (2 * (d : ℝ)) ^ γ) ^ β := Real.rpow_le_rpow hlog_nn hlog_le hβ
        _ = (γ⁻¹) ^ β * ((2 * (d : ℝ)) ^ γ) ^ β := Real.mul_rpow (inv_nonneg.mpr hγ_pos.le) (by positivity)
        _ = γ ^ (-β) * (2 * (d : ℝ)) ^ (β * γ) := by
            rw [Real.inv_rpow hγ_pos.le, ← Real.rpow_neg hγ_pos.le, ← Real.rpow_mul h2d_pos.le, mul_comm γ β]
        _ = γ ^ (-β) * ((2 : ℝ) ^ (β * γ) * (d : ℝ) ^ (β * γ)) := by
            rw [Real.mul_rpow (by norm_num) hd0.le]
        _ = K * (d : ℝ) ^ (β * γ) := by dsimp [K]; ring
    calc (d : ℝ) ^ (-α) * (Real.log (2 * (d : ℝ))) ^ β
        ≤ (d : ℝ) ^ (-α) * (K * (d : ℝ) ^ (β * γ)) :=
          mul_le_mul_of_nonneg_left hpow_le (Real.rpow_nonneg hd0.le _)
      _ = K * ((d : ℝ) ^ (-α) * (d : ℝ) ^ (β * γ)) := by ring
      _ = K * (d : ℝ) ^ (-α + β * γ) := by rw [← Real.rpow_add hd0]
      _ ≤ K * (d : ℝ) ^ (-(α / 2)) :=
          mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hd1 (by linarith)) hK_nn
  have hlim_rhs : Tendsto (fun d : ℕ => K * (d : ℝ) ^ (-(α / 2))) atTop (nhds 0) := by
    have h0 : Tendsto (fun d : ℕ => (d : ℝ) ^ (-(α / 2))) atTop (nhds 0) :=
      (tendsto_rpow_neg_atTop (by positivity : (0 : ℝ) < α / 2)).comp tendsto_natCast_atTop_atTop
    simpa [mul_zero] using h0.const_mul K
  exact squeeze_zero' h_ev_nn h_ev_le hlim_rhs

/-- **Corollary 5, Part 1 (`cor:gap`, Eq. (8), `main.tex` lines 173–176 & 183–185)**:
At `T = d^5`, both `S_d(d^5) / A_d(d^5)` and its `1/8`-Lipschitz common-minimizer restricted
counterpart are nonnegative and `O(d^{-1/12} (log(2 d))^s) = o(1)` as `d → ∞`. -/
theorem cor_gap_d5 :
    ∃ (C s : ℝ), 0 < C ∧ 0 < s ∧
      (∀ {d : ℕ}, 4096 ≤ d →
        0 ≤ stochasticMinimax d (d ^ 5) / adversarialMinimax d (d ^ 5) ∧
        stochasticMinimax d (d ^ 5) / adversarialMinimax d (d ^ 5) ≤
          C * (d : ℝ) ^ (-(1 : ℝ) / 12) * (Real.log (2 * (d : ℝ))) ^ s ∧
        0 ≤ stochasticMinimaxRestricted d (d ^ 5) / adversarialMinimaxRestricted d (d ^ 5) ∧
        stochasticMinimaxRestricted d (d ^ 5) / adversarialMinimaxRestricted d (d ^ 5) ≤
          C * (d : ℝ) ^ (-(1 : ℝ) / 12) * (Real.log (2 * (d : ℝ))) ^ s) ∧
      Tendsto (fun d : ℕ => stochasticMinimax d (d ^ 5) / adversarialMinimax d (d ^ 5))
        atTop (nhds 0) ∧
      Tendsto (fun d : ℕ => stochasticMinimaxRestricted d (d ^ 5) / adversarialMinimaxRestricted d (d ^ 5))
        atTop (nhds 0) := by
  obtain ⟨C_st, s, hCst0, hs0, hstoch⟩ := thm_stoch
  set c_adv : ℝ := (1 / 10000 : ℝ) / 192
  have hc_adv_pos : 0 < c_adv := by norm_num [c_adv]
  set C : ℝ := (C_st * (6 : ℝ) ^ s) / c_adv
  have hC_pos : 0 < C := by positivity
  have hbound : ∀ {d : ℕ}, 4096 ≤ d →
      (0 < adversarialMinimaxRestricted d (d ^ 5) ∧ 0 < adversarialMinimax d (d ^ 5)) ∧
      stochasticMinimax d (d ^ 5) / adversarialMinimax d (d ^ 5) ≤
        C * (d : ℝ) ^ (-(1 : ℝ) / 12) * (Real.log (2 * (d : ℝ))) ^ s ∧
      stochasticMinimaxRestricted d (d ^ 5) / adversarialMinimaxRestricted d (d ^ 5) ≤
        C * (d : ℝ) ^ (-(1 : ℝ) / 12) * (Real.log (2 * (d : ℝ))) ^ s := by
    intro d hd
    have hd1_nat : 1 ≤ d := by omega
    have hT1_nat : 1 ≤ d ^ 5 := Nat.one_le_pow 5 d (by omega)
    have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
    have hd4096 : (4096 : ℝ) ≤ d := Nat.cast_le.mpr hd
    have hη_d : (256 : ℝ) / 1 ≤ (d : ℝ) := by linarith
    have hT_ceil : Nat.ceil ((d : ℝ) ^ (4 + (1 : ℝ))) ≤ d ^ 5 := by
      have h5 : (d : ℝ) ^ (4 + (1 : ℝ)) = ((d ^ 5 : ℕ) : ℝ) := by
        rw [show (4 + (1 : ℝ)) = ((5 : ℕ) : ℝ) by norm_num, Real.rpow_natCast, Nat.cast_pow]
      rw [h5, Nat.ceil_natCast]
    have ⟨hadv_res, hadv⟩ := thm_main (η := 1) zero_lt_one le_rfl hd hη_d hT_ceil
    rw [Real.sqrt_one, mul_one] at hadv_res hadv
    have hlb_pos : 0 < c_adv * (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt ((d ^ 5 : ℕ) : ℝ) := by positivity
    have hadv_res_pos : 0 < adversarialMinimaxRestricted d (d ^ 5) := lt_of_lt_of_le hlb_pos hadv_res
    have hadv_pos : 0 < adversarialMinimax d (d ^ 5) := lt_of_lt_of_le hlb_pos hadv
    have ⟨hS_res_le, hS_le, _⟩ := hstoch hd1_nat hT1_nat
    have hlog_le : Real.log (2 * (d : ℝ) * ((d ^ 5 : ℕ) : ℝ)) ≤ 6 * Real.log (2 * (d : ℝ)) := by
      have harg : 2 * (d : ℝ) * ((d ^ 5 : ℕ) : ℝ) ≤ (2 * (d : ℝ)) ^ (6 : ℕ) := by
        push_cast; nlinarith [pow_pos hd0 6]
      calc Real.log (2 * (d : ℝ) * ((d ^ 5 : ℕ) : ℝ))
          ≤ Real.log ((2 * (d : ℝ)) ^ (6 : ℕ)) := Real.log_le_log (by positivity) harg
        _ = 6 * Real.log (2 * (d : ℝ)) := by rw [Real.log_pow]; norm_num
    have hlog_nn : 0 ≤ Real.log (2 * (d : ℝ) * ((d ^ 5 : ℕ) : ℝ)) :=
      Real.log_nonneg (by push_cast; nlinarith [pow_pos hd0 5, one_le_pow₀ (n := 5) (show (1 : ℝ) ≤ d by linarith)])
    have hlog_pow : (Real.log (2 * (d : ℝ) * ((d ^ 5 : ℕ) : ℝ))) ^ s ≤
        (6 : ℝ) ^ s * (Real.log (2 * (d : ℝ))) ^ s := by
      calc (Real.log (2 * (d : ℝ) * ((d ^ 5 : ℕ) : ℝ))) ^ s
          ≤ (6 * Real.log (2 * (d : ℝ))) ^ s := Real.rpow_le_rpow hlog_nn hlog_le hs0.le
        _ = (6 : ℝ) ^ s * (Real.log (2 * (d : ℝ))) ^ s :=
            Real.mul_rpow (by norm_num) (Real.log_nonneg (by linarith))
    have hnum_le : C_st * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt ((d ^ 5 : ℕ) : ℝ) *
          (Real.log (2 * (d : ℝ) * ((d ^ 5 : ℕ) : ℝ))) ^ s ≤
        (C_st * (6 : ℝ) ^ s) * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt ((d ^ 5 : ℕ) : ℝ) *
          (Real.log (2 * (d : ℝ))) ^ s := by
      have h1 := mul_le_mul_of_nonneg_left hlog_pow
        (by positivity : 0 ≤ C_st * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt ((d ^ 5 : ℕ) : ℝ))
      linarith
    have hratio_eq : ((C_st * (6 : ℝ) ^ s) * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt ((d ^ 5 : ℕ) : ℝ) *
          (Real.log (2 * (d : ℝ))) ^ s) /
          (c_adv * (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt ((d ^ 5 : ℕ) : ℝ)) =
        C * (d : ℝ) ^ (-(1 : ℝ) / 12) * (Real.log (2 * (d : ℝ))) ^ s := by
      have hsq_ne : Real.sqrt ((d ^ 5 : ℕ) : ℝ) ≠ 0 := (Real.sqrt_pos.mpr (by positivity)).ne'
      have hd_sub : (d : ℝ) ^ ((17 : ℝ) / 12) / (d : ℝ) ^ ((3 : ℝ) / 2) = (d : ℝ) ^ (-(1 : ℝ) / 12) := by
        rw [← Real.rpow_sub hd0]; norm_num
      dsimp [C]
      have hd32_ne : (d : ℝ) ^ ((3 : ℝ) / 2) ≠ 0 := (Real.rpow_pos_of_pos hd0 _).ne'
      calc ((C_st * (6 : ℝ) ^ s) * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt ((d ^ 5 : ℕ) : ℝ) *
              (Real.log (2 * (d : ℝ))) ^ s) /
              (c_adv * (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt ((d ^ 5 : ℕ) : ℝ))
          = (C_st * (6 : ℝ) ^ s / c_adv) * ((d : ℝ) ^ ((17 : ℝ) / 12) / (d : ℝ) ^ ((3 : ℝ) / 2)) *
              (Real.log (2 * (d : ℝ))) ^ s := by field_simp [hc_adv_pos.ne', hd32_ne, hsq_ne]
        _ = (C_st * (6 : ℝ) ^ s / c_adv) * (d : ℝ) ^ (-(1 : ℝ) / 12) * (Real.log (2 * (d : ℝ))) ^ s := by
            rw [hd_sub]
    have hS_num : stochasticMinimax d (d ^ 5) ≤
        (C_st * (6 : ℝ) ^ s) * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt ((d ^ 5 : ℕ) : ℝ) *
          (Real.log (2 * (d : ℝ))) ^ s := le_trans (le_trans hS_le (min_le_right _ _)) hnum_le
    have hS_res_num : stochasticMinimaxRestricted d (d ^ 5) ≤
        (C_st * (6 : ℝ) ^ s) * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt ((d ^ 5 : ℕ) : ℝ) *
          (Real.log (2 * (d : ℝ))) ^ s := le_trans (le_trans hS_res_le (min_le_right _ _)) hnum_le
    have hnum_nn : 0 ≤ (C_st * (6 : ℝ) ^ s) * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt ((d ^ 5 : ℕ) : ℝ) *
        (Real.log (2 * (d : ℝ))) ^ s :=
      mul_nonneg (by positivity) (Real.rpow_nonneg (Real.log_nonneg (by linarith)) _)
    refine ⟨⟨hadv_res_pos, hadv_pos⟩, ?_, ?_⟩
    · calc stochasticMinimax d (d ^ 5) / adversarialMinimax d (d ^ 5)
          ≤ ((C_st * (6 : ℝ) ^ s) * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt ((d ^ 5 : ℕ) : ℝ) *
              (Real.log (2 * (d : ℝ))) ^ s) /
              (c_adv * (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt ((d ^ 5 : ℕ) : ℝ)) :=
            div_le_div₀ hnum_nn hS_num hlb_pos hadv
        _ = C * (d : ℝ) ^ (-(1 : ℝ) / 12) * (Real.log (2 * (d : ℝ))) ^ s := hratio_eq
    · calc stochasticMinimaxRestricted d (d ^ 5) / adversarialMinimaxRestricted d (d ^ 5)
          ≤ ((C_st * (6 : ℝ) ^ s) * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt ((d ^ 5 : ℕ) : ℝ) *
              (Real.log (2 * (d : ℝ))) ^ s) /
              (c_adv * (d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt ((d ^ 5 : ℕ) : ℝ)) :=
            div_le_div₀ hnum_nn hS_res_num hlb_pos hadv_res
        _ = C * (d : ℝ) ^ (-(1 : ℝ) / 12) * (Real.log (2 * (d : ℝ))) ^ s := hratio_eq
  have hlim_env : Tendsto (fun d : ℕ => C * (d : ℝ) ^ (-(1 : ℝ) / 12) * (Real.log (2 * (d : ℝ))) ^ s)
      atTop (nhds 0) := by
    have h0 := (tendsto_rpow_neg_mul_log_rpow_zero (α := (1 : ℝ) / 12) (β := s) (by norm_num) hs0.le).const_mul C
    simpa [mul_zero, mul_assoc, neg_div] using h0
  refine ⟨C, s, hC_pos, hs0, fun {d} hd =>
    ⟨div_nonneg (zero_le_stochasticMinimax d (d ^ 5)) (hbound hd).1.2.le,
     (hbound hd).2.1,
     div_nonneg (zero_le_stochasticMinimaxRestricted d (d ^ 5)) (hbound hd).1.1.le,
     (hbound hd).2.2⟩, ?_, ?_⟩
  · exact squeeze_zero'
      (by filter_upwards [Filter.eventually_ge_atTop (4096 : ℕ)] with d hd
          exact div_nonneg (zero_le_stochasticMinimax d (d ^ 5)) (hbound hd).1.2.le)
      (by filter_upwards [Filter.eventually_ge_atTop (4096 : ℕ)] with d hd
          exact (hbound hd).2.1)
      hlim_env
  · exact squeeze_zero'
      (by filter_upwards [Filter.eventually_ge_atTop (4096 : ℕ)] with d hd
          exact div_nonneg (zero_le_stochasticMinimaxRestricted d (d ^ 5)) (hbound hd).1.1.le)
      (by filter_upwards [Filter.eventually_ge_atTop (4096 : ℕ)] with d hd
          exact (hbound hd).2.2)
      hlim_env

/-- **Corollary 5, Part 2 (`cor:gap`, Eq. (9), `main.tex` lines 177–200)**:
For every finite `p > 11/3`, there exists `C_p > 0` (uniform in `ε` — literal `O_p`) such that for
every `ε > 0` with `11/3 + ε ≤ p`, all `d ≥ 4096`, and all `d^{11/3 + ε} ≤ T ≤ d^p`, both
`S_d(T) / A_d(T)` and its `1/8`-Lipschitz common-minimizer restricted counterpart are nonnegative
and bounded above by `C_p * d^{-min(ε/4, 1/12)} * (log(2 d))^{s + 1/2}`, which tends to `0` as `d → ∞`! -/
theorem cor_gap_poly :
    ∃ s : ℝ, 0 < s ∧
      ∀ {p : ℝ}, (11 : ℝ) / 3 < p →
        ∃ C_p : ℝ, 0 < C_p ∧
          ∀ {ε : ℝ}, 0 < ε → (11 : ℝ) / 3 + ε ≤ p →
            (∀ {d T : ℕ}, 4096 ≤ d → (d : ℝ) ^ ((11 : ℝ) / 3 + ε) ≤ (T : ℝ) → (T : ℝ) ≤ (d : ℝ) ^ p →
              0 ≤ stochasticMinimax d T / adversarialMinimax d T ∧
              stochasticMinimax d T / adversarialMinimax d T ≤
                C_p * (d : ℝ) ^ (-min (ε / 4) ((1 : ℝ) / 12)) * (Real.log (2 * (d : ℝ))) ^ (s + 1 / 2) ∧
              0 ≤ stochasticMinimaxRestricted d T / adversarialMinimaxRestricted d T ∧
              stochasticMinimaxRestricted d T / adversarialMinimaxRestricted d T ≤
                C_p * (d : ℝ) ^ (-min (ε / 4) ((1 : ℝ) / 12)) * (Real.log (2 * (d : ℝ))) ^ (s + 1 / 2)) ∧
            Tendsto (fun d : ℕ =>
              C_p * (d : ℝ) ^ (-min (ε / 4) ((1 : ℝ) / 12)) * (Real.log (2 * (d : ℝ))) ^ (s + 1 / 2))
              atTop (nhds 0) := by
  obtain ⟨C_st, s, hCst0, hs0, hstoch⟩ := thm_stoch
  refine ⟨s, hs0, fun {p} hp_gt => ?_⟩
  set c_all : ℝ := (1 / 10000 : ℝ) / (12 * Real.sqrt 128)
  have hc_all_pos : 0 < c_all := by dsimp [c_all]; positivity
  have hp1_pos : 0 < p + 1 := by linarith
  set C_p : ℝ := (C_st * (p + 1) ^ s) / c_all
  have hCp_pos : 0 < C_p := by positivity
  refine ⟨C_p, hCp_pos, fun {ε} hε hp => ?_⟩
  set α : ℝ := min (ε / 4) ((1 : ℝ) / 12)
  have hα_pos : 0 < α := lt_min (by linarith) (by norm_num)
  refine ⟨fun {d T} hd hT_lo hT_hi => ?_, ?_⟩
  · have hd1_nat : 1 ≤ d := by omega
    have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr (by omega)
    have hd1 : (1 : ℝ) ≤ d := Nat.one_le_cast.mpr hd1_nat
    have hT1_r : (1 : ℝ) ≤ T := le_trans (Real.one_le_rpow hd1 (by linarith)) hT_lo
    have hT1_nat : 1 ≤ T := Nat.one_le_cast.mp hT1_r
    have hT0 : (0 : ℝ) < T := by linarith
    have hlog2d_ge1 : 1 ≤ Real.log (2 * (d : ℝ)) := one_le_log_two_mul hd
    have hlog2d_pos : 0 < Real.log (2 * (d : ℝ)) := by linarith
    have hsqlog_ge1 : 1 ≤ Real.sqrt (Real.log (2 * (d : ℝ))) := Real.one_le_sqrt.mpr hlog2d_ge1
    -- Lower bound from Theorem 2 (`thm_all`):
    have ⟨hadv_res, hadv⟩ := thm_all hd hT1_nat
    set M_min : ℝ := min (T : ℝ) (min (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))
      ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ)))))
    have hM_pos : 0 < M_min := lt_min hT0 (lt_min (by positivity) (by positivity))
    have hlb_pos : 0 < c_all * M_min := mul_pos hc_all_pos hM_pos
    have hadv_res_pos : 0 < adversarialMinimaxRestricted d T := lt_of_lt_of_le hlb_pos hadv_res
    have hadv_pos : 0 < adversarialMinimax d T := lt_of_lt_of_le hlb_pos hadv
    -- Upper bound from Theorem 4 (`thm_stoch`) + `log(2 d T) ≤ (p + 1) log(2 d)`:
    have ⟨hS_res_le, hS_le, _⟩ := hstoch hd1_nat hT1_nat
    have hlog_le : Real.log (2 * (d : ℝ) * (T : ℝ)) ≤ (p + 1) * Real.log (2 * (d : ℝ)) := by
      have harg : 2 * (d : ℝ) * (T : ℝ) ≤ (2 * (d : ℝ)) ^ (p + 1) := by
        have h2p : (2 : ℝ) ≤ (2 : ℝ) ^ (p + 1) := by
          calc (2 : ℝ) = (2 : ℝ) ^ (1 : ℝ) := (Real.rpow_one 2).symm
            _ ≤ (2 : ℝ) ^ (p + 1) := Real.rpow_le_rpow_of_exponent_le (by norm_num) (by linarith)
        calc 2 * (d : ℝ) * (T : ℝ)
            ≤ 2 * (d : ℝ) * (d : ℝ) ^ p := mul_le_mul_of_nonneg_left hT_hi (by positivity)
          _ = 2 * ((d : ℝ) ^ (1 : ℝ) * (d : ℝ) ^ p) := by rw [Real.rpow_one]; ring
          _ = 2 * (d : ℝ) ^ (p + 1) := by rw [← Real.rpow_add hd0, add_comm]
          _ ≤ (2 : ℝ) ^ (p + 1) * (d : ℝ) ^ (p + 1) := mul_le_mul_of_nonneg_right h2p (by positivity)
          _ = (2 * (d : ℝ)) ^ (p + 1) := (Real.mul_rpow (by norm_num) hd0.le).symm
      calc Real.log (2 * (d : ℝ) * (T : ℝ))
          ≤ Real.log ((2 * (d : ℝ)) ^ (p + 1)) := Real.log_le_log (by positivity) harg
        _ = (p + 1) * Real.log (2 * (d : ℝ)) := Real.log_rpow (by positivity) _
    have hlog_nn : 0 ≤ Real.log (2 * (d : ℝ) * (T : ℝ)) := Real.log_nonneg (by nlinarith)
    have hlog_pow : (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ s ≤
        (p + 1) ^ s * (Real.log (2 * (d : ℝ))) ^ s := by
      calc (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ s
          ≤ ((p + 1) * Real.log (2 * (d : ℝ))) ^ s := Real.rpow_le_rpow hlog_nn hlog_le hs0.le
        _ = (p + 1) ^ s * (Real.log (2 * (d : ℝ))) ^ s := Real.mul_rpow hp1_pos.le hlog2d_pos.le
    -- Key 3-way ratio bound `(d^{17/12} * √T) / M_min ≤ d^{-α} * √(log(2 d))`!
    have hratio_M : ((d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ)) / M_min ≤
        (d : ℝ) ^ (-α) * Real.sqrt (Real.log (2 * (d : ℝ))) := by
      have hcase1 : ((d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ)) / (T : ℝ) ≤
          (d : ℝ) ^ (-α) * Real.sqrt (Real.log (2 * (d : ℝ))) := by
        have hrew : ((d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ)) / (T : ℝ) =
            (d : ℝ) ^ ((17 : ℝ) / 12) * (T : ℝ) ^ (-(1 : ℝ) / 2) := by
          rw [Real.sqrt_eq_rpow, div_eq_mul_inv, mul_assoc, ← Real.rpow_neg_one (T : ℝ),
            ← Real.rpow_add hT0]; norm_num
        have hT_pow : (T : ℝ) ^ (-(1 : ℝ) / 2) ≤ (d : ℝ) ^ (-(11 : ℝ) / 6 - ε / 2) := by
          calc (T : ℝ) ^ (-(1 : ℝ) / 2)
              ≤ ((d : ℝ) ^ ((11 : ℝ) / 3 + ε)) ^ (-(1 : ℝ) / 2) :=
                Real.rpow_le_rpow_of_nonpos (Real.rpow_pos_of_pos hd0 _) hT_lo (by norm_num)
            _ = (d : ℝ) ^ (((11 : ℝ) / 3 + ε) * (-(1 : ℝ) / 2)) := (Real.rpow_mul hd0.le _ _).symm
            _ = (d : ℝ) ^ (-(11 : ℝ) / 6 - ε / 2) := by congr 1; ring
        have hα_le : α ≤ (1 : ℝ) / 12 := min_le_right _ _
        calc ((d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ)) / (T : ℝ)
            = (d : ℝ) ^ ((17 : ℝ) / 12) * (T : ℝ) ^ (-(1 : ℝ) / 2) := hrew
          _ ≤ (d : ℝ) ^ ((17 : ℝ) / 12) * (d : ℝ) ^ (-(11 : ℝ) / 6 - ε / 2) :=
              mul_le_mul_of_nonneg_left hT_pow (by positivity)
          _ = (d : ℝ) ^ (-(5 : ℝ) / 12 - ε / 2) := by rw [← Real.rpow_add hd0]; congr 1; ring
          _ ≤ (d : ℝ) ^ (-α) := Real.rpow_le_rpow_of_exponent_le hd1 (by linarith)
          _ ≤ (d : ℝ) ^ (-α) * Real.sqrt (Real.log (2 * (d : ℝ))) :=
              le_mul_of_one_le_right (by positivity) hsqlog_ge1
      have hcase2 : ((d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ)) /
            (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4)) ≤
          (d : ℝ) ^ (-α) * Real.sqrt (Real.log (2 * (d : ℝ))) := by
        have hrew : ((d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ)) /
              (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4)) =
            (d : ℝ) ^ ((11 : ℝ) / 12) * (T : ℝ) ^ (-(1 : ℝ) / 4) := by
          rw [Real.sqrt_eq_rpow, Real.sqrt_eq_rpow, mul_div_mul_comm,
            ← Real.rpow_sub hd0, ← Real.rpow_sub hT0]; norm_num
        have hT_pow : (T : ℝ) ^ (-(1 : ℝ) / 4) ≤ (d : ℝ) ^ (-(11 : ℝ) / 12 - ε / 4) := by
          calc (T : ℝ) ^ (-(1 : ℝ) / 4)
              ≤ ((d : ℝ) ^ ((11 : ℝ) / 3 + ε)) ^ (-(1 : ℝ) / 4) :=
                Real.rpow_le_rpow_of_nonpos (Real.rpow_pos_of_pos hd0 _) hT_lo (by norm_num)
            _ = (d : ℝ) ^ (((11 : ℝ) / 3 + ε) * (-(1 : ℝ) / 4)) := (Real.rpow_mul hd0.le _ _).symm
            _ = (d : ℝ) ^ (-(11 : ℝ) / 12 - ε / 4) := by congr 1; ring
        have hα_le : α ≤ ε / 4 := min_le_left _ _
        calc ((d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ)) /
              (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))
            = (d : ℝ) ^ ((11 : ℝ) / 12) * (T : ℝ) ^ (-(1 : ℝ) / 4) := hrew
          _ ≤ (d : ℝ) ^ ((11 : ℝ) / 12) * (d : ℝ) ^ (-(11 : ℝ) / 12 - ε / 4) :=
              mul_le_mul_of_nonneg_left hT_pow (by positivity)
          _ = (d : ℝ) ^ (-(ε / 4)) := by rw [← Real.rpow_add hd0]; congr 1; ring
          _ ≤ (d : ℝ) ^ (-α) := Real.rpow_le_rpow_of_exponent_le hd1 (by linarith)
          _ ≤ (d : ℝ) ^ (-α) * Real.sqrt (Real.log (2 * (d : ℝ))) :=
              le_mul_of_one_le_right (by positivity) hsqlog_ge1
      have hcase3 : ((d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ)) /
            ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ)))) ≤
          (d : ℝ) ^ (-α) * Real.sqrt (Real.log (2 * (d : ℝ))) := by
        have hrew : ((d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ)) /
              ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ)))) =
            (d : ℝ) ^ (-(1 : ℝ) / 12) * Real.sqrt (Real.log (2 * (d : ℝ))) := by
          have hd32_ne : (d : ℝ) ^ ((3 : ℝ) / 2) ≠ 0 := (Real.rpow_pos_of_pos hd0 _).ne'
          have hsqT_ne : Real.sqrt (T : ℝ) ≠ 0 := (Real.sqrt_pos.mpr hT0).ne'
          have hsqL_ne : Real.sqrt (Real.log (2 * (d : ℝ))) ≠ 0 := (Real.sqrt_pos.mpr hlog2d_pos).ne'
          have hd_sub : (d : ℝ) ^ ((17 : ℝ) / 12) / (d : ℝ) ^ ((3 : ℝ) / 2) = (d : ℝ) ^ (-(1 : ℝ) / 12) := by
            rw [← Real.rpow_sub hd0]; norm_num
          rw [← hd_sub]; field_simp [hd32_ne, hsqT_ne, hsqL_ne]
        rw [hrew]
        have hα_le : α ≤ (1 : ℝ) / 12 := min_le_right _ _
        exact mul_le_mul_of_nonneg_right (Real.rpow_le_rpow_of_exponent_le hd1 (by linarith))
          (Real.sqrt_nonneg _)
      rcases le_total (T : ℝ) (min (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))
          ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ))))) with h1 | h1
      · have hMeq : M_min = (T : ℝ) := min_eq_left h1
        rw [hMeq]; exact hcase1
      · have hMeq : M_min = min (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))
            ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ)))) :=
          min_eq_right h1
        rw [hMeq]
        rcases le_total (Real.sqrt (d : ℝ) * (T : ℝ) ^ ((3 : ℝ) / 4))
            ((d : ℝ) ^ ((3 : ℝ) / 2) * Real.sqrt (T : ℝ) / Real.sqrt (Real.log (2 * (d : ℝ)))) with h2 | h2
        · rw [min_eq_left h2]; exact hcase2
        · rw [min_eq_right h2]; exact hcase3
    have hcomb : (C_st * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
          (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ s) / (c_all * M_min) ≤
        C_p * (d : ℝ) ^ (-α) * (Real.log (2 * (d : ℝ))) ^ (s + 1 / 2) := by
      have hlog_add : (Real.log (2 * (d : ℝ))) ^ s * Real.sqrt (Real.log (2 * (d : ℝ))) =
          (Real.log (2 * (d : ℝ))) ^ (s + 1 / 2) := by
        rw [Real.sqrt_eq_rpow, ← Real.rpow_add hlog2d_pos]
      have hstep1 : (C_st * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
            (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ s) / (c_all * M_min) ≤
          (C_st * (p + 1) ^ s / c_all) * (((d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ)) / M_min) *
            (Real.log (2 * (d : ℝ))) ^ s := by
        have hnum := mul_le_mul_of_nonneg_left hlog_pow
          (by positivity : 0 ≤ C_st * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ))
        have hdiv := div_le_div_of_nonneg_right hnum hlb_pos.le
        have heq : (C_st * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
              ((p + 1) ^ s * (Real.log (2 * (d : ℝ))) ^ s)) / (c_all * M_min) =
            (C_st * (p + 1) ^ s / c_all) * (((d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ)) / M_min) *
              (Real.log (2 * (d : ℝ))) ^ s := by
          field_simp [hc_all_pos.ne', hM_pos.ne']
        linarith
      calc (C_st * (d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ) *
              (Real.log (2 * (d : ℝ) * (T : ℝ))) ^ s) / (c_all * M_min)
          ≤ C_p * (((d : ℝ) ^ ((17 : ℝ) / 12) * Real.sqrt (T : ℝ)) / M_min) *
              (Real.log (2 * (d : ℝ))) ^ s := hstep1
        _ ≤ C_p * ((d : ℝ) ^ (-α) * Real.sqrt (Real.log (2 * (d : ℝ)))) *
              (Real.log (2 * (d : ℝ))) ^ s :=
            mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hratio_M hCp_pos.le) (by positivity)
        _ = C_p * (d : ℝ) ^ (-α) * ((Real.log (2 * (d : ℝ))) ^ s * Real.sqrt (Real.log (2 * (d : ℝ)))) := by ring
        _ = C_p * (d : ℝ) ^ (-α) * (Real.log (2 * (d : ℝ))) ^ (s + 1 / 2) := by rw [hlog_add]
    refine ⟨div_nonneg (zero_le_stochasticMinimax d T) hadv_pos.le, ?_,
      div_nonneg (zero_le_stochasticMinimaxRestricted d T) hadv_res_pos.le, ?_⟩
    · exact le_trans (div_le_div₀ (by positivity) (le_trans hS_le (min_le_right _ _)) hlb_pos hadv) hcomb
    · exact le_trans (div_le_div₀ (by positivity) (le_trans hS_res_le (min_le_right _ _)) hlb_pos hadv_res) hcomb
  · have h0 := (tendsto_rpow_neg_mul_log_rpow_zero (α := α) (β := s + 1 / 2) hα_pos (by linarith)).const_mul C_p
    simpa [mul_zero, mul_assoc] using h0

end Corollary5Gap

end ML2BCO
