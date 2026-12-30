# A Dimension Gap in Bandit Convex Optimization: Oblivious Losses with a Common Minimizer

**Qian Peng and Peiwei Wu** · 23 December 2026  
Corresponding author Qian Peng · [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au)  
[Preprint series](https://doi.org/10.5281/zenodo.25394601) · [Published source and verification archive](https://doi.org/10.5281/zenodo.25788555)

## The standalone separation

On the Euclidean unit ball a learner observes one exact value per round of a convex loss in $[0,1]$. Both games measure expected regret against the best fixed action in hindsight, using the infimum even if no minimizer exists. Write $A_d$ for oblivious sequences, $S_d$ for independent draws from a single law, and use a superscript $\mathrm c$ for $1/8$-Lipschitz losses with a common minimizer.

**Theorem 4** proves $S_d(T)=\widetilde O(d^{17/12}\sqrt T)$ without assuming Lipschitz continuity. **Corollary 5** pairs it with Theorem 2, equation (3). For every fixed $p>11/3$ and $T=\lceil d^p\rceil$, the proof gives

$$
\frac{S_d(T)}{A_d^{\mathrm c}(T)}
=\widetilde O_p\!\left(d^{-\min\{(p-11/3)/4,\,1/12\}}\right).
$$

This bounds both $S_d/A_d$ and $S_d^{\mathrm c}/A_d^{\mathrm c}$. Equation (9) treats the full window $d^{11/3+\epsilon}\le T\le d^p$ with a constant uniform in $0<\epsilon\le p-11/3$ for fixed finite $p$. At $T=d^5$, Theorem 1 gives (8) without the extra square root of a logarithm.

| Proof in [main.tex](main.tex) | What it supplies |
| --- | --- |
| Section 4.2 and Appendix A | The scalar channel, sign tests and cap estimate prove Proposition 10. Equal weights give (3). Geometric weights give (2), (4) and (5). |
| Section 4.1 and Appendix B | The short policy gives $A_d(T)\le\min\{T,4\sqrt d\,T^{3/4}\}$ and the large-gap branch of Lemma 14. At $d^3$, (3) gives the matching order $d^{11/4}$. |
| Appendices C–F | The frame, sampler, filter and acceleration prove the small-gap branch with expected cost $\widetilde O(d^{17/6}/G)$ at gap $G$. |
| Appendices G–H | Restart and validation bound scalar pseudo-regret. Independence of the fields then gives the realized-comparator bound. |

The proof uses neither the multiscale graph nor a subsequent stochastic bound. The perturbation at the end of Section 5.6 preserves the separation when the common minimizer is required to be unique.

## Further horizon bounds

Section 2 states Theorems A and B. With $L_d=\log(2d)$ and $\ell_d=\log(2+L_d)$, the oblivious game has order $\min\{T,\sqrt d\,T^{3/4}\}$ through $T_c=d^4/L_d^{2/3}$. The stochastic game shares that order through $d^{10/3}$. At $d^4$ the oblivious lower bound is $\Omega(d^{7/2}\ell_d^{1/3}/L_d^{1/6})$. At $\lceil d^{4+\eta}\rceil$ for fixed $\eta>0$ it exceeds $d^{3/2}\sqrt T$ by a factor of order $\sqrt\eta\,L_d^{1/3}/\ell_d^{1/6}$.

**Theorem B** gives one distribution for all policies and all $1/d\le\lambda\le1$ at each integer horizon $T\ge1$ on $B_2^d\subseteq\mathcal K\subseteq HB_2^d$ for every $d\ge1$. Every sequence has a unique common minimizer and $1/(8H)$-Lipschitz losses. The probability that regret falls below $c\lambda H\mathcal R_d(T/H^2)$ is at most $C\lambda$, with $\mathcal R_d$ defined in Section 2. In large dimension Section 5.5 uses observed loss sums when $T/H^2\ge d^3$. Section 5.6 controls the first queries directly at shorter horizons and gives a mixture of i.i.d. laws at the stochastic lower-bound scale. The draws are independent conditional on the hidden geometry. Section 5.7 covers the remaining dimensions with nested intervals. In every dimension the fixed-threshold bound gives positive success probability, even when the linear probability bound is vacuous.

Section 6 gives the ball upper bound $O(d^{3/2}\sqrt T(1+\log_+(T/d^4)))$. At $T=d^4$ the lower and upper bounds still differ by a factor of order $L_d^{1/6}/\ell_d^{1/3}$.

## Comparisons using external bounds

On an interval, Section 5.7 gives a lower bound of order $\sqrt{T\log(2T)}$ even with a common unique minimizer. Using the upper bounds of [Gao and Gao, Theorem 1.1](https://arxiv.org/abs/2612.22929), the comparison after Appendix H gives this order for oblivious losses and $\sqrt T$ for i.i.d. fields. A sublevel-set argument controls the realized comparator without an extra logarithm.

After Appendix H, an unnumbered corollary assumes the realized-comparator estimate of *Contracted direction searches for stochastic bandit convex optimization*, Theorem 1.1, with $\alpha=(345+\sqrt2)/246$. Under that hypothesis the same division gives a saving of $\min\{(p-4\alpha+2)/4,3/2-\alpha\}$ up to logarithms for fixed $p>4\alpha-2$. This threshold describes the comparison. The paper makes no converse claim.

## Verification

The LaTeX source includes the bibliography and requires no external figures or data.

Run the checks from this directory in a Python environment with NumPy and SymPy installed. Keep assertions enabled.

```sh
OMP_NUM_THREADS=1 python3 -IB -W error verify.py
OMP_NUM_THREADS=1 python3 -IB -W error verify.py --require-sympy
OMP_NUM_THREADS=1 python3 -IB -W error verify_graph.py
OMP_NUM_THREADS=1 python3 -IB -W error verify_transition.py
```

- `verify.py` checks finite instances of the scalar channel, signs, rounding, Gaussian estimates, projected updates, acceleration and exponent arithmetic. For the conditional comparison, the optional symbolic checks verify only the exponent arithmetic.
- `verify_graph.py` checks support functions, fixed-history likelihood derivatives, posterior compression, the projected trace estimate, short-prefix arithmetic, nested intervals and a rational adaptive tree for the stopping identity.
- `verify_transition.py` checks the schedule, clipping, inverse forms, Gaussian integration weights, the short policy and conditional means on finite trees.

The last two scripts need only the standard library. Finite tests leave the universal statements and probability transfers to the paper.

## Lean 4 scope

The 36 Lean files in `formal/` match the sources in `ML2BCOLean-v232-lean4.tar.gz`. The archive uses Lean 4.35.0 and Mathlib revision `56a00585`. From `formal/`, with the Lean toolchain manager and Git installed, run

```sh
lake exe cache get
lake --wfail build
lake env lean ML2BCOLean/Audit.lean
```

The definitions are in `ML2BCOLean/Spec.lean` and the statement checks in `ML2BCOLean/SpecGate.lean`. The following names are in the `ML2BCO` namespace.

| Result in the paper | Checked declarations |
| --- | --- |
| Theorem 1 | `thm_main_law`, `thm_main` |
| Theorem 2 | `thm_all`, `thm_transition`, `thm_fourth` |
| Theorem 3 | `thm_short`, `thm_short_restricted`, `thm_short_d3_order`, `thm_short_d3_little_o` |
| Theorem 4 | `thm_stoch_scalar_oracle`, `thm_stoch` |
| Corollary 5 | `cor_gap_d5`, `cor_gap_poly` |

The supplied `lean4_verification_logs/` record the build, axiom audit and replays by `leanchecker`, `leanchecker-paranoid` and `nanoda_bin` 0.4.19. The 50 exports include 13 results, 13 statement bindings, one equality check and 23 primitive unfolding checks. The audit reports only `propext`, `Classical.choice` and `Quot.sound`. Nanoda reports zero typechecker errors and one axiom-printing diagnostic. The archive includes the logs and source digests.

The scalar policy is chosen before the objective and oracle run. The formal scalar bound uses log exponent 216. Its large-gap proof uses Gaussian descent with the radial extension, while Appendix B uses the compact kernel of Section 4.1. Both give the stated existence result. The opening ratio and ceiling argument are deductions from the bounds. Theorems A and B, uniqueness, the optimized constant in Section 4.1 and both comparisons after Appendix H are outside the archive.

The archived Lean sources retain the earlier subtitle and section references. Old Section 3 corresponds to Appendix A and Section 4.2, old Section 4 to Section 4.1, and old Sections 5–11 to Appendices B–H. Use declaration names and TeX labels for precise references.

## Preferred citation

Qian Peng and Peiwei Wu. *A Dimension Gap in Bandit Convex Optimization: Oblivious Losses with a Common Minimizer*. Preprint. [Concept DOI 10.5281/zenodo.25394601](https://doi.org/10.5281/zenodo.25394601).

## Author contributions and use of AI

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical framework and proof strategy, reviewed and revised the manuscript and the Lean 4 formalization scope, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, Lean 4 formalization, verification scripting, and manuscript drafting.
