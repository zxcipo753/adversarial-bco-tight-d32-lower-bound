# A Dimension Gap in Bandit Convex Optimization: Stochastic versus Adversarial Regret

**Qian Peng and Peiwei Wu** · Preprint, verification bundle, and Lean 4 formalization · Version `2.2.0` · December 20, 2026

Correspondence: Qian Peng, `qianpeng@student.unimelb.edu.au`

Concept DOI: `10.5281/zenodo.25394601` · Previous version `2.1.0`: `10.5281/zenodo.25398027`.

The learner plays one point in the Euclidean unit ball and observes only its loss. Both games use convex losses in $[0,1]$ and the best **single point in hindsight**. In $A_d(T)$ the adversary fixes a deterministic sequence before play; in $S_d(T)$ the losses are independent draws from one unknown law. Both quantities are minimax expected regret.

## Results

- **Theorem 1.** For $0<\eta\le1$, integer $d\ge\max\{4096,256/\eta\}$ and every integer $T\ge\lceil d^{4+\eta}\rceil$, $A_d(T)\ge (10^{-4}/192)\sqrt\eta\,d^{3/2}\sqrt T$. One oblivious law works against every policy, with no upper cutoff on $T$.
- **Theorem 2.** The all-horizons lower bound is a constant times the minimum of $T$, $\sqrt d\,T^{3/4}$ and $d^{3/2}\sqrt{T/\log(2d)}$. Tuning the geometric weights at $T=d^4$ improves this to $\Omega(d^{7/2}\sqrt{\log\log d/\log d})$. This is the best order obtainable by tuning weights under Proposition 6's sufficient tail condition, not an upper bound on the game. Both lower bounds use $1/8$-Lipschitz losses with a common minimizer.
- **Theorem 3.** $A_d(T)\le\min\{T,4\sqrt d\,T^{3/4}\}$ and $A_d(d^3)=\Theta(d^{11/4})$. The fourth power separates fixed polynomial exponents, not a proved constant-factor transition at the endpoint.
- **Theorem 4.** $S_d(T)\le\min\{T,Cd^{17/12}\sqrt T\log^s(2dT)\}$ for bounded i.i.d. convex fields without a global Lipschitz constant. The realized comparator uses independence of the fields at fixed net points.
- **Corollary 5.** At $T=d^5$ the ratio $S_d(T)/A_d(T)$ is $\widetilde O(d^{-1/12})$. For fixed $\epsilon>0$ and $d^{11/3+\epsilon}\le T\le d^p$ with fixed finite $p$, the guaranteed saving is $\min\{\epsilon/4,1/12\}$ in the exponent, up to logarithms. This also holds if both classes have the stated Lipschitz and common-minimizer restrictions. The result does not settle $T=d^{11/3}$, a uniform little-oh across superpolynomial horizons, or the optimal stochastic exponent.

**Scalar oracle (pseudo-regret only).** For a fixed convex mean $f$ and responses $Z_t\in[0,1]$, require $\mathbb E[Z_t\mid\mathcal G_t]=f(Y_t)$, where $\mathcal G_t$ includes the full public history, private state and all coins drawn through the current query, including any pre-projection Gaussian. Conditioning only on the public history and projected point could hide a radius used in the score. Each subsequent coin is fresh and independent of all preceding information. A uniform drawn after the response converts it to a bit with conditional law $\mathrm{Bernoulli}(f(Y_t))$, even after a random number of plays. The policy uses this stationary kernel for nonlinear randomized levels without an extra play.

The five results require no external bandit theorem or numerical check. The preprint upper bounds discussed in Section 2 are conditional comparisons. The stochastic method is information-theoretic: large fixed logarithmic powers preclude inferring a practical crossover or running time from these asymptotic bounds.

## Reproduce

Run in a directory containing the release files. The PDF needs only `main.tex` and Tectonic; the bibliography is inline. Tectonic may fetch TeX resources on first use. The default verification run needs Python 3.8 or newer with NumPy. SymPy is needed only for the additional symbolic mode. Neither run needs SciPy, the source archives, the manuscript, a network connection, or any data files.

```sh
tectonic main.tex
python3 verify.py
python3 verify.py --require-sympy
```

Install the Python dependencies if needed with `python3 -m pip install numpy sympy` in a suitable environment. Tested with Python 3.8.10, NumPy 1.24.4, SymPy 1.13.3 and Tectonic 0.17.0. Both Python modes use seed `20261219`. Do not use `-O` or `PYTHONOPTIMIZE`; the verifier requires assertions. Success means exit status zero and the final line `All local checks passed. Finite tests are not the universal proof.`

## What the checks measure

| Component | Procedure and interpretation |
| --- | --- |
| Realized loss | Evaluate `Block.loss` on the same 101 stored uniforms at the origin and the common minimizer. The positive difference must agree with $\gamma\sum U_t(1-U_t)$ within $10^{-13}$ (about `0.000211332517629` here). Check `65/128`, `33/64`, `1/2` at the stress scale. An independent scalar dual solve calibrates a binding cut with normalized loss above 2 at both $\gamma=1/32$ and $1.25\cdot10^{-5}$. |
| Endpoint signal | For $d=4096$, $\eta=1/2$, $m=16$, $T=2^{54}$, check every block at $U=1/4,3/4$. The minimizer must return $U$; the origin must cost $3\gamma/16=2.288818359375\cdot10^{-9}$ more, to relative tolerance $10^{-7}$. Fractions sum rounded outputs exactly. At $2^d$ the scaling checks use rational squares, not floating-point subtraction. |
| Information | Compare the directional KL series with density quadrature. Enumerate all 128 sign arrays in dimension four and cross-check the two blocks' probe parameters against `Block.loss`. Each current basis is right-multiplied by the Householder reflection taking the first coordinate to the normalized sign row; discard its first column. Integrating the adaptive branches under their own laws gives `KL(Q||P) ≈ 9.46641141328e-11` and expected regret `≈ 3.90748767783e-5`. These numbers depend on the basis; they are not sampled trajectories. |
| Horizons | Integer roots certify the first permitted round, e.g. `18034198176219294` for $d=4097,\eta=1/2$. Rational inequalities and multiplicities handle large horizons including $2^d$, not a loop through every round. Transition probes use log coordinates. The displayed KL bounds are envelopes. |
| Kernel and boundary | Check $V=2d(d+4)$, the center derivative with its $(1-\delta)$ factor, and discontinuous endpoint losses with an interior cusp. Test steep radial extensions on 12,000 chords and integrate 12 pairs of hinge means and curvatures across the real/virtual gate, with the virtual normalizer frozen. |
| Stochastic components | Compare Gaussian hinge/support interpolation with its trace derivative and the signed Gaussian blend with centered differences through the cutoff. Test nonlinear signed reads, nonlinear full versus paired-half steps, finite-grid stationary means, and projected scalar saddle updates with radial summation by parts. These reduced examples do not simulate the policy end to end or certify a universal martingale bound. |
| Exceptional histories | Trace prescribed clipped steps for a quadratic energy through $K=1024$ and separately evaluate the analytic lower envelope in Appendix A. Check the $O(K^4)$ potential and $O(K^3)$ positive increment separately. The envelope neither samples rare histories nor proves their positive probability. |

## Mutation test

Run from the same directory. Each mutation replaces `Block.loss` in memory for one fresh `verify.main()` run. Only the expected assertion counts as rejection; the unchanged control must pass.

```sh
python3 -B - <<'PY'
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
import verify

original = verify.Block.loss
cases = {
    'constant': 'missing realized signal',
    'half': 'wrong realized signal scale',
    'tiny-zero': 'missing endpoint signal',
    'tiny-half': 'wrong endpoint signal',
    'small-cap': 'active-cut signal',
}
for mode, reason in cases.items():
    def mutant(block, point, uniform, gamma):
        if mode == 'constant' or (mode == 'tiny-zero' and gamma < 1e-6):
            return uniform
        if mode == 'half' or (mode == 'tiny-half' and gamma < 1e-6):
            gamma /= 2
        if mode == 'small-cap' and gamma < 1e-4:
            return verify.channel(uniform, gamma * min(2, block.values(point)[0]))
        return original(block, point, uniform, gamma)
    try:
        with patch.object(verify.Block, 'loss', mutant), redirect_stdout(StringIO()):
            verify.main()
    except AssertionError as failure:
        if reason not in str(failure):
            raise
        print('Rejected', mode, '-', failure)
    else:
        raise AssertionError('Unexpected acceptance: ' + mode)
verify.main()
PY
```

## Files and provenance

| File | Purpose |
| --- | --- |
| `main.tex` | Complete proofs, appendices, and bibliography. The oblivious argument is in Section 3, one-point smoothing in Section 4, and the stochastic argument in Sections 5–11. |
| `main.pdf` | Compiled manuscript. |
| `verify.py` | Unified standalone checks for all three arguments; replaces separate verification commands. |
| `ML2BCOLean_4K_verified.tar.gz` | Complete end-to-end Lean 4.35.0 / Mathlib formalization (`36` files, `75,162` lines, `0 sorry`, `0` custom axioms, `0 native_decide`, all 13 headline theorems + 23 native `rfl` primitive gates + 13 Spec-Gate bindings = 50 exported declarations). |
| `lean4_verification_logs/` | Quadruple-kernel verification logs (`lake --wfail build`, `leanchecker`, `leanchecker-paranoid`, `nanoda_bin 0.4.19` checking `67,866` declarations with `0` errors), `#print axioms` output (`50/50` strictly `[propext, Classical.choice, Quot.sound]`), target manifest, and SHA-256 digests. |
| `README.md` | Scope, build instructions, expected observations and source mapping. |
| `CITATION.cff` | Software metadata with the accompanying preprint as preferred citation. |
| `.zenodo.json` | Preprint metadata with concept and predecessor relations. |

**Short horizons.** Section 4 follows one-point descent in the spirit of Flaxman–Kalai–McMahan. Lattimore, *Bandit Convex Optimisation* (arXiv:2402.06535v5, Assumption 6.1 and Theorem 6.13), already gives the bounded-loss rate with a logarithmic factor on the ball. The upper-side improvement is log removal; tightness at $d^3$ also requires the lower bound.

**Stochastic framework.** The proof builds on Lattimore–György (COLT 2023) and substantially adapts `mt0-svg/stochastic-bco`, tag `v1.3.0`, release DOI `10.5281/zenodo.25245559`, concept DOI `10.5281/zenodo.24766209`. That preprint already gives the $17/12$ exponent for Lipschitz objectives and the realized comparator for bounded i.i.d. Lipschitz fields (Theorems 1.1 and 10.1, Lemma 10.2), and discusses $11/3$, the $1/12$ saving and adaptive losses. Its Sections 2–8 and Appendices C, D and F inform the stages, frame, width proof, free energy, filter, randomized levels and acceleration here. The comparison here is against **oblivious** sequences and covers bounded fields without a Lipschitz assumption.

**Radial extension.** Equation (46), including the factor 2, is from Fokkema, van der Hoeven, Lattimore and Mayo (COLT 2024, full paper arXiv:2406.06506v1, §3, pp. 6–7, “Extension and the regret” after Lemma 4). See also Lattimore (Eq. 10.6), Bakhtiari–Jamieson–Lattimore–Ratliff (arXiv:2611.33531v1, §3, Lemma 1) and He–Zhang (arXiv:2612.04942v1, Eq. 5, crediting Bakhtiari et al.). The Lipschitz extension in mt0-svg's Lemma 2.2 is different. We combine exact derivatives of the known smoothed penalty, normalized play-free updates, a convex cutoff and signed reads, and bound their costs. Section 7 credits Kim–Milman's reverse heat flow; Section 8 credits McLeish and Rhee–Glynn for randomized telescoping. No external archive is a build or verification dependency.

## Preferred citation

Qian Peng and Peiwei Wu. *A Dimension Gap in Bandit Convex Optimization: Stochastic versus Adversarial Regret*. Preprint, version `2.2.0`, December 20, 2026. Concept DOI `10.5281/zenodo.25394601`.
