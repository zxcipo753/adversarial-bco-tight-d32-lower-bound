"""Finite checks for the horizon schedule and Gaussian integration weights."""

import math
import random

from math import exp, log, sqrt, pi, fsum
from collections import Counter

counts = Counter()
peak = Counter()


def check(condition, what, *args):
    if not condition:
        raise ArithmeticError((what,) + args)
    counts[what] += 1


def close(x, y, tol, what):
    err = abs(x-y) / (1+abs(x)+abs(y))
    check(err <= tol, what, x, y, err)
    peak[what] = max(peak[what], err)


def dot(x, y):
    return fsum(a*b for a, b in zip(x, y))


def norm2(x):
    return dot(x, x)


def mv(A, v):
    return [dot(a, v) for a in A]


def transpose(A):
    return [list(r) for r in zip(*A)]


def mm(A, B):
    return [mv(transpose(B), row) for row in A]


def eye(n):
    return [[float(i == j) for j in range(n)] for i in range(n)]


def inv(A):
    n = len(A)
    a = [r[:] + u for r, u in zip(A, eye(n))]
    for j in range(n):
        i = max(range(j, n), key=lambda k: abs(a[k][j]))
        a[i], a[j] = a[j], a[i]
        d = a[j][j]
        if abs(d) < 1e-25:
            raise ArithmeticError("singular test matrix")
        a[j] = [x/d for x in a[j]]
        for i in range(n):
            if i != j:
                b = a[i][j]
                a[i] = [x-b*y for x, y in zip(a[i], a[j])]
    return [r[n:] for r in a]


def mean(p, rows):
    return [dot(p, r) for r in zip(*rows)]


def second(p, rows):
    return mm(transpose(rows), [[w*x for x in r] for w, r in zip(p, rows)])


def chol(A):
    out = [[0.]*len(A) for _ in A]
    for i in range(len(A)):
        for j in range(i+1):
            d = A[i][j]-dot(out[i], out[j])
            out[i][j] = sqrt(d) if i == j else d/out[j][j]
    return out


def offset(a, b):
    return [x-y for x, y in zip(a, b)]


def unit(rng, d):
    x = [rng.gauss(0, 1) for _ in range(d)]
    n = sqrt(norm2(x))
    return [v/n for v in x]


def clip_tests(rng, trials):
    # This example forces a dimension drop in the limiting covariance.
    p = [0.999, 0.001]
    t = [1., 1.]
    for _ in range(8):
        t = [min(1., sqrt(8*w)*v) for w, v in zip(p, t)]
    check(t[1] < 1e-8 and t[0] == 1., "vanishing direction")
    check(1/p[1] > 8, "reject positive clipping in rare direction")
    for _ in range(trials):
        k = rng.randrange(1, 6)
        n = k+8
        # A dense spanning core plus rare correlated outliers.
        p = [0.8/k]*k + [0.2/(n-k)]*(n-k)
        w = eye(k) + [[rng.gauss(0, 4) for _ in range(k)] for _ in range(n-k)]
        t = [1.]*n
        for step in range(500):
            M = second([s*u*u for s, u in zip(p, t)], w)
            U = inv(M)
            lev = [dot(x, mv(U, x)) for x in w]
            tn = [min(1., sqrt(4*k/e)) for e in lev]
            check(max(offset(tn, t)) < 1e-9, "monotone clipping")
            check(sum(v for v, r in zip(p, tn) if r < 1.-1e-9) <= .25000001,
                  "clipped mass")
            if max(u*u*e for u, e in zip(t, lev)) <= 4*k + 2e-6:
                break
            t = tn
        else:
            raise ArithmeticError("clipping failed to converge on spanning core")
        x = [[0.]*k]+[[a*b for a in r] for r, b in zip(w, t)]
        prob = [.5]+[s/2 for s in p]
        center = mean(prob, x)
        w = [offset(a, center) for a in x]
        invcov = inv(second(prob, w))
        check(max(dot(a, mv(invcov, a)) for a in w) < 40*k, "anchor leverage")


def gaussian(v, p, H, s, derivatives=True):
    # In standardized coordinates the play is m. Here 'flow' is l_i A_i.
    k = len(s)
    a = [[1.]+x for x in v]
    b = [[z/sqrt(H) for z in x] for x in v]
    l = [exp(dot(bi, s)-norm2(bi)/2) for bi in b]
    weights = [x*y for x, y in zip(p, l)]
    q = sum(weights)
    alpha = [x/q for x in weights]
    m = mean(alpha, v)
    U = inv(second(weights, a))
    Ua = [mv(U, ai) for ai in a]
    flow = [[sqrt(H)*q*li*z for z in ui[1:]] for li, ui in zip(l, Ua)]
    if not derivatives:
        return m, flow
    Bp = [second([t*bi[j] for t, bi in zip(weights, b)], a) for j in range(k)]
    deriv = []
    score = []
    for u, bi, li, f in zip(Ua, b, l, flow):
        cols = []
        for j in range(k):
            tmp = mv(U, mv(Bp[j], u))[1:]
            cols.append([h*(bi[j]+m[j]/sqrt(H))-sqrt(H)*q*li*z
                         for z, h in zip(tmp, f)])
        jac = transpose(cols)
        deriv.append(jac)
        score.append(q-li+sum(jac[j][j] for j in range(k))-dot(s, f))
    return m, flow, deriv, score, q, l


def channel_tests(rng, trials):
    for h in range(trials):
        k = 1+h % 4
        n = 2*k+3
        p = [exp(rng.uniform(-5, 1)) for _ in range(n)]
        p = [t/sum(p) for t in p]
        x = [[rng.gauss(0, 1) for _ in range(k)] for _ in range(n)]
        center = mean(p, x)
        x = [offset(a, center) for a in x]
        B = inv(chol(second(p, x)))
        v = [mv(B, a) for a in x]
        H = max(map(norm2, v))
        s = [rng.gauss(0, 1) for _ in range(k)]
        if h % 5 == 0:
            s[h % k] = 4.25
        m, flow, deriv, score, q, l = gaussian(v, p, H, s)
        check(q >= exp(-.5)-1e-9, "mixture lower bound")
        close(dot(p, score), 0., 5e-7, "score centering")
        offsets = [offset(vi, m) for vi in v]
        C = second([x*y/q for x, y in zip(p, l)], offsets)
        for a, f, li in zip(offsets, flow, l):
            for left, right in zip(mv(C, f), a):
                close(left, sqrt(H)*li*right, 1e-7, "inverse Jacobian")
        eps = 2e-5
        for j in range(k):
            s0, s1 = s[:], s[:]
            s0[j] -= eps
            s1[j] += eps
            m0, f0 = gaussian(v, p, H, s0, False)
            m1, f1 = gaussian(v, p, H, s1, False)
            for a in range(k):
                close((m1[a]-m0[a])/(2*eps), C[a][j]/sqrt(H), 3e-7, "play derivative")
                for i in range(n):
                    close((f1[i][a]-f0[i][a])/(2*eps), deriv[i][a][j], 2e-5,
                          "flow derivative")
        # Stress the noncommuting trace bound with the actual design.
        a = [[1.]+x for x in v]
        w = [u*t for u, t in zip(p, l)]
        U = inv(second(w, a))
        B2 = second([u*t for u, t in zip(w, l)], a)
        X = mm(U, U)
        Z = mm(mm(U, B2), U)
        tr = lambda A: sum(A[i][i] for i in range(len(A)))
        lhs = 0.
        for j in range(k):
            Bj = second([wi*vi[j]/sqrt(H) for wi, vi in zip(w, v)], a)
            lhs += tr(mm(mm(X, Bj), mm(Z, Bj)))
        rhs = (tr(mm(mm(X, X), B2))+tr(mm(mm(Z, Z), B2)))/2
        check(-1e-6 <= lhs <= rhs*(1+1e-7), "noncommuting trace")
        close(dot(p, l), q, 1e-10, "Gaussian normalization")


def quadrature_tests():
    # A skewed three-label prior with an anchor and oblique slopes.
    p = [.05, .45, .50]
    values = [-2., -.5, 1.]
    c = dot(p, values)
    std = sqrt(dot(p, [(x-c)**2 for x in values]))
    v = [[(x-c)/std] for x in values]
    H = max(map(norm2, v))
    N = 2400
    mass = lhs = rhs = stein = raw = wrong = centered = 0.
    for j in range(N):
        s = -10+(20/N)*(j+.5)
        dw = exp(-s*s/2)/sqrt(2*pi)*20/N
        m, flow, jac, W, Q, l = gaussian(v, p, H, [s])
        mass += dw*Q
        for i in range(3):
            y, x = m[0], v[i][0]
            b = [-.8, .17, .44][i]
            gap = b*(y-x)
            a = p[i]*dw
            lhs += a*Q*gap
            rhs += a*W[i]*(b*y+.23*i)
            centered += a*W[i]
            div = jac[i][0][0]-s*flow[i][0]
            raw += a*div**2
            stein += a*(flow[i][0]**2+jac[i][0][0]**2)
            wrong += a*(Q-l[i]-div)*(b*y+.23*i)
    close(mass, 1., 1e-10, "Gaussian quadrature")
    close(lhs, rhs, 1e-9, "affine integration identity")
    close(raw, stein, 1e-9, "Gaussian divergence identity")
    close(centered, 0., 1e-10, "integrated score")
    check(abs(lhs-wrong) > .01, "reject reversed divergence")


def schedule_tests(rng, trials):
    # Evaluate in log coordinates.
    for _ in range(20*trials):
        L = exp(rng.uniform(9.0, 12.0))
        lk = L-log(2)
        ell = log(2+L)
        logm = lk-log(64*L)  # continuous relaxation of m0
        loga = -log(8)-logm/2
        logr = (loga-lk)/3
        T0 = 2*lk-4*logr
        x = rng.choice([0., .66*ell, rng.uniform(0, 2*L), rng.uniform(0, 1e4)])
        phases = 1+int(min(x, ell)/4)
        tau = logr-log(phases)/3
        last = tau-(phases-1)*log(2)
        D = log(4096)+loga-last
        Db = log(4096)-last
        J = max(1, math.ceil(L/D))
        lam = D+Db/J
        N = 1+int(x/(8*lam))
        M = T0+x-log(N)
        height = lk-tau-M/2
        close(M+2*height+2*tau-2*lk, 0., 1e-9, "direction budget")
        close(M+2*height+loga+log(128)-log(phases)-tau-3*lk,
              log(128), 1e-9, "graph budget")
        check((N-1)*D+((N-1)//J)*Db <= x/8+1e-8, "stage radii")
        check(height-last+x/8 < 1., "amplitudes before fixed scaling")
        check(tau + log(16) <= loga, "first width fits coordinate")
        check(M+2*(height-last) <= 4*lk+1e-7, "uniform transfer factor")
        # The log of the body radius may be large. The horizon scales
        # quadratically in the radius and the height scales inversely.
        logH = rng.uniform(0., 1000.)
        full = M + 2*logH
        physical = lk-tau-full/2
        close(physical+logH-height, 0., 1e-9, "body rescaling")
        check(physical+full/2 >= 1.25*lk, "uniform crossing scale")
        # Concentrate the cost in a single phase.
        costs = [exp(rng.uniform(-25, 4)) for _ in range(phases)]
        costs[rng.randrange(phases)] *= 1e8
        s = sum(sum(costs[j]*2.**(j-i) for j in range(i+1)) for i in range(phases))
        check(s <= 2*sum(costs)+1e-6, "phase discount")
    for L in (20., 200., 2000., 20000.):
        # At b=tau=1/sqrt(k), Q=128 sqrt(L/k), M=k^4.
        load = log(128) + .5*log(L)
        check(load > log(128), "excess at one width")
    # Adversarially concentrated map information. A raw query length can
    # be much larger than the residual uncertainty.
    for _ in range(4*trials):
        k = 5
        u = unit(rng, k)
        mat = [[rng.gauss(0, 1) for _ in range(k)] for _ in range(k)]
        A = mm(mat, transpose(mat))
        for i in range(k):
            A[i][i] += 1
        v = mv(inv(A), u)
        x = dot(v, u)
        rho = rng.random()
        B = [[rho*a+(1-rho)*b for a, b in zip(ai, bi)] for ai, bi in zip(A, eye(k))]
        xr = dot(u, mv(inv(B), u))
        check(rho*xr <= min(x, rho*norm2(u))+1e-10 and
              rho*xr <= sqrt(rho*x*norm2(u))+1e-10, "weighted inverse")
        close(dot(v, mv(A, v))/x**2, 1/x, 1e-9, "row direction")
    check(1.0 > 100*sqrt(1/1e6), "reject raw length charge")


def scalar_and_adaptive_tests(rng, trials):
    def density(x, z):
        return 1/sqrt((1+x)**2-4*x*z)
    for x in (0., .001, .1, .25, .499999, .5):
        n = 4000
        mass = score = 0.
        kl = 0.
        y = .19
        for i in range(n):
            z = (i+.5)/n
            a = density(x, z)
            b = density(y, z)
            mass += a/n
            score += a**3*(2*z-1-x)/n
            kl += a*log(a/b)/n
        close(mass, 1., 1e-6, "scalar density")
        close(score, 0., 1e-6, "scalar score")
        check((x-y)**2/18-1e-6 < kl <= 54*(x-y)**2+1e-6, "channel KL")
    # Exact enumeration of a binary history tree, each node uses a single
    # randomized response. Convex fields vary with both time and label.
    p0 = [.002, .018, .20, .31, .47]
    def entropy(p):
        return -sum(x*log(x) for x in p if x > 0)
    def walk(p, t):
        if t == 7:
            return 0., 0., entropy(p)
        loc = [-1., -.7, .3, .8, 1.]
        action = max(-1., min(1., 2*dot(p, loc)-.3+(-1)**t*.25))
        f = [.1+.16*(action-a)**2+.02*((i+3*t) % 6)
             for i, a in enumerate(loc)]
        mu = dot(p, f)
        V = dot(p, [(z-mu)**2 for z in f])
        y, z = [[pi*li/q for pi, li in zip(p, r)]
                for q, r in [(mu, f), (1-mu, [1-b for b in f])]]
        info = entropy(p)-mu*entropy(y)-(1-mu)*entropy(z)
        check(info >= 2*V-1e-12, "conditional information")
        a, b = walk(y, t+1), walk(z, t+1)
        return tuple(c+mu*d+(1-mu)*e for c, d, e in zip((info, V, 0), a, b))
    info, variance, terminal = walk(p0, 0)
    close(info+terminal, entropy(p0), 1e-11, "adaptive entropy telescope")
    check(info >= 2*variance-1e-12, "adaptive variance sum")
    for _ in range(trials):
        d = rng.randint(4, 5000)
        a = 1+sqrt(1+d/2)
        x = d/2
        # beta(x+1,a-1)/beta(x,a+1)
        ratio = exp(math.lgamma(x+1)+math.lgamma(a-1)-math.lgamma(x+a)
                    -math.lgamma(x)-math.lgamma(a+1)+math.lgamma(x+a+1))
        close(4*a*a*ratio, d*(d+2*a)*a/(a-1), 1e-9, "radial score")
        def D(z):
            return .5*sqrt(d*(d+2*z)*z/(z-1))
        check(D(a) <= min(D(1+.9*(a-1)), D(1+1.1*(a-1))), "shape minimum")
        T = rng.choice([1, d, d**2, d**3, d**5])
        delta = min(1., sqrt(D(a)/sqrt(T)))
        close(T*delta+D(a)*sqrt(T)*(1-delta)/delta,
              T if T <= D(a)**2 else 2*sqrt(D(a))*T**.75-D(a)*sqrt(T),
              1e-11, "centered short bound")



def coarse_tree(seed_rng, trials):
    # Exhaustive finite posterior tree. The cell is hidden from the policy.
    X = [-.97, -.81, -.08, .076, .71, .87]
    h = .18
    cells = [[0, 1], [2, 3], [4, 5]]
    def state(p):
        weights = [sum(p[i] for i in cell) for cell in cells]
        m = [sum(p[i]*X[i] for i in c)/w for c, w in zip(cells, weights)]
        var = sum(p[i]*(X[i]-a)**2 for c, a in zip(cells, m) for i in c)
        entropy = -sum(w*log(w) for w in weights)
        return weights, m, var, entropy
    def run(p, t):
        w, m, old, en = state(p)
        if t == 6:
            return old, en, 0., 0.
        act = max(-.99, min(.99, dot(p, X)+.28*(-1)**t))
        f = [.08+.08*((i+2*t) % 4)+.15*(act-X[i])**2 for i in range(6)]
        mu = dot(p, f)
        fbar = [sum(p[i]*f[i] for i in c)/s for s, c in zip(w, cells)]
        cov = [sum(p[i]*(X[i]-x)*f[i] for i in c)/s for s, c, x in zip(w, cells, m)]
        V = dot(w, [(a-mu)**2 for a in fbar])
        W = dot(w, [a*a for a in cov])
        y = [pi*fi/mu for pi, fi in zip(p, f)]
        z = [pi*(1-fi)/(1-mu) for pi, fi in zip(p, f)]
        _, yp, yes, ey = state(y)
        _, zn, no, ez = state(z)
        for i in range(len(w)):
            close(yp[i]-m[i], cov[i]/fbar[i], 1e-11, "coarse posterior one")
            close(zn[i]-m[i], -cov[i]/(1-fbar[i]), 1e-11, "coarse posterior zero")
        loss = old-mu*yes-(1-mu)*no
        close(loss, dot(w, [a*a/(s*(1-s)) for a, s in zip(cov, fbar)]),
              1e-10, "within-cell variance")
        check(loss >= 4*W-1e-12 and en-mu*ey-(1-mu)*ez >= 2*V-1e-12,
              "mixed budget per step")
        left, right = run(y, t+1), run(z, t+1)
        return tuple(mu*a+(1-mu)*b+c for a, b, c in zip(left, right, [0, 0, W, V]))
    for j in range(trials):
        p = [exp(seed_rng.uniform(-10, 0)) for _ in X]
        p = [v/sum(p) for v in p]
        _, _, var, en = state(p)
        endvar, enden, W, V = run(p, 0)
        check(4*W+endvar <= var+1e-10 and 2*V+enden <= en+1e-10 and var <= h*h,
              "mixed budget tree")
    # Failure of replacing E[f(X)|I] by f_I(E[X|I]) in one cell.
    # Two affine losses, with opposite slopes and opposite optimal points.
    a = .08
    check(abs((.5-.25*a)-.5) > .015, "reject comparator substitution")
    # Integrate the actual conditional covariance for quadratic
    # fields in one dimension. The score is evaluated at a random play.
    prob = [.3, .7]
    xs = [.10, .25]
    m = dot(prob, xs)
    eps, R, y = .21, .88, .06
    loc = [-.18, .42]
    lhs = sum(p*(x-m)*(1-eps)*.3*((1-eps)*y-a)
              for a, x, p in zip(loc, xs, prob))
    rhs = 0.
    n = 8192
    for j in range(n):
        u = 2*(j+.5)/n-1
        z = (1-eps)*y+eps*R*u
        cov = sum(p*(x-m)*(.15+.15*(z-a)**2) for x, p, a in zip(xs, prob, loc))
        rhs += (2/n)*(15/16)*(1-u*u)*4*(1-eps)*u*cov/(eps*R)
    close(lhs, rhs, 1e-9, "residual gradient")



def main():
    rng = random.Random(48654)
    clip_tests(rng, 80)
    channel_tests(rng, 210)
    quadrature_tests()
    schedule_tests(rng, 130)
    scalar_and_adaptive_tests(rng, 300)
    coarse_tree(rng, 70)
    print("Width schedule, scalar and Gaussian integration checks passed.")
    print("Entropy and within-cell posterior checks passed.")


if __name__ == "__main__":
    main()

