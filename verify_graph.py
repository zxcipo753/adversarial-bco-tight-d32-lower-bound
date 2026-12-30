"""Finite checks for graph geometry, likelihoods and posterior inequalities."""

from fractions import Fraction
import collections
import math
import random
from itertools import product


def require(ok, msg):
    if not ok:
        raise ArithmeticError(msg)


def close(a, b, tol=3.e-8):
    require(abs(a - b) <= tol * (1. + abs(a) + abs(b)), (a, b, tol))


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def norm(x):
    return math.sqrt(dot(x, x))


def add(x, y, t=1.):
    return [a+t*b for a, b in zip(x, y)]


def scale(x, s):
    return [s*a for a in x]


def unit(x):
    return scale(x, 1./norm(x))


def gauss(rng, n):
    return [rng.gauss(0., 1.) for _ in range(n)]


def rm(x, rows):
    for v in rows:
        x = add(x, v, -dot(x, v))
    return x


def frame(rng, n, m):
    rows = []
    for _ in range(m):
        rows.append(unit(rm(rm(gauss(rng, n), rows), rows)))
    return rows


def eye(n):
    return [[float(i == j) for j in range(n)] for i in range(n)]


def mat(M, x):
    return [dot(a, x) for a in M]


def rank(M, x, s=1.):
    return [add(a, x, s*b) for a, b in zip(M, x)]


def invlog(M):
    n = len(M)
    W = [a[:] + b for a, b in zip(M, eye(n))]
    ld = 0.
    for j, row in enumerate(W):
        v = row[j]
        require(v > 0., "nonpositive SPD pivot")
        ld += math.log(v)
        W[j] = scale(row, 1./v)
        for i in range(n):
            if i != j:
                W[i] = add(W[i], W[j], -W[i][j])
    return [a[n:] for a in W], ld


def compress(B, cols):
    out = [mat(B, u) for u in cols]
    return [[dot(u, v) for u in cols] for v in out]


def quad(B, v):
    return dot(v, mat(B, v))


def support(y, x, b):
    r, n = norm(y), norm(x)
    if n <= b or r == 0. or dot(x, y) <= b*r:
        return r
    v = dot(x, y)/n
    return v*b/n+math.sqrt(max(0., (r*r-v*v)*(1.-(b/n)**2)))


def graph(A, z, w):
    return add(w, mat(A, z), -1.)


def paired(A, z, w, old):
    p = rm(z, old)
    return p+graph(A, add(z, p, -1.), w)


def channel_density(b, x):
    return 1./math.sqrt((1.+b)**2-4.*b*x)


def channel_score(b, x):
    return (2.*x-1.-b)/((1.+b)**2-4.*b*x)


def field(A, old, g, a, q, delta, y, cut=None):
    k = len(g)
    z, w = y[:k], y[k:]
    e, j = graph(A, z, w), paired(A, z, w, old)
    affine = delta*(.25-dot(z, g)/a)
    if cut is None:
        return max(0., min(1024.*delta, affine), norm(e)-delta,
                   4.*(norm(j)-q), 16.*(norm(y)-2.))
    b, rho = cut
    de = graph(A, b[:k], b[k:])
    dj = paired(A, b[:k], b[k:], old)
    shift = max(0., -a/8.-dot(g, rho[:k]))
    return max(0., affine-delta*shift/a, support(e, de, delta/2.)-delta,
               4.*(support(j, dj, q/2.)-q), 16.*(norm(y)-2.))


def geometry(rng, count):
    k = rng.randrange(5, 12)
    hlist = frame(rng, k, k//2)
    i = rng.randrange(len(hlist))
    g = scale(hlist[i], rng.uniform(.5, 2.))
    old = hlist[:i]
    A = [gauss(rng, k) for _ in range(k)]
    A = [scale(r, .94/norm(sum(A, []))) for r in A]
    a = .04
    # Deliberately include small q/a and large next displacements so the
    # cuts bind often at the test dimensions. The proof uses q/a = 128.
    q = rng.choice([128.*a, a*rng.uniform(.65, 3.2)])
    delta = rng.uniform(.002, .062)*a
    x = [a*sum(row) for row in zip(*hlist)]
    target = x+mat(A, x)
    rho = scale(unit(gauss(rng, 2*k)), a*10.**rng.uniform(-2., .8))
    b = add(target, rho)
    zeta = scale(unit(gauss(rng, 2*k)), delta*rng.random()/100.)
    def cost(y, real=True):
        return field(A, old, g, a, q, delta, y, (b, rho) if real else None)
    close(cost(add(b, zeta)), 0., 1.e-10)
    if dot(g, rho[:k]) < -a/8.:
        count["affine_repairs"] += 1
    z = scale(unit(gauss(rng, k)), a*10.**rng.uniform(-2., 2.5))
    w = add(mat(A, z), unit(gauss(rng, k)), norm(z)*rng.random()**3)
    y = z+w if rng.random() < .8 else b
    t = rng.random()
    v = scale(unit(gauss(rng, 2*k)), 10.**rng.uniform(-2., 1.))
    mix = add(scale(y, t), v, 1.-t)
    real, raw = cost(y), cost(y, False)
    require(0. <= real <= raw+1.e-9, "support ordering on a good draw")
    require(cost(mix) <= t*real+(1.-t)*cost(v)+1.e-8, "convexity")
    require(abs(real-cost(v)) <= 16.*norm(add(y, v, -1.))+1.e-8, "Lipschitz")
    if real+1.e-7 < raw:
        count["binding_cuts"] += 1
    if norm(y) >= 4.:
        close(real, raw)
    if old:
        # Refine a null gate |(Pz,w)| to the centered gate using the old output.
        z0 = scale(old[0], 5.*q/norm(mat(A, old[0])))
        w0 = mat(A, z0)
        require(norm(rm(z0, old)+w0) > 4.*q, "uncentered test should fail")
        require(norm(paired(A, z0, w0, old)) < 1.e-9, "old column not removed")
        count["uncentered_gates_rejected"] += 1
    count["geometry_trials"] += 1


def history(rng, count):
    # The adaptive action is held fixed in each likelihood derivative.
    k = 5
    A = [scale(gauss(rng, k), .085) for _ in range(k)]
    old, h = frame(rng, k, 2)
    g = scale(h, rng.uniform(.6, 1.9))
    a, q, delta, s = .02, .16, .001, .007
    v, u = unit(rm(gauss(rng, k), [old])), unit(gauss(rng, k))
    dh = unit(rm(gauss(rng, k), [old]))
    eps = 1.e-6
    shifted = [[[x+sgn*eps*b*y for x, y in zip(row, v)]
                for row, b in zip(A, u)] for sgn in (-1, 1)]
    tape = [rng.random() for _ in range(12)]
    score_a = score_g = diff_a = diff_g = 0.
    val = .5
    for t, coin in enumerate(tape):
        scale_z = [.0004, .05, .4][t % 3]*(.6+val*.5)
        z = scale(unit(gauss(rng, k)), scale_z)
        w = scale(unit(gauss(rng, k)), scale_z*.6)
        y = z+w
        require(norm(y) < 1., "inadmissible query")
        def par(matrix, direction):
            return s*field(matrix, [old], direction, a, q, delta, y)
        b = par(A, g)
        val = coin+b*coin*(1.-coin)
        require(0. <= b <= .5 and 0. <= val <= 1., "channel support")
        psi = channel_score(b, val)
        def logp(matrix, direction):
            return math.log(channel_density(par(matrix, direction), val))
        diff_g += (logp(A, add(g, dh, eps))-logp(A, add(g, dh, -eps)))/(2.*eps)
        diff_a += (logp(shifted[1], g)-logp(shifted[0], g))/(2.*eps)
        e, j = graph(A, z, w), paired(A, z, w, [old])
        aff = delta*(.25-dot(g, z)/a)
        if abs(b/s-aff) < 1.e-10:
            require(norm(e) <= 1025.*delta and norm(j) <= 2.*q, "test visible")
            score_g -= psi*s*delta*dot(z, dh)/a
            count["hidden_score_terms"] += 1
        if abs(b/s-(norm(e)-delta)) < 1.e-10:
            require(norm(j) <= 2.*q, "graph visible")
            score_a -= psi*s*dot(unit(e), u)*dot(z, v)
            count["graph_score_terms"] += 1
        if norm(j) > 2.*q:
            close(par(shifted[0], add(g, dh, eps)), par(shifted[1], g))
            count["masked_reads"] += 1
        count["single_reads"] += 1
    close(diff_g, score_g, 2.e-7)
    close(diff_a, score_a, 2.e-7)
    count["histories"] += 1


def combine(A, B, f=1., g=1.):
    return [add(scale(x, f), y, g) for x, y in zip(A, B)]


def matrices(rng, count):
    p = rng.randrange(3, 9)
    I = eye(p)
    axes = frame(rng, p, p)
    B, H = I, I
    for _ in range(p):
        B = rank(B, unit(gauss(rng, p)), 10.**rng.uniform(-1., 2.))
        H = rank(H, unit(gauss(rng, p)), 10.**rng.uniform(-1., 2.))
    # Posterior H need not be >= I.
    H = combine(H, I, rng.uniform(.05, .5), .035)
    J = combine(B, H)
    x = unit(gauss(rng, p))
    iB, b = invlog(B)
    iJ, j = invlog(J)
    hi, _ = invlog(H)
    require(1.-sum(hi[l][l] for l in range(p))/p <=
            2.*(j/p-math.log(2.))+1.e-8, "joint posterior entropy")
    # The query direction can itself depend on the two information matrices.
    for v in (x, unit(mat(iJ, x)), unit(mat(hi, x))):
        projected = p-1-sum(hi[l][l] for l in range(p))+quad(hi, v)
        require(projected <= 2.*(j-(p-1)*math.log(2.))+1.e-7,
                "projected posterior trace")
    prob = rng.uniform(.1, .9)
    incb, inch = 10.**rng.uniform(-3., 3.), 10.**rng.uniform(-3., 3.)
    meanb = meanj = 0.
    # Positive definite split with exact prescribed rank-one mean increments.
    for pr, factor in [(prob, .4), (1.-prob, (1.-.4*prob)/(1.-prob))]:
        V = rank(combine(B, I, factor, 1.-factor), x, factor*incb)
        W = rank(combine(H, I, factor, 0.), x, factor*inch)
        vb = invlog(V)[1]
        meanb += pr*vb
        meanj += pr*invlog(combine(V, W))[1]
        keep = axes[1:]
        # A reveal can choose the deleted direction dependently on the child.
        if factor > 1.:
            keep = axes[:-1]
        require(invlog(compress(V, keep))[1] <= vb+1.e-7, "column reveal")
    require(meanb <= b+incb*quad(iB, x)+1.e-7, "persistent drift")
    require(meanj <= j+(incb+inch)*quad(iJ, x)+1.e-7, "joint drift")
    require(quad(iJ, x) <= quad(iB, x)+1.e-8, "wrong inverse order")
    if invlog(combine(B, H, .5, .5))[1] > b+1.e-4:
        count["invalid_H_carry_resets"] += 1
    count["posterior_splits"] += 1


def quadrature_rule(n):
    # Gauss-Legendre rule on [-1,1].
    rule = []
    for j in range(n):
        x = math.cos(math.pi*(j+.75)/(n+.5))
        for _ in range(18):
            p, q = 1., x
            for i in range(2, n+1):
                p, q = q, ((2*i-1)*x*q-(i-1)*p)/i
            d = n*(x*q-p)/(x*x-1.)
            x -= q/d
            if abs(q/d) < 1.e-15:
                break
        rule.append((x, 2./((1.-x*x)*d*d)))
    return rule


RULE = quadrature_rule(22)


def integration_points(bounds):
    b = sorted(set(bounds))
    for l, r in zip(b[:-1], b[1:]):
        for x, w in RULE:
            yield (l+r+(r-l)*x)/2., w*(r-l)/2.


def joint_slice(rng, c):
    # One hidden N(0,1) coordinate h, and a 4D standard Gaussian column.
    # Condition on a short string of readings at the SAME legal action.
    # Integrate the radius of that column, splitting at every moving kink.
    d = 4
    eta = rng.uniform(.45, .95)
    delta = rng.uniform(.17, .6)
    amp = .029
    tape = [rng.random() for _ in range(rng.randrange(2, 9))]
    z = [0.]*10
    for r, wr in integration_points([0., delta, 1., 3., 6., 10.]):
        base = max(0., r-delta)
        split = (.25-base/delta)/eta
        rw = wr*math.exp(-r*r/2.)*r**(d-1)
        for h, wh in integration_points([-10., -5., 0., 5., 10., max(-10., min(10., split))]):
            test = delta*(.25-eta*h)
            b = amp*max(base, test)
            w = rw*wh*math.exp(-h*h/2.)
            l = 0.
            for val in tape:
                w *= channel_density(b, val)
                l += amp*channel_score(b, val)
            sh = -h-(eta*delta*l if test > base else 0.)
            sa = -r+(l if base > test and r > delta else 0.)
            for j, obs in enumerate([1., sh, sh*h, sa*r, h, h*h, sh*sh,
                                     sa*sa, 1./(r*r), sa/r]):
                z[j] += w*obs
    _, mean_s, cross, col, mu, h2, info, fisher, neg2, div = [x/z[0] for x in z]
    close(mean_s, 0., 4.e-7)
    close(cross, -1., 4.e-7)
    close(col, -d, 4.e-7)
    close(div, -(d-2)*neg2, 4.e-7)
    require(h2-mu*mu >= 1./info-1.e-6, "conditional van Trees")
    require((d-2)**2*neg2 <= fisher+1.e-6, "inverse-square inequality")
    c["integrated_posteriors"] += 1
    c["integrated_readings"] += len(tape)


def stopped_tree():
    """Exact toy tree. The binary channel shares the centering identity."""
    half = Fraction(1, 2)
    M = 10
    for b in [Fraction(1, 3), Fraction(1, 9)]:
        for lam in (Fraction(1, 8), Fraction(2, 3), Fraction(1)):
            level = lam*b*M

            def visit(r, total, excess, cost, prior):
                if total >= level or r == M:
                    require(total <= level+half, "overshoot")
                    return [prior, prior*total, prior*cost, prior*r,
                            prior*(total < level)]
                # Nonnegative cost chosen predictably from previous responses.
                value = Fraction((r+2*excess+1) % 6, 4)
                p = half+b*value/6
                left = visit(r+1, total+half, excess+1, cost+value, prior*p)
                right = visit(r+1, total-half, excess, cost+value, prior*(1-p))
                return [a+c for a, c in zip(left, right)]

            mass, total, cost, reads, miss = visit(0, 0, 0, 0, Fraction(1))
            require(mass == 1 and total == b*cost/6, "predictable stopping")
            require(cost/M <= 6*lam+3/(b*M), "stopped cost")
            require(miss <= reads/M, "read fraction")


def short_prefix():
    """Check the prefix budget and the two uniform thresholds of Section 5.6."""
    for k in (2**12, 2**17, 2**24):
        for d in (2*k, 2*k+1):
            for H in (1, 3, d**3):
                for T in (1, k, k+1, 2*k, H**2*k**2, H**2*d**3):
                    t = Fraction(T, H**2)
                    tau4 = min(Fraction(1, 256**4), k*k/t)
                    for lam in (Fraction(1, d), Fraction(1, 7), Fraction(1)):
                        r = min(T, math.ceil(lam*T)+k)
                        require(lam*T <= r <= T, "prefix length")
                        charge = Fraction(r, H**2*k**3)*(1+k*tau4)
                        require(charge <= 12*(lam+Fraction(1, k)), "prefix cost")
                        q = lam/8 if r == T else Fraction(1, 8)
                        require(r == T or r >= k, "short prefix concentration")
                        require(r*q*(1-q)/32 >= lam*T/320,
                                "intersection of the two good sets")


def interval_tests():
    """Rational checks for the nested signs and for interval sublevel sets."""
    def field(sign, u):
        return max(0, Fraction(1, 4)-sign*u, 2*(abs(u)-1))

    for signs in product((-1, 1), repeat=9):
        centers = [Fraction(0)]
        for j, sign in enumerate(signs):
            centers.append(centers[-1]+Fraction(sign, 2*4**j))
        for j, sign in enumerate(signs):
            u = (centers[-1]-centers[j])*4**j
            require(Fraction(1, 3) <= sign*u <= Fraction(2, 3), "nested center")
            require(field(sign, u) == 0, "shared minimum")
    for u in [Fraction(i, 4) for i in range(-16, 17)]:
        gap = abs(field(1, u)-field(-1, u))
        require(gap <= Fraction(9, 2), "interval gap")
        if abs(u) >= Fraction(9, 4):
            require(gap == 0, "outer interval wall")
    for H in (1, 3, 2**20):
        for j in (0, 1, 2, 8, 30):
            for step in (-1, 0, 1):
                T = max(1, H**2*256**j+step)
                t = Fraction(T, H**2)
                N = 1
                while 256**N <= t:
                    N += 1
                n = T//N
                g2 = min(1, N/t)
                require(2*N*n >= T and n*g2 <= H**2, "interval energy")
                require(g2*16**(N-1) <= 1, "interval slope")
    # Entry and exit orders include empty and repeated intervals.
    intervals = [(1, 3), (0, 4), (0, 1), (2, 2), (1, 3), (3, 4), None]
    for signs in product((-1, 1), repeat=len(intervals)):
        for x in range(5):
            terms = [(s, i) for s, i in zip(signs, intervals) if i]
            entered = sum(s for s, i in terms if i[0] <= x)
            exited = sum(s for s, i in terms if i[1] < x)
            active = sum(s for s, i in terms if i[0] <= x <= i[1])
            require(entered-exited == active, "interval scan")


def inverse_coupling(rng):
    def inv(t, z):
        return 2*z/(1+t+math.sqrt((1+t)**2-4*t*z))

    for _ in range(2000):
        t, eps = rng.random()/4, rng.random()/4
        z = rng.choice((0., 1., rng.random(), 1.-rng.random()**20))
        u, v = inv(t, z), inv(t+eps, z)
        close(u+t*u*(1-u), z, 1.e-14)
        close(v+(t+eps)*v*(1-v), z, 1.e-14)
        require(-2.e-15 <= u-v <= eps/2+2.e-15, "inverse stability")


def main():
    rng = random.Random(83927)
    counts = collections.Counter()
    for test, trials in [(geometry, 1500), (history, 250),
                         (matrices, 150), (joint_slice, 6)]:
        for _ in range(trials):
            test(rng, counts)
    require(counts["affine_repairs"] and counts["binding_cuts"], "inactive cases only")
    stopped_tree()
    short_prefix()
    interval_tests()
    inverse_coupling(rng)
    print("Graph geometry, likelihood and posterior checks passed.")
    print("Predictable stopping and inverse-channel checks passed.")


if __name__ == "__main__":
    main()

