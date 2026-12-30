"""Deterministic component tests for one-point bandit convex optimization."""

import argparse
import math
import random
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product

import numpy as np

if not __debug__:
    raise RuntimeError("Run without optimization so that assertions are enabled.")


def dot(left, right):
    return math.fsum(first * second for first, second in zip(left, right))


def norm(vector):
    return math.sqrt(dot(vector, vector))


def scaled(vector, factor):
    return [factor * entry for entry in vector]


def add(left, right, factor=1.0):
    return [first + factor * second for first, second in zip(left, right)]


def unit(vector):
    return scaled(vector, 1.0 / norm(vector))


@dataclass
class UnitBall:
    dim: int

    def contains(self, point):
        return len(point) == self.dim and norm(point) <= 1.0 + 2e-12

    def sample(self, rng):
        direction = unit([rng.gauss(0, 1) for _ in range(self.dim)])
        return scaled(direction, rng.random())


def signed_frame(rows):
    """Implicit Householder bases: only earlier reflectors act on a fresh sign row."""
    normals, frame = [], []
    for index, signs in enumerate(rows):
        assert len(signs) == len(rows[0]) - index and set(signs) <= {-1, 1}
        local = [0.0] * index + scaled(signs, 1.0 / math.sqrt(len(signs)))
        axis = local
        for normal in reversed(normals):
            axis = add(axis, normal, -2.0 * dot(axis, normal))
        assert abs(norm(axis) - 1.0) < 2e-12
        assert all(abs(dot(axis, earlier)) < 2e-12 for earlier in frame)
        frame.append(axis)
        normal = local.copy()
        normal[index] -= 1.0
        normals.append(unit(normal))
    return frame


def support(vector, residual, alpha):
    radius = norm(vector)
    if dot(vector, residual) <= 2.0 * alpha * radius:
        return radius
    direction = unit(residual)
    height = min(1.0, 2.0 * alpha / norm(residual))
    parallel = dot(vector, direction)
    transverse = norm(add(vector, direction, -parallel))
    return height * parallel + math.sqrt(1.0 - height**2) * transverse


def channel(uniform, param):
    return uniform + uniform * (1 - uniform) * param


@dataclass
class Block:
    earlier: list
    axis: list
    residual: list
    alpha: float

    def project(self, point):
        result = point
        for direction in self.earlier:
            result = add(result, direction, -dot(point, direction))
        return result

    def values(self, point):
        projected = self.project(point)
        affine = 1.0 - dot(point, self.axis) / self.alpha
        capped = support(projected, self.residual, self.alpha)
        actual = max(0.0, affine, 2.0 * capped / self.alpha - 4.0)
        null = max(0.0, affine, 2.0 * norm(projected) / self.alpha - 4.0)
        return actual, null

    def loss(self, point, uniform, gamma):
        return channel(uniform, gamma * self.values(point)[0])


def instance(body, weights, rows):
    assert len(weights) == len(rows) <= body.dim // 2 and min(weights) > 0
    squared = math.fsum(weight**2 for weight in weights)
    assert squared <= 1.0 + 2e-12
    frame = signed_frame(rows)
    star = [dot(weights, column) for column in zip(*frame)]
    assert body.contains(star) and abs(dot(star, star) - squared) < 2e-12
    blocks = []
    for index, alpha in enumerate(weights):
        tail = [dot(weights[index:], column) for column in zip(*frame[index:])]
        block = Block(frame[:index], frame[index], tail, alpha)
        assert abs(dot(star, block.axis) - alpha) < 2e-12
        assert norm(add(block.project(star), tail, -1)) < 2e-12
        assert abs(support(tail, tail, alpha) - min(norm(tail), 2 * alpha)) < 2e-12
        assert block.values(star)[0] < 2e-11, index
        blocks.append(block)
    return star, blocks


def sample_rows(rng, dim, count):
    return [rng.choices((-1, 1), k=dim - index) for index in range(count)]


def probes(body, block, star, rng):
    alpha = block.alpha
    center = unit(block.residual)
    yield [0.0] * body.dim
    yield star
    yield center
    yield scaled(center, -1)
    if block.earlier:
        yield block.earlier[0]
    tangent = block.project(body.sample(rng))
    tangent = unit(add(tangent, center, -dot(tangent, center)))
    cutoff = 2 * alpha / norm(block.residual)
    for offset in (-1e-8, 0.0, 1e-8):
        radius = (5.0 + offset) * alpha
        if radius <= 1:
            yield scaled(block.axis, -radius)
    if cutoff < 1:
        for fraction in (-1e-8, 0.0, 1e-8, 0.1, 0.5, 0.9, 1 - 1e-10):
            height = cutoff + fraction * (1 - cutoff)
            yield add(scaled(center, height), tangent, math.sqrt(1.0 - height**2))
    for _ in range(80):
        yield body.sample(rng)


def flipped_axes(rows, index):
    for coordinate in range(len(rows[index])):
        changed = rows[index].copy()
        changed[coordinate] *= -1
        yield signed_frame(rows[:index] + [changed])[-1]


def check_geometry(body, star, blocks, rows, rng):
    """Stress the support switch, zero projection, affine ties and worst allowed scale."""
    gamma = min(block.alpha for block in blocks) / 4
    comparisons = caps = masks = flips = 0
    for index, block in enumerate(blocks):
        alpha = block.alpha
        alternatives = list(flipped_axes(rows, index))
        for point in probes(body, block, star, rng):
            other = body.sample(rng)
            weight = rng.random()
            mixed = add(scaled(point, weight), other, 1 - weight)
            assert all(body.contains(query) for query in (point, other, mixed))
            distance = norm(add(point, other, -1))
            actual, null = block.values(point)
            assert 0 <= actual <= null + 1e-10 and null <= 2 / alpha + 1e-10
            for left, right, middle in zip((actual, null), block.values(other), block.values(mixed)):
                assert middle <= weight * left + (1 - weight) * right + 1e-10
                assert abs(left - right) <= 2 * distance / alpha + 1e-10
            projected = block.project(point)
            radius = norm(projected)
            if dot(projected, block.residual) <= 2 * alpha * radius:
                assert abs(null - actual) < 1e-10
            if null - actual > 1e-9:
                caps += 1
                future = add(block.residual, block.axis, -alpha)
                assert dot(projected, future) > alpha * radius
            if radius >= 5 * alpha:
                masks += 1
                assert abs(null - (2 * radius / alpha - 4)) < 1e-10
            energy = 0.0
            for axis in alternatives:
                changed = max(0, 1 - dot(axis, point) / alpha, 2 * radius / alpha - 4)
                gap = abs(null - changed)
                bound = abs(dot(add(axis, block.axis, -1), projected)) / alpha if radius <= 5 * alpha else 0
                assert gap <= bound + 1e-10
                energy += gap**2
                flips += 1
            assert energy <= 100 / len(alternatives) + 1e-10
            for uniform in (0.0, 0.5, 1.0, rng.random()):
                left, right, middle = [block.loss(query, uniform, gamma)
                                       for query in (point, other, mixed)]
                assert uniform <= min(left, right, middle) <= max(left, right, middle) <= 1
                assert middle <= weight * left + (1 - weight) * right + 2e-12
                assert abs(left - right) <= distance / 8 + 2e-12
                comparisons += 1
    assert caps and masks
    print(f"Geometry: {comparisons} realized Jensen tests; {caps} cap gaps; {masks} masked probes; {flips} flips")


def check_loss_scale(star, blocks, small_gamma):
    """Independent amplitude, sign and strictly active support controls."""
    origin = [0.0] * len(star)
    for block in blocks:
        opposite = scaled(block.axis, -block.alpha)
        for point, target in ((origin, 65/128), (star, 1/2), (opposite, 33/64)):
            assert abs(block.loss(point, .5, 1/32) - target) < 2e-14, 'loss calibration'

    block = blocks[0]
    tangent = unit(add(block.axis, star, -dot(star, block.axis)))
    point = add(scaled(star, .8), tangent, .6)
    assert abs(norm(point) - 1) < 2e-12 and dot(point, star) > 2 * block.alpha
    low, high_multiplier = 0.0, 2.0
    for _ in range(70):
        multiplier = (low + high_multiplier) / 2
        witness = unit(add(point, star, -multiplier))
        if dot(witness, star) > 2 * block.alpha:
            low = multiplier
        else:
            high_multiplier = multiplier
    dual = norm(add(point, star, -multiplier)) + 2 * block.alpha * multiplier
    assert abs(dot(witness, star) - 2 * block.alpha) < 2e-14
    assert abs(dual - dot(point, witness)) < 2e-14 and dual < .95
    normalized = 2 * dual / block.alpha - 4
    assert normalized > max(2, 1 - dot(point, block.axis) / block.alpha)
    for gamma in (1/32, small_gamma):
        signal = block.loss(point, .5, gamma) - .5
        assert abs(signal - gamma * normalized / 4) < 2e-14, f'active-cut signal at gamma={gamma}'


def check_static(rng):
    body = UnitBall(32)
    weights = [1/8, 1/8, 1/4, 1/8, 1/2, 1/4, 3/4, 1/8]
    rows = sample_rows(rng, body.dim, len(weights))
    star, blocks = instance(body, weights, rows)
    assert abs(norm(star) - 1) < 2e-12
    horizon = 101
    gamma = Fraction(min(weights)) / 10000
    uniforms = [rng.random() for _ in range(horizon)]
    length, extra = divmod(horizon, len(blocks))
    schedule = [block for index, block in enumerate(blocks) for _ in range(length + (index < extra))]
    assert len(schedule) == horizon
    baseline = sum(map(Fraction, uniforms))
    static = sum(Fraction(block.loss(star, noise, float(gamma)))
                 for block, noise in zip(schedule, uniforms))
    assert static == baseline
    assert any(block.values(star)[1] > 0 for block in blocks)
    origin = [0.0] * body.dim
    at_zero = sum(Fraction(block.loss(origin, noise, float(gamma)))
                  for block, noise in zip(schedule, uniforms))
    observed = at_zero - static
    target = gamma * sum(Fraction(noise) * (1 - Fraction(noise)) for noise in uniforms)
    assert target > Fraction(1, 10000) and observed > 0, 'missing realized signal'
    assert abs(observed - target) < Fraction(1, 10**13), 'wrong realized signal scale'
    check_loss_scale(star, blocks, float(gamma))
    print(f"Realized losses: T={horizon}, rounded baseline sum={float(static):.12g}, "
          f"origin regret={float(observed):.12g}, target={float(target):.12g}")
    check_geometry(body, star, blocks, rows, rng)


def channel_kl(source, target):
    """Directional KL by integration of the channel density in Lemma 6."""
    with localcontext() as context:
        context.prec = 75
        src, dst = Decimal(str(source)), Decimal(str(target))
        assert 0 <= src <= Decimal('0.5') and 0 <= dst <= Decimal('0.5')
        if src == dst:
            return 0.0
        upper, lower = 1 + dst, 1 - dst
        if src == 0:
            return float((upper**2 * upper.ln() - lower**2 * lower.ln()) / (4 * dst) - Decimal('0.5'))
        diff = (src - dst) * (1 - src * dst)
        denom = 1 + dst**2 - 2 * src * dst
        ratio = -4 * dst * diff / denom**2
        assert abs(ratio) < 1
        series = power = Decimal(1)
        index = 0
        while abs(power) > Decimal('1e-74'):
            power *= ratio
            index += 1
            series += power / (2 * index + 1)
        boundary = ((1 + src) * (upper / (1 + src)).ln()
                    - (1 - src) * (lower / (1 - src)).ln())
        return float((boundary + 2 * diff * series / denom) / (2 * src))


def check_channel():
    panels = 4096
    grid = [index / panels for index in range(panels + 1)]
    weights = [1] + [4 if index % 2 else 2 for index in range(1, panels)] + [1]

    def integral(values):
        return dot(weights, values) / (3 * panels)

    params = [index / 20 for index in range(11)] + [0.025]
    densities = {param: [1 / math.sqrt((1 + param)**2 - 4 * param * obs) for obs in grid]
                 for param in params}
    peak = 0.0
    for param, density in densities.items():
        assert abs(integral(density) - 1) < 1e-11
        assert abs(integral(obs * mass for obs, mass in zip(grid, density)) - (0.5 + param/6)) < 1e-11
        assert min(density) >= 2/3 - 1e-12 and max(density) <= 2 + 1e-12
        for target, alternative in densities.items():
            direct = integral(left * math.log(left / right) for left, right in zip(density, alternative))
            assert abs(direct - channel_kl(param, target)) < 1e-11
            if target != param:
                pearson = integral((left - right)**2 / right for left, right in zip(density, alternative))
                assert 0 < direct <= pearson <= 54 * (param - target)**2
                peak = max(peak, pearson / (param - target)**2)
    ratios = []
    for source, target in product(params + [1e-16, 1e-8, 0.4999999999999999], repeat=2):
        if source != target:
            gap = Decimal(str(source)) - Decimal(str(target))
            ratios.append(channel_kl(source, target) / float(gap**2))
    assert min(ratios) >= 1/18 and max(ratios) <= 54
    assert abs(channel_kl(1e-16, 0) / 1e-32 - 1/6) < 1e-14
    print(f"Channel: directional KL vs quadrature; KL/gap^2 in [{min(ratios):.8g}, {max(ratios):.8g}], "
          f"peak chi-square/gap^2={peak:.6f}")


def high(param):
    """Exact branch probability Pr[Z >= 1/2] from the inverse channel."""
    return 1 - 1 / (1 + param + math.sqrt(1 + param**2))


def check_masking():
    """Fixed-history kernels agree; their history-dependent mixtures need not agree."""
    alpha = 1 / 8
    gamma = alpha / 10000
    mean_params = []
    for sign in (-1, 1):
        _, blocks = instance(UnitBall(4), [alpha], [[sign, 1, 1, 1]])
        initial, nearer, farther = [blocks[0].values([radius * alpha, 0, 0, 0])[1]
                                   for radius in (1, 5, 6)]
        assert initial == 1 - sign / 2
        assert (nearer, farther) == (6, 8)
        probability = high(gamma * initial)
        mean_params.append(gamma * (probability * nearer + (1 - probability) * farther))
    assert mean_params[0] < mean_params[1]
    print('Masking: fixed-history kernels agree, adaptive marginal means differ')


def check_sign_flips():
    """Two adaptive null probes. Estimate the sign at the second queried coordinate."""
    rank = 4
    gamma = 1.25e-5
    signs = list(product((-1, 1), repeat=rank))
    divergences, correlations = [], []
    for row in signs:
        params = [gamma * (1 - size * row[index] / math.sqrt(rank))
                  for index, size in enumerate((1, 2, 1))]
        prob = high(params[0])
        visits = [1, prob, 1 - prob]
        correlations.append(sum(visits[index] * row[index] * (1 - 2 * high(params[index]))
                                for index in (1, 2)) / math.sqrt(rank))
        divergences.append(sum(visit * channel_kl(param, 2 * gamma - param)
                               for visit, param in zip(visits, params)))
    total = math.fsum(divergences) / len(signs)
    correlation = math.fsum(correlations) / len(signs)
    assert 0 < total <= 54 * (2 * gamma)**2 * 2**2 * 2 / rank
    assert 0 < correlation <= math.sqrt(total / rank)
    print(f"Integrated sign branches: sum flip KL={total:.9g}, correlation={correlation:.9g} <= {math.sqrt(total/rank):.9g}")


def check_joint_law():
    """Integrate all signs and all history branches, not a sample of feedback paths."""
    body = UnitBall(4)
    weights = [1/8, 3/4]
    gamma = min(weights) / 10000
    probe = [1.0, 0.0, 0.0, 0.0]
    delta = math.exp(-3 * weights[0]**2 / (2 * weights[1]**2))
    entries = []
    for first in product((-1, 1), repeat=4):
        hits = 0
        for second in product((-1, 1), repeat=3):
            _, blocks = instance(body, weights, [first, second])
            actual, null = blocks[0].values(probe)
            last, last_null = blocks[1].values(probe)
            assert last == last_null and null == 12
            for block, value in zip(blocks, (actual, last)):
                signal = block.loss(probe, .5, gamma) - .5
                assert abs(signal - gamma * value / 4) < 2e-16, 'transcript probe signal'
            hits += int(actual < null)
            prob_q, prob_p = high(gamma * null), high(gamma * actual)
            divergence = (1 + prob_q) * channel_kl(gamma * null, gamma * actual)
            mean_q0 = ((1 + prob_q) * null + (1 - prob_q) + last) / 3
            mean_q = ((1 + prob_q) * actual + (1 - prob_q) + last) / 3
            mean_p = ((1 + prob_p) * actual + (1 - prob_p) + last) / 3
            entries.append((divergence, mean_q0, mean_q, mean_p))
        assert hits == (1 if first[0] < 0 else 4) and hits / 8 <= delta
    divergence, mean_q0, mean_q, mean_p = [math.fsum(column) / len(entries) for column in zip(*entries)]
    assert 0 < divergence <= 216 * gamma**2 * 3 * delta / min(weights)**2
    assert 0 < mean_q0 - mean_q <= 2 * delta / min(weights)
    assert 0 < abs(mean_p - mean_q) <= 2 / min(weights) * math.sqrt(divergence / 2)
    assert len(entries) == 128
    assert math.isclose(divergence, 9.46641141328135e-11, rel_tol=2e-11)
    assert math.isclose(gamma * mean_p / 2, 3.90748767782797e-5, rel_tol=2e-12)
    print(f"Integrated Householder example: {len(entries)} frames, KL(Q||P)={divergence:.12g}, "
          f"E_P static regret={gamma*mean_p/2:.12g}")


def first_horizon(dim, eta):
    """Ceiling of dim**(4+eta) for rational eta, without floating-point powers."""
    assert dim > 0 and isinstance(eta, Fraction) and 0 < eta <= 1
    degree = eta.denominator
    target = dim**(4 * degree + eta.numerator)
    if degree == 1:
        start = target
    elif degree == 2:
        start = math.isqrt(target - 1) + 1
    else:
        lower, start = dim**4 - 1, dim**5
        while start - lower > 1:
            middle = (lower + start) // 2
            if middle**degree < target:
                lower = middle
            else:
                start = middle
    assert (start - 1)**degree < target <= start**degree
    return start


def log_bounds(number):
    """Bracket the correctly rounded decimal logarithm by its two neighbors."""
    with localcontext() as context:
        context.prec = 50
        value = Decimal(number).ln()
        return Fraction(value.next_minus()), Fraction(value.next_plus())


def endpoint(dim, eta, rng):
    count = eta * dim // 128
    assert dim >= max(4096, 256 / eta) and eta * dim / 256 <= count <= dim // 2
    start = first_horizon(dim, eta)
    rank = dim - count + 1
    log_lo, log_hi = log_bounds(2 * dim)
    ratio_lo, ratio_hi = 64 * log_lo / dim, 64 * log_hi / dim
    assert 0 < ratio_lo < ratio_hi <= Fraction(1, 2)
    assert rank * ratio_lo / 2 >= 16 * log_hi
    last_lo = ratio_lo * (1 - ratio_hi)**(count - 1)
    assert last_lo**eta.denominator * dim**(eta.denominator + eta.numerator) >= 1
    assert dim**2 * count <= start * last_lo
    ratio = 64 * math.log(2 * dim) / dim
    squares = [ratio * (1 - ratio)**index for index in range(count)]
    assert math.fsum(squares) <= 1 and squares[-1] >= dim**(-1 - float(eta)) >= dim**-2
    log_delta, future = -math.inf, 0.0
    for square in reversed(squares):
        if future:
            log_delta = max(log_delta, -rank * square / (2 * future))
        future += square
    assert log_delta <= -16 * math.log(2 * dim)
    if rng is not None:
        weights = list(map(math.sqrt, squares))
        star, blocks = instance(UnitBall(dim), weights, sample_rows(rng, dim, count))
        assert blocks[0].values(star)[1] > 0
        repeats, remainder = divmod(start, 2 * count)
        assert remainder == 0
        gamma = 1e-4 * dim * math.sqrt(count / start)
        origin = [0.0] * dim
        target = 3 * gamma / 16
        subtotal = Fraction(0)
        for index, block in enumerate(blocks):
            for noise in (.25, .75):
                minimum = block.loss(star, noise, gamma)
                assert minimum == noise, 'endpoint minimizer'
                signal = block.loss(origin, noise, gamma) - minimum
                assert signal > 0, 'missing endpoint signal'
                assert math.isclose(signal, target, rel_tol=1e-7), (
                    f'wrong endpoint signal in block {index + 1} at U={noise}: {signal} vs {target}')
                subtotal += Fraction(minimum)
        static = repeats * subtotal
        assert static == Fraction(start, 2)
        print(f"Endpoint frame: d={dim}, m={count}, ||x_*||={norm(star):.12g}, "
              f"alternating U, 3*gamma/16={target:.12g}, rounded sum by multiplicity={static}")
    delta = Fraction(1, (2 * dim)**16)
    for horizon in (start, start + 1, 2**dim):
        gamma_sq = Fraction(dim**2 * count, 10**8 * horizon)
        assert (10**8 * gamma_sq)**eta.denominator <= Fraction(1, dim**(eta.denominator + eta.numerator))
        energy = gamma_sq * horizon
        assert energy == Fraction(dim**2 * count, 10**8)
        rounds = (horizon + count - 1) // count
        corr_sq = 50**2 * 54 * gamma_sq * rounds / rank**2
        assert corr_sq < Fraction(1, 16)
        kl_upper = 216 * energy * delta * dim**2
        margin = Fraction(1, 4) - 2 * dim * delta
        assert margin > 0 and 2 * dim**2 * kl_upper < margin**2
        regret_sq = gamma_sq * horizon**2 / 144
        normalized_sq = regret_sq / (dim**3 * horizon)
        assert normalized_sq == Fraction(count, 12**2 * 10**8 * dim)
        assert normalized_sq >= eta / (192**2 * 10**8) and regret_sq < horizon**2
    sharp_kl = Decimal(216 * float(energy) / squares[-1]) * Decimal(log_delta).exp()
    assert 0 < sharp_kl <= kl_upper
    print(f"d={dim}, eta={eta}, m={count}, T=ceil,ceil+1,2^d: KL bound ~{sharp_kl:.5g} "
          f"(rational envelope {float(kl_upper):.5g}), LB/(d^1.5 sqrt(T))={math.sqrt(normalized_sq):.10g}")


def check_equal_weights():
    for dim in (4096, 32768):
        log_lo, log_hi = log_bounds(2 * dim)
        limit = dim // (64 * log_hi)
        assert limit == dim // (64 * log_lo)
        transition = (dim * limit)**2
        for horizon in (1, dim**2 - 1, dim**2, 9 * dim**2, transition - 1, transition, dim**5, 2**dim):
            count = min(limit, max(1, math.isqrt(horizon) // dim))
            assert 1 <= count <= min(dim // 2, horizon)
            assert count == 1 or dim - count + 1 >= 32 * (count - 1) * log_hi
            lower_fourth = min(Fraction(horizon**4, count**2), dim**4 * count**2 * horizon**2)
            target_fourth = min(horizon**4, dim**2 * horizon**3,
                                dim**6 * horizon**2 / log_lo**2)
            assert 128**2 * lower_fourth >= target_fourth
    print("Equal weights: integer transitions and large horizons passed")


def close(actual, expected, tolerance=1e-10):
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)


def normal_cdf(value):
    return .5 * math.erfc(-value / math.sqrt(2))


def root_between(function, lower, upper, xtol=1e-14):
    left = function(lower)
    right = function(upper)
    assert left * right <= 0
    if left == 0 or right == 0:
        return lower if left == 0 else upper
    for _ in range(100):
        middle = (lower + upper) / 2
        if middle in (lower, upper) or upper - lower < xtol:
            return middle
        value = function(middle)
        if value == 0:
            return middle
        if (value > 0) == (left > 0):
            lower = middle
        else:
            upper = middle
    raise AssertionError('bisection failed to converge')


def binomial_tail(trials, threshold, probability):
    assert 0 <= probability <= 1
    return math.fsum(math.comb(trials, index) * probability**index * (1 - probability)**(trials - index)
                     for index in range(threshold, trials + 1))


def center_score(draw, delta, read):
    return (1 - delta) / delta * read * (4 * draw / (1 - draw**2))


def smoothing_checks():
    nodes, weights = np.polynomial.legendre.leggauss(128)
    coordinate = (1 + nodes) / 2
    for dim in (1, 2, 3, 10, 64, 256, 1024):
        radial = 1 - coordinate**4
        measure = weights * 2 * coordinate**3 * radial**(dim - 1)
        mass = measure @ (1 - radial**2)**2
        exact_mass = Fraction(8, dim * (dim + 2) * (dim + 4))
        assert math.isclose(mass, float(exact_mass), rel_tol=2e-10)
        second = measure @ (16 * radial**2) / mass
        close(second, 2 * dim * (dim + 4), 2e-10)
        close(measure @ (4 * radial**2 * (1 - radial**2)) / (dim * mass), 1.0)
        assert 2 * dim * (dim + 4) <= 10 * dim**2
    law = weights * 15 * (1 - nodes**2)**2 / 16
    close(sum(law), 1)
    for delta in (.02, .23, .7):
        for center in (-1, -.4, 0, .7, 1):
            points = (1 - delta) * center + delta * nodes
            reads = .4 * points**2 + .2 * points + .3
            derivative = (1 - delta) * (.8 * (1 - delta) * center + .2)
            close(law @ center_score(nodes, delta, reads), derivative)
            assert law @ reads <= .4 * center**2 + .2 * center + .3 + delta
    distance = coordinate**2
    beta_mass = weights * coordinate * 30 * distance**2 * (1 - distance)**2
    close(sum(beta_mass), 1)
    errors = []
    for delta, power, side in product((.0001, .03, .43), (.005, .1, .5, 1), (-1, 1)):
        draws = side * (1 - 2 * distance)
        actions = (1 - delta) * side + delta * draws
        assert max(abs(actions)) < 1

        def loss(points):
            return np.where(side * points == 1, 1, .5 * (1 - ((1 - side * points) / 2)**power))

        assert loss(side) == 1 and max(loss(actions)) < .5
        score = beta_mass @ center_score(draws, delta, loss(actions) - .5)
        moment = 60 / ((power + 2) * (power + 3) * (power + 4))
        target = side * (1 - delta) * power * delta**(power - 1) * moment / 4
        errors.append(abs(score / target - 1))
    assert max(errors) < 1e-8
    close([4 * dim**(-.25) for dim in (10**4, 10**8, 10**12, 10**16)], [.4, .04, .004, .0004])
    print(f"Ball kernel: second moments, center derivatives, {len(errors)} discontinuous endpoint cases, "
          f"max relative error={max(errors):.3g}")


def symbolic_checks():
    import sympy as sp

    dim, radius, uniform, scale = sp.symbols("d r u s", positive=True)
    kernel = (1 - radius**2) ** 2
    mass = 1 / dim - 2 / (dim + 2) + 1 / (dim + 4)
    assert sp.simplify(-sp.diff(kernel, radius) / kernel - 4 * radius / (1 - radius**2)) == 0
    assert sp.simplify(16 / ((dim + 2) * mass) - 2 * dim * (dim + 4)) == 0
    channel = uniform + scale * uniform * (1 - uniform)
    assert sp.expand(sp.diff(channel, uniform)**2 - (1 + scale)**2 + 4 * scale * channel) == 0
    assert sp.simplify(sp.integrate(channel, (uniform, 0, 1)) - sp.Rational(1, 2) - scale / 6) == 0
    var, delta = sp.symbols("var delta", positive=True)
    assert sp.simplify(1 / (var - delta) - 1 / var - delta / var**2
                       - delta**2 / (var**2 * (var - delta))) == 0
    point, multiplier, level = sp.symbols("point q level", real=True)
    perspective = radius * (multiplier * ((point / radius)**2 - level) - multiplier**2 / 2)
    assert sp.simplify(sp.diff(perspective, radius) + multiplier * ((point / radius)**2 + level)
                       + multiplier**2 / 2) == 0
    assert sp.simplify(sp.diff(perspective, point) - 2 * multiplier * point / radius) == 0
    assert sp.simplify(sp.hessian(perspective, (point, radius)).det()) == 0
    first, second, step, strength = sp.symbols("first second step strength", positive=True)
    coarse = (1 - step * strength) * first
    fine = (1 - step * strength / 2)**2 * second
    difference = first - second - step * strength * (2 * first - second - (1 - step * strength / 2) * second) / 2
    assert sp.simplify(coarse - fine - difference) == 0
    print("PASS SymPy: score, channel, reciprocal, perspective, dyadic coupling")

    # Only the algebra of the conditional comparison, given its hypothesis.
    alpha = (345 + sp.sqrt(2)) / 246
    threshold = 4 * alpha - 2
    assert sp.simplify(threshold - (444 + 2 * sp.sqrt(2)) / 123) == 0
    assert 2 < threshold < sp.Rational(11, 3) and alpha < sp.Rational(3, 2)
    assert sp.simplify((4 - threshold) / 4 - (sp.Rational(3, 2) - alpha)) == 0
    print("PASS SymPy: conditional threshold algebra only")


def unit_rows(rng, count, dim):
    vectors = rng.standard_normal((count, dim))
    return vectors / np.linalg.norm(vectors, axis=1)[:, None]


def extension_checks(rng):
    for delta in [.02, 1e-5, 1e-9]:
        def loss(points):
            return .1 + .1 * abs(points[:, 1]) + .7 * np.maximum(0, (points[:, 0] - 1 + 3 * delta) / (3 * delta))

        def extension(points):
            scale = np.maximum(1, np.linalg.norm(points, axis=1) / (1 - delta))
            projected = points / scale[:, None]
            observed = loss(projected)
            assert np.all((observed >= 0) & (observed <= 1))
            assert np.max(np.linalg.norm(projected, axis=1)) <= 1 - delta + 1e-14
            result = scale * observed + 2 * (scale - 1) / delta
            assert np.all(result >= observed)
            return result

        first = unit_rows(rng, 4000, 3) * rng.uniform(.25, 2, (4000, 1))
        second = rng.normal(size=first.shape)
        for points in [first, second]:
            points[:1000] = rng.normal(size=(1000, 3)) * delta
            points[:1000, 0] = 1 + delta * rng.uniform(-5, 3, 1000)
        weight = rng.random(len(first))
        middle = first * weight[:, None] + second * (1 - weight[:, None])
        left, right = extension(first), extension(second)
        assert np.all(extension(middle) <= weight * left + (1 - weight) * right + 5e-14 / delta)
        assert np.all(abs(left - right) <= 8 / delta * np.linalg.norm(first - second, axis=1) + 5e-14 / delta)
    print("Radial perspective: steep boundary hinges and projected reads (12,000 chords)")


def gaussian_grid(nodes, weights, breaks):
    """Split at the kinks of both the probe and its reflection."""
    cuts = sorted({-12, 12} | {sign * point for point in breaks if abs(point) < 12 for sign in (-1, 1)})
    grid = np.concatenate([left + (1 + nodes) * (right - left) / 2 for left, right in zip(cuts, cuts[1:])])
    mass = np.concatenate([weights * (right - left) / 2 for left, right in zip(cuts, cuts[1:])])
    return grid, mass * np.exp(-grid**2 / 2) / math.sqrt(2 * math.pi)


def virtual_step_checks():
    """Compare hinge formulas with raw and frozen-normalizer quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(64)
    gates = set()
    for gap, root in product((1, .01, 1e-4), (1, 2.4, 6, 8)):
        delta = 1e-5 * gap
        threshold = (1 - delta) * root
        grid, mass = gaussian_grid(nodes, weights, [threshold])
        penalty = 2 * np.maximum(abs(grid) / threshold - 1, 0) / delta
        mean = mass @ penalty
        gates.add(mean > 1)
        curvature = mass @ ((grid**2 - 1) * (penalty / max(1, mean)))
        density = math.exp(-threshold**2 / 2) / math.sqrt(2 * math.pi)
        scale = 4 / (delta * threshold)
        expected = scale * (density - threshold * normal_cdf(-threshold))
        normalized = scale * density / max(1, expected)
        np.testing.assert_allclose([mean, curvature], [expected, normalized], rtol=1e-10, atol=0)
        assert curvature >= min(1, mean)
    assert gates == {False, True}
    print('Boundary hinges: 12 means and curvatures across real and normalized virtual steps')


def frame_checks(rng):
    for dim in [1, 3, 9]:
        for _ in range(50):
            matrix = rng.normal(size=(dim, dim))
            root = np.eye(dim) + matrix.T @ matrix
            draw = rng.normal(size=dim)
            hessian = np.outer(draw, draw) - np.eye(dim)
            update = np.eye(dim) + .01 * hessian
            precision = root @ update @ root
            error = rng.normal(size=dim)
            gradient = draw * rng.random()
            local = root @ error
            new = error - .02 * np.linalg.solve(precision, root @ gradient)
            predicted = local @ update @ local - .04 * local @ gradient
            predicted += .02**2 * gradient @ np.linalg.solve(update, gradient)
            close(new @ precision @ new, predicted)
            change = np.linalg.slogdet(update)[1]
            assert change >= .01 * np.trace(hessian) - .01**2 * np.linalg.norm(hessian)**2 - 1e-12
    for shift in np.linspace(-6, 6, 61):
        curvature = math.exp(-shift**2 / 2) / math.sqrt(2 * math.pi)
        mean = curvature + shift * normal_cdf(shift)
        for target in np.linspace(-9, 9, 31):
            lower = mean - max(shift + target, 0) - 2 * curvature + .001 * target**2 * curvature / 4
            assert -target * normal_cdf(shift) >= lower - 1e-12
    for degree in [2, 5, 15, 50]:
        nodes = np.cos(np.arange(degree + 1) * math.pi / degree)
        weights = 2 / (1 - nodes[1:])
        weights[-1] /= 2
        assert sum(weights) < 2 * degree**2
    print("Frame identities: precision potential, log-det, hinge focus inequality, interpolation bounds")


def width_checks(rng):
    """Integrate the correlated hinge/support gradients separately from their trace derivative."""
    nodes, weights = np.polynomial.legendre.leggauss(64)
    dim = 4
    for _ in range(24):
        factors = rng.normal(size=(2, dim, dim))
        first, second = np.eye(dim) + factors @ factors.transpose(0, 2, 1)
        transform = first @ np.linalg.inv(second)
        assert np.linalg.norm(transform - transform.T) > 1e-5
        size = np.linalg.norm(transform, ord=2)
        normals = unit_rows(rng, 3, dim)
        generators = unit_rows(rng, 5, dim)
        thresholds = rng.uniform(-2, 2, len(normals))
        jump = np.exp(-thresholds**2 / 2) / math.sqrt(2 * math.pi)
        curvature = normals.T @ np.diag(jump) @ normals
        width_matrix = math.sqrt(2 / math.pi) * generators.T @ generators
        target = np.trace(transform.T @ curvature @ transform @ width_matrix) / size
        projections = normals @ transform @ generators.T

        def correlation(scale):
            total = 0.0
            for threshold, row in zip(thresholds, projections):
                span = (12 - threshold) / 2
                grid = threshold + (1 + nodes) * span
                mass = weights * span * np.exp(-grid**2 / 2) / math.sqrt(2 * math.pi)
                for entry in row:
                    cosine = scale * entry / size
                    slopes = grid * cosine / math.sqrt(2 * (1 - cosine**2))
                    total += entry * (mass @ np.array([math.erf(value) for value in slopes]))
            return total

        step = 1e-5
        close((correlation(step) - correlation(-step)) / (2 * step), target, 1e-9)
        assert target > 0 and np.all(np.diff([correlation(scale) for scale in np.linspace(0, .5, 9)]) > 0)
    print('Width: 24 noncommuting frame products, hinge/zonotope interpolation and trace derivative passed')


def signed_derivative(unknown, grid, mass, deviation, gain):
    sign_mean = unknown(grid) / gain
    assert max(abs(sign_mean)) < .5
    tilt = 1 + (sign_mean - unknown(-grid) / gain) / 2
    assert min(tilt) >= .5 and max(tilt) <= 1.5
    close(mass @ tilt, 1)
    close(mass @ (grid * tilt), mass @ (grid * sign_mean))
    close(mass @ (grid**2 * tilt), 1)
    return gain * (mass @ (grid * (tilt - 1))) / deviation


def cutoff_checks():
    nodes, weights = np.polynomial.legendre.leggauss(64)
    delta, deviation = .02, .04
    boundary = 1 - delta
    slope = 2 / (delta * boundary)
    normal = lambda value: math.exp(-.5 * value**2) / math.sqrt(2 * math.pi)
    positive = lambda value: value * normal_cdf(value / deviation) + deviation * normal(value / deviation)
    penalty = lambda value: slope * (positive(value - boundary) + positive(-value - boundary))
    derivative = lambda value: slope * (normal_cdf((value - boundary) / deviation) - normal_cdf((-value - boundary) / deviation))
    cut = root_between(lambda value: penalty(value) - 8, 0, 2)
    clipped = lambda value: penalty(min(value, cut)) + derivative(cut) * max(0, value - cut)
    smoothness = 1e-7
    trials, amplitude = 401, 2
    half = (trials + 1) // 2
    majority = lambda value: binomial_tail(trials, half, .5 + value / (2 * amplitude))
    tail = majority(-1)
    assert tail < 1e-16

    def primitive(value):
        prob = .5 + value / (2 * amplitude)
        return 2 * amplitude * (prob * majority(value) - .5 * binomial_tail(trials + 1, half + 1, prob))

    def blend(value):
        if value <= -1:
            return 0.0, 0.0
        if value >= 1:
            return value, 1.0
        integral = (primitive(value) - primitive(-1) - tail * (value + 1)) / (1 - 2 * tail)
        return integral, (majority(value) - tail) / (1 - 2 * tail)

    def components(value, signed=False):
        magnitude = abs(value)
        prox = root_between(lambda point: point - magnitude + smoothness * derivative(min(point, cut)),
                      0, magnitude + 1e-4, xtol=1e-15)
        known = 2 * clipped(prox) + (magnitude - prox)**2 / smoothness - 4
        known_gradient = 2 * np.sign(value) * derivative(min(prox, cut))
        fine = .25 * (1 + delta * penalty(value) / 2) + .125 * value + penalty(value)
        if penalty(value) > 8:
            return known, known_gradient
        if signed:
            def unknown(draws):
                points = value + deviation * draws
                return .25 * np.maximum(1, abs(points) / boundary) + .125 * points

            breaks = [(point - value) / deviation for point in (-boundary, boundary)]
            grid, mass = gaussian_grid(nodes, weights, breaks)
            fine_gradient = derivative(value) + signed_derivative(unknown, grid, mass, deviation, 2)
        else:
            fine_gradient = (1 + .25 * delta / 2) * derivative(value) + .125
        excess, weight = blend(fine - known)
        result = known + excess
        assert result >= fine - 2e-10
        if penalty(value) <= 1:
            close(result, fine)
        return result, known_gradient + weight * (fine_gradient - known_gradient)

    grid = np.linspace(-1.25, 1.25, 2501)
    values, gradients = np.array([components(value) for value in grid]).T
    assert np.min(np.diff(values, 2)) >= -1e-9
    assert np.min(np.diff(gradients)) >= -1e-8
    assert max(abs(gradients)) <= 2 * slope + 1e-8
    probes = [-cut, -1.02, -.91, 0, .94, 1.02, cut]
    for level in (.8, 1, 4.3, 4.4, 4.5, 7.99, 8.01, 9):
        probes.append(root_between(lambda value: penalty(value) - level, 0, 2))
    for value in probes:
        numeric = (components(value + 1e-7)[0] - components(value - 1e-7)[0]) / 2e-7
        close(numeric, components(value, signed=True)[1], 2e-6)
    print(f"Scalar fine cutoff: Moreau envelope, majority blend, {len(probes)} signed derivative probes")


def signed_read_checks():
    """Conditional on the active majority bit, include radial clipping in a nonlinear Gaussian read."""
    nodes, weights = np.polynomial.legendre.leggauss(64)
    errors = []
    for delta, side, offset, spread in product((.01, 1e-5), (-1, 1), (-2.5, -.2, .8), (.3, 1.4)):
        boundary = 1 - delta
        threshold = 1 - 3 * delta
        mean = side * (boundary + delta * offset)
        deviation = delta * spread
        breaks = [(point - mean) / deviation for point in (-boundary, 0, threshold, boundary)]
        grid, mass = gaussian_grid(nodes, weights, breaks)

        def field(points):
            return .1 + .15 * abs(points) + .6 * np.maximum(points - threshold, 0) / (3 * delta)

        def unknown(draws):
            points = mean + deviation * draws
            scale = np.maximum(1, abs(points) / boundary)
            return scale * field(points / scale)

        points = mean + deviation * grid
        multiplier = np.maximum(1, abs(points) / boundary)
        penalty = 2 * (multiplier - 1) / delta
        assert mass @ penalty <= 8
        interior_slope = .15 * np.sign(points) + (.6 / (3 * delta)) * (points > threshold)
        exterior_slope = np.sign(points) * field(np.sign(points) * boundary) / boundary
        path_slope = np.where(abs(points) > boundary, exterior_slope, interior_slope)
        signed = signed_derivative(unknown, grid, mass, deviation, 6)
        errors.append(abs(signed / (mass @ path_slope) - 1))
        known_slope = np.where(abs(points) > boundary, 2 * np.sign(points) / (delta * boundary), 0)
        close(mass @ (grid * penalty) / deviation, mass @ known_slope, 1e-8)
    assert max(errors) < 1e-8
    print(f"Active signed read: {len(errors)} radial cusp/hinge integrals, max relative error={max(errors):.3g}")


def chain_checks(rng):
    for curvature in [.01, .5, 3, 20]:
        strength = 1 + curvature
        temperature = .05
        step = .19 / strength
        center = 1.5
        mean = center / strength
        variance = temperature / (strength * (1 - step * strength / 2))
        close((1 - step * strength)**2 * variance + 2 * step * temperature, variance)
        assert strength**2 * variance <= 2 * strength * temperature
        free = .5 * curvature / strength * center**2 + temperature / 2 * math.log(strength)
        assert free >= .5 * curvature * mean**2 + .5 * (mean - center)**2
        full, half = rng.normal(size=(2, 2000))
        noise_first, noise_second = rng.normal(size=(2, 2000)) * math.sqrt(step * temperature)
        drift = lambda value: strength * value - center
        intermediate = half - step * drift(half) / 2 + noise_first
        fine = intermediate - step * drift(intermediate) / 2 + noise_second
        coarse = full - step * drift(full) + noise_first + noise_second
        upper = (1 - step / 2) * (full - half)**2 + step * strength * (intermediate - half)**2
        assert np.all((coarse - fine)**2 <= upper + 1e-12)
    print("Quadratic Gibbs energy, stationary variance and paired Gaussian steps passed")


def nonlinear_chain_checks(rng):
    """Test the paired inequality for clipped gradients and a nonquadratic stationary mean by quadrature."""
    for strength in (3, 11, 101, 10**5, 10**9):
        step = .2 / strength
        full, half, threshold = rng.normal(size=(3, 4096))
        noise_first, noise_second = rng.normal(size=(2, len(full))) * math.sqrt(.2 * step)

        def drift(points):
            return points - .4 + np.clip((strength - 1) * (points - threshold), -.35, .8)

        middle = half - step * drift(half) / 2 + noise_first
        fine = middle - step * drift(middle) / 2 + noise_second
        coarse = full - step * drift(full) + noise_first + noise_second
        upper = (1 - step / 2) * (full - half)**2 + step * strength * (middle - half)**2
        assert np.all((coarse - fine)**2 <= upper + 1e-13)

    grid = np.linspace(-5, 5, 501)
    temperature = .4
    energy = .5 * (grid - .45)**2 + np.maximum(grid, 0)**2
    gibbs = np.exp(-energy / temperature)
    target = (gibbs @ grid) / sum(gibbs)
    errors = []
    for step in (.08, .04, .02):
        centers = grid - step * (grid - .45 + 2 * np.maximum(grid, 0))
        transition = np.exp(-(grid[None, :] - centers[:, None])**2 / (4 * step * temperature))
        transition /= transition.sum(axis=1)[:, None]
        law = gibbs / sum(gibbs)
        for _ in range(math.ceil(22 / step)):
            law = np.einsum('i,ij->j', law, transition)
        close(sum(law), 1)
        errors.append(abs(law @ grid - target))
    assert errors[0] > errors[1] > errors[2] > 1e-5
    print('Nonlinear chains: paired steps and finite-grid stationary mean errors',
          ', '.join(f'{error:.5g}' for error in errors))


def filter_checks(rng):
    floor, level, omega, slope = .25, 2, 1e-22, 1e-6
    for force in [.05, .2, 1, 5, 30, 500]:
        if force < floor * math.sqrt(level):
            radius, point = floor, force
        else:
            def residual(multiplier):
                location = math.sqrt(level + 3 * multiplier)
                radius = force / location - 2 * multiplier
                return omega * radius + slope + 1.5 * multiplier**2 - 2 * multiplier * location**2

            dual = root_between(residual, 0, .01, xtol=1e-20)
            location = math.sqrt(level + 3 * dual)
            radius = force / location - 2 * dual
            point = radius * location
            assert radius > floor
            close((force - point) * point, omega * radius**2 + radius * (slope + 1.5 * dual**2))
        assert (force - point) * math.sqrt(level) <= slope + omega * radius + 1e-11
        assert (force - point) * point >= -1e-11
    for _ in range(3000):
        radius = floor + 5 * rng.random()
        step_value = rng.uniform(-10, 10)
        projected = max(floor, radius - step_value) + rng.random()
        bound = step_value / radius**2 + step_value**2 / floor**3
        assert 1 / projected - 1 / radius <= bound + 1e-12
    start, end = 7, 16
    levels = np.arange(start + 1, end + 1)
    probabilities = np.exp2(start - levels)
    probabilities /= sum(probabilities)
    estimates = 1 + np.exp2(-np.arange(end + 1) / 2)
    combination = estimates[start] + (estimates[levels] - estimates[levels - 1]) / probabilities
    close(probabilities @ combination, estimates[end])
    print("Scalar filter: KKT cases, reciprocal inequality and a finite telescoping sum passed")


def radial_dual_checks(rng):
    """Scalar noisy perspective updates on |p| <= 2r, with a common random affine perturbation."""
    radius_bound, limit = 4.0, 2.0
    floor, sigma, step = 1 / radius_bound, radius_bound**-3, .0002
    floor_hits = interior = cone_hits = 0
    for force in (.3, 1.5, 6.0):
        point, radius, dual = 0.0, floor, 0.0
        increments, corrections = [], []
        for index, noise in enumerate(rng.uniform(-.5, .5, 6000), 1):
            location = point / radius
            read = location**2 / 2 + noise * (1 + location)
            gradient = location + noise
            penalty = dual**2 / 2 + dual**4
            derivative = dual + 4 * dual**3
            radial = 1e-22 * radius + 1e-6 + dual * (read - 2 - gradient * location) - penalty
            residual = read - 2 - derivative
            raw_point = point - step * (point - force + dual * gradient)
            raw_radius = radius - step * radial
            next_radius = max(floor, raw_radius)
            if abs(raw_point) > limit * next_radius:
                cone_hits += 1
                next_radius = max(floor, (raw_radius + limit * abs(raw_point)) / (1 + limit**2))
            next_point = max(-limit * next_radius, min(limit * next_radius, raw_point))
            next_dual = max(0, dual + step * radius * residual / sigma)
            assert 0 <= next_dual <= 2 and next_radius >= max(floor, raw_radius)
            floor_hits += next_radius == floor
            interior += next_radius > floor
            reciprocal = 1 / next_radius - 1 / radius
            assert reciprocal <= step * radial / radius**2 + (step * radial)**2 / floor**3 + 1e-13
            assert residual <= sigma / step * (next_dual - dual) / radius + 2e-12
            increments.append((next_dual - dual) / radius)
            corrections.append((2 - next_dual) * reciprocal)
            point, radius, dual = next_point, next_radius, next_dual
            if index % 100 == 0:
                boundary = 2 / floor - (2 - dual) / radius
                close(math.fsum(increments), boundary + math.fsum(corrections))
    assert floor_hits > 0 and interior > 0 and cone_hits > 0
    print(f"Projected scalar saddle steps: {floor_hits} at floor, {interior} above, {cone_hits} cone corrections")


def acceleration_checks(rng):
    dim = 6
    for radius in [1, 3, 10, 100]:
        increment = radius / 4
        for _ in range(300):
            factor = rng.normal(size=(dim, dim))
            matrix = factor.T @ factor / np.linalg.norm(factor, ord=2)**2
            goal = rng.normal(size=dim)
            objective = lambda point: .5 * (point - goal) @ matrix @ (point - goal)
            dual, comparator = unit_rows(rng, 2, dim) * radius
            primal, estimate = rng.normal(size=(2, dim))
            weight = radius**2 + increment * rng.integers(0, 400 * radius)
            next_weight = weight + increment
            center = (weight * primal + increment * dual) / next_weight
            force = matrix @ (goal - center)
            next_primal = center + estimate / 2
            next_dual = dual + increment * estimate
            next_dual /= max(1, np.linalg.norm(next_dual) / radius)
            change = next_weight * objective(next_primal) - weight * objective(primal)
            change += .5 * (np.linalg.norm(next_dual - comparator)**2 - np.linalg.norm(dual - comparator)**2)
            change += radius**2 / 64 * np.linalg.norm(estimate)**2
            bound = increment * (objective(comparator) + (force - estimate) @ (comparator - dual))
            bound += next_weight * (np.linalg.norm(estimate)**2 / 4 - force @ estimate / 2)
            assert change <= bound + 1e-8
    print("Deterministic potential inequality: 1,200 random quadratic objectives and projected dual steps")


def exceptional_path_checks():
    """Adverse capped steps for J(x)=x^2/2, then the one-dimensional cutoff lower envelope."""
    levels, increases = [], []
    for radius in (4, 16, 64, 256, 1024):
        weight, step = radius**2, radius / 4
        primal = dual = charge = potential = peak_increase = 0.0
        estimate = 1.0
        for _ in range(400 * radius):
            center = (weight * primal + step * dual) / (weight + step)
            force = -center
            old_dual = dual
            weight += step
            primal = center + estimate / 2
            dual = min(radius, dual + step * estimate)
            charge += radius**2 * estimate**2 / 64
            updated = weight * primal**2 / 2 + dual**2 / 2 + charge
            increase = updated - potential
            upper = -step * (force - estimate) * old_dual
            upper += weight * (estimate**2 / 4 - force * estimate / 2)
            assert increase <= upper + 1e-6 * radius**3
            assert 0 <= updated <= 3e6 * radius**4
            assert max(0, increase) <= 2e4 * radius**3
            assert max(0, 101 * radius**2 - potential) <= 101 * radius**2
            peak_increase = max(peak_increase, increase)
            potential = updated
        assert abs(force - estimate) > 1 and weight == 101 * radius**2
        assert potential > 1e5 * radius**4 and peak_increase > 1e3 * radius**3
        levels.append(potential / radius**3)
        increases.append(peak_increase / radius**3)
    assert all(3.8 < right / left < 4.2 for left, right in zip(levels, levels[1:]))
    assert max(increases) < 1.05 * min(increases)

    envelopes = []
    for log_gap in (1000, 10000, 100000):
        log_scale = 10**8 * (1 + log_gap)
        radius = log_scale**6
        time = 400 * radius - 1
        weight = radius**2 + (radius // 4) * time
        lower_primal = (time * radius**2 + radius * time * (time + 1) // 8) / (4 * weight)
        distance = lower_primal - 2 * math.sqrt(2 * log_scale)
        assert distance > 0 and 2 * math.log(distance) - math.log(2) < math.log(11) + log_gap
        normalized = weight / radius**2 * (distance / radius)**2 / 2
        assert 1.28e5 < normalized < 1.30e5
        envelopes.append(normalized * radius)
    assert envelopes[-1] > 1e11 * envelopes[0]
    print(f"Exceptional paths: quadratic V/K^3 {levels[0]:.4g} -> {levels[-1]:.4g}, "
          f"max positive increment/K^3 {max(increases):.4g}; cutoff lower envelopes scale as K^4")


def constants_checks():
    for dim, exponent in [(4096, 1 / 16), (4096, .5), (4097, 1), (10**7, .125), (10**12, 1)]:
        count = math.floor(exponent * dim / 128)
        decay = 64 * math.log(2 * dim) / dim
        last_squared = math.exp(math.log(decay) + (count - 1) * math.log1p(-decay))
        assert count >= exponent * dim / 256 and decay <= .5
        assert last_squared >= dim**(-1 - exponent) >= dim**(-2)
        assert (dim - count + 1) * decay / 2 >= 16 * math.log(2 * dim)
        assert 2 * dim * (2 * dim)**(-16) + 2 * math.sqrt(108) * 1e-4 * dim**3.5 * (2 * dim)**(-8) < .25
        capacity = 1 / decay
        for log_ratio in [0, .1, 1, math.log(dim / capacity), 20, 100, 10000]:
            blocks = math.floor(min(dim / 128, capacity * (1 + log_ratio) / 4))
            log_last = math.log(decay) + (blocks - 1) * math.log1p(-decay)
            assert 1 <= blocks <= dim / 128
            assert log_last >= -2 * math.log(dim)
            assert log_last >= math.log(blocks) - 2 * (math.log(capacity) + log_ratio)
            assert blocks >= min(dim / 256, capacity * (1 + log_ratio) / 8)
    assert 100 * math.sqrt(108) * 1e-4 < .25
    assert 1e-6 + 2 * 1002 * 1e-11 <= 2e-6
    # Distance to the filter saddle in the weighted norm, with omega = 10^-22.
    max_input, radius = 1000, 10**18
    assert 4 * (max_input + (max_input + 2) * 10**11 + 2) < radius
    assert math.sqrt(2 * (202 + 203**2)) < 300
    assert .5 + 2.5 * math.sqrt(64 * 101) < 203
    assert Fraction(1, 8) + Fraction(1, 32) + Fraction(1, 64) <= Fraction(1, 4)
    epsilon = 1e-13
    drift = (4e-6 + 3 * epsilon) / 4 + 101 * 1005 * epsilon / 2
    drift += epsilon / 2 + 101 * epsilon * (1001 / 2 + 4000 / 2 + .25)
    assert drift < 1e-4 and (1.51 + .1 + .08) / 101 < .017
    sixth, half = Fraction(1, 6), Fraction(1, 2)
    powers = [3 - sixth, half + 1 + 2 * half + 2 * sixth, 2 * half + 1 + 2 * half - sixth]
    assert set(powers) == {Fraction(17, 6)}
    assert Fraction(3, 2) - max(powers) / 2 == Fraction(1, 12)
    assert half + 3 * Fraction(3, 4) == Fraction(11, 4)
    assert 4 * (max(powers) / 2 - half) == Fraction(11, 3)
    print(f"Transition and constants: drift/K <= {drift:.9g}, all three prices d^(17/6), exponent gap 1/12")


def separation_checks():
    """Divide the stochastic rate by each of the three terms in (3)."""
    beta, cutoff, gap = Fraction(17, 12), Fraction(11, 3), Fraction(1, 12)
    for p in (cutoff, cutoff + Fraction(1, 100), Fraction(15, 4),
              Fraction(4), Fraction(9, 2), Fraction(5)):
        epsilon = p - cutoff
        upper = beta + p / 2
        lower = (p, Fraction(1, 2) + 3 * p / 4, Fraction(3, 2) + p / 2)
        exponents = tuple(upper - power for power in lower)
        assert exponents == (-Fraction(5, 12) - epsilon / 2, -epsilon / 4, -gap)
        assert max(exponents) == -min(epsilon / 4, gap)
        assert (max(exponents) < 0) == (p > cutoff)

    # p = 15/4 below the fourth power, with and without rounding.
    for dim in (4096, 4097):
        target = dim**15
        horizon = 1 + math.isqrt(math.isqrt(target - 1))
        assert (horizon - 1)**4 < target <= horizon**4 <= dim**19
        assert (horizon**4 == target) == (dim == 4096)
    print("Separation: cutoff 11/3, saving min(epsilon/4, 1/12), exact and rounded horizons")


def main():
    if not __debug__:
        raise RuntimeError('Run without -O; this audit uses assertions.')
    rng = random.Random(20261219)
    check_static(rng)
    check_channel()
    check_masking()
    check_sign_flips()
    check_joint_law()
    assert first_horizon(4096, Fraction(1, 2)) == 2**54
    assert first_horizon(4097, Fraction(1, 2)) == 18034198176219294
    print('Exact ceilings at eta=1/2: d=4096 -> 2^54; d=4097 -> 18034198176219294')
    for dim in (4096, 4097, 8192, 32768):
        endpoint(dim, Fraction(1, 2), rng if dim == 4096 else None)
    endpoint(4096, Fraction(1), None)
    endpoint(4096, Fraction(1, 16), None)
    endpoint(4352, Fraction(1, 17), None)
    check_equal_weights()
    draws = np.random.default_rng(20261219)
    smoothing_checks()
    extension_checks(draws)
    virtual_step_checks()
    frame_checks(draws)
    width_checks(draws)
    cutoff_checks()
    signed_read_checks()
    chain_checks(draws)
    nonlinear_chain_checks(draws)
    filter_checks(draws)
    radial_dual_checks(draws)
    acceleration_checks(draws)
    exceptional_path_checks()
    constants_checks()
    separation_checks()
    print('All local checks passed. Finite tests are not the universal proof.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-sympy', action='store_true', help='also check symbolic identities')
    if parser.parse_args().require_sympy:
        symbolic_checks()
    main()
