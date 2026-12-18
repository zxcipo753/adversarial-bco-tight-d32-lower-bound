"""Finite checks for the sequential-cap lower bound. Python 3.8+, standard library only."""

import math
import random
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product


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
    at_zero = sum(channel(Fraction(noise), gamma * Fraction(block.values(origin)[0]))
                  for block, noise in zip(schedule, uniforms))
    assert at_zero - static == gamma * sum(Fraction(noise) * (1 - Fraction(noise)) for noise in uniforms)
    print(f"Static: T={horizon}, min sum = sum U = {static}; realized origin regret={float(at_zero-static):.12g}")
    check_geometry(body, star, blocks, rows, rng)


def channel_kl(source, target):
    """Directional KL from the integrated density formula in the paper's appendix."""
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

    params = [0.0, 0.025, 0.1, 0.25, 0.4, 0.5]
    densities = {param: [1 / math.sqrt((1 + param)**2 - 4 * param * obs) for obs in grid]
                 for param in params}
    for param, density in densities.items():
        assert abs(integral(density) - 1) < 1e-11
        assert abs(integral(obs * mass for obs, mass in zip(grid, density)) - (0.5 + param/6)) < 1e-11
        assert min(density) >= 2/3 - 1e-12 and max(density) <= 2 + 1e-12
        for target, alternative in densities.items():
            direct = integral(left * math.log(left / right) for left, right in zip(density, alternative))
            assert abs(direct - channel_kl(param, target)) < 1e-11
    ratios = []
    for source, target in product(params + [1e-16, 1e-8, 0.4999999999999999], repeat=2):
        if source != target:
            gap = Decimal(str(source)) - Decimal(str(target))
            ratios.append(channel_kl(source, target) / float(gap**2))
    assert min(ratios) >= 1/18 and max(ratios) <= 54
    assert abs(channel_kl(1e-16, 0) / 1e-32 - 1/6) < 1e-14
    print(f"Channel: analytic KL vs density quadrature; KL/gap^2 in [{min(ratios):.8g}, {max(ratios):.8g}]")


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
    print(f"Adaptive signs: sum flip KL={total:.9g}, correlation={correlation:.9g} <= {math.sqrt(total/rank):.9g}")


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
            hits += int(actual < null)
            prob_q, prob_p = high(gamma * null), high(gamma * actual)
            divergence = (1 + prob_q) * channel_kl(gamma * null, gamma * actual)
            mean_q0 = ((1 + prob_q) * null + (1 - prob_q) + last) / 3
            mean_q = ((1 + prob_q) * actual + (1 - prob_q) + last) / 3
            mean_p = ((1 + prob_p) * actual + (1 - prob_p) + last) / 3
            entries.append((divergence, mean_q0, mean_q, mean_p))
        assert 0 < hits / 8 <= delta
    divergence, mean_q0, mean_q, mean_p = [math.fsum(column) / len(entries) for column in zip(*entries)]
    assert 0 < divergence <= 216 * gamma**2 * 3 * delta / min(weights)**2
    assert 0 < mean_q0 - mean_q <= 2 * delta / min(weights)
    assert 0 < abs(mean_p - mean_q) <= 2 / min(weights) * math.sqrt(divergence / 2)
    print(f"Adaptive cap: {len(entries)} frames, KL(Q||P)={divergence:.12g}, E_P static regret={gamma*mean_p/2:.12g}")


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
        static = repeats * sum(Fraction(block.loss(star, noise, gamma))
                               for block in blocks for noise in (0.25, 0.75))
        assert static == Fraction(start, 2)
        print(f"Endpoint frame: d={dim}, m={count}, ||x_*||={norm(star):.12g}, alternating U, min sum={static}")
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
    print('All local checks passed. Finite tests are not the universal proof.')


if __name__ == '__main__':
    main()
