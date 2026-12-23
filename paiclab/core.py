"""Exact toy model of reconstruction error in population-adjusted
indirect comparisons (PAIC).

Model defined by this lab (inspired by the abstract of arXiv:2612.36680,
which is the only part of that paper read here):

* Two baseline covariates ``X, Y`` in ``{-1, 0, 1}`` with an unknown joint
  distribution ``p`` over the 9 cells (exact ``Fraction`` probabilities).
* The target trial publishes only aggregate moments: means, second
  moments and the cross moment ``E[XY]`` (equivalently means, standard
  deviations and correlation).  On a 3-point support the mean and second
  moment of each covariate already pin down its full marginal.
* A conditional treatment effect ``tau(x, y)`` is known exactly (the
  outcome model is correctly specified); the estimand is ``E_p[tau]``.
  Reconstruction error is the error from averaging ``tau`` over a
  reconstructed covariate distribution instead of ``p``.

The set of distributions matching the published moments is a polytope;
its vertices are enumerated exactly (basic feasible solutions), giving
the sharp identification interval for ``E[tau]``.  A float simplex
solver is included only for the auxiliary tables (4-level support,
rounded published moments) and is cross-checked against the exact
enumeration in the tests.

Standard library only.
"""

import math
import random
from fractions import Fraction
from itertools import combinations

F = Fraction

VALUES = (-1, 0, 1)
CELLS = [(x, y) for x in VALUES for y in VALUES]


def _feat(name):
    table = {
        "1": lambda x, y: F(1),
        "x": lambda x, y: F(x),
        "y": lambda x, y: F(y),
        "x2": lambda x, y: F(x * x),
        "y2": lambda x, y: F(y * y),
        "xy": lambda x, y: F(x * y),
        "x2y": lambda x, y: F(x * x * y),
        "xy2": lambda x, y: F(x * y * y),
        "x2y2": lambda x, y: F(x * x * y * y),
    }
    return table[name]


FEATURE_NAMES = ["1", "x", "y", "x2", "y2", "xy", "x2y", "xy2", "x2y2"]
FEATURES = {name: _feat(name) for name in FEATURE_NAMES}

# Information sets: which moments are published.  "standard" is the usual
# PAIC aggregate data (means, SDs, correlation).
INFO_SETS = {
    "means": ["1", "x", "y"],
    "means+sd": ["1", "x", "y", "x2", "y2"],
    "standard": ["1", "x", "y", "x2", "y2", "xy"],
    "+third": ["1", "x", "y", "x2", "y2", "xy", "x2y", "xy2"],
    "full": FEATURE_NAMES,
}
STANDARD = INFO_SETS["standard"]


def tau_values(name):
    """Conditional treatment effect tau on the 9 cells, exact Fractions."""
    table = {
        # affine in the published-moment functions: identified exactly
        "affine": lambda x, y: F(1) + 2 * x - 3 * y + x * x + 2 * y * y - 2 * x * y,
        "x2y": lambda x, y: F(x * x * y),
        "xy2": lambda x, y: F(x * y * y),
        "x2y2": lambda x, y: F(x * x * y * y),
        "corner": lambda x, y: F(1 if x == 1 and y == 1 else 0),
        "same": lambda x, y: F(1 if x == y else 0),
        "absdiff": lambda x, y: F(abs(x - y)),
        "max": lambda x, y: F(max(x, y)),
        "thresh": lambda x, y: F(1 if x + y >= 1 else 0),
        "saturate": lambda x, y: F(1 if x == 1 else (-1 if x == -1 and y == 1 else 0)),
    }
    fn = table[name]
    return [fn(x, y) for x, y in CELLS]


TAU_NAMES = ["affine", "x2y", "xy2", "x2y2", "corner", "same",
             "absdiff", "max", "thresh", "saturate"]


def expectation(p, values):
    return sum(pi * vi for pi, vi in zip(p, values))


def feature_values(name, cells=CELLS):
    fn = FEATURES[name]
    return [fn(x, y) for x, y in cells]


def moments(p, names=STANDARD):
    return {name: expectation(p, feature_values(name)) for name in names}


# ---------------------------------------------------------------- exact LP

def solve_linear(A, b):
    """Exact Gaussian elimination; None if singular.  A, b of Fractions."""
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = next((r for r in range(c, n) if M[r][c] != 0), None)
        if piv is None:
            return None
        M[c], M[piv] = M[piv], M[c]
        d = M[c][c]
        M[c] = [v / d for v in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [v - f * w for v, w in zip(M[r], M[c])]
    return [M[i][-1] for i in range(n)]


def feasible_vertices(target, names=STANDARD, cells=CELLS):
    """All basic feasible distributions matching the moment targets.

    ``target`` maps feature name to exact moment.  Enumerates every
    basis of ``len(names)`` cells, solves exactly, keeps nonnegative
    solutions.  Vertices may repeat under degeneracy; duplicates are
    removed.  Support of each vertex is at most ``len(names)`` cells.
    """
    k = len(names)
    cols = {name: feature_values(name, cells) for name in names}
    rhs = [target[name] for name in names]
    seen = set()
    out = []
    for basis in combinations(range(len(cells)), k):
        A = [[cols[name][c] for c in basis] for name in names]
        sol = solve_linear(A, rhs)
        if sol is None or any(v < 0 for v in sol):
            continue
        p = [F(0)] * len(cells)
        for c, v in zip(basis, sol):
            p[c] = v
        key = tuple(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def identification_interval(p, tau, names=STANDARD):
    """Sharp [min, max] of E[tau] over distributions matching p's moments.

    Returns (lo, hi, arg_lo, arg_hi) with exact Fractions; the endpoint
    distributions are vertices, so the bounds are attained.
    """
    verts = feasible_vertices(moments(p, names), names)
    if not verts:
        raise ValueError("no feasible distribution (moment target inconsistent)")
    vals = [(expectation(v, tau), v) for v in verts]
    lo = min(vals, key=lambda t: t[0])
    hi = max(vals, key=lambda t: t[0])
    return lo[0], hi[0], lo[1], hi[1]


def tau_span_residual(tau, names=STANDARD):
    """Residual of tau after exact projection on span of moment functions.

    E[tau] is identified by the published moments for every target
    distribution iff this residual is identically zero.
    """
    rows = [feature_values(name) for name in names]
    gram = [[sum(a * b for a, b in zip(ri, rj)) for rj in rows] for ri in rows]
    rhs = [sum(a * t for a, t in zip(row, tau)) for row in rows]
    alpha = solve_linear(gram, rhs)
    if alpha is None:
        raise ValueError("moment functions are linearly dependent")
    return [tau[i] - sum(alpha[j] * rows[j][i] for j in range(len(names)))
            for i in range(len(CELLS))]


# ------------------------------------------------------------- reconstructions

def marginal_from_moments(mean, second):
    """Exact marginal on {-1,0,1} from mean and E[X^2]."""
    return {-1: (second - mean) / 2, 0: 1 - second, 1: (second + mean) / 2}


def marginals(p):
    mx = expectation(p, feature_values("x"))
    my = expectation(p, feature_values("y"))
    ex2 = expectation(p, feature_values("x2"))
    ey2 = expectation(p, feature_values("y2"))
    return marginal_from_moments(mx, ex2), marginal_from_moments(my, ey2)


def independent_recon(p):
    """Product of the exact marginals; correlation ignored."""
    return independent_from_moments(moments(p))


def independent_from_moments(mom):
    px = marginal_from_moments(mom["x"], mom["x2"])
    py = marginal_from_moments(mom["y"], mom["y2"])
    return [px[x] * py[y] for x, y in CELLS]


def linear_recon(p):
    """px*py*(1 + c (x-mx)(y-my)) with c chosen to match E[XY] exactly.

    Matches marginals, means, variances and covariance exactly, but can
    assign negative mass when correlation is strong relative to the
    marginals -- then it is not a distribution at all.
    """
    return linear_from_moments(moments(p))


def linear_from_moments(mom):
    px = marginal_from_moments(mom["x"], mom["x2"])
    py = marginal_from_moments(mom["y"], mom["y2"])
    mx, my = mom["x"], mom["y"]
    vx = mom["x2"] - mx * mx
    vy = mom["y2"] - my * my
    if vx == 0 or vy == 0:
        return independent_from_moments(mom)
    c = (mom["xy"] - mx * my) / (vx * vy)
    return [px[x] * py[y] * (1 + c * (x - mx) * (y - my)) for x, y in CELLS]


def quadratic_projection(p, names=STANDARD):
    """Euclidean projection of the uniform distribution on the moment
    constraints: matches every published moment exactly, may go negative."""
    target = moments(p, names)
    rows = [feature_values(name) for name in names]
    n = len(CELLS)
    gram = [[sum(a * b for a, b in zip(ri, rj)) for rj in rows] for ri in rows]
    rhs = [target[name] - sum(rows[j]) / n for j, name in enumerate(names)]
    lam = solve_linear(gram, rhs)
    return [F(1, n) + sum(lam[j] * rows[j][i] for j in range(len(names)))
            for i in range(n)]


def clip_renorm(q):
    """Clip negative mass to zero and renormalise (float or Fraction)."""
    clipped = [v if v > 0 else type(v)(0) for v in q]
    total = sum(clipped)
    if total == 0:
        raise ValueError("nothing left after clipping")
    return [v / total for v in clipped]


def maxent_recon(p, names=("x", "y", "x2", "y2", "xy"), iters=200):
    """Maximum-entropy distribution matching the published moments.

    Float Newton on the dual: q_i proportional to exp(theta . f_i).
    Returns (q, max_abs_moment_error).  Always a genuine distribution;
    matching the moments exactly still leaves reconstruction error
    whenever tau is not affine in the moment functions.
    """
    return maxent_from_moments(moments(p), names, iters)


def maxent_from_moments(mom, names=("x", "y", "x2", "y2", "xy"), iters=200):
    target = [float(mom[name]) for name in names]
    feats = [[float(v) for v in feature_values(name)] for name in names]
    k = len(names)
    theta = [0.0] * k
    q = [1.0 / len(CELLS)] * len(CELLS)
    for _ in range(iters):
        logits = [sum(theta[j] * feats[j][i] for j in range(k))
                  for i in range(len(CELLS))]
        top = max(logits)
        w = [math.exp(v - top) for v in logits]
        total = sum(w)
        q = [v / total for v in w]
        means = [sum(q[i] * feats[j][i] for i in range(len(CELLS)))
                 for j in range(k)]
        grad = [target[j] - means[j] for j in range(k)]
        if max(abs(g) for g in grad) < 1e-13:
            break
        # Hessian = covariance of features under q; Newton step.
        cov = [[sum(q[i] * (feats[a][i] - means[a]) * (feats[b][i] - means[b])
                     for i in range(len(CELLS)))
                for b in range(k)] for a in range(k)]
        for a in range(k):
            cov[a][a] += 1e-12
        step = _solve_float(cov, grad)
        if step is None:
            break
        theta = [theta[j] + step[j] for j in range(k)]
    err = max(abs(sum(q[i] * feats[j][i] for i in range(len(CELLS))) - target[j])
              for j in range(k))
    return q, err


def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _bvn_cdf(a, b, rho):
    """P(X<=a, Y<=b) for standard bivariate normal, Simpson integration."""
    if a == math.inf:
        return _norm_cdf(b)
    if b == math.inf:
        return _norm_cdf(a)
    if a == -math.inf or b == -math.inf:
        return 0.0
    lo = -9.0
    if a <= lo:
        return 0.0
    s = math.sqrt(max(1e-12, 1.0 - rho * rho))
    n = 400
    h = (a - lo) / n
    total = 0.0
    for i in range(n + 1):
        z = lo + i * h
        dens = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        val = dens * _norm_cdf((b - rho * z) / s)
        total += val * (1 if i in (0, n) else (4 if i % 2 else 2))
    return total * h / 3.0


def gaussian_recon(p):
    """Discretised bivariate normal with the published means/SDs/corr.

    Cell boundaries at -0.5 and 0.5.  Moments of the discretised
    distribution only approximately equal the published ones.
    """
    mom = moments(p)
    mx, my = float(mom["x"]), float(mom["y"])
    vx = float(mom["x2"] - mom["x"] ** 2)
    vy = float(mom["y2"] - mom["y"] ** 2)
    if vx <= 0 or vy <= 0:
        return [float(v) for v in independent_recon(p)]
    sx, sy = math.sqrt(vx), math.sqrt(vy)
    rho = float(mom["xy"] - mom["x"] * mom["y"]) / (sx * sy)
    rho = max(-0.999, min(0.999, rho))
    bounds = [-math.inf, -0.5, 0.5, math.inf]
    cdf = {}
    for i, bx in enumerate(bounds):
        for j, by in enumerate(bounds):
            cdf[i, j] = _bvn_cdf((bx - mx) / sx if abs(bx) != math.inf else bx,
                                 (by - my) / sy if abs(by) != math.inf else by,
                                 rho)
    q = []
    for x, y in CELLS:
        i, j = x + 1, y + 1
        q.append(max(0.0, cdf[i + 1, j + 1] - cdf[i, j + 1]
                     - cdf[i + 1, j] + cdf[i, j]))
    total = sum(q)
    return [v / total for v in q]


# --------------------------------------------------------------- float simplex

def _solve_float(A, b):
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-14:
            return None
        M[c], M[piv] = M[piv], M[c]
        d = M[c][c]
        M[c] = [v / d for v in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0.0:
                f = M[r][c]
                M[r] = [v - f * w for v, w in zip(M[r], M[c])]
    return [M[i][-1] for i in range(n)]


def simplex_max(c, A, b, eps=1e-10):
    """Maximise c.x subject to A x <= b, x >= 0 (CLRS dictionary simplex,
    Bland-style smallest-index choices).  Returns (value, x) or
    (None, None) if infeasible, (inf, None) if unbounded."""
    n = len(c)
    m = len(A)
    # ids: 0..n-1 original, n..n+m-1 slack, n+m auxiliary
    nonbasic = list(range(n))
    basic = [n + i for i in range(m)]
    mat = [[float(A[i][j]) for j in range(n)] for i in range(m)]
    rhs = [float(v) for v in b]
    obj = [float(v) for v in c]
    val = 0.0

    def pivot(l, e):
        nonlocal val
        ale = mat[l][e]
        be = rhs[l] / ale
        new_row = [mat[l][j] / ale if j != e else 1.0 / ale
                   for j in range(len(nonbasic))]
        for i in range(m):
            if i == l:
                continue
            aie = mat[i][e]
            if aie != 0.0:
                rhs[i] -= aie * be
                mat[i] = [mat[i][j] - aie * new_row[j] if j != e
                          else -aie / ale for j in range(len(nonbasic))]
        ce = obj[e]
        val += ce * be
        obj[:] = [obj[j] - ce * new_row[j] if j != e else -ce / ale
                  for j in range(len(nonbasic))]
        mat[l] = new_row
        rhs[l] = be
        basic[l], nonbasic[e] = nonbasic[e], basic[l]

    def run():
        while True:
            entering = [j for j in range(len(nonbasic)) if obj[j] > eps]
            if not entering:
                return True
            e = min(entering, key=lambda j: nonbasic[j])
            cand = [(rhs[i] / mat[i][e], basic[i], i) for i in range(m)
                    if mat[i][e] > eps]
            if not cand:
                return False  # unbounded
            _, _, l = min(cand)
            pivot(l, e)

    if min(rhs) < -eps:
        aux = n + m
        for row in mat:
            row.append(-1.0)
        nonbasic.append(aux)
        saved_obj, saved_val = obj[:], val
        obj = [0.0] * n + [-1.0]
        val = 0.0
        l = min(range(m), key=lambda i: rhs[i])
        pivot(l, len(nonbasic) - 1)
        run()
        if val < -1e-8:
            return None, None  # infeasible
        if aux in basic:
            l = basic.index(aux)
            e = next(j for j in range(len(nonbasic))
                     if abs(mat[l][j]) > eps)
            pivot(l, e)
        e = nonbasic.index(aux)
        for row in mat:
            del row[e]
        del nonbasic[e]
        # restore original objective in terms of current nonbasics
        obj = [0.0] * len(nonbasic)
        val = 0.0
        for j, vid in enumerate(nonbasic):
            if vid < n:
                obj[j] += saved_obj[vid]
        for i, vid in enumerate(basic):
            if vid < n and saved_obj[vid] != 0.0:
                val += saved_obj[vid] * rhs[i]
                for j in range(len(nonbasic)):
                    obj[j] -= saved_obj[vid] * mat[i][j]
    if not run():
        return math.inf, None
    x = [0.0] * n
    for i, vid in enumerate(basic):
        if vid < n:
            x[vid] = rhs[i]
    return val, x


def lp_interval_float(cells, tau, eq_rows, eq_rhs, ineq_rows=(), ineq_rhs=()):
    """[min, max] of tau.p over p>=0 with equality/inequality rows (float)."""
    A, b = [], []
    for row, rhs in zip(eq_rows, eq_rhs):
        A.append(list(row)); b.append(rhs)
        A.append([-v for v in row]); b.append(-rhs)
    for row, rhs in zip(ineq_rows, ineq_rhs):
        A.append(list(row)); b.append(rhs)
    hi, _ = simplex_max(list(tau), A, b)
    neg, _ = simplex_max([-v for v in tau], A, b)
    if hi is None or neg is None:
        return None
    return -neg, hi


# ------------------------------------------------------------------ census

def random_distribution(rng, style="sparse"):
    if style == "sparse":
        w = [rng.randint(0, 20) for _ in CELLS]
    elif style == "smooth":
        w = [rng.randint(5, 25) for _ in CELLS]
    elif style == "mixture":
        # mixture of two product distributions with opposite tilts
        w = [0] * len(CELLS)
        for _ in range(2):
            ax = [rng.randint(1, 9) for _ in VALUES]
            ay = [rng.randint(1, 9) for _ in VALUES]
            weight = rng.randint(1, 9)
            for i, (x, y) in enumerate(CELLS):
                w[i] += weight * ax[x + 1] * ay[y + 1]
    else:
        raise ValueError(style)
    total = sum(w)
    return [F(v, total) for v in w]


def census(n=200, seed=20261224):
    rng = random.Random(seed)
    styles = ["sparse", "smooth", "mixture"]
    return [random_distribution(rng, styles[i % 3]) for i in range(n)]


def comonotonic_coupling(px, py, reverse=False):
    """Joint with given marginals maximising (or minimising) E[XY]:
    quantile-interval overlap, exact Fractions."""
    def intervals(marg, flip):
        vals = list(VALUES)
        if flip:
            vals = vals[::-1]
        out, acc = [], F(0)
        for v in vals:
            out.append((v, acc, acc + marg[v]))
            acc += marg[v]
        return out
    ix = intervals(px, False)
    iy = intervals(py, reverse)
    p = [F(0)] * len(CELLS)
    for x, a0, a1 in ix:
        for y, b0, b1 in iy:
            overlap = min(a1, b1) - max(a0, b0)
            if overlap > 0:
                p[CELLS.index((x, y))] += overlap
    return p


def correlation(p):
    mom = moments(p)
    vx = float(mom["x2"] - mom["x"] ** 2)
    vy = float(mom["y2"] - mom["y"] ** 2)
    if vx <= 0 or vy <= 0:
        return 0.0
    return float(mom["xy"] - mom["x"] * mom["y"]) / math.sqrt(vx * vy)


def gaussian_copula_recon(p):
    """Gaussian-copula reconstruction matching marginals and E[XY].

    Thresholds are the exact marginal quantiles, so both marginals are
    reproduced exactly; the copula correlation is bisected until E[XY]
    matches the published value.  Returns (q, rho) as floats.  Unlike
    naive discretisation of a bivariate normal, every published moment
    is matched -- and reconstruction error remains anyway.
    """
    from statistics import NormalDist
    nd = NormalDist()
    px, py = marginals(p)
    target_xy = float(moments(p)["xy"])

    def thresholds(marg):
        out = []
        acc = 0.0
        for v in VALUES[:-1]:
            acc += float(marg[v])
            out.append(nd.inv_cdf(min(max(acc, 1e-12), 1 - 1e-12))
                       if 0.0 < acc < 1.0 else
                       (-math.inf if acc <= 0.0 else math.inf))
        return out

    ax, ay = thresholds(px), thresholds(py)
    cdfx = [0.0, float(px[-1]), float(px[-1] + px[0]), 1.0]
    cdfy = [0.0, float(py[-1]), float(py[-1] + py[0]), 1.0]

    def joint(rho):
        F = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            F[i][3] = cdfx[i]
            F[3][i] = cdfy[i]
        for i in (1, 2):
            for j in (1, 2):
                F[i][j] = _bvn_cdf(ax[i - 1], ay[j - 1], rho)
        q = []
        for x, y in CELLS:
            i, j = x + 1, y + 1
            q.append(max(0.0, F[i + 1][j + 1] - F[i][j + 1]
                         - F[i + 1][j] + F[i][j]))
        total = sum(q)
        return [v / total for v in q]

    def exy(rho):
        q = joint(rho)
        return sum(q[i] * CELLS[i][0] * CELLS[i][1] for i in range(len(CELLS)))

    lo_r, hi_r = -0.999, 0.999
    if exy(lo_r) >= target_xy:
        return joint(lo_r), lo_r
    if exy(hi_r) <= target_xy:
        return joint(hi_r), hi_r
    for _ in range(40):
        mid = 0.5 * (lo_r + hi_r)
        if exy(mid) < target_xy:
            lo_r = mid
        else:
            hi_r = mid
    rho = 0.5 * (lo_r + hi_r)
    return joint(rho), rho
