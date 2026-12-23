import math
import unittest
from fractions import Fraction as F

from paiclab.core import (
    CELLS, INFO_SETS, STANDARD, VALUES, census, clip_renorm,
    comonotonic_coupling, correlation, expectation, feasible_vertices,
    feature_values, gaussian_copula_recon, gaussian_recon,
    identification_interval, independent_recon, linear_recon,
    lp_interval_float, marginal_from_moments, marginals, maxent_recon,
    moments, quadratic_projection, simplex_max, tau_span_residual,
    tau_values,
)


def dist_from_weights(w):
    return [F(v, sum(w)) for v in w]


EXAMPLE = dist_from_weights([2, 2, 2, 6, 0, 0, 0, 1, 6])


class TestMomentsAndMarginals(unittest.TestCase):
    def test_marginal_recovery_exact(self):
        for p in census(20):
            px, py = marginals(p)
            for x in VALUES:
                self.assertEqual(px[x], sum(p[CELLS.index((x, y))]
                                             for y in VALUES))
                self.assertEqual(py[x], sum(p[CELLS.index((y, x))]
                                             for y in VALUES))

    def test_marginal_from_moments_roundtrip(self):
        marg = {-1: F(1, 5), 0: F(1, 2), 1: F(3, 10)}
        mean = sum(v * marg[v] for v in VALUES)
        second = sum(v * v * marg[v] for v in VALUES)
        self.assertEqual(marginal_from_moments(mean, second), marg)


class TestIdentification(unittest.TestCase):
    def test_affine_tau_identified_exactly(self):
        tau = tau_values("affine")
        for p in census(15):
            lo, hi, _, _ = identification_interval(p, tau)
            self.assertEqual(lo, hi)
            self.assertEqual(lo, expectation(p, tau))

    def test_interval_contains_truth_and_endpoints_attained(self):
        tau = tau_values("x2y")
        for p in census(15):
            lo, hi, arg_lo, arg_hi = identification_interval(p, tau)
            self.assertLessEqual(lo, expectation(p, tau))
            self.assertLessEqual(expectation(p, tau), hi)
            for arg, bound in ((arg_lo, lo), (arg_hi, hi)):
                self.assertEqual(moments(arg), moments(p))
                self.assertEqual(expectation(arg, tau), bound)
                self.assertTrue(all(v >= 0 for v in arg))
                self.assertLessEqual(sum(1 for v in arg if v > 0), 6)

    def test_nonlinear_tau_not_identified(self):
        # uniform distribution: independent, yet the interval is wide
        p = [F(1, 9)] * 9
        lo, hi, _, _ = identification_interval(p, tau_values("x2y"))
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)
        self.assertEqual(expectation(independent_recon(p),
                                      tau_values("x2y")), 0)

    def test_span_residual_characterisation(self):
        self.assertTrue(all(v == 0 for v in
                            tau_span_residual(tau_values("affine"))))
        for name in ("x2y", "corner", "same", "thresh"):
            resid = tau_span_residual(tau_values(name))
            self.assertTrue(any(v != 0 for v in resid))
            # residual is orthogonal to every moment function
            for feat in STANDARD:
                self.assertEqual(
                    sum(a * b for a, b in zip(resid, feature_values(feat))), 0)

    def test_information_ladder_monotone_and_full_identifies(self):
        tau = tau_values("corner")
        for p in census(8):
            widths = []
            for names in INFO_SETS.values():
                lo, hi, _, _ = identification_interval(p, tau, names)
                widths.append(hi - lo)
            self.assertEqual(widths, sorted(widths, reverse=True))
            self.assertEqual(widths[-1], 0)

    def test_third_moments_identify_x2y_but_not_same(self):
        for p in census(8):
            lo, hi, _, _ = identification_interval(
                p, tau_values("x2y"), INFO_SETS["+third"])
            self.assertEqual(lo, hi)
        widths = []
        for p in census(8):
            lo, hi, _, _ = identification_interval(
                p, tau_values("same"), INFO_SETS["+third"])
            widths.append(hi - lo)
        self.assertTrue(any(w > 0 for w in widths))

    def test_wrong_sign_example(self):
        # True effect 6/19; every reconstruction says ~0, so shifting tau
        # by a constant (true effect +0.02) makes every estimate negative
        # while the identification interval still straddles zero.
        tau = tau_values("x2y")
        self.assertEqual(expectation(EXAMPLE, tau), F(6, 19))
        lo, hi, _, _ = identification_interval(EXAMPLE, tau)
        self.assertEqual((lo, hi), (F(-6, 19), F(6, 19)))
        self.assertEqual(expectation(independent_recon(EXAMPLE), tau), 0)
        self.assertLess(abs(float(expectation(linear_recon(EXAMPLE), tau))),
                        0.01)
        for q in (maxent_recon(EXAMPLE)[0],
                  gaussian_copula_recon(EXAMPLE)[0],
                  gaussian_recon(EXAMPLE)):
            est = sum(q[i] * float(tau[i]) for i in range(9))
            self.assertLess(abs(est), 0.02)


class TestReconstructions(unittest.TestCase):
    def test_independent_matches_marginals_not_correlation(self):
        for p in census(15):
            q = independent_recon(p)
            self.assertEqual(marginals(q), marginals(p))
            mom_q, mom_p = moments(q), moments(p)
            self.assertEqual(mom_q["xy"], mom_p["x"] * mom_p["y"])

    def test_linear_matches_all_moments_exactly(self):
        for p in census(15):
            self.assertEqual(moments(linear_recon(p)), moments(p))

    def test_linear_can_be_invalid_distribution(self):
        px = {-1: F(1, 2), 0: F(1, 4), 1: F(1, 4)}
        py = {-1: F(1, 5), 0: F(2, 5), 1: F(2, 5)}
        ind = [px[x] * py[y] for x, y in CELLS]
        extreme = comonotonic_coupling(px, py)
        p = extreme  # boundary coupling: identified, width 0
        lo, hi, _, _ = identification_interval(p, tau_values("x2y"))
        self.assertEqual(lo, hi)
        q = linear_recon(p)
        self.assertTrue(any(v < 0 for v in q))
        # ... so its estimate falls outside the (degenerate) interval
        self.assertNotEqual(expectation(q, tau_values("x2y")), lo)
        self.assertEqual(sum(ind), 1)

    def test_quadratic_projection_matches_moments(self):
        for p in census(10):
            self.assertEqual(moments(quadratic_projection(p)), moments(p))

    def test_maxent_matches_moments_and_is_distribution(self):
        for p in census(10):
            q, err = maxent_recon(p)
            self.assertLess(err, 1e-9)
            self.assertTrue(all(v > 0 for v in q))
            self.assertAlmostEqual(sum(q), 1.0, places=12)

    def test_gaussian_copula_matches_marginals_and_xy(self):
        for p in census(6):
            q, _rho = gaussian_copula_recon(p)
            self.assertTrue(all(v >= 0 for v in q))
            self.assertAlmostEqual(sum(q), 1.0, places=9)
            exy = sum(q[i] * CELLS[i][0] * CELLS[i][1] for i in range(9))
            self.assertAlmostEqual(exy, float(moments(p)["xy"]), places=7)
            px, _ = marginals(p)
            for x in VALUES:
                got = sum(q[CELLS.index((x, y))] for y in VALUES)
                self.assertAlmostEqual(got, float(px[x]), places=7)

    def test_gaussian_naive_shrinks_variance(self):
        # Discretising a normal at +-0.5 does not reproduce the published
        # variance: it is systematically too small.
        ratios = []
        for p in census(30):
            q = gaussian_recon(p)
            mx = sum(q[i] * CELLS[i][0] for i in range(9))
            ex2 = sum(q[i] * CELLS[i][0] ** 2 for i in range(9))
            mom = moments(p)
            var_p = float(mom["x2"] - mom["x"] ** 2)
            if var_p > 0:
                ratios.append((ex2 - mx * mx) / var_p)
        self.assertLess(sum(ratios) / len(ratios), 0.9)

    def test_moment_matching_estimate_inside_interval(self):
        tau = tau_values("corner")
        for p in census(12):
            lo, hi, _, _ = identification_interval(p, tau)
            q, _ = maxent_recon(p)
            est = sum(q[i] * float(tau[i]) for i in range(9))
            self.assertGreaterEqual(est, float(lo) - 1e-9)
            self.assertLessEqual(est, float(hi) + 1e-9)
            lin = linear_recon(p)
            if all(v >= 0 for v in lin):
                self.assertLessEqual(lo, expectation(lin, tau))
                self.assertLessEqual(expectation(lin, tau), hi)

    def test_midpoint_minimax_guarantee(self):
        tau = tau_values("same")
        for p in census(12):
            lo, hi, _, _ = identification_interval(p, tau)
            mid = (lo + hi) / 2
            self.assertLessEqual(abs(mid - expectation(p, tau)),
                                 (hi - lo) / 2)

    def test_clip_renorm(self):
        q = clip_renorm([F(1, 2), F(-1, 4), F(3, 4)])
        self.assertEqual(q, [F(2, 5), F(0), F(3, 5)])


class TestFloatLP(unittest.TestCase):
    def test_simplex_basic(self):
        val, x = simplex_max([1.0, 1.0], [[1.0, 2.0], [2.0, 1.0]],
                             [4.0, 4.0])
        self.assertAlmostEqual(val, 8.0 / 3.0)
        val, _ = simplex_max([1.0], [[-1.0]], [-2.0])  # x>=2, unbounded
        self.assertEqual(val, math.inf)
        val, _ = simplex_max([1.0], [[1.0], [-1.0]], [1.0, -2.0])
        self.assertIsNone(val)  # infeasible

    def test_float_lp_matches_exact_interval(self):
        tau = tau_values("corner")
        rows = [[float(v) for v in feature_values(n)] for n in STANDARD]
        for p in census(12):
            rhs = [float(moments(p)[n]) for n in STANDARD]
            iv = lp_interval_float(CELLS, [float(t) for t in tau], rows, rhs)
            lo, hi, _, _ = identification_interval(p, tau)
            self.assertAlmostEqual(iv[0], float(lo), places=8)
            self.assertAlmostEqual(iv[1], float(hi), places=8)

    def test_binary_support_identified(self):
        vals = (-1, 1)
        cells = [(x, y) for x in vals for y in vals]
        p = [0.1, 0.2, 0.3, 0.4]
        feats = [[1.0] * 4, [float(x) for x, y in cells],
                 [float(y) for x, y in cells],
                 [float(x * x) for x, y in cells],
                 [float(y * y) for x, y in cells],
                 [float(x * y) for x, y in cells]]
        rhs = [sum(p[i] * feats[r][i] for i in range(4)) for r in range(6)]
        tau = [float(x * x * y) for x, y in cells]
        iv = lp_interval_float(cells, tau, feats, rhs)
        self.assertAlmostEqual(iv[0], iv[1], places=9)

    def test_rounded_moments_widen_interval(self):
        p = EXAMPLE
        mom = moments(p)
        tau = [float(t) for t in tau_values("x2y")]
        widths = []
        for dec in (1, 2, None):
            eq = [[float(v) for v in feature_values("1")]]
            rhs = [1.0]
            ineq, irhs = [], []
            for name in ("x", "y", "x2", "y2", "xy"):
                row = [float(v) for v in feature_values(name)]
                v = float(mom[name])
                if dec is None:
                    eq.append(row); rhs.append(v)
                else:
                    r = round(v, dec)
                    half = 0.5 * 10 ** -dec
                    ineq.append(row); irhs.append(r + half)
                    ineq.append([-z for z in row]); irhs.append(-(r - half))
            iv = lp_interval_float(CELLS, tau, eq, rhs, ineq, irhs)
            widths.append(iv[1] - iv[0])
        self.assertGreater(widths[0], widths[1])
        self.assertGreaterEqual(widths[1], widths[2] - 1e-9)


class TestCouplings(unittest.TestCase):
    def test_comonotonic_marginals_and_correlation_order(self):
        px = {-1: F(1, 2), 0: F(1, 4), 1: F(1, 4)}
        py = {-1: F(1, 5), 0: F(2, 5), 1: F(2, 5)}
        com = comonotonic_coupling(px, py)
        counter = comonotonic_coupling(px, py, reverse=True)
        self.assertEqual(marginals(com), (px, py))
        self.assertEqual(marginals(counter), (px, py))
        ind = [px[x] * py[y] for x, y in CELLS]
        self.assertGreater(correlation(com), correlation(ind))
        self.assertLess(correlation(counter), correlation(ind))
        # extreme couplings are identified by the standard moments
        for p in (com, counter):
            lo, hi, _, _ = identification_interval(p, tau_values("corner"))
            self.assertEqual(lo, hi)

    def test_vertices_match_moments(self):
        for p in census(6):
            for v in feasible_vertices(moments(p), STANDARD):
                self.assertEqual(moments(v), moments(p))
                self.assertEqual(sum(v), 1)


if __name__ == "__main__":
    unittest.main()
