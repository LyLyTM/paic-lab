"""Benchmark tables for paic-lab.  Run: python3 -m benchmarks.bench

All identification intervals on the 3x3 support are exact (Fraction
vertex enumeration); float LP is used only in tables 6-7 and is
cross-checked against the exact enumeration in the tests.
"""

import math
import random
import statistics as st
from fractions import Fraction as F

from paiclab.core import (
    CELLS, INFO_SETS, STANDARD, TAU_NAMES, VALUES, census, clip_renorm,
    comonotonic_coupling, correlation, expectation, feasible_vertices,
    feature_values, gaussian_copula_recon, gaussian_recon,
    identification_interval, independent_recon, linear_recon,
    lp_interval_float, maxent_from_moments, maxent_recon, moments,
    quadratic_projection, tau_span_residual, tau_values,
)

TAUS = {name: tau_values(name) for name in TAU_NAMES}
NONLINEAR = TAU_NAMES[1:]


def fexpect(q, tau):
    return sum(float(q[i]) * float(tau[i]) for i in range(len(CELLS)))


def recons(p):
    lin = linear_recon(p)
    quad = quadratic_projection(p)
    return {
        "independent": independent_recon(p),
        "linear": lin,
        "linear-clip": clip_renorm(lin),
        "maxent": maxent_recon(p)[0],
        "gauss-copula": gaussian_copula_recon(p)[0],
        "gauss-naive": gaussian_recon(p),
        "quad-proj": quad,
        "quad-clip": clip_renorm(quad),
    }


def table1(dist):
    print("== 1. Identification interval width by tau (census %d) ==" % len(dist))
    print("tau        width-mean width-med width-max  |residual|max")
    widths = {name: [] for name in TAU_NAMES}
    for p in dist:
        verts = feasible_vertices(moments(p), STANDARD)
        for name in TAU_NAMES:
            vals = [expectation(v, TAUS[name]) for v in verts]
            widths[name].append(float(max(vals) - min(vals)))
    for name in TAU_NAMES:
        w = widths[name]
        resid = max(abs(v) for v in tau_span_residual(TAUS[name]))
        print("%-10s %10.3f %9.3f %9.3f  %s" % (name, st.mean(w), st.median(w),
                                                max(w), resid))


def table2(dist):
    print("\n== 2. Information ladder: mean width by published moments ==")
    print("info set     affine   x2y  corner   same")
    for info, names in INFO_SETS.items():
        ws = {tn: [] for tn in ("affine", "x2y", "corner", "same")}
        for p in dist:
            verts = feasible_vertices(moments(p, names), names)
            for tn in ws:
                vals = [expectation(v, TAUS[tn]) for v in verts]
                ws[tn].append(float(max(vals) - min(vals)))
        print("%-12s %6.3f %6.3f %7.3f %6.3f" % (info, *[st.mean(ws[tn])
              for tn in ("affine", "x2y", "corner", "same")]))


def collect(dist):
    """Per (distribution, nonlinear tau): true value, interval, estimates."""
    rows = []
    invalid = {"linear": 0, "quad-proj": 0}
    mom_mismatch = {"independent": [], "gauss-naive": [], "maxent": [],
                    "gauss-copula": []}
    for p in dist:
        verts = feasible_vertices(moments(p), STANDARD)
        rec = recons(p)
        for name in invalid:
            if any(v < 0 for v in rec[name]):
                invalid[name] += 1
        target_xy = float(moments(p)["xy"])
        for name in mom_mismatch:
            q = rec[name]
            mom_mismatch[name].append(abs(
                sum(float(q[i]) * CELLS[i][0] * CELLS[i][1]
                    for i in range(9)) - target_xy))
        for tn in NONLINEAR:
            tau = TAUS[tn]
            vals = [expectation(v, tau) for v in verts]
            lo, hi = float(min(vals)), float(max(vals))
            est = {r: fexpect(q, tau) for r, q in rec.items()}
            est["midpoint"] = 0.5 * (lo + hi)
            rows.append((float(expectation(p, tau)), lo, hi, est))
    return rows, invalid, mom_mismatch


def table3(rows, invalid, mom_mismatch, n_dist):
    print("\n== 3. Reconstruction error, nonlinear tau pooled (%d cases) =="
          % len(rows))
    print("method        MAE    max  err>width/2  invalid-dist  |E[XY] mismatch|")
    names = list(rows[0][3].keys())
    for r in names:
        errs = [abs(est[r] - true) for true, lo, hi, est in rows]
        worse = sum(1 for true, lo, hi, est in rows
                    if abs(est[r] - true) > (hi - lo) / 2 + 1e-12)
        inv = ("%d/%d" % (invalid[r], n_dist)) if r in invalid else "-"
        mm = ("%.4f" % st.mean(mom_mismatch[r])) if r in mom_mismatch else "0"
        print("%-13s %.4f %.4f  %5d/%d   %-9s %s" % (r, st.mean(errs),
              max(errs), worse, len(rows), inv, mm))


def table4(rows):
    print("\n== 4. Wrong-sign rate when true effect is shifted to +delta ==")
    print("method        " + "  ".join("d=%.2f" % d
          for d in (0.0, 0.01, 0.02, 0.05, 0.10)))
    for r in rows[0][3]:
        rates = []
        for d in (0.0, 0.01, 0.02, 0.05, 0.10):
            wrong = sum(1 for true, lo, hi, est in rows
                        if est[r] - true < -d)
            rates.append("%6.1f%%" % (100.0 * wrong / len(rows)))
        print("%-13s %s" % (r, "  ".join(rates)))


def table5():
    print("\n== 5. Fixed marginals, coupling strength t (ind -> extreme) ==")
    px = {-1: F(1, 2), 0: F(1, 4), 1: F(1, 4)}
    py = {-1: F(1, 5), 0: F(2, 5), 1: F(2, 5)}
    ind = [px[x] * py[y] for x, y in CELLS]
    for label, extreme in (("comonotonic", comonotonic_coupling(px, py)),
                           ("countermonotonic",
                            comonotonic_coupling(px, py, reverse=True))):
        print(label)
        print("  t    corr  width(x2y) width(corner) err-ind err-lin err-maxent (x2y)")
        for t in (0, F(1, 4), F(1, 2), F(3, 4), F(9, 10), F(1)):
            p = [(1 - t) * ind[i] + t * extreme[i] for i in range(9)]
            tau = TAUS["x2y"]
            lo, hi, _, _ = identification_interval(p, tau)
            lo2, hi2, _, _ = identification_interval(p, TAUS["corner"])
            true = float(expectation(p, tau))
            print("  %-4s %6.3f   %7.3f     %7.3f      %+.3f  %+.3f   %+.3f" % (
                t, correlation(p), float(hi - lo), float(hi2 - lo2),
                float(expectation(independent_recon(p), tau)) - true,
                float(expectation(linear_recon(p), tau)) - true,
                fexpect(maxent_recon(p)[0], tau) - true))


def table6():
    print("\n== 6. Support size (float LP, census 40 each) ==")
    print("values              width(x2y)/range  width(corner)")
    for vals in [(-1, 1), (-1, 0, 1), (F(-3, 2), F(-1, 2), F(1, 2), F(3, 2))]:
        cells = [(x, y) for x in vals for y in vals]
        rng = random.Random(3)
        w1, w2 = [], []
        for _ in range(40):
            w = [rng.randint(1, 20) for _ in cells]
            p = [v / sum(w) for v in w]
            feats = [[1.0] * len(cells),
                     [float(x) for x, y in cells], [float(y) for x, y in cells],
                     [float(x * x) for x, y in cells],
                     [float(y * y) for x, y in cells],
                     [float(x * y) for x, y in cells]]
            rhs = [sum(p[i] * feats[r][i] for i in range(len(cells)))
                   for r in range(6)]
            tau = [float(x * x * y) for x, y in cells]
            iv = lp_interval_float(cells, tau, feats, rhs)
            w1.append(max(0.0, iv[1] - iv[0]) / (max(tau) - min(tau)))
            tau2 = [1.0 if x == max(vals) and y == max(vals) else 0.0
                    for x, y in cells]
            iv2 = lp_interval_float(cells, tau2, feats, rhs)
            w2.append(max(0.0, iv2[1] - iv2[0]))
        print("%-20s %10.3f        %8.3f" % (str([str(v) for v in vals]),
                                             st.mean(w1), st.mean(w2)))


def table7(dist):
    print("\n== 7. Rounded published moments: width(x2y), census %d =="
          % len(dist))
    for dec in (1, 2, 3, None):
        ws = []
        for p in dist:
            mom = moments(p)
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
            tau = [float(t) for t in TAUS["x2y"]]
            iv = lp_interval_float(CELLS, tau, eq, rhs, ineq, irhs)
            ws.append(iv[1] - iv[0])
        label = "exact" if dec is None else "%d decimal(s)" % dec
        print("%-14s mean width %.4f" % (label, st.mean(ws)))


def table8(dist):
    print("\n== 8a. Sampling noise in published moments (maxent, tau=x2y) ==")
    print("target n   MAE total  (exact-moment MAE on same distributions)")
    rng = random.Random(99)
    tau = TAUS["x2y"]
    base = []
    for p in dist:
        base.append(abs(fexpect(maxent_recon(p)[0], tau)
                        - float(expectation(p, tau))))
    for n in (50, 200, 1000, 10000):
        errs = []
        for p in dist:
            weights = [float(v) for v in p]
            for _ in range(10):
                counts = [0] * 9
                for cell in rng.choices(range(9), weights=weights, k=n):
                    counts[cell] += 1
                emp = [F(c, n) for c in counts]
                q, _ = maxent_from_moments(moments(emp))
                errs.append(abs(fexpect(q, tau)
                                - float(expectation(p, tau))))
        print("%8d   %.4f     (%.4f)" % (n, st.mean(errs), st.mean(base)))

    print("\n== 8b. Reconstruction vs outcome-model error (tau=x2y, census %d) =="
          % len(dist))
    print("model err b   RMS recon  RMS model  RMS total  cancellation rate")
    # eta(x,y) = b * (x2y residual direction): a nonlinear model error.
    resid = [float(v) for v in tau_span_residual(tau)]
    scale = math.sqrt(sum(v * v for v in resid) / 9)
    eta = [v / scale for v in resid]
    for b in (0.0, 0.10, 0.25, 0.50):
        recon_e, model_e, total_e, cancel = [], [], [], 0
        for p in dist:
            q = maxent_recon(p)[0]
            r_err = fexpect(q, tau) - float(expectation(p, tau))
            m_err = b * sum(q[i] * eta[i] for i in range(9))
            recon_e.append(r_err); model_e.append(m_err)
            total_e.append(r_err + m_err)
            if abs(r_err + m_err) < abs(r_err):
                cancel += 1
        rms = lambda v: math.sqrt(st.mean([x * x for x in v]))
        print("%11.2f   %8.4f  %9.4f  %9.4f   %5.1f%%" % (
            b, rms(recon_e), rms(model_e), rms(total_e),
            100.0 * cancel / len(dist)))


def main():
    dist = census(200)
    table1(dist)
    table2(dist[:120])
    rows, invalid, mom_mismatch = collect(dist)
    table3(rows, invalid, mom_mismatch, len(dist))
    table4(rows)
    table5()
    table6()
    table7(dist[:60])
    table8(dist[:40])


if __name__ == "__main__":
    main()
