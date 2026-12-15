#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Independent Differential Verification Harness for `moon_osqp` against NumPy & SciPy.

Executes `moon run cmd/main -- diff-json` (25 canonical, Maros-Meszaros QPS,
rank-deficient, ill-conditioned, infeasible/unbounded, and randomized QPs) and
independently cross-checks every solution & Farkas certificate using NumPy + SciPy SLSQP.
"""

from __future__ import print_function
import json
import os
import shutil
import subprocess
import sys
import numpy as np
from scipy.optimize import minimize

INF_BOUND = 1.0e19


def find_moon_binary():
    found = shutil.which("moon")
    if found:
        return found
    home = os.path.expanduser("~")
    win_cand = os.path.join(home, ".moon", "bin", "moon.exe")
    if os.path.isfile(win_cand):
        return win_cand
    unix_cand = os.path.join(home, ".moon", "bin", "moon")
    if os.path.isfile(unix_cand):
        return unix_cand
    raise RuntimeError("Could not locate `moon` executable on PATH or ~/.moon/bin")


def solve_reference_scipy(P, q, A, l, u):
    n = len(q)
    m = len(l)

    def obj(x):
        return 0.5 * float(x.dot(P.dot(x))) + float(q.dot(x))

    def jac(x):
        return P.dot(x) + q

    constraints = []
    for i in range(m):
        ai = A[i, :].copy()
        li = l[i]
        ui = u[i]
        if li > -INF_BOUND and ui < INF_BOUND and abs(ui - li) <= 1e-11:
            target = 0.5 * (li + ui)
            constraints.append({
                "type": "eq",
                "fun": lambda x, a=ai, b=target: float(a.dot(x) - b),
                "jac": lambda x, a=ai: a,
            })
        else:
            if li > -INF_BOUND:
                constraints.append({
                    "type": "ineq",
                    "fun": lambda x, a=ai, b=li: float(a.dot(x) - b),
                    "jac": lambda x, a=ai: a,
                })
            if ui < INF_BOUND:
                constraints.append({
                    "type": "ineq",
                    "fun": lambda x, a=ai, b=ui: float(b - a.dot(x)),
                    "jac": lambda x, a=ai: -a,
                })

    best_res = None
    rng = np.random.RandomState(42)
    starts = [np.zeros(n), rng.uniform(-0.5, 0.5, size=n)]
    for x0 in starts:
        res = minimize(
            obj,
            x0,
            jac=jac,
            method="SLSQP",
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        # Check actual feasibility
        ax = A.dot(res.x) if m > 0 else np.zeros(0)
        viol = 0.0
        for i in range(m):
            if l[i] > -INF_BOUND:
                viol = max(viol, l[i] - ax[i])
            if u[i] < INF_BOUND:
                viol = max(viol, ax[i] - u[i])
        if viol <= 1e-5:
            if best_res is None or res.fun < best_res.fun:
                best_res = res
    return best_res


def min_feasibility_violation_scipy(A, l, u):
    m, n = A.shape
    # Variables: [x (n), s (1)] where s >= 0 and l - s <= A x <= u + s
    def obj(z):
        return z[n]

    def jac(z):
        g = np.zeros(n + 1)
        g[n] = 1.0
        return g

    cons = [{"type": "ineq", "fun": lambda z: z[n]}]
    for i in range(m):
        ai = A[i, :].copy()
        if l[i] > -INF_BOUND:
            cons.append({
                "type": "ineq",
                "fun": lambda z, a=ai, b=l[i]: float(a.dot(z[:n]) + z[n] - b),
            })
        if u[i] < INF_BOUND:
            cons.append({
                "type": "ineq",
                "fun": lambda z, a=ai, b=u[i]: float(b + z[n] - a.dot(z[:n])),
            })
    z0 = np.zeros(n + 1)
    z0[n] = 10.0
    res = minimize(obj, z0, jac=jac, method="SLSQP", constraints=cons, options={"ftol": 1e-10, "maxiter": 500})
    return float(res.fun)


def verify_nlp_case(rec):
    name = rec["name"]
    kind = rec["kind"]
    x_mbt = np.array(rec["x"], dtype=float)
    obj_mbt = float(rec["obj_val"])
    assert rec["kkt_stationarity"] <= 1e-4 and rec["max_feas_violation"] <= 1e-5, (
        "{}: NLP KKT/feasibility residual too high".format(name)
    )

    if kind == "nlp_rosenbrock_disk":
        res = minimize(
            lambda x: (1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2,
            np.array([-0.5, 0.5]),
            method="SLSQP",
            constraints=[{"type": "ineq", "fun": lambda x: 1.5 - (x[0] ** 2 + x[1] ** 2)}],
            options={"ftol": 1e-12, "maxiter": 500},
        )
    elif kind == "nlp_hs71":
        res = minimize(
            lambda x: x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2],
            np.array([1.0, 5.0, 5.0, 1.0]),
            method="SLSQP",
            bounds=[(1.0, 5.0)] * 4,
            constraints=[
                {"type": "ineq", "fun": lambda x: x[0] * x[1] * x[2] * x[3] - 25.0},
                {"type": "eq", "fun": lambda x: float(np.sum(x ** 2) - 40.0)},
            ],
            options={"ftol": 1e-12, "maxiter": 500},
        )
    else:
        raise AssertionError("Unknown NLP kind: {}".format(kind))

    rel_obj_err = abs(obj_mbt - float(res.fun)) / (1.0 + abs(float(res.fun)))
    x_diff = float(np.max(np.abs(x_mbt - res.x)))
    assert rel_obj_err <= 1e-5 and x_diff <= 1e-4, (
        "{}: NLP mismatch vs SciPy SLSQP obj_err={} x_diff={}".format(name, rel_obj_err, x_diff)
    )
    return "PASS [sqp_nlp]     obj_err={:.2e}  stat={:.2e}  x_diff={:.2e}".format(
        rel_obj_err, float(rec["kkt_stationarity"]), x_diff
    )


def verify_case(rec):
    if "kind" in rec and rec["kind"].startswith("nlp_"):
        return verify_nlp_case(rec)
    name = rec["name"]
    n = rec["n"]
    m = rec["m"]
    P = np.array(rec["P"], dtype=float).reshape((n, n))
    q = np.array(rec["q"], dtype=float)
    A = np.array(rec["A"], dtype=float).reshape((m, n)) if m > 0 else np.zeros((0, n))
    l = np.array(rec["l"], dtype=float)
    u = np.array(rec["u"], dtype=float)
    status = rec["status"]

    if status in ("solved", "solved_inaccurate"):
        x_mbt = np.array(rec["x"], dtype=float)
        y_mbt = np.array(rec["y"], dtype=float)
        obj_mbt = float(rec["obj_val"])

        # 1. Independent NumPy KKT audit
        ax = A.dot(x_mbt) if m > 0 else np.zeros(0)
        pri_viol = 0.0
        for i in range(m):
            if l[i] > -INF_BOUND:
                pri_viol = max(pri_viol, float(l[i] - ax[i]))
            if u[i] < INF_BOUND:
                pri_viol = max(pri_viol, float(ax[i] - u[i]))
        aty = A.T.dot(y_mbt) if m > 0 else np.zeros(n)
        stat_res = float(np.max(np.abs(P.dot(x_mbt) + q + aty)))
        scale_d = 1.0 + max(
            float(np.max(np.abs(q))),
            float(np.max(np.abs(P.dot(x_mbt)))),
            float(np.max(np.abs(aty))),
        )
        assert pri_viol <= 1e-4 * (1.0 + (float(np.max(np.abs(ax))) if m > 0 else 0.0)), (
            "{}: primal violation too large: {}".format(name, pri_viol)
        )
        assert stat_res <= 1e-4 * scale_d, (
            "{}: stationarity residual too large: {} (scale {})".format(name, stat_res, scale_d)
        )

        # 2. Differential comparison against SciPy SLSQP
        ref = solve_reference_scipy(P, q, A, l, u)
        assert ref is not None, "{}: SciPy failed to find a feasible reference solution".format(name)
        obj_scipy = float(ref.fun)
        rel_obj_err = abs(obj_mbt - obj_scipy) / (1.0 + abs(obj_scipy))
        assert rel_obj_err <= 1e-4, (
            "{}: objective mismatch moon_osqp={} vs scipy={} (rel_err={})".format(
                name, obj_mbt, obj_scipy, rel_obj_err
            )
        )

        min_eig = float(np.min(np.linalg.eigvalsh(P)))
        x_diff = float(np.max(np.abs(x_mbt - ref.x)))
        if min_eig > 1e-3:
            assert x_diff <= 2e-3, (
                "{}: primal x mismatch ||x_mbt - x_scipy||_inf = {}".format(name, x_diff)
            )
        return "PASS [solved]      obj_err={:.2e}  stat={:.2e}  x_diff={:.2e}".format(
            rel_obj_err, stat_res, x_diff
        )

    elif "primal_infeasible" in status:
        dy = np.array(rec["certificate"], dtype=float)
        norm_dy = float(np.max(np.abs(dy)))
        assert norm_dy > 1e-12, "{}: zero certificate".format(name)
        ker = float(np.max(np.abs(A.T.dot(dy)))) / norm_dy
        support = 0.0
        for i in range(m):
            if dy[i] > 0:
                assert u[i] < INF_BOUND, "{}: positive dy on +inf upper bound".format(name)
                support += u[i] * dy[i]
            elif dy[i] < 0:
                assert l[i] > -INF_BOUND, "{}: negative dy on -inf lower bound".format(name)
                support += l[i] * dy[i]
        support /= norm_dy
        min_slack = min_feasibility_violation_scipy(A, l, u)
        assert ker <= 1e-3 and support < -1e-3 and min_slack > 1e-3, (
            "{}: invalid Farkas primal certificate ker={} support={} scipy_min_slack={}".format(
                name, ker, support, min_slack
            )
        )
        return "PASS [primal_inf]  ||A^T dy||={:.2e}  supp={:.3f}  scipy_slack={:.3f}".format(
            ker, support, min_slack
        )

    elif "dual_infeasible" in status:
        dx = np.array(rec["certificate"], dtype=float)
        norm_dx = float(np.max(np.abs(dx)))
        assert norm_dx > 1e-12, "{}: zero ray".format(name)
        pdx = float(np.max(np.abs(P.dot(dx)))) / norm_dx
        qdx = float(q.dot(dx)) / norm_dx
        adx = A.dot(dx) if m > 0 else np.zeros(0)
        rec_viol = 0.0
        for i in range(m):
            has_l = l[i] > -INF_BOUND
            has_u = u[i] < INF_BOUND
            if has_l and has_u:
                rec_viol = max(rec_viol, abs(float(adx[i])))
            elif has_l:
                rec_viol = max(rec_viol, max(0.0, float(-adx[i])))
            elif has_u:
                rec_viol = max(rec_viol, max(0.0, float(adx[i])))
        rec_viol /= norm_dx
        assert pdx <= 1e-3 and qdx < -1e-3 and rec_viol <= 1e-3, (
            "{}: invalid Farkas dual certificate pdx={} qdx={} rec_viol={}".format(
                name, pdx, qdx, rec_viol
            )
        )
        return "PASS [dual_inf]    ||P dx||={:.2e}  q^T dx={:.3f}  cone_viol={:.2e}".format(
            pdx, qdx, rec_viol
        )

    raise AssertionError("{}: unexpected status {}".format(name, status))


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    moon_bin = find_moon_binary()
    proc = subprocess.Popen(
        [moon_bin, "run", "cmd/main", "--", "diff-json"],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    out_bytes, err_bytes = proc.communicate()
    if proc.returncode != 0:
        sys.stderr.write(err_bytes.decode("utf-8", errors="replace"))
        sys.exit(proc.returncode)

    text = out_bytes.decode("utf-8")
    json_start = text.find("[")
    if json_start < 0:
        raise RuntimeError("No JSON array emitted by `moon run cmd/main -- diff-json`")
    records = json.loads(text[json_start:])

    print("Running NumPy + SciPy SLSQP Differential Verification across {} QPs...".format(len(records)))
    print("-" * 86)
    for idx, rec in enumerate(records, 1):
        msg = verify_case(rec)
        print("[{:02d}/{:02d}] {:<32s} {}".format(idx, len(records), rec["name"], msg))
    print("-" * 86)
    print("ALL {}/{} DIFFERENTIAL TESTS PASSED AGAINST NUMPY & SCIPY!".format(len(records), len(records)))


if __name__ == "__main__":
    main()
