"""Polya urn on a finite hypergraph: numerical illustration of the main theorem.

Model (Alves, Barros and Lima, arXiv:2310.00159, Section 1): H = (V, E), V = [m], |E| = N.
At each step every hyperedge I adds one ball to one vertex i in I, chosen with probability
B_i(n)/B_I(n); all hyperedges use the counts B(n) before the step, and choose independently.
x(n) = B(n)/(N_0 + nN) is the vector of proportions.

For two small hypergraphs the script
  1. certifies, in exact rational arithmetic, that a given point w of the simplex maximizes
     L(v) = -1 + (1/N) sum_I log v_I (KKT: q_i <= 1 everywhere and q_i = 1 where w_i > 0;
     L is concave, so these conditions are sufficient), and prints sigma = I(H)w and q;
  2. simulates R independent copies of the urn for n_max steps (vectorised over copies);
  3. checks the exact identity  Pi_K log x(n) = Pi_K (log B(0) + e(n)),  where
     e_i(n) = log B_i(n) - log B_i(0) - sum_{k<n} sum_{I ni i} 1/B_I(k),
     and that Pi_K log x(n) settles down (it converges almost surely);
  4. compares the growth exponents of B_i(n) with q_i, and I(H)x(n) with sigma.

numpy only; one process, one thread.  Run:  OMP_NUM_THREADS=1 python3 urn_check.py
Runtime about two and a half minutes on one core.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import time
from fractions import Fraction as Fr
import numpy as np

# Vertices are numbered 1..m in the paper and 0..m-1 here.
CONFIGS = [
    dict(name="two triangles sharing an edge", m=4,
         E=[(0, 1, 2), (1, 2, 3)],
         w=[Fr(0), Fr(1, 2), Fr(1, 2), Fr(0)],
         Vplus=[1, 2]),          # P = {(0, s, 1-s, 0) : 0 <= s <= 1}
    dict(name="path with three edges", m=4,
         E=[(0, 1), (1, 2), (2, 3)],
         w=[Fr(0), Fr(1, 2), Fr(1, 2), Fr(0)],
         Vplus=[1, 2]),          # P = {(0, 1/2, 1/2, 0)}
]
R = 200            # independent copies
N_MAX = 10**6      # steps
CHECK = [10**4, 10**5, 10**6]
SEED = 20261205


def certify(cfg):
    """Exact KKT certificate for the maximizer w; returns sigma and q as floats."""
    m, E, w = cfg["m"], cfg["E"], cfg["w"]
    N = len(E)
    assert sum(w) == 1 and all(t >= 0 for t in w)
    sigma = [sum(w[i] for i in I) for I in E]
    assert all(s > 0 for s in sigma)
    q = [sum(1 / sigma[k] for k, I in enumerate(E) if i in I) / N for i in range(m)]
    assert all(qi <= 1 for qi in q), "KKT fails: some q_i > 1"
    assert all(q[i] == 1 for i in range(m) if w[i] > 0), "KKT fails on supp w"
    return np.array([float(s) for s in sigma]), np.array([float(t) for t in q]), sigma, q


def kernel_K(m, E):
    """Orthonormal basis of K = ker I(H) restricted to {sum x_i = 0}."""
    A = np.zeros((len(E) + 1, m))
    for k, I in enumerate(E):
        A[k, list(I)] = 1.0
    A[-1, :] = 1.0
    _, s, Vt = np.linalg.svd(A)
    rank = int((s > 1e-10).sum())
    return Vt[rank:].T          # m x dim K, orthonormal columns


def simulate(cfg, rng):
    m, E = cfg["m"], cfg["E"]
    N = len(E)
    B = np.ones((R, m), dtype=np.int64)          # B_i(0) = 1
    logB0 = np.log(B.astype(float))
    Lsum = np.zeros((R, m))                      # sum_{k<n} ell_i(k)
    rows = np.arange(R)
    snaps = {}
    for n in range(N_MAX):
        inc = np.zeros((R, m), dtype=np.int64)
        for I in E:
            I = np.asarray(I)
            cum = np.cumsum(B[:, I], axis=1)
            BI = cum[:, -1]
            Lsum[:, I] += (1.0 / BI)[:, None]
            u = rng.random(R) * BI
            choice = (u[:, None] >= cum).sum(axis=1)
            np.add.at(inc, (rows, I[choice]), 1)
        B += inc
        if n + 1 in CHECK:
            logB = np.log(B.astype(float))
            snaps[n + 1] = dict(B=B.copy(), e=logB - logB0 - Lsum,
                                x=B / (B.sum(axis=1, keepdims=True)))
    return snaps, logB0


def report(cfg, rng):
    t0 = time.time()
    m, E = cfg["m"], cfg["E"]
    sig, q, sig_ex, q_ex = certify(cfg)
    Kb = kernel_K(m, E)
    print("=" * 78)
    print(f"{cfg['name']}: m={m}, N={len(E)}, hyperedges (1-based) "
          f"{[tuple(i + 1 for i in I) for I in E]}")
    print(f"  maximizer w = {[str(t) for t in cfg['w']]} certified by KKT (exact)")
    print(f"  sigma = I(H)w = {[str(t) for t in sig_ex]},  q = {[str(t) for t in q_ex]}")
    print(f"  dim K = {Kb.shape[1]}, basis: {np.round(Kb.T, 4).tolist()}")
    snaps, logB0 = simulate(cfg, rng)
    Inc = np.zeros((len(E), m))
    for k, I in enumerate(E):
        Inc[k, list(I)] = 1.0
    proj = lambda y: y @ Kb                       # coordinates of Pi_K y in the basis
    print(f"  R = {R} copies, B(0) = (1,...,1), n_max = {N_MAX}")
    for n in CHECK:
        s = snaps[n]
        err = np.abs(s["x"] @ Inc.T - sig).max(axis=1)
        ident = np.abs(proj(np.log(s["x"])) - proj(logB0 + s["e"])).max()
        print(f"  n={n:>7}: median |I(H)x(n)-sigma|_inf = {np.median(err):.4f};"
              f"  max |Pi_K log x(n) - Pi_K(log B(0)+e(n))| = {ident:.1e}")
    n1, n2 = CHECK[-2], CHECK[-1]
    slope = (np.log(snaps[n2]["B"]) - np.log(snaps[n1]["B"])) / np.log(n2 / n1)
    print(f"  exponents q_i                      : {np.round(q, 4).tolist()}")
    print(f"  slope of log B_i(n), n in [{n1},{n2}] (median): "
          f"{np.round(np.median(slope, axis=0), 4).tolist()}")
    print(f"  log B_i(n)/log n at n={n2} (median)  : "
          f"{np.round(np.median(np.log(snaps[n2]['B']) / np.log(n2), axis=0), 4).tolist()}")
    if Kb.shape[1] > 0:
        p1, p2 = proj(np.log(snaps[n1]["x"])), proj(np.log(snaps[n2]["x"]))
        print(f"  Pi_K log x(n): median |change from n={n1} to n={n2}| = "
              f"{np.median(np.abs(p2 - p1).max(axis=1)):.4f};  "
              f"sd over copies at n={n2} = {np.round(p2.std(axis=0), 3).tolist()}")
    de = np.abs(snaps[n2]["e"] - snaps[n1]["e"]).max(axis=1)
    print(f"  e(n): median |e(n2)-e(n1)|_inf = {np.median(de):.4f}")
    x2 = snaps[n2]["x"]
    print(f"  x(n_max): median {np.round(np.median(x2, axis=0), 4).tolist()}")
    Vp = cfg["Vplus"]
    print(f"  min over copies and i in V_+ of x_i(n_max) = {x2[:, Vp].min():.4f}")
    for i in Vp:
        qs = np.quantile(x2[:, i], [0.05, 0.25, 0.5, 0.75, 0.95])
        print(f"    x_{i + 1}(n_max) quantiles 5/25/50/75/95%: {np.round(qs, 3).tolist()}")
    print(f"  time {time.time() - t0:.1f} s")


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    for cfg in CONFIGS:
        report(cfg, rng)
