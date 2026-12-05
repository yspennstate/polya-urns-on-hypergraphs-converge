# Pólya urns on finite hypergraphs converge almost surely: code

Repository: https://github.com/yspennstate/polya-urns-on-hypergraphs-converge

`urn_check.py` simulates the Pólya urn on a finite hypergraph (the model of Alves, Barros and Lima,
arXiv:2310.00159, Section 1) on two small hypergraphs:

* two triangles sharing an edge, hyperedges {1,2,3} and {2,3,4};
* the path with edges {1,2}, {2,3}, {3,4}.

For each hypergraph it

1. certifies in exact rational arithmetic that a given point `w` of the simplex maximizes the Lyapunov function
   `L(v) = -1 + (1/N) sum_I log v_I` (the condition `q_i <= 1` for all `i`, Lemma 2.1(f) of the paper), and prints
   `sigma = I(H)w` and the exponents `q`;
2. simulates 200 independent copies of the urn for 10^6 steps, starting from one ball per vertex;
3. checks the conservation law `Pi_K log x(n) = Pi_K (log B(0) + e(n))` (Lemma 5.1) to rounding error, and that
   `Pi_K log x(n)` settles down;
4. compares the growth exponents of `B_i(n)` with `q_i`, and `I(H)x(n)` with `sigma`.

Requirements: Python 3 and numpy. It uses one process and one thread:

```
OMP_NUM_THREADS=1 python3 urn_check.py > urn_check_out.txt
```

It runs in about two and a half minutes on one core. `urn_check_out.txt` is the output of one run (seed fixed in the
script).
