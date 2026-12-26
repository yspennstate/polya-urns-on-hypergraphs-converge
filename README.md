# Pólya urns on finite hypergraphs converge almost surely

Yitzchak Shmalo, December 2026.

DOI: https://doi.org/10.5281/zenodo.25175387

In the Pólya urn on a finite hypergraph, every vertex holds a bin of balls, and at each step every hyperedge adds one
ball to one of its vertices, chosen with probability proportional to the current numbers of balls. Alves, Barros and
Lima (arXiv:2310.00159, Nonlinearity 38 (2025)) conjectured that the vector of proportions converges almost surely on
every finite hypergraph, and proved it when the incidence matrix is injective on the tangent space of the simplex and
on the event that the limit set avoids the boundary. The paper proves the conjecture. The limit lies in the relative
interior of the polytope of maximizers of their Lyapunov function, the logarithm of each count grows like an explicit
exponent times the logarithm of the number of steps, and the limit lies on the boundary of the simplex with
probability 0 or 1. The proof uses a conservation law for the logarithms of the counts in the directions of the kernel
of the incidence matrix; for the graph urn in continuous time this is the charge of Holmes and Kleptsyn, used in the
author's earlier paper (doi:10.5281/zenodo.24384466).

## Files

- `main.tex`, [`main.pdf`](main.pdf): the paper.
- `code/urn_check.py`: simulates the urn on two small hypergraphs, certifies the maximizers in exact arithmetic, and
  checks the conservation law and the growth exponents; output in `code/urn_check_out.txt`. Python 3 with numpy.

## License

Text: CC BY 4.0. Code: MIT.
