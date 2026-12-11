# `moon_osqp` Architecture & Numerical Design

## 1. Problem Formulation

`moon_osqp` solves convex quadratic programs of the standard OSQP form:

$$
\begin{aligned}
\min_{x \in \mathbb{R}^n} \quad & \frac{1}{2} x^T P x + q^T x \\
\text{s.t.} \quad & l \le A x \le u
\end{aligned}
$$

where:
- $P \in \mathbb{S}_+^n$ is a symmetric positive semidefinite sparse matrix stored in upper-triangular Compressed Sparse Column (CSC) format;
- $q \in \mathbb{R}^n$ is the linear cost vector;
- $A \in \mathbb{R}^{m \times n}$ is the constraint matrix in CSC format;
- $l, u \in (\mathbb{R} \cup \{-\infty, +\infty\})^m$ define equality ($l_i = u_i$), one-sided inequality, two-sided range, or free ($-\infty, +\infty$) rows.

## 2. Package Hierarchy

```text
moon_osqp/
├── moon.mod                 # Module manifest (Apache-2.0, zero external FFI)
├── PROPOSAL.md              # 1-page competition proposal
├── NOTICE                   # Upstream attribution (osqp/osqp & osqp/qdldl, Apache-2.0)
├── csc/                     # Sparse CSC matrices, COO assembly, RCM graph ordering
├── qdldl/                   # Elimination-tree symbolic & zero-alloc numeric LDL^T + KKT updater
├── types.mbt                # Settings, SolveStatus, Solution, InfeasibilityCertificate
├── scaling.mbt              # Modified Ruiz infinity-norm KKT equilibration
├── solver.mbt               # OSQP ADMM core, adaptive rho, Farkas certificates, warm-starting
├── polish.mbt               # Active-set KKT polishing with iterative refinement
├── certificate.mbt          # Independent KKT optimality & Farkas infeasibility auditor
├── builder.mbt              # Typed ProblemBuilder DSL (variables, expressions, L1/Huber lifting)
├── io/                      # Standard Maros-Meszaros QPS parser/writer & JSON interchange
├── mpc/                     # Receding-horizon Linear MPC controller & closed-loop simulator
├── portfolio/               # Markowitz mean-variance & L1-turnover efficient frontier solver
├── regression/              # Constrained LASSO, monotone spline smoothing & dual kernel SVM
├── cmd/main/                # CLI (`demo`, `bench`, `solve-qps`, `diff-suite`)
└── scripts/                 # Python NumPy/SciPy differential verification harness
```

## 3. Core Algorithmic Pipeline

1. **Modified Ruiz Equilibration (`scaling.mbt`)**:
   Iteratively normalizes rows and columns of the KKT matrix in $\ell_\infty$ norm ($D = \operatorname{diag}(d)$, $E = \operatorname{diag}(e)$) and scales the objective by scalar $c$, reducing condition numbers before factorization.
2. **Quasi-Definite KKT System (`qdldl/`)**:
   Forms the symmetric quasi-definite KKT matrix
   $$K = \begin{bmatrix} \tilde{P} + \sigma I_n & \tilde{A}^T \\ \tilde{A} & -\operatorname{diag}(\rho)^{-1} \end{bmatrix}$$
   with per-constraint step sizes $\rho_i = \rho \cdot 10^3$ on equality constraints ($|u_i - l_i| \le \epsilon_{\text{eq}}$) and $\rho_i = \rho$ on inequalities. Symbolic elimination-tree analysis runs once; $\rho$ rescaling updates only the bottom-right diagonal via precomputed index maps and runs zero-allocation numeric `refactor`.
3. **ADMM Operator Splitting (`solver.mbt`)**:
   - Linear system solve: $K (\tilde{x}^{k+1}, \nu^{k+1}) = (\sigma x^k - \tilde{q}, z^k - \rho^{-1} y^k)$
   - Auxiliary update: $\tilde{z}^{k+1} = z^k + \rho^{-1}(\nu^{k+1} - y^k)$
   - Over-relaxation & box projection:
     $$x^{k+1} = \alpha \tilde{x}^{k+1} + (1 - \alpha) x^k$$
     $$z^{k+1} = \Pi_{[\tilde{l}, \tilde{u}]}\!\left(\alpha \tilde{z}^{k+1} + (1 - \alpha) z^k + \rho^{-1} y^k\right)$$
     $$y^{k+1} = y^k + \rho \odot \left(\alpha \tilde{z}^{k+1} + (1 - \alpha) z^k - z^{k+1}\right)$$
4. **Independent Certificate Verification (`certificate.mbt`)**:
   Every returned `Solution` can be verified against unscaled $(P, q, A, l, u)$ for stationarity $\|P x + q + A^T y\|_\infty$, primal bound satisfaction, complementary slackness, duality gap, or Farkas primal/dual infeasibility inequalities.
5. **Active-Set Solution Polishing (`polish.mbt`)**:
   Identifies active lower and upper constraints at ADMM convergence, builds a reduced equality-constrained quasi-definite linear system with $\delta = 10^{-7}$ stabilization, and applies iterative refinement to push residuals from $10^{-4}$ down to $10^{-9}\text{–}10^{-11}$.
