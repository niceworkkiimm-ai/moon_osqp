///|
/// Numerical threshold treated as unbounded (`+/- infinity`) on constraint bounds.
pub let inf_bound : Double = 1.0e20

///|
/// Minimum allowed step-size parameter `rho`.
pub let rho_min : Double = 1.0e-6

///|
/// Maximum allowed step-size parameter `rho`.
pub let rho_max : Double = 1.0e6

///|
/// Multiplier applied to `rho` for tight equality constraints (`|u_i - l_i| <= eq_tol`).
pub let rho_eq_factor : Double = 1.0e3

///|
/// Bound gap threshold below which `l_i <= (Ax)_i <= u_i` is treated as an equality.
pub let eq_tol : Double = 1.0e-11

///|
/// Configuration parameters for the OSQP ADMM solver.
#derive(Eq, Debug)
pub(all) struct Settings {
  rho : Double
  sigma : Double
  alpha : Double
  max_iter : Int32
  eps_abs : Double
  eps_rel : Double
  eps_prim_inf : Double
  eps_dual_inf : Double
  adaptive_rho : Bool
  adaptive_rho_interval : Int32
  adaptive_rho_tolerance : Double
  scaling_iters : Int32
  polish : Bool
  polish_delta : Double
  polish_refine_iters : Int32
  check_termination : Int32
  warm_start : Bool
}

///|
/// Standard production defaults matching OSQP v0.6 (`rho=0.1`, `sigma=1e-6`,
/// `alpha=1.6`, `eps_abs=eps_rel=1e-5`, 10 Ruiz scaling iterations, polishing on).
pub fn Settings::default() -> Settings {
  {
    rho: 0.1,
    sigma: 1.0e-6,
    alpha: 1.6,
    max_iter: 4000,
    eps_abs: 1.0e-5,
    eps_rel: 1.0e-5,
    eps_prim_inf: 1.0e-4,
    eps_dual_inf: 1.0e-4,
    adaptive_rho: true,
    adaptive_rho_interval: 25,
    adaptive_rho_tolerance: 5.0,
    scaling_iters: 10,
    polish: true,
    polish_delta: 1.0e-7,
    polish_refine_iters: 4,
    check_termination: 25,
    warm_start: true,
  }
}

///|
/// High-accuracy preset (`eps_abs=eps_rel=1e-8`, polishing enabled).
pub fn Settings::high_accuracy() -> Settings {
  {
    ..Settings::default(),
    max_iter: 8000,
    eps_abs: 1.0e-8,
    eps_rel: 1.0e-8,
    eps_prim_inf: 1.0e-6,
    eps_dual_inf: 1.0e-6,
    polish: true,
    polish_refine_iters: 5,
  }
}

///|
/// Solver termination status.
#derive(Eq, Debug)
pub(all) enum SolveStatus {
  Solved
  SolvedInaccurate
  PrimalInfeasible
  PrimalInfeasibleInaccurate
  DualInfeasible
  DualInfeasibleInaccurate
  MaxIterReached
}

///|
/// Independently checkable Farkas-type infeasibility or unboundedness witness.
#derive(Eq, Debug)
pub(all) enum InfeasibilityCertificate {
  /// Dual vector `dy` (length `m`) satisfying `A^T dy approx 0` and
  /// `u^T max(dy, 0) + l^T min(dy, 0) < 0`.
  PrimalCertificate(Array[Double])
  /// Primal recession direction `dx` (length `n`) satisfying `P dx approx 0`,
  /// `q^T dx < 0`, and `A dx` inside the recession cone of `[l, u]`.
  DualCertificate(Array[Double])
}

///|
/// Problem setup and input validation errors.
#derive(Eq, Debug)
pub(all) enum OsqpError {
  InvalidProblemDimension(String)
  InvalidBoundOrder(Int32, Double, Double)
  InvalidSettings(String)
  NotSymmetricMatrix(String)
  NonPositiveSemidefiniteDiagonal(Int32, Double)
  FactorizationFailed(String)
}

///|
/// Standard convex quadratic program:
/// `minimize 0.5 * x^T P x + q^T x` subject to `l <= A x <= u`.
#derive(Eq, Debug)
pub(all) struct QpProblem {
  p : @csc.CscMatrix
  q : Array[Double]
  a : @csc.CscMatrix
  l : Array[Double]
  u : Array[Double]
}

///|
/// Validate and normalize a `QpProblem`, converting symmetric `P` into
/// upper-triangular CSC form if needed.
pub fn QpProblem::new(
  p : @csc.CscMatrix,
  q : Array[Double],
  a : @csc.CscMatrix,
  l : Array[Double],
  u : Array[Double],
) -> Result[QpProblem, OsqpError] {
  let n = q.length()
  let m = l.length()
  if p.nrows != n || p.ncols != n {
    return Err(
      InvalidProblemDimension(
        "P must have dimensions n x n matching q.length()",
      ),
    )
  }
  if a.nrows != m || a.ncols != n || u.length() != m {
    return Err(
      InvalidProblemDimension(
        "A must be m x n and l, u must both have length m",
      ),
    )
  }
  for i in 0..<m {
    if l[i] > u[i] + 1.0e-14 {
      return Err(InvalidBoundOrder(i, l[i], u[i]))
    }
  }
  let p_upper = match p.to_upper_triangular() {
    Ok(pu) => pu
    Err(_) =>
      return Err(NotSymmetricMatrix("P must be symmetric within tolerance"))
  }
  for j in 0..<n {
    let djj = p_upper.get(j, j)
    if djj < -1.0e-12 {
      return Err(NonPositiveSemidefiniteDiagonal(j, djj))
    }
  }
  Ok({ p: p_upper, q: q.copy(), a: a.clone(), l: l.copy(), u: u.copy(), })
}

///|
/// Iteration and residual telemetry from an OSQP solve.
#derive(Eq, Debug)
pub(all) struct SolveInfo {
  status : SolveStatus
  iter : Int32
  obj_val : Double
  pri_res : Double
  dua_res : Double
  rho_estimate : Double
  rho_updates : Int32
  polished : Bool
}

///|
/// Complete unscaled primal-dual solution and optional infeasibility witness.
#derive(Eq, Debug)
pub(all) struct Solution {
  x : Array[Double]
  y : Array[Double]
  z : Array[Double]
  info : SolveInfo
  certificate : InfeasibilityCertificate?
}
