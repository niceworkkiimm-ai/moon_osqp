///|
/// Independent mathematical audit report for a primal-dual optimal QP candidate
/// `(x, y)` evaluated directly on the original unscaled `(P, q, A, l, u)`.
#derive(Eq, Debug)
pub(all) struct KktAuditReport {
  valid : Bool
  primal_violation : Double
  stationarity_residual : Double
  complementarity_residual : Double
  dual_sign_violation : Double
  primal_objective : Double
  dual_objective : Double
  duality_gap : Double
}

///|
/// Independent mathematical audit report for a Farkas primal/dual infeasibility
/// certificate evaluated directly on the original unscaled `(P, q, A, l, u)`.
#derive(Eq, Debug)
pub(all) struct CertificateAuditReport {
  valid : Bool
  kind : String
  norm_inf : Double
  kernel_residual : Double
  directional_margin : Double
  recession_violation : Double
}

///|
/// Independently audit KKT optimality conditions on unscaled `(P, q, A, l, u)`
/// without trusting any internal workspace or scaling state:
///
/// 1. Primal bound feasibility: `l <= A x <= u`
/// 2. Dual stationarity: `||P x + q + A^T y||_inf <= tol`
/// 3. Dual normal-cone sign feasibility on one-sided bounds
/// 4. Complementary slackness & primal-dual Lagrangian duality gap
pub fn verify_kkt(
  prob : QpProblem,
  x : Array[Double],
  y : Array[Double],
  tol~ : Double = 1.0e-3,
) -> KktAuditReport {
  let n = prob.q.length()
  let m = prob.l.length()
  if x.length() != n || y.length() != m {
    return {
      valid: false,
      primal_violation: 1.0e30,
      stationarity_residual: 1.0e30,
      complementarity_residual: 1.0e30,
      dual_sign_violation: 1.0e30,
      primal_objective: 0.0,
      dual_objective: 0.0,
      duality_gap: 1.0e30,
    }
  }

  let ax = prob.a.matvec_alloc(x)
  let mut pri_viol = 0.0
  let mut dual_sign_viol = 0.0
  let mut comp_res = 0.0
  let mut support_term = 0.0

  for i in 0..<m {
    let axi = ax[i]
    let li = prob.l[i]
    let ui = prob.u[i]
    let yi = y[i]

    if li > -inf_bound && li - axi > pri_viol {
      pri_viol = li - axi
    }
    if ui < inf_bound && axi - ui > pri_viol {
      pri_viol = axi - ui
    }

    // Normal cone of [l_i, u_i]:
    // If u_i == +inf, y_i cannot be > 0; if l_i == -inf, y_i cannot be < 0
    if ui >= inf_bound && yi > dual_sign_viol {
      dual_sign_viol = yi
    }
    if li <= -inf_bound && -yi > dual_sign_viol {
      dual_sign_viol = -yi
    }

    // Complementary slackness:
    // y_i > 0 => u_i - (Ax)_i == 0; y_i < 0 => (Ax)_i - l_i == 0
    if yi > 0.0 && ui < inf_bound {
      let c = (ui - axi).abs() * yi
      if c > comp_res {
        comp_res = c
      }
      support_term = support_term + ui * yi
    } else if yi < 0.0 && li > -inf_bound {
      let c = (axi - li).abs() * -yi
      if c > comp_res {
        comp_res = c
      }
      support_term = support_term + li * yi
    }
  }

  let px = prob.p.sym_upper_matvec_alloc(x)
  let aty = prob.a.tmatvec_alloc(y)
  let mut stat_res = 0.0
  let mut qtx = 0.0
  let mut q_norm = 0.0
  let mut px_norm = 0.0
  let mut aty_norm = 0.0

  for j in 0..<n {
    qtx = qtx + prob.q[j] * x[j]
    let r = (px[j] + prob.q[j] + aty[j]).abs()
    if r > stat_res {
      stat_res = r
    }
    if prob.q[j].abs() > q_norm {
      q_norm = prob.q[j].abs()
    }
    if px[j].abs() > px_norm {
      px_norm = px[j].abs()
    }
    if aty[j].abs() > aty_norm {
      aty_norm = aty[j].abs()
    }
  }

  let xpx = prob.p.quad_form_sym_upper(x)
  let primal_obj = 0.5 * xpx + qtx
  // Wolfe dual objective when P x + q + A^T y = 0:
  // D(x, y) = -0.5 * x^T P x - u^T max(y, 0) - l^T min(y, 0)
  let dual_obj = -0.5 * xpx - support_term
  let duality_gap = (primal_obj - dual_obj).abs()

  let scale_d = 1.0 +
    (if q_norm > px_norm {
      if q_norm > aty_norm {
        q_norm
      } else {
        aty_norm
      }
    } else if px_norm > aty_norm {
      px_norm
    } else {
      aty_norm
    })
  let mut ax_norm = 1.0
  for i in 0..<m {
    if ax[i].abs() > ax_norm {
      ax_norm = ax[i].abs()
    }
  }
  let scale_obj = 1.0 + primal_obj.abs()

  let valid = pri_viol <= tol * (1.0 + ax_norm) &&
    stat_res <= tol * scale_d &&
    dual_sign_viol <= tol * scale_d &&
    duality_gap <= tol * 10.0 * scale_obj

  {
    valid,
    primal_violation: pri_viol,
    stationarity_residual: stat_res,
    complementarity_residual: comp_res,
    dual_sign_violation: dual_sign_viol,
    primal_objective: primal_obj,
    dual_objective: dual_obj,
    duality_gap,
  }
}

///|
/// Independently verify a Farkas primal-infeasibility certificate `dy`:
/// - `||dy||_inf > 0`
/// - `||A^T dy||_inf <= tol * ||dy||_inf`
/// - `dy_i <= tol * ||dy||_inf` whenever `u_i == +inf`, and `dy_i >= -tol * ||dy||_inf` whenever `l_i == -inf`
/// - `u^T max(dy, 0) + l^T min(dy, 0) < -tol * ||dy||_inf`
pub fn verify_primal_certificate(
  prob : QpProblem,
  dy : Array[Double],
  tol~ : Double = 1.0e-3,
) -> CertificateAuditReport {
  let m = prob.l.length()
  if dy.length() != m {
    return {
      valid: false,
      kind: "primal_infeasible",
      norm_inf: 0.0,
      kernel_residual: 1.0e30,
      directional_margin: 1.0e30,
      recession_violation: 1.0e30,
    }
  }
  let mut norm_dy = 0.0
  for v in dy {
    if v.abs() > norm_dy {
      norm_dy = v.abs()
    }
  }
  if norm_dy <= 1.0e-14 {
    return {
      valid: false,
      kind: "primal_infeasible",
      norm_inf: norm_dy,
      kernel_residual: 1.0e30,
      directional_margin: 0.0,
      recession_violation: 0.0,
    }
  }
  let at_dy = prob.a.tmatvec_alloc(dy)
  let mut ker_res = 0.0
  for v in at_dy {
    if v.abs() > ker_res {
      ker_res = v.abs()
    }
  }
  let mut inf_viol = 0.0
  let mut support = 0.0
  for i in 0..<m {
    let yi = dy[i]
    if yi > 0.0 {
      if prob.u[i] >= inf_bound {
        if yi > inf_viol {
          inf_viol = yi
        }
      } else {
        support = support + prob.u[i] * yi
      }
    } else if yi < 0.0 {
      if prob.l[i] <= -inf_bound {
        if -yi > inf_viol {
          inf_viol = -yi
        }
      } else {
        support = support + prob.l[i] * yi
      }
    }
  }
  let valid = ker_res <= tol * norm_dy &&
    inf_viol <= tol * norm_dy &&
    support < -tol * norm_dy
  {
    valid,
    kind: "primal_infeasible",
    norm_inf: norm_dy,
    kernel_residual: ker_res / norm_dy,
    directional_margin: support / norm_dy,
    recession_violation: inf_viol / norm_dy,
  }
}

///|
/// Independently verify a Farkas dual-infeasibility (unbounded objective)
/// recession ray `dx`:
/// - `||dx||_inf > 0`
/// - `||P dx||_inf <= tol * ||dx||_inf`
/// - `q^T dx < -tol * ||dx||_inf`
/// - `A dx` lies in the recession cone of `[l, u]` within `tol * ||dx||_inf`
pub fn verify_dual_certificate(
  prob : QpProblem,
  dx : Array[Double],
  tol~ : Double = 1.0e-3,
) -> CertificateAuditReport {
  let n = prob.q.length()
  let m = prob.l.length()
  if dx.length() != n {
    return {
      valid: false,
      kind: "dual_infeasible",
      norm_inf: 0.0,
      kernel_residual: 1.0e30,
      directional_margin: 1.0e30,
      recession_violation: 1.0e30,
    }
  }
  let mut norm_dx = 0.0
  for v in dx {
    if v.abs() > norm_dx {
      norm_dx = v.abs()
    }
  }
  if norm_dx <= 1.0e-14 {
    return {
      valid: false,
      kind: "dual_infeasible",
      norm_inf: norm_dx,
      kernel_residual: 1.0e30,
      directional_margin: 0.0,
      recession_violation: 0.0,
    }
  }
  let pdx = prob.p.sym_upper_matvec_alloc(dx)
  let mut ker_res = 0.0
  let mut q_dot_dx = 0.0
  for j in 0..<n {
    if pdx[j].abs() > ker_res {
      ker_res = pdx[j].abs()
    }
    q_dot_dx = q_dot_dx + prob.q[j] * dx[j]
  }
  let adx = prob.a.matvec_alloc(dx)
  let mut rec_viol = 0.0
  for i in 0..<m {
    let v = adx[i]
    let has_l = prob.l[i] > -inf_bound
    let has_u = prob.u[i] < inf_bound
    if has_l && has_u {
      if v.abs() > rec_viol {
        rec_viol = v.abs()
      }
    } else if has_l {
      if -v > rec_viol {
        rec_viol = -v
      }
    } else if has_u {
      if v > rec_viol {
        rec_viol = v
      }
    }
  }
  let valid = ker_res <= tol * norm_dx &&
    rec_viol <= tol * norm_dx &&
    q_dot_dx < -tol * norm_dx
  {
    valid,
    kind: "dual_infeasible",
    norm_inf: norm_dx,
    kernel_residual: ker_res / norm_dx,
    directional_margin: q_dot_dx / norm_dx,
    recession_violation: rec_viol / norm_dx,
  }
}
