///|
/// Minimum scaling factor allowed in Ruiz equilibration.
let min_scaling : Double = 1.0e-4

///|
/// Maximum scaling factor allowed in Ruiz equilibration.
let max_scaling : Double = 1.0e4

///|
/// Diagonal and scalar cost scaling maps `D = diag(d)`, `E = diag(e)`, `c > 0`
/// transforming `(P, q, A, l, u)` into:
/// - `P_tilde = c * D * P * D`
/// - `q_tilde = c * D * q`
/// - `A_tilde = E * A * D`
/// - `l_tilde = E * l`, `u_tilde = E * u`
///
/// Inverse recovery:
/// - `x = D * x_tilde`
/// - `z = E^{-1} * z_tilde`
/// - `y = (1 / c) * E * y_tilde`
pub struct RuizScaling {
  n : Int32
  m : Int32
  d : Array[Double]
  d_inv : Array[Double]
  e : Array[Double]
  e_inv : Array[Double]
  mut c : Double
  mut c_inv : Double
}

///|
/// Identity scaling (`D = I_n`, `E = I_m`, `c = 1.0`).
pub fn RuizScaling::identity(n : Int32, m : Int32) -> RuizScaling {
  {
    n,
    m,
    d: Array::make(n, 1.0),
    d_inv: Array::make(n, 1.0),
    e: Array::make(m, 1.0),
    e_inv: Array::make(m, 1.0),
    c: 1.0,
    c_inv: 1.0,
  }
}

///|
fn clamp_scale(v : Double) -> Double {
  if v < min_scaling {
    min_scaling
  } else if v > max_scaling {
    max_scaling
  } else {
    v
  }
}

///|
/// Equilibrate `(p_scaled, q_scaled, a_scaled, l_scaled, u_scaled)` in-place
/// for `iters` Modified Ruiz iterations and return the accumulated `RuizScaling`.
pub fn equilibrate_in_place(
  p_scaled : @csc.CscMatrix,
  q_scaled : Array[Double],
  a_scaled : @csc.CscMatrix,
  l_scaled : Array[Double],
  u_scaled : Array[Double],
  iters : Int32,
) -> RuizScaling {
  let n = q_scaled.length()
  let m = l_scaled.length()
  let sc = RuizScaling::identity(n, m)
  if iters <= 0 || n == 0 {
    return sc
  }

  let delta_d = Array::make(n, 1.0)
  let delta_e = Array::make(m, 1.0)

  for _step in 0..<iters {
    // 1. KKT column/row equilibration
    let p_col_norms = p_scaled.sym_upper_col_inf_norms()
    let a_col_norms = a_scaled.col_inf_norms()
    for j in 0..<n {
      let col_norm = if p_col_norms[j] > a_col_norms[j] {
        p_col_norms[j]
      } else {
        a_col_norms[j]
      }
      if col_norm > 1.0e-12 {
        delta_d[j] = clamp_scale(1.0 / col_norm.sqrt())
      } else {
        delta_d[j] = 1.0
      }
    }

    let a_row_norms = a_scaled.row_inf_norms()
    for i in 0..<m {
      if a_row_norms[i] > 1.0e-12 {
        delta_e[i] = clamp_scale(1.0 / a_row_norms[i].sqrt())
      } else {
        delta_e[i] = 1.0
      }
    }

    p_scaled.scale_sym_upper_in_place(delta_d)
    for j in 0..<n {
      q_scaled[j] = q_scaled[j] * delta_d[j]
      sc.d[j] = sc.d[j] * delta_d[j]
    }
    a_scaled.scale_rows_cols_in_place(delta_e, delta_d)
    for i in 0..<m {
      if l_scaled[i] > -inf_bound {
        l_scaled[i] = l_scaled[i] * delta_e[i]
      }
      if u_scaled[i] < inf_bound {
        u_scaled[i] = u_scaled[i] * delta_e[i]
      }
      sc.e[i] = sc.e[i] * delta_e[i]
    }

    // 2. Scalar cost normalization
    let p_norms_after = p_scaled.sym_upper_col_inf_norms()
    let mut sum_p_norm = 0.0
    for j in 0..<n {
      sum_p_norm = sum_p_norm + p_norms_after[j]
    }
    let avg_p_norm = sum_p_norm / n.to_double()
    let mut q_inf = 0.0
    for j in 0..<n {
      let a = q_scaled[j].abs()
      if a > q_inf {
        q_inf = a
      }
    }
    let cost_scale_ref = if avg_p_norm > q_inf { avg_p_norm } else { q_inf }
    if cost_scale_ref > 1.0e-12 {
      let delta_c = clamp_scale(1.0 / cost_scale_ref)
      p_scaled.scale_in_place(delta_c)
      for j in 0..<n {
        q_scaled[j] = q_scaled[j] * delta_c
      }
      sc.c = sc.c * delta_c
    }
  }

  // Clamp cumulative factors and populate exact inverses
  for j in 0..<n {
    sc.d_inv[j] = 1.0 / sc.d[j]
  }
  for i in 0..<m {
    sc.e_inv[i] = 1.0 / sc.e[i]
  }
  sc.c_inv = 1.0 / sc.c
  sc
}

///|
/// Unscale primal vector `x = D * x_tilde`.
pub fn RuizScaling::unscale_x(
  self : RuizScaling,
  x_tilde : Array[Double],
) -> Array[Double] {
  let x = Array::make(self.n, 0.0)
  for j in 0..<self.n {
    x[j] = self.d[j] * x_tilde[j]
  }
  x
}

///|
/// Scale primal vector `x_tilde = D^{-1} * x`.
pub fn RuizScaling::scale_x_in_place(
  self : RuizScaling,
  x : Array[Double],
  x_tilde : Array[Double],
) -> Unit {
  for j in 0..<self.n {
    x_tilde[j] = self.d_inv[j] * x[j]
  }
}

///|
/// Unscale slack vector `z = E^{-1} * z_tilde`.
pub fn RuizScaling::unscale_z(
  self : RuizScaling,
  z_tilde : Array[Double],
) -> Array[Double] {
  let z = Array::make(self.m, 0.0)
  for i in 0..<self.m {
    z[i] = self.e_inv[i] * z_tilde[i]
  }
  z
}

///|
/// Unscale dual vector `y = (1 / c) * E * y_tilde`.
pub fn RuizScaling::unscale_y(
  self : RuizScaling,
  y_tilde : Array[Double],
) -> Array[Double] {
  let y = Array::make(self.m, 0.0)
  for i in 0..<self.m {
    y[i] = self.c_inv * self.e[i] * y_tilde[i]
  }
  y
}

///|
/// Scale dual vector `y_tilde = c * E^{-1} * y`.
pub fn RuizScaling::scale_y_in_place(
  self : RuizScaling,
  y : Array[Double],
  y_tilde : Array[Double],
) -> Unit {
  for i in 0..<self.m {
    y_tilde[i] = self.c * self.e_inv[i] * y[i]
  }
}

///|
/// Scale new linear cost `q_tilde = c * D * q`.
pub fn RuizScaling::scale_q_in_place(
  self : RuizScaling,
  q : Array[Double],
  q_tilde : Array[Double],
) -> Unit {
  for j in 0..<self.n {
    q_tilde[j] = self.c * self.d[j] * q[j]
  }
}

///|
/// Scale new constraint bounds `l_tilde = E * l`, `u_tilde = E * u`.
pub fn RuizScaling::scale_bounds_in_place(
  self : RuizScaling,
  l : Array[Double],
  u : Array[Double],
  l_tilde : Array[Double],
  u_tilde : Array[Double],
) -> Unit {
  for i in 0..<self.m {
    l_tilde[i] = if l[i] <= -inf_bound { -inf_bound } else { self.e[i] * l[i] }
    u_tilde[i] = if u[i] >= inf_bound { inf_bound } else { self.e[i] * u[i] }
  }
}
