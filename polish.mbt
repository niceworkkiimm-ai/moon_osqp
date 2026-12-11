///|
/// Active-set solution polishing (OSQP Section 4):
/// Given converged scaled `(x_tilde, z_tilde, y_tilde)`, identifies active lower
/// and upper rows, solves the reduced equality-constrained KKT system with
/// stabilization `delta` and exact (`delta = 0`) iterative refinement, and
/// returns `Some((x_pol, z_pol, y_pol))` if unscaled residuals strictly improve.
fn polish_scaled_solution(
  p_scaled : @csc.CscMatrix,
  q_scaled : Array[Double],
  a_scaled : @csc.CscMatrix,
  l_scaled : Array[Double],
  u_scaled : Array[Double],
  sc : RuizScaling,
  x_tilde : Array[Double],
  y_tilde : Array[Double],
  base_pri_res : Double,
  base_dua_res : Double,
  delta : Double,
  refine_iters : Int32,
) -> (Array[Double], Array[Double], Array[Double])? {
  let n = p_scaled.ncols
  let m = a_scaled.nrows
  if n == 0 {
    return None
  }

  // Classify active constraints:
  // -1: active lower (z_i = l_i)
  // +1: active upper (z_i = u_i)
  //  0: inactive free
  let active_kind = Array::make(m, 0)
  let active_rows : Array[Int32] = []
  let active_rhs : Array[Double] = []

  for i in 0..<m {
    let li = l_scaled[i]
    let ui = u_scaled[i]
    if li > -inf_bound && ui < inf_bound && (ui - li).abs() <= eq_tol {
      active_kind[i] = 2
      active_rows.push(i)
      active_rhs.push(0.5 * (li + ui))
    } else if y_tilde[i] < 0.0 && li > -inf_bound {
      active_kind[i] = -1
      active_rows.push(i)
      active_rhs.push(li)
    } else if y_tilde[i] > 0.0 && ui < inf_bound {
      active_kind[i] = 1
      active_rows.push(i)
      active_rhs.push(ui)
    }
  }

  let m_red = active_rows.length()
  // Map original row index -> reduced row index (-1 if inactive)
  let row_to_red = Array::make(m, -1)
  for r_idx in 0..<m_red {
    row_to_red[active_rows[r_idx]] = r_idx
  }

  // Extract A_red (m_red x n) in CSC form preserving column sorting
  let a_red_col_ptr = Array::make(n + 1, 0)
  let a_red_row_ind : Array[Int32] = []
  let a_red_values : Array[Double] = []
  for j in 0..<n {
    a_red_col_ptr[j] = a_red_values.length()
    for p in a_scaled.col_ptr[j]..<a_scaled.col_ptr[j + 1] {
      let orig_row = a_scaled.row_ind[p]
      let red_row = row_to_red[orig_row]
      if red_row != -1 {
        a_red_row_ind.push(red_row)
        a_red_values.push(a_scaled.values[p])
      }
    }
  }
  a_red_col_ptr[n] = a_red_values.length()
  let a_red : @csc.CscMatrix = {
    nrows: m_red,
    ncols: n,
    col_ptr: a_red_col_ptr,
    row_ind: a_red_row_ind,
    values: a_red_values,
  }

  // Build regularized reduced KKT system:
  // [ P_scaled + delta * I_n      A_red^T     ] [ x_pol ]   [ -q_scaled  ]
  // [        A_red            -delta * I_mred ] [ y_red ] = [ active_rhs ]
  let rho_inv_red = Array::make(m_red, delta)
  let kkt_red = match
    @qdldl.KktSystem::build(
      p_scaled,
      a_red,
      delta,
      rho_inv_red,
      reg_eps=delta * 0.1,
    ) {
    Ok(sys) => sys
    Err(_) => return None
  }

  let dim_red = n + m_red
  let rhs = Array::make(dim_red, 0.0)
  for j in 0..<n {
    rhs[j] = -q_scaled[j]
  }
  for r_idx in 0..<m_red {
    rhs[n + r_idx] = active_rhs[r_idx]
  }

  let sol = rhs.copy()
  kkt_red.solve_in_place(sol)

  // Iterative refinement against the EXACT unregularized (delta = 0) KKT equations!
  let px_buf = Array::make(n, 0.0)
  let aty_buf = Array::make(n, 0.0)
  let ax_red_buf = Array::make(m_red, 0.0)
  let x_cur = Array::make(n, 0.0)
  let y_red_cur = Array::make(m_red, 0.0)
  let corr = Array::make(dim_red, 0.0)

  for _step in 0..<refine_iters {
    for j in 0..<n {
      x_cur[j] = sol[j]
    }
    for r_idx in 0..<m_red {
      y_red_cur[r_idx] = sol[n + r_idx]
    }
    p_scaled.sym_upper_matvec(x_cur, px_buf)
    a_red.tmatvec(y_red_cur, aty_buf)
    a_red.matvec(x_cur, ax_red_buf)

    for j in 0..<n {
      corr[j] = -q_scaled[j] - px_buf[j] - aty_buf[j]
    }
    for r_idx in 0..<m_red {
      corr[n + r_idx] = active_rhs[r_idx] - ax_red_buf[r_idx]
    }
    kkt_red.solve_in_place(corr)
    for k in 0..<dim_red {
      sol[k] = sol[k] + corr[k]
    }
  }

  let x_pol = Array::make(n, 0.0)
  for j in 0..<n {
    let v = sol[j]
    // Guard against NaN
    if v != v {
      return None
    }
    x_pol[j] = v
  }
  let y_pol = Array::make(m, 0.0)
  for r_idx in 0..<m_red {
    let orig_i = active_rows[r_idx]
    let y_val = sol[n + r_idx]
    if y_val != y_val {
      return None
    }
    // Project dual sign onto normal cone of active bound
    if active_kind[orig_i] == -1 && y_val > 0.0 {
      y_pol[orig_i] = 0.0
    } else if active_kind[orig_i] == 1 && y_val < 0.0 {
      y_pol[orig_i] = 0.0
    } else {
      y_pol[orig_i] = y_val
    }
  }

  let ax_full = a_scaled.matvec_alloc(x_pol)
  let z_pol = Array::make(m, 0.0)
  for i in 0..<m {
    let mut zi = ax_full[i]
    if zi < l_scaled[i] {
      zi = l_scaled[i]
    }
    if zi > u_scaled[i] {
      zi = u_scaled[i]
    }
    z_pol[i] = zi
  }

  // Evaluate unscaled residuals of polished candidate
  let mut pol_pri_res = 0.0
  for i in 0..<m {
    let r = ((ax_full[i] - z_pol[i]) * sc.e_inv[i]).abs()
    if r > pol_pri_res {
      pol_pri_res = r
    }
  }
  let px_pol = p_scaled.sym_upper_matvec_alloc(x_pol)
  let aty_pol = a_scaled.tmatvec_alloc(y_pol)
  let mut pol_dua_res = 0.0
  for j in 0..<n {
    let r = ((px_pol[j] + q_scaled[j] + aty_pol[j]) * sc.c_inv * sc.d_inv[j]).abs()
    if r > pol_dua_res {
      pol_dua_res = r
    }
  }

  let base_max = if base_pri_res > base_dua_res {
    base_pri_res
  } else {
    base_dua_res
  }
  let pol_max = if pol_pri_res > pol_dua_res {
    pol_pri_res
  } else {
    pol_dua_res
  }
  // Accept polished solution if it improves max residual (or reaches < 1e-10)
  let _ = x_tilde
  if pol_max < base_max || pol_max < 1.0e-10 {
    Some((x_pol, z_pol, y_pol))
  } else {
    None
  }
}
