///|
/// Sparse LASSO fit result (`minimize 0.5 * ||X * beta - y||_2^2 + lambda * ||beta||_1`).
#derive(Eq, Debug)
pub(all) struct LassoResult {
  beta : Array[Double]
  mse : Double
  nonzero_count : Int32
  iter : Int32
  kkt_valid : Bool
}

///|
/// Solve LASSO (`0.5 * ||X * beta - y||_2^2 + lambda * ||beta||_1`) using OSQP's
/// sparse auxiliary-residual lifting `r = X * beta - y` so `P` stays diagonal!
pub fn fit_lasso(
  x_row_major : Array[Double],
  n_samples : Int32,
  n_features : Int32,
  y : Array[Double],
  lambda : Double,
  non_negative~ : Bool = false,
  settings~ : @osqp.Settings = @osqp.Settings::high_accuracy(),
) -> Result[LassoResult, @osqp.OsqpError] {
  if n_samples <= 0 ||
    n_features <= 0 ||
    x_row_major.length() != n_samples * n_features ||
    y.length() != n_samples ||
    lambda < 0.0 {
    return Err(
      @osqp.InvalidProblemDimension(
        "fit_lasso dimensions of X (n_samples * n_features) and y (n_samples) mismatch",
      ),
    )
  }

  let b = @osqp.ProblemBuilder::new()
  let lb = if non_negative { 0.0 } else { -@osqp.inf_bound }
  let beta_vars = b.add_vars(n_features, prefix="beta", lower=lb)
  let r_vars = b.add_vars(n_samples, prefix="r")

  // 0.5 * sum_i r_i^2
  b.add_l2_reg(r_vars, 1.0)

  // r_i - X_{i,:} beta == -y_i  (i.e. X_{i,:} beta - r_i == y_i)
  for i in 0..<n_samples {
    let row_weights = Array::make(n_features, 0.0)
    for j in 0..<n_features {
      row_weights[j] = x_row_major[i * n_features + j]
    }
    let x_beta = @osqp.LinExpr::dot(beta_vars, row_weights)
    let _ = b.add_eq(x_beta.sub(@osqp.LinExpr::from_var(r_vars[i])), y[i])
  }

  if lambda > 0.0 {
    for j in 0..<n_features {
      if non_negative {
        b.add_linear_cost(beta_vars[j], lambda)
      } else {
        let _ = b.add_l1_penalty(@osqp.LinExpr::from_var(beta_vars[j]), lambda)
      }
    }
  }

  let (prob, _) = match b.build() {
    Ok(pair) => pair
    Err(e) => return Err(e)
  }
  let ws = match @osqp.Workspace::setup(prob, settings~) {
    Ok(w) => w
    Err(e) => return Err(e)
  }
  let sol = ws.solve()
  let audit = @osqp.verify_kkt(prob, sol.x, sol.y, tol=1.0e-4)

  let beta = Array::make(n_features, 0.0)
  let mut nz = 0
  for j in 0..<n_features {
    let bj = sol.x[beta_vars[j].index]
    beta[j] = if bj.abs() < 1.0e-6 { 0.0 } else { bj }
    if beta[j] != 0.0 {
      nz = nz + 1
    }
  }
  let mut sq_err = 0.0
  for i in 0..<n_samples {
    let mut pred = 0.0
    for j in 0..<n_features {
      pred = pred + x_row_major[i * n_features + j] * beta[j]
    }
    let e = pred - y[i]
    sq_err = sq_err + e * e
  }

  Ok({
    beta,
    mse: sq_err / n_samples.to_double(),
    nonzero_count: nz,
    iter: sol.info.iter,
    kkt_valid: audit.valid,
  })
}

///|
/// Monotone penalized second-difference spline smoothing result.
#derive(Eq, Debug)
pub(all) struct SplineResult {
  smoothed : Array[Double]
  roughness : Double
  iter : Int32
  kkt_valid : Bool
}

///|
/// Denoise a 1D signal via penalized second-difference P-spline smoothing
/// `minimize 0.5 * ||x - signal||_2^2 + 0.5 * smoothness_lambda * ||D_2 x||_2^2`
/// subject to optional monotonicity (`x_0 <= x_1 <= ... <= x_{n-1}`).
pub fn smooth_monotone_spline(
  signal : Array[Double],
  smoothness_lambda : Double,
  non_decreasing~ : Bool = true,
  settings~ : @osqp.Settings = @osqp.Settings::high_accuracy(),
) -> Result[SplineResult, @osqp.OsqpError] {
  let n = signal.length()
  if n == 0 || smoothness_lambda < 0.0 {
    return Err(
      @osqp.InvalidProblemDimension(
        "signal must be non-empty and smoothness_lambda >= 0",
      ),
    )
  }
  let b = @osqp.ProblemBuilder::new()
  let xs = b.add_vars(n, prefix="s")

  for i in 0..<n {
    b.add_squared_expr(
      @osqp.LinExpr::from_var(xs[i]).add_const(-signal[i]),
      weight=1.0,
    )
  }
  if smoothness_lambda > 0.0 && n >= 3 {
    for i in 0..<(n - 2) {
      // x_{i+2} - 2 x_{i+1} + x_i
      let d2 = @osqp.LinExpr::dot([xs[i], xs[i + 1], xs[i + 2]], [
        1.0, -2.0, 1.0,
      ])
      b.add_squared_expr(d2, weight=smoothness_lambda)
    }
  }
  if non_decreasing && n >= 2 {
    for i in 0..<(n - 1) {
      // x_{i+1} - x_i >= 0
      let _ = b.add_ge(
        @osqp.LinExpr::from_var(xs[i + 1]).sub(@osqp.LinExpr::from_var(xs[i])),
        0.0,
      )
    }
  }

  let (prob, _) = match b.build() {
    Ok(pair) => pair
    Err(e) => return Err(e)
  }
  let ws = match @osqp.Workspace::setup(prob, settings~) {
    Ok(w) => w
    Err(e) => return Err(e)
  }
  let sol = ws.solve()
  let audit = @osqp.verify_kkt(prob, sol.x, sol.y, tol=1.0e-4)

  let smoothed = Array::make(n, 0.0)
  for i in 0..<n {
    smoothed[i] = sol.x[xs[i].index]
  }
  let mut rough = 0.0
  if n >= 3 {
    for i in 0..<(n - 2) {
      let d = smoothed[i + 2] - 2.0 * smoothed[i + 1] + smoothed[i]
      rough = rough + d * d
    }
  }
  Ok({
    smoothed,
    roughness: rough,
    iter: sol.info.iter,
    kkt_valid: audit.valid,
  })
}

///|
/// Mercer kernel choice for soft-margin dual Support Vector Machine training.
#derive(Eq, Debug)
pub(all) enum SvmKernel {
  Linear
  Rbf(Double)
}

///|
/// Trained soft-margin dual Support Vector Machine classifier.
#derive(Eq, Debug)
pub(all) struct SvmModel {
  n_samples : Int32
  n_features : Int32
  x_train : Array[Double]
  y_train : Array[Double]
  alphas : Array[Double]
  bias : Double
  kernel : SvmKernel
  support_vector_count : Int32
  kkt_valid : Bool
}

///|
fn eval_kernel(
  kernel : SvmKernel,
  x_a : Array[Double],
  off_a : Int32,
  x_b : Array[Double],
  off_b : Int32,
  dim : Int32,
) -> Double {
  match kernel {
    Linear => {
      let mut dot = 0.0
      for k in 0..<dim {
        dot = dot + x_a[off_a + k] * x_b[off_b + k]
      }
      dot
    }
    Rbf(gamma) => {
      let mut dist2 = 0.0
      for k in 0..<dim {
        let d = x_a[off_a + k] - x_b[off_b + k]
        dist2 = dist2 + d * d
      }
      @math.exp(-gamma * dist2)
    }
  }
}

///|
/// Train a binary (`labels[i] in {-1.0, +1.0}`) soft-margin dual Kernel SVM:
/// `minimize 0.5 * alpha^T (Y K Y) alpha - 1^T alpha`
/// `subject to y^T alpha == 0, 0 <= alpha_i <= c_box`.
pub fn train_dual_svm(
  x_row_major : Array[Double],
  n_samples : Int32,
  n_features : Int32,
  labels : Array[Double],
  c_box : Double,
  kernel~ : SvmKernel = Linear,
  settings~ : @osqp.Settings = @osqp.Settings::high_accuracy(),
) -> Result[SvmModel, @osqp.OsqpError] {
  if n_samples <= 0 ||
    n_features <= 0 ||
    x_row_major.length() != n_samples * n_features ||
    labels.length() != n_samples ||
    c_box <= 0.0 {
    return Err(
      @osqp.InvalidProblemDimension(
        "train_dual_svm invalid dimensions or non-positive c_box",
      ),
    )
  }

  let b = @osqp.ProblemBuilder::new()
  let a_vars = b.add_vars(n_samples, prefix="alpha", lower=0.0, upper=c_box)

  for i in 0..<n_samples {
    let yi = if labels[i] >= 0.0 { 1.0 } else { -1.0 }
    // Tiny nugget 1e-9 on diagonal guarantees numerical PSD under finite precision
    let kii = eval_kernel(
      kernel,
      x_row_major,
      i * n_features,
      x_row_major,
      i * n_features,
      n_features,
    )
    b.add_p_entry(a_vars[i], a_vars[i], yi * yi * kii + 1.0e-9)
    for j in (i + 1)..<n_samples {
      let yj = if labels[j] >= 0.0 { 1.0 } else { -1.0 }
      let kij = eval_kernel(
        kernel,
        x_row_major,
        i * n_features,
        x_row_major,
        j * n_features,
        n_features,
      )
      b.add_p_entry(a_vars[i], a_vars[j], yi * yj * kij)
    }
    b.add_linear_cost(a_vars[i], -1.0)
  }

  let y_clean = Array::make(n_samples, 0.0)
  for i in 0..<n_samples {
    y_clean[i] = if labels[i] >= 0.0 { 1.0 } else { -1.0 }
  }
  let _ = b.add_eq(@osqp.LinExpr::dot(a_vars, y_clean), 0.0)

  let (prob, _) = match b.build() {
    Ok(pair) => pair
    Err(e) => return Err(e)
  }
  let ws = match @osqp.Workspace::setup(prob, settings~) {
    Ok(w) => w
    Err(e) => return Err(e)
  }
  let sol = ws.solve()
  let audit = @osqp.verify_kkt(prob, sol.x, sol.y, tol=1.0e-4)

  let alphas = Array::make(n_samples, 0.0)
  let mut sv_count = 0
  for i in 0..<n_samples {
    let ai = sol.x[a_vars[i].index]
    alphas[i] = if ai < 1.0e-6 { 0.0 } else { ai }
    if alphas[i] > 1.0e-5 {
      sv_count = sv_count + 1
    }
  }

  // Recover bias b by averaging over free margin support vectors (0 < alpha_i < C)
  let mut bias_sum = 0.0
  let mut margin_sv = 0
  for i in 0..<n_samples {
    if alphas[i] > 1.0e-4 && alphas[i] < c_box - 1.0e-4 {
      let mut wx = 0.0
      for j in 0..<n_samples {
        if alphas[j] > 0.0 {
          let kij = eval_kernel(
            kernel,
            x_row_major,
            j * n_features,
            x_row_major,
            i * n_features,
            n_features,
          )
          wx = wx + alphas[j] * y_clean[j] * kij
        }
      }
      bias_sum = bias_sum + (y_clean[i] - wx)
      margin_sv = margin_sv + 1
    }
  }
  let bias = if margin_sv > 0 { bias_sum / margin_sv.to_double() } else { 0.0 }

  Ok({
    n_samples,
    n_features,
    x_train: x_row_major.copy(),
    y_train: y_clean,
    alphas,
    bias,
    kernel,
    support_vector_count: sv_count,
    kkt_valid: audit.valid,
  })
}

///|
/// Compute the signed SVM decision function `sum_i alpha_i y_i K(x_i, x) + b`.
pub fn SvmModel::decision_value(self : SvmModel, x : Array[Double]) -> Double {
  let mut sum = self.bias
  for i in 0..<self.n_samples {
    if self.alphas[i] > 0.0 {
      let k_val = eval_kernel(
        self.kernel,
        self.x_train,
        i * self.n_features,
        x,
        0,
        self.n_features,
      )
      sum = sum + self.alphas[i] * self.y_train[i] * k_val
    }
  }
  sum
}

///|
/// Predict class label `+1.0` or `-1.0` for feature vector `x`.
pub fn SvmModel::predict(self : SvmModel, x : Array[Double]) -> Double {
  if self.decision_value(x) >= 0.0 {
    1.0
  } else {
    -1.0
  }
}

///|
/// Compute classification accuracy in `[0.0, 1.0]` on a row-major dataset.
pub fn SvmModel::accuracy(
  self : SvmModel,
  x_row_major : Array[Double],
  n_samples : Int32,
  labels : Array[Double],
) -> Double {
  let mut correct = 0
  let sample = Array::make(self.n_features, 0.0)
  for i in 0..<n_samples {
    for k in 0..<self.n_features {
      sample[k] = x_row_major[i * self.n_features + k]
    }
    let expected = if labels[i] >= 0.0 { 1.0 } else { -1.0 }
    if self.predict(sample) == expected {
      correct = correct + 1
    }
  }
  correct.to_double() / n_samples.to_double()
}
