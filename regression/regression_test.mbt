///|
test "LASSO recovers sparse true support and zeroes out irrelevant features" {
  // True model: y = 2.5 * x0 - 1.5 * x2 (x1 and x3 are pure noise features!)
  let x = [
    1.0, 0.2, 0.0, -0.5, 0.0, -0.8, 1.0, 0.3, 2.0, 0.5, 1.0, -0.2, -1.0, 0.9, 2.0,
    0.1, 1.5, -0.4, -1.0, 0.7, -2.0, 0.1, -1.0, -0.9,
  ]
  let y = [2.5, -1.5, 3.5, -5.5, 5.25, -3.5]
  let fit = match @regression.fit_lasso(x, 6, 4, y, 0.35) {
    Ok(r) => r
    Err(_) => panic()
  }
  assert_true(fit.kkt_valid)
  assert_true(fit.beta[0] > 2.0)
  assert_true(fit.beta[2] < -1.0)
  // Irrelevant noise columns x1 and x3 shrunk to exact zero!
  assert_eq(fit.beta[1], 0.0)
  assert_eq(fit.beta[3], 0.0)
  assert_eq(fit.nonzero_count, 2)
}

///|
test "monotone P-spline smoothing removes non-monotone spikes while preserving trend" {
  let noisy = [0.0, 0.4, 0.15, 0.85, 0.60, 1.35, 1.90, 1.75, 2.50]
  let res = match
    @regression.smooth_monotone_spline(noisy, 2.0, non_decreasing=true) {
    Ok(r) => r
    Err(_) => panic()
  }
  assert_true(res.kkt_valid)
  for i in 0..<(noisy.length() - 1) {
    assert_true(res.smoothed[i + 1] >= res.smoothed[i] - 1.0e-6)
  }
}

///|
test "dual RBF Kernel SVM classifies nonlinearly separable XOR dataset with 100% accuracy" {
  // Classic 2D XOR points (impossible for linear classifier, separable for RBF SVM!)
  let x_xor = [
    -1.0, -1.0, -0.9, -1.1, 1.0, 1.0, 1.1, 0.9, -1.0, 1.0, -1.1, 0.9, 1.0, -1.0,
    0.9, -1.1,
  ]
  let y_xor = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]
  let svm = match
    @regression.train_dual_svm(
      x_xor,
      8,
      2,
      y_xor,
      5.0,
      kernel=@regression.Rbf(1.0),
    ) {
    Ok(m) => m
    Err(_) => panic()
  }
  assert_true(svm.kkt_valid)
  assert_eq(svm.accuracy(x_xor, 8, y_xor), 1.0)
}
