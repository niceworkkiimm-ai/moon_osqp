///|
test "Markowitz efficient frontier exhibits monotone risk-return trade-off and L1 turnover damping" {
  let mu = [0.18, 0.12, 0.08, 0.04]
  let cov = [
    0.090, 0.025, 0.010, 0.002, 0.025, 0.040, 0.008, 0.001, 0.010, 0.008, 0.020,
    0.002, 0.002, 0.001, 0.002, 0.004,
  ]
  let tech_cap : @portfolio.SectorConstraint = {
    name: "TechCap",
    assets: [0, 1],
    min_weight: 0.0,
    max_weight: 0.65,
  }
  let frontier = match
    @portfolio.compute_efficient_frontier(
      mu,
      cov,
      [0.5, 2.0, 8.0, 25.0],
      w_min_scalar=0.0,
      w_max_scalar=0.6,
      sectors=[tech_cap],
    ) {
    Ok(f) => f
    Err(_) => panic()
  }
  assert_eq(frontier.length(), 4)
  for i in 0..<4 {
    let pt = frontier[i]
    assert_true(pt.kkt_valid)
    let sum_w = pt.weights[0] + pt.weights[1] + pt.weights[2] + pt.weights[3]
    assert_true((sum_w - 1.0).abs() < 1.0e-6)
    assert_true(pt.weights[0] + pt.weights[1] <= 0.65 + 1.0e-5)
    if i > 0 {
      // Increasing risk aversion gamma monotonically lowers variance and expected return
      assert_true(pt.variance <= frontier[i - 1].variance + 1.0e-7)
      assert_true(
        pt.expected_return <= frontier[i - 1].expected_return + 1.0e-7,
      )
    }
  }

  // Verify L1 turnover penalty reduces portfolio rebalancing turnover
  let w_prev = [0.25, 0.25, 0.25, 0.25]
  let no_cost = match
    @portfolio.optimize_portfolio({
      mu,
      cov,
      gamma: 3.0,
      w_prev,
      turnover_penalty: 0.0,
      w_min: [0.0, 0.0, 0.0, 0.0],
      w_max: [1.0, 1.0, 1.0, 1.0],
      budget: 1.0,
      sectors: [],
    }) {
    Ok(a) => a
    Err(_) => panic()
  }
  let with_cost = match
    @portfolio.optimize_portfolio({
      mu,
      cov,
      gamma: 3.0,
      w_prev,
      turnover_penalty: 0.06,
      w_min: [0.0, 0.0, 0.0, 0.0],
      w_max: [1.0, 1.0, 1.0, 1.0],
      budget: 1.0,
      sectors: [],
    }) {
    Ok(a) => a
    Err(_) => panic()
  }
  assert_true(with_cost.kkt_valid)
  assert_true(with_cost.l1_turnover < no_cost.l1_turnover)
}
