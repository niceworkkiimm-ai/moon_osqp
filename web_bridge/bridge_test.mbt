///|
test "web_bridge JSON endpoints produce valid KKT-verified payloads" {
  let mpc_js = @web_bridge.solve_mpc_playground(1.5, 12, 1.5, 0.8, 10.0, 0.1)
  assert_true(mpc_js.contains("\"ok\": true"))
  assert_true(mpc_js.contains("\"all_kkt_valid\": true"))

  let port_js = @web_bridge.solve_portfolio_playground(0.01, 0.65, 0.5, 1.0)
  assert_true(port_js.contains("\"ok\": true"))
  assert_true(port_js.contains("\"kkt_valid\": true"))

  let sqp_js = @web_bridge.solve_sqp_rosenbrock_playground(1.5, -0.8, 0.6)
  assert_true(sqp_js.contains("\"optimal\": true"))
}
