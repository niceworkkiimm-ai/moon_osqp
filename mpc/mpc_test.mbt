///|
test "MPC double integrator tracks setpoint under actuator saturation with warm-start speedup" {
  let model = @mpc.LtiModel::double_integrator(0.2)
  let cfg : @mpc.MpcConfig = {
    horizon: 12,
    q_diag: [10.0, 1.0],
    qf_diag: [25.0, 5.0],
    r_diag: [0.1],
    rd_diag: [0.2],
    x_min: [-5.0, -2.0],
    x_max: [5.0, 2.0],
    u_min: [-1.5],
    u_max: [1.5],
    du_min: [-0.8],
    du_max: [0.8],
  }
  let x_init = [-3.0, 0.0]
  let x_ref = [0.0, 0.0]

  let warm_rep = match
    @mpc.simulate_closed_loop(
      model,
      cfg,
      x_init,
      x_ref,
      25,
      use_warm_start=true,
    ) {
    Ok(r) => r
    Err(_) => panic()
  }
  let cold_rep = match
    @mpc.simulate_closed_loop(
      model,
      cfg,
      x_init,
      x_ref,
      25,
      use_warm_start=false,
    ) {
    Ok(r) => r
    Err(_) => panic()
  }

  assert_true(warm_rep.all_kkt_valid)
  assert_true(cold_rep.all_kkt_valid)
  assert_true(warm_rep.max_tracking_error_end < 0.05)
  // Every control output respects [-1.5, 1.5] saturation
  for u in warm_rep.control_trace {
    assert_true(u[0] >= -1.5 - 1.0e-5 && u[0] <= 1.5 + 1.0e-5)
  }
  // Shifted warm-starting significantly reduces cumulative ADMM iterations!
  assert_true(warm_rep.total_iters < cold_rep.total_iters)
}
