///|
fn fmt_num(v : Double) -> String {
  // Replace non-JSON infinities/NaNs with large finite sentinels
  if v != v {
    "0.0"
  } else if v >= @osqp.inf_bound {
    "1.0e20"
  } else if v <= -@osqp.inf_bound {
    "-1.0e20"
  } else {
    "\{v}"
  }
}

///|
fn write_f64_array(sb : StringBuilder, arr : Array[Double]) -> Unit {
  sb.write_char('[')
  for i in 0..<arr.length() {
    if i > 0 {
      sb.write_string(", ")
    }
    sb.write_string(fmt_num(arr[i]))
  }
  sb.write_char(']')
}

///|
fn write_int_array(sb : StringBuilder, arr : Array[Int32]) -> Unit {
  sb.write_char('[')
  for i in 0..<arr.length() {
    if i > 0 {
      sb.write_string(", ")
    }
    sb.write_string("\{arr[i]}")
  }
  sb.write_char(']')
}

///|
/// Convert `SolveStatus` to a canonical snake_case identifier.
pub fn status_to_string(s : @osqp.SolveStatus) -> String {
  match s {
    @osqp.Solved => "solved"
    @osqp.SolvedInaccurate => "solved_inaccurate"
    @osqp.PrimalInfeasible => "primal_infeasible"
    @osqp.PrimalInfeasibleInaccurate => "primal_infeasible_inaccurate"
    @osqp.DualInfeasible => "dual_infeasible"
    @osqp.DualInfeasibleInaccurate => "dual_infeasible_inaccurate"
    @osqp.MaxIterReached => "max_iter_reached"
  }
}

///|
/// Serialize a `QpProblem`, its `Solution`, and its independent KKT/Farkas audit
/// report into a standalone RFC 8259 JSON object suitable for cross-language
/// differential verification (e.g. Python `NumPy` / `SciPy`).
pub fn solution_record_to_json(
  case_name : String,
  prob : @osqp.QpProblem,
  sol : @osqp.Solution,
) -> String {
  let sb = StringBuilder()
  let n = prob.q.length()
  let m = prob.l.length()
  let p_full_dense = Array::make(n * n, 0.0)
  for j in 0..<n {
    for p in prob.p.col_ptr[j]..<prob.p.col_ptr[j + 1] {
      let i = prob.p.row_ind[p]
      let v = prob.p.values[p]
      p_full_dense[i * n + j] = v
      p_full_dense[j * n + i] = v
    }
  }
  let a_dense = prob.a.to_dense()

  sb.write_string("{\n")
  sb.write_string("  \"name\": \"\{case_name}\",\n")
  sb.write_string("  \"n\": \{n},\n")
  sb.write_string("  \"m\": \{m},\n")
  sb.write_string("  \"P\": ")
  write_f64_array(sb, p_full_dense)
  sb.write_string(",\n  \"q\": ")
  write_f64_array(sb, prob.q)
  sb.write_string(",\n  \"A\": ")
  write_f64_array(sb, a_dense)
  sb.write_string(",\n  \"l\": ")
  write_f64_array(sb, prob.l)
  sb.write_string(",\n  \"u\": ")
  write_f64_array(sb, prob.u)
  sb.write_string(",\n  \"p_csc\": {\"col_ptr\": ")
  write_int_array(sb, prob.p.col_ptr)
  sb.write_string(", \"row_ind\": ")
  write_int_array(sb, prob.p.row_ind)
  sb.write_string(", \"values\": ")
  write_f64_array(sb, prob.p.values)
  sb.write_string("},\n")

  sb.write_string("  \"status\": \"\{status_to_string(sol.info.status)}\",\n")
  sb.write_string("  \"iter\": \{sol.info.iter},\n")
  sb.write_string("  \"polished\": \{sol.info.polished},\n")
  sb.write_string("  \"obj_val\": \{fmt_num(sol.info.obj_val)},\n")
  sb.write_string("  \"pri_res\": \{fmt_num(sol.info.pri_res)},\n")
  sb.write_string("  \"dua_res\": \{fmt_num(sol.info.dua_res)},\n")
  sb.write_string("  \"x\": ")
  write_f64_array(sb, sol.x)
  sb.write_string(",\n  \"y\": ")
  write_f64_array(sb, sol.y)

  if sol.info.status == @osqp.Solved ||
    sol.info.status == @osqp.SolvedInaccurate {
    let kkt = @osqp.verify_kkt(prob, sol.x, sol.y, tol=1.0e-3)
    sb.write_string(",\n  \"kkt_valid\": \{kkt.valid}")
    sb.write_string(",\n  \"duality_gap\": \{fmt_num(kkt.duality_gap)}\n")
  } else {
    match sol.certificate {
      Some(@osqp.PrimalCertificate(dy)) => {
        let rep = @osqp.verify_primal_certificate(prob, dy, tol=1.0e-3)
        sb.write_string(",\n  \"cert_valid\": \{rep.valid}")
        sb.write_string(",\n  \"certificate\": ")
        write_f64_array(sb, dy)
        sb.write_string("\n")
      }
      Some(@osqp.DualCertificate(dx)) => {
        let rep = @osqp.verify_dual_certificate(prob, dx, tol=1.0e-3)
        sb.write_string(",\n  \"cert_valid\": \{rep.valid}")
        sb.write_string(",\n  \"certificate\": ")
        write_f64_array(sb, dx)
        sb.write_string("\n")
      }
      None => sb.write_string("\n")
    }
  }
  sb.write_string("}")
  sb.to_string()
}
